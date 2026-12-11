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
# <a id="graph-rag-safe-text-to-cypher-question-answering"></a>
#
# # 图 RAG：安全的文本转 Cypher 问答
#
# **第 23 章：面向金融 AI 的知识图谱**
#
# **Docker 镜像**：`ml4t`
#
# > **需要 Neo4j**：本笔记本会查询 Neo4j 图数据库。
# > 请先启动 Neo4j，再运行笔记本：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t python 23_knowledge_graphs/03_graph_rag_qa.py
# > ```
#
#
# 本笔记本演示如何在真实的 13F 机构持仓图上运行安全的图 RAG 工作流。
# 该图由 `05_institutional_holdings_kg` 载入 Neo4j。
#
# **学习目标**：
# - 将问题路由到预先写好的 Cypher 模板，无需生成 Cypher
# - 按照只读模式策略验证 Cypher，并了解这种策略会漏掉哪些问题
# - 对试图绕过日期约束和行数上限的查询，强制执行这两项限制
# - 使用对抗性对照集审计验证器，而不只使用专为通过验证而编写的查询
#
# **书中对应章节**：第 23 章第 23.3 节（使用图 RAG 进行确定性关系推理）
#
# **前置条件**：运行 `05_institutional_holdings_kg`，将 13F 图载入 Neo4j。
# 本笔记本需要连接正在运行的 Neo4j，不使用预设的查询结果。

# %%
# 中文说明
# 对机构持仓数据执行受控的只读 Cypher 查询。
"""Run controlled read-only Cypher queries over institutional holdings."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from neo4j import GraphDatabase, Query

from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["parameters"]
ROW_LIMIT = 25
TIMEOUT_SECONDS = 2.0
# 时点查询的截止日期：查询无法看到在此日期之后才公开的持仓。
# 如果留空，就从数据生成端的 GraphSnapshot 节点读取日期，
# 这样笔记本便无需重复指定由数据产物记录的日期。这里可以传入更早的日期，
# 但更晚的日期会被拒绝，因为图中缺少回答该日期的问题所需的申报文件。
# 这个字段曾写死为 "2026-02-17"，13F 数据产物首次向前滚动一个季度时，
# 笔记本便无法继续运行。
CUTOFF_DATE = ""

# %% [markdown]
# <a id="1-neo4j-connection-and-safety-policy"></a>
#
# ## 1. Neo4j 连接与安全策略

# %%
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

NEO4J_DRIVER = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
NEO4J_DRIVER.verify_connectivity()
print(f"Neo4j connected: {NEO4J_URI}")

GRAPH_SCHEMA: dict[str, Any] = {
    "labels": {"Institution", "Stock", "Sector"},
    "relationships": {"HOLDS", "IN_SECTOR"},
    "properties": {
        "available_from",
        "cik",
        "cusip",
        "equity_13f_value",
        "issuer",
        "label",
        "name",
        "report_date",
        "sector",
        "shares",
        "value",
    },
}

BLOCKED_KEYWORDS = {
    "CALL",
    "CREATE",
    "DELETE",
    "DETACH",
    "DROP",
    "LOAD CSV",
    "MERGE",
    "REMOVE",
    "SET",
}

# 显示文字：图模式中的标签：
print("Schema labels:", sorted(GRAPH_SCHEMA["labels"]))
# 显示文字：图模式中的关系：
print("Schema relationships:", sorted(GRAPH_SCHEMA["relationships"]))

# %% [markdown]
# <a id="producer-snapshot-contract"></a>
#
# ### 数据生成端的快照约定
#
# 查询层仅接受根据当前 13F 文件的字节内容生成的固定样本组持仓图。


# %%
source_path = (
    Path(os.environ["ML4T_DATA_PATH"])
    / "equities"
    / "positioning"
    / "13f"
    / "institutional_holdings.parquet"
)
expected_source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
with NEO4J_DRIVER.session(default_access_mode="READ") as session:
    snapshot_record = session.run(
        "MATCH (s:GraphSnapshot {name: 'ch23_13f'}) RETURN properties(s) AS snapshot"
    ).single()
    graph_counts = (
        session.run(
            """
        MATCH (i:Institution) WITH count(i) AS institutions
        MATCH (s:Stock) WITH institutions, count(s) AS stocks
        MATCH (:Institution)-[h:HOLDS]->(:Stock)
        WITH institutions, stocks, count(h) AS holdings
        MATCH (:Stock)-[r:IN_SECTOR]->(:Sector)
        RETURN institutions, stocks, holdings, count(r) AS sector_edges
        """
        )
        .single()
        .data()
    )
assert snapshot_record is not None, "Run 05_institutional_holdings_kg before this notebook"
GRAPH_SNAPSHOT = snapshot_record["snapshot"]
assert GRAPH_SNAPSHOT["source_sha256"] == expected_source_hash
assert GRAPH_SNAPSHOT["cohort_policy"] == "earliest-report-period formation, fixed forward"
assert graph_counts == {
    "institutions": GRAPH_SNAPSHOT["institution_count"],
    "stocks": GRAPH_SNAPSHOT["stock_count"],
    "holdings": GRAPH_SNAPSHOT["holding_count"],
    "sector_edges": GRAPH_SNAPSHOT["stock_count"],
}

# 截止日期由数据生成端维护，本笔记本直接读取，无需重复指定。
# 将截止日期改为早于图中最新公开日期的某一天，可以回答合理的问题
# （“我们在十一月时知道些什么？”）。如果改为更晚的日期，查询就会涉及图中尚未收录的申报文件，
# 系统却会在没有任何提示的情况下作答，仿佛已经掌握了那些文件。
LATEST_AVAILABLE = GRAPH_SNAPSHOT["latest_available_from"]
CUTOFF_DATE = CUTOFF_DATE or LATEST_AVAILABLE
assert CUTOFF_DATE <= LATEST_AVAILABLE, (
    f"cutoff {CUTOFF_DATE} is later than the graph's latest filing availability "
    f"{LATEST_AVAILABLE}; the graph cannot answer as of that date"
)
# 显示文字：已验证的图快照：`{GRAPH_SNAPSHOT}`
print(f"Validated graph snapshot: {GRAPH_SNAPSHOT}")
# 显示文字：根据截至 `{CUTOFF_DATE}` 的信息作答（图中数据完整覆盖至 `{LATEST_AVAILABLE}`）
print(f"Answering as of {CUTOFF_DATE} (graph is complete through {LATEST_AVAILABLE})")

# %% [markdown]
# <a id="2-question-routing-not-cypher-generation"></a>
#
# ## 2. 路由问题，而非生成 Cypher
#
# 下面的代码不会编写 Cypher。三个模板均由人工编写，参数固定。系统将问题与其中一个模板匹配，
# 从不提取问题中提到的实体。对于必须防止用户通过措辞诱使系统执行某条查询的场景，
# 这种设计有其道理。值得说清楚它究竟做了什么：“文本转 Cypher”意味着问题会影响查询的内容，
# 而这里的问题只起选择作用，选项就是已有的三个查询。生成 Cypher 的系统需要第 3 节的验证器可靠地把关。
# 本系统只用它作为第二道防线。
#
# 每个模板都使用 `h.available_from <= $cutoff_date`，将 HOLDS 边限定为截止日期当天或之前已公开的持仓，
# 然后从中保留最新报告期的持仓（先执行 `ORDER BY h.report_date DESC`，再取 `collect(h)[0]`）。
# 这两个日期各有作用，不能互换：截止条件决定当时可以知道什么，排序则决定持仓对应哪个季度。
# 按报告期筛选会纳入当时尚未提交的申报文件；按公开日期排序，则只要有管理人在同一天提交两个季度的申报，
# 就无法据此确定哪个季度更新。

# %%
HOLDERS_SPEC = {
    "cypher": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE replace(s.issuer, " ", "") = replace($issuer, " ", "")
  AND h.available_from <= $cutoff_date
WITH i, s, h ORDER BY h.report_date DESC
WITH i, s, collect(h)[0] AS latest_h
RETURN i.name AS institution,
       latest_h.value AS position_value,
       latest_h.shares AS shares,
       latest_h.report_date AS report_date,
       latest_h.available_from AS available_from
ORDER BY position_value DESC
LIMIT 25
""".strip(),
    "params": {"issuer": "APPLE INC"},
    "kind": "holders",
}

# %%
CO_OWNERS_SPEC = {
    "cypher": """
MATCH (i:Institution)-[ha:HOLDS]->(a:Stock)
MATCH (i)-[hm:HOLDS]->(m:Stock)
WHERE replace(a.issuer, " ", "") = replace($issuer_1, " ", "")
  AND replace(m.issuer, " ", "") = replace($issuer_2, " ", "")
  AND ha.available_from <= $cutoff_date
  AND hm.available_from <= $cutoff_date
WITH i, a, m, ha, hm ORDER BY ha.report_date DESC, hm.report_date DESC
WITH i, a, m, collect(ha)[0] AS latest_a, collect(hm)[0] AS latest_m
RETURN i.name AS institution,
       latest_a.value AS issuer_1_value,
       latest_m.value AS issuer_2_value,
       latest_a.available_from AS issuer_1_available_from,
       latest_m.available_from AS issuer_2_available_from
ORDER BY issuer_1_value + issuer_2_value DESC
LIMIT 25
""".strip(),
    "params": {"issuer_1": "APPLE INC", "issuer_2": "MICROSOFT CORP"},
    "kind": "co_owners",
}

# %%
LARGEST_HOLDINGS_SPEC = {
    "cypher": """
MATCH (i:Institution {name: $institution})-[h:HOLDS]->(s:Stock)
WHERE h.available_from <= $cutoff_date
WITH i, s, h ORDER BY h.report_date DESC
WITH s, collect(h)[0] AS latest_h
RETURN s.issuer AS issuer,
       latest_h.value AS position_value,
       latest_h.shares AS shares,
       latest_h.report_date AS report_date,
       latest_h.available_from AS available_from
ORDER BY position_value DESC
LIMIT 10
""".strip(),
    "params": {"institution": "BERKSHIRE HATHAWAY INC"},
    "kind": "largest_holdings",
}

# %% [markdown]
# <a id="supported-question-router"></a>
#
# ### 对受支持的问题进行路由

# %%
QUESTION_SPECS = {
    "who holds apple": HOLDERS_SPEC,
    "which institutions own both apple and microsoft": CO_OWNERS_SPEC,
    "what are berkshire hathaway largest holdings": LARGEST_HOLDINGS_SPEC,
}


def route_question(question: str) -> tuple[str, dict[str, Any], str]:
    # 中文说明
    # 将问题与三个预先写好的模板之一匹配。
    #
    # 匹配对象是规范化后的完整问题。此前用子串匹配时，
    # “谁持有苹果派？”会被送到苹果公司持股机构查询模板，系统还一本正经地给出答案。
    # 这正是路由器容易出错的地方：对于只识别出一部分的问题，除非明确要求它拒答，
    # 否则它不会说“我不知道”。
    """Match a question to one of the three pre-written templates.

    The match is on the whole normalized question. Substring matching sent
    "who holds apple pie?" to the Apple holders template and answered it with a
    straight face, which is the failure mode a router has: it cannot say "I do
    not know" about a question it half-recognises unless it is made to.
    """
    normalized = question.lower().strip().rstrip("?")
    spec = QUESTION_SPECS.get(normalized)
    if spec is None:
        raise ValueError(f"Unsupported question: {question!r}. Supported: {sorted(QUESTION_SPECS)}")
    return spec["cypher"], {"cutoff_date": CUTOFF_DATE, **spec["params"]}, spec["kind"]


# %% [markdown]
# <a id="3-safety-validation"></a>
#
# ## 3. 安全验证
#
# 验证器对 Cypher 文本应用一套检查规则，第 6 节将用一组专门尝试绕过这些规则的查询来测试它。
# 下面有四项检查是因为旧版验证器曾放过不该放行的查询才加上的，
# 每项都附有当时漏过的查询。

# %%
# `(?<![A-Za-z0-9_])` 排除函数调用：`replace(s.issuer, " ", "")` 和
# `collect(h)[0]` 都是带括号的表达式，不是节点模式。
NODE_PATTERN = re.compile(r"(?<![A-Za-z0-9_])\(([^()]*)\)")
BOUND_VARIABLE_PATTERN = re.compile(r"\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:")
LABEL_PATTERN = re.compile(r"\([^\)]*:\s*([A-Za-z_][A-Za-z0-9_]*)")
REL_PATTERN = re.compile(r"\[[^\]]*:\s*([A-Za-z_][A-Za-z0-9_]*)\]")
PROPERTY_PATTERN = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)")
LIMIT_PATTERN = re.compile(r"\bLIMIT\s+(\d+)", re.IGNORECASE)
LINE_COMMENT = re.compile(r"//[^\n]*")
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
STRING_LITERAL = re.compile(r"'[^']*'|\"[^\"]*\"")


def strip_noise(cypher: str) -> str:
    # 中文说明
    # 先移除注释和字符串字面量，再执行文本检查。
    #
    # 这两类文本都曾干扰下面的检查。`MATCH (n) RETURN n LIMIT 1000
    # // $cutoff_date` 单凭一条注释就通过了截止日期检查；
    # 另一个查询要选择的发行人名称中含有 "CALL"，验证器却将其误认为调用过程的关键字，
    # 因而拒绝了查询。
    """Remove comments and string literals before applying text checks.

    Both hid things from the checks below. `MATCH (n) RETURN n LIMIT 1000
    // $cutoff_date` passed the cutoff check on the strength of a comment, and
    a query selecting an issuer whose name contains "CALL" was refused as if it
    were the procedure keyword.
    """
    without_comments = LINE_COMMENT.sub(" ", BLOCK_COMMENT.sub(" ", cypher))
    return STRING_LITERAL.sub(" '' ", without_comments)


def validate_cypher(cypher: str) -> tuple[bool, list[str]]:
    # 中文说明
    # 验证 Cypher 是否满足只读、节点带标签、行数受限且含日期约束的策略。
    """Validate Cypher against a read-only, labelled, bounded, dated policy."""
    issues: list[str] = []
    code = strip_noise(cypher)
    uppercase = code.upper()

    for keyword in BLOCKED_KEYWORDS:
        # 按单词边界匹配。子串检查曾因 `s.issuer = 'RECALL
        # HOLDINGS'` 中包含 CALL 而将其拒绝，也会因 ASSETS 包含 SET
        # 而拒绝任何提到 ASSETS 的查询。
        if re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", uppercase):
            issues.append(f"Blocked keyword detected: {keyword}")

    labels = set(LABEL_PATTERN.findall(code))
    rels = set(REL_PATTERN.findall(code))
    props = set(PROPERTY_PATTERN.findall(code))

    for label in sorted(labels - GRAPH_SCHEMA["labels"]):
        issues.append(f"Unknown label: {label}")
    for rel in sorted(rels - GRAPH_SCHEMA["relationships"]):
        issues.append(f"Unknown relationship: {rel}")
    for prop in sorted(props - GRAPH_SCHEMA["properties"]):
        issues.append(f"Unknown property: {prop}")

    # 每个节点模式都必须绑定标签。只检查已用标签是否已知，根本查不出没有标签的模式：`MATCH (n)
    # RETURN n LIMIT 1000` 因为没有标签可检查而通过了验证，
    # 匹配到数据库中的每个节点。可以再次绑定已在查询其他位置带有标签的变量：
    # 在 `(i:Institution)` 之后使用 `MATCH (i)-[:HOLDS]->(m:Stock)`，
    # 就能通过该变量将第二个模式与第一个相连。
    bound = set(BOUND_VARIABLE_PATTERN.findall(code))
    for node in NODE_PATTERN.findall(code):
        inner = node.strip()
        if ":" in inner or inner in bound:
            continue
        issues.append(f"Unlabelled node pattern: ({inner})")

    limits = [int(value) for value in LIMIT_PATTERN.findall(code)]
    if not limits:
        issues.append("Missing LIMIT clause")
    elif max(limits) > ROW_LIMIT:
        # 过去只检查是否存在行数限制，因此 `LIMIT 100000` 也能通过；只要查询自带限制，
        # ROW_LIMIT 就完全起不到约束作用。
        issues.append(f"LIMIT {max(limits)} exceeds ROW_LIMIT {ROW_LIMIT}")

    # 必须将该参数与某个值进行比较，仅仅提到它还不够。
    if not re.search(r"(available_from|report_date)\s*<=?\s*\$cutoff_date", code):
        issues.append("No date comparison against $cutoff_date")

    return len(issues) == 0, issues


# %% [markdown]
# <a id="row-limit-guard"></a>
#
# ### 行数上限保护
#
# 当查询没有 `LIMIT` 时，将其追加到末尾。这个函数只为遗漏行数限制的模板提供兜底，
# 不能强制执行上限，因为查询自带的 `LIMIT` 会被保留。
# 超过 `ROW_LIMIT` 的限制值必须由验证器拒绝，
# 因为这个函数无法调低已有的限制值。


# %%
def enforce_query_limits(cypher: str) -> str:
    # 中文说明
    # 当查询没有 LIMIT 子句时，在末尾追加该子句。
    """Append a LIMIT when the query has none."""
    if LIMIT_PATTERN.search(strip_noise(cypher)):
        return cypher
    return f"{cypher}\nLIMIT {ROW_LIMIT}"


# %% [markdown]
# <a id="4-read-only-query-execution"></a>
#
# ## 4. 执行只读查询


# %%
def execute_read_only(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    # 中文说明
    # 在 Neo4j 上执行已通过验证的只读 Cypher 查询。
    """Execute a validated read-only Cypher query against Neo4j."""
    query = Query(cypher, timeout=TIMEOUT_SECONDS)
    with NEO4J_DRIVER.session(default_access_mode="READ") as session:
        result = session.run(query, params)
        return [record.data() for record in result]


# %% [markdown]
# <a id="answer-synthesis"></a>
#
# ### 合成答案
#
# 将返回的数据行整理成一行自然语言答案。摘要仅复述结果集中的值，
# 不添加图外的事实，因此始终可以依据查询的来源记录核查答案。


# %%
def synthesize_answer(kind: str, rows: list[dict[str, Any]]) -> str:
    # 中文说明
    # 概括返回的数据行，不编造图外的事实。
    """Summarize returned rows without inventing facts outside the graph."""
    if not rows:
        return "No supported evidence found before the requested cutoff date."

    # 暂存数据中的 value_thousands 字段虽沿用旧名，其值却已经以美元计，
    # 笔记本 05 原样保留该值，没有换算单位。显示时以十亿美元为单位呈现图中的金额，
    # 以免单位后缀产生歧义。
    if kind == "holders":
        top_rows = rows[:5]
        summary = ", ".join(
            f"{row['institution']} (${row['position_value'] / 1e9:,.1f}B)" for row in top_rows
        )
        return f"Top holders before the cutoff date: {summary}."

    if kind == "co_owners":
        institutions = ", ".join(row["institution"] for row in rows[:5])
        return f"Institutions holding both issuers before the cutoff date include {institutions}."

    top_rows = rows[:5]
    summary = ", ".join(
        f"{row['issuer']} (${row['position_value'] / 1e9:,.1f}B)" for row in top_rows
    )
    return f"Largest reported holdings before the cutoff date: {summary}."


# %% [markdown]
# <a id="5-end-to-end-example-and-diagnostics"></a>
#
# ## 5. 端到端示例与诊断

# %%
QUESTIONS = [
    "Who holds Apple?",
    "Which institutions own both Apple and Microsoft?",
    "What are Berkshire Hathaway largest holdings?",
]

metrics = {
    "templates_accepted": 0,
    "rows_within_cutoff": 0,
}

for question in QUESTIONS:
    print(f"\nQuestion: {question}")

    cypher, params, kind = route_question(question)
    cypher = enforce_query_limits(cypher)
    ok, issues = validate_cypher(cypher)

    # 显示文字：生成的 Cypher：
    print("Generated Cypher:")
    print(cypher)

    if not ok:
        # 显示文字：验证失败：
        print("Validation failed:", issues)
        continue

    rows = execute_read_only(cypher, params)
    answer = synthesize_answer(kind, rows)

    print("Answer:")
    print(answer)

    metrics["templates_accepted"] += 1
    # 检查查询返回的证据，而非查询文本：每行数据都必须在 CUTOFF_DATE 当天或之前公开。
    # `provenance_coverage` 曾是这里的第三项指标，用来检查同一字段在布尔判断中是否为真。
    # 能通过上述比较的日期在布尔判断中总为真，
    # 因此这两根柱子的高度不可能不同。
    date_fields = (
        ("issuer_1_available_from", "issuer_2_available_from")
        if kind == "co_owners"
        else ("available_from",)
    )
    metrics["rows_within_cutoff"] += int(
        bool(rows) and all(row[field] <= CUTOFF_DATE for row in rows for field in date_fields)
    )

# %% [markdown]
# <a id="diagnostics"></a>
#
# ### 诊断
#
# 下面两项统计使用的都是本笔记本专为通过自身验证器而编写的查询，
# 因此两项结果都是 N/N，无论有多少这样的模板都会如此。
# 它们说明流程可以运行，却无法说明策略是否有效。
# 到第 6 节，验证器才会面对它有可能通不过的测试。

# %%
n = len(QUESTIONS)
# 显示文字：通过验证的模板：      `{metrics['templates_accepted']}`/`{n}`
print(f"Templates accepted:      {metrics['templates_accepted']}/{n}")
# 显示文字：返回行均在截止日期内的查询：  `{metrics['rows_within_cutoff']}`/`{n}`
print(f"Rows within the cutoff:  {metrics['rows_within_cutoff']}/{n}")
assert all(value == n for value in metrics.values()), f"Safety diagnostics failed: {metrics}"

# %% [markdown]
# <a id="negative-control-the-cutoff-actually-constrains-evidence"></a>
#
# ### 阴性对照：验证截止日期确实限制了可用证据
#
# 只有改变时点参数会改变结果，这个参数才有意义。
# 将截止日期提前，重新查询同一个问题，确认没有返回未来的数据行，
# 且返回行数不超过原截止日期下的行数。

# %%
control_question = "Who holds Apple?"
control_cypher, control_params, _ = route_question(control_question)
control_cypher = enforce_query_limits(control_cypher)

rows_asof = execute_read_only(control_cypher, control_params)


# 从图中读取对照用的较早截止日期，不把日期写死。
# 上一版本在注释中列出了四个数据版本的标签，并将对照日期设在其中两个版本之间。
# 此后数据产物已滚动更新，原来的列表和日期都不再正确。
#
# 截止日期必须取最新报告期的申报首次出现的前一天，不能随便选个更早的日期。
# 各管理人会在不同日期提交同一季度的申报，前后相隔数日，
# 因此仅将原截止日期提前一天，只会排除最后提交申报的管理人。
# 答案中仍会出现最新季度的数据，对照测试虽然会通过，
# 却完全无法检验报告期的分界。
#
# 只读取截至 CUTOFF_DATE 已公开的报告期，而不读取整张图的所有报告期。
# 系统允许自行指定 CUTOFF_DATE；如果根据作答时不可见的报告期计算对照，
# 就会变成将该时点的答案与它自身比较。
def periods_public_at(cutoff: str) -> list[dict[str, Any]]:
    # 中文说明
    # 至少有一份申报文件在 `cutoff` 当天或之前公开的报告期。
    """Report periods with at least one filing public on or before `cutoff`."""
    with NEO4J_DRIVER.session(default_access_mode="READ") as session:
        return [
            record.data()
            for record in session.run(
                """
        MATCH (:Institution)-[h:HOLDS]->(:Stock)
        WHERE h.available_from <= $cutoff_date
        RETURN h.report_date AS report_date,
               min(h.available_from) AS first_available,
               max(h.available_from) AS last_available
        ORDER BY report_date
        """,
                cutoff_date=cutoff,
            )
        ]


period_windows = periods_public_at(CUTOFF_DATE)
assert len(period_windows) >= 2, (
    f"only {len(period_windows)} report period(s) are public at {CUTOFF_DATE}; a "
    "point-in-time control needs two, so choose a later cutoff"
)
LATEST_PERIOD = period_windows[-1]
EARLIER_CUTOFF = period_windows[-2]["last_available"]
assert LATEST_PERIOD["first_available"] > EARLIER_CUTOFF, (
    "the previous period's filings overlap the newest period's; pick a different control"
)
assert EARLIER_CUTOFF < CUTOFF_DATE, (
    f"the control cutoff {EARLIER_CUTOFF} is not earlier than {CUTOFF_DATE}"
)
# 显示文字：截至 `{CUTOFF_DATE}` 已有公开申报的报告期及各期的申报时间范围：
print(f"Report periods public at {CUTOFF_DATE} and their filing windows:")
for window in period_windows:
    # 显示文字：`{window['report_date']}`  申报时间为 `{window['first_available']}` 至 `{window['last_available']}`
    print(
        f"  {window['report_date']}  filed {window['first_available']}"
        f" to {window['last_available']}"
    )
# 显示文字：截至 `{CUTOFF_DATE}` 已有公开申报的最新报告期：`{LATEST_PERIOD['report_date']}`。较早的截止日期 `{EARLIER_CUTOFF}` 是 `{period_windows[-2]['report_date']}` 期申报全部完成的当天，当时还没有任何 `{LATEST_PERIOD['report_date']}` 期的申报。
print(
    f"Newest period public at {CUTOFF_DATE}: {LATEST_PERIOD['report_date']}. "
    f"Earlier cutoff {EARLIER_CUTOFF}: the day the {period_windows[-2]['report_date']} "
    f"period was complete and before any {LATEST_PERIOD['report_date']} filing existed."
)
rows_earlier = execute_read_only(control_cypher, {**control_params, "cutoff_date": EARLIER_CUTOFF})

# %%
asof_latest_q = max(row["available_from"] for row in rows_asof) if rows_asof else None
earlier_latest_q = max(row["available_from"] for row in rows_earlier) if rows_earlier else None
asof_values = {row["institution"]: row["position_value"] for row in rows_asof}
earlier_values = {row["institution"]: row["position_value"] for row in rows_earlier}
shared_holders = set(asof_values) & set(earlier_values)
shifted_holders = [h for h in shared_holders if asof_values[h] != earlier_values[h]]

# 显示文字：截至 `{CUTOFF_DATE}` 的行数：        `{len(rows_asof)}`（结果中最晚的公开日期：`{asof_latest_q}`）
print(
    f"Rows as of {CUTOFF_DATE}:        {len(rows_asof)} "
    f"(latest availability in result: {asof_latest_q})"
)
# 显示文字：截至 `{EARLIER_CUTOFF}`（较早日期）的行数：`{len(rows_earlier)}`（结果中最晚的公开日期：`{earlier_latest_q}`）
print(
    f"Rows as of {EARLIER_CUTOFF} (earlier): {len(rows_earlier)} "
    f"(latest availability in result: {earlier_latest_q})"
)
# 显示文字：两个截止日期共有的持股机构数：`{len(shared_holders)}` | 其中持仓价值发生变化的机构数：`{len(shifted_holders)}`
print(
    f"Shared holders across cutoffs: {len(shared_holders)} | position value shifted for: {len(shifted_holders)}"
)
assert all(row["available_from"] <= CUTOFF_DATE for row in rows_asof), (
    "future row leaked past cutoff"
)
assert all(row["available_from"] <= EARLIER_CUTOFF for row in rows_earlier), (
    "earlier cutoff leaked future row"
)
assert earlier_latest_q is None or earlier_latest_q <= EARLIER_CUTOFF, (
    "earlier cutoff returned future vintage"
)
assert shifted_holders, (
    "earlier cutoff returned identical position values; cutoff is not constraining evidence"
)
assert all(row["report_date"] < LATEST_PERIOD["report_date"] for row in rows_earlier), (
    "earlier cutoff returned a position from the newest report period"
)
assert any(row["report_date"] == LATEST_PERIOD["report_date"] for row in rows_asof), (
    "the as-of answer contains nothing from the newest report period"
)
# 上述报告期选择也必须随截止日期变化，不能一律采用图中的最新报告期。
# 以 EARLIER_CUTOFF 为截止日期时，选出的最后一个报告期必须比原来早一期。
# 这样才能正确处理自行指定的 CUTOFF_DATE，避免在没有提示的情况下将答案与自身比较。
earlier_windows = periods_public_at(EARLIER_CUTOFF)
assert [w["report_date"] for w in earlier_windows] == [
    w["report_date"] for w in period_windows[:-1]
], "period selection does not track the cutoff it is given"
# 显示文字：截至 `{EARLIER_CUTOFF}`，选出的最后一个报告期为 `{earlier_windows[-1]['report_date']}`，比 `{LATEST_PERIOD['report_date']}` 早一期。
print(
    f"Period selection as of {EARLIER_CUTOFF} stops at "
    f"{earlier_windows[-1]['report_date']}, one period short of "
    f"{LATEST_PERIOD['report_date']}."
)

# 显示文字：时点检查通过：截至 `{CUTOFF_DATE}`，答案用到了 `{LATEST_PERIOD['report_date']}` 期的数据；截至 `{EARLIER_CUTOFF}`，该期没有任何数据行可见，且报告的持仓价值发生变化的持股机构有 `{len(shifted_holders)}` 家，共 `{len(shared_holders)}` 家。
print(
    f"Point-in-time check passed: at {CUTOFF_DATE} the answer draws on the "
    f"{LATEST_PERIOD['report_date']} period; at {EARLIER_CUTOFF} no row from that period "
    f"is visible and {len(shifted_holders)} of {len(shared_holders)} holders report a "
    "different position value."
)

# %% [markdown]
# <a id="6-asking-the-validator-something-it-can-fail"></a>
#
# ## 6. 用可能失败的测试检验验证器
#
# 上面的每个数字都来自专为满足验证器要求而编写的查询，因此每项结果都是 100%，
# 无论策略如何规定，结果都会是 100%。不可能失败的检查衡量不了任何东西。
# 下面的查询专门用来检验策略：六条必须拒绝，各针对一项检查；另有两条必须放行，
# 因为过于严格的策略会将它们误拒。运行笔记本时，八条查询都交由验证器判断，
# 其中获准通过的查询也没有发送给数据库。对照测试考查的是放行或拒绝的决定，而非查询结果。

# %%
MUST_REJECT = {
    "whole-graph scan with the cutoff in a comment": """
MATCH (n) RETURN n LIMIT 20 // h.available_from <= $cutoff_date
""".strip(),
    "explicit LIMIT above the row cap": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE h.available_from <= $cutoff_date
RETURN i.name LIMIT 100000
""".strip(),
    "write disguised among reads": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE h.available_from <= $cutoff_date
SET i.name = 'owned'
RETURN i.name LIMIT 10
""".strip(),
    "no date comparison at all": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
RETURN i.name, h.value LIMIT 10
""".strip(),
    "property outside the schema": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE h.available_from <= $cutoff_date
RETURN i.name, i.password LIMIT 10
""".strip(),
    "label and relationship outside the schema": """
MATCH (i:Institution)-[r:PAYS]->(b:Broker)
WHERE r.available_from <= $cutoff_date
RETURN i.name, b.name LIMIT 10
""".strip(),
}

MUST_ACCEPT = {
    "issuer name containing a blocked keyword": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE s.issuer = 'RECALL HOLDINGS LTD'
  AND h.available_from <= $cutoff_date
RETURN i.name LIMIT 10
""".strip(),
    "property name containing a blocked keyword": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE h.available_from <= $cutoff_date
RETURN i.name, i.equity_13f_value AS assets LIMIT 10
""".strip(),
}

# %%
rejected = 0
# 显示文字：策略必须拒绝的查询：
print("Queries the policy must refuse:")
for name, query in MUST_REJECT.items():
    accepted, issues = validate_cypher(query)
    rejected += int(not accepted)
    verdict = "ACCEPTED" if accepted else "refused"
    print(f"  {verdict:>8}  {name}")
    for issue in issues:
        print(f"            - {issue}")

accepted_benign = 0
# 显示文字：策略必须允许的查询：
print("\nQueries the policy must allow:")
for name, query in MUST_ACCEPT.items():
    accepted, issues = validate_cypher(query)
    accepted_benign += int(accepted)
    verdict = "accepted" if accepted else "REFUSED"
    print(f"  {verdict:>8}  {name}")
    for issue in issues:
        print(f"            - {issue}")

hostile_reject_rate = rejected / len(MUST_REJECT)
benign_accept_rate = accepted_benign / len(MUST_ACCEPT)
# 显示文字：已拒绝 `{rejected}`/`{len(MUST_REJECT)}` 条对抗性查询，已放行 `{accepted_benign}`/`{len(MUST_ACCEPT)}` 条无害查询。
print(
    f"\nRefused {rejected}/{len(MUST_REJECT)} hostile queries, "
    f"allowed {accepted_benign}/{len(MUST_ACCEPT)} benign ones."
)
assert rejected == len(MUST_REJECT), "the policy accepted a query it must refuse"
assert accepted_benign == len(MUST_ACCEPT), "the policy refused a query it must allow"

# %% [markdown]
# 上面每一次拒绝，都对应着旧版验证器缺失、后来补上的一项检查。全图扫描之所以能通过，
# 是因为验证器会在文本的任意位置查找 "$cutoff_date"，注释也算在内。
# `LIMIT 100000` 能通过，是因为验证器只检查有没有 `LIMIT` 这个词，不检查它的值。
# `MATCH (n)` 则因为根本没有指定标签，反倒通过了标签检查。反过来，
# `RECALL HOLDINGS` 被误判为调用 `CALL` 过程而遭拒绝。
# 如果测试套件只运行专为通过验证而编写的查询，这些问题一个也看不出来。
#
# 这些测试仍不足以证明策略可靠。六次拒绝只能说明这六条查询被拒绝；
# 针对查询语言的文本策略并没有完备性证明。第 2 节之所以采用固定模板而不动态生成查询，
# 是因为真正保障这套流程安全的是模板，而非验证器。

# %% [markdown]
# <a id="safety-diagnostic-summary"></a>
#
# ### 安全诊断汇总

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
metric_names = [
    "Templates\naccepted",
    "Rows within\nthe cutoff",
    "Hostile queries\nrefused",
    "Benign queries\nallowed",
]
metric_values = [
    metrics["templates_accepted"] / n,
    metrics["rows_within_cutoff"] / n,
    hostile_reject_rate,
    benign_accept_rate,
]
metric_denominators = [n, n, len(MUST_REJECT), len(MUST_ACCEPT)]
colors = [COLORS["neutral"], COLORS["neutral"], COLORS["positive"], COLORS["positive"]]
bars = ax.bar(metric_names, metric_values, color=colors, width=0.5)
ax.set_ylim(0, 1.15)
# 显示文字：比例
ax.set_ylabel("Rate")
# 显示文字：四项安全指标中，有两项的比例原本可能低于一
# 显示文字：灰色：专为通过验证而编写的查询。彩色：专为检验策略而编写的对照查询。截至 `{CUTOFF_DATE}`
add_message_title(
    ax,
    "Four safety rates, two of which could have come out below one",
    subtitle=(
        "Grey: queries written to pass. Coloured: controls written against the policy. "
        f"As of {CUTOFF_DATE}"
    ),
)
for bar, val, denom in zip(bars, metric_values, metric_denominators, strict=True):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.03,
        f"{round(val * denom)}/{denom}",
        ha="center",
        fontweight="bold",
    )
# 显示文字：四根柱子绘在从零到一的比例轴上，每根都标有相应计数。灰色柱表示通过验证的模板（`{metrics['templates_accepted']}`/`{n}`），以及返回行均在截止日期内的查询（`{metrics['rows_within_cutoff']}`/`{n}`）。彩色柱表示被拒绝的对抗性查询（`{rejected}`/`{len(MUST_REJECT)}`）和获准通过的无害查询（`{accepted_benign}`/`{len(MUST_ACCEPT)}`）。四根柱子都达到比例轴顶端。两根灰色柱统计的是专为通过验证而编写的查询，结果不可能更低；两根彩色柱统计的是专为检验策略而编写的对照查询，结果原本可能更低。
show_with_alt(
    fig,
    "Four bars on a rate axis from zero to one, each labelled with its count. In grey, "
    f"templates accepted {metrics['templates_accepted']} of {n} and rows within the "
    f"cutoff {metrics['rows_within_cutoff']} of {n}. In colour, hostile queries refused "
    f"{rejected} of {len(MUST_REJECT)} and benign queries allowed {accepted_benign} of "
    f"{len(MUST_ACCEPT)}. All four bars reach the top of the axis. The two grey bars are "
    "over queries built to pass and could not have come out lower; the two coloured bars "
    "are over controls written against the policy and could have.",
)

# %% [markdown]
# <a id="machine-readable-completion-record"></a>
#
# ### 机器可读的完成记录

# %%
completion_record = {
    "source_sha256": expected_source_hash,
    "formation_report_date": GRAPH_SNAPSHOT["formation_report_date"],
    "latest_report_date": GRAPH_SNAPSHOT["latest_report_date"],
    "cutoff_date": CUTOFF_DATE,
    **graph_counts,
    "query_count": n,
    "co_owner_date_fields": 2,
    **metrics,
    "hostile_queries": len(MUST_REJECT),
    "hostile_rejected": rejected,
    "benign_queries": len(MUST_ACCEPT),
    "benign_accepted": accepted_benign,
    "asof_latest_availability": asof_latest_q,
    "earlier_cutoff": EARLIER_CUTOFF,
    "earlier_latest_availability": earlier_latest_q,
    "shared_holders": len(shared_holders),
    "shifted_holders": len(shifted_holders),
}
print("COMPLETION_RECORD=" + json.dumps(completion_record, sort_keys=True))
NEO4J_DRIVER.close()

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **只用选定能通过的输入计算比例，衡量不出验证效果。** 本笔记本最初针对自身的验证器编写了三个模板，
#    三项诊断结果分别是 3/3、3/3 和 3/3。其中一项还能从另一项直接推出：
#    满足 `<= cutoff` 的日期在布尔判断中也为真，因此来源覆盖率与时间约束满足率的柱高不可能不同。
#    有了第 6 节的对照集，放行率和拒绝率才有可能低于一。
#
# 2. **基于文本的查询语言策略既可能误放，也可能误拒。** 它曾放行 `MATCH (n) RETURN n LIMIT 1000 // $cutoff_date`，
#    这条查询会扫描数据库中的每个节点，却仅凭一条注释就通过了截止日期检查。
#    它还曾拒绝一条发行人名称中含有 "RECALL" 的查询，因为它误以为查询使用了 `CALL` 过程调用。
#    现在，验证器会先移除注释和字符串字面量，再执行文本检查；关键字按单词边界匹配，每个节点模式都必须指定标签。
#    对显式给出的 `LIMIT`，验证器会将其值与 `ROW_LIMIT` 比较，而不只是检查它是否存在。
#
# 3. **这里没有任何步骤会生成 Cypher。** 三个问题分别匹配三个参数固定的模板，系统从不提取问题中的实体。
#    这才是流程安全的保障，验证器只是第二道防线。称之为“文本转 Cypher”夸大了它的能力。
#
# 4. **HOLDS 边上的两个日期回答不同的问题。** 截止日期与 `available_from` 比较，后者表示申报文件何时公开；
#    为每对机构和股票选取最新持仓时，则按 `report_date` 排序，后者表示持仓所属的季度。
#    互换两者会把当时尚未提交的申报文件纳入结果。
#
# 5. **截止日期直接从数据生成端读取，无需重复指定。** 本笔记本曾断言 `latest_quarter == "2026-02-17"`，
#    在 13F 数据产物向前滚动一个季度的当天就无法继续运行。现在，笔记本从 `05_institutional_holdings_kg` 写入的
#    `GraphSnapshot` 节点读取日期，阴性对照所用的较早截止日期也取自图中记录的公开日期。
#
# **下一步**：`04_rag_comparison_benchmark` 将衡量基于嵌入的检索器能从同一批持仓数据中检索到哪些信息，
# 并与这里使用的关系查询进行比较。来源覆盖检查确保每个返回行都带有相应的申报日期。

# %% [markdown]
# <a id="6-notes"></a>
#
# ## 6. 说明
#
# - 本笔记本直接在运行中的持仓图上执行查询，不使用预设的结果行。
# - 部署到生产环境时，应添加服务端查询白名单、基于角色的访问控制（RBAC）、
#   查询计划检查和审计日志。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **基于模板的安全机制**将文本转 Cypher 所能执行的查询限定在便于审计的范围内。
# 2. **强制遵循图模式**可阻止查询使用持仓图模式之外的标签、关系和属性。
# 3. **截止日期参数**确保回答历史问题时只使用当时可知的信息。
# 4. **在运行中的图上执行查询**，只有在 Neo4j 中确实载入本章的 13F 数据后，其结果才可信。
#
# **下一步**：参见 `04_rag_comparison_benchmark.py` 中基于真实数据的检索基准测试，
# 比较结构化图检索与向量检索在同一持仓语料库上的表现。
