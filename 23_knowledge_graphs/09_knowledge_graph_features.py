# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,title,-all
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
# <a id="knowledge-graph-features-for-machine-learning"></a>
#
# # 用于机器学习的知识图谱特征
#
# **第 23 章：金融人工智能中的知识图谱** | 第 23.4 节
#
# **Docker 镜像**：`ml4t`
#
# > **需要 Neo4j**：本笔记本查询 Neo4j 图数据库。
# > 请先启动 Neo4j，再运行笔记本：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t python 23_knowledge_graphs/09_knowledge_graph_features.py
# > ```
#
#
# 本篇将本章真实的知识图谱数据转换为可供机器学习使用的特征。把 `02_supply_chain_kg_construction.py` 写入 Neo4j 的供应链图与第 4 章机构持仓 Parquet 文件结合，生成供下游建模使用的特征矩阵。
#
# **学习目标**：
# - 从真实供应链图计算网络拓扑特征
# - 推导供应商集中度与竞争敞口指标
# - 用真实 13F 持仓构建机构持仓拥挤的信号
# - 构建结合运营风险与股权持有风险的跨图特征
# - 以宽表和长表两种格式输出特征矩阵，供下游机器学习使用
#
# **教材对应内容**：第 23 章第 23.4 节（从图谱到机器学习特征）
#
# **先修内容**：先运行 `02_supply_chain_kg_construction.py` 填充 Neo4j，
# 并确认 `data/equities/positioning/13f` 下已有 13F Parquet 文件（由 `data/equities/positioning/13f_download.py` 生成）。

# %%
# 中文说明
# 用于机器学习的知识图谱特征：将图谱数据转换为可供机器学习使用的特征。
"""Knowledge Graph Features for Machine Learning - transform KG artifacts into ML-ready features."""

from __future__ import annotations

import json
import os
from datetime import date
from hashlib import sha256
from logging import getLogger

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap

from data import load_institutional_holdings_13f
from utils.paths import get_chapter_dir, get_output_dir
from utils.style import add_message_title, ml4t_diverging, show_with_alt

getLogger("matplotlib.font_manager").setLevel("ERROR")

# %% tags=["parameters"]
# 正式运行的默认值，测试时由 Papermill 覆盖
N_COMPANIES = 0  # 0 = all available
# 按历史时点计算持仓特征的截止日期。留空时从下方数据中读取最新完整 13F 报告期的全部申报已经公开的日期。允许手动指定更早的日期；晚于该日则缺少数据支持。
CUTOFF_DATE = ""
# 02_supply_chain_kg_construction 使用这个名称记录它写出的图。
SUPPLY_SNAPSHOT_NAME = "ch23_supply_chain"

# %%
OUTPUT_DIR = get_output_dir(23, "knowledge_graph_features")
# 显示文字：输出目标：`{OUTPUT_DIR.name}`
print(f"Output target: {OUTPUT_DIR.name}")

# %%
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")


# %% [markdown]
# <a id="name-normalization"></a>
#
# ### 名称规范化
#
# 跨数据集连接（供应链公司名与 13F 发行人名）需要统一形式。这里统一大小写、标点和常见公司后缀（CORPORATION→CORP、INCORPORATED→INC），得到单一的可比较名称。


# %%
def normalize_name(value: str) -> str:
    # 中文说明
    # 规范化名称，以便跨数据集连接。
    """Normalize names for cross-dataset joins."""
    aliases = {
        "LABORATORIES": "LABS",
        "LABORATORY": "LAB",
        "CORPORATION": "CORP",
        "COMPANY": "CO",
        "INCORPORATED": "INC",
    }
    tokens = []
    for token in "".join(ch if ch.isalnum() else " " for ch in value.upper()).split():
        tokens.append(aliases.get(token, token))
    return "".join(tokens)


# %% [markdown]
# <a id="1-load-the-real-supply-chain-graph"></a>
#
# ## 1. 加载真实供应链图
#
# 直接从 Neo4j 获取供应链图。本篇必须使用前一案例笔记本实际构建的图，不在单元内部临时合成一个网络。


# %%
COMPANY_QUERY = """
MATCH (c:Company)
WHERE EXISTS { MATCH (c)-[:HAS_SUPPLIER|COMPETES_WITH|HAS_CUSTOMER]->() }
RETURN DISTINCT c.name AS company
ORDER BY company
"""
RELATIONSHIP_QUERY = """
    CALL () {
        MATCH (c:Company)-[:HAS_SUPPLIER]->(s:Supplier)
        RETURN c.name AS company, 'HAS_SUPPLIER' AS predicate, s.name AS related
        UNION ALL
        MATCH (c:Company)-[:COMPETES_WITH]->(peer:Company)
        RETURN c.name AS company, 'COMPETES_WITH' AS predicate, peer.name AS related
        UNION ALL
        MATCH (c:Company)-[:HAS_CUSTOMER]->(cust:Customer)
        RETURN c.name AS company, 'HAS_CUSTOMER' AS predicate, cust.name AS related
    }
    RETURN company, predicate, related
    ORDER BY company, predicate, related
"""

# %% [markdown]
# <a id="the-snapshot-guard"></a>
#
# ### 快照一致性检查
#
# 本篇读取的图应为 `02_supply_chain_kg_construction` 写出的那一个，避免使用只运行了一部分或另一个修订版本所留下的图。02 号笔记本写入后重新读图并记录身份信息，包括已排序关系记录的 SHA-256、各类边数、公司数和所加载提取缓存的内容哈希。本篇另行查询并比较。
#
# 两次读取来自同一个数据库，因此结果吻合本身只能说明自 02 运行以来图未改变。缓存哈希将图关联到数据库之外、已提交到本仓库的配套文件。即使图内部自洽，只要来自另一份提取结果，这项核对便会失败。
#
# 旧版本将预期计数及哈希直接以字面量写在本文件，每次 02 变更都必须在此手工同步，否则即便按本章文档顺序运行也会中断。

# %%
SUPPLY_CACHE_META_PATH = (
    get_chapter_dir(23) / "output" / "supply_chain_cache" / "extracted_triples.meta.json"
)


def read_supply_snapshot(session) -> dict[str, object]:
    # 中文说明
    # 读取 02 为其已写图谱登记的身份信息。
    """Read the identity 02 recorded for the graph it wrote."""
    record = session.run(
        "MATCH (s:SupplyGraphSnapshot {name: $name}) RETURN properties(s) AS props",
        name=SUPPLY_SNAPSHOT_NAME,
    ).single()
    if record is None:
        raise RuntimeError(
            f"Neo4j holds no SupplyGraphSnapshot named {SUPPLY_SNAPSHOT_NAME}. "
            "Run 02_supply_chain_kg_construction.py first."
        )
    return dict(record["props"])


def validate_supply_snapshot(
    companies: list[str], relationships: list[dict[str, str]], snapshot: dict[str, object]
) -> str:
    # 中文说明
    # 用 02 登记的身份信息检查此处读取的图，并返回其哈希。
    """Check the graph read here against the identity 02 recorded, and return its hash."""
    relationship_lines = [
        f"{row['company']}\t{row['predicate']}\t{row['related']}" for row in relationships
    ]
    graph_sha256 = sha256("\n".join(relationship_lines).encode()).hexdigest()
    actual_counts = (
        pl.DataFrame(relationships)
        .group_by("predicate")
        .len()
        .sort("predicate")
        .to_dict(as_series=False)
    )
    actual_count_map = dict(zip(actual_counts["predicate"], actual_counts["len"], strict=True))
    expected_counts = {
        "HAS_SUPPLIER": snapshot["supplier_edges"],
        "COMPETES_WITH": snapshot["competitor_edges"],
        "HAS_CUSTOMER": snapshot["customer_edges"],
    }
    cache_meta = json.loads(SUPPLY_CACHE_META_PATH.read_text())

    problems = []
    if graph_sha256 != snapshot["graph_sha256"]:
        problems.append(
            f"content sha256 {graph_sha256[:12]} against {snapshot['graph_sha256'][:12]}"
        )
    if len(companies) != snapshot["company_count"]:
        problems.append(f"{len(companies)} companies against {snapshot['company_count']}")
    if actual_count_map != expected_counts:
        problems.append(f"edge classes {actual_count_map} against {expected_counts}")
    if cache_meta["content_hash"] != snapshot["cache_content_hash"]:
        problems.append(
            f"extraction cache {cache_meta['content_hash'][:12]} against the "
            f"{str(snapshot['cache_content_hash'])[:12]} the graph was built from"
        )
    if problems:
        raise RuntimeError(
            "The Neo4j supply graph does not match the snapshot 02 recorded: "
            + "; ".join(problems)
            + ". Re-run 02_supply_chain_kg_construction.py."
        )
    return graph_sha256


# %% [markdown]
# 面向读者的加载器只读。先归一化空白，再核对快照，避免连接细节改变身份标识。


# %%
def fetch_supply_relationships() -> tuple[list[str], pl.DataFrame, dict[str, object], str]:
    # 中文说明
    # 加载并绑定已签名的供应链关系快照。
    """Load and bind the signed supply-chain relationship snapshot."""
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError("Install project dependencies to enable Neo4j support.") from exc
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
    except Exception as exc:
        raise RuntimeError(f"Neo4j is unavailable at {NEO4J_URI}.") from exc
    with driver.session() as session:
        snapshot = read_supply_snapshot(session)
        companies = [
            " ".join(record["company"].split())
            for record in session.run(COMPANY_QUERY)
            if record["company"]
        ]
        relationships = [
            {
                "company": " ".join(record["company"].split()),
                "predicate": record["predicate"],
                "related": " ".join(record["related"].split()),
            }
            for record in session.run(RELATIONSHIP_QUERY)
            if record["company"] and record["related"]
        ]
    driver.close()
    if not companies or not relationships:
        raise RuntimeError(
            "No supply-chain relationships found in Neo4j. Run 02_supply_chain_kg_construction.py first."
        )
    graph_sha256 = validate_supply_snapshot(companies, relationships, snapshot)
    return companies, pl.DataFrame(relationships), snapshot, graph_sha256


# %%
source_companies, supply_rel_df, SUPPLY_SNAPSHOT, SUPPLY_GRAPH_SHA256 = fetch_supply_relationships()
if N_COMPANIES > 0:
    source_companies = source_companies[:N_COMPANIES]
    supply_rel_df = supply_rel_df.filter(pl.col("company").is_in(source_companies))

# 显示文字：供应链图中的源公司数：`{len(source_companies)}`
print(f"Supply graph source companies: {len(source_companies)}")
# 显示文字：供应链图关系数：`{len(supply_rel_df)}`
print(f"Supply graph relationships: {len(supply_rel_df)}")
# 显示文字：快照 `{SUPPLY_SNAPSHOT_NAME}` 验证通过：SHA-256 `{SUPPLY_GRAPH_SHA256[:12]}`，提取器 `{SUPPLY_SNAPSHOT['extractor']}`，缓存 `{str(SUPPLY_SNAPSHOT['cache_content_hash'])[:12]}`
print(
    f"Snapshot {SUPPLY_SNAPSHOT_NAME} verified: sha256 {SUPPLY_GRAPH_SHA256[:12]}, "
    f"extractor {SUPPLY_SNAPSHOT['extractor']}, "
    f"cache {str(SUPPLY_SNAPSHOT['cache_content_hash'])[:12]}"
)
supply_rel_df.head(10)


# %% [markdown]
# <a id="2-build-an-in-memory-graph"></a>
#
# ## 2. 构建内存图
#
# 将 Neo4j 中的关系转为 NetworkX 图，以便在 Python 中计算中心性和依赖指标。


# %%
def build_supply_graph(
    relationships: pl.DataFrame, focal_companies: list[str]
) -> tuple[nx.MultiDiGraph, set[str]]:
    # 中文说明
    # 根据已加载的供应链关系构建有向图。
    """Build a directed graph from the loaded supply-chain relationships."""
    graph = nx.MultiDiGraph()
    focal_set = set(focal_companies)

    for company in focal_companies:
        graph.add_node(company, node_type="company", focal_company=True)

    for row in relationships.iter_rows(named=True):
        company = row["company"]
        related = row["related"]
        predicate = row["predicate"]
        if predicate == "HAS_SUPPLIER":
            node_type = "supplier"
        elif predicate == "HAS_CUSTOMER":
            node_type = "customer"
        else:
            node_type = "company"
        graph.add_node(
            related,
            node_type=graph.nodes[related]["node_type"] if related in graph else node_type,
            focal_company=related in focal_set,
        )
        if related in focal_set:
            graph.nodes[related]["focal_company"] = True
        graph.add_edge(company, related, edge_type=predicate)

    return graph, focal_set


# %%
supply_graph, focal_companies = build_supply_graph(supply_rel_df, source_companies)
# 显示文字：图已构建：`{supply_graph.number_of_nodes()}` 个节点，`{supply_graph.number_of_edges()}` 条边
print(
    f"Graph built: {supply_graph.number_of_nodes()} nodes, {supply_graph.number_of_edges()} edges"
)


# %% [markdown]
# <a id="3-load-the-real-holdings-artifacts"></a>
#
# ## 3. 加载真实持仓文件
#
# 使用第 4 章原始 13F 持仓面板创建股权持有特征并匹配公司。每项派生字段均按声明的截止时点重新计算。


# %%
def load_holdings_artifact() -> pl.DataFrame:
    # 中文说明
    # 通过 ml4t-data 加载器读取第 4 章真实持仓面板。
    """Load the real Chapter 4 holdings panel via the ml4t-data loader."""
    return load_institutional_holdings_13f()


# %%
holdings_raw_df = load_holdings_artifact()
holdings_df = holdings_raw_df.filter(pl.col("put_call").is_null())
# 显示文字：13F 持仓：原始记录 `{len(holdings_raw_df)}` 行，股票多头记录 `{len(holdings_df)}` 行
print(f"13F holdings rows: {len(holdings_raw_df)} raw, {len(holdings_df)} long-equity")


# %% [markdown]
# <a id="report-periods-and-the-as-of-date"></a>
#
# ### 报告期与数据截止日期
#
# 每条 13F 记录都有两个日期。`report_date` 是该条记录所述持仓对应的季度末，`filing_date` 是该份申报送达 EDGAR 的日期。本笔记本中，每个涉及历史时点的问题都需要这两个日期。按报告期归集管理人的持仓，可以得到可供比较的快照。该期最后一份申报送达时，完整快照才可知，按截止日期筛选时必须以此为准。
#
# 从 `report_date` 确定报告期，也省去了一种启发式推断。早期版本把相距不超过十四天的任意两个申报日期归入同一组。这会产生链式效应：只要相邻日期都相隔十四天，合并就可以无限延续。由此得到的分组标签是一个申报日期，却被用来代替数据文件中已有明确记录的季度末。
#
# 数据中出现了某个报告期，并不意味着该期数据已经完整。13F 申报在申报窗口内陆续送达，下载器会保留仅有部分机构完成申报的季度。因此，在申报季生成的数据文件中，最新报告期只包含面板内部分机构的申报。若直接纳入该期，尚未申报的机构就会被误判为已经清仓退出，导致持有人数下降、持仓市值下降、持有人更替率上升。这些表象都源于数据在申报尚未齐全时被截断。只有面板内所有机构都已提交该期申报，才将该期纳入计算。
#
# 统计申报覆盖情况时计入所有申报，包括期权申报，因为一家机构即使在某季度仅申报看跌期权和看涨期权，也确实完成了该期申报。特征计算仍只使用股票多头持仓记录。


# %%
def report_period_calendar(holdings: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 每个 SEC 报告期一行：列出最后一份申报到达的时间，以及哪些机构已申报。
    """One row per SEC report period: when its last filing arrived, and who filed."""
    return (
        holdings.group_by("report_date")
        .agg(
            pl.col("filing_date").min().alias("first_filed"),
            pl.col("filing_date").max().alias("available_from"),
            pl.col("cik").n_unique().alias("institutions"),
        )
        .sort("report_date")
    )


def complete_report_periods(periods: pl.DataFrame, panel_size: int) -> pl.DataFrame:
    # 中文说明
    # 整个机构面板均已提交申报的报告期。
    """Periods the whole institution panel has filed for."""
    return periods.filter(pl.col("institutions") == panel_size)


def public_report_periods(periods: pl.DataFrame, cutoff_date: str) -> list[date]:
    # 中文说明
    # 在这些报告期中，选出截至指定日期所有申报均已到达的期间。
    """Of those periods, the ones whose filings had all arrived by the cutoff."""
    cutoff = date.fromisoformat(cutoff_date)
    return [
        row["report_date"]
        for row in periods.iter_rows(named=True)
        if row["available_from"] <= cutoff
    ]


# %%
PANEL_SIZE = holdings_raw_df.get_column("cik").n_unique()
REPORT_PERIODS = report_period_calendar(holdings_raw_df)
COMPLETE_PERIODS = complete_report_periods(REPORT_PERIODS, PANEL_SIZE)
_partial = REPORT_PERIODS.filter(pl.col("institutions") < PANEL_SIZE)
assert not COMPLETE_PERIODS.is_empty(), (
    f"no report period carries all {PANEL_SIZE} institutions in the panel"
)
LATEST_AVAILABLE = COMPLETE_PERIODS.get_column("available_from").max().isoformat()
if not CUTOFF_DATE:
    CUTOFF_DATE = LATEST_AVAILABLE
    # 显示文字：已从数据中确定 CUTOFF_DATE：`{CUTOFF_DATE}`
    print(f"CUTOFF_DATE resolved from the artifact: {CUTOFF_DATE}")
else:
    assert CUTOFF_DATE <= LATEST_AVAILABLE, (
        f"CUTOFF_DATE {CUTOFF_DATE} is after {LATEST_AVAILABLE}, the date the newest "
        "complete report period became public. Nothing exists to answer as of then."
    )
    # 显示文字：已将 CUTOFF_DATE 手动设为 `{CUTOFF_DATE}`（数据最晚覆盖至 `{LATEST_AVAILABLE}`）
    print(f"CUTOFF_DATE overridden to {CUTOFF_DATE} (artifact reaches {LATEST_AVAILABLE})")

PUBLIC_PERIODS = public_report_periods(COMPLETE_PERIODS, CUTOFF_DATE)
assert len(PUBLIC_PERIODS) >= 2, (
    f"only {len(PUBLIC_PERIODS)} complete report period(s) are public at {CUTOFF_DATE}; "
    "the change and churn features need a prior period to compare against"
)
# 每家机构每期只计一份申报，这才能形成快照而非求和。如果把修订稿与原稿并列，下方所有计数都会出错。
_per_period = holdings_raw_df.group_by(["cik", "report_date"]).agg(
    pl.col("filing_date").n_unique().alias("filing_dates")
)
assert _per_period.filter(pl.col("filing_dates") > 1).is_empty(), (
    "an institution filed more than once for the same report period"
)
# 显示文字：机构面板：`{PANEL_SIZE}`
print(f"Institution panel: {PANEL_SIZE}")
print(REPORT_PERIODS)
# 显示文字：因覆盖不完整而排除的报告期：`{_partial.height}`
print(f"Periods dropped for incomplete coverage: {_partial.height}")
# 显示文字：截至 `{CUTOFF_DATE}` 已公开的报告期：`{[p.isoformat() for p in PUBLIC_PERIODS]}`
print(f"Report periods public at {CUTOFF_DATE}: {[p.isoformat() for p in PUBLIC_PERIODS]}")


# %% [markdown]
# <a id="the-coverage-gate-exercised"></a>
#
# ### 实际检验覆盖完整性的筛选规则
#
# 磁盘文件中的每个报告期都完整，因此筛选规则在原数据上不会排除任何一期，就算写错也可能看不出来。刻意移除一家机构最新一期的申报，即可复现申报季中途下载的情形，此时报告期日历必须将该期排除。

# %%
_held_back = holdings_raw_df.get_column("cik").unique().sort().first()
# 应从当前筛选已接纳的最新报告期移除申报。若数据本来就处于申报季中途，它会与数据文件中出现的最新报告期不同；从已经排除的期间再移除一份申报，无法验证规则是否有效。
_target_period = COMPLETE_PERIODS.get_column("report_date").max()
_mid_season = holdings_raw_df.filter(
    ~((pl.col("cik") == _held_back) & (pl.col("report_date") == _target_period))
)
_mid_season_periods = (
    complete_report_periods(report_period_calendar(_mid_season), PANEL_SIZE)
    .get_column("report_date")
    .to_list()
)
assert _target_period not in _mid_season_periods, (
    f"a period missing {_held_back} was still admitted as complete"
)
assert len(_mid_season_periods) == len(COMPLETE_PERIODS) - 1, (
    "withholding one filing changed more than the period it was withheld from"
)
# 显示文字：从 `{_target_period.isoformat()}` 期移除机构 `{_held_back}` 的申报后，该期被排除，剩余 `{len(_mid_season_periods)}` 个完整期间
print(
    f"With institution {_held_back} withheld from {_target_period.isoformat()}, that "
    f"period is excluded and {len(_mid_season_periods)} complete periods remain"
)


# %% [markdown]
# <a id="4-match-the-two-graphs"></a>
#
# ## 4. 匹配两张图
#
# 用规范化的发行人名称将供应链公司与持仓证券范围连接。跨图特征因而只覆盖确实同时存在于两份真实数据中的名称。


# %% [markdown]
# 优先采用规范化名称的精确匹配。仅当所有前缀匹配候选均指向同一个 CUSIP 时才接受前缀匹配；存在歧义就保留为缺失。


# %%
def resolve_company_match(
    entity: str,
    stock_records: list[dict[str, str]],
    by_norm: dict[str, list[dict[str, str]]],
) -> tuple[dict[str, str] | None, str, int]:
    # 中文说明
    # 以保守规则解析单家公司并报告匹配决定。
    """Resolve one company conservatively and report the decision."""
    norm = normalize_name(entity)
    exact = by_norm.get(norm, [])
    candidates = exact or [
        record
        for record in stock_records
        if record["norm"] and (record["norm"].startswith(norm) or norm.startswith(record["norm"]))
    ]
    candidate_cusips = sorted({record["cusip"] for record in candidates})
    match = candidates[0] if len(candidate_cusips) == 1 else None
    if match and exact:
        method = "exact"
    elif match:
        method = "unique_prefix"
    elif candidates:
        method = "ambiguous"
    else:
        method = "unmatched"
    return match, method, len(candidate_cusips)


# %% [markdown]
# 可供查找的候选本身也受截止时点限制：指定日期之后才首次出现的发行人不能作为映射候选。


# %%
def build_company_mapping(
    companies: list[str], holdings: pl.DataFrame, cutoff_date: str
) -> pl.DataFrame:
    # 中文说明
    # 将供应链公司映射到截止时点可知的持仓发行人。
    """Map supply companies to cutoff-safe holdings issuers."""
    cutoff = pl.lit(cutoff_date).str.to_date()
    issuer_lookup = (
        holdings.filter(pl.col("filing_date") <= cutoff)
        .select(["cusip", "issuer"])
        .unique()
        .rename({"issuer": "issuer_name"})
        .with_columns(
            pl.col("issuer_name").map_elements(normalize_name, return_dtype=pl.String).alias("norm")
        )
        .sort(["norm", "cusip", "issuer_name"])
    )
    stock_records = issuer_lookup.to_dicts()
    by_norm: dict[str, list[dict[str, str]]] = {}
    for record in stock_records:
        if record["norm"]:
            by_norm.setdefault(record["norm"], []).append(record)

    records = []
    for entity in companies:
        match, method, candidate_count = resolve_company_match(entity, stock_records, by_norm)
        records.append(
            {
                "entity": entity,
                "cusip": match["cusip"] if match else None,
                "issuer_name": match["issuer_name"] if match else None,
                "match_method": method,
                "candidate_count": candidate_count,
            }
        )
    return pl.DataFrame(records).sort("entity")


# %%
company_mapping = build_company_mapping(source_companies, holdings_df, CUTOFF_DATE)
matched_companies = company_mapping.filter(pl.col("cusip").is_not_null())
# 显示文字：跨图匹配：`{len(company_mapping)}` 家供应链公司中有 `{len(matched_companies)}` 家匹配
print(f"Cross-graph matches: {len(matched_companies)} of {len(company_mapping)} supply companies")
print(company_mapping.group_by("match_method").len().sort("match_method"))
company_mapping


# %% [markdown]
# <a id="5-supply-graph-features"></a>
#
# ## 5. 供应链图特征
#
# 直接从真实供应链图计算结构性特征。


# %%
def compute_topology_features(graph: nx.MultiDiGraph, companies: list[str]) -> pl.DataFrame:
    # 中文说明
    # 对目标公司计算中心性与度数特征。
    """Compute centrality and degree features for the focal companies."""
    if not companies:
        return pl.DataFrame({"entity": []})

    simple_graph = nx.DiGraph(graph)
    undirected = simple_graph.to_undirected()
    pagerank = nx.pagerank(simple_graph.reverse(copy=True), alpha=0.85)
    betweenness = nx.betweenness_centrality(undirected)
    clustering = nx.clustering(undirected)
    in_degree = dict(simple_graph.in_degree())
    out_degree = dict(simple_graph.out_degree())

    return pl.DataFrame(
        {
            "entity": companies,
            "pagerank": [pagerank.get(company, 0.0) for company in companies],
            "betweenness": [betweenness.get(company, 0.0) for company in companies],
            "clustering": [float(clustering.get(company, 0.0)) for company in companies],
            "in_degree": [in_degree.get(company, 0) for company in companies],
            "out_degree": [out_degree.get(company, 0) for company in companies],
        }
    )


# %% [markdown]
# <a id="edge-type-neighbors"></a>
#
# ### 按边类型选邻居
#
# 辅助函数返回某公司指定关系类型的出向邻居（供应商、竞争者或客户），供依赖关系计数特征使用。


# %%
def _outgoing_targets(graph: nx.MultiDiGraph, company: str, edge_type: str) -> list[str]:
    # 中文说明
    # 返回经指定类型边连接的邻居节点。
    """Return neighbor nodes connected by a specific edge type."""
    return [
        target
        for _, target, attrs in graph.out_edges(company, data=True)
        if attrs.get("edge_type") == edge_type
    ]


# %% [markdown]
# <a id="supply-chain-dependency-features"></a>
#
# ### 供应链依赖特征
#
# 计算各公司的供应商、竞争者及客户数量，并衡量集中程度，包括多少供应商与同行共享、多少属于独家来源，以及与分散程度成反比的依赖评分。


# %%
def compute_supply_chain_features(graph: nx.MultiDiGraph, companies: list[str]) -> pl.DataFrame:
    # 中文说明
    # 计算依赖程度与各类关系计数特征。
    """Compute dependency and relationship-count features."""
    records = []
    for company in companies:
        suppliers = _outgoing_targets(graph, company, "HAS_SUPPLIER")
        competitors = _outgoing_targets(graph, company, "COMPETES_WITH")
        customers = _outgoing_targets(graph, company, "HAS_CUSTOMER")

        supplier_customer_counts = [
            sum(
                attrs.get("edge_type") == "HAS_SUPPLIER"
                for _, _, attrs in graph.in_edges(supplier, data=True)
            )
            for supplier in suppliers
        ]
        shared_suppliers = sum(count > 1 for count in supplier_customer_counts)
        single_source_suppliers = sum(count <= 1 for count in supplier_customer_counts)
        supplier_dependency_score = float(
            np.mean([1 / count for count in supplier_customer_counts]) if suppliers else 0.0
        )
        supplier_overlap_ratio = shared_suppliers / len(suppliers) if suppliers else 0.0

        records.append(
            {
                "entity": company,
                "n_suppliers": len(suppliers),
                "n_competitors": len(competitors),
                "n_customers": len(customers),
                "shared_supplier_count": shared_suppliers,
                "single_source_count": single_source_suppliers,
                "supplier_overlap_ratio": supplier_overlap_ratio,
                "supplier_dependency_score": supplier_dependency_score,
            }
        )

    return pl.DataFrame(records)


# %%
topology_df = compute_topology_features(supply_graph, source_companies)
supply_features_df = compute_supply_chain_features(supply_graph, source_companies)
# 显示文字：拓扑特征：
print("Topology features:")
print(topology_df)
# 显示文字：供应链特征：
print("\nSupply-chain features:")
print(supply_features_df)


# %% [markdown]
# <a id="6-holdings-features"></a>
#
# ## 6. 持仓特征
#
# 对供应链图与 13F 数据中重叠的公司，汇总真实持仓，得到拥挤与集中度特征。拥挤度与共同持仓均来自截至 `CUTOFF_DATE` 已完全公开的最新报告期，是在该历史时点可用于交易的快照，避免跨季相加。（第 8 节的供应链时序特征保持为显式的零基线，因为供应链图仅生成了一份快照。）


# %%
def build_holdings_snapshots(
    holdings: pl.DataFrame, public_periods: list[date]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 对最近两个已公开报告期，返回每家机构的持仓。
    """Return every institution's positions for the two newest public report periods."""
    latest_period, prior_period = public_periods[-1], public_periods[-2]
    aggregation = [
        pl.max("filing_date").alias("filing_date"),
        pl.sum("value_thousands").alias("value_thousands"),
        pl.sum("shares").alias("shares"),
    ]
    latest = (
        holdings.filter(pl.col("report_date") == latest_period)
        .group_by(["cik", "cusip", "issuer"])
        .agg(aggregation)
    )
    prior = (
        holdings.filter(pl.col("report_date") == prior_period)
        .group_by(["cik", "cusip", "issuer"])
        .agg(aggregation)
    )
    return latest, prior


# %% [markdown]
# 分别汇总最新一期及前一期快照。由此产生遵守截止时点的持有人覆盖面、集中度和持仓市值变化字段。
#
# `inst_coverage_pct` 以面板内机构总数为分母，因此该特征的可取值数是机构数加一，本质上是持有人数的另一种刻度。`crowding_score` 将同一个持有人数除以各证券持有人数的中位数，本质上还是该计数。输出两者时同时注明分母，避免把它们误当作连续测量值。
#
# 分母是机构面板总数，基于全部申报计数。若只从股票多头记录计数，某个管理人在该期仅申报期权时，分母便会缩小。此时其他机构共同持有的某只股票，可能被误认为获得全部面板覆盖。


# %%
def compute_stock_ownership_stats(
    latest_positions: pl.DataFrame, prior_positions: pl.DataFrame, panel_size: int
) -> pl.DataFrame:
    # 中文说明
    # 汇总指定历史时点的股票持有统计量。
    """Aggregate point-in-time stock ownership statistics."""
    long_equity_filers = latest_positions.get_column("cik").n_unique()
    # 显示文字：面板内机构：`{panel_size}`；最新公开报告期申报股票多头的机构：`{long_equity_filers}`
    print(
        f"Institution panel: {panel_size}; reporting long equity in the latest "
        f"public period: {long_equity_filers}"
    )
    latest_stats = latest_positions.group_by("cusip").agg(
        pl.col("cik").n_unique().alias("n_holders"),
        pl.col("value_thousands").sum().alias("total_value_thousands"),
        pl.col("value_thousands").max().alias("max_holder_value_thousands"),
        ((pl.col("value_thousands") / pl.col("value_thousands").sum()).pow(2).sum()).alias(
            "ownership_hhi"
        ),
    )
    prior_values = prior_positions.group_by("cusip").agg(
        pl.col("value_thousands").sum().alias("prior_value_thousands")
    )
    return latest_stats.join(prior_values, on="cusip", how="left").with_columns(
        (pl.col("n_holders") / panel_size).alias("inst_coverage_pct"),
        (pl.col("total_value_thousands") - pl.col("prior_value_thousands")).alias(
            "inst_value_change"
        ),
        pl.when(pl.col("prior_value_thousands") > 0)
        .then(
            100
            * (pl.col("total_value_thousands") - pl.col("prior_value_thousands"))
            / pl.col("prior_value_thousands")
        )
        .otherwise(None)
        .alias("inst_pct_change"),
    )


# %% [markdown]
# 将证券级字段映射回图谱公司。未匹配公司的记录在此缺席，因此最终左连接后仍为空值。


# %%
def compute_crowding_features(
    holdings: pl.DataFrame,
    mapping: pl.DataFrame,
    public_periods: list[date],
    panel_size: int,
) -> pl.DataFrame:
    # 中文说明
    # 计算指定时点的持仓集中度及候选拥挤度代理指标。
    """Compute point-in-time ownership concentration and candidate crowding proxies."""
    matched = mapping.filter(pl.col("cusip").is_not_null())
    if matched.is_empty():
        return pl.DataFrame({"entity": []})

    latest_positions, prior_positions = build_holdings_snapshots(holdings, public_periods)
    stock_stats = compute_stock_ownership_stats(latest_positions, prior_positions, panel_size)
    median_holders = stock_stats.get_column("n_holders").median() or 1.0
    # 显示文字：各只被持有证券的持有人数中位数：`{median_holders}`
    print(f"Median holders across held securities: {median_holders}")

    crowding = (
        matched.join(stock_stats, on="cusip", how="left")
        .with_columns(
            (pl.col("n_holders") / median_holders).alias("crowding_score"),
            (pl.col("max_holder_value_thousands") / pl.col("total_value_thousands")).alias(
                "top_holder_pct"
            ),
        )
        .select(
            [
                "entity",
                "cusip",
                "issuer_name",
                "n_holders",
                "crowding_score",
                "top_holder_pct",
                "ownership_hhi",
                "inst_coverage_pct",
                "inst_value_change",
                "inst_pct_change",
            ]
        )
    )
    return crowding


# %%
crowding_df = compute_crowding_features(holdings_df, company_mapping, PUBLIC_PERIODS, PANEL_SIZE)
# 显示文字：拥挤度特征：
print("Crowding features:")
crowding_df


# %% [markdown]
# <a id="the-coverage-denominator-exercised"></a>
#
# ### 实际检验覆盖率分母
#
# 本文件中每个管理人在每一期都申报了股票多头，因此直接用现有数据看不出“全部面板”与“有多头申报者”的区别。移除某个管理人的多头记录，复现其当期只申报衍生品的情况，并检查两点：覆盖率是否仍除以完整面板数，以及若错用有多头申报者数，是否确实会得到不同答案。

# %%
_probe_latest, _probe_prior = build_holdings_snapshots(holdings_df, PUBLIC_PERIODS)
_derivatives_only = _probe_latest.get_column("cik").unique().sort().first()
_thin_latest = _probe_latest.filter(pl.col("cik") != _derivatives_only)
_thin_filers = _thin_latest.get_column("cik").n_unique()
_thin_stats = compute_stock_ownership_stats(_thin_latest, _probe_prior, PANEL_SIZE)
_row = _thin_stats.sort(["n_holders", "cusip"], descending=[True, False]).row(0, named=True)
if _row["inst_coverage_pct"] != _row["n_holders"] / PANEL_SIZE:
    raise RuntimeError("inst_coverage_pct is not dividing by the institution panel")
if _row["n_holders"] / _thin_filers == _row["inst_coverage_pct"]:
    raise RuntimeError(
        "withholding one manager did not change the long-equity filer count, so this "
        "check cannot tell the two denominators apart"
    )
# 显示文字：若 `{_derivatives_only}` 未申报股票多头，切片中出现 `{PANEL_SIZE}` 名管理人中的 `{_thin_filers}` 名。持有人数最多的证券按完整面板计算覆盖率为 `{_row['inst_coverage_pct']:.1%}`，按有多头的申报者计算则为 `{_row['n_holders'] / _thin_filers:.1%}`
print(
    f"With {_derivatives_only} reporting no long equity, {_thin_filers} of {PANEL_SIZE} "
    f"managers appear in the slice; the most widely held security reads "
    f"{_row['inst_coverage_pct']:.1%} against the panel and "
    f"{_row['n_holders'] / _thin_filers:.1%} against the filers"
)


# %% [markdown]
# <a id="7-co-ownership-similarity"></a>
#
# ## 7. 共同持仓相似度
#
# 对同时出现在两份数据中的证券，衡量其机构持有人之间的重合程度。


# %%
def build_holder_sets(
    latest_positions: pl.DataFrame, matched_cusips: list[str]
) -> dict[str, set[str]]:
    # 中文说明
    # 返回已匹配证券各自的持有人 CIK 集合。
    """Return holder CIK sets for matched securities."""
    holders_by_cusip: dict[str, set[str]] = {}
    matched_positions = latest_positions.filter(pl.col("cusip").is_in(matched_cusips))
    rows = matched_positions.group_by("cusip").agg(pl.col("cik")).sort("cusip")
    for row in rows.iter_rows(named=True):
        holders_by_cusip[row["cusip"]] = set(row["cik"])
    return holders_by_cusip


# %% [markdown]
# 在去重后的已匹配 CUSIP 范围内计算 Jaccard 重叠程度。同一证券在图中即使有多个别名，也不会重复计为比较对象。


# %%
def summarize_coownership(
    cusip: str, holders_by_cusip: dict[str, set[str]], matched_cusips: list[str]
) -> tuple[float, int]:
    # 中文说明
    # 汇总一只证券与其他已匹配证券的持有人重叠情况。
    """Summarize one security's overlap with matched peers."""
    holders = holders_by_cusip.get(cusip, set())
    jaccards = []
    for peer_cusip in matched_cusips:
        if peer_cusip == cusip:
            continue
        peer_holders = holders_by_cusip.get(peer_cusip, set())
        union = len(holders | peer_holders)
        jaccards.append(len(holders & peer_holders) / union if union else 0.0)
    average = float(np.mean(jaccards)) if jaccards else 0.0
    return average, sum(value > 0.5 for value in jaccards)


# %% [markdown]
# 每个已匹配的图实体都使用同一组对照证券。实体别名只作为图中的不同行保留，不会重复纳入比较对象。


# %%
def compute_coownership_similarity(
    holdings: pl.DataFrame, mapping: pl.DataFrame, public_periods: list[date]
) -> pl.DataFrame:
    # 中文说明
    # 在指定历史时点上计算已匹配证券范围中的 Jaccard 共同持仓相似度。
    #
    # 持有人集合来自截止时已公开的最新报告期，与拥挤度特征保持一致，避免从无日期的关系边表读取。因此相似度反映单一的、当时可交易的持仓快照。
    """Compute Jaccard co-ownership across the matched universe, point-in-time.

    Holder sets come from the newest report period public at the cutoff
    (consistent with the crowding features), not from an undated edge table, so
    the similarity reflects a single tradable ownership snapshot.
    """
    matched = mapping.filter(pl.col("cusip").is_not_null()).select(["entity", "cusip"])
    if matched.height <= 1:
        return pl.DataFrame(
            [
                {
                    "entity": row["entity"],
                    "avg_coownership_jaccard": 0.0,
                    "n_similar_stocks": 0,
                }
                for row in matched.iter_rows(named=True)
            ]
        )

    matched_cusips = matched.get_column("cusip").unique().sort().to_list()
    latest_positions, _ = build_holdings_snapshots(holdings, public_periods)
    holders_by_cusip = build_holder_sets(latest_positions, matched_cusips)

    records = []
    for row in matched.iter_rows(named=True):
        average, similar_count = summarize_coownership(
            row["cusip"], holders_by_cusip, matched_cusips
        )
        records.append(
            {
                "entity": row["entity"],
                "avg_coownership_jaccard": average,
                "n_similar_stocks": similar_count,
            }
        )

    return pl.DataFrame(records)


# %%
similarity_df = compute_coownership_similarity(holdings_df, company_mapping, PUBLIC_PERIODS)
# 显示文字：共同持仓相似度：
print("Co-ownership similarity:")
similarity_df


# %% [markdown]
# <a id="8-temporal-features"></a>
#
# ## 8. 时序特征
#
# 已准备的供应链图仍只有一次提取快照，所以供应网络字段（`relationship_churn`、`centrality_momentum`、`supplier_change`）维持明确的零基线。机构持仓图则覆盖多个季度报告期，可据此对每个实体计算跨期持有人变动特征。使用的期间必须在 `CUTOFF_DATE` 时已经公开，`PUBLIC_PERIODS` 已经保存这些期间。

# %% [markdown]
# <a id="ownership-temporal-features"></a>
#
# ### 持股结构的时序特征
#
# 对每个已匹配实体，在已公开报告期间计算三项指标：
#
# - `ownership_churn`：1 减去相邻报告期持有人集合 Jaccard 相似度的平均值（越高表示机构持有人更替越频繁）。
# - `position_value_cv`：各期申报持仓总市值的变异系数（越高表示以金额计的持仓波动越大）。
# - `new_holders_recent`：最新一期出现、前一期没有的 CIK 数量，即新增机构持有人的原始计数。


# %%
def build_vintage_snapshots(
    holdings: pl.DataFrame, periods: list[date], cusips: list[str]
) -> tuple[dict[date, dict[str, set[str]]], dict[date, dict[str, float]]]:
    # 中文说明
    # 按报告期返回每个 CUSIP 的持有人集合和申报总市值。
    """Per report period, return the per-cusip holder set and total reported value."""
    holders_per_period: dict[date, dict[str, set[str]]] = {}
    value_per_period: dict[date, dict[str, float]] = {}
    for period in periods:
        snapshot = holdings.filter(pl.col("report_date") == period).filter(
            pl.col("cusip").is_in(cusips)
        )
        holders: dict[str, set[str]] = {}
        values: dict[str, float] = {}
        for row in (
            snapshot.group_by("cusip")
            .agg([pl.col("cik"), pl.col("value_thousands").sum().alias("total_value")])
            .iter_rows(named=True)
        ):
            holders[row["cusip"]] = set(row["cik"])
            values[row["cusip"]] = float(row["total_value"] or 0.0)
        holders_per_period[period] = holders
        value_per_period[period] = values
    return holders_per_period, value_per_period


# %% [markdown]
# 逐证券汇总，使相邻期间对照、市值变异及最新持有人计算清晰可见，并可分别测试。


# %%
def summarize_ownership_history(
    cusip: str,
    vintage_dates: list[date],
    holders_per_vintage: dict[date, dict[str, set[str]]],
    value_per_vintage: dict[date, dict[str, float]],
) -> dict[str, float | int]:
    # 中文说明
    # 汇总单只证券的机构持有历史。
    """Summarize one security's ownership history."""
    jaccards = []
    for earlier, later in zip(vintage_dates, vintage_dates[1:], strict=False):
        earlier_holders = holders_per_vintage[earlier].get(cusip, set())
        later_holders = holders_per_vintage[later].get(cusip, set())
        union = len(earlier_holders | later_holders)
        jaccards.append(len(earlier_holders & later_holders) / union if union else 0.0)
    values = [value_per_vintage[vintage].get(cusip, 0.0) for vintage in vintage_dates]
    mean_value = float(np.mean(values))
    latest_holders = holders_per_vintage[vintage_dates[-1]].get(cusip, set())
    prior_holders = holders_per_vintage[vintage_dates[-2]].get(cusip, set())
    return {
        "ownership_churn": float(1.0 - np.mean(jaccards)) if jaccards else 0.0,
        "position_value_cv": float(np.std(values)) / mean_value if mean_value > 0 else 0.0,
        "new_holders_recent": len(latest_holders - prior_holders),
    }


# %% [markdown]
# 对每个匹配到的图实体使用同样的历史汇总。未匹配实体刻意不生成记录，最终左连接后保持为空。


# %%
def compute_ownership_temporal_features(
    holdings: pl.DataFrame, mapping: pl.DataFrame, vintage_dates: list[date]
) -> pl.DataFrame:
    # 中文说明
    # 跨报告期计算各实体的机构持有人变动指标。
    """Compute per-entity ownership churn metrics across report periods."""
    matched = mapping.filter(pl.col("cusip").is_not_null()).select(["entity", "cusip"])
    if len(vintage_dates) < 2:
        return pl.DataFrame(
            [
                {
                    "entity": row["entity"],
                    "ownership_churn": 0.0,
                    "position_value_cv": 0.0,
                    "new_holders_recent": 0,
                }
                for row in matched.iter_rows(named=True)
            ]
        )

    matched_cusips = matched.get_column("cusip").to_list()
    holders_per_vintage, value_per_vintage = build_vintage_snapshots(
        holdings, vintage_dates, matched_cusips
    )

    sorted_vintages = sorted(vintage_dates)
    records = []
    for row in matched.iter_rows(named=True):
        records.append(
            {
                "entity": row["entity"],
                **summarize_ownership_history(
                    row["cusip"],
                    sorted_vintages,
                    holders_per_vintage,
                    value_per_vintage,
                ),
            }
        )
    return pl.DataFrame(records)


# %% [markdown]
# 将持有历史连接到单版本供应图的显式零基线，同时保留未匹配到机构持仓的公司空值。


# %%
def compute_temporal_features(
    companies: list[str],
    holdings: pl.DataFrame | None = None,
    mapping: pl.DataFrame | None = None,
    public_periods: list[date] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 合并供应链的零基线字段与按报告期计算的持有人更替指标。
    #
    # 由于供应链图只有单次快照，其时序列保持为零；机构持有特征则由截至指定日期已公开的报告期数据填充。
    """Combine supply-chain zero-baseline columns with report-period ownership churn.

    Supply-chain temporal columns stay zero because the supply graph is a single
    snapshot; ownership columns populate from the report periods that were public
    at the declared cutoff.
    """
    base = pl.DataFrame(
        [
            {
                "entity": company,
                "relationship_churn": 0.0,
                "centrality_momentum": 0.0,
                "supplier_change": 0,
            }
            for company in companies
        ]
    )
    if holdings is None or mapping is None or public_periods is None:
        return base.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("ownership_churn"),
            pl.lit(None, dtype=pl.Float64).alias("position_value_cv"),
            pl.lit(None, dtype=pl.Int64).alias("new_holders_recent"),
        )

    ownership = compute_ownership_temporal_features(holdings, mapping, public_periods)
    return base.join(ownership, on="entity", how="left")


# %%
temporal_df = compute_temporal_features(
    source_companies, holdings=holdings_df, mapping=company_mapping, public_periods=PUBLIC_PERIODS
)
# 显示文字：时序特征：
print("Temporal features:")
temporal_df


# %% [markdown]
# <a id="9-cross-graph-features"></a>
#
# ## 9. 跨图特征
#
# 将供应链结构与机构持股指标结合。这些定义透明的交互项是供下游检验的候选代理变量，不能将其解读为经实测得出的因果或预测风险估计值。


# %%
def compute_cross_graph_features(
    topology: pl.DataFrame, supply_features: pl.DataFrame, crowding: pl.DataFrame
) -> pl.DataFrame:
    # 中文说明
    # 创建同时使用两个真实数据集的交互项。
    """Create interaction terms that span the two real datasets."""
    combined = topology.join(supply_features, on="entity", how="left").join(
        crowding, on="entity", how="left"
    )
    return combined.select(
        [
            "entity",
            (pl.col("supplier_overlap_ratio") * pl.col("crowding_score")).alias(
                "supply_chain_crowding"
            ),
            (pl.col("supplier_dependency_score") * pl.col("ownership_hhi")).alias(
                "concentrated_dependency_risk"
            ),
            (pl.col("betweenness") * pl.col("n_holders")).alias("systemic_exposure"),
            (pl.col("n_customers") * pl.col("top_holder_pct")).alias("customer_concentration_risk"),
        ]
    )


# %%
cross_graph_df = compute_cross_graph_features(topology_df, supply_features_df, crowding_df)
# 显示文字：跨图特征：
print("Cross-graph features:")
cross_graph_df


# %% [markdown]
# <a id="10-build-the-complete-feature-matrix"></a>
#
# ## 10. 构建完整特征矩阵


# %%
def build_complete_feature_matrix(
    companies: list[str],
    topology: pl.DataFrame,
    supply_features: pl.DataFrame,
    crowding: pl.DataFrame,
    similarity: pl.DataFrame,
    temporal: pl.DataFrame,
    cross_graph: pl.DataFrame,
) -> pl.DataFrame:
    # 中文说明
    # 将所有特征合并为一张公司层面的矩阵。
    """Combine all features into a single company-level matrix."""
    features = pl.DataFrame({"entity": companies})
    for frame in [topology, supply_features, crowding, similarity, temporal, cross_graph]:
        features = features.join(frame, on="entity", how="left")
    for column in ["cusip", "issuer_name"]:
        if column not in features.columns:
            features = features.with_columns(pl.lit(None).alias(column))
    ordered = ["entity", "cusip", "issuer_name"]
    ordered.extend(column for column in features.columns if column not in ordered)
    return features.select(ordered).sort("entity")


# %%
all_features = build_complete_feature_matrix(
    source_companies,
    topology_df,
    supply_features_df,
    crowding_df,
    similarity_df,
    temporal_df,
    cross_graph_df,
)

# 显示文字：完整特征矩阵形状：`{all_features.shape}`
print(f"Complete feature matrix shape: {all_features.shape}")
all_features.head(10)


# %% [markdown]
# <a id="11-feature-diagnostics"></a>
#
# ## 11. 特征诊断


# %% [markdown]
# 每个特征族明确列出所属列名。旧代码按位置切分列清单，矩阵发生变化时不会报错：在前面增删一列或调整列序，所有特征族的标签就可能悄然错位。下面的断言使显式列名真正发挥作用，它会发现特征族不再完整覆盖矩阵的情形，而按位置切片容易掩盖这个问题。

# %%
numeric_cols = [
    column for column in all_features.columns if column not in {"entity", "cusip", "issuer_name"}
]
feature_families = {
    "topology": ["pagerank", "betweenness", "clustering", "in_degree", "out_degree"],
    "supply": [
        "n_suppliers",
        "n_competitors",
        "n_customers",
        "shared_supplier_count",
        "single_source_count",
        "supplier_overlap_ratio",
        "supplier_dependency_score",
    ],
    "holdings": [
        "n_holders",
        "crowding_score",
        "top_holder_pct",
        "ownership_hhi",
        "inst_coverage_pct",
        "inst_value_change",
        "inst_pct_change",
        "avg_coownership_jaccard",
        "n_similar_stocks",
    ],
    "temporal": [
        "relationship_churn",
        "centrality_momentum",
        "supplier_change",
        "ownership_churn",
        "position_value_cv",
        "new_holders_recent",
    ],
    "cross_graph": [
        "supply_chain_crowding",
        "concentrated_dependency_risk",
        "systemic_exposure",
        "customer_concentration_risk",
    ],
}
_assigned = [column for columns in feature_families.values() for column in columns]
assert len(_assigned) == len(set(_assigned)), "a column is claimed by two families"
assert set(_assigned) == set(numeric_cols), (
    "the feature families no longer cover the matrix: "
    f"unassigned {sorted(set(numeric_cols) - set(_assigned))}, "
    f"missing from the matrix {sorted(set(_assigned) - set(numeric_cols))}"
)
coverage_summary = pl.DataFrame(
    [
        {
            "feature_family": family,
            "feature_count": len(columns),
            "complete_companies": all_features.select(columns).drop_nulls().height,
        }
        for family, columns in feature_families.items()
    ]
)
coverage_summary

# %% [markdown]
# 在拟合下游模型前，两两相关性可揭示重复信息较多的候选特征。每个系数只用该特征对均有观测的公司计算。

# %%
correlation_records = []
for i, left in enumerate(numeric_cols):
    for right in numeric_cols[i + 1 :]:
        pair = all_features.select([left, right]).drop_nulls()
        if pair.height < 2:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            correlation = np.corrcoef(pair.get_column(left), pair.get_column(right))[0, 1]
        if np.isfinite(correlation):
            correlation_records.append(
                {
                    "left_feature": left,
                    "right_feature": right,
                    "correlation": float(correlation),
                    "observations": pair.height,
                }
            )

top_correlations = (
    pl.DataFrame(correlation_records)
    .with_columns(pl.col("correlation").abs().alias("absolute_correlation"))
    .sort(
        ["absolute_correlation", "left_feature", "right_feature"], descending=[True, False, False]
    )
    .head(10)
)
top_correlations

# %% [markdown]
# <a id="feature-heatmap"></a>
#
# ### 特征热力图
#
# 选取少量易解读的列，以及至少某一列的标准化偏离幅度最大的完整证券特征记录。只有在此诊断中，才对同一 CUSIP 的图谱别名取平均；行标签随筛选后的数据同步保留。
#
# 行是按图中要展示的同一数值挑选出来的，所以出现极端单元格是选择机制的必然结果，其绝对幅度本身不构成发现。图形用来观察极端值集中在哪些列，以及同一公司是否在多列同时极端。

# %%
diagnostic_cols = [
    "pagerank",
    "betweenness",
    "n_suppliers",
    "n_competitors",
    "supplier_overlap_ratio",
    "supplier_dependency_score",
    "n_holders",
    "ownership_hhi",
    "avg_coownership_jaccard",
    "ownership_churn",
    "supply_chain_crowding",
    "systemic_exposure",
]
heatmap_frame = (
    all_features.filter(pl.col("cusip").is_not_null())
    .with_columns(pl.col("issuer_name").str.replace_all(r"\s+", " ").str.strip_chars())
    .group_by(["cusip", "issuer_name"])
    .agg([pl.col(column).mean().alias(column) for column in diagnostic_cols])
    .rename({"issuer_name": "entity"})
    .select(["entity", *diagnostic_cols])
    .drop_nulls()
    .sort("entity")
)
heatmap_data = heatmap_frame.select(diagnostic_cols).to_numpy()
feature_std = heatmap_data.std(axis=0)
feature_std[feature_std == 0] = 1.0
heatmap_z = (heatmap_data - heatmap_data.mean(axis=0)) / feature_std
row_score = np.abs(heatmap_z).max(axis=1)
HEATMAP_ROWS = 20
row_order = np.argsort(row_score, kind="stable")[-HEATMAP_ROWS:][::-1]
plot_data = heatmap_z[row_order]
plot_entities = np.asarray(heatmap_frame.get_column("entity"))[row_order]
extreme_row, extreme_col = np.unravel_index(np.abs(plot_data).argmax(), plot_data.shape)

# %% [markdown]
# 用对称的 ML4T 发散色标绘制筛选后的矩阵。标题报告图中可见的最大标准化偏离。

# %%
fig, ax = plt.subplots(figsize=(12, 8), constrained_layout=True)
diverging_cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
image = ax.imshow(
    plot_data,
    aspect="auto",
    cmap=diverging_cmap,
    interpolation="nearest",
    vmin=-np.abs(plot_data).max(),
    vmax=np.abs(plot_data).max(),
)
ax.set_yticks(range(len(plot_entities)))
ax.set_yticklabels(plot_entities, fontsize=8)
ax.set_xticks(range(len(diagnostic_cols)))
ax.set_xticklabels(diagnostic_cols, fontsize=8, rotation=45, ha="right")
# 显示文字：图谱与持股结构特征
ax.set_xlabel("Graph and ownership feature")
# 显示文字：公司（`{heatmap_frame.height}` 份完整特征记录中的 `{len(plot_entities)}` 份）
ax.set_ylabel(f"Company ({len(plot_entities)} of {heatmap_frame.height} complete profiles)")
# 显示文字：标准化图谱与持股特征：偏离最大的公司
# 显示文字：按各行中任一列的最大偏离幅度排序
add_message_title(
    ax,
    "Standardized graph and ownership features, most deviant profiles",
    subtitle="rows ranked by their largest deviation on any one column",
)
# 显示文字：标准化数值（z 分数）
fig.colorbar(image, ax=ax, shrink=0.8, label="Standardized value (z-score)")
# 显示文字：热力图展示 `{len(plot_entities)}` 家公司的 `{len(diagnostic_cols)}` 项标准化特征，发散色标以零为中心。各行按最大绝对偏离排序，最上方的 `{plot_entities[extreme_row]}` 因此包含全图最极端的单元格：`{diagnostic_cols[extreme_col]}` 为 `{plot_data[extreme_row, extreme_col]:+.1f}` 个标准差。`{plot_data.size}` 格中有 `{int((np.abs(plot_data) >= 2).sum())}` 格偏离达到或超过两个标准差，其余格子的正负颜色都较浅。
show_with_alt(
    fig,
    f"A heatmap of {len(diagnostic_cols)} standardized features across "
    f"{len(plot_entities)} companies, on a diverging scale centred at zero. Rows are "
    f"ordered by their largest absolute deviation, so {plot_entities[extreme_row]} at "
    f"the top carries the strongest cell, {diagnostic_cols[extreme_col]} at "
    f"{plot_data[extreme_row, extreme_col]:+.1f}z. "
    f"{int((np.abs(plot_data) >= 2).sum())} of the {plot_data.size} cells reach two "
    "standard deviations or more; the rest are pale, in both directions.",
)

# %% [markdown]
# 将来自图谱的列（PageRank、介数中心性）与 13F 持仓列（n_holders、ownership_hhi）放在同一行，可将运营结构与股票持有情况并置，任何一个单独来源都做不到。本篇没有衡量交互项的预测价值，且图中的行是按极端程度选出的，因此这幅图也回答不了是否具有预测力。

# %% [markdown]
# <a id="12-persist-outputs"></a>
#
# ## 12. 持久化输出


# %% # compliance: skip cell_size
FEATURE_METADATA = {
    "pagerank": {
        "category": "topology",
        "interpretation": "Graph centrality in the supply network",
    },
    "betweenness": {"category": "topology", "interpretation": "Bridge or bottleneck position"},
    "clustering": {"category": "topology", "interpretation": "Local neighborhood density"},
    "in_degree": {"category": "topology", "interpretation": "Incoming graph connections"},
    "out_degree": {"category": "topology", "interpretation": "Outgoing graph connections"},
    "n_suppliers": {"category": "supply", "interpretation": "Number of extracted suppliers"},
    "n_competitors": {"category": "supply", "interpretation": "Number of extracted competitors"},
    "n_customers": {"category": "supply", "interpretation": "Number of extracted customers"},
    "shared_supplier_count": {
        "category": "supply",
        "interpretation": "Suppliers shared with other covered companies",
    },
    "single_source_count": {
        "category": "supply",
        "interpretation": "Suppliers serving only one covered company",
    },
    "supplier_overlap_ratio": {
        "category": "supply",
        "interpretation": "Fraction of suppliers shared across firms",
    },
    "supplier_dependency_score": {
        "category": "supply",
        "interpretation": "Average inverse supplier diversification",
    },
}

# %% [markdown]
# 持股元数据区分了按指定时点实测的数量，以及下游使用、定义透明的候选代理变量。

# %%
FEATURE_METADATA.update(
    {
        "n_holders": {
            "category": "holdings",
            "interpretation": "Covered institutions holding the stock",
        },
        "crowding_score": {
            "category": "holdings",
            "interpretation": "Holder count over its median across held securities",
        },
        "top_holder_pct": {
            "category": "holdings",
            "interpretation": "Largest holder share of value",
        },
        "ownership_hhi": {"category": "holdings", "interpretation": "Ownership concentration"},
        "inst_coverage_pct": {
            "category": "holdings",
            "interpretation": "Holder count over the institutions in the 13F panel",
        },
        "inst_value_change": {
            "category": "holdings",
            "interpretation": "Change in institutional value",
        },
        "inst_pct_change": {
            "category": "holdings",
            "interpretation": "Percent change in institutional value",
        },
        "avg_coownership_jaccard": {
            "category": "holdings",
            "interpretation": "Average holder overlap with matched peers",
        },
        "n_similar_stocks": {
            "category": "holdings",
            "interpretation": "Count of matched peers with high holder overlap",
        },
    }
)

# %% [markdown]
# 时序字段将单次供应快照的零基线，与依据各期公开时间构建的持股历史分开。

# %%
FEATURE_METADATA.update(
    {
        "relationship_churn": {
            "category": "temporal",
            "interpretation": "Zero baseline until multiple vintages exist",
        },
        "centrality_momentum": {
            "category": "temporal",
            "interpretation": "Zero baseline until multiple vintages exist",
        },
        "supplier_change": {
            "category": "temporal",
            "interpretation": "Zero baseline until multiple vintages exist",
        },
        "ownership_churn": {
            "category": "temporal",
            "interpretation": "1 − mean Jaccard of holder sets across consecutive report periods",
        },
        "position_value_cv": {
            "category": "temporal",
            "interpretation": "Coefficient of variation of position value across report periods",
        },
        "new_holders_recent": {
            "category": "temporal",
            "interpretation": "CIKs holding the stock in the latest report period but not the prior one",
        },
    }
)

# %% [markdown]
# 跨图元数据用代数形式描述每个交互项，不暗示已证实因果性或预测价值。

# %%
FEATURE_METADATA.update(
    {
        "supply_chain_crowding": {
            "category": "cross_graph",
            "interpretation": "Supplier-overlap ratio × normalized holder count",
        },
        "concentrated_dependency_risk": {
            "category": "cross_graph",
            "interpretation": "Supplier-dependency score × ownership HHI",
        },
        "systemic_exposure": {
            "category": "cross_graph",
            "interpretation": "Betweenness centrality × holder count",
        },
        "customer_concentration_risk": {
            "category": "cross_graph",
            "interpretation": "Customer count × top-holder value share",
        },
    }
)

# %%
all_features.write_parquet(OUTPUT_DIR / "features.parquet")
features_long = all_features.unpivot(
    index=["entity", "cusip", "issuer_name"],
    variable_name="feature_name",
    value_name="feature_value",
)
features_long.write_parquet(OUTPUT_DIR / "features_long.parquet")
pl.DataFrame(
    [{"feature_name": key, **value} for key, value in FEATURE_METADATA.items()]
).write_parquet(OUTPUT_DIR / "feature_metadata.parquet")
company_mapping.write_parquet(OUTPUT_DIR / "company_mapping.parquet")

print("Saved: features.parquet")
print("Saved: features_long.parquet")
print("Saved: feature_metadata.parquet")
print("Saved: company_mapping.parquet")


# %% [markdown]
# <a id="13-verification-and-summary"></a>
#
# ## 13. 验证与汇总


# %%
print("\n" + "=" * 70)
print("NOTEBOOK EXECUTION COMPLETE")
print("=" * 70)
# 显示文字：供应链快照 `{SUPPLY_SNAPSHOT_NAME}`：SHA-256 `{SUPPLY_GRAPH_SHA256[:12]}`
print(f"Supply snapshot {SUPPLY_SNAPSHOT_NAME}: sha256 {SUPPLY_GRAPH_SHA256[:12]}")
# 显示文字：对应的提取缓存：`{str(SUPPLY_SNAPSHOT['cache_content_hash'])[:12]}`
print(f"Extraction cache behind it: {str(SUPPLY_SNAPSHOT['cache_content_hash'])[:12]}")
# 显示文字：已处理的供应链公司数：`{len(source_companies)}`
print(f"Supply-chain companies processed: {len(source_companies)}")
# 显示文字：跨图匹配数：`{len(matched_companies)}`
print(f"Cross-graph matches: {len(matched_companies)}")
# 显示文字：存在歧义的发行人映射：`{company_mapping.filter(pl.col('match_method') == 'ambiguous').height}`
print(
    "Ambiguous issuer mappings: "
    f"{company_mapping.filter(pl.col('match_method') == 'ambiguous').height}"
)
# 显示文字：供应链关系数：`{len(supply_rel_df)}`
print(f"Supply relationships: {len(supply_rel_df)}")
# 显示文字：截至 `{CUTOFF_DATE}` 已公开的 13F 报告期：`{len(PUBLIC_PERIODS)}` 期（`{PUBLIC_PERIODS[0].isoformat()}` 至 `{PUBLIC_PERIODS[-1].isoformat()}`）
print(
    f"13F report periods public at {CUTOFF_DATE}: {len(PUBLIC_PERIODS)} "
    f"({PUBLIC_PERIODS[0].isoformat()} to {PUBLIC_PERIODS[-1].isoformat()})"
)
# 显示文字：特征列数：`{len(all_features.columns) - 3}`
print(f"Feature columns: {len(all_features.columns) - 3}")
# 显示文字：输出目标：`{OUTPUT_DIR.name}`
print(f"Output target: {OUTPUT_DIR.name}")


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 网络拓扑特征（PageRank、介数中心性、聚类程度）刻画独立实体属性难以体现的结构重要性和瓶颈风险。
# 2. 指定时点的股票多头 13F 特征概括持有人覆盖面、集中度和共同持有情况。它们是拥挤的候选代理，并未实测价格冲击。持有人覆盖面受机构面板规模限制，因此 `n_holders`、`crowding_score`、`inst_coverage_pct` 是同一个小整数在三种刻度上的表达，不能算三项独立测量。面板数量对所有申报计数，不限于计算特征时使用的股票多头行，因此某管理人当期只申报衍生品时，分母也不会缩小。
# 3. 结合供应链与持股信号的跨图特征形成透明的交互项，可供下游检验。
# 4. 特征矩阵同时输出宽表（可直接用于梯度提升）与长表（便于 IC 分析），有歧义的发行人映射保留在单独的审核文件中。
# 5. 下游使用者应验证输入来源。此处把供应链图与 02 写图时记录的身份标识核对，再把该记录与仓库提交的提取缓存核对，因此 02 变更时无须手工将常数重新抄到这里。
# 6. 文件中已明确记录报告期，无须另行推断。早期修订曾把十四天内的申报日期聚在一起来近似季度。`report_date` 已标明每行持仓描述哪个季度，而期内最后一份申报的日期则说明何时可以得知整个报告期的持仓。
#
# **后续内容**：基于网络的
# 投资组合构建见 `10_network_portfolio_construction.py`，完整的特征讨论见第 23.4 节。
