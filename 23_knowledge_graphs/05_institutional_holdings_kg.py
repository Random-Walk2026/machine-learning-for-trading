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
# <a id="institutional-holdings-knowledge-graph-from-sec-13f-filings"></a>
#
# # 根据 SEC 13F 申报构建机构持仓知识图谱
#
# **第 23 章：金融人工智能中的知识图谱**
#
# **Docker 镜像**：`ml4t`
#
# > **需要 Neo4j**：本笔记本查询 Neo4j 图数据库。
# > 请先启动 Neo4j，再运行笔记本：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t python 23_knowledge_graphs/05_institutional_holdings_kg.py
# > ```
#
#
# 本篇演示如何根据结构化 SEC 13F 申报构建知识图谱。多跳持股查询在扁平表中需要反复自连接，处理起来很繁琐。13F 申报按季度披露管理资产超过 1 亿美元（$100M）的机构投资管理人的股票持仓，自然形成了连接机构与股票的二部图。
#
# **学习目标**：
# - 为机构持股数据设计属性图模式
# - 构建内存图，将持股问题翻译成 Cypher 查询
# - 计算共同持股的 Jaccard 相似度，识别潜在拥挤持仓
# - 将持股图写入 Neo4j，以供持久化查询
#
# **教材对应内容**：第 23 章第 23.4 节（从图谱到机器学习特征）
#
# **先修内容**：熟悉图数据模型（第 23.2 节）。
# 写图环节需要一套正在运行的 Neo4j 实例。

# %%
# 中文说明
# 使用结构化的 SEC 13F 数据构建机构持股图。
"""Build an institutional-ownership graph from structured SEC 13F data."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from data import load_institutional_holdings_13f
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["parameters"]
# 默认参数用于正式运行，测试时由 Papermill 覆盖。真正决定图规模的是股票数上限：从该机构组披露的数千只证券中选出 50 只。机构数上限只具形式作用，因为数据总共只含十家管理人，且十家在各期均申报。运行时会将两个上限与各自实际面对的总体规模一起打印。
N_INSTITUTIONS = 10

# %% [markdown]
# <a id="infrastructure-detection"></a>
#
# ## 检测基础设施
#
# 检测 Neo4j 是否可用于图数据加载。

# %%
# Neo4j 连接设置（取自环境变量或默认值）
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

from neo4j import GraphDatabase

NEO4J_DRIVER = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
NEO4J_DRIVER.verify_connectivity()
print(f"Neo4j connected: {NEO4J_URI}")

# 通过 `load_institutional_holdings_13f()` 加载 13F 数据。若缺少 `data/equities/positioning/13f_download.py` 生成的 Parquet 文件，加载器抛出 `DataNotFoundError`，并指出对应下载脚本和 README。

# %% [markdown]
# <a id="1-schema-design"></a>
#
# ## 1. 模式设计
#
# 13F 知识图谱采用属性图模型，有三种节点和三种关系。HOLDS 边以 `(institution, stock,
# report_date)` 为键，同时保存两个日期，因为一笔 13F 持仓的两个日期回答不同问题。`report_date` 是持仓所属的季度末，供逐季比较。`available_from` 是约六周后申报公开的日期，供按历史时点查询：`03_graph_rag_qa` 对 `h.available_from <= $cutoff_date` 加以限制。混用两种日期，用季度末代替公开日会前视，用公开日代替季度末则会把季度错位。

# %%
# 模式定义
SCHEMA = {
    "nodes": {
        "Institution": ["cik", "name", "equity_13f_value"],
        "Stock": ["cusip", "issuer", "label", "sector"],
        "Sector": ["name"],
    },
    "relationships": {
        "HOLDS": {
            "from": "Institution",
            "to": "Stock",
            "properties": ["shares", "value", "report_date", "available_from"],
        },
        "IN_SECTOR": {"from": "Stock", "to": "Sector", "properties": []},
    },
}

# 显示文字：知识图谱模式：
print("Knowledge Graph Schema:")
# 显示文字：节点类型：`{list(SCHEMA['nodes'].keys())}`
print(f"  Node Types: {list(SCHEMA['nodes'].keys())}")
# 显示文字：关系类型：`{list(SCHEMA['relationships'].keys())}`
print(f"  Relationship Types: {list(SCHEMA['relationships'].keys())}")

# %% [markdown]
# 两个模式字段的名称都直接说明了其存储的内容。`Institution.equity_13f_value` 表示管理人在样本形成季度末持有的美国股票多头头寸总市值。该字段原名 `aum`，但这一数值并不等于管理资产总额：13F 涵盖美国上市股票，无法反映基金的现金、债务、境外或非公开市场头寸。`Stock.label` 是供显示用的发行人简称。该字段原名 `ticker`，但简称也不是股票交易代码，因为这份 13F 数据以 CUSIP 为证券标识，根本不含交易代码。图中没有 `strategy` 属性：原来的这个属性在每个节点上的值都是常量字符串 "Unknown"。

# %% [markdown]
# <a id="2-real-13f-data"></a>
#
# ## 2. 真实 13F 数据
#
# 加载第 4 章的 13F 文件，缩小到可打印并能手工推理的范围。
#
# 文件中每条持仓同时包含图谱需要的两个日期。`report_date` 是 SEC 报告期，即持仓所对应的季度末；它将各行准确划分为不同季度，而每个季度约六周后才进入自己的申报窗口。`filing_date` 是管理人实际申报的日期，某个报告期内最晚的申报日代表该期完整信息可以被公众知悉的时间。下方日历同时打印两者，使时间差清楚可见。
#
# 输入字段沿用旧名称 `value_thousands`，但这些 2023 年之后的申报以美元记录持仓市值。图谱保留原始美元值，不再缩放；显示时仅除以 $1$ 十亿美元一次，换算为十亿美元单位。


# %%
def report_period_calendar(holdings_df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 每个 SEC 报告期一行，列出其申报窗口和完整信息的公开日期。
    #
    # `available_from` 是当期申报窗口的最后申报日。季度末持有的仓位在该季末尚未公开，按时点查询时应与这一列比较，不能与 `report_date` 比较。
    """One row per SEC report period: its filing window and when it went public.

    `available_from` is the last filing date in the period's window. A position
    disclosed for a quarter-end is not public on that quarter-end, so a
    point-in-time query has to compare against this column, not against
    `report_date`.
    """
    return (
        holdings_df.group_by("report_date")
        .agg(
            pl.len().alias("rows"),
            pl.min("filing_date").alias("first_filed"),
            pl.max("filing_date").alias("available_from"),
        )
        .sort("report_date")
        .with_columns(
            (pl.col("available_from") - pl.col("report_date")).dt.total_days().alias("lag_days")
        )
    )


# %% [markdown]
# <a id="ownership-rows-and-derivative-rows"></a>
#
# ### 股票持有记录与衍生品记录
#
# 13F 可报告三类记录，只有其中一类代表股票所有权。


# %%
def split_derivatives(holdings_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 将股票多头持仓与披露的期权持仓分开。
    #
    # 股票持仓的 `put_call` 为空，期权持仓则为“CALL”或“PUT”。若三者市值直接加总，看跌期权就与持有股票无从区分。这是风险方向错误，而非舍入误差：发行人价格下跌时，持有看跌期权的管理人获利。只有股票多头记录进入图谱，期权记录另行返回，使笔记本能报告具体排除了什么。
    """Separate long equity positions from the reported option positions.

    `put_call` is null for a share position and carries "CALL" or "PUT" for an
    option. Summing all three into one value makes a put indistinguishable from
    ownership, which is a sign error rather than a rounding one: the manager
    holding the put profits when the issuer falls. Only the long rows go into
    the graph; the option rows come back so the notebook can report what it
    excluded instead of dropping it silently.
    """
    long_rows = holdings_df.filter(pl.col("put_call").is_null())
    option_rows = holdings_df.filter(pl.col("put_call").is_not_null())
    return long_rows, option_rows


# %% [markdown]
# <a id="formation-cohort-selector"></a>
#
# ### 确定初始机构与证券样本
#
# 在第一个报告期只排名一次，使后续申报不能改变较早时期的入选名单。


# %%
def select_real_13f_universe(
    holdings_df: pl.DataFrame,
    max_institutions: int,
    max_stocks: int,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 将 13F 股票多头持仓筛选为固定的一组机构和股票。
    #
    # 在最早的报告期确定机构与股票名单，之后沿用相同实体。对股票而言，这是为了不让未来的成员资格泄漏到较早的历史查询中。若对所有期间一并排名，某只股票可能在样本内任何机构首次披露持有它之前，就已经被写入图。
    #
    # 同时报告两个上限及其对应总体数。如果某个上限根本未起约束作用，就不能将其描述为实际发生了筛选。
    """Filter long-equity 13F holdings to a cohort of institutions and stocks.

    Form the institution and stock cohort at the earliest report period, then
    carry those entities forward through every later one. For stocks this
    prevents future membership from leaking into earlier point-in-time queries:
    ranking on all periods would put a name in the graph before anyone in the
    cohort had disclosed it.

    Both caps are reported against the population they were applied to, because
    a cap that does not bind selects nothing and should not be described as
    selection.
    """
    formation_period = holdings_df["report_date"].min()
    formation_slice = holdings_df.filter(pl.col("report_date") == formation_period)
    institution_population = formation_slice["cik"].n_unique()
    top_institutions = (
        formation_slice.group_by("cik", "company_name")
        .agg(pl.sum("value_thousands").alias("total_value"))
        .sort(["total_value", "cik"], descending=[True, False])
        .head(max_institutions)
    )
    filtered = holdings_df.filter(pl.col("cik").is_in(top_institutions["cik"].implode()))
    formation_cohort_slice = filtered.filter(pl.col("report_date") == formation_period)
    stock_population = formation_cohort_slice["cusip"].n_unique()
    # 只按 CUSIP 分组。管理人对同一发行人的拼法可能不同，例如“MASTERCARD INC”和“MASTERCARD INCORPORATED”是同一 CUSIP 下的同只证券。若按 (cusip, issuer) 分组，两种写法就会作为两只股票进入样本。Neo4j 按 cusip 执行 MERGE，随后又把两者合为一个节点，导致样本声称的股票数高于图中实际数量。`canonical_issuer` 选用承载最多已披露市值的那种拼法。
    per_security = formation_cohort_slice.group_by("cusip", "issuer").agg(
        pl.sum("value_thousands").alias("issuer_value")
    )
    top_stocks = (
        per_security.group_by("cusip")
        .agg(
            pl.col("issuer").sort_by(["issuer_value", "issuer"], descending=[True, False]).first(),
            pl.sum("issuer_value").alias("total_value"),
            pl.len().alias("issuer_spellings"),
        )
        .sort(["total_value", "cusip"], descending=[True, False])
        .head(max_stocks)
    )
    split_names = top_stocks.filter(pl.col("issuer_spellings") > 1)
    filtered = filtered.filter(pl.col("cusip").is_in(top_stocks["cusip"].implode()))
    # 显示文字：样本形成报告期：`{formation_period}`
    print(f"Formation report period: {formation_period}")
    # 显示文字：机构：对 `{institution_population}` 家机构应用上限 `{max_institutions}`，保留 `{len(top_institutions)}``{(' (the cap does not bind)' if max_institutions >= institution_population else '')}`
    print(
        f"  Institutions: cap {max_institutions} applied to a population of "
        f"{institution_population}, kept {len(top_institutions)}"
        f"{' (the cap does not bind)' if max_institutions >= institution_population else ''}"
    )
    # 显示文字：股票：对 `{stock_population}` 个 CUSIP 应用上限 `{max_stocks}`，保留 `{len(top_stocks)}`
    print(
        f"  Stocks: cap {max_stocks} applied to a population of {stock_population} CUSIPs, "
        f"kept {len(top_stocks)}"
    )
    if len(split_names):
        # 显示文字：保留的 CUSIP 中，有 `{len(split_names)}` 个以多种发行人名称拼法申报，现已合并：
        print(
            f"  {len(split_names)} of the kept CUSIPs were disclosed under more than one "
            "issuer spelling and were merged: "
            + ", ".join(
                f"{row['issuer']} ({row['issuer_spellings']})"
                for row in split_names.iter_rows(named=True)
            )
        )
    return top_institutions, top_stocks, filtered


# %% [markdown]
# <a id="load-real-13f-data"></a>
#
# ### 加载真实 13F 数据
#
# 在保留最大机构和最拥挤证券的同时，将正式数据集缩至可处理的范围。


# %% [markdown]
# <a id="real-data-record-builders"></a>
#
# ### 真实数据记录构建函数
#
# 将筛选后的 Polars 表转换成机构、股票与持仓记录，供内存图和 Neo4j 加载器使用。


# %%
SECTOR_TERMS = {
    "Technology": "APPLE|MICROSOFT|NVIDIA|ALPHABET|GOOGLE|META|ORACLE|ADOBE|SALESFORCE|INTEL|AMD|BROADCOM|QUALCOMM|CISCO|IBM|SAMSUNG|TAIWAN SEMICONDUCTOR|ASML",
    "Financials": "BANK|JPMORGAN|GOLDMAN|MORGAN STANLEY|WELLS FARGO|CITIGROUP|BERKSHIRE|BLACKROCK|VISA|MASTERCARD|AMERICAN EXPRESS|SCHWAB|PAYPAL",
    "Healthcare": "UNITEDHEALTH|JOHNSON|PFIZER|LILLY|ABBVIE|MERCK|AMGEN|MEDTRONIC|ABBOTT|THERMO FISHER|DANAHER|BRISTOL-MYERS|REGENERON|INTUITIVE SURGICAL",
    "Consumer": "AMAZON|PROCTER|COCA COLA|PEPSICO|COSTCO|WALMART|HOME DEPOT|NIKE|MCDONALD|STARBUCKS|DISNEY|TESLA",
    "Energy": "EXXON|CHEVRON|CONOCOPHILLIPS|SCHLUMBERGER",
    "Industrials": "CATERPILLAR|HONEYWELL|UNION PACIFIC|DEERE|3M|GENERAL ELECTRIC|LOCKHEED|BOEING|RAYTHEON|GE",
    "Telecom": "AT&T|VERIZON|T-MOBILE|COMCAST",
}


def normalize_label(value: str) -> str:
    # 中文说明
    # 将图节点标签中连续的空白字符合并。
    """Collapse repeated whitespace in graph labels."""
    return " ".join(value.split())


# %% [markdown]
# <a id="sector-classifier"></a>
#
# ### 行业筛选器
#
# 这里按名称筛选，并非正式行业分类。13F 文件没有行业字段，建立该映射只是为了让行业面板有分组依据。它只能识别明确写入词表的名称，其他均列为“其他”。绘图前会打印本样本中“其他”的占比，使读者看清词表实际覆盖多少。


# %%
def classify_sector(issuer: str) -> str:
    # 中文说明
    # 根据明确列出的发行人名称词语分配粗粒度行业。
    #
    # 按完整单词匹配。先前使用子串匹配，会把“RANGE RESOURCES”“STORAGE”和“BRIDGE”误分入工业，因为代表 General Electric 的词表中含有“GE ”，而这些名称碰巧包含这串字符。靠偶然字符命中得到的分类无法合理解释，比不筛选更具误导性。
    """Assign a broad sector from explicit issuer-name terms.

    Matching is on whole words. Substring matching put "RANGE RESOURCES",
    "STORAGE" and "BRIDGE" into Industrials, because the term list carried
    "GE " for General Electric and every one of those names contains it. A
    screen that cannot be argued with because its hits are accidents is worse
    than no screen.
    """
    upper = issuer.upper()
    for sector, terms in SECTOR_TERMS.items():
        for term in terms.split("|"):
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", upper):
                return sector
    return "Other"


# %% [markdown]
# <a id="entity-payload-builder"></a>
#
# ### 实体记录构建器
#
# 将固定的初始样本转换为参数化的 Neo4j 节点记录。


# %%
def build_entity_payloads(
    top_institutions: pl.DataFrame, top_stocks: pl.DataFrame
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    # 中文说明
    # 将样本数据表转换为机构和股票节点数据。
    """Convert cohort tables into institution and stock node payloads."""
    institutions = [
        {
            "cik": row["cik"],
            "name": normalize_label(row["company_name"]),
            "equity_13f_value": row["total_value"],
        }
        for row in top_institutions.iter_rows(named=True)
    ]
    stocks = [
        {
            "cusip": row["cusip"],
            "label": normalize_label(row["issuer"])[:20],
            "issuer": normalize_label(row["issuer"]),
            "sector": classify_sector(row["issuer"]),
        }
        for row in top_stocks.iter_rows(named=True)
    ]
    return institutions, stocks


# %% [markdown]
# <a id="holding-payload-builder"></a>
#
# ### 持仓记录构建器
#
# 写入图前，在每个报告期内汇总各机构对每只股票的持仓，并同时记录该持仓所属的季度及其公开日期。


# %%
def build_holding_payloads(
    filtered: pl.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    # 中文说明
    # 按样本机构、股票和报告期汇总持仓。
    #
    # 同一管理人可能在同一期为同只证券申报多行，例如不同子组合，或共享投资决定权的管理人。因此在 `(cik, cusip, report_date)` 内把各行加总。`available_from` 取被汇总各行中最晚的申报日期。
    """Aggregate positions within each cohort member, stock, and report period.

    A manager can file several rows for one security in one period (separate
    sub-portfolios or managers with shared discretion), so the rows are summed
    within `(cik, cusip, report_date)`. `available_from` is the last filing date
    among the rows that were summed.
    """
    period_holdings = (
        filtered.group_by("cik", "cusip", "report_date")
        .agg(
            pl.sum("value_thousands").alias("value"),
            pl.sum("shares").alias("shares"),
            pl.max("filing_date").alias("available_from"),
        )
        .sort(["report_date", "value"], descending=[False, True])
        .with_columns(
            pl.col("report_date").cast(pl.String), pl.col("available_from").cast(pl.String)
        )
    )
    all_periods = period_holdings.to_dicts()
    latest_period = period_holdings["report_date"].max()
    latest_payload = (
        period_holdings.filter(pl.col("report_date") == latest_period)
        .sort("value", descending=True)
        .to_dicts()
    )
    return latest_payload, all_periods


# %% [markdown]
# <a id="payload-orchestrator"></a>
#
# ### 统筹构建各类记录
#
# 教学查询只用最近一期，历史时点检索保留所有报告期。


# %%
def build_real_13f_payloads(
    top_institutions: pl.DataFrame, top_stocks: pl.DataFrame, filtered: pl.DataFrame
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, str]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    # 中文说明
    # 将筛选后的 13F 表转为本笔记本使用的图记录。
    #
    # 返回四组数据：机构、股票、供 §4-6 的内存图演示使用的最新期持仓列表，以及写入 Neo4j 的完整多期持仓列表。最后一项使 `03_graph_rag_qa` 能通过 `h.available_from <= $cutoff_date` 演示按历史时点查询。
    """Convert filtered 13F tables into notebook graph records.

    Returns four payloads: institutions, stocks, the latest-period holdings list
    used by the in-memory graph demos in §4-6, and the full multi-period
    holdings list loaded to Neo4j so `03_graph_rag_qa` can demonstrate
    point-in-time queries with `h.available_from <= $cutoff_date`.
    """

    institutions, stocks = build_entity_payloads(top_institutions, top_stocks)
    holdings_latest, holdings_all_periods = build_holding_payloads(filtered)
    return institutions, stocks, holdings_latest, holdings_all_periods


# %% [markdown]
# <a id="load-real-13f-data"></a>
#
# ### 加载真实 13F 数据
#
# 读取第 4 章文件，缩小到可处理的范围，返回供图谱使用的机构、股票和持仓记录。


# %%
def load_real_13f_data(
    max_institutions: int = 20, max_stocks: int = 100
) -> tuple[list, list, list, list, pl.DataFrame]:
    # 中文说明
    # 从第 4 章下载的文件加载真实 13F 数据。
    """Load real 13F data from Chapter 4's downloaded files."""
    holdings_df = load_institutional_holdings_13f()
    required_columns = {
        "cik",
        "company_name",
        "cusip",
        "issuer",
        "report_date",
        "filing_date",
        "shares",
        "value_thousands",
    }
    assert required_columns <= set(holdings_df.columns)
    assert holdings_df.filter(
        pl.any_horizontal(pl.col(list(required_columns)).is_null())
    ).is_empty()
    holdings_df = holdings_df.with_columns(
        pl.col(["company_name", "issuer"]).str.replace_all(r"\s+", " ").str.strip_chars()
    )
    # 显示文字：已载入 13F 持仓：`{len(holdings_df):,}` 行
    print(f"Loaded 13F holdings: {len(holdings_df):,} rows")

    calendar = report_period_calendar(holdings_df)
    # 显示文字：各报告期及其完整公开日期：
    print("\nReport periods and when each became public:")
    print(calendar)

    long_rows, option_rows = split_derivatives(holdings_df)
    long_value = long_rows["value_thousands"].sum()
    option_value = option_rows["value_thousands"].sum()
    # 显示文字：股票持仓：`{len(long_rows):,}` 行，价值 `{long_value / 1000000000.0:,.0f}` 十亿美元。排除期权记录 `{len(option_rows):,}` 行，价值 `{option_value / 1000000000.0:,.0f}` 十亿美元（占申报总值的 `{option_value / (long_value + option_value):.0%}`），其中 `{option_rows.filter(pl.col('put_call') == 'PUT').height:,}` 行为看跌期权。
    print(
        f"\nOwnership rows: {len(long_rows):,} worth ${long_value / 1e9:,.0f}B. "
        f"Excluded option rows: {len(option_rows):,} worth ${option_value / 1e9:,.0f}B "
        f"({option_value / (long_value + option_value):.0%} of the reported total), "
        f"{option_rows.filter(pl.col('put_call') == 'PUT').height:,} of them puts."
    )

    top_institutions, top_stocks, filtered = select_real_13f_universe(
        long_rows, max_institutions=max_institutions, max_stocks=max_stocks
    )
    institutions, stocks, holdings_latest, holdings_all_periods = build_real_13f_payloads(
        top_institutions, top_stocks, filtered
    )
    periods = sorted({row["report_date"] for row in holdings_all_periods})
    # 显示文字：机构：`{len(institutions)}` | 股票：`{len(stocks)}` | 最近一期持仓：`{len(holdings_latest)}` | 全部期间持仓：`{len(holdings_all_periods)}`，覆盖 `{len(periods)}` 个报告期
    print(
        f"  Institutions: {len(institutions)} | Stocks: {len(stocks)} | "
        f"Latest-period holdings: {len(holdings_latest)} | "
        f"All-period holdings: {len(holdings_all_periods)} across {len(periods)} report periods"
    )
    return institutions, stocks, holdings_latest, holdings_all_periods, calendar


# %%
max_inst = N_INSTITUTIONS if N_INSTITUTIONS > 0 else 20
SOURCE_PATH = (
    Path(os.environ["ML4T_DATA_PATH"])
    / "equities"
    / "positioning"
    / "13f"
    / "institutional_holdings.parquet"
)
SOURCE_SHA256 = hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest()
SOURCE_ROWS = pl.scan_parquet(SOURCE_PATH).select(pl.len()).collect().item()
(
    data_institutions,
    data_stocks,
    data_holdings,
    data_holdings_all_periods,
    period_calendar,
) = load_real_13f_data(max_institutions=max_inst, max_stocks=50)
data_source = "EDGAR 13F"

# 显示文字：数据源：`{data_source}`
print(f"\nData source: {data_source}")
# 显示文字：本次分析使用 `{len(data_institutions)}` 家机构、`{len(data_stocks)}` 只股票和最近一期的 `{len(data_holdings)}` 笔持仓（所有报告期合计有 `{len(data_holdings_all_periods)}` 条边供 Neo4j 加载）。
print(
    f"Working with: {len(data_institutions)} institutions, {len(data_stocks)} stocks, "
    f"{len(data_holdings)} latest-period holdings "
    f"({len(data_holdings_all_periods)} edges across all report periods for Neo4j)"
)

sector_counts_all = {}
for stock in data_stocks:
    sector_counts_all[stock["sector"]] = sector_counts_all.get(stock["sector"], 0) + 1
other_count = sector_counts_all.get("Other", 0)
# 显示文字：按发行人名称筛选行业：`{len(data_stocks)}` 只样本股票中有 `{len(data_stocks) - other_count}` 只命中关键词，`{other_count}` 只归为“其他”
print(
    f"Sector name screen: {len(data_stocks) - other_count} of {len(data_stocks)} cohort "
    f"stocks matched a term, {other_count} fell through to Other"
)

# %% [markdown]
# <a id="3-build-graph-data-structures"></a>
#
# ## 3. 构建图数据结构
#
# 创建内存图表示以供分析。


# %% [markdown]
# <a id="node-and-edge-data-classes"></a>
#
# ### 节点与边的数据类
#
# 轻量数据类表示图节点（Institution、Stock、Sector）与边（HOLDS、IN_SECTOR）。每类节点有独立主键：机构使用 CIK，股票使用 CUSIP，行业使用名称。


# %%
@dataclass
class Node:
    # 中文说明
    # 包含标签与属性的图节点。
    """Graph node with label and properties."""

    label: str
    properties: dict[str, Any]

    @property
    def id(self) -> str:
        # 中文说明
        # 根据标签获取主标识。
        """Primary identifier based on label."""
        if self.label == "Institution":
            return self.properties["cik"]
        elif self.label == "Stock":
            return self.properties["cusip"]
        else:
            return self.properties["name"]


# %% [markdown]
# <a id="edge-dataclass"></a>
#
# ### 边的数据类
#
# 存储有向持股及行业关系，同时保留报告期、股数、市值等边属性。


# %%
@dataclass
class Edge:
    # 中文说明
    # 带有类型与属性的图边。
    """Graph edge with type and properties."""

    edge_type: str
    source_id: str
    target_id: str
    properties: dict[str, Any]


# %% [markdown]
# <a id="in-memory-graph"></a>
#
# ### 内存图
#
# 这是一套极简图实现，可在不依赖 Neo4j 的情况下运行持股查询，支持插入节点和边，以及按边类型查找邻接节点。


# %%
class InMemoryGraph:
    # 中文说明
    # 供演示用的简易内存图。
    """Simple in-memory graph for demonstration."""

    def __init__(self):
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []

    def add_node(self, node: Node):
        self.nodes[node.id] = node

    def add_edge(self, edge: Edge):
        self.edges.append(edge)

    def get_node(self, node_id: str) -> Node | None:
        return self.nodes.get(node_id)

    def get_outgoing_edges(self, node_id: str, edge_type: str | None = None) -> list[Edge]:
        edges = [e for e in self.edges if e.source_id == node_id]
        if edge_type:
            edges = [e for e in edges if e.edge_type == edge_type]
        return edges

    def get_incoming_edges(self, node_id: str, edge_type: str | None = None) -> list[Edge]:
        edges = [e for e in self.edges if e.target_id == node_id]
        if edge_type:
            edges = [e for e in edges if e.edge_type == edge_type]
        return edges


# %% [markdown]
# <a id="populate-the-graph"></a>
#
# ### 填充图谱
#
# 创建图实例，按加载的数据添加所有节点（机构、股票、行业）和边（HOLDS、IN_SECTOR）。内存图只包含最新报告期，供 §4-6 的持股演示在单一历史切面上操作。Neo4j 则分别接收每个报告期，供 `03_graph_rag_qa` 按历史时点查询。

# %%
# 构建图
graph = InMemoryGraph()

# 添加机构节点
for inst in data_institutions:
    graph.add_node(Node("Institution", inst))

# 添加股票节点
for stock in data_stocks:
    graph.add_node(Node("Stock", stock))

# 添加行业节点
sectors = set(s["sector"] for s in data_stocks)
for sector in sectors:
    graph.add_node(Node("Sector", {"name": sector}))

# 添加 HOLDS 持有关系边
for row in data_holdings:
    graph.add_edge(
        Edge(
            "HOLDS",
            row["cik"],
            row["cusip"],
            {
                "shares": row["shares"],
                "value": row["value"],
                "report_date": row["report_date"],
                "available_from": row["available_from"],
            },
        )
    )

# 添加 IN_SECTOR 关系边
for stock in data_stocks:
    graph.add_edge(Edge("IN_SECTOR", stock["cusip"], stock["sector"], {}))

# 显示文字：图已构建：`{len(graph.nodes)}` 个节点，`{len(graph.edges)}` 条边
print(f"Graph built: {len(graph.nodes)} nodes, {len(graph.edges)} edges")

# %% [markdown]
# <a id="4-ownership-queries"></a>
#
# ## 4. 持股关系查询
#
# 在内存图上演示第 23.3 节的 Cypher 查询。

# %%
# 找出持仓数最多的两家机构作比较
inst_holding_counts = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS":
        inst_holding_counts[edge.source_id] = inst_holding_counts.get(edge.source_id, 0) + 1

sorted_insts = sorted(inst_holding_counts.items(), key=lambda x: (-x[1], x[0]))
if len(sorted_insts) >= 2:
    inst1_cik, inst1_count = sorted_insts[0]
    inst2_cik, inst2_count = sorted_insts[1]
    inst1_name = graph.get_node(inst1_cik).properties.get("name", inst1_cik)
    inst2_name = graph.get_node(inst2_cik).properties.get("name", inst2_cik)
else:
    inst1_cik, inst2_cik = "0001067983", "0001037389"  # 备用处理
    inst1_name, inst2_name = "Institution 1", "Institution 2"

# 显示文字：查询 1：共同持仓（`{inst1_name}` 和 `{inst2_name}`）
print(f"QUERY 1: Shared Holdings ({inst1_name} and {inst2_name})")
print()
# 显示文字：等价的 Cypher：
print("Cypher equivalent:")
# 显示文字：// 查询两家机构共同持有的股票，返回每只股票的标签和发行人。
# MATCH (a:Institution {name: "`{inst1_name}`"})-[:HOLDS]->(s:Stock)
#       <-[:HOLDS]-(b:Institution {name: "`{inst2_name}`"})
# RETURN s.label, s.issuer
print(f"""
MATCH (a:Institution {{name: "{inst1_name}"}})-[:HOLDS]->(s:Stock)
      <-[:HOLDS]-(b:Institution {{name: "{inst2_name}"}})
RETURN s.label, s.issuer
""")

# %%
# 在内存图上执行查询
inst1_stocks = {e.target_id for e in graph.get_outgoing_edges(inst1_cik, "HOLDS")}
inst2_stocks = {e.target_id for e in graph.get_outgoing_edges(inst2_cik, "HOLDS")}

shared_stocks = inst1_stocks & inst2_stocks
# 显示文字：结果（`{len(shared_stocks)}` 个共同持仓）：
print(f"Result ({len(shared_stocks)} shared holdings):")
for cusip in sorted(shared_stocks)[:10]:  # 只显示前 10 个
    node = graph.get_node(cusip)
    if node:
        print(f"  {cusip}  {node.properties.get('issuer', cusip)}")
if len(shared_stocks) > 10:
    # 显示文字：……另有 `{len(shared_stocks) - 10}` 个
    print(f"  ... and {len(shared_stocks) - 10} more")

# %% [markdown]
# **发现**：共同持仓能揭示采用不同策略的机构之间
# 不明显的联系。在表格数据库中回答“这两只基金共同持有哪些股票？”需要对持仓表执行自连接；在图中只需作一次两跳遍历。

# %%
# 显示文字：查询 2：持仓拥挤度分析（持有人最多的股票）
print("QUERY 2: Crowding Analysis (Most Widely Held Stocks)")
print()
# 显示文字：等价的 Cypher：
print("Cypher equivalent:")
# 显示文字：// 筛选持有机构数超过 2 的股票，按持有机构数降序返回股票标签、机构数和持仓总额。
# MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
# WITH s, COUNT(i) AS holder_count, SUM(h.value) AS total_value
# WHERE holder_count > 2
# RETURN s.label, holder_count, total_value
# ORDER BY holder_count DESC
print("""
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WITH s, COUNT(i) AS holder_count, SUM(h.value) AS total_value
WHERE holder_count > 2
RETURN s.label, holder_count, total_value
ORDER BY holder_count DESC
""")

# 在内存图上执行查询
stock_holders: dict[str, list[tuple[str, int]]] = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS":
        if edge.target_id not in stock_holders:
            stock_holders[edge.target_id] = []
        stock_holders[edge.target_id].append((edge.source_id, edge.properties["value"]))

HOLDER_FLOOR = 2
crowding_data = []
for cusip, holders in stock_holders.items():
    holder_count = len(holders)
    total_value = sum(v for _, v in holders)
    if holder_count > HOLDER_FLOOR:
        stock = graph.get_node(cusip)
        crowding_data.append(
            {
                "stock": stock.properties["label"],
                "holder_count": holder_count,
                "total_value_bn": total_value / 1_000_000_000,
            }
        )

# 显示文字：结果：`{len(data_stocks)}` 只样本股票中有 `{len(crowding_data)}` 只满足 holder_count > `{HOLDER_FLOOR}`。在形成期已入选、但最近一期没有任何持仓的股票：`{len(data_stocks) - len(stock_holders)}`。其余股票的最少持有人数：`{min((len(h) for h in stock_holders.values()))}`。
print(
    f"\nResult: {len(crowding_data)} of the {len(data_stocks)} cohort stocks pass "
    f"holder_count > {HOLDER_FLOOR}. Cohort stocks with no position in the latest "
    f"report period, having been chosen at the formation period: "
    f"{len(data_stocks) - len(stock_holders)}. Lowest holder count among the rest: "
    f"{min(len(h) for h in stock_holders.values())}."
)
crowding_df = pl.DataFrame(crowding_data).sort(["holder_count", "stock"], descending=[True, False])
crowding_df

# %% [markdown]
# **解读**：在完整的 13F 证券范围内，样本中的十家管理人对大多数证券都没有持仓。此时可以用 `WHERE holder_count > 2` 筛出持有机构较多的股票。在本例的股票样本中，几乎所有股票都满足这个条件，具体数量见上方输出。这 50 只股票是按样本形成季度末十家管理人对每只股票的合计持仓市值从高到低选出的。它们被广泛持有，很大程度上反映了选样方式，不能视为一项独立发现。多家持有机构同时卖出持仓时，这种拥挤是否会放大价格冲击，是第 23.4 节相关特征背后的假设，本笔记本没有检验这一假设。

# %%
# 找出两只有多家机构持有的股票，供网络路径查询使用
stock_holder_counts = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS":
        stock_holder_counts[edge.target_id] = stock_holder_counts.get(edge.target_id, 0) + 1

sorted_stocks = sorted(stock_holder_counts.items(), key=lambda x: (-x[1], x[0]))
if len(sorted_stocks) >= 2:
    stock1_cusip = sorted_stocks[0][0]
    stock2_cusip = sorted_stocks[1][0]
    stock1_node = graph.get_node(stock1_cusip)
    stock2_node = graph.get_node(stock2_cusip)
    stock1_name = stock1_node.properties.get("label") or stock1_node.properties.get(
        "issuer", stock1_cusip
    )
    stock2_name = stock2_node.properties.get("label") or stock2_node.properties.get(
        "issuer", stock2_cusip
    )
else:
    stock1_cusip, stock2_cusip = "037833100", "88160R101"
    stock1_name, stock2_name = "Stock1", "Stock2"

# 显示文字：查询 3：网络路径（连接 `{stock1_name}` 与 `{stock2_name}` 的机构）
print(f"QUERY 3: Network Path (Institutions Connecting {stock1_name} and {stock2_name})")
print()
# 显示文字：等价的 Cypher：
print("Cypher equivalent:")
# 显示文字：// 查询同时持有这两只股票的机构，返回机构名称与路径长度。
# MATCH path = (s1:Stock)<-[:HOLDS]-(i:Institution)-[:HOLDS]->(s2:Stock)
# WHERE s1.cusip = '`{stock1_cusip}`' AND s2.cusip = '`{stock2_cusip}`'
# RETURN i.name, SIZE([r IN relationships(path) | r]) AS path_length
print(f"""
MATCH path = (s1:Stock)<-[:HOLDS]-(i:Institution)-[:HOLDS]->(s2:Stock)
WHERE s1.cusip = '{stock1_cusip}' AND s2.cusip = '{stock2_cusip}'
RETURN i.name, SIZE([r IN relationships(path) | r]) AS path_length
""")

# %%
# 查找同时持有两只股票的机构
stock1_holders = {e.source_id for e in graph.get_incoming_edges(stock1_cusip, "HOLDS")}
stock2_holders = {e.source_id for e in graph.get_incoming_edges(stock2_cusip, "HOLDS")}

connecting_institutions = stock1_holders & stock2_holders
# 显示文字：结果（`{len(connecting_institutions)}` 家机构同时持有）：
print(f"\nResult ({len(connecting_institutions)} institutions hold both):")
for cik in sorted(connecting_institutions)[:10]:
    node = graph.get_node(cik)
    if node:
        print(f"  {node.properties.get('name', cik)} (path_length: 2)")
if len(connecting_institutions) > 10:
    # 显示文字：……另有 `{len(connecting_institutions) - 10}` 家
    print(f"  ... and {len(connecting_institutions) - 10} more")

# %% [markdown]
# **发现**：经过共同持股机构的网络路径揭示了股票之间间接的风险敞口渠道。对于由多家共同持股机构连接的两只股票，本笔记本没有测量其收益率相关性是否确实更高，也没有测量它们在持仓变现期间的回撤是否相关。

# %% [markdown]
# <a id="5-co-ownership-similarity"></a>
#
# ## 5. 共同持股相似度
#
# 依据机构持有人集合的 Jaccard 相似度，将机构－股票二部图投影为股票－股票相似图：$$J(s_i, s_j) = \frac{|\,\text{Holders}(s_i) \cap \text{Holders}(s_j)\,|}{|\,\text{Holders}(s_i) \cup \text{Holders}(s_j)\,|}$$

# %%
# 显示文字：共同持股相似度（Jaccard）
print("CO-OWNERSHIP SIMILARITY (Jaccard)")

# %% [markdown]
# <a id="jaccard-similarity-function"></a>
#
# ### Jaccard 相似度函数
#
# Jaccard 指数衡量持有人集合的重叠程度：1.0 表示机构持有人完全相同，0.0 表示完全不重叠。由此可把机构－股票二部图投影成股票－股票相似图。


# %%
def jaccard_similarity(set_a: set, set_b: set) -> float:
    # 中文说明
    # 计算两个集合的 Jaccard 相似度。
    """Compute Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


# %%
# 获取各只股票的持有人
stock_holder_sets: dict[str, set] = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS":
        if edge.target_id not in stock_holder_sets:
            stock_holder_sets[edge.target_id] = set()
        stock_holder_sets[edge.target_id].add(edge.source_id)

# 计算每对股票的 Jaccard 相似度
stock_ids = sorted(stock_holder_sets)
similarities = []

for i, stock_a in enumerate(stock_ids):
    for stock_b in stock_ids[i + 1 :]:
        sim = jaccard_similarity(stock_holder_sets[stock_a], stock_holder_sets[stock_b])
        if sim > 0:
            label_a = graph.get_node(stock_a).properties["label"]
            label_b = graph.get_node(stock_b).properties["label"]
            similarities.append(
                {
                    "stock_a": label_a,
                    "stock_b": label_b,
                    "jaccard_similarity": round(sim, 3),
                    "shared_holders": len(stock_holder_sets[stock_a] & stock_holder_sets[stock_b]),
                }
            )

sim_df = pl.DataFrame(similarities).sort(
    ["jaccard_similarity", "stock_a", "stock_b"],
    descending=[True, False, False],
)

# %% [markdown]
# <a id="how-many-values-this-similarity-can-take"></a>
#
# ### 这种相似度究竟可以有多少种取值
#
# 每个持有人集合都是这组机构的子集，Jaccard 分数因而只能取少数几个小整数之比。将股票对排序并打印前几行，会让读者以为它们确实存在先后次序；实际上最前面许多行得分并列，显示谁由字母顺序决定。这里应报告并列本身。


# %%
value_counts = (
    sim_df["jaccard_similarity"].value_counts().sort("jaccard_similarity", descending=True)
)
top_value = value_counts["jaccard_similarity"][0]
top_group = sim_df.filter(pl.col("jaccard_similarity") == top_value)
# 显示文字：`{len(sim_df):,}` 对股票至少有一个共同持有人。在 `{len(data_institutions)}` 家可能持有的机构中，只出现 `{len(value_counts)}` 种不同相似度。
print(
    f"{len(sim_df):,} stock pairs share at least one holder, taking "
    f"{len(value_counts)} distinct similarity values across "
    f"{len(data_institutions)} possible holders."
)
# 显示文字：最高相似度为 `{top_value:.3f}`，有 `{len(top_group)}` 对股票并列。下列是这 `{len(top_group)}` 对中按字母顺序排列的前十对，不具有“相似度最高十对”的严格排名含义。
print(
    f"The highest value is {top_value:.3f} and {len(top_group)} pairs sit on it. "
    f"The rows below are the first ten of those {len(top_group)} in alphabetical order, "
    "not the ten most similar pairs."
)
top_group.head(10)

# %% [markdown]
# **解读**：Jaccard 相似度衡量两只股票的机构持有人集合有多大重叠。可能的持有机构如此之少，这个指标的分辨率就很低：只要增加或减少一家持有机构，分数就会跳变一个明显的幅度。持有人重叠是否会导致价格联动，是 §23.5 的拥挤度特征旨在后续检验的假设。本笔记本没有测量持有人重叠与价格联动之间的关系。以这组机构的样本规模，即使存在这种关系，也无法辨别。

# %% [markdown]
# <a id="institutional-crowding-visualization"></a>
#
# ### 机构持仓拥挤度可视化
#
# 图中持有机构数量的坐标轴覆盖全部可能取值，从 0 到样本机构总数。若按观测值的范围缩放条形图，从多数机构持有到全部机构持有的窄带就会显得分布很散。值得观察的正是这条带有多窄：十家管理人各自申报了数千项持仓，其中持仓规模最大的 50 只股票，几乎每家管理人都持有。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)

# 面板（a）：相对样本机构总数，持有人最多的证券
stock_holders = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS":
        stock_holders[edge.target_id] = stock_holders.get(edge.target_id, 0) + 1

sorted_stocks = sorted(stock_holders.items(), key=lambda x: (-x[1], x[0]))[:15]
names = []
for cusip, _ in sorted_stocks:
    match = [s for s in data_stocks if s["cusip"] == cusip]
    names.append(match[0]["label"] if match else cusip[:10])
counts = [c for _, c in sorted_stocks]
panel_span = (min(counts), max(counts))
axes[0].barh(range(len(names)), counts, color=COLORS["blue"])
axes[0].set_yticks(range(len(names)))
axes[0].set_yticklabels(names, fontsize=8)
# 显示文字：持有人数（样本共 `{len(data_institutions)}` 家机构）
axes[0].set_xlabel(f"Holders, of {len(data_institutions)} institutions in the cohort")
axes[0].set_xlim(0, len(data_institutions))
axes[0].set_xticks(range(0, len(data_institutions) + 1, 2))
axes[0].invert_yaxis()

# 面板（b）：行业名称筛选识别出了什么
sector_counts = {}
for stock in data_stocks:
    sector_counts[stock["sector"]] = sector_counts.get(stock["sector"], 0) + 1
sector_rows = sorted(sector_counts.items(), key=lambda item: (-item[1], item[0]))
sector_names = [row[0] for row in sector_rows]
scounts = [row[1] for row in sector_rows]
axes[1].barh(sector_names[::-1], scounts[::-1], color=COLORS["blue"])
# 显示文字：样本股票数
axes[1].set_xlabel("Cohort stocks")
# 显示文字：发行人名称匹配结果，含“其他”
axes[1].set_title("What the issuer-name screen matched, Other included", loc="left")

# 显示文字：初始样本的持有人数与按名称筛选的行业
# 显示文字：样本股票及其持有机构，以报告期 `{period_calendar['report_date'][0]}` 形成样本
add_message_title(
    axes[0],
    "Holder counts and screened sectors for the formation cohort",
    subtitle=(
        "Cohort stocks and the institutions holding them, "
        f"formed at report period {period_calendar['report_date'][0]}"
    ),
)
# 显示文字：两个上下排列的面板。上图用水平条形列出持有人最多的 `{len(names)}` 只股票，标签为发行人简称，横轴从零至可能的最大持有人数 `{len(data_institutions)}`。条形介于 `{panel_span[0]}` 至 `{panel_span[1]}` 个持有人之间，末端均落在右边缘附近的窄带内，彼此排名仅相差一两家持有人。下图用水平条形统计各筛选行业的样本股票数，从多到少排列，首位是 `{sector_names[0]}`，占 `{len(data_stocks)}` 只中的 `{scounts[0]}` 只。
show_with_alt(
    fig,
    f"Two stacked panels. The upper one has horizontal bars for the {len(names)} most "
    "widely held "
    "stocks, labelled by shortened issuer name, on an axis running from zero to "
    f"{len(data_institutions)} possible holders. The bars run from {panel_span[0]} to "
    f"{panel_span[1]} holders, so they all end in a narrow band near the right edge and "
    "the ordering between them is a difference of one or two holders. The lower one has "
    "horizontal bars counting cohort stocks per screened sector, longest first, led by "
    f"{sector_names[0]} at {scounts[0]} of {len(data_stocks)}.",
)

# %% [markdown]
# 上图描述固定十家机构组内的持有人重叠程度，没有衡量退出持仓的价格影响。下图展示名称筛选结果，不能代表市场行业分布。“其他”收纳发行人名称未在 `SECTOR_TERMS` 中登记的证券，因此该条形长度取决于词表。

# %% [markdown]
# <a id="6-top-holdings-by-sector"></a>
#
# ## 6. 各行业的主要持仓
#
# 将持股与行业信息结合查询；若没有行业信息则对总体查询。

# %%
# 获取不重复的行业
unique_sectors = set(s.get("sector", "Unknown") for s in data_stocks)
sector_to_analyze = "Technology" if "Technology" in unique_sectors else sorted(unique_sectors)[0]

# 显示文字：查询 4：`{sector_to_analyze}` 行业的主要持仓
print(f"QUERY 4: Top Holdings in {sector_to_analyze} Sector")
print()
# 显示文字：等价的 Cypher：
print("Cypher equivalent:")
# 显示文字：// 在指定行业内按持仓总额降序排列，返回前 10 只股票的标签、发行人及持仓总额。
# MATCH (i:Institution)-[h:HOLDS]->(s:Stock)-[:IN_SECTOR]->(sec:Sector {name: '`{sector_to_analyze}`'})
# WITH s, SUM(h.value) AS total_ownership
# RETURN s.label, s.issuer, total_ownership
# ORDER BY total_ownership DESC
# LIMIT 10
print(f"""
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)-[:IN_SECTOR]->(sec:Sector {{name: '{sector_to_analyze}'}})
WITH s, SUM(h.value) AS total_ownership
RETURN s.label, s.issuer, total_ownership
ORDER BY total_ownership DESC
LIMIT 10
""")

# %%
# 查找行业内的股票并汇总机构持仓
sector_cusips = {s["cusip"] for s in data_stocks if s.get("sector") == sector_to_analyze}
# 显示文字：`{sector_to_analyze}` 行业的股票：`{len(sector_cusips)}`
print(f"\nStocks in {sector_to_analyze}: {len(sector_cusips)}")

sector_ownership: dict[str, int] = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS" and edge.target_id in sector_cusips:
        if edge.target_id not in sector_ownership:
            sector_ownership[edge.target_id] = 0
        sector_ownership[edge.target_id] += edge.properties["value"]

# %%
# 格式化并显示结果
# 显示文字：`{sector_to_analyze}` 的主要持仓：
print(f"Top Holdings in {sector_to_analyze}:")
sector_data = []
for cusip, value in sector_ownership.items():
    stock = graph.get_node(cusip)
    if stock:
        sector_data.append(
            {
                "stock": stock.properties.get("label", ""),
                "issuer": stock.properties.get("issuer", cusip),
                "total_ownership_bn": value / 1_000_000_000,
            }
        )

sector_df = pl.DataFrame(sector_data).sort(
    ["total_ownership_bn", "stock"], descending=[True, False]
)
sector_df.head(10)

# %% [markdown]
# <a id="7-neo4j-loading"></a>
#
# ## 7. 写入 Neo4j
#
# 将数据载入 Neo4j。


# %% [markdown]
# <a id="neo4j-loading-function"></a>
#
# ### Neo4j 加载函数
#
# 通过幂等的 `MERGE` 语句将机构、股票与持仓写入 Neo4j。


# %%
INSTITUTION_QUERY = """
UNWIND $rows AS row
MERGE (i:Institution {cik: row.cik})
SET i.name = row.name, i.equity_13f_value = row.equity_13f_value
"""

STOCK_QUERY = """
UNWIND $rows AS row
MERGE (s:Stock {cusip: row.cusip})
SET s.label = row.label, s.issuer = row.issuer, s.sector = row.sector
MERGE (sector:Sector {name: row.sector})
MERGE (s)-[:IN_SECTOR]->(sector)
"""

HOLDING_QUERY = """
UNWIND $rows AS row
MATCH (i:Institution {cik: row.cik})
MATCH (s:Stock {cusip: row.cusip})
MERGE (i)-[h:HOLDS {report_date: row.report_date}]->(s)
SET h.shares = row.shares, h.value = row.value, h.available_from = row.available_from
"""


# %% [markdown]
# <a id="neo4j-loading-function"></a>
#
# ### Neo4j 加载函数
#
# 通过幂等的 `MERGE` 语句将机构、股票与持仓写入 Neo4j。


# %% [markdown]
# <a id="neo4j-constraints"></a>
#
# ### Neo4j 约束
#
# 加载记录前建立唯一性约束，保证重复运行幂等，并使每个机构或股票键在图中只关联一个节点。


# %%
def ensure_neo4j_constraints(session) -> None:
    # 中文说明
    # 创建持仓图需要的约束。
    """Create the constraints required by the holdings graph."""
    constraints = [
        "CREATE CONSTRAINT IF NOT EXISTS FOR (i:Institution) REQUIRE i.cik IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Stock) REQUIRE s.cusip IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Sector) REQUIRE s.name IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (s:GraphSnapshot) REQUIRE s.name IS UNIQUE",
    ]
    for constraint in constraints:
        session.run(constraint).consume()


# %% [markdown]
# <a id="holdings-subgraph-reset"></a>
#
# ### 重置持仓子图
#
# 只替换此生产程序负责的标签，保持与它无关的其他章节图谱完整。


# %%
def clear_holdings_subgraph(session) -> None:
    # 中文说明
    # 只清除 13F 生产程序负责的节点标签。
    """Clear only node labels owned by the 13F producer."""
    session.run("MATCH (n) WHERE n:Institution OR n:Stock OR n:Sector DETACH DELETE n").consume()


# %%
def build_graph_snapshot(holding_rows: list[dict[str, Any]]) -> dict[str, Any]:
    # 中文说明
    # 记录源文件的字节信息、样本选择规则、报告期和图计数。
    #
    # 下游从该节点读取自己的截止日期，无须再声明一次。`03_graph_rag_qa` 过去写死“2026-02-17”，数据一向前滚动一个季度就会失效。`latest_available_from` 记录同一事实，但只需由生产方写一次。
    """Record the source bytes, cohort policy, report periods, and graph counts.

    A consumer reads its own cutoff from this node instead of restating one.
    `03_graph_rag_qa` pinned the literal "2026-02-17" and broke the first time
    the artifact rolled a quarter forward; `latest_available_from` is the same
    fact, written once by the producer.
    """
    periods = sorted({row["report_date"] for row in holding_rows})
    return {
        "name": "ch23_13f",
        "source_sha256": SOURCE_SHA256,
        "source_rows": SOURCE_ROWS,
        "formation_report_date": periods[0],
        "latest_report_date": periods[-1],
        "latest_available_from": max(row["available_from"] for row in holding_rows),
        "report_period_count": len(periods),
        "institution_count": len(data_institutions),
        "stock_count": len(data_stocks),
        "holding_count": len(holding_rows),
        "cohort_policy": "earliest-report-period formation, fixed forward",
        "position_basis": "long equity only; reported put and call rows excluded",
    }


# %%
def read_graph_counts(session) -> dict[str, int]:
    # 中文说明
    # 加载完成后，读取持仓子图的精确计数。
    """Read the exact holdings-subgraph counts after loading."""
    return (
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


# %% [markdown]
# <a id="neo4j-loading-function"></a>
#
# ### Neo4j 加载函数
#
# 通过幂等的 `MERGE` 语句将机构、股票与持仓写入 Neo4j。


# %%
def load_13f_to_neo4j() -> dict:
    # 中文说明
    # 将 13F 数据写入 Neo4j 数据库。
    #
    # 返回统计字典，包含已载入实体数和关系数。
    """Load 13F data to Neo4j database.

    Returns stats dict with counts of loaded entities/relationships.
    """
    holding_rows = data_holdings_all_periods
    snapshot = build_graph_snapshot(holding_rows)
    # 显示文字：正在写入 Neo4j……
    print("Loading to Neo4j...")
    with NEO4J_DRIVER.session() as session:
        ensure_neo4j_constraints(session)
        clear_holdings_subgraph(session)
        session.run(INSTITUTION_QUERY, rows=data_institutions).consume()
        session.run(STOCK_QUERY, rows=data_stocks).consume()
        session.run(HOLDING_QUERY, rows=holding_rows).consume()
        session.run(
            "MERGE (s:GraphSnapshot {name: $snapshot.name}) SET s = $snapshot",
            snapshot=snapshot,
        ).consume()
        stats = read_graph_counts(session)
    expected = {
        "institutions": len(data_institutions),
        "stocks": len(data_stocks),
        "holdings": len(holding_rows),
        "sector_edges": len(data_stocks),
    }
    assert stats == expected, f"Neo4j load mismatch: {stats=} {expected=}"
    # 显示文字：已加载并验证：`{stats}`
    print(f"Loaded and verified: {stats}")
    # 显示文字：图快照：`{snapshot}`
    print(f"Graph snapshot: {snapshot}")
    return {**stats, **snapshot}


# %%
# 写入 Neo4j
neo4j_stats = load_13f_to_neo4j()

# %% [markdown]
# <a id="8-summary-statistics"></a>
#
# ## 8. 汇总统计量
#
# 此处构建的是两个大小不同的图。内存图只含最新报告期，供 §4-6 查询；Neo4j 包含全部报告期，以使 `03_graph_rag_qa` 能够回答截至某日的持仓问题。下表各行均说明统计的是哪一个图。

# %%
# 计算统计量
n_institutions = len(data_institutions)
n_stocks = len(data_stocks)
n_holdings = len(data_holdings)
n_sectors = len(sectors)

avg_holdings_per_inst = n_holdings / n_institutions if n_institutions > 0 else 0
avg_holders_per_stock = n_holdings / n_stocks if n_stocks > 0 else 0

max_crowding = max(len(h) for h in stock_holder_sets.values()) if stock_holder_sets else 0
most_crowded = []
for c, h in stock_holder_sets.items():
    if len(h) == max_crowding:
        node = graph.get_node(c)
        if node:
            name = node.properties.get("label") or node.properties.get("issuer", c)
            most_crowded.append(name)

max_sim = sim_df.row(0) if len(sim_df) > 0 else None

n_period_holdings = len(data_holdings_all_periods)
n_periods = len({row["report_date"] for row in data_holdings_all_periods})

# %%
summary_rows = [
    ("Data source", data_source),
    ("Institutions", n_institutions),
    ("Stocks", n_stocks),
    ("Sectors", n_sectors),
    ("HOLDS edges in the in-memory graph (latest period)", n_holdings),
    (
        "HOLDS edges in Neo4j",
        f"{n_period_holdings} across {n_periods} report periods",
    ),
    ("Avg holdings per institution (latest period)", f"{avg_holdings_per_inst:.1f}"),
    ("Avg holders per stock (latest period)", f"{avg_holders_per_stock:.1f}"),
    ("Max holders on one stock", f"{max_crowding} of {n_institutions}"),
    ("Stock pairs sharing a holder", len(sim_df)),
    ("Neo4j loaded", "Yes" if NEO4J_DRIVER else "No"),
]
if most_crowded:
    most_crowded.sort()
    summary_rows.insert(8, ("Most crowded stocks", ", ".join(most_crowded[:5])))
if max_sim:
    summary_rows.insert(
        -1,
        (
            "Pairs tied at the highest similarity",
            f"{len(top_group)} at {top_value:.3f}",
        ),
    )
summary_df = pl.DataFrame(
    {"Metric": [r[0] for r in summary_rows], "Value": [str(r[1]) for r in summary_rows]}
)
summary_df

# %% [markdown]
# 上述每个数字都来自本次实际运行的图，也均可从扁平 13F 表通过分组聚合得到。图的优势体现在多跳问题，例如“通过任意其他持有人与该管理人的持仓相连的股票”，图上一次遍历即可，表上却需要连续多次自连接。该表并非整个市场的统计；样本只有按规模选出的十家管理人与五十只证券。

# %% [markdown]
# <a id="9-verification"></a>
#
# ## 9. 验证

# %%
# 显示文字：数据源：`{data_source}`
print(f"Data source: {data_source}")
print(f"Neo4j: {'Connected' if NEO4J_DRIVER else 'Not connected'}")
# 显示文字：图谱：`{len(graph.nodes)}` 个节点，`{len(graph.edges)}` 条边
print(f"Graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges")
# 显示文字：已演示查询数：4
print("Queries demonstrated: 4")
# 显示文字：计算出的共同持仓股票对数量：`{len(similarities)}`
print(f"Co-ownership pairs computed: {len(similarities)}")
print()
if most_crowded:
    crowded_str = ", ".join(most_crowded[:3])
    # 显示文字：观测到的持有人数最高者：`{crowded_str}`（`{max_crowding}` 家持有人）
    print(f"Highest observed holder count: {crowded_str} ({max_crowding} holders)")
    # 显示文字：这里描述持有人重叠程度，没有评估它对收益率的影响。
    print("This is descriptive ownership overlap; return effects are not evaluated.")

completion_record = {
    "source_sha256": SOURCE_SHA256,
    "source_rows": SOURCE_ROWS,
    "formation_report_date": neo4j_stats["formation_report_date"],
    "latest_report_date": neo4j_stats["latest_report_date"],
    "latest_available_from": neo4j_stats["latest_available_from"],
    "report_period_count": n_periods,
    "institutions": n_institutions,
    "stocks": n_stocks,
    "holdings_latest": n_holdings,
    "holdings_all_periods": n_period_holdings,
    "sector_edges": neo4j_stats["sector_edges"],
    "graph_nodes": len(graph.nodes),
    "graph_edges": len(graph.edges),
    "shared_holding_pairs": len(similarities),
    "max_holder_count": max_crowding,
    "highest_jaccard": float(max_sim[2]) if max_sim else None,
}
print("COMPLETION_RECORD=" + json.dumps(completion_record, sort_keys=True))
NEO4J_DRIVER.close()

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **13F 申报形成二部图**：用 HOLDS 边连接机构和股票，边上保存市值、股数、对应持仓报告期以及公开申报日期。逐季比较和历史时点查询需要不同的日期；若混用，一个方向会前视，另一个方向会使季度错位。
#
# 2. **13F 不能代表完整组合，期权行也不能视作股票所有权。** 若某机构申报持有一家发行人的看跌期权，该发行人价格下跌时机构获利。把它与股票一并计入 `value`，就会混淆看空与看多。运行时会报告因此排除了多少。排除的份额相对于申报总值远非舍入小数；若加回，还会改变按规模排序的管理人名次。`22_rag_financial_research/07` 也出于相同原因作相同排除。
#
# 3. **图查询可直接表达持股模式**：共同持仓、网络路径以及跨多跳的行业聚合均可用一次 Cypher 遍历表达，等价的 SQL 需要对持仓表作自连接。本篇未对 Cypher 与 SQL 的执行时间进行基准测试。
#
# 4. **只有十家可能持有人时，相似度相当粗略。** 本例 Jaccard 得分为小整数之比，许多股票对挤在少数几个数值上。排序列表顶部实际上是靠字母顺序打破的并列。本篇报告最高分处有多少对，不把其中十对误报成排名。共同持股结构与收益率相关性是否有关，本篇没有衡量，也难以用这么小的机构组辨别。
#
# 5. **证券以 CUSIP 标识，而非以名称标识。** 同一季度里，不同管理人对同一家发行人也可能使用不同拼法。按 `(cusip, issuer)` 汇总持仓会把两种拼法当作两只股票加入样本，Neo4j 却按 CUSIP 执行 `MERGE` 并将其合回一只，导致样本声称的规模超过图中实有规模。正是加载计数断言发现了这个问题。运行时会列出被合并的 CUSIP。
#
# 6. **两个“图规模”分别统计的是两张图。** 内存图仅保留最新报告期，供 §4-6 查询；Neo4j 保存全部报告期，满足 `03_graph_rag_qa` 的需要。汇总表标明各行统计哪张图，`GraphSnapshot` 也为下游记录相同事实，让使用者直接读取截止日期。
#
# **后续内容**：参见 `07_dynamic_kg_temporal`，了解持股图如何随
# 时间演变，以及如何据此检测机构持仓趋势。
#
# **教材**：第 23.4 节讨论持股图特征（拥挤度、“聪明钱”
# 集中度、持股 HHI、共同持股 Jaccard 相似度）；第 23.7 节讨论知识图谱模式的生产工程决策，以及如何用 EDGAR 数据进行季度增量更新。
