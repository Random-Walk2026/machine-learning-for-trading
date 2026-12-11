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
# <a id="temporal-knowledge-graphs-with-leakage-controls"></a>
#
# # 时序知识图谱与信息泄漏控制
#
# **第 23 章：金融人工智能中的知识图谱** | 第 23.6 节
#
# **Docker 镜像**：`ml4t`
#
# > **需要 Neo4j**：本笔记本查询 Neo4j 图数据库。
# > 请先启动 Neo4j，再运行笔记本：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t python 23_knowledge_graphs/07_dynamic_kg_temporal.py
# > ```
#
#
# 本篇使用 `08_8k_event_extraction.py` 载入的真实 8-K 事件图谱，通过明确区分事件、公开披露与提取时间戳，演示如何分析时序知识图谱并控制信息泄漏。
#
# **学习目标**：
# - 通过三个时间戳从知识图谱构建遵守截止时点的快照
# - 计算连续快照之间的关系变动，将其作为动态特征
# - 验证可见图不包含截止日期之后才披露的事件
# - 理解事件发生时间、公开披露时间和提取时间有何不同
#
# **教材对应内容**：第 23 章第 23.6 节（时间一致性与防止信息泄漏的评估）
#
# **先修内容**：请先运行 `08_8k_event_extraction.py`，将带有时间戳的事件写入 Neo4j。

# %%
# 中文说明
# 时序知识图谱与信息泄漏控制：在分析时序图时避免引入未来信息。
"""Temporal Knowledge Graphs with Leakage Controls - leakage-safe temporal KG analysis."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from IPython.display import display

from utils.paths import get_output_dir
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
WINDOW_DAYS = 90
CUTOFF_LAG_DAYS = 60

# %%
OUTPUT_DIR = get_output_dir(23, "dynamic_kg_temporal")
# 显示文字：输出目录：`{OUTPUT_DIR}`
print(f"Output directory: {OUTPUT_DIR}")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")


# %% [markdown]
# <a id="1-load-the-real-temporal-event-graph"></a>
#
# ## 1. 加载真实时序事件图
#
# 直接从 Neo4j 查询事件知识图谱。每条关系都携带三个日期：从申报文本提取的事件日期、信息公开时的申报日期，以及流水线实际生成该条图谱边的提取日期。


# %% [markdown]
# `GraphSnapshot` 标签由不止一本笔记本使用。`05_institutional_holdings_kg` 也为 13F 图写入了一个该标签的节点，而它没有 `extraction_time`。Neo4j 排序时将空值排在所有非空值之上，所以两本笔记本均在同一数据库运行后，`ORDER BY extraction_time DESC LIMIT 1` 会选到 13F 快照，接着 `WHERE
# r.run_id = snapshot.run_id` 对一个不存在的属性作比较，最终查询返回空结果。按本章自己建议的运行顺序就可能触发这一问题，而且没有报错。
#
# `08_8k_event_extraction` 为自己的快照加上 `snapshot_kind: '8k_events'` 标记，因此匹配时明确指定生产方，避免取到碰巧排在第一位的节点。

# %%
SNAPSHOT_KIND = "8k_events"

TEMPORAL_EVENT_QUERY = """
MATCH (snapshot:GraphSnapshot {snapshot_kind: $snapshot_kind})
WITH snapshot ORDER BY snapshot.extraction_time DESC LIMIT 1
MATCH (company:Company)-[r]->(target)
WHERE r.run_id = snapshot.run_id
  AND type(r) IN ['APPOINTED', 'ACQUIRED', 'ANNOUNCED', 'VALUED_AT']
  AND r.event_id IS NOT NULL
  AND r.event_time IS NOT NULL
  AND r.public_time IS NOT NULL
  AND r.extraction_time IS NOT NULL
RETURN r.event_id AS event_id,
       company.name AS subject,
       type(r) AS relation,
       coalesce(target.name, target.description, target.value_text) AS object,
       r.event_time AS event_time,
       r.public_time AS public_time,
       date(r.extraction_time) AS extraction_time,
       snapshot.run_id AS source_run_id,
       snapshot.source_sha256 AS source_sha256,
       snapshot.model AS extractor_model,
       snapshot.model_revision AS extractor_model_revision
ORDER BY public_time, subject, relation, object
"""


# %% [markdown]
# 在 Polars 应用严格日期模式之前，先将 Neo4j 时间值转换为 ISO 字符串。


# %%
def to_iso_date(value) -> str | None:
    # 中文说明
    # 将 Neo4j 时间值转换为 ISO 格式。
    """Convert a Neo4j temporal value to its ISO representation."""
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


# %% [markdown]
# 查询最新的完整提取器快照，并在每条返回边上保留不可变的数据源标识和模型标识。


# %%
def load_temporal_events() -> pl.DataFrame:
    # 中文说明
    # 从 Neo4j 加载真实的时序知识图谱边。
    """Load real temporal KG edges from Neo4j."""
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError(
            "Neo4j support requires the `neo4j` Python driver. Install project dependencies first."
        ) from exc

    try:
        with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver:
            driver.verify_connectivity()
            with driver.session() as session:
                available = session.run(
                    "MATCH (s:GraphSnapshot) RETURN coalesce(s.snapshot_kind, 'unlabelled') "
                    "AS kind, count(s) AS count ORDER BY kind"
                ).data()
                rows = [
                    record.data()
                    for record in session.run(TEMPORAL_EVENT_QUERY, snapshot_kind=SNAPSHOT_KIND)
                ]
    except Exception as exc:
        raise RuntimeError(
            f"Neo4j is required at {NEO4J_URI}. Run 08_8k_event_extraction.py first."
        ) from exc

    if not rows:
        raise RuntimeError(
            f"No {SNAPSHOT_KIND} snapshot with timestamped edges found in Neo4j. "
            f"Snapshots present: {available}. Run 08_8k_event_extraction.py first."
        )

    normalized_rows = [
        {
            **row,
            "event_time": to_iso_date(row["event_time"]),
            "public_time": to_iso_date(row["public_time"]),
            "extraction_time": to_iso_date(row["extraction_time"]),
        }
        for row in rows
    ]

    return pl.DataFrame(normalized_rows).with_columns(
        [
            pl.col("event_time").cast(pl.Date),
            pl.col("public_time").cast(pl.Date),
            pl.col("extraction_time").cast(pl.Date),
        ]
    )


# %%
events = load_temporal_events()
# 显式调用 display()。若数据框不是单元的最后一个表达式，它不会自行显示，而下面还有两次打印。
display(events.head(10))
# 显示文字：已载入的时序事件数：`{len(events)}`
print(f"Temporal events loaded: {len(events)}")
# 显示文字：公开披露日期：`{events['public_time'].min()}` 至 `{events['public_time'].max()}`
print(f"Public date range: {events['public_time'].min()} to {events['public_time'].max()}")


# %% [markdown]
# <a id="2-lag-diagnostics"></a>
#
# ## 2. 时间滞后诊断
#
# 事件图可直接呈现披露和提取的延迟。
#
# 披露滞后带有正负号。若一份 8-K 公告某职位任命下月生效，则事件日期晚于申报日期，滞后为负，`post_disclosure_effective_date` 统计这种情况。早期版本在求均值前将负值截为零，但绘制直方图却使用原始列，使打印的均值和图中均值虽同名、数值却不同。现在不再截断：负滞后本身就是申报所表达的事实。


# %%
events = events.with_columns(
    [
        (pl.col("public_time") - pl.col("event_time")).dt.total_days().alias("disclosure_lag_days"),
        (pl.col("extraction_time") - pl.col("public_time"))
        .dt.total_days()
        .alias("extraction_lag_days"),
        (pl.col("subject") + "|" + pl.col("relation") + "|" + pl.col("object")).alias("triple"),
    ]
).with_columns((pl.col("disclosure_lag_days") < 0).alias("post_disclosure_effective_date"))

lag_summary = events.select(
    [
        pl.len().alias("events"),
        pl.col("subject").n_unique().alias("companies"),
        pl.col("relation").n_unique().alias("relation_types"),
        pl.col("post_disclosure_effective_date").sum().alias("future_effective_dates"),
        pl.col("disclosure_lag_days").mean().alias("avg_disclosure_lag_days"),
        pl.col("disclosure_lag_days").min().alias("min_disclosure_lag_days"),
        pl.col("disclosure_lag_days").max().alias("max_disclosure_lag_days"),
        pl.col("extraction_lag_days").mean().alias("avg_extraction_lag_days"),
    ]
)
# 显示文字：滞后汇总：
print("Lag summary:")
print(lag_summary)

# 每条边以 event_id 识别，08 号笔记本也以此进行合并，所以两份申报即使报告相同的三元组，也代表两条边。以下两个计数的差异反映本次数据中这类重复出现的程度。
if events["event_id"].n_unique() != events.height:
    raise RuntimeError("two edges share an event_id, so the graph key is not unique")
# 显示文字：边：`{events.height}` 个事件，覆盖 `{events['triple'].n_unique()}` 个不同的主语－关系－宾语三元组
print(
    f"Edges: {events.height} events over {events['triple'].n_unique()} distinct "
    f"subject-relation-object triples"
)

# %% [markdown]
# <a id="temporal-event-distribution"></a>
#
# ### 时序事件分布
#
# 对照事件何时发生、何时公开。

# %%
RELATION_COLORS = {
    "ANNOUNCED": COLORS["blue"],
    "APPOINTED": COLORS["amber"],
    "ACQUIRED": COLORS["copper"],
    "VALUED_AT": COLORS["slate"],
}

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

# 面板（a）：按关系类型绘制事件时间线
relations = sorted(events["relation"].unique().to_list())
for rtype in relations:
    subset = events.filter(pl.col("relation") == rtype)
    axes[0].scatter(
        subset["public_time"].to_list(),
        [rtype] * subset.height,
        alpha=0.7,
        s=50,
        color=RELATION_COLORS.get(rtype, COLORS["silver_muted"]),
    )
# 显示文字：公开披露日期
axes[0].set_xlabel("Public disclosure date")
# 显示文字：按关系类型观察披露随时间的分布
axes[0].set_title("Disclosures over time, by relation", loc="left")
axes[0].tick_params(axis="x", rotation=30)

# 面板（b）：按区间分组，而非画等宽直方图。绝大部分观测集中在单个值，若用等宽箱，一个离群值决定的宽范围会掩盖这一集中现象。
LAG_BUCKETS = [
    ("Effective after\nthe filing", lambda lag: lag < 0),
    ("Same day", lambda lag: lag == 0),
    ("1 to 7 days", lambda lag: 1 <= lag <= 7),
    ("8 to 30 days", lambda lag: 8 <= lag <= 30),
    ("Over 30 days", lambda lag: lag > 30),
]
lags = events["disclosure_lag_days"].drop_nulls().to_list()
bucket_counts = [sum(1 for lag in lags if test(lag)) for _, test in LAG_BUCKETS]
if sum(bucket_counts) != len(lags):
    raise RuntimeError("the lag buckets do not partition the observed lags")
bars = axes[1].bar([label for label, _ in LAG_BUCKETS], bucket_counts, color=COLORS["amber"])
for bar, count in zip(bars, bucket_counts, strict=True):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        str(count),
        ha="center",
        fontweight="bold",
    )
axes[1].set_ylabel("Events")
axes[1].tick_params(axis="x", labelsize=8)
# 显示文字：从事件日期到披露日期
axes[1].set_title("Event date to disclosure date", loc="left")

# 显示文字：事件何时发生，又何时披露
# 显示文字：一次提取运行，涉及 `{events['subject'].n_unique()}` 家公司的 `{events.height}` 条边
add_message_title(
    axes[0],
    "When the events happened, and when they were disclosed",
    subtitle=(
        f"one extraction run over {events.height} edges from "
        f"{events['subject'].n_unique()} companies"
    ),
)
# 显示文字：两幅图。左侧散点图在日期轴上标出 `{events.height}` 次披露，每种关系类型占一行，共 `{len(relations)}` 行。右侧条形图按事件日期至披露日期的带符号滞后分组：
show_with_alt(
    fig,
    f"Two panels. The left scatter places {events.height} disclosures on a date axis, "
    f"one row per relation type, across {len(relations)} rows. The right bar chart "
    f"buckets the signed lag from event date to disclosure date: "
    + ", ".join(
        f"{count} {label.replace(chr(10), ' ').lower()}"
        for (label, _), count in zip(LAG_BUCKETS, bucket_counts, strict=True)
    )
    + ".",
)

# %% [markdown]
# 面板（a）分关系类型将每次披露标在日期轴上；面板（b）显示事件至披露的带符号滞后，与上面计算均值的是同一列。零左侧的观测对应“先公告、后生效”的事件，所以不应截去负值。第 5 节接着衡量可见图在固定窗口之间如何增长，不将本次运行视为全部 8-K 事件的代表性样本。

# %% [markdown]
# <a id="3-cutoff-date-filtering"></a>
#
# ## 3. 按截止日期筛选
#
# 用公开披露时间构建历史时点切片，而非依据事件发生时间。


# %%
def visible_at_cutoff(df: pl.DataFrame, cutoff_date: date) -> pl.DataFrame:
    # 中文说明
    # 仅返回截至指定日期已公开的边。
    """Return only edges that were public by the cutoff date."""
    return df.filter(pl.col("public_time") <= cutoff_date)


latest_public = events["public_time"].max()
cutoff = latest_public - timedelta(days=CUTOFF_LAG_DAYS)
visible = visible_at_cutoff(events, cutoff)
hidden = events.filter(pl.col("public_time") > cutoff)

# 显示文字：截止日期：`{cutoff}`
print(f"Cutoff date: {cutoff}")
# 显示文字：截止时可见：`{len(visible)}`
print(f"Visible at cutoff: {len(visible)}")
# 显示文字：晚于截止日期、不可见：`{len(hidden)}`
print(f"Hidden after cutoff: {len(hidden)}")


# %% [markdown]
# <a id="4-temporal-snapshots"></a>
#
# ## 4. 时序快照
#
# 将公开事件流汇入固定窗口，所有快照遵守同一条防泄漏规则。


# %%
def build_snapshots(df: pl.DataFrame, window_days: int) -> pl.DataFrame:
    # 中文说明
    # 按固定宽度的窗口汇总时序知识图谱活动。
    """Aggregate temporal KG activity into fixed-width windows."""
    start = df["public_time"].min()
    end = df["public_time"].max()
    if start is None or end is None:
        return pl.DataFrame()

    rows = []
    window_start = start
    window = 0
    while window_start <= end:
        window_end = window_start + timedelta(days=window_days)
        window_df = df.filter(
            (pl.col("public_time") >= window_start) & (pl.col("public_time") < window_end)
        )
        rows.append(
            {
                "window": window,
                "start": window_start,
                "end": window_end,
                "n_edges": len(window_df),
                "n_subjects": window_df["subject"].n_unique() if len(window_df) else 0,
                "n_objects": window_df["object"].n_unique() if len(window_df) else 0,
                "n_relations": window_df["relation"].n_unique() if len(window_df) else 0,
            }
        )
        window += 1
        window_start = window_end

    return pl.DataFrame(rows)


# %%
snapshots = build_snapshots(visible, WINDOW_DAYS)
# 显示文字：快照汇总：
print("Snapshot summary:")
print(snapshots)


# %% [markdown]
# <a id="5-graph-growth-across-windows"></a>
#
# ## 5. 图在不同窗口间的增长
#
# 将每个窗口结束时图中可见的内容，与前一窗口结束时的内容进行比较。
#
# 这些窗口将事件互斥地分组：每个事件只有一个披露日期，恰好落在一个窗口。因此若直接比较两个单独窗口的内容，当前窗口的每条边都算新增，前一窗口的每条边都算删除，两者的并集大小等于数量之和，各种输入的每个窗口所得比值都为一。早期版本把这个数报告为 `relationship_churn`，实则它由划分方式决定，并非图的属性。另外，该版本用三元组而非事件作为键，而三元组不会被这些窗口互斥划分，所以输出的常数甚至与本身构造应当产生的常数也不完全对应。
#
# 真正会随窗口变化的比较对象，是截至各窗口末读者可见的累计状态。由于披露不会被撤回，删除数仍为零。代码对此作断言，而非当作可能变化的结果上报。


# %%
def graph_growth(df: pl.DataFrame, window_days: int) -> pl.DataFrame:
    # 中文说明
    # 每个窗口末的累计边数，以及本窗口新增边数。
    """Cumulative edge counts and per-window additions at each window end."""
    snapshots = build_snapshots(df, window_days)
    if snapshots.is_empty():
        return pl.DataFrame()

    rows = []
    previous_edges: set[str] = set()
    for row in snapshots.iter_rows(named=True):
        visible_so_far = df.filter(pl.col("public_time") < row["end"])
        current_edges = set(visible_so_far["event_id"].to_list())
        added = current_edges - previous_edges
        dropped = previous_edges - current_edges
        if dropped:
            raise RuntimeError(
                f"{len(dropped)} edges left the cumulative graph at window {row['window']}; "
                "a public disclosure is not retracted, so this cannot happen"
            )
        rows.append(
            {
                "window": row["window"],
                "start": row["start"],
                "window_edges": row["n_edges"],
                "cumulative_edges": len(current_edges),
                "cumulative_triples": visible_so_far["triple"].n_unique(),
                "added_edges": len(added),
                "growth_rate": len(added) / len(previous_edges) if previous_edges else None,
            }
        )
        previous_edges = current_edges

    return pl.DataFrame(rows)


# %%
growth = graph_growth(visible, WINDOW_DAYS)
# 显示文字：图谱增长情况：
print("Graph growth:")
print(growth)


# %% [markdown]
# <a id="6-leakage-tests"></a>
#
# ## 6. 信息泄漏检查
#
# 最显而易见的检查其实起不到检验作用。`visible` 本来就是 `public_time <=
# cutoff` 生成的数据表，再检查其中是否存在满足 `public_time > cutoff` 的行，只不过重新应用构表谓词的否定。无论输入如何，哪怕截止规则本身有错，结果也总为零。打印“泄漏检查通过：True”，只能说明 Polars 正常执行了筛选。
#
# 三时间戳模型用来揭示仅看披露时间发现不了的泄漏。每条边都带有 `extraction_time`，即流水线实际生成该边的日期。图中的所有边都来自同一次提取，而提取在全部原始事件之后才进行。所以即使披露日期合格，站在截止时点的读者也不可能拥有其中任何一条图谱边。第二项检查衡量的正是这一点；对于一次性提取的图，它按构造就不可能通过。这种问题单靠快照清单和提取器版本无法解决。


# %%
def disclosure_filter_postcondition(df: pl.DataFrame, cutoff_date: date) -> int:
    # 中文说明
    # 切片中在截止日期后才披露的行数。按构造，对任何输入均为零。
    """Rows in the slice disclosed after the cutoff. Zero for every input, by construction."""
    return df.filter(pl.col("public_time") > cutoff_date).height


def edges_extracted_after(df: pl.DataFrame, cutoff_date: date) -> pl.DataFrame:
    # 中文说明
    # 截止时可见、但流水线到截止日期之后才生成的边。
    """Visible edges the pipeline did not produce until after the cutoff."""
    return df.filter(pl.col("extraction_time") > cutoff_date)


postcondition_violations = disclosure_filter_postcondition(visible, cutoff)
if postcondition_violations:
    raise RuntimeError(
        f"{postcondition_violations} rows survived their own filter, which is impossible"
    )

late_extraction = edges_extracted_after(visible, cutoff)
late_share = late_extraction.height / visible.height if visible.height else 0.0
# 显示文字：截止后披露却仍可见：`{postcondition_violations}`
print(f"Disclosed after the cutoff and still visible: {postcondition_violations}")
# 显示文字：截止后提取却仍可见：`{visible.height}` 条中有 `{late_extraction.height}` 条（`{late_share:.0%}`）
print(
    f"Extracted after the cutoff and still visible: {late_extraction.height} of "
    f"{visible.height} ({late_share:.0%})"
)
if late_extraction.height:
    # 显示文字：最早提取日期：`{late_extraction['extraction_time'].min()}`，截止日期：`{cutoff}`
    print(f"  earliest extraction: {late_extraction['extraction_time'].min()}, cutoff: {cutoff}")

# %% [markdown]
# **发现**：每一条可见边实际上都在截止日期之后才提取，因为本
# 图来自一次提取运行，而且该运行晚于可能查询的所有历史截止日期。回测若把快照视作截止时点可用，就使用了一张当时尚不存在的图；按披露时间筛选无法解决。两种解决方法都需要改动流水线：定期运行提取器，以各次实际提取日期分别保存边；或者直到 `extraction_time <= cutoff` 时才准许使用一条边。在单次生成的图上，后一规则会明确显示当时没有任何可供交易的边。


# %% [markdown]
# <a id="7-persist-outputs"></a>
#
# ## 7. 持久化输出
#
# 除 Parquet 文件外，还写出 `snapshot_manifest.json`，记录截止日期、窗口、上游提取器标识和各 Parquet 文件的 SHA-256。这份清单是 §23.6 流程中*记录快照哈希与提取器版本*一项的审核依据：读者可据此复现当时定义的可见图状态，并核实下游特征确实基于这份快照计算。


# %%
def write_snapshot_manifest(
    out_dir: Path,
    cutoff_date: date,
    window_days: int,
    cutoff_lag_days: int,
    source_graph: dict[str, str],
    parquet_frames: dict[str, pl.DataFrame],
) -> Path:
    # 中文说明
    # 写入 snapshot_manifest.json，包含每个 Parquet 文件的行数和 SHA-256。
    """Write snapshot_manifest.json with per-parquet row counts and SHA-256."""
    artifacts = {}
    for filename, df in parquet_frames.items():
        path = out_dir / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        artifacts[filename] = {"rows": df.height, "sha256": digest}
    manifest = {
        "manifest_version": "1.0",
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cutoff_date": cutoff_date.isoformat(),
        "window_days": window_days,
        "cutoff_lag_days": cutoff_lag_days,
        "source_graph": source_graph,
        "artifacts": artifacts,
    }
    manifest_path = out_dir / "snapshot_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


# %%
events.write_parquet(OUTPUT_DIR / "temporal_events.parquet")
visible.write_parquet(OUTPUT_DIR / "visible_at_cutoff.parquet")
snapshots.write_parquet(OUTPUT_DIR / "temporal_snapshots.parquet")
growth.write_parquet(OUTPUT_DIR / "graph_growth.parquet")

source_run_ids = events["source_run_id"].unique().to_list()
if len(source_run_ids) != 1:
    raise RuntimeError(f"Expected one extractor run, found {source_run_ids}")

manifest_path = write_snapshot_manifest(
    out_dir=OUTPUT_DIR,
    cutoff_date=cutoff,
    window_days=WINDOW_DAYS,
    cutoff_lag_days=CUTOFF_LAG_DAYS,
    source_graph={
        "neo4j_uri": NEO4J_URI,
        "upstream_extractor": "08_8k_event_extraction.py",
        "upstream_run_id": source_run_ids[0],
        "source_sha256": events["source_sha256"].unique().item(),
        "extractor_model": events["extractor_model"].unique().item(),
        "extractor_model_revision": events["extractor_model_revision"].unique().item(),
    },
    parquet_frames={
        "temporal_events.parquet": events,
        "visible_at_cutoff.parquet": visible,
        "temporal_snapshots.parquet": snapshots,
        "graph_growth.parquet": growth,
    },
)

print(f"Saved: {OUTPUT_DIR / 'temporal_events.parquet'}")
print(f"Saved: {OUTPUT_DIR / 'visible_at_cutoff.parquet'}")
print(f"Saved: {OUTPUT_DIR / 'temporal_snapshots.parquet'}")
print(f"Saved: {OUTPUT_DIR / 'graph_growth.parquet'}")
print(f"Saved: {manifest_path}")


# %% [markdown]
# <a id="8-verification"></a>
#
# ## 8. 验证


# %%
print("\n" + "=" * 70)
print("NOTEBOOK EXECUTION COMPLETE")
print("=" * 70)
# 显示文字：时序事件：`{len(events)}`
print(f"Temporal events: {len(events)}")
# 显示文字：截止时可见：`{len(visible)}`
print(f"Visible at cutoff: {len(visible)}")
# 显示文字：晚于截止日期、不可见：`{len(hidden)}`
print(f"Hidden after cutoff: {len(hidden)}")
# 显示文字：截止日期：`{cutoff}`
print(f"Cutoff date: {cutoff}")
# 显示文字：生效日期在未来的事件：`{lag_summary['future_effective_dates'][0]}`
print(f"Future effective dates: {lag_summary['future_effective_dates'][0]}")
# 显示文字：平均披露滞后（天）：`{lag_summary['avg_disclosure_lag_days'][0]:.1f}`
print(f"Average disclosure lag (days): {lag_summary['avg_disclosure_lag_days'][0]:.1f}")
# 显示文字：平均提取滞后（天）：`{lag_summary['avg_extraction_lag_days'][0]:.1f}`
print(f"Average extraction lag (days): {lag_summary['avg_extraction_lag_days'][0]:.1f}")
# 显示文字：截止后披露却仍可见：`{postcondition_violations}`
print(f"Disclosed after the cutoff and still visible: {postcondition_violations}")
# 显示文字：截止后提取却仍可见：`{visible.height}` 条中有 `{late_extraction.height}` 条
print(f"Extracted after the cutoff and still visible: {late_extraction.height} of {visible.height}")


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **三个时间戳回答三个不同的问题。** 事件日期说明何时发生，披露日期说明读者何时可能得知，提取日期说明本流水线何时真正生成图谱边。按第一个设截止会造成前视；按第二个设截止，对应历史时点公开信息检索；第三个则决定图本身当时是否已存在。
# 2. **重复自己筛选逻辑的检验永远无法失败。** 对 `public_time <= cutoff` 生成的数据表再问有无满足 `public_time > cutoff` 的行，任何输入都返回零，包括截止逻辑有错的输入。这只是后置条件。把它称为泄漏检验，会让一张在截止时点尚无任何边存在的图，也报告为无泄漏。
# 3. **本图实际存在的是提取时间泄漏。** 所有可见边的生成时间晚于所查询的历史截止时点，因此回测读取的是当时尚不存在的图。修复要改变流水线。
# 4. **互斥窗口会使变动率恒定。** 每次披露只落入一个窗口，逐窗口比较时新增与删除之和就等于并集大小，任何输入、任何窗口的比率都为一。比较累计状态，才能衡量会变化的对象。
#
# 5. **快照清单证明身份与来源，却不保证数据足以用于交易。** 截止日期、窗口、上游运行和各文件哈希使当前状态可复现。能否据以进行历史交易模拟，还须通过上面的提取时间检查。
#
# **后续内容**：如何将图结构转换成
# 可用于机器学习的特征，见 `09_knowledge_graph_features.py`；完整的时间一致性框架见第 23.6 节。
