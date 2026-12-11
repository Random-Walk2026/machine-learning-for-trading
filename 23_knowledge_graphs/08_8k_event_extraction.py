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
# <a id="corporate-event-extraction-from-sec-8-k-filings-at-scale"></a>
#
# # 从 SEC 8-K 申报中批量提取公司事件
#
# **第 23 章：金融人工智能中的知识图谱** | 第 23.6 节
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **需要 Neo4j 和 GPU**：本笔记本使用 Neo4j 图数据库，并用 GPU
# > 运行命名实体识别或嵌入模型：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t-gpu python 23_knowledge_graphs/08_8k_event_extraction.py
# > ```
#
#
# 本篇演示如何从 SEC 8-K 申报中批量提取事件，结合大语言模型批量推断与确定性的模式规范化，构建公司事件知识图谱。
#
# **学习目标**：
# - 从 8-K 申报中提取结构化事件四元组（主语、关系、宾语、时间戳）
# - 依据明确声明的模式验证并规范化提取结果
# - 使用高效的 UNWIND 批操作将事件图载入 Neo4j
# - 编写查询公司事件数据的时序 Cypher 语句
#
# **教材对应内容**：第 23 章第 23.6 节（时间一致性与防止信息泄漏的评估）
#
# **先修内容**：应熟悉 `02_supply_chain_kg_construction` 笔记本；
# 图数据加载需要 Neo4j，事件提取需要在 GPU 上运行 Qwen 模型。

# %%
# 中文说明
# 从 SEC 8-K 申报中批量提取公司事件。
"""Corporate Event Extraction from SEC 8-K Filings at Scale."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import textwrap
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import matplotlib.pyplot as plt
import polars as pl
import torch

from data import load_sec_filings
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
# 正式运行的默认值，测试时由 Papermill 覆盖。已准备好的 SP100 8-K 语料约含 1,249 份申报，覆盖 101 家 SP100 企业，日期为 2020-2025 年。为控制演示开销，笔记本正文以 50 份申报为例。设 MAX_FILINGS=0 可处理全部已准备语料（运行时间约为 10 倍）。
MAX_FILINGS = 50

# 大语言模型使用本地 HuggingFace transformers 检查点，加载到 CUDA。默认 Qwen/Qwen2.5-7B-Instruct（fp16 约 14 GB，使用 24 GB GPU 绰绰有余）。另一选择是 Qwen/Qwen3-8B（fp16 约 16 GB，原生支持思考模式）。只有 Qwen3 系列可设 ENABLE_THINKING=True；ENABLE_THINKING=True 时，思维链会占用 token，应将 MAX_NEW_TOKENS 提高至约 2048。
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
ENABLE_THINKING = False
MAX_NEW_TOKENS = 512

# 大语言模型推断批量大小
BATCH_SIZE = 4  # 由于提示词更长，批量小于供应链提取案例

# 贪心解码有助于固定不同运行间的输出。开启采样（do_sample=True）时，即使温度很低，验证通过率、修正次数与事件总数也会在不同运行间漂移；详见第 23 章的诊断方法。
DO_SAMPLE = False
SEED = 42

# %%
set_global_seeds(SEED)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% [markdown]
# <a id="infrastructure-detection"></a>
#
# ## 检测基础设施
#
# 检测可用基础设施：运行 Qwen2.5-7B 的 GPU，以及存储图谱的 Neo4j。

# %%
# 正式提取必须由 GPU 支持。
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required for the Qwen event-extraction run.")
print(f"GPU: {torch.cuda.get_device_name(0)}")
# 显示文字：显存：`{torch.cuda.get_device_properties(0).total_memory / 1000000000.0:.1f}` GB
print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# %%
# Neo4j 连接设置（取自环境变量或默认值）
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

from neo4j import GraphDatabase

NEO4J_DRIVER = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
NEO4J_DRIVER.verify_connectivity()
print(f"Neo4j connected: {NEO4J_URI}")

# %%
# 仅加载已固定版本的本地检查点。正式执行不得从网络下载模型。
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as transformers_logging

transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()

# 显示文字：正在加载本地检查点 `{MODEL_NAME}`……
print(f"Loading local checkpoint {MODEL_NAME}...")
LLM_TOKENIZER = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    revision=MODEL_REVISION,
    padding_side="left",
    local_files_only=True,
)
if LLM_TOKENIZER.pad_token is None:
    LLM_TOKENIZER.pad_token = LLM_TOKENIZER.eos_token
LLM_MODEL = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    revision=MODEL_REVISION,
    dtype=torch.float16,
    device_map="cuda",
    local_files_only=True,
)
if LLM_MODEL.config._name_or_path != MODEL_NAME:
    raise RuntimeError(
        f"Loaded model identity {LLM_MODEL.config._name_or_path!r} != {MODEL_NAME!r}"
    )
parameter_devices = {parameter.device.type for parameter in LLM_MODEL.parameters()}
if parameter_devices != {"cuda"}:
    raise RuntimeError(f"Qwen parameters are not exclusively on CUDA: {parameter_devices}")
if not DO_SAMPLE:
    LLM_MODEL.generation_config.temperature = None
    LLM_MODEL.generation_config.top_p = None
    LLM_MODEL.generation_config.top_k = None
# 显示文字：大语言模型已加载到 `{next(LLM_MODEL.parameters()).device}`；批量大小为 `{BATCH_SIZE}`
print(f"LLM loaded on {next(LLM_MODEL.parameters()).device}; batch size: {BATCH_SIZE}")

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 事件模式与提取参数。

# %%
# 按 SEC 8-K 条目编号定义的事件类型
EVENT_TYPES = {
    "1.01": "Material Agreement",
    "2.01": "Acquisition/Disposition",
    "5.02": "Executive Change",
    "7.01": "Regulation FD Disclosure",
    "8.01": "Other Events",
}

RELATIONSHIP_TYPES = ["ANNOUNCED", "APPOINTED", "ACQUIRED", "VALUED_AT"]
META_TYPES = [
    "EXECUTIVE_CHANGE",
    "ACQUISITION",
    "STRATEGIC_PARTNERSHIP",
    "DISCLOSURE",
]

# CheckRules 验证设置
MAX_ENTITY_WORDS = 5
VALID_RELATIONS = set(RELATIONSHIP_TYPES)

# %% [markdown]
# <a id="2-8-k-filing-data"></a>
#
# ## 2. 8-K 申报数据
#
# 加载已准备好的不可变 8-K 语料。缺少输入即停止运行。


# %% [markdown]
# <a id="which-items-a-filing-reports"></a>
#
# ### 一份申报报告了哪些条目
#
# 8-K 会指明所报告的条目，提示词将条目作为上下文交给模型。一份申报可能同时报告多项。已存储的文本中完全找不到条目名也是真实情况，因为保存的是摘录，条目标题可能在摘录之外。
#
# 因此，这里返回条目列表，而非只取第一个匹配。没有识别到条目就写“未识别”，避免回退为“其他事件”并错误地告诉模型这是一份其他事件披露。下文统计两种情况的出现次数。二者都不罕见：已准备申报中有相当一部分的文本未写出任何条目，另有几十份报告两项；旧代码会只返回其中在模式中排得靠前的一项。


# %%
def detect_item_numbers(text: str) -> list[str]:
    # 中文说明
    # 按模式规定的顺序，列出申报正文中出现的全部 8-K 条目编号。
    """Every 8-K item number named in the filing text, in schema order."""
    return [item_num for item_num in EVENT_TYPES if f"Item {item_num}" in text]


def describe_items(items: list[str]) -> str:
    # 中文说明
    # 将已识别条目整理为提取提示词可用的文本。
    """Render the detected items for the extraction prompt."""
    if not items:
        return "not identified in the stored text"
    return "; ".join(f"{item} ({EVENT_TYPES[item]})" for item in items)


# %% [markdown]
# <a id="immutable-input-identity"></a>
#
# ### 不可变输入标识
#
# 对笔记本真正读取的语料计算哈希，而不只对加载器碰巧打开的文件计算。`load_sec_filings` 负责确定已准备好的 8-K Parquet 的位置；若在此重新推导路径，就把笔记本绑定到自身无法控制的存储布局。对返回的数据表求哈希，则将标识绑定到数据内容。
#
# 提取提示词读取的每个字段都要纳入哈希。`company_name` 和 `symbol` 会与正文一起送入模型；若不包含二者，即便语料更改了申报机构名称并产生不同提取结果，运行标识也可能保持不变。


# %%
HASHED_FILING_FIELDS = ("accession_no", "cik", "company_name", "filing_date", "symbol", "text")


def frame_sha256(frame: pl.DataFrame) -> str:
    # 中文说明
    # 对识别申报所需的字段计算与行顺序无关的内容哈希。
    """Content hash over the fields that identify a filing, independent of row order."""
    digest = hashlib.sha256()
    for row in frame.select(HASHED_FILING_FIELDS).sort("accession_no").iter_rows(named=True):
        for field_name in HASHED_FILING_FIELDS:
            digest.update(hashlib.sha256(str(row[field_name]).encode()).digest())
    return digest.hexdigest()


# %%
filings_df = load_sec_filings("8-K", universe="sp100").sort(
    ["filing_date", "symbol", "accession_no"]
)
SOURCE_SHA256 = frame_sha256(filings_df)
SOURCE_ROWS = filings_df.height

# %% [markdown]
# 遗漏提示词读取字段的哈希，比没有哈希更具误导性，因为它声称两次提取相同，却没有依据。检验方法是轮流改变某行中每一个参与哈希的字段，并要求摘要值随之改变。

# %%
_probe = filings_df.head(1)
_probe_digest = frame_sha256(_probe)
for _field in HASHED_FILING_FIELDS:
    _mutated = _probe.with_columns((pl.col(_field).cast(pl.Utf8) + pl.lit("x")).alias(_field))
    if frame_sha256(_mutated) == _probe_digest:
        raise RuntimeError(f"frame_sha256 does not depend on {_field}")
# 显示文字：内容哈希随全部 `{len(HASHED_FILING_FIELDS)}` 个纳入哈希的申报字段变化
print(f"Content hash depends on all {len(HASHED_FILING_FIELDS)} hashed filing fields")
required_columns = {"accession_no", "cik", "filing_date", "symbol", "text"}
missing_columns = required_columns - set(filings_df.columns)
if missing_columns:
    raise ValueError(f"Staged 8-K corpus is missing required fields: {sorted(missing_columns)}")
null_counts = filings_df.select(
    pl.col(column).is_null().sum().alias(column) for column in sorted(required_columns)
).row(0, named=True)
if any(null_counts.values()):
    raise ValueError(f"Staged 8-K corpus contains null required fields: {null_counts}")
accession_conflicts = (
    filings_df.group_by("accession_no")
    .agg(
        pl.col("cik").n_unique().alias("ciks"),
        pl.col("filing_date").n_unique().alias("filing_dates"),
        pl.col("text").n_unique().alias("texts"),
    )
    .filter((pl.col("ciks") > 1) | (pl.col("filing_dates") > 1) | (pl.col("texts") > 1))
)
if accession_conflicts.height:
    raise ValueError("Duplicate accessions disagree on filing identity or text.")
filings_df = filings_df.unique(subset="accession_no", keep="first", maintain_order=True)
UNIQUE_SOURCE_FILINGS = filings_df.height

# %%
filings_df = filings_df.with_columns(
    pl.col("text").map_elements(detect_item_numbers, return_dtype=pl.List(pl.Utf8)).alias("items")
)
_item_counts = filings_df.get_column("items").list.len().value_counts().sort("items")
# 显示文字：每份申报识别到的条目数（按识别条目数量统计申报份数）：
print("Items named per filing (count of filings by number of items named):")
print(_item_counts)
_no_item = filings_df.filter(pl.col("items").list.len() == 0).height
_multi_item = filings_df.filter(pl.col("items").list.len() > 1).height
# 显示文字：`{filings_df.height}` 份申报中，`{_no_item}` 份的已存储正文未列出条目，`{_multi_item}` 份列出多个
print(
    f"{_no_item} of {filings_df.height} filings name no item in their stored text, "
    f"and {_multi_item} name more than one"
)
if MAX_FILINGS > 0 and UNIQUE_SOURCE_FILINGS > MAX_FILINGS:
    stride = max(1, math.ceil(UNIQUE_SOURCE_FILINGS / MAX_FILINGS))
    filings_df = filings_df.gather_every(stride).head(MAX_FILINGS)
filing_data = filings_df.to_dicts()
if MAX_FILINGS > 0 and len(filing_data) != min(MAX_FILINGS, UNIQUE_SOURCE_FILINGS):
    raise RuntimeError("Deterministic filing selection did not produce the requested count.")
EXTRACTION_TIME = datetime.now(UTC).replace(microsecond=0).isoformat()
EXTRACTION_DATE = EXTRACTION_TIME[:10]
selected_accessions = [row["accession_no"] for row in filing_data]
SELECTED_ACCESSIONS_SHA256 = hashlib.sha256("\n".join(selected_accessions).encode()).hexdigest()
run_identity = {
    "source_sha256": SOURCE_SHA256,
    "selected_accessions_sha256": SELECTED_ACCESSIONS_SHA256,
    "model": MODEL_NAME,
    "model_revision": MODEL_REVISION,
    "do_sample": DO_SAMPLE,
    "max_new_tokens": MAX_NEW_TOKENS,
}
RUN_ID = hashlib.sha256(json.dumps(run_identity, sort_keys=True).encode()).hexdigest()[:24]
# 显示文字：已准备的数据源：`{SOURCE_ROWS:,}` 份申报；内容 SHA-256 为 `{SOURCE_SHA256[:12]}`……
print(f"Staged source: {SOURCE_ROWS:,} filings; content SHA-256 {SOURCE_SHA256[:12]}...")
# 显示文字：不重复的 SEC 申报流水号：`{UNIQUE_SOURCE_FILINGS:,}`
print(f"Unique SEC accessions: {UNIQUE_SOURCE_FILINGS:,}")
# 显示文字：确定性选取的提取样本：`{len(filing_data)}` 份申报
print(f"Deterministic extraction cohort: {len(filing_data)} filings")
# 显示文字：入选申报流水号的 SHA-256：`{SELECTED_ACCESSIONS_SHA256}`
print(f"Selected accessions SHA-256: {SELECTED_ACCESSIONS_SHA256}")
# 显示文字：运行 ID：`{RUN_ID}`
print(f"Run ID: {RUN_ID}")

# %% [markdown]
# <a id="3-event-extraction-schema"></a>
#
# ## 3. 事件提取模式
#
# 定义事件四元组的结构。


# %% [markdown]
# <a id="eventquadruple"></a>
#
# ### 事件四元组（EventQuadruple）
#
# 各个提取事件均采用 FinDKG 四元组格式：（主语、关系、宾语、时间戳），另可附加元数据。这与第 23.6 节使用的时序知识图谱表示一致。


# %%
@dataclass
class EventQuadruple:
    # 中文说明
    # 遵循 FinDKG 四元组格式的事件提取结果。
    """Event extraction result following FinDKG quadruple format."""

    event_id: str
    subject: str
    relation: str
    object: str
    timestamp: str
    public_date: str | None = None
    extraction_date: str | None = None
    meta_entity: str | None = None
    source_cik: str | None = None
    source_accession_no: str | None = None

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "timestamp": self.timestamp,
            "public_date": self.public_date,
            "extraction_date": self.extraction_date,
            "meta_entity": self.meta_entity,
            "source_cik": self.source_cik,
            "source_accession_no": self.source_accession_no,
        }


# %% [markdown]
# <a id="checkrulesresult"></a>
#
# ### 规则检查结果（CheckRulesResult）
#
# 存放 CheckRules 验证结果，记录违反了哪些规则以及如何修正。


# %%
@dataclass
class CheckRulesResult:
    # 中文说明
    # CheckRules 验证的结果。
    """Result of CheckRules validation."""

    is_valid: bool
    violations: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)


# %%
@dataclass
class ExtractionResult:
    # 中文说明
    # 完整记录单份申报的提取去向。
    """Conserved extraction outcome for one filing."""

    accession_no: str
    status: str
    events: list[EventQuadruple] = field(default_factory=list)
    error: str | None = None


# %% [markdown]
# <a id="4-llm-event-extraction"></a>
#
# ## 4. 使用大语言模型提取事件
#
# 用结构化提示词调用 Qwen2.5-7B-Instruct 提取事件。

# %%
EVENT_PROMPT_HEADER = """You are an expert financial analyst extracting corporate events from SEC 8-K filings.

Extract structured events as JSON following this schema:
{
  "events": [
    {
      "subject": "COMPANY NAME IN UPPERCASE",
      "relation": "RELATION_TYPE",
      "object": "TARGET NAME IN UPPERCASE",
      "timestamp": "YYYY-MM-DD",
      "meta_entity": "EVENT_CATEGORY"
    }
  ]
}
"""


# %%
EVENT_PROMPT_RULES = """RULES (CheckRules - follow exactly):
1. Entity names MUST be uppercase (e.g., "APPLE INC" not "Apple Inc.")
2. Entity names MUST be <= 5 words
3. NO leading articles (THE, A, AN)
4. Valid relations ONLY: ANNOUNCED, APPOINTED, ACQUIRED, VALUED_AT
5. Valid meta_entity: EXECUTIVE_CHANGE, ACQUISITION, STRATEGIC_PARTNERSHIP, DISCLOSURE
6. Dates in YYYY-MM-DD format

EVENT EXTRACTION EXAMPLES:

For executive appointments (Item 5.02):
- Subject: Company name
- Relation: APPOINTED
- Object: Person name
- meta_entity: EXECUTIVE_CHANGE

For acquisitions (Item 2.01):
- Subject: Acquiring company
- Relation: ACQUIRED
- Object: Target company
- meta_entity: ACQUISITION
- If price mentioned, add second event with VALUED_AT

For strategic announcements (Item 8.01):
- Subject: Company name
- Relation: ANNOUNCED
- Object: Brief description (<= 5 words)
- meta_entity: STRATEGIC_PARTNERSHIP or DISCLOSURE

Extract ALL events from the text. Be precise with dates - use the specific date mentioned, not the filing date.
"""
EVENT_EXTRACTION_PROMPT = f"{EVENT_PROMPT_HEADER}\n{EVENT_PROMPT_RULES}"

# %% [markdown]
# <a id="single-filing-extraction"></a>
#
# ### 单份申报提取
#
# 使用 Qwen2.5-7B-Instruct 从一份 8-K 申报中提取事件。


# %%
def build_event_prompt(filing: dict, max_chars: int | None = None) -> str:
    # 中文说明
    # 创建用于事件提取的用户提示词。
    """Create the user prompt for event extraction."""
    filing_text = filing["text"].strip()
    if max_chars is not None:
        filing_text = filing_text[:max_chars]
    messages = [
        {"role": "system", "content": EVENT_EXTRACTION_PROMPT},
        {
            "role": "user",
            "content": f"""Company: {filing["company_name"]} ({filing["symbol"]})
Filing Date: {filing["filing_date"]}
Item: {describe_items(filing.get("items") or [])}

Text:
{filing_text}

Extract all events as JSON:""",
        },
    ]
    template_options = {}
    if "Qwen3" in MODEL_NAME:
        template_options["enable_thinking"] = ENABLE_THINKING
    return LLM_TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **template_options,
    )


# %% [markdown]
# <a id="response-parser"></a>
#
# ### 响应解析器
#
# 将模型输出规范化为 `EventQuadruple` 对象；响应若非有效的结构化 JSON，则抛出异常。


# %%
def extract_json_events(response: str) -> list[dict]:
    # 中文说明
    # 从模型响应提取事件列表。
    """Extract the event list from a model response."""
    clean = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    fenced = re.search(r"```json\s*(.*?)\s*```", clean, re.DOTALL)
    unfenced = re.search(r"\{.*\}", clean, re.DOTALL)
    if fenced is None and unfenced is None:
        raise ValueError("response contains no JSON object")
    document = fenced.group(1) if fenced else unfenced.group(0)
    data = json.loads(document)
    raw_events = data.get("events")
    if not isinstance(raw_events, list):
        raise ValueError("JSON field 'events' must be a list")
    return raw_events


# %%
def parse_event_response(response: str, filing: dict) -> list[EventQuadruple]:
    # 中文说明
    # 解析大语言模型响应，保留各份申报与对应输出之间的边界。
    """Parse an LLM response while preserving the filing-to-output boundary."""
    key = filing["accession_no"]
    try:
        parsed = []
        for position, event in enumerate(extract_json_events(response)):
            if not isinstance(event, dict):
                raise ValueError(f"event {position} is not an object")
            required = ("subject", "relation", "object", "timestamp", "meta_entity")
            if any(not isinstance(event.get(name), str) for name in required):
                raise ValueError(f"event {position} has missing or non-string fields")
            identity = "|".join(
                [
                    key,
                    str(position),
                    event["subject"],
                    event["relation"],
                    event["object"],
                    event["timestamp"],
                ]
            )
            parsed.append(
                EventQuadruple(
                    event_id=hashlib.sha256(identity.encode()).hexdigest()[:24],
                    subject=event["subject"].strip(),
                    relation=event["relation"].strip(),
                    object=event["object"].strip(),
                    timestamp=event["timestamp"].strip(),
                    public_date=str(filing["filing_date"]),
                    extraction_date=EXTRACTION_DATE,
                    meta_entity=event["meta_entity"].strip(),
                    source_cik=filing["cik"],
                    source_accession_no=key,
                )
            )
        return parsed
    except (json.JSONDecodeError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not parse extracted events for {key}: {exc}") from exc


# %% [markdown]
# <a id="single-filing-extraction"></a>
#
# ### 单份申报提取
#
# 将一份申报送入本地大语言模型，并解析其生成的 JSON。


# %%
def extract_events_llm(filing: dict) -> list[EventQuadruple]:
    # 中文说明
    # 使用 Qwen2.5-7B-Instruct 提取事件。
    """Extract events using Qwen2.5-7B-Instruct."""
    text = build_event_prompt(filing)
    inputs = LLM_TOKENIZER([text], return_tensors="pt").to("cuda")
    options = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": DO_SAMPLE,
        "pad_token_id": LLM_TOKENIZER.eos_token_id,
    }
    if DO_SAMPLE:
        options["temperature"] = 0.1
    with torch.inference_mode():
        outputs = LLM_MODEL.generate(**inputs, **options)
    response = LLM_TOKENIZER.decode(
        outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    events = parse_event_response(response, filing)
    if not events:
        raise ValueError(
            f"No structured events were extracted for {filing['cik']}_{filing['filing_date']}"
        )
    return events


# %% [markdown]
# <a id="batch-extraction"></a>
#
# ### 批量提取
#
# 在一次前向传播中同时处理多份申报，将每个 token 的 GPU 固定开销摊到整个批次。本笔记本使用 `BATCH_SIZE=4` 运行，没有对顺序提取进行基准测试。


# %%
def extract_events_batch(filings: list[dict]) -> list[ExtractionResult]:
    # 中文说明
    # 提取事件，并为每份输入申报显式记录一个处理结果。
    """Extract events with one explicit outcome for every input filing."""
    prompts = [build_event_prompt(filing, max_chars=4000) for filing in filings]
    model_inputs = LLM_TOKENIZER(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096
    ).to("cuda")
    generation_options = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": DO_SAMPLE,
        "pad_token_id": LLM_TOKENIZER.pad_token_id,
    }
    if DO_SAMPLE:
        generation_options["temperature"] = 0.1
    with torch.inference_mode():
        generated_ids = LLM_MODEL.generate(**model_inputs, **generation_options)
    results = []
    for i, (input_ids, output_ids) in enumerate(
        zip(model_inputs.input_ids, generated_ids, strict=False)
    ):
        generated = output_ids[len(input_ids) :]
        response = LLM_TOKENIZER.decode(generated, skip_special_tokens=True)
        try:
            events = parse_event_response(response, filings[i])
            status = "parsed" if events else "zero_events"
            results.append(ExtractionResult(filings[i]["accession_no"], status, events))
        except (ValueError, KeyError) as exc:
            results.append(
                ExtractionResult(filings[i]["accession_no"], "parse_failure", error=str(exc))
            )
    return results


# %% [markdown]
# <a id="batch-iterator"></a>
#
# ### 批次迭代器
#
# 向模型发送前，将申报划分为适合 GPU 的批次。


# %%
def batched(iterable, n: int):
    # 中文说明
    # 将可迭代对象依次分为大小为 n 的批次并返回。
    """Yield successive n-sized chunks from iterable."""
    items = list(iterable)
    for i in range(0, len(items), n):
        yield items[i : i + n]


# %% [markdown]
# <a id="5-checkrules-validation"></a>
#
# ## 5. CheckRules 验证
#
# 根据模式规则验证提取结果。


# %%
def check_rules(event: EventQuadruple) -> CheckRulesResult:
    # 中文说明
    # 按声明的图谱模式验证单个已提取事件。
    """Validate one extracted event against the declared graph schema."""
    violations = []
    suggestions = []

    if not event.subject:
        violations.append("Subject is empty")
    if not event.object:
        violations.append("Object is empty")
    if len(event.subject.split()) > MAX_ENTITY_WORDS:
        violations.append(f"Subject '{event.subject}' exceeds {MAX_ENTITY_WORDS} words")
        suggestions.append("Manual review required for long subject")

    if event.subject != event.subject.upper() or event.subject.startswith(("THE ", "A ", "AN ")):
        violations.append(f"Subject '{event.subject}' not properly formatted")
        suggestions.append(f"Normalize to: '{event.subject.upper()}'")

    # 检查宾语
    if len(event.object.split()) > MAX_ENTITY_WORDS:
        violations.append(f"Object '{event.object}' exceeds {MAX_ENTITY_WORDS} words")
        suggestions.append("Manual review required for long object")

    if event.object != event.object.upper() or event.object.startswith(("THE ", "A ", "AN ")):
        violations.append(f"Object '{event.object}' not properly formatted")
        suggestions.append(f"Normalize to: '{event.object.upper()}'")

    # 检查关系
    if event.relation not in VALID_RELATIONS:
        violations.append(f"Relation '{event.relation}' not in valid set")
        suggestions.append(f"Valid relations: {sorted(VALID_RELATIONS)}")
    if event.meta_entity not in META_TYPES:
        violations.append(f"Meta entity '{event.meta_entity}' not in valid set")
    try:
        date.fromisoformat(event.timestamp)
    except ValueError:
        violations.append(f"Timestamp '{event.timestamp}' is not an ISO date")

    return CheckRulesResult(
        is_valid=len(violations) == 0, violations=violations, suggestions=suggestions
    )


# %% [markdown]
# <a id="6-deterministic-schema-normalization"></a>
#
# ## 6. 确定性的模式规范化
#
# 修复格式错误，将仍未通过模式检查的记录交给人工复核。


# %% [markdown]
# <a id="validator"></a>
#
# ### 验证器
#
# 验证器报告模式违规，不判断提取事实是否得到申报正文的支持。


# %%
def validate_event(event: EventQuadruple) -> CheckRulesResult:
    # 中文说明
    # 识别违反模式之处。
    """Identify schema violations."""
    return check_rules(event)


# %% [markdown]
# <a id="normalizer"></a>
#
# ### 规范化器
#
# 规范化器使用确定性规则修复格式，例如统一为大写、移除开头的冠词。关系、日期、事件类别与语义内容均不由这个步骤改写。


# %%
def normalize_event(event: EventQuadruple) -> EventQuadruple:
    # 中文说明
    # 规范化实体格式，保持事件语义。
    """Normalize entity formatting without changing event semantics."""
    corrected = EventQuadruple(
        event_id=event.event_id,
        subject=event.subject,
        relation=event.relation,
        object=event.object,
        timestamp=event.timestamp,
        public_date=event.public_date,
        extraction_date=event.extraction_date,
        meta_entity=event.meta_entity,
        source_cik=event.source_cik,
        source_accession_no=event.source_accession_no,
    )

    # 修复格式违规
    corrected.subject = corrected.subject.upper()
    corrected.object = corrected.object.upper()

    # 移除冠词
    for article in ["THE ", "A ", "AN "]:
        if corrected.subject.startswith(article):
            corrected.subject = corrected.subject[len(article) :]
        if corrected.object.startswith(article):
            corrected.object = corrected.object[len(article) :]

    return corrected


# %% [markdown]
# <a id="validation-boundary"></a>
#
# ### 验证边界
#
# 只做一次规范化。仍未通过检查的事件不写入图，保存在未解决记录集合中，供人工复核。


# %%
def normalize_and_validate(
    events: list[EventQuadruple],
) -> tuple[list[EventQuadruple], list[EventQuadruple], dict[str, int]]:
    # 中文说明
    # 返回已接受与未解决的事件，并提供可核对全部输入去向的统计量。
    """Return accepted and unresolved events with conservation statistics."""
    stats = {"initial_valid": 0, "normalized_valid": 0, "normalized_events": 0}
    accepted = []
    unresolved = []
    for event in events:
        result = validate_event(event)
        if result.is_valid:
            stats["initial_valid"] += 1
            accepted.append(event)
            continue
        normalized = normalize_event(event)
        if normalized.to_dict() != event.to_dict():
            stats["normalized_events"] += 1
        final_result = validate_event(normalized)
        if final_result.is_valid:
            stats["normalized_valid"] += 1
            accepted.append(normalized)
        else:
            unresolved.append(normalized)
    if len(events) != len(accepted) + len(unresolved):
        raise RuntimeError("Event validation did not conserve extracted events.")
    return accepted, unresolved, stats


# %% [markdown]
# <a id="7-run-batch-extraction-pipeline"></a>
#
# ## 7. 运行批量提取流水线

# %%
print("=" * 60)
print("BATCH EVENT EXTRACTION")
print("=" * 60)

start_time = time.time()
all_events = []
extraction_results = []

for batch_idx, batch in enumerate(batched(filing_data, BATCH_SIZE)):
    batch_results = extract_events_batch(batch)
    extraction_results.extend(batch_results)
    batch_event_count = sum(len(result.events) for result in batch_results)
    all_events.extend(event for result in batch_results for event in result.events)
    # 显示文字：第 `{batch_idx + 1}` 批：`{len(batch)}` 份申报，`{batch_event_count}` 个事件
    print(f"Batch {batch_idx + 1}: {len(batch)} filings, {batch_event_count} events")

elapsed = time.time() - start_time
outcome_counts = {
    status: sum(result.status == status for result in extraction_results)
    for status in ("parsed", "zero_events", "parse_failure")
}
if len(extraction_results) != len(filing_data):
    raise RuntimeError("Filing extraction did not preserve positional accounting.")
# 显示文字：提取完成，耗时 `{elapsed:.1f}` 秒
print(f"\nExtraction completed in {elapsed:.1f}s")
# 显示文字：初次提取：`{len(all_events)}` 个事件
print(f"Initial extraction: {len(all_events)} events")
# 显示文字：按处理结果统计的申报份数：`{outcome_counts}`
print(f"Filing outcomes: {outcome_counts}")

# 应用确定性的模式规范化。
accepted_events, unresolved_events, validation_stats = normalize_and_validate(all_events)

# 显示文字：模式验证：
print("\nSchema validation:")
# 显示文字：初次即通过验证：`{validation_stats['initial_valid']}`
print(f"  Initially valid: {validation_stats['initial_valid']}")
# 显示文字：已规范化事件：`{validation_stats['normalized_events']}`
print(f"  Normalized events: {validation_stats['normalized_events']}")
# 显示文字：规范化后通过验证：`{validation_stats['normalized_valid']}`
print(f"  Valid after normalization: {validation_stats['normalized_valid']}")
# 显示文字：未解决、需人工复核：`{len(unresolved_events)}`
print(f"  Unresolved for manual review: {len(unresolved_events)}")

# %% [markdown]
# **解读**：符合模式与语义准确是两个不同的
# 问题。确定性规范化器修复大小写和开头的冠词。过长的实体、无效关系、无效日期与无效类别继续标为未解决，不能进入图中。要确认已接受事件确有申报文本支持，还须另行使用已标注样本审核。

# %% [markdown]
# <a id="8-graph-statistics"></a>
#
# ## 8. 图谱统计量

# %%
# 分析已提取事件
companies = set()
persons = set()
acquisitions = []
appointments = []

for event in accepted_events:
    if event.relation == "ACQUIRED":
        acquisitions.append(event)
        companies.add(event.subject)
        companies.add(event.object)
    elif event.relation == "APPOINTED":
        appointments.append(event)
        companies.add(event.subject)
        persons.add(event.object)
    elif event.relation in {"ANNOUNCED", "VALUED_AT"}:
        companies.add(event.subject)

# 事件类型分布
event_types = {}
for event in accepted_events:
    meta = event.meta_entity or "UNKNOWN"
    event_types[meta] = event_types.get(meta, 0) + 1

print("=" * 50)
print("8-K EVENT GRAPH STATISTICS")
print("=" * 50)
# 显示文字：符合模式的事件：`{len(accepted_events)}`
print(f"Schema-valid events:      {len(accepted_events)}")
# 显示文字：未解决事件：`{len(unresolved_events)}`
print(f"Unresolved events:        {len(unresolved_events)}")
# 显示文字：不重复的公司数：`{len(companies)}`
print(f"Unique companies:         {len(companies)}")
# 显示文字：不重复的人数：`{len(persons)}`
print(f"Unique persons:           {len(persons)}")
# 显示文字：收购事件：`{len(acquisitions)}`
print(f"Acquisition events:       {len(acquisitions)}")
# 显示文字：任命事件：`{len(appointments)}`
print(f"Appointment events:       {len(appointments)}")
print()
print("Event Type Distribution:")
for event_type, count in sorted(event_types.items()):
    print(f"  {event_type}: {count}")

# %% [markdown]
# <a id="event-type-distribution"></a>
#
# ### 事件类型分布
#
# 展示提取出的事件类型构成和各公司事件数。

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

# 面板（a）：事件类型分布
if event_types:
    types = list(event_types.keys())
    counts = list(event_types.values())
    axes[0].bar(types, counts, color=COLORS["blue"])
    axes[0].set_ylabel("Count")
    # 显示文字：各类别的事件数
    axes[0].set_title("Events by category", loc="left")
    axes[0].tick_params(axis="x", rotation=30)
    for i, (t, c) in enumerate(zip(types, counts)):
        axes[0].text(i, c + 0.2, str(c), ha="center", fontweight="bold")

# 面板（b）：每家公司涉及的事件
if companies:
    company_counts = {}
    for event in accepted_events:
        company_counts[event.subject] = company_counts.get(event.subject, 0) + 1
    sorted_cos = sorted(company_counts.items(), key=lambda item: (-item[1], item[0]))[:12]
    names = [textwrap.fill(name, width=22) for name, _ in sorted_cos]
    cnts = [c for _, c in sorted_cos]
    axes[1].barh(range(len(names)), cnts, color=COLORS["amber"])
    axes[1].set_yticks(range(len(names)))
    axes[1].set_yticklabels(names, fontsize=8)
    # 显示文字：已提取的事件数
    axes[1].set_xlabel("Events Extracted")
    # 显示文字：各公司涉及的事件数
    axes[1].set_title("Events per company", loc="left")
    axes[1].invert_yaxis()

dominant_type, dominant_count = max(event_types.items(), key=lambda item: (item[1], item[0]))
dominant_label = dominant_type.replace("_", " ").title()
# 显示文字：提取出的事件类别，以及其中提及谁
# 显示文字：固定的已准备 8-K 样本上的 `{MODEL_NAME}`；仅包括符合模式的事件
add_message_title(
    axes[0],
    "Extracted event categories, and who they name",
    subtitle=f"{MODEL_NAME} over the fixed staged 8-K cohort; schema-valid events only",
)
# 显示文字：图分为两个面板。左侧条形图按 `{len(event_types)}` 个类别统计通过模式验证的 `{len(accepted_events)}` 个事件，其中 `{dominant_label}` 类最多，有 `{dominant_count}` 个事件。右侧水平条形图列出被最多事件提及的 `{len(names)}` 家公司，最长的条形对应 `{sorted_cos[0][0]}`，共有 `{sorted_cos[0][1]}` 个事件提及该公司。
show_with_alt(
    fig,
    f"Two panels. The left bar chart counts {len(accepted_events)} schema-valid events "
    f"across {len(event_types)} categories, the tallest being {dominant_label} at "
    f"{dominant_count}. The right horizontal bar chart shows the "
    f"{len(names)} companies named in the most events, the longest being "
    f"{sorted_cos[0][0]} at {sorted_cos[0][1]} events.",
)

# %% [markdown]
# **发现**：该图描述的是这个固定的申报样本，不能代表总体
# 8-K 事件。各类计数既取决于抽取了哪些申报，也取决于模型如何提取。上面的未解决计数界定了需人工复核的范围；符合模式的输出并不等同于经过语义标注的真值。

# %% [markdown]
# <a id="9-neo4j-loading"></a>
#
# ## 9. 写入 Neo4j
#
# 建立真实的数据库连接，将事件写入 Neo4j。


# %% [markdown]
# <a id="batch-neo4j-loader"></a>
#
# ### Neo4j 批量加载器
#
# 使用 Cypher `UNWIND` 按每批 500 个事件（可配置）写入。通过分摊网络往返和事务开销，它比逐条执行 `CREATE` 语句快多个数量级。


# %%
def load_event_batches(
    session,
    events: list[EventQuadruple],
    batch_size: int,
    query: str,
    mapper,
) -> None:
    # 中文说明
    # 用 UNWIND 加载一种关系类型，发生任何写入错误即失败退出。
    """Load one relation type with UNWIND and fail on any write error."""
    for batch in batched(events, batch_size):
        session.run(query, batch=[mapper(event) for event in batch]).consume()


# %%
APPOINTMENT_LOAD_QUERY = """
UNWIND $batch AS row
MERGE (c:Company {name: row.subject})
MERGE (p:Person {name: row.object})
MERGE (c)-[r:APPOINTED {event_id: row.event_id}]->(p)
SET r.run_id = row.run_id,
    r.event_time = date(row.timestamp),
    r.public_time = date(row.public_date),
    r.extraction_time = datetime(row.extraction_time),
    r.source_accession_no = row.source_accession_no
"""


# %%
ACQUISITION_LOAD_QUERY = """
UNWIND $batch AS row
MERGE (acquirer:Company {name: row.subject})
MERGE (target:Company {name: row.object})
MERGE (acquirer)-[r:ACQUIRED {event_id: row.event_id}]->(target)
SET r.run_id = row.run_id,
    r.event_time = date(row.timestamp),
    r.public_time = date(row.public_date),
    r.extraction_time = datetime(row.extraction_time),
    r.source_accession_no = row.source_accession_no
"""


# %%
ANNOUNCEMENT_LOAD_QUERY = """
UNWIND $batch AS row
MERGE (c:Company {name: row.subject})
MERGE (e:Event {event_id: row.event_id})
SET e.type = row.meta, e.description = row.object, e.run_id = row.run_id
MERGE (c)-[r:ANNOUNCED {event_id: row.event_id}]->(e)
SET r.run_id = row.run_id,
    r.event_time = date(row.timestamp),
    r.public_time = date(row.public_date),
    r.extraction_time = datetime(row.extraction_time),
    r.source_accession_no = row.source_accession_no
"""


# %%
VALUATION_LOAD_QUERY = """
UNWIND $batch AS row
MERGE (c:Company {name: row.subject})
MERGE (a:Amount {amount_id: row.event_id})
SET a.value_text = row.object, a.run_id = row.run_id
MERGE (c)-[r:VALUED_AT {event_id: row.event_id}]->(a)
SET r.run_id = row.run_id,
    r.event_time = date(row.timestamp),
    r.public_time = date(row.public_date),
    r.extraction_time = datetime(row.extraction_time),
    r.source_accession_no = row.source_accession_no
"""


# %% [markdown]
# <a id="event-load-specs"></a>
#
# ### 事件加载规格
#
# 为每种事件关系关联其 UNWIND 查询、行映射函数与计数器更新方式。


# %%
def _base_event_row(event):
    # 中文说明
    # 将事件映射为各种事件类型共用的 Neo4j 基础参数字典。
    """Map an event to the base Neo4j parameter dict shared across event types."""
    return {
        "subject": event.subject,
        "object": event.object,
        "timestamp": event.timestamp,
        "public_date": event.public_date or event.timestamp,
        "extraction_time": EXTRACTION_TIME,
        "event_id": event.event_id,
        "run_id": RUN_ID,
        "source_accession_no": event.source_accession_no,
    }


# %%
EVENT_LOAD_SPECS = [
    ("APPOINTED", APPOINTMENT_LOAD_QUERY, _base_event_row),
    ("ACQUIRED", ACQUISITION_LOAD_QUERY, _base_event_row),
    (
        "ANNOUNCED",
        ANNOUNCEMENT_LOAD_QUERY,
        lambda event: {**_base_event_row(event), "meta": event.meta_entity or "EVENT"},
    ),
    ("VALUED_AT", VALUATION_LOAD_QUERY, _base_event_row),
]


# %% [markdown]
# <a id="batch-neo4j-loader"></a>
#
# ### Neo4j 批量加载器
#
# 每种事件类型使用专用的 UNWIND 模板加载，使统筹流程的单元保持简短易读。


# %%
def graph_counts(session) -> dict[str, int]:
    # 中文说明
    # 返回与本次具体提取运行对应的关系计数。
    """Return relationship counts for this exact extraction run."""
    rows = session.run(
        "MATCH ()-[r]->() WHERE r.run_id = $run_id "
        "RETURN type(r) AS relation, count(r) AS count ORDER BY relation",
        run_id=RUN_ID,
    )
    return {row["relation"]: row["count"] for row in rows}


# %%
def load_events_to_neo4j(events: list[EventQuadruple], batch_size: int = 500) -> dict:
    # 中文说明
    # 幂等地加载一次提取运行，并绑定其图谱快照。
    """Idempotently load one extraction run and bind its graph snapshot."""
    with NEO4J_DRIVER.session() as session:
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Company) REQUIRE c.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Person) REQUIRE p.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Event) REQUIRE e.event_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (a:Amount) REQUIRE a.amount_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:GraphSnapshot) REQUIRE s.run_id IS UNIQUE",
        ]
        for constraint in constraints:
            session.run(constraint).consume()
        for relation, query, mapper in EVENT_LOAD_SPECS:
            relation_events = [event for event in events if event.relation == relation]
            load_event_batches(session, relation_events, batch_size, query, mapper)
        counts = graph_counts(session)
        snapshot = {
            "run_id": RUN_ID,
            # 05 号笔记本也会为 13F 图写入 GraphSnapshot。下游若要读取这里的快照，须明确指定，避免取到排序第一的其他快照。
            "snapshot_kind": "8k_events",
            "source_sha256": SOURCE_SHA256,
            "source_rows": SOURCE_ROWS,
            "unique_source_filings": UNIQUE_SOURCE_FILINGS,
            "selected_filings": len(filing_data),
            "selected_accessions_sha256": SELECTED_ACCESSIONS_SHA256,
            "model": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "decoding": "greedy" if not DO_SAMPLE else "sampled_temperature_0.1",
            "extraction_time": EXTRACTION_TIME,
            "raw_events": len(all_events),
            "accepted_events": len(accepted_events),
            "unresolved_events": len(unresolved_events),
            "parse_failures": outcome_counts["parse_failure"],
            "zero_event_filings": outcome_counts["zero_events"],
            "relationship_counts_json": json.dumps(counts, sort_keys=True),
        }
        session.run(
            "MERGE (s:GraphSnapshot {run_id: $run_id}) SET s += $snapshot",
            run_id=RUN_ID,
            snapshot=snapshot,
        ).consume()
    return counts


# %%
# 重复加载两次，断言第二次不会产生重复关系。
expected_counts = {
    relation: sum(event.relation == relation for event in accepted_events)
    for relation in RELATIONSHIP_TYPES
}
expected_counts = {key: value for key, value in expected_counts.items() if value}
neo4j_stats = load_events_to_neo4j(accepted_events)
replay_stats = load_events_to_neo4j(accepted_events)
if neo4j_stats != expected_counts or replay_stats != expected_counts:
    raise RuntimeError(
        f"Neo4j write mismatch: expected {expected_counts}, "
        f"first {neo4j_stats}, replay {replay_stats}"
    )
# 显示文字：Neo4j 关系计数：`{neo4j_stats}`
print(f"Neo4j relationship counts: {neo4j_stats}")
# 显示文字：幂等重放：通过
print("Idempotent replay: PASS")

# %% [markdown]
# <a id="10-example-temporal-queries"></a>
#
# ## 10. 时序查询示例

# %%
print("=" * 50)
print("EXAMPLE TEMPORAL QUERIES")
print("=" * 50)

temporal_queries = {
    "Find recent executive appointments": """
MATCH (c:Company)-[a:APPOINTED]->(p:Person)
WHERE a.run_id = $run_id AND a.event_time > date() - duration('P90D')
RETURN c.name, p.name, a.event_time
ORDER BY a.event_time DESC
""",
    "Find acquisition networks": """
MATCH path = (acquirer:Company)-[rels:ACQUIRED*1..3]->(target:Company)
WHERE ALL(r IN rels WHERE r.run_id = $run_id)
RETURN acquirer.name, [n IN nodes(path) | n.name] AS chain
""",
    "Find companies with both acquisitions and exec changes": """
MATCH (c:Company)-[a:ACQUIRED]->(target)
MATCH (c)-[e:APPOINTED]->(p:Person)
WHERE a.run_id = $run_id AND e.run_id = $run_id
RETURN c.name, COUNT(DISTINCT target) AS acquisitions, COUNT(DISTINCT p) AS new_execs
""",
}

for name, query in temporal_queries.items():
    print(f"\n-- {name} --")
    print(query.strip())

# %% [markdown]
# <a id="11-summary-statistics"></a>
#
# ## 11. 汇总统计量

# %%
# 计算验证指标。
initial_valid_rate = validation_stats["initial_valid"] / len(all_events) * 100 if all_events else 0
final_valid_rate = len(accepted_events) / len(all_events) * 100 if all_events else 0

# %%
summary_stats = {
    "Metric": [
        "Filings processed",
        "Raw events extracted",
        "Schema-valid events",
        "Unresolved events",
        "Parse failures",
        "Executive changes",
        "Acquisitions",
        "Unique companies",
        "Unique persons",
        "Initial validation rate",
        "Post-normalization validation rate",
        "Neo4j relationships",
    ],
    "Value": [
        str(len(filing_data)),
        str(len(all_events)),
        str(len(accepted_events)),
        str(len(unresolved_events)),
        str(outcome_counts["parse_failure"]),
        str(len(appointments)),
        str(len(acquisitions)),
        str(len(companies)),
        str(len(persons)),
        f"{initial_valid_rate:.1f}%",
        f"{final_valid_rate:.1f}%",
        str(sum(neo4j_stats.values())),
    ],
}

summary_df = pl.DataFrame(summary_stats)
print("\n" + "=" * 50)
print("NOTEBOOK RESULTS FOR CHAPTER 23.6")
print("=" * 50)
print(summary_df)

# %% [markdown]
# **解读**：此表完整核算固定
# 50 份申报样本的全部去向。每份申报会被成功解析、明确记录为零事件，或登记解析失败。每个解析出的事件要么通过模式验证被接受，要么保留供人工复核。这些描述计数不能衡量语义精确率或下游预测价值。

# %% [markdown]
# <a id="12-verification"></a>
#
# ## 12. 验证

# %%
print("\n" + "=" * 50)
print("NOTEBOOK EXECUTION COMPLETE")
print("=" * 50)
# 显示文字：模式：预载入的 8-K 数据（`{len(filing_data)}` 份申报）
print(f"Mode: Preloaded 8-K data ({len(filing_data)} filings)")
# 显示文字：数据来源：load_sec_filings('8-K', universe='sp100')
print("Data source: load_sec_filings('8-K', universe='sp100')")
print(f"LLM: {MODEL_NAME} (GPU)")
print("Neo4j: Connected")
print(f"Filings: {len(filing_data)}")
# 显示文字：原始事件：`{len(all_events)}`
print(f"Raw events: {len(all_events)}")
# 显示文字：已接受事件：`{len(accepted_events)}`
print(f"Accepted events: {len(accepted_events)}")
# 显示文字：未解决事件：`{len(unresolved_events)}`
print(f"Unresolved events: {len(unresolved_events)}")
# 显示文字：验证通过率变化：`{initial_valid_rate:.1f}`% → `{final_valid_rate:.1f}`%
print(f"Validation improvement: {initial_valid_rate:.1f}% -> {final_valid_rate:.1f}%")
# 显示文字：图谱运行：`{RUN_ID}`
print(f"Graph run: {RUN_ID}")
# 显示文字：已完成确定性模式规范化。
print("Deterministic schema normalization completed.")
completion_record = {
    "source_rows": SOURCE_ROWS,
    "unique_source_filings": UNIQUE_SOURCE_FILINGS,
    "source_sha256": SOURCE_SHA256,
    "selected_filings": len(filing_data),
    "selected_accessions_sha256": SELECTED_ACCESSIONS_SHA256,
    "model": MODEL_NAME,
    "model_revision": MODEL_REVISION,
    "gpu": torch.cuda.get_device_name(0),
    "run_id": RUN_ID,
    "raw_events": len(all_events),
    "accepted_events": len(accepted_events),
    "unresolved_events": len(unresolved_events),
    "filing_outcomes": outcome_counts,
    "relationship_counts": neo4j_stats,
}
print(f"COMPLETION_RECORD={json.dumps(completion_record, sort_keys=True)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **结合 CheckRules 的结构化提示词**将模式约束直接写入大语言模型的系统提示词，同时通过明确记录去向，确保每份申报和每个解析出的事件都能核对。
# 2. **确定性规范化**只修复实体格式。不支持的关系、日期或类别继续保留为未解决，交由人工复核，避免被悄然改写。
# 3. **批量推断**在每次前向传播中处理多份申报，使每个 token 的 GPU 固定开销由整个批次分摊。本篇只运行一种配置（`BATCH_SIZE=4`），没有衡量它对逐份顺序提取的实际加速比。
# 4. **Neo4j UNWIND 批量加载**分摊网络往返和事务开销。稳定的事件标识和运行标识让重复加载保持幂等，并将图谱绑定到一个 `GraphSnapshot`。
# 5. **时序 Cypher 查询**可直接用查询语言对事件图做多跳连接，例如“在 2024 年第三季度既有收购也有高管变动的公司”。本篇未将其与向量检索基准作性能比较。
#
# **下一篇**：`07_dynamic_kg_temporal` 将使用这份确切的图谱快照，跟踪
# 已披露事件如何随时间变得可用。
