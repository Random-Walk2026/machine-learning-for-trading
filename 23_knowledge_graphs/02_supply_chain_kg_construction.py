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
# <a id="building-a-supply-chain-knowledge-graph-at-scale"></a>
#
# # 大规模构建供应链知识图谱
#
# **第 23 章：用于金融 AI 的知识图谱**
#
# **Docker 镜像**：`ml4t`
#
# > **需要 Neo4j**：生产流程默认使用已提交到仓库的 Qwen2.5 抽取缓存，
# > 按默认方式运行无需 GPU：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t python 23_knowledge_graphs/02_supply_chain_kg_construction.py
# > ```
# > 设置 `RERUN_EXTRACTION=True` 可重新生成缓存，这一步需要支持 CUDA 的 GPU 和
# > `ml4t-gpu` 镜像。
#
#
# 本笔记本演示如何利用 SEC 10-K 申报文件大规模构建知识图谱，从标普 100 指数成分公司的申报文件中抽取供应链关系和竞争关系，并将这些关系载入 Neo4j 图数据库。
#
# **学习目标**：
# - 使用本地大语言模型（Qwen2.5-7B-Instruct）构建关系抽取流程
# - 设计实体消歧步骤，统一不同申报文件中的名称
# - 使用高效的 UNWIND 批量查询将抽取的三元组载入 Neo4j
# - 用网络图展示供应链集中度风险
#
# **对应章节**：第 23 章第 23.2 节（构建金融知识图谱）
#
# **前置条件**：先运行 `01_sp100_sec_download` 下载 SEC 申报文件。
# 需要一个正在运行的 Neo4j 实例。重新生成缓存还需要 RTX 级别的 GPU。

# %%
# 中文说明
# 从 SEC 10-K 申报文件中抽取供应链关系。
"""Extract supply-chain relationships from SEC 10-K filings."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections import Counter
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import torch

from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["parameters"]
# 生产环境的默认设置。测试时，Papermill 会覆盖这些设置。
# 随附的标普 100 指数成分公司 10-K 语料库包含 101 家公司在 2020-2025 年间的 601 份申报文件。
# 当 RERUN_EXTRACTION 为 True 时，MAX_COMPANIES 限制交给大语言模型处理的公司数量，
# 保留股票代码按字母顺序排在前 N 位的公司的全部申报文件。
# 使用缓存时，此参数不起作用，因为缓存中的三元组是从整个语料库抽取的。
MAX_COMPANIES = 0
LLM_BATCH_SIZE = 2  # GPU 每批处理的文本数（Qwen2.5-7B 占用 ~14GB 显存，设为 2 可为 24GB 显卡留出余量）
RERUN_EXTRACTION = False  # 设为 True 可强制大语言模型重新抽取，设为 False 则加载缓存的三元组

# 本地 HuggingFace 模型检查点，仅在明确要求重新生成缓存时使用。
# 默认：Qwen/Qwen2.5-7B-Instruct（fp16 占用 ~14 GB，24 GB 显卡运行时显存充裕）。
# 备选：    Qwen/Qwen3-8B            （fp16 占用 ~16 GB，原生支持思考模式）。
# 仅在使用 Qwen3 系列模型时设置 ENABLE_THINKING=True，Qwen2.5 会忽略此设置。
# 当 ENABLE_THINKING=True 时，将 MAX_NEW_TOKENS 提高到 ~2048（思维链会消耗词元）。
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
ENABLE_THINKING = False
MAX_NEW_TOKENS = 512
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="1-infrastructure-detection"></a>
#
# ## 1. 检测运行环境
#
# 自动检测 GPU 和 Neo4j 是否可用。

# %%
GPU_AVAILABLE = torch.cuda.is_available()
# 显示文字：GPU 是否可用：`{GPU_AVAILABLE}`
print(f"GPU available: {GPU_AVAILABLE}")
if GPU_AVAILABLE:
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Neo4j 连接
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

from neo4j import GraphDatabase

NEO4J_DRIVER = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
NEO4J_DRIVER.verify_connectivity()
print(f"Neo4j connected: {NEO4J_URI}")

# %% [markdown]
# <a id="2-load-llm-for-batch-extraction"></a>
#
# ## 2. 加载大语言模型以批量抽取关系
#
# 加载 Qwen2.5-7B-Instruct 进行关系抽取。模型常驻内存，以提高批处理效率。

# %%
LLM_MODEL = None
LLM_TOKENIZER = None
BATCH_SIZE = LLM_BATCH_SIZE

_cache_path = get_chapter_dir(23) / "output" / "supply_chain_cache" / "extracted_triples.parquet"
_need_llm = RERUN_EXTRACTION or not _cache_path.exists()

if _need_llm and GPU_AVAILABLE:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        # 显示文字：正在加载 `{MODEL_NAME}` 以进行批量抽取...
        print(f"Loading {MODEL_NAME} for batch extraction...")
        # MODEL_NAME 来自参数单元格（可通过 Papermill 覆盖）。
        LLM_TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
        if LLM_TOKENIZER.pad_token is None:
            LLM_TOKENIZER.pad_token = LLM_TOKENIZER.eos_token

        LLM_MODEL = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float16,
            device_map="cuda",
        )
        # 显示文字：模型已加载：`{MODEL_NAME}`
        print(f"Model loaded: {MODEL_NAME}")
        # 显示文字：批大小：`{BATCH_SIZE}`
        print(f"Batch size: {BATCH_SIZE}")
    except Exception as e:
        raise RuntimeError(f"Could not load {MODEL_NAME} on CUDA") from e
elif not _need_llm:
    # 显示文字：使用已通过校验的抽取缓存，未加载 Qwen
    print("Using the validated extraction cache; Qwen is not loaded")
else:
    raise RuntimeError("Cache regeneration requires a CUDA GPU")

# %% [markdown]
# <a id="3-data-loading"></a>
#
# ## 3. 加载数据
#
# 加载下载脚本预先下载的标普 100 指数成分公司申报文件。本笔记本现在要求使用预先备好的真实申报文件，不再回退到演示数据集。

# %%
from data import load_sec_filings

# %%
filings_df = load_sec_filings("10-K", universe="sp100")
required_filing_columns = {
    "symbol",
    "company_name",
    "form",
    "filing_date",
    "accession_no",
    "year",
    "text",
    "text_length",
}
assert required_filing_columns <= set(filings_df.columns)
assert filings_df.filter(
    pl.any_horizontal(pl.col(list(required_filing_columns)).is_null())
).is_empty()
assert filings_df.select(pl.struct(["symbol", "accession_no"]).is_duplicated().sum()).item() == 0
assert filings_df.filter(pl.col("text").str.len_chars() != pl.col("text_length")).is_empty()
# 显示文字：已通过 load_sec_filings() 加载 `{len(filings_df)}` 份 10-K 申报文件
print(f"Loaded {len(filings_df)} 10-K filings via load_sec_filings()")

# 仅在使用大语言模型抽取三元组时选取数据子集，以控制 Qwen 的运行时间。
# 使用缓存时，仓库中的三元组来自整个语料库，
# 因此在这里选取子集会导致每幅图都被误标为来自该子集，而这些图都不是用该子集生成的。
if MAX_COMPANIES > 0 and RERUN_EXTRACTION:
    keep = sorted(filings_df["symbol"].unique().to_list())[:MAX_COMPANIES]
    filings_df = filings_df.filter(pl.col("symbol").is_in(keep))
    # 显示文字：已按 MAX_COMPANIES=`{MAX_COMPANIES}` 选取子集：共 `{len(filings_df)}` 份申报文件，涉及 `{filings_df['symbol'].n_unique()}` 家公司
    print(
        f"Subset to MAX_COMPANIES={MAX_COMPANIES}: {len(filings_df)} filings "
        f"across {filings_df['symbol'].n_unique()} companies"
    )
elif MAX_COMPANIES > 0:
    # 显示文字：已忽略 MAX_COMPANIES=`{MAX_COMPANIES}`：RERUN_EXTRACTION 为 False，且缓存中的三元组来自完整语料库
    print(
        f"MAX_COMPANIES={MAX_COMPANIES} ignored: RERUN_EXTRACTION is False, and the "
        "cached triples were extracted from the full corpus"
    )

# 显示摘要
print(f"\nCompanies: {filings_df['symbol'].n_unique()}")
print(f"Filings: {len(filings_df)}")
if "year" in filings_df.columns:
    years = filings_df["year"].unique().sort().to_list()
    # 显示文字：年份：`{years}`
    print(f"Years: {years}")

# %% [markdown]
# <a id="4-relationship-schema"></a>
#
# ## 4. 关系模式
#
# 定义知识图谱的模式。每条抽取的关系都表示为一个主语–谓词–宾语三元组，谓词仅限于三种金融关系类型。

# %% [markdown]
# <a id="triple-dataclass"></a>
#
# ### 三元组数据类
#
# 用于存放知识图谱中一条边的轻量级容器。`to_dict()` 方法支持批量序列化，以便使用 Neo4j 的 UNWIND 加载数据。


# %%
@dataclass
class Triple:
    # 中文说明
    # 由主语、谓词和宾语构成的一条关系。
    """A subject-predicate-object relationship."""

    subject: str
    predicate: str
    object: str

    def to_dict(self) -> dict:
        return {"subject": self.subject, "predicate": self.predicate, "object": self.object}


# %%
RELATIONSHIP_TYPES = ["HAS_SUPPLIER", "COMPETES_WITH", "HAS_CUSTOMER"]

EXTRACTION_PROMPT = """You are a financial analyst extracting business relationships from SEC 10-K filings.

Extract ONLY the following relationship types:
1. HAS_SUPPLIER: Company depends on another entity for components/services
2. COMPETES_WITH: Company competes with another entity in a market
3. HAS_CUSTOMER: Company sells to another entity (if mentioned)

Output format: JSON array of objects with keys "subject", "predicate", "object"
- subject: The company name (use full official name)
- predicate: One of HAS_SUPPLIER, COMPETES_WITH, HAS_CUSTOMER
- object: The related entity name (abbreviated, e.g., "TSMC" not full name)

RULES:
- Extract ONLY explicitly stated relationships
- Entity names should be ≤5 words
- Normalize common names (TSMC, Foxconn, Samsung, etc.)

Example:
[{"subject": "Apple Inc.", "predicate": "HAS_SUPPLIER", "object": "TSMC"}]
"""

# %% [markdown]
# <a id="5-batch-llm-extraction"></a>
#
# ## 5. 使用大语言模型批量抽取关系
#
# 并行处理多份文档以提高吞吐量。流程将申报文件文本分批送入大语言模型，每批执行一次前向传播，再将输出的 JSON 解析为结构化三元组。

# %% [markdown]
# <a id="batch-extraction-function"></a>
#
# ### 批量抽取函数
#
# 核心抽取函数通过一次批量前向传播，让大语言模型同时处理多份申报文件的文本。

# %% [markdown]
# <a id="prompt-builder"></a>
#
# ### 提示词构建器
#
# 为单份申报文件构建对话格式的提示词，使批量抽取单元格只需负责分词、生成和 JSON 解析。


# %%
def build_batch_prompt(text: str, company_name: str) -> str:
    # 中文说明
    # 为单份申报文件创建对话格式的抽取提示词。
    """Create the chat-formatted extraction prompt for one filing."""
    user_prompt = f"""Company: {company_name}

SEC 10-K Filing Text:
{text[:6000]}

Extract all business relationships. Output ONLY valid JSON array."""
    messages = [
        {"role": "system", "content": EXTRACTION_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    # Qwen2.5 会忽略 enable_thinking；明确选用 Qwen3 时，该模型会使用这一设置。
    return LLM_TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=ENABLE_THINKING,
    )


# %% [markdown]
# <a id="batch-extraction-function"></a>
#
# ### 批量抽取函数
#
# 将一批提示词送入大语言模型，解码生成的文本，再将每条回复解析为结构化三元组。


# %%
def extract_relationships_batch(texts: list[str], company_names: list[str]) -> list[list[Triple]]:
    # 中文说明
    # 在一个批次中从多份文本抽取关系。
    #
    # 采用批量生成以高效利用 GPU。
    """
    Extract relationships from multiple texts in a single batch.

    Uses batched generation for efficient GPU utilization.
    """
    if LLM_MODEL is None or LLM_TOKENIZER is None:
        raise RuntimeError(
            "GPU-backed Qwen2.5-7B extraction is required. The sample-triple "
            "fallback has been removed."
        )

    model_inputs = LLM_TOKENIZER(
        [
            build_batch_prompt(text, company_name)
            for text, company_name in zip(texts, company_names, strict=False)
        ],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=4096,
    ).to("cuda")

    with torch.no_grad():
        generated_ids = LLM_MODEL.generate(
            **model_inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=LLM_TOKENIZER.pad_token_id,
        )

    # 解码回复
    results = []
    for i, (input_ids, output_ids) in enumerate(
        zip(model_inputs.input_ids, generated_ids, strict=False)
    ):
        # 仅获取新生成的词元
        generated = output_ids[len(input_ids) :]
        response = LLM_TOKENIZER.decode(generated, skip_special_tokens=True)

        # 解析 JSON
        triples = _parse_json_triples(response, company_names[i])
        results.append(triples)

    return results


# %% [markdown]
# <a id="json-response-parser"></a>
#
# ### JSON 回复解析器
#
# 从大语言模型输出中提取 JSON 数组，并处理常见的格式问题（数组前的引言、数组后的多余内容）。仅保留谓词类型有效的三元组。


# %%
def _parse_json_triples(response: str, company_name: str) -> list[Triple]:
    # 中文说明
    # 将 JSON 回复解析为 Triple 对象。
    """Parse JSON response into Triple objects."""
    # 如果存在 Qwen3 思考块，则将其移除（Qwen2.5 从不输出思考块）。
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    try:
        start_idx = response.find("[")
        end_idx = response.rfind("]") + 1
        if start_idx >= 0 and end_idx > start_idx:
            json_str = response[start_idx:end_idx]
            extracted = json.loads(json_str)
            return [
                Triple(
                    subject=item.get("subject", company_name),
                    predicate=item.get("predicate", ""),
                    object=item.get("object", ""),
                )
                for item in extracted
                if item.get("predicate") in RELATIONSHIP_TYPES
            ]
    except (json.JSONDecodeError, KeyError):
        pass
    return []


# %% [markdown]
# <a id="batch-iterator-utility"></a>
#
# ### 批次迭代工具
#
# 用一个简单的辅助函数将申报文件分块，以适合 GPU 的批大小进行处理。


# %%
def batched(iterable, n: int) -> Generator:
    # 中文说明
    # 从可迭代对象中依次产出大小为 n 的数据块。
    """Yield successive n-sized chunks from iterable."""
    items = list(iterable)
    for i in range(0, len(items), n):
        yield items[i : i + n]


# %% [markdown]
# <a id="6-extract-relationships"></a>
#
# ## 6. 抽取关系
#
# 生成并保存现有缓存时，Qwen2.5-7B-Instruct 每批处理 2 份申报文件，共处理 601 份。在 NVIDIA RTX 3090 上耗时约 27 分钟，占用约 14 GB 显存。生产流程不支持使用 CPU 重新生成缓存。
#
# **预计算缓存**：仓库随附一份已缓存的抽取结果（`output/supply_chain_cache/extracted_triples.parquet`，11KB），来源为 SEC EDGAR 上公开的 10-K 申报文件。Parquet 文件的原始字节和配套元数据已随本次抽取的完整产物一并提交。因此，即使没有 GPU，也可以探索图分析、Neo4j 加载和可视化部分。
#
# 要自行运行完整的大语言模型抽取流程，请使用以下设置：
# ```python
# RERUN_EXTRACTION = True  # in the parameters cell above
# ```
#
# <!-- ml4t-zh-fence:930fd6bb8d4465ae -->
# **代码注释（中文对照）**
#
# - 第 1 行：在上方参数单元中设置
# <!-- /ml4t-zh-fence -->
#
# 配套文件 `extracted_triples.meta.json` 记录了该 Parquet 文件的内容哈希值、模式、行数及抽取器标识。读取时会重新计算哈希值，如果缓存与记录的原始抽取结果不一致，读取就会失败。

# %%
EXPECTED_CACHE_COLUMNS = ("subject", "predicate", "object")
CACHE_ROWS_MIN = 100
CACHE_ROWS_MAX = 50_000


def _hash_cache_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# %% [markdown]
# <a id="cache-validator"></a>
#
# ### 缓存校验器
#
# 构建图的边之前，校验缓存的字节内容、模式和行数。


# %%
def _validate_cache(parquet_path: Path, meta_path: Path) -> pl.DataFrame:
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Cache parquet exists but {meta_path.name} is missing. "
            "Delete the parquet or set RERUN_EXTRACTION=True to regenerate both."
        )
    meta = json.loads(meta_path.read_text())
    current_hash = _hash_cache_bytes(parquet_path)
    if current_hash != meta["content_hash"]:
        raise ValueError(
            f"Cache hash mismatch for {parquet_path.name}: "
            f"file={current_hash[:16]}, meta={meta['content_hash'][:16]}. "
            "Delete both files or set RERUN_EXTRACTION=True."
        )
    df = pl.read_parquet(parquet_path)
    if tuple(df.columns) != EXPECTED_CACHE_COLUMNS:
        raise ValueError(
            f"Cache schema drift: columns={df.columns}, expected={list(EXPECTED_CACHE_COLUMNS)}."
        )
    n_rows = df.height
    if not (CACHE_ROWS_MIN <= n_rows <= CACHE_ROWS_MAX):
        raise ValueError(
            f"Cache row count {n_rows} outside plausible range "
            f"[{CACHE_ROWS_MIN}, {CACHE_ROWS_MAX}]."
        )
    if n_rows != meta["row_count"]:
        raise ValueError(
            f"Cache row count {n_rows} disagrees with meta row_count {meta['row_count']}."
        )
    return df


# %% [markdown]
# <a id="cache-metadata-writer"></a>
#
# ### 缓存元数据写入器
#
# 每当显式启用缓存重新生成功能时，准确记录本次抽取的标识信息。


# %%
def _write_cache_meta(parquet_path: Path, meta_path: Path, n_rows: int) -> None:
    meta = {
        "content_hash": _hash_cache_bytes(parquet_path),
        "schema": list(EXPECTED_CACHE_COLUMNS),
        "row_count": n_rows,
        "model_name": MODEL_NAME,
        "max_companies": MAX_COMPANIES,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path.write_text(json.dumps(meta, indent=2))


# %% [markdown]
# <a id="extraction-runner"></a>
#
# ### 抽取执行器
#
# 仅在参数明确要求时重新生成所有候选三元组。


# %%
def run_full_extraction(filing_records: list[dict]) -> tuple[list[Triple], float]:
    # 中文说明
    # 执行确定性批量抽取并显示进度。
    """Run deterministic batch extraction with visible progress."""
    started = time.time()
    extracted: list[Triple] = []
    n_batches = (len(filing_records) + BATCH_SIZE - 1) // BATCH_SIZE
    for batch_idx, batch in enumerate(batched(filing_records, BATCH_SIZE)):
        texts = [record["text"][:6000] for record in batch]
        names = [record["company_name"] for record in batch]
        batch_results = extract_relationships_batch(texts, names)
        for triples in batch_results:
            extracted.extend(triples)
        elapsed = time.time() - started
        rate = (batch_idx + 1) / elapsed if elapsed else 0.0
        remaining = (n_batches - batch_idx - 1) / rate if rate else 0.0
        # 显示文字：批次 `{batch_idx + 1}`/`{n_batches}`：`{len(batch)}` 份申报文件，`{sum(map(len, batch_results))}` 条关系，累计 `{len(extracted)}` 条 [已用 `{elapsed:.0f}` 秒，约剩 `{remaining:.0f}` 秒]
        print(
            f"Batch {batch_idx + 1}/{n_batches}: {len(batch)} filings, "
            f"{sum(map(len, batch_results))} relationships, {len(extracted)} total "
            f"[{elapsed:.0f}s elapsed, about {remaining:.0f}s remaining]",
            flush=True,
        )
        torch.cuda.empty_cache()
    return extracted, time.time() - started


# %%
CACHE_DIR = get_chapter_dir(23) / "output" / "supply_chain_cache"
CACHE_PATH = CACHE_DIR / "extracted_triples.parquet"
CACHE_META_PATH = CACHE_DIR / "extracted_triples.meta.json"

if not RERUN_EXTRACTION:
    cached_df = _validate_cache(CACHE_PATH, CACHE_META_PATH)
    CACHE_META = json.loads(CACHE_META_PATH.read_text())
    all_triples = [
        Triple(r["subject"], r["predicate"], r["object"]) for r in cached_df.iter_rows(named=True)
    ]
    extraction_elapsed = None
    # MODEL_NAME 指定重新抽取时将使用的模型。缓存本身记录了实际生成它的模型，
    # 覆盖参数无法改变这条历史记录。
    EXTRACTOR_NAME = CACHE_META["model_name"]
    CACHE_CONTENT_HASH = CACHE_META["content_hash"]
    # 显示文字：已从 `{CACHE_PATH.name}` 加载并校验 `{len(all_triples)}` 个缓存三元组
    print(f"Loaded and validated {len(all_triples)} cached triples from {CACHE_PATH.name}")
    # 显示文字：生成缓存的模型：`{EXTRACTOR_NAME}`，共 `{CACHE_META['row_count']}` 行
    print(f"Cache producer: {EXTRACTOR_NAME}, {CACHE_META['row_count']} rows")
    # 将范围缩小到生成缓存时记录的公司集合。若重新生成缓存时设置了
    # MAX_COMPANIES，缓存就只覆盖部分语料，下文的名录和图表都必须与三元组的来源文件一致。
    CACHE_SCOPE = int(CACHE_META.get("max_companies", 0) or 0)
    if CACHE_SCOPE:
        cached_symbols = sorted(filings_df["symbol"].unique().to_list())[:CACHE_SCOPE]
        filings_df = filings_df.filter(pl.col("symbol").is_in(cached_symbols))
        years = filings_df["year"].unique().sort().to_list()
        # 显示文字：缓存覆盖范围为 MAX_COMPANIES=`{CACHE_SCOPE}`：已缩小至 `{len(filings_df)}` 份申报文件，涉及 `{filings_df['symbol'].n_unique()}` 家公司
        print(
            f"Cache covers MAX_COMPANIES={CACHE_SCOPE}: narrowed to {len(filings_df)} "
            f"filings across {filings_df['symbol'].n_unique()} companies"
        )
else:
    all_triples, extraction_elapsed = run_full_extraction(filings_df.to_dicts())
    cache_df = pl.DataFrame([triple.to_dict() for triple in all_triples])
    cache_df.write_parquet(CACHE_PATH)
    _write_cache_meta(CACHE_PATH, CACHE_META_PATH, len(all_triples))
    EXTRACTOR_NAME = MODEL_NAME
    CACHE_CONTENT_HASH = _hash_cache_bytes(CACHE_PATH)
    # 显示文字：已重新生成 `{len(all_triples)}` 个三元组，耗时 `{extraction_elapsed:.1f}` 秒
    print(f"Regenerated {len(all_triples)} triples in {extraction_elapsed:.1f}s")

# %% [markdown]
# <a id="7-entity-resolution"></a>
#
# ## 7. 实体消歧
#
# 抽取提示词向模型提供申报公司的名称，并要求模型原样使用该名称作为主语。缓存中有 133 个不同的主语字符串，其中 51 个原样保留了公司名称。另有 61 个仍指同一申报主体，只是大小写、标点或词序有所不同。还有 21 个指向其他实体，通常是经营性子公司或品牌。如果不合并这些写法，每种写法都会成为一个独立节点，后续计算的每个度数也就都基于拆散后的节点。
#
# 这里分两步归并名称。首先生成规范键，消除大小写、标点、公司后缀和词序的影响，让同一名称的所有写法归入一个节点。然后用这个键查询根据语料库本身建立的标普 100 指数成分公司申报名录，匹配成功就采用申报公司的正式名称。正是这第二步，让一家在其他公司文件中被列为竞争对手的公司，与提交自身 10-K 文件的这家公司对应到同一个节点。

# %% [markdown]
# <a id="canonical-entity-key"></a>
#
# ### 实体规范键
#
# 图中每个名称都使用这种连接键。对保留下来的词元排序，就能将 `SCHWAB CHARLES CORP` 与 `The Charles Schwab Corporation` 合并。这是此处唯一能合并词序不同的名称的规则。在这份缓存中，它恰好合并了一组名称，即这家公司的四种写法。

# %%
CORPORATE_SUFFIXES = frozenset(
    {
        "inc",
        "incorporated",
        "corp",
        "corporation",
        "co",
        "cos",
        "company",
        "companies",
        "plc",
        "ltd",
        "limited",
        "lp",
        "llc",
        "holdings",
        "holding",
        "group",
        "the",
        "nv",
        "sa",
        "ag",
        "new",
        "del",
        "de",
    }
)


def entity_key(name: str) -> str:
    # 中文说明
    # 规范连接键，消除了大小写、标点、公司后缀和词序的影响。
    """Canonical join key: case, punctuation, corporate suffix and word order removed."""
    stripped = re.sub(r"[^a-z0-9]+", " ", name.lower())
    tokens = [token for token in stripped.split() if token not in CORPORATE_SUFFIXES]
    return " ".join(sorted(tokens or stripped.split()))


def normalize_entity_text(name: str) -> str:
    # 中文说明
    # 合并抽取名称中连续的空白字符，并去除末尾标点。
    """Collapse whitespace and strip trailing punctuation from extracted names."""
    return " ".join(name.split()).strip(" ,.;:")


# %% [markdown]
# <a id="filer-roster"></a>
#
# ### 申报公司名录
#
# 凡是参与抽取的申报文件，语料库都记录了申报公司的正式名称，因此三元组的主语名称无需猜测。Alphabet 以同一名称、两个不同的股票代码申报，这也是名录使用名称作为键的原因。

# %%
FILER_ROSTER: dict[str, str] = {}
for filer_name in sorted(set(filings_df["company_name"].to_list())):
    FILER_ROSTER.setdefault(entity_key(filer_name), filer_name)
assert len(FILER_ROSTER) == len(set(filings_df["company_name"].to_list())), (
    "two filers share a canonical key; the roster cannot resolve between them"
)
# 显示文字：申报公司名录：`{len(FILER_ROSTER)}` 家发行人，对应 `{filings_df['symbol'].n_unique()}` 个股票代码
print(f"Filer roster: {len(FILER_ROSTER)} issuers from {filings_df['symbol'].n_unique()} symbols")

# %% [markdown]
# <a id="entity-alias-map"></a>
#
# ### 实体别名映射表
#
# 这张表列出从不向 SEC 提交申报文件的实体的简称，申报公司名录无法覆盖这些实体。抽取提示词已经要求模型输出 `TSMC` 而非法定全称，下方打印的命中次数可以看出还有多少名称需要用别名表转换。

# %%
ENTITY_ALIASES = {
    "Taiwan Semiconductor Manufacturing Company": "TSMC",
    "Taiwan Semiconductor": "TSMC",
    "Foxconn Technology Group": "Foxconn",
    "Hon Hai Precision": "Foxconn",
    "Samsung Electronics": "Samsung",
    "SK Hynix": "SK Hynix",
    "Hynix": "SK Hynix",
    "Advanced Micro Devices": "AMD",
    "Amazon Web Services": "AWS",
    "Microsoft Azure": "Azure",
}
ALIAS_BY_KEY = {entity_key(variant): standard for variant, standard in ENTITY_ALIASES.items()}
assert len(ALIAS_BY_KEY) == len(ENTITY_ALIASES), "two aliases collapse onto one canonical key"

# %% [markdown]
# <a id="generic-entity-filter"></a>
#
# ### 泛称过滤器
#
# 剔除无法指明具体公司或组织的类别短语。过滤器按规范键匹配，无论短语改变了大小写，还是加上了列表中没有的连字符，都无法绕过过滤。

# %%
# 泛指类别的短语并非图中的具名实体。用竖线分隔各短语，
# 可让这份供读者查看的配置保持紧凑。
GENERIC_ENTITY_NAMES = """
aluminum suppliers|broadcast station group|broadcast station groups|composite suppliers
media corporation|media corporations|numerous suppliers|restaurants|third party suppliers
unaffiliated third party suppliers|consumers|third parties|third party|third-party
third-party manufacturer|third-party manufacturers|third-party tower operators
financial institutions|financial institution|governments|government|government agencies
distributors|wholesale distributors|vendors|wholesalers|travelers|hospitals|merchants
leaf merchants|domestic tobacco growers|fintechs|businesses|pharmaceutical companies
manufacturers|sensor manufacturers|electronics|electronics manufacturing service providers
travel service providers|enterprises|banks|airlines|routers|infrastructure equipment
insurance company clients|academic|energy|healthcare|semiconductor|hd mapping companies
sellers|buyers|startups|suppliers|research and industrial|food & beverage|power & renewables
agricultural|grapes|patients and communities|business and general aviation aircraft operators
mobile providers|other multichannel video providers|digital messaging and payment platforms
high-frequency stores|3000+ small businesses|small, minority- and women-owned businesses
construction, earthmoving, material handling, roadbuilding, and/or forestry equipment locations
""".strip()
GENERIC_ENTITY_KEYS = frozenset(
    entity_key(name.strip()) for name in GENERIC_ENTITY_NAMES.replace("\n", "|").split("|")
)
assert not (GENERIC_ENTITY_KEYS & set(FILER_ROSTER)), "a generic phrase collides with a filer"


# %%
def is_actionable_entity(name: str, predicate: str) -> bool:
    # 中文说明
    # 剔除无法指明真实图节点的通用占位名称。
    """Reject generic placeholders that do not identify a real graph node."""
    lower = name.lower()
    if not name or entity_key(name) in GENERIC_ENTITY_KEYS:
        return False
    if predicate == "HAS_SUPPLIER" and "supplier" in lower and lower not in {"supplier.io"}:
        return False
    return not (predicate == "HAS_CUSTOMER" and "customer" in lower)


# %% [markdown]
# <a id="canonical-name-chooser"></a>
#
# ### 规范名称选择器
#
# 共享同一键的所有名称都归入一个节点，因此需要选定一种写法来代表整组名称。如果匹配到申报公司，就采用语料库中的写法。否则，选用出现次数最多的写法，次数相同时将全大写形式排在最后。因此，如果一组中 `Apple` 和 `APPLE` 各出现一次，最终就采用 `Apple`。


# %%
def build_canonical_names(triples: list[Triple]) -> tuple[dict[str, str], dict[str, int]]:
    # 中文说明
    # 将每个抽取的名称映射到一种规范形式，并统计别名改写次数。
    """Map every extracted name to one canonical form, and count the alias rewrites."""
    frequency: Counter[str] = Counter()
    forms: dict[str, set[str]] = {}
    for triple in triples:
        for raw in (triple.subject, triple.object):
            name = normalize_entity_text(raw)
            if not name:
                continue
            frequency[name] += 1
            forms.setdefault(entity_key(name), set()).add(name)

    canonical: dict[str, str] = {}
    alias_hits: Counter[str] = Counter()
    for key, group in forms.items():
        if key in FILER_ROSTER:
            chosen = FILER_ROSTER[key]
        elif key in ALIAS_BY_KEY:
            chosen = ALIAS_BY_KEY[key]
            alias_hits[key] += sum(frequency[name] for name in group)
        else:
            chosen = sorted(group, key=lambda name: (-frequency[name], name.isupper(), name))[0]
        for name in group:
            canonical[name] = chosen
    return canonical, alias_hits


def resolve_entity(name: str, canonical: dict[str, str]) -> str:
    # 中文说明
    # 将一个抽取的名称解析为相应图节点的规范名称。
    """Resolve one extracted name to its canonical graph node name."""
    cleaned = normalize_entity_text(name)
    return canonical.get(cleaned, cleaned)


# %%
CANONICAL_NAMES, ALIAS_HITS = build_canonical_names(all_triples)

resolved_triples = []
for t in all_triples:
    resolved_subject = resolve_entity(t.subject, CANONICAL_NAMES)
    resolved_object = resolve_entity(t.object, CANONICAL_NAMES)
    if not is_actionable_entity(resolved_subject, t.predicate):
        continue
    if not is_actionable_entity(resolved_object, t.predicate):
        continue
    resolved_triples.append(
        Triple(subject=resolved_subject, predicate=t.predicate, object=resolved_object)
    )

# 去重
unique_triples = list({(t.subject, t.predicate, t.object): t for t in resolved_triples}.values())
# 显示文字：消歧并去重后：`{len(unique_triples)}` 个不同的三元组
print(f"After resolution and dedup: {len(unique_triples)} unique triples")

# %% [markdown]
# <a id="what-resolution-actually-did"></a>
#
# ### 实体消歧实际改动了什么
#
# 打印实际的处理结果，而不只声明已执行消歧。别名表显示哪些条目改写了名称，以及哪些条目没有用到。未用到的原因有两种：申报名录已覆盖对应实体，或缓存中没有与该条目匹配的写法。

# %%
raw_names = {normalize_entity_text(n) for t in all_triples for n in (t.subject, t.object) if n}
merged_names = {CANONICAL_NAMES[n] for n in raw_names if n in CANONICAL_NAMES}
raw_subjects = {normalize_entity_text(t.subject) for t in all_triples}
matched_subjects = {n for n in raw_subjects if entity_key(n) in FILER_ROSTER}
# 显示文字：抽取到的不同名称数：`{len(raw_names)}` -> 消歧后为 `{len(merged_names)}`
print(f"Distinct extracted names: {len(raw_names)} -> {len(merged_names)} after resolution")
# 显示文字：与申报公司匹配的主语字符串：`{len(matched_subjects)}`/`{len(raw_subjects)}`（另有 `{len(raw_subjects - matched_subjects)}` 个字符串指向名录未覆盖的实体）
print(
    f"Subject strings matching a filer: {len(matched_subjects)}/{len(raw_subjects)} "
    f"({len(raw_subjects - matched_subjects)} name entities the roster cannot reach)"
)
# 显示文字：别名映射表（按改写的名称字段数统计）：
print("\nAlias map, by rewritten name slots:")
for variant, standard in ENTITY_ALIASES.items():
    key = entity_key(variant)
    if key in FILER_ROSTER:
        reason = f"unused: the filer roster resolves it to {FILER_ROSTER[key]}"
    elif ALIAS_HITS[key]:
        slots = ALIAS_HITS[key]
        reason = f"rewrote {slots} name slot{'s' if slots != 1 else ''}"
    else:
        reason = "unused: no spelling in the cache matches this variant"
    print(f"  {variant} -> {standard}: {reason}")

# %% [markdown]
# <a id="the-names-the-roster-cannot-reach"></a>
#
# ### 申报名录未覆盖的名称
#
# 主语与任何申报公司都不匹配，并不意味着它是噪声。大多数这样的主语都是经营性子公司或品牌，模型用它们代替了申报主体。单靠字符串规则，无法将 `KAYAK` 归入 `Booking Holdings Inc.`。生产流程会根据企业隶属关系解析这些名称。本流程将它们保留为独立节点，所以下面统计的公司总数大于其中的申报公司数。

# %%
unreachable_subjects = sorted(
    {t.subject for t in unique_triples if entity_key(t.subject) not in FILER_ROSTER}
)
# 显示文字：不属于标普 100 指数申报公司的主语节点数：`{len(unreachable_subjects)}`
print(f"Subject nodes that are not S&P 100 filers: {len(unreachable_subjects)}")
for name in unreachable_subjects:
    print(f"  {name}")

# %% [markdown]
# <a id="8-graph-statistics"></a>
#
# ## 8. 图统计
#
# 分析抽取的知识图谱，识别集中度风险以及多家公司共同依赖的实体。

# %%
# 计算统计量
subjects = set(t.subject for t in unique_triples)
objects = set(t.object for t in unique_triples)
all_entities = subjects | objects
companies = subjects
suppliers = {t.object for t in unique_triples if t.predicate == "HAS_SUPPLIER"}
competitors = {t.object for t in unique_triples if t.predicate == "COMPETES_WITH"}
customers = {t.object for t in unique_triples if t.predicate == "HAS_CUSTOMER"}

filer_companies = {c for c in companies if entity_key(c) in FILER_ROSTER}

supplier_rels = sum(1 for t in unique_triples if t.predicate == "HAS_SUPPLIER")
competitor_rels = sum(1 for t in unique_triples if t.predicate == "COMPETES_WITH")
customer_rels = sum(1 for t in unique_triples if t.predicate == "HAS_CUSTOMER")

# %%
# 查找共同供应商（集中度风险的关键节点）
supplier_companies = {}
for t in unique_triples:
    if t.predicate == "HAS_SUPPLIER":
        if t.object not in supplier_companies:
            supplier_companies[t.object] = set()
        supplier_companies[t.object].add(t.subject)

shared_suppliers = {s: cs for s, cs in supplier_companies.items() if len(cs) > 1}
assert shared_suppliers, (
    "no supplier is named by more than one company, so the shared-supplier figures "
    "below have nothing to draw. A subsampled extraction run reaches this state."
)

# %%
print("=" * 60)
print("KNOWLEDGE GRAPH STATISTICS")
print("=" * 60)
# 显示文字：分析的公司数：       `{len(companies)}`
print(f"Companies analyzed:       {len(companies)}")
# 显示文字：不同供应商数：         `{len(suppliers)}`
print(f"Unique suppliers:         {len(suppliers)}")
# 显示文字：不同竞争对手数：       `{len(competitors)}`
print(f"Unique competitors:       {len(competitors)}")
# 显示文字：不同客户数：         `{len(customers)}`
print(f"Unique customers:         {len(customers)}")
# 显示文字：实体总数：           `{len(all_entities)}`
print(f"Total entities:           {len(all_entities)}")
# 显示文字：供应商关系数：   `{supplier_rels}`
print(f"Supplier relationships:   {supplier_rels}")
# 显示文字：竞争关系数： `{competitor_rels}`
print(f"Competitor relationships: {competitor_rels}")
# 显示文字：客户关系数：   `{customer_rels}`
print(f"Customer relationships:   {customer_rels}")
# 显示文字：关系总数：      `{len(unique_triples)}`
print(f"Total relationships:      {len(unique_triples)}")
# 显示文字：其中，标普 100 指数申报公司数： `{len(filer_companies)}`
print(f"  of the companies, S&P 100 filers: {len(filer_companies)}")
# 显示文字：仅一家公司提及的供应商数：   `{len(suppliers) - len(shared_suppliers)}`
print(f"  suppliers named by one company:   {len(suppliers) - len(shared_suppliers)}")
# 显示文字：多家公司提及的供应商数： `{len(shared_suppliers)}`
print(f"  suppliers named by more than one: {len(shared_suppliers)}")

if shared_suppliers:
    # 显示文字：多家公司提及的供应商：
    print("\nSuppliers named by more than one company:")
    sorted_shared = sorted(shared_suppliers.items(), key=lambda x: len(x[1]), reverse=True)
    for supplier, companies_set in sorted_shared[:10]:
        print(f"  {supplier}: {len(companies_set)} companies")

# %% [markdown]
# 抽取出的供应商几乎都只被一家公司提及，因此本章查询的共享结构只涉及上面列出的少数供应商。这反映的是 10-K 文件的披露特点，而非供应链本身的特征：申报公司列出必须披露的供应商，只有许多申报公司都依赖的供应商才会被反复提及。
#
# 共同供应商节点的度衡量的是抽取所得图谱中的风险敞口集中度。它无法确定供应中断的概率，也无法确立风险传播的因果关系。审核抽取的实体之后，这项指标可用于投资组合诊断。

# %% [markdown]
# <a id="relationship-type-distribution"></a>
#
# ### 关系类型分布
#
# 图中展示了边的类别，以及支持上述共同供应商结论的供应商节点度分布。子图 (b) 绘出了所有被多家公司提及的供应商，因此条形数量本身就是分析结果，并未按排名截取前 N 个。

# %%
RELATIONSHIP_FIGURE_ALT = (
    f"Two stacked panels. The upper bar chart counts extracted edges by class: "
    f"{competitor_rels} competitor, {customer_rels} customer and {supplier_rels} "
    f"supplier relationships. The lower horizontal bar chart shows the "
    f"{len(shared_suppliers)} suppliers named by more than one company: "
    + ", ".join(
        f"{name} at {len(cs)}"
        for name, cs in sorted(shared_suppliers.items(), key=lambda kv: -len(kv[1]))
    )
    + " companies."
)

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)

# 子图 (a)：各类关系的数量
rel_types = ["Supplier", "Competitor", "Customer"]
rel_counts = [supplier_rels, competitor_rels, customer_rels]
bars = axes[0].bar(rel_types, rel_counts, color=[COLORS["blue"], COLORS["amber"], COLORS["copper"]])
# 显示文字：关系数量
axes[0].set_ylabel("Number of Relationships")
for bar, count in zip(bars, rel_counts):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 3,
        str(count),
        ha="center",
        fontweight="bold",
    )

# 子图 (b)：所有被多家公司提及的供应商，未按排名截取前 N 个
sorted_shared = sorted(shared_suppliers.items(), key=lambda x: len(x[1]), reverse=True)
names = [s[:20] for s, _ in sorted_shared]
counts = [len(cs) for _, cs in sorted_shared]
axes[1].barh(range(len(names)), counts, color=COLORS["amber"])
axes[1].set_yticks(range(len(names)))
axes[1].set_yticklabels(names, fontsize=8)
# 显示文字：提及该供应商的公司数
axes[1].set_xlabel("Companies naming this supplier")
# 显示文字：多家公司提及的供应商
axes[1].set_title("Suppliers named by more than one company", loc="left")
axes[1].invert_yaxis()
# 显示文字：在抽取的 `{len(suppliers)}` 家供应商中，
# 有 `{len(suppliers) - len(shared_suppliers)}` 家仅被一家公司提及
axes[1].text(
    0.99,
    0.05,
    f"{len(suppliers) - len(shared_suppliers)} of {len(suppliers)} extracted suppliers\n"
    "are named by one company only",
    transform=axes[1].transAxes,
    ha="right",
    va="bottom",
    fontsize=8,
    color=COLORS["slate"],
)

# 显示文字：抽取的关系类别及其中的共同供应商
# 显示文字：`{EXTRACTOR_NAME}` 从标普 100 指数成分公司 10-K 申报文件中抽取的结果，`{min(years)}`-`{max(years)}`
add_message_title(
    axes[0],
    "Extracted relationship classes and their shared suppliers",
    subtitle=(
        f"{EXTRACTOR_NAME} extraction from the S&P 100 10-K filings, {min(years)}-{max(years)}"
    ),
)
# 显示文字：两幅子图上下排列。上方的条形图按类别统计抽取的边：竞争关系 `{competitor_rels}` 条、客户关系 `{customer_rels}` 条、供应商关系 `{supplier_rels}` 条。下方的水平条形图展示了多家公司提及的 `{len(shared_suppliers)}` 家供应商：
show_with_alt(fig, RELATIONSHIP_FIGURE_ALT)

# %% [markdown]
# <a id="9-neo4j-batch-loading"></a>
#
# ## 9. 向 Neo4j 批量加载数据
#
# 使用 UNWIND 高效地批量加载图数据。UNWIND 接收列表参数并将其展开为多行，这样一条 Cypher 语句就能在一个事务中创建数百个节点和关系，无需为每条关系单独执行一条语句。

# %% [markdown]
# <a id="batch-loader"></a>
#
# ### 批量加载器
#
# 分两轮将所有三元组载入 Neo4j（先加载供应商关系，再加载竞争关系）。使用 MERGE 避免重复，并且只清除本笔记本创建的供应链关系。

# %% [markdown]
# <a id="batch-query-runner"></a>
#
# ### 批量查询执行器
#
# 为一批谓词相同的三元组执行一条 UNWIND 语句，并返回已加载的关系数。


# %%
def run_unwind_batch(session, batch: list[Triple], query: str) -> int:
    # 中文说明
    # 执行一次 UNWIND 操作，载入一批三元组。
    """Execute one UNWIND load for a batch of triples."""
    batch_data = [triple.to_dict() for triple in batch]
    session.run(query, batch=batch_data)
    return len(batch)


# %% [markdown]
# <a id="unwind-templates-per-predicate"></a>
#
# ### 各谓词的 UNWIND 模板
#
# 每个供应链谓词都有自己的 MERGE 模板。所有模板都按 `:Entity {name}` 合并节点，再将角色作为第二个标签添加，因为同一名称无论出现在边的哪一端，都代表同一实体。如果改按角色标签合并，Microsoft 在这里就会有三个独立节点：它本身是一家申报公司，也被一家公司列为供应商，还被另一家公司列为客户。


# %%
UNWIND_TEMPLATES: dict[str, str] = {
    "HAS_SUPPLIER": """
        UNWIND $batch AS row
        MERGE (c:Entity {name: row.subject})
        SET c:Company
        MERGE (s:Entity {name: row.object})
        SET s:Supplier
        MERGE (c)-[:HAS_SUPPLIER]->(s)
        """,
    "COMPETES_WITH": """
        UNWIND $batch AS row
        MERGE (c1:Entity {name: row.subject})
        SET c1:Company
        MERGE (c2:Entity {name: row.object})
        SET c2:Company
        MERGE (c1)-[:COMPETES_WITH]->(c2)
        """,
    "HAS_CUSTOMER": """
        UNWIND $batch AS row
        MERGE (c:Entity {name: row.subject})
        SET c:Company
        MERGE (cust:Entity {name: row.object})
        SET cust:Customer
        MERGE (c)-[:HAS_CUSTOMER]->(cust)
        """,
}


# %% [markdown]
# <a id="predicate-scoped-loader"></a>
#
# ### 按谓词加载
#
# 对同一谓词的三元组逐批运行 `run_unwind_batch`。


# %%
def _load_predicate(session, triples: list[Triple], predicate: str, batch_size: int) -> int:
    # 中文说明
    # 使用单个谓词对应的 UNWIND 模板加载该谓词的所有三元组。
    """Load all triples of a single predicate using its UNWIND template."""
    subset = [t for t in triples if t.predicate == predicate]
    loaded = 0
    for batch in batched(subset, batch_size):
        loaded += run_unwind_batch(session, batch, UNWIND_TEMPLATES[predicate])
    return loaded


# %% [markdown]
# <a id="clearing-an-existing-graph"></a>
#
# ### 清理已有图数据
#
# 本笔记本与本章其他笔记本共用一个数据库，也是第二个写入 `:Company` 节点的笔记本。`08_8k_event_extraction` 将事件关系连接到带有该标签的节点，并为 `Company.name` 声明了唯一性约束。因此，重置时不能删除这些公司节点，也不能为已有名称留下第二个节点。
#
# 将已有的 `:Company` 节点纳入 `:Entity`，便可避免产生重复节点。如果跳过这一步，而数据库先运行过 08，其中就已经有了 `(:Company {name: "Apple
# Inc."})`。此时 `MERGE (:Entity {name: "Apple Inc."})` 匹配不到任何节点，加载操作便会创建第二个节点，随即遭到唯一性约束拒绝。
#
# 只删除不再有任何关系的实体节点，可以保护 08 写入的数据。如果对 `:Entity` 执行 `DETACH DELETE`，就会连同 08 写入的 `APPOINTED` 和 `ACQUIRED` 边一起删除，因为纳入之后，那些节点也带有这个标签。


# %%
RESET_STATEMENTS = (
    # 本笔记本自身创建的边，不论由哪个版本写入。
    "MATCH (:Company)-[r:HAS_SUPPLIER|COMPETES_WITH|HAS_CUSTOMER]->() DELETE r",
    # 本章中每个名称对应一个节点：在执行任何按 :Entity 合并的操作前，先将 08 或本笔记本早期版本写入的公司节点纳入 :Entity。
    "MATCH (n:Company) WHERE NOT n:Entity SET n:Entity",
    # 旧版本按角色标签匹配节点。清除旧的供应链关系后，现行加载流程不会再用到那些只有角色标签、没有 `:Entity` 标签的旧节点。
    "MATCH (n:Supplier) WHERE NOT n:Entity DETACH DELETE n",
    "MATCH (n:Customer) WHERE NOT n:Entity DETACH DELETE n",
    # 加载时会重新添加角色标签；如果保留过时的标签，它会在对应的边删除后继续存在。
    "MATCH (n:Entity) REMOVE n:Supplier, n:Customer",
    # 剩余节点中，完全没有边的节点不属于任何笔记本。
    "MATCH (n:Entity) WHERE NOT (n)--() DELETE n",
)


# %% [markdown]
# <a id="top-level-batch-loader"></a>
#
# ### 顶层批量加载器
#
# 重置供应链子图，然后将每个谓词交给 `_load_predicate` 处理。


# %%
def load_to_neo4j_batch(triples: list[Triple], batch_size: int = 1000) -> int:
    # 中文说明
    # 使用 UNWIND 将三元组高效地批量载入 Neo4j。
    #
    # 返回已加载的三元组数量。
    """
    Load triples to Neo4j using UNWIND for batch efficiency.

    Returns count of loaded triples.
    """
    if NEO4J_DRIVER is None:
        raise RuntimeError(
            "Neo4j is required for this load step. Start Neo4j and set "
            "NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD."
        )

    loaded = 0
    with NEO4J_DRIVER.session() as session:
        for statement in RESET_STATEMENTS:
            session.run(statement)
        for predicate in UNWIND_TEMPLATES:
            loaded += _load_predicate(session, triples, predicate, batch_size)

    # 显示文字：已将 `{loaded}` 个三元组载入 Neo4j（批大小：`{batch_size}`）
    print(f"Loaded {loaded} triples to Neo4j (batch size: {batch_size})")
    return loaded


print("\n" + "=" * 60)
print("NEO4J BATCH LOADING")
print("=" * 60)

load_start_time = time.time()
loaded_count = load_to_neo4j_batch(unique_triples, batch_size=500)
with NEO4J_DRIVER.session() as session:
    persisted_count = session.run(
        "MATCH (:Company)-[r:HAS_SUPPLIER|COMPETES_WITH|HAS_CUSTOMER]->() RETURN count(r) AS n"
    ).single()["n"]
    persisted_entities = session.run(
        "MATCH (n:Entity) WHERE EXISTS { (n)-[:HAS_SUPPLIER|COMPETES_WITH|HAS_CUSTOMER]-() } "
        "RETURN count(n) AS n"
    ).single()["n"]
assert persisted_count == len(unique_triples), (
    f"Neo4j contains {persisted_count} supply-chain edges; expected {len(unique_triples)}"
)
assert persisted_entities == len(all_entities), (
    f"Neo4j holds {persisted_entities} entity nodes on the supply-chain edges; "
    f"expected {len(all_entities)}. A name that reached the graph twice means "
    "resolution did not collapse it."
)
load_elapsed = time.time() - load_start_time
# 显示文字：加载完成，耗时 `{load_elapsed:.2f}` 秒
print(f"Loading completed in {load_elapsed:.2f}s")
# 显示文字：供应链边连接的实体节点数：`{persisted_entities}`，边数：`{persisted_count}`
print(f"Entity nodes on supply-chain edges: {persisted_entities}, edges: {persisted_count}")

# %% [markdown]
# <a id="graph-snapshot"></a>
#
# ### 图快照
#
# `09_knowledge_graph_features` 会读回这张图，需要确认读到的确实是本笔记本写入的完整图，而非某次运行中途留下的图。这里根据 Neo4j 实际返回的图计算并记录其标识。这样，下游校验比较的是两次独立读取的结果，无需依赖人工更新的常量。
#
# 09 中也保留了相同的关系查询文本。如果任一处的文本发生偏离，两次读取结果的排序就会不同，哈希值比对也就会失败，这正是预期的结果。

# %%
SNAPSHOT_NAME = "ch23_supply_chain"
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


def read_graph_identity(session) -> tuple[str, dict[str, int], int]:
    # 中文说明
    # 按 Neo4j 返回的顺序计算供应链边的哈希值，并统计每类边的数量。
    """Hash the supply-chain edges as Neo4j returns them, with per-class counts."""
    lines, counts = [], Counter()
    for record in session.run(RELATIONSHIP_QUERY):
        company = " ".join(record["company"].split())
        related = " ".join(record["related"].split())
        lines.append(f"{company}\t{record['predicate']}\t{related}")
        counts[record["predicate"]] += 1
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return digest, dict(counts), len(lines)


with NEO4J_DRIVER.session() as session:
    graph_sha256, edge_counts, edge_total = read_graph_identity(session)
    SUPPLY_SNAPSHOT = {
        "name": SNAPSHOT_NAME,
        "graph_sha256": graph_sha256,
        "company_count": len(companies),
        "entity_count": persisted_entities,
        "edge_total": edge_total,
        "supplier_edges": edge_counts.get("HAS_SUPPLIER", 0),
        "competitor_edges": edge_counts.get("COMPETES_WITH", 0),
        "customer_edges": edge_counts.get("HAS_CUSTOMER", 0),
        "cache_content_hash": CACHE_CONTENT_HASH,
        "extractor": EXTRACTOR_NAME,
    }
    session.run("MERGE (s:SupplyGraphSnapshot {name: $s.name}) SET s = $s", s=SUPPLY_SNAPSHOT)

assert edge_total == len(unique_triples), (
    f"the snapshot read {edge_total} edges back; the loader wrote {len(unique_triples)}"
)
assert edge_counts == {
    "HAS_SUPPLIER": supplier_rels,
    "COMPETES_WITH": competitor_rels,
    "HAS_CUSTOMER": customer_rels,
}, f"edge classes read back as {edge_counts}"
# 显示文字：供应链图快照 `{SNAPSHOT_NAME}`：sha256 `{graph_sha256[:12]}`，共 `{edge_total}` 条边
print(f"Supply graph snapshot {SNAPSHOT_NAME}: sha256 {graph_sha256[:12]}, {edge_total} edges")

# %% [markdown]
# <a id="10-example-queries"></a>
#
# ## 10. 查询示例
#
# 用于分析供应链的 Cypher 查询。

# %%
print("\n" + "=" * 60)
print("EXAMPLE CYPHER QUERIES")
print("=" * 60)

queries = {
    "Find all suppliers for a company": """
MATCH (c:Company {name: 'Apple Inc.'})-[:HAS_SUPPLIER]->(s:Supplier)
RETURN s.name AS Supplier ORDER BY s.name
""",
    "Find shared suppliers across multiple companies": """
MATCH (s:Supplier)<-[:HAS_SUPPLIER]-(c:Company)
WITH s, COLLECT(c.name) AS companies, COUNT(c) AS company_count
WHERE company_count > 1
RETURN s.name AS Supplier, company_count, companies
ORDER BY company_count DESC LIMIT 10
""",
    "Find competitor clusters": """
MATCH (c1:Company)-[:COMPETES_WITH]->(c2:Company)
RETURN c1.name AS Company, COLLECT(c2.name) AS Competitors
ORDER BY SIZE(COLLECT(c2.name)) DESC
""",
    "Supply chain risk - single points of failure": """
MATCH (s:Supplier)<-[:HAS_SUPPLIER]-(c:Company)
WITH s, COUNT(c) AS customer_count
WHERE customer_count >= 3
RETURN s.name AS CriticalSupplier, customer_count
ORDER BY customer_count DESC
""",
}

for name, query in queries.items():
    print(f"\n-- {name} --")
    print(query.strip())

# %% [markdown]
# <a id="11-summary-statistics"></a>
#
# ## 11. 汇总统计

# %% [markdown]
# 两个阶段分别计时，耗时不相加。使用缓存时，当前进程根本没有执行抽取，
# 因此所谓的“流水线总耗时”其实只有 Neo4j 的加载时间，
# 却会让人以为它也包括生成三元组所用的 27 GPU 分钟。

# %%
summary_stats = {
    "Metric": [
        "Companies analyzed",
        "  of which S&P 100 filers",
        "Entity nodes",
        "Total relationships",
        "Supplier relationships",
        "Competitor relationships",
        "Customer relationships",
        "Unique suppliers",
        "Suppliers named by 2+ companies",
        "Suppliers named by 3+ companies",
        "Extraction time (s)",
        "Neo4j load time (s)",
        "Neo4j edges per second",
    ],
    "Value": [
        str(len(companies)),
        str(len(filer_companies)),
        str(persisted_entities),
        str(len(unique_triples)),
        str(supplier_rels),
        str(competitor_rels),
        str(customer_rels),
        str(len(suppliers)),
        str(len(shared_suppliers)),
        str(len([s for s, cs in shared_suppliers.items() if len(cs) >= 3])),
        "not run (cached)" if extraction_elapsed is None else f"{extraction_elapsed:.1f}",
        f"{load_elapsed:.1f}",
        f"{len(unique_triples) / max(load_elapsed, 1e-6):.0f}",
    ],
}

summary_df = pl.DataFrame(summary_stats)
print("\n" + "=" * 60)
print("FINAL STATISTICS")
print("=" * 60)
print(summary_df)

# %% [markdown]
# <a id="12-network-visualizations"></a>
#
# ## 12. 网络可视化
#
# 三种可视化形式：
# 1. **静态图（书中插图）**：可直接用于出版的 matplotlib 图
# 2. **交互图（笔记本）**：用于交互式探索的 pyvis 网络图
# 3. **网页导出（D3）**：供网站集成的 JSON 数据
#
# <a id="trading-applications"></a>
#
# ### 交易应用
#
# 网络视图展示了各公司的共同供应商和竞争对手群组。
# 它不估计供应中断概率或收益率，这些估计需要另外的证据。

# %%
import networkx as nx

# %% [markdown]
# <a id="build-networkx-graph"></a>
#
# ### 构建 NetworkX 图
#
# 筛选出连接公司最多的供应商，构建 NetworkX 图用于可视化。
# 这样，网络图就能突出供应链中
# 集中度风险最高的节点。


# %%
def build_networkx_graph(triples: list[Triple], min_companies: int = 2) -> nx.Graph:
    # 中文说明
    # 构建由至少 `min_companies` 家公司提及的供应商及其关联公司组成的子图。
    """Build the subgraph of suppliers named by at least `min_companies` companies."""
    G = nx.Graph()

    named_by = {}
    for t in triples:
        if t.predicate == "HAS_SUPPLIER":
            named_by.setdefault(t.object, set()).add(t.subject)

    # 按提及供应商的公司数筛选，不按排名筛选。如果排序后取前 N 名，
    # 图中就会充斥着从并列名次中任意选出的供应商。除少数以外，
    # 抽取出的供应商都只有一家公司提及，因而并列。
    kept = {s for s, cs in named_by.items() if len(cs) >= min_companies}

    for t in triples:
        if t.predicate == "HAS_SUPPLIER" and t.object in kept:
            G.add_node(t.subject, node_type="company", label=t.subject[:15])
            G.add_node(t.object, node_type="supplier", count=len(named_by[t.object]))
            G.add_edge(t.subject, t.object, edge_type="supplies")

    return G


# %%
# 构建图
MIN_SHARED_COMPANIES = 2
G = build_networkx_graph(unique_triples, min_companies=MIN_SHARED_COMPANIES)
network_suppliers = [n for n, d in G.nodes(data=True) if d.get("node_type") == "supplier"]
network_companies = [n for n, d in G.nodes(data=True) if d.get("node_type") == "company"]
# 显示文字：网络图：`{G.number_of_nodes()}` 个节点，`{G.number_of_edges()}` 条边
print(f"Network graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
# 显示文字：`{len(network_suppliers)}` 家供应商各被 `{MIN_SHARED_COMPANIES}`+ 家公司提及，共覆盖图中 `{len(companies)}` 家公司中的 `{len(network_companies)}` 家
print(
    f"{len(network_suppliers)} suppliers named by {MIN_SHARED_COMPANIES}+ companies, "
    f"reaching {len(network_companies)} of the {len(companies)} companies in the graph"
)
assert len(network_suppliers) == len(shared_suppliers), (
    "the network figure and the shared-supplier count disagree"
)

# %% [markdown]
# <a id="121-static-book-figure"></a>
#
# ### 12.1 书中使用的静态图
#
# 这幅可直接用于出版的 matplotlib 图展示了供应链集中度风险。
# 供应商位于内环（节点大小取决于连接数），公司位于外环。
# 图中标注了最关键的供应商。

# %%
import math

from matplotlib.lines import Line2D

# 各笔记本共用的样式由 ``utils.style`` 初始化。

# %% [markdown]
# <a id="static-figure-function"></a>
#
# ### 静态图绘制函数
#
# 构建双环布局：供应商位于内环（节点大小取决于度数），
# 公司位于外环。为度数最高的供应商添加标注，
# 显示依赖它的公司数量。

# %% [markdown]
# <a id="static-layout-builder"></a>
#
# ### 静态布局构建函数
#
# 只计算一次环形布局，让绘图函数只负责渲染。


# %%
def build_static_layout(
    G: nx.Graph,
) -> tuple[list[str], list[str], dict[str, tuple[float, float]], list[str]]:
    # 中文说明
    # 按类型区分节点，并将两类节点分别放在两个同心圆上。
    """Separate node types and place them on two concentric rings."""
    suppliers = [n for n, d in G.nodes(data=True) if d.get("node_type") == "supplier"]
    companies = [n for n, d in G.nodes(data=True) if d.get("node_type") == "company"]
    pos: dict[str, tuple[float, float]] = {}
    sorted_suppliers = sorted(suppliers, key=lambda x: G.degree(x), reverse=True)
    for i, supplier in enumerate(sorted_suppliers):
        angle = 2 * math.pi * i / len(sorted_suppliers)
        pos[supplier] = (math.cos(angle), math.sin(angle))
    for i, company in enumerate(companies):
        angle = 2 * math.pi * i / len(companies)
        pos[company] = (2.5 * math.cos(angle), 2.5 * math.sin(angle))
    return suppliers, companies, pos, sorted_suppliers


# %% [markdown]
# <a id="static-annotation-helper"></a>
#
# ### 静态图标注辅助函数
#
# 用一个辅助函数统一处理标题、图例和集中度标注，
# 使主绘图单元保持简洁。

# %% [markdown]
# <a id="static-supplier-callout"></a>
#
# ### 静态图中的供应商标注
#
# 突出显示连接公司最多的供应商，
# 让读者一眼就能看出集中度风险。


# %%
def add_static_supplier_callout(
    ax: plt.Axes, G: nx.Graph, pos: dict[str, tuple[float, float]], sorted_suppliers: list[str]
) -> None:
    # 中文说明
    # 在静态图中标注连接公司最多的供应商。
    """Annotate the most connected supplier in the static figure."""
    if not sorted_suppliers:
        return
    top = sorted_suppliers[0]
    top_pos = pos[top]
    # 显示文字：`{G.degree(top)}` 家公司
    # 提及该供应商
    ax.annotate(
        f"{G.degree(top)} companies\nname this supplier",
        xy=top_pos,
        xytext=(top_pos[0] + 0.8, top_pos[1] + 0.8),
        fontsize=9,
        ha="left",
        arrowprops={"arrowstyle": "->", "color": COLORS["copper"]},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": COLORS["copper"]},
    )


# %% [markdown]
# <a id="static-legend"></a>
#
# ### 静态图图例
#
# 将图例句柄保存在常量中，使完成绘图收尾工作的函数保持简短。

# %%
STATIC_LEGEND_HANDLES = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=COLORS["blue"],
        markersize=10,
        label="Companies",
    ),
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=COLORS["amber"],
        markersize=14,
        label="Shared suppliers",
    ),
]

# %% [markdown]
# <a id="static-footer"></a>
#
# ### 静态图页脚
#
# 单独添加书籍署名，使标注辅助函数保持简洁。


# %%
def add_static_footer(ax: plt.Axes) -> None:
    # 中文说明
    # 在页脚添加 ML4T 署名。
    """Add the ML4T attribution footer."""
    ax.text(
        0.99,
        0.01,
        "ML4T 3rd Edition",
        transform=ax.transAxes,
        fontsize=8,
        ha="right",
        va="bottom",
        color=COLORS["slate"],
        alpha=0.7,
    )


# %% [markdown]
# <a id="static-annotation-helper"></a>
#
# ### 静态图标注辅助函数
#
# 绘制网络后，添加标注、标题、图例和页脚。


# %%
def finalize_static_figure(
    ax: plt.Axes,
    G: nx.Graph,
    pos: dict[str, tuple[float, float]],
    sorted_suppliers: list[str],
) -> None:
    # 中文说明
    # 添加供应商标注、标题、图例和页脚。
    """Add the supplier callout, title, legend, and footer."""
    add_static_supplier_callout(ax, G, pos, sorted_suppliers)
    # 显示文字：多家公司共同提及的供应商及提及它们的公司
    # 显示文字：`{EXTRACTOR_NAME}` 从标普 100 成分公司的 10-K 文件节选中抽取关系，内环节点的大小取决于提及该供应商的公司数量
    add_message_title(
        ax,
        "Suppliers named by several companies, and who names them",
        subtitle=(
            f"{EXTRACTOR_NAME} extraction of S&P 100 10-K excerpts; inner ring sized "
            "by the number of companies naming the supplier"
        ),
    )
    ax.legend(handles=STATIC_LEGEND_HANDLES, loc="upper left", frameon=True)
    add_static_footer(ax)


# %% [markdown]
# <a id="static-figure-function"></a>
#
# ### 静态图绘制函数
#
# 使用预先计算的布局绘制网络，
# 然后添加标注和图例。


# %%
def create_static_figure(G: nx.Graph) -> plt.Figure:
    # 中文说明
    # 创建可直接用于出版的供应链网络图。
    """Create publication-ready supply chain network figure."""
    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
    _, companies, pos, sorted_suppliers = build_static_layout(G)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=COLORS["silver_muted"], width=0.8, alpha=0.6)
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=companies,
        ax=ax,
        node_color=COLORS["blue"],
        node_size=80,
        alpha=0.8,
    )
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=sorted_suppliers,
        ax=ax,
        node_color=COLORS["amber"],
        node_size=[100 + G.degree(n) * 20 for n in sorted_suppliers],
        alpha=0.9,
    )
    top_supplier_labels = {n: n for n in sorted_suppliers[:6]}
    nx.draw_networkx_labels(
        G, pos, labels=top_supplier_labels, ax=ax, font_size=7, font_weight="bold"
    )
    finalize_static_figure(ax, G, pos, sorted_suppliers)
    ax.axis("off")
    return fig


# %%
# 在笔记本内直接显示静态图。出版用的 PNG/PDF 文件
# (figure_23_3_supply_chain_network.*) 由本书仓库中的绘图脚本生成，
# 不在此处保存。笔记本只显示图形，不写入出版文件。
OUTPUT_ROOT = Path(os.getenv("ML4T_OUTPUT_DIR", get_chapter_dir(23) / "output"))
VIZ_DIR = OUTPUT_ROOT / "ch23" / "supply_chain_visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)

static_fig = create_static_figure(G)
top_shared_name, top_shared_companies = max(shared_suppliers.items(), key=lambda kv: len(kv[1]))
# 显示文字：这是一幅双环网络图。内环有 `{len(network_suppliers)}` 家被多家公司提及的供应商，最大的节点是 `{top_shared_name}`，共有 `{len(top_shared_companies)}` 家公司提及它。外环有 `{len(network_companies)}` 家公司，每家都提及了至少一家内环供应商，并通过连线与其提及的各家供应商相连。
show_with_alt(
    static_fig,
    f"A two-ring network diagram. The inner ring holds the {len(network_suppliers)} "
    f"suppliers named by more than one company, the largest being {top_shared_name} at "
    f"{len(top_shared_companies)} companies. The outer ring holds the "
    f"{len(network_companies)} companies that name at least one of them, each joined "
    "by a line to the suppliers it names.",
)

# %% [markdown]
# 在抽取得到的候选关系图中，内环节点越大，提及该供应商的公司就越多。
# 用图表示关系，可以直接查询这种共享邻居结构。
# 图中省略了所有仅由一家公司提及的供应商，而它们占供应商的绝大多数。
# 因此，图中显示的是哪些公司拥有共同供应商，
# 没有展示原图中最常见的关系。分析供应中断情景仍需要相关事件的证据，
# 以及能将风险敞口与投资组合表现联系起来的模型。

# %% [markdown]
# <a id="122-interactive-notebook-visualization"></a>
#
# ### 12.2 笔记本中的交互式可视化
#
# 通过悬停、缩放和拖动，可交互式探索 pyvis 网络图。将鼠标悬停在供应商节点上，
# 即可查看其风险等级（按依赖该供应商的公司数量分为高、中、低三级）。

# %%
from pyvis.network import Network

# %% [markdown]
# <a id="interactive-graph-builder"></a>
#
# ### 交互图构建函数
#
# 创建 pyvis 力导向图，通过各节点的悬浮提示
# 查看集中度风险等级和供应商详情。

# %% [markdown]
# <a id="interactive-node-labels"></a>
#
# ### 交互图节点标签
#
# 使用同一个风险分类函数，使供应商悬浮提示和 D3 导出结果
# 采用相同的高、中、低风险分级阈值。


# %% [markdown]
# 阈值按提及同一家供应商的公司数量设定。它们仅用于划分图中显示的等级，
# 并不构成经过校准的风险量表。这里没有估计供应中断概率，
# 用于分级的计数也只取决于申报文件中恰好提到了哪些供应商。

# %%
RISK_HIGH_COMPANIES = 10
RISK_MEDIUM_COMPANIES = 5


def supplier_risk_level(count: int) -> str:
    # 中文说明
    # 按提及供应商的公司数量将供应商分组，用于笔记本展示。
    """Bucket a supplier by how many companies name it, for notebook displays."""
    if count >= RISK_HIGH_COMPANIES:
        return "HIGH"
    if count >= RISK_MEDIUM_COMPANIES:
        return "MEDIUM"
    return "LOW"


# %% [markdown]
# <a id="interactive-graph-builder"></a>
#
# ### 交互图构建函数
#
# 创建 pyvis 网络图，配上供应商风险提示和简短的公司标签，
# 以便在笔记本中探索。

# %% [markdown]
# <a id="interactive-node-helper"></a>
#
# ### 交互图节点辅助函数
#
# 每次添加一个节点，使 pyvis 主构建函数只需协调各个步骤。


# %%
def add_interactive_node(net: Network, G: nx.Graph, node: str, data: dict[str, object]) -> None:
    # 中文说明
    # 添加一个供应商或公司节点，并设置其悬浮提示。
    """Add a supplier or company node with its tooltip."""
    if data.get("node_type") == "supplier":
        count = G.degree(node)
        title = (
            f"<b>{node}</b><br>Supplies {count} companies"
            f"<br><i>Concentration risk: {supplier_risk_level(count)}</i>"
        )
        net.add_node(node, label=node, color=COLORS["amber"], size=15 + count * 3, title=title)
        return
    neighbors = list(G.neighbors(node))
    supplier_list = ", ".join(neighbors[:5])
    title = f"<b>{node}</b><br>Key suppliers: {supplier_list}"
    net.add_node(node, label=node[:12], color=COLORS["blue"], size=20, title=title)


# %% [markdown]
# <a id="interactive-edge-helper"></a>
#
# ### 交互图边辅助函数
#
# 单独向 pyvis 图中添加边，使构建图的代码单元保持简短。


# %%
def add_interactive_edges(net: Network, G: nx.Graph) -> None:
    # 中文说明
    # 向 pyvis 图中添加表示供应关系的边。
    """Add the supply edges to the pyvis graph."""
    for u, v in G.edges():
        net.add_edge(u, v, color=COLORS["silver_muted"])


# %% [markdown]
# <a id="interactive-graph-builder"></a>
#
# ### 交互图构建函数
#
# 调用节点和边的辅助函数构建 pyvis 网络图，
# 然后按需保存 HTML 文件。


# %%
def create_interactive_graph(G: nx.Graph, output_path: Path | None = None) -> str | None:
    # 中文说明
    # 创建 pyvis 交互式可视化图。
    """Create interactive pyvis visualization."""
    # 在临时目录中构建网络，以免 pyvis 在仓库根目录下创建
    # lib/ 文件夹（某些版本会忽略 cdn_resources）。
    orig_cwd = os.getcwd()
    tmp_dir = tempfile.mkdtemp(prefix="pyvis_")
    try:
        os.chdir(tmp_dir)
        net = Network(
            height="600px",
            width="100%",
            bgcolor="#FAFAF9",
            font_color=COLORS["blue"],
            cdn_resources="remote",  # 使用 CDN，无需将 lib/ 打包到当前工作目录
        )
        net.force_atlas_2based()

        for node, data in G.nodes(data=True):
            add_interactive_node(net, G, node, data)
        add_interactive_edges(net, G)

        if output_path:
            html_path = output_path.with_suffix(".html")
            net.save_graph(str(html_path))
            # 显示文字：交互图已保存至 `{html_path.name}`
            print(f"Saved interactive graph to {html_path.name}")
            return str(html_path)
    finally:
        os.chdir(orig_cwd)

    return None


interactive_path = create_interactive_graph(G, VIZ_DIR / "supply_chain_interactive")

# %% [markdown]
# <a id="123-d3js-web-export"></a>
#
# ### 12.3 为网页导出 D3.js 数据
#
# 将图数据导出为 JSON，供本书网站上的
# D3.js 力导向图使用。

# %% [markdown]
# <a id="d3-json-exporter"></a>
#
# ### D3 JSON 导出函数
#
# 将 NetworkX 图转换为 D3.js 力模拟所需的 `{nodes, links, metadata}` 格式。
# 导出数据包含节点级风险等级标注。

# %% [markdown]
# <a id="d3-node-export"></a>
#
# ### 导出 D3 节点
#
# 为 D3 力导向布局构建具有稳定整数索引的节点表。


# %%
def build_d3_nodes(G: nx.Graph) -> tuple[list[dict[str, object]], dict[str, int]]:
    # 中文说明
    # 创建 D3 节点以及稳定的节点索引映射。
    """Create D3 nodes plus a stable node index map."""
    nodes = []
    node_index = {}
    for i, (node, data) in enumerate(G.nodes(data=True)):
        node_index[node] = i
        node_type = data.get("node_type", "unknown")
        degree = G.degree(node)
        nodes.append(
            {
                "id": node,
                "group": 1 if node_type == "supplier" else 2,
                "type": node_type,
                "degree": degree,
                # 公司节点的度数是它提及的供应商数量，供应商分级阈值不适用于这一计数。
                # 只有供应商才会被赋予风险等级。
                "risk_level": (
                    supplier_risk_level(degree).lower() if node_type == "supplier" else None
                ),
            }
        )
    return nodes, node_index


# %% [markdown]
# <a id="d3-link-export"></a>
#
# ### 导出 D3 连线
#
# 将 NetworkX 的边转换为 `{source, target, type}` 记录，
# 供网站绘图使用。


# %%
def build_d3_links(G: nx.Graph, node_index: dict[str, int]) -> list[dict[str, object]]:
    # 中文说明
    # 根据 NetworkX 的边创建 D3 连线。
    """Create D3 links from the NetworkX edges."""
    links = []
    for u, v, data in G.edges(data=True):
        if u in node_index and v in node_index:
            links.append(
                {
                    "source": node_index[u],
                    "target": node_index[v],
                    "type": data.get("edge_type", "supplies"),
                }
            )
    return links


# %% [markdown]
# <a id="d3-metadata-export"></a>
#
# ### 导出 D3 元数据
#
# 汇总图数据，以便网站展示各项计数和集中度统计。


# %%
def build_d3_metadata(
    nodes: list[dict[str, object]], links: list[dict[str, object]]
) -> dict[str, object]:
    # 中文说明
    # 为 D3 导出数据创建元数据。
    """Create metadata for the D3 export."""
    return {
        "total_companies": len([n for n in nodes if n["type"] == "company"]),
        "total_suppliers": len([n for n in nodes if n["type"] == "supplier"]),
        "total_relationships": len(links),
        "high_risk_threshold": RISK_HIGH_COMPANIES,
        "high_risk_suppliers": len(
            [n for n in nodes if n["type"] == "supplier" and n["risk_level"] == "high"]
        ),
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


# %% [markdown]
# <a id="d3-json-exporter"></a>
#
# ### D3 JSON 导出函数
#
# 组合节点、连线和元数据构建函数的输出，生成 JSON 文件，
# 供网站绘制力导向图。


# %%
def export_d3_json(G: nx.Graph, output_path: Path) -> dict:
    # 中文说明
    # 导出图数据，供 D3.js 可视化使用。
    """Export graph data for D3.js visualization."""
    nodes, node_index = build_d3_nodes(G)
    links = build_d3_links(G, node_index)
    d3_data = {"nodes": nodes, "links": links, "metadata": build_d3_metadata(nodes, links)}
    with open(output_path, "w") as f:
        json.dump(d3_data, f, indent=2)
    # 显示文字：D3 JSON 已保存至 `{output_path.name}`
    print(f"Saved D3 JSON to {output_path.name}")

    return d3_data


d3_data = export_d3_json(G, VIZ_DIR / "supply_chain_d3.json")
print(f"D3 export: {d3_data['metadata']}")

# %% [markdown]
# <a id="124-d3js-html-template"></a>
#
# ### 12.4 D3.js HTML 模板
#
# 供本书网站使用的独立 HTML 文件，内嵌 D3 可视化图。
# 模板包含 CSS 样式、力导向布局和拖动交互，
# 悬浮提示以颜色区分风险等级。图数据以内联 JSON 的形式嵌入。

# %%
D3_HTML_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Supply Chain Knowledge Graph - ML4T</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        body {
            font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            margin: 0;
            padding: 20px;
            background: #FAFAF9;
        }
        h1 {
            color: #0a1628;
            text-align: center;
            margin-bottom: 10px;
        }
        .subtitle {
            color: #1a2d4a;
            text-align: center;
            margin-bottom: 20px;
        }
"""

# %%
D3_HTML_HEAD += """
        #graph {
            width: 100%;
            height: 600px;
            border: 1px solid #e8e8e6;
            border-radius: 8px;
            background: white;
        }
        .tooltip {
            position: absolute;
            background: white;
            border: 1px solid #D4A84B;
            border-radius: 4px;
            padding: 10px;
            font-size: 12px;
            pointer-events: none;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
"""

# %%
D3_HTML_HEAD += """
        .legend {
            display: flex;
            justify-content: center;
            gap: 30px;
            margin-top: 15px;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .legend-circle {
            width: 16px;
            height: 16px;
            border-radius: 50%;
        }
        .stats {
            text-align: center;
            color: #1a2d4a;
            margin-top: 15px;
            font-size: 14px;
        }
    </style>
</head>
"""

# %%
D3_HTML_BODY = """
<body>
    <h1>Supply Chain Concentration Risk</h1>
    <p class="subtitle">Interactive Knowledge Graph from SEC 10-K Filings</p>
    <div id="graph"></div>
    <div class="legend">
        <div class="legend-item">
            <div class="legend-circle" style="background: #D4A84B;"></div>
            <span>Shared suppliers (node size = companies naming them)</span>
        </div>
        <div class="legend-item">
            <div class="legend-circle" style="background: #0a1628;"></div>
            <span>Companies</span>
        </div>
    </div>
    <div class="stats" id="stats"></div>
"""

# %%
D3_HTML_SETUP = """
    <script>
    const graphData = GRAPH_DATA_PLACEHOLDER;

    const width = document.getElementById('graph').clientWidth;
    const height = 600;

    const svg = d3.select('#graph')
        .append('svg')
        .attr('width', width)
        .attr('height', height);

    // Color scale
    const color = d3.scaleOrdinal()
        .domain([1, 2])
        .range(['#D4A84B', '#0a1628']);

    // Tooltip
    const tooltip = d3.select('body').append('div')
        .attr('class', 'tooltip')
        .style('opacity', 0);
"""

# %%
D3_HTML_FORCES = """
    // Force simulation
    const simulation = d3.forceSimulation(graphData.nodes)
        .force('link', d3.forceLink(graphData.links).id((d, i) => i).distance(80))
        .force('charge', d3.forceManyBody().strength(-200))
        .force('center', d3.forceCenter(width / 2, height / 2))
        .force('collision', d3.forceCollide().radius(d => d.group === 1 ? 10 + d.degree * 2 : 15));

    // Links
    const link = svg.append('g')
        .selectAll('line')
        .data(graphData.links)
        .join('line')
        .attr('stroke', '#e8e8e6')
        .attr('stroke-width', 1.5);
"""

# %%
D3_HTML_NODES = """
    // Nodes
    const node = svg.append('g')
        .selectAll('circle')
        .data(graphData.nodes)
        .join('circle')
        .attr('r', d => d.group === 1 ? 8 + d.degree * 2 : 10)
        .attr('fill', d => color(d.group))
        .attr('stroke', '#fff')
        .attr('stroke-width', 1.5)
        .call(drag(simulation))
        .on('mouseover', (event, d) => {
            tooltip.transition().duration(200).style('opacity', .9);
            const riskColor = d.risk_level === 'high' ? '#ef4444' : d.risk_level === 'medium' ? '#D4A84B' : '#10b981';
            tooltip.html(`<strong>${d.id}</strong><br/>
                Type: ${d.type}<br/>
                Connections: ${d.degree}<br/>
                ${d.type === 'supplier' ? `<span style="color:${riskColor}">Risk: ${d.risk_level.toUpperCase()}</span>` : ''}`)
                .style('left', (event.pageX + 10) + 'px')
                .style('top', (event.pageY - 10) + 'px');
        })
        .on('mouseout', () => {
            tooltip.transition().duration(500).style('opacity', 0);
        });
"""

# %%
D3_HTML_LABELS = """
    // Labels for high-degree suppliers
    const labels = svg.append('g')
        .selectAll('text')
        .data(graphData.nodes.filter(d => d.group === 1 && d.degree >= 5))
        .join('text')
        .text(d => d.id)
        .attr('font-size', 10)
        .attr('dx', 12)
        .attr('dy', 4)
        .attr('fill', '#1a2d4a');
"""

# %%
D3_HTML_DRAG = """
    simulation.on('tick', () => {
        link
            .attr('x1', d => d.source.x)
            .attr('y1', d => d.source.y)
            .attr('x2', d => d.target.x)
            .attr('y2', d => d.target.y);

        node
            .attr('cx', d => d.x = Math.max(20, Math.min(width - 20, d.x)))
            .attr('cy', d => d.y = Math.max(20, Math.min(height - 20, d.y)));

        labels
            .attr('x', d => d.x)
            .attr('y', d => d.y);
    });

    function drag(simulation) {
        return d3.drag()
            .on('start', (event, d) => {
                if (!event.active) simulation.alphaTarget(0.3).restart();
                d.fx = d.x;
                d.fy = d.y;
            })
            .on('drag', (event, d) => {
                d.fx = event.x;
                d.fy = event.y;
            })
            .on('end', (event, d) => {
                if (!event.active) simulation.alphaTarget(0);
                d.fx = null;
                d.fy = null;
            });
    }
"""

# %%
D3_HTML_FOOT = """
    // Stats
    document.getElementById('stats').innerHTML =
        `${graphData.metadata.total_companies} companies | ` +
        `${graphData.metadata.total_suppliers} shared suppliers | ` +
        `${graphData.metadata.total_relationships} supply relationships | ` +
        `<strong>${graphData.metadata.high_risk_suppliers} named by ${graphData.metadata.high_risk_threshold}+ companies</strong>`;
    </script>
</body>
</html>
"""

# %%
D3_HTML_TEMPLATE = "".join(
    [
        D3_HTML_HEAD,
        D3_HTML_BODY,
        D3_HTML_SETUP,
        D3_HTML_FORCES,
        D3_HTML_NODES,
        D3_HTML_LABELS,
        D3_HTML_DRAG,
        D3_HTML_FOOT,
    ]
)

# %%
# 创建内嵌数据的独立 HTML 文件
html_with_data = D3_HTML_TEMPLATE.replace("GRAPH_DATA_PLACEHOLDER", json.dumps(d3_data))
d3_html_path = VIZ_DIR / "supply_chain_d3.html"
with open(d3_html_path, "w") as f:
    f.write(html_with_data)
# 显示文字：D3 可视化 HTML 文件已保存至 `{d3_html_path.name}`
print(f"Saved D3 HTML visualization to {d3_html_path.name}")

# %% [markdown]
# <a id="13-execution-summary"></a>
#
# ## 13. 执行摘要

# %%
print("\n" + "=" * 60)
print("NOTEBOOK EXECUTION COMPLETE")
print("=" * 60)
# 显示文字：三元组来源：`{('cache' if not RERUN_EXTRACTION else 'live extraction')}`
print(f"Triple source: {'cache' if not RERUN_EXTRACTION else 'live extraction'}")
print(f"Extractor: {EXTRACTOR_NAME}")
# 显示文字：公司数：`{len(companies)}`（其中 `{len(filer_companies)}` 家为提交申报文件的标普 100 成分公司）
print(f"Companies: {len(companies)} ({len(filer_companies)} S&P 100 filers)")
# 显示文字：关系总数：`{len(unique_triples)}`
print(f"Total relationships: {len(unique_triples)}")
# 显示文字：被最多公司提及的供应商：`{top_shared_name}`（`{len(top_shared_companies)}` 家公司）
print(f"Most widely named supplier: {top_shared_name} ({len(top_shared_companies)} companies)")
print("\nVisualizations:")
# 显示文字：- 静态图：在笔记本内直接显示（出版用 PNG/PDF 由本书仓库的脚本生成）
print("  - Static: displayed inline (publication PNG/PDF generated book-side)")
print("  - Interactive: supply_chain_interactive.html")
print("  - D3 web: supply_chain_d3.html")
# 显示文字：已可与 Graph RAG 集成（03_graph_rag_qa.py）
print("\nReady for Graph RAG integration (03_graph_rag_qa.py)")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **用大语言模型构建知识图谱**：一个参数规模为 7B 的模型从预先备好的 10-K 语料中，
#    抽取了表示供应商、客户和竞争对手关系的候选三元组。缓存的来源已经核验，
#    但这里尚未验证所抽取关系边的精确率。
#
# 2. **实体解析依靠语料本身，而非名称查找表**：上面打印的别名映射表几乎没有改写任何名称，
#    因为抽取提示已经要求模型使用简称。真正起作用的是规范化键与语料中已有的申报公司名录。
#    也只有将二者结合起来，才能把被列为竞争对手的公司与提交 10-K 文件的同一家公司
#    归并到同一节点。这两种方法都依靠字符串规则。
#    如果模型给出的是子公司名称，而非注册申报主体的名称，
#    两种方法都无法将二者关联起来。
#
# 3. **批量加载将写图与关系抽取分开**：UNWIND 按关系类别分批写入。
#    本次运行分别报告两个阶段的执行情况，
#    不将单一图规模下的结果视为衡量扩展性的基准。
#
# 4. **共同供应商很少，其数量本身就是分析结果**：抽取出的供应商几乎都只由一家公司提及。
#    将供应商排序并保留前十二名会掩盖这一点，
#    因为第十二名只是从大量并列的供应商中任意选出的一家，它们各自都只有一家公司提及。
#    按提及供应商的公司数设定筛选阈值，
#    图中就能看出究竟有多少供应商由多家公司共用。
#
# 5. **一个名称，一个节点**：如果按角色标签而非实体合并节点，
#    一家既是供应商又是客户的公司就会对应三个同名节点，
#    在这些节点上算出的度数也都会有误。加载时通过断言检查，
#    确保 Neo4j 报告的节点数等于实体解析后的不同名称数。
#
# 6. **用图结构分析实体间的关系**：一旦显式表示了关系，就可以直接得到共同供应商节点的度数。
#    仅具备检索功能的索引需要额外的关系层，
#    才能完成同样的聚合查询。
#
# **后续内容**：参见 `03_graph_rag_qa`，了解如何用自然语言查询此知识图谱
# （采用文本转 Cypher 的 Graph RAG）。参见 `09_knowledge_graph_features`，
# 了解如何将图拓扑转换为表格形式的机器学习特征。

# %%
completion_record = {
    "source_filings": filings_df.height,
    "year_min": min(years),
    "year_max": max(years),
    "extractor": EXTRACTOR_NAME,
    "raw_triples": len(all_triples),
    "distinct_raw_names": len(raw_names),
    "candidate_edges": len(unique_triples),
    "supplier_edges": supplier_rels,
    "competitor_edges": competitor_rels,
    "customer_edges": customer_rels,
    "subject_companies": len(companies),
    "filer_companies": len(filer_companies),
    "entity_nodes": persisted_entities,
    "persisted_edges": persisted_count,
    "shared_suppliers": len(shared_suppliers),
    "top_supplier": top_shared_name,
    "top_supplier_degree": len(top_shared_companies),
    "graph_sha256": graph_sha256,
    "llm_loaded": LLM_MODEL is not None,
}
print("COMPLETION_RECORD=" + json.dumps(completion_record, sort_keys=True))
