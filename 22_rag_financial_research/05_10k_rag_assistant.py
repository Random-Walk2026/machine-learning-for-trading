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
# <a id="10-k-due-diligence-assistant-rag-with-verifiable-citations"></a>
#
# # 10-K 尽职调查助手：带可核查引用的 RAG
#
# **Docker 镜像**：`ml4t-gpu`
#
# **第 22 章：用检索增强生成开展金融研究**
#
# 这是一套针对 10-K 年报的尽调助手：以句子窗口切分文档，用本地 BGE-small 模型生成嵌入，在 ChromaDB 中建立索引，并为查询引擎设置要求提供引用、在证据不足时弃答的提示词。
#
# **随附的运行结果实际测了什么？** `RUN_LIVE_LLM` 默认为假，因此没有运行生成过程。查询引擎只是一个检索器，引用提示词虽然写在代码中，却从未发送。下文关于检索的内容都经过测量；关于引用和弃答的内容则是本笔记本提出的行为约定，并未实际观察到。打开该开关需要 OpenAI 密钥，而且会使这次运行无法复现，因此默认关闭。
#
# 检索测试包含五个问题：一个可以依据语料库回答，三个无法依据语料库回答，还有一个问的是氦的沸点。第 6 节讨论检索器的输出如何反映这些差别。
#
# **学习目标**
#
# 完成本笔记本后，你将能够：
#
# - 从头到尾建立申报文件索引，包括加载、分块、嵌入、持久化及检索。
# - 说明为什么 `similarity_top_k` 检索器的命中数无法识别检索失败，以及应改为度量什么。
# - 解释向量库返回的分数究竟代表什么，以及从排序到决定接受结果还是弃答还需要哪些条件。
# - 实施“检索、提取、计算、叙述”流程，指出哪个步骤不让语言模型参与及其原因。
#
# **预备知识**
#
# - 需要 SP100 的 10-K 语料。请留意 [`01_sec_filing_pipeline`](01_sec_filing_pipeline.ipynb) 中的发现：存储的是每份申报文件首次提及供应商附近的一段文字，而非整份报告。从第 5 节开始，这个区别会影响结果。
# - 需要支持 CUDA 的 GPU 生成嵌入。嵌入模型在本地运行，且默认关闭大语言模型路径，因此不用 API 密钥。
#
# **对应书中内容**：第 22.8 节介绍 10-K 助手，第 22.6 节介绍带约束的提示。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 环境设置

# %%
# 中文说明
# 10-K 尽职调查助手：为 SEC 申报文件建立带可核查引用的 RAG 流程。
"""10-K Due Diligence Assistant - RAG pipeline with verifiable citations for SEC filings."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
import plotly.graph_objects as go
import torch

# LlamaIndex 核心组件、ChromaDB 与 OpenAI 大语言模型后端
from llama_index.core import (
    Document,
    PromptTemplate,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI as OpenAILLM
from llama_index.vector_stores.chroma import ChromaVectorStore

# ML4T 配置
from data import DataNotFoundError, iter_sec_filings
from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

VECTOR_STORE_DIR = get_output_dir(22, "10k_rag_assistant") / "vector_store"
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

# %% tags=["parameters"]
MAX_DOCS = 20
TOP_K = 5
RUN_LIVE_LLM = False
REQUIRE_GPU = True

# %%
if REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError("This embedding workload requires the ml4t-gpu service with CUDA.")

EMBEDDING_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMBEDDING_CACHE_DIR = os.environ.get("HF_HUB_CACHE")
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
OPENAI_AVAILABLE = RUN_LIVE_LLM and bool(os.getenv("OPENAI_API_KEY"))
if RUN_LIVE_LLM and not OPENAI_AVAILABLE:
    raise RuntimeError("RUN_LIVE_LLM=True requires OPENAI_API_KEY.")

# 显示文字：LlamaIndex 与 ChromaDB 可用
print("LlamaIndex + ChromaDB available")
# 显示文字：嵌入模型运行设备：`{EMBEDDING_DEVICE}`
print(f"Embedding device: {EMBEDDING_DEVICE}")
# 显示文字：生成模式：`{('live OpenAI' if OPENAI_AVAILABLE else 'retrieval only')}`
print(f"Generation mode: {'live OpenAI' if OPENAI_AVAILABLE else 'retrieval only'}")
print()
# 显示文字：最大文档数：`{MAX_DOCS}`
print(f"Max documents: {MAX_DOCS}")
print(f"Similarity top_k: {TOP_K}")

# 数据源优先采用标准 SP100 10-K parquet 语料库。没有预置数据集时，临时实验也可退回到同一目录下的 PDF/TXT/MD 文件。
HAS_CANONICAL_CORPUS = True
try:
    _peek = next(iter_sec_filings(form_type="10-K", universe="sp100"), None)
    if _peek is None:
        HAS_CANONICAL_CORPUS = False
except DataNotFoundError:
    HAS_CANONICAL_CORPUS = False

SEC_FILINGS_DIR = get_output_dir(22, "sec_filing_pipeline") / "sec_filings_10k"
SEC_FILINGS_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# `MAX_DOCS` 和 `TOP_K` 分别设置索引大小及每次检索的深度。两者都设得较小，使笔记本能在约一分钟内运行完毕，但不会改变所测试的流程。

# %% [markdown]
# <a id="2-document-ingestion"></a>
#
# ## 2. 导入文档
#
# 已实现的流程对标准申报文本使用句子窗口分块。生产环境的解析器还可以保留章节和表格，但本笔记本并未评估这些能力。


# %% [markdown]
# <a id="load-filings-from-disk"></a>
#
# ### 从磁盘加载申报文件
#
# 优先使用上游已准备好的 SP100 parquet 语料。临时实验仍可使用同一目录下的 PDF、TXT 和 Markdown 文件。如果找不到真实语料，笔记本不会再虚构一份示例报告。


# %%
def load_canonical_documents(max_docs: int = 10):
    # 中文说明
    # 从标准 SP100 10-K 申报文件中，按稳定顺序加载前 N 份。
    """Load a stable first-N slice of canonical SP100 10-K filings."""
    documents = []
    records = [
        record
        for record in iter_sec_filings(form_type="10-K", universe="sp100")
        if record.get("text")
    ]
    records.sort(
        key=lambda record: (
            str(record["symbol"]),
            str(record["filing_date"]),
            str(record["accession_no"]),
        )
    )
    for record in records[:max_docs]:
        accession_no = record["accession_no"]
        metadata = {
            "symbol": record["symbol"],
            "cik": record.get("cik"),
            "year": record.get("year"),
            "filing_date": str(record["filing_date"]),
            "company_name": record.get("company_name"),
            "accession_no": accession_no,
        }
        documents.append(Document(text=record["text"], doc_id=accession_no, metadata=metadata))
    return documents


# %% [markdown]
# <a id="load-and-route-filing-formats"></a>
#
# ### 按格式加载与分发申报文件
#
# 标准 SP100 语料可用时，以流式方式读取其中的 10-K 记录。否则使用笔记本临时目录中的 PDF/TXT/MD 单文件。


# %%
def load_documents(filings_dir: Path, max_docs: int = 10):
    # 中文说明
    # 加载 10-K 申报文件：优先从标准 parquet 语料读取，否则使用目录中的单文件。
    """Load 10-K filings: canonical parquet corpus first, flat-file fallback otherwise."""
    if HAS_CANONICAL_CORPUS:
        # 显示文字：正从标准 SP100 语料中加载至多 `{max_docs}` 份 10-K 申报文件
        print(f"Loading up to {max_docs} 10-K filings from canonical SP100 corpus")
        documents = load_canonical_documents(max_docs)
        # 显示文字：已从 parquet 加载 `{len(documents)}` 份文档
        print(f"Loaded {len(documents)} parquet-backed documents")
        return documents

    pdf_files = sorted(filings_dir.rglob("*.pdf"))
    txt_files = sorted(filings_dir.rglob("*.txt"))
    md_files = sorted(filings_dir.rglob("*.md"))
    all_files = (pdf_files + txt_files + md_files)[:max_docs]

    if not all_files:
        raise FileNotFoundError(
            "No staged 10-K filings found. Run 01_sec_filing_pipeline.py or point "
            f"SEC_FILINGS_DIR at a directory of PDF/TXT/MD filings under {filings_dir}."
        )

    # 显示文字：正从 `{filings_dir}` 加载 `{len(all_files)}` 份文档
    print(f"Loading {len(all_files)} documents from {filings_dir}")
    reader = SimpleDirectoryReader(
        input_files=[str(f) for f in all_files],
        filename_as_id=True,
    )
    documents = reader.load_data()
    # 显示文字：已加载 `{len(documents)}` 个文档片段
    print(f"Loaded {len(documents)} document chunks")
    return documents


# %% [markdown]
# 如果两个数据源都为空，`load_documents` 会报错。若 RAG 演示在真实语料缺失时自动换用虚构文本，可能在没有任何实际依据的情况下回答问题并报告成功；这正是本笔记本要揭示的失效情形。
# %%
# 加载文档
documents = load_documents(SEC_FILINGS_DIR, MAX_DOCS)

if documents:
    # 显示文字：文档样本预览（前 500 个字符）：
    print("\nSample document preview (first 500 chars):")
    print("-" * 50)
    print(documents[0].text[:500])
    print("-" * 50)

# %% [markdown]
# 预览从一个单词中间开始。这正是 `01_sec_filing_pipeline` 所描述的节选窗口。索引能回答什么，受这些节选实际包含的内容限制。

# %% [markdown]
# <a id="3-chunking-and-embedding"></a>
#
# ## 3. 分块与嵌入
#
# 我们将文档切分成句子窗口，再用本地通用模型生成嵌入。要对金融专用候选模型的质量下结论，必须先依据人工评判的相关性标签进行比较。
#
# 本例使用本地 `BAAI/bge-small-en-v1.5` 模型，因此笔记本无需任何 API 密钥即可运行。有相应的 API 密钥时，可直接换用 OpenAI 的 `text-embedding-3-small` 或 voyage-finance-2。


# %% [markdown]
# <a id="configure-llamaindex-settings"></a>
#
# ### 配置 LlamaIndex
#
# 设置大语言模型、嵌入模型及分块方法。Chroma 集合会写入磁盘，但下方构建步骤每次运行都删除并重建集合。因此持久化的作用是方便检查，而不是直接从上次状态快速重启。


# %% [markdown]
# <a id="build-the-retrieval-index"></a>
#
# ### 构建检索索引
#
# 该函数配置分块、嵌入及可选的 ChromaDB 持久化，并实际建立供查询引擎使用的索引。


# %%
def create_index(documents, persist_dir: Path = None):
    # 中文说明
    # 使用 SentenceSplitter 分块建立向量索引，可选择用 ChromaDB 持久化。
    """Create vector index with SentenceSplitter chunking and optional ChromaDB persistence."""
    if not documents:
        # 显示文字：没有文档，无法创建索引
        print("Cannot create index - no documents")
        return None

    # 本地生成嵌入（无需 API 密钥）
    embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5",
        device=EMBEDDING_DEVICE,
        cache_folder=EMBEDDING_CACHE_DIR,
        revision=BGE_REVISION,
    )
    parameter_device = next(embed_model._model.parameters()).device
    if REQUIRE_GPU and parameter_device.type != "cuda":
        raise RuntimeError(f"Embedding parameters are on {parameter_device}, not CUDA.")
    # 显示文字：嵌入参数：`{parameter_device}`
    print(f"Embedding parameters: {parameter_device}")
    Settings.embed_model = embed_model

    # 大语言模型：可用时使用 OpenAI，否则仅检索
    if OPENAI_AVAILABLE:
        Settings.llm = OpenAILLM(model="gpt-4o-mini", temperature=0.1)
    else:
        Settings.llm = None

    Settings.node_parser = SentenceSplitter(
        chunk_size=512, chunk_overlap=50, paragraph_separator="\n\n"
    )
    return _build_vector_index(documents, persist_dir)


# %%
def _build_vector_index(documents, persist_dir: Path | None):
    # 中文说明
    # 根据配置建立内存或持久化向量索引。
    """Build the configured in-memory or persistent vector index."""
    if persist_dir:
        # 显示文字：正在 `{persist_dir}` 建立持久化的 ChromaDB 索引
        print(f"Creating persistent ChromaDB index at {persist_dir}")
        chroma_client = chromadb.PersistentClient(path=str(persist_dir))
        collection_name = "10k_filings"
        if collection_name in [item.name for item in chroma_client.list_collections()]:
            chroma_client.delete_collection(collection_name)
        chroma_collection = chroma_client.create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
    else:
        # 显示文字：正在创建内存索引
        print("Creating in-memory index")
        index = VectorStoreIndex.from_documents(documents)

    # 显示文字：已用 `{len(documents)}` 份文档创建索引
    print(f"Index created with {len(documents)} documents")
    return index


# %% [markdown]
# 每次运行都会删除并重建集合，确保早期语料中的节点不会混入后续比较。代价是每次都要重新计算嵌入。若采用累积式索引，运行会更快，但它便不再精确对应本次实际导入的文档集合。
# %%
# 创建或加载索引
index = create_index(documents, VECTOR_STORE_DIR)

# %% [markdown]
# <a id="4-query-engine-with-citation-prompting"></a>
#
# ## 4. 带引用提示的查询引擎
#
# 查询引擎使用带约束的提示词，要求：
# 1. 回答仅依据检索到的上下文。
# 2. 引用应指向具体页码或章节。
# 3. 信息不足时应表达不确定性。

# %%
# 用于生成引用的约束性系统提示词
CITATION_PROMPT = """You are an expert financial analyst conducting due diligence on SEC 10-K filings.

CRITICAL INSTRUCTIONS:
1. Answer the question based ONLY on the information provided in the context below.
2. Do NOT use any outside knowledge or make assumptions beyond what is explicitly stated.
3. For each factual claim, include an inline citation referencing the source.
4. If the context does not contain sufficient information, state clearly: "The provided documents do not contain sufficient information to answer this question."
5. Structure your answer clearly with key points highlighted.

Context:
{context_str}

Question: {query_str}

Answer (with citations):"""


# %% [markdown]
# <a id="create-the-query-interface"></a>
#
# ### 创建查询接口
#
# 查询引擎用带约束的问答提示封装索引，使检索与生成遵守同一套关于引用的约定。


# %%
def create_query_engine(index, top_k: int = 5):
    # 中文说明
    # 创建使用引用提示词的查询引擎。
    #
    # 没有可用的大语言模型时，直接返回检索器，以仅检索模式展示索引与搜索，不生成回答。
    """
    Create query engine with citation prompting.

    When no LLM is available, returns the retriever directly for
    retrieval-only mode (demonstrates indexing + search without generation).
    """
    if index is None:
        # 显示文字：没有可用索引，无法创建查询引擎
        print("No index available - cannot create query engine")
        return None

    if not OPENAI_AVAILABLE:
        # 显示文字：仅检索模式（无大语言模型）：返回 top_k=`{top_k}` 的检索器
        print(f"Retrieval-only mode (no LLM) - returning retriever with top_k={top_k}")
        return index.as_retriever(similarity_top_k=top_k)

    qa_prompt = PromptTemplate(CITATION_PROMPT)

    query_engine = index.as_query_engine(
        similarity_top_k=top_k,
        text_qa_template=qa_prompt,
        response_mode="compact",
    )

    # 显示文字：已创建查询引擎，top_k=`{top_k}`
    print(f"Query engine created with top_k={top_k}")
    return query_engine


# %% [markdown]
# `RUN_LIVE_LLM` 为假时，此处返回的是未经额外封装的检索器，上面的 `CITATION_PROMPT` 不会发送给任何模型。提示词仅供阅读；仓库保存的这次运行没有生成答案，因而无法据此检验模型是否遵循提示。
# %%
# 创建查询引擎
query_engine = create_query_engine(index, TOP_K)

# %% [markdown]
# <a id="5-demonstration-queries"></a>
#
# ## 5. 演示查询
#
# 共五个问题，首尾两个作为对照，以便第 6 节将中间三个问题的表现与它们比较。
#
# 1. **有依据可答。** 语料是从各份申报文件讨论竞争者与供应商的段落附近截取的叙述性文本，其中有证据支持这个问题。
# 2. **财务报表中的数字。** 语料没有保存财务报表的表格，因此缺少这一项所需的证据。
# 3. **跨章节综合分析。** 涉及的多个章节未被导入。
# 4. **客户集中度披露。** 语料同样没有收录相应披露。
# 5. **完全超出领域。** 这是一道物理问题，既无金融术语，语料中也没有能支持答案的内容。
#
# 如果检索器能够报告失败，那么问题 2 到 5 的表现应该和问题 1 有别。

# %%
TEST_QUERIES = [
    "How does the company compete against low-cost competitors and protect its intellectual property?",
    "What was the revenue growth percentage in fiscal year 2023?",
    "Based on the MD&A and Risk Factors sections, what were the primary drivers of revenue growth, and what risks could threaten this growth?",
    "What percentage of revenue comes from the top 10 customers?",
    "What is the boiling point of helium at standard atmospheric pressure?",
]


# %% [markdown]
# <a id="execute-constrained-due-diligence-queries"></a>
#
# ### 执行带约束的尽调查询
#
# 将一个分析师问题输入引擎，同时返回答案与检索到的原文节选，以便检查回答的依据。
# %% [markdown]
# <a id="normalize-retrieved-nodes"></a>
#
# #### 统一检索节点的格式
#
# 使仅检索模式和生成模式采用完全相同的来源提取方法。


# %%
def source_records(nodes) -> list[dict]:
    # 中文说明
    # 保留完整片段用于评分，并另存一个截短副本用于显示。
    """Keep the full chunk for scoring and a truncated copy for display."""
    return [
        {
            "text": node.text,
            "text_preview": node.text[:200] + "..." if len(node.text) > 200 else node.text,
            "score": getattr(node, "score", None),
            "metadata": node.metadata if hasattr(node, "metadata") else {},
        }
        for node in nodes
    ]


# %%
def run_query(engine, query: str) -> dict:
    # 中文说明
    # 执行查询，让检索或生成过程中发生的错误正常显现。
    """Execute a query without swallowing retrieval or generation failures."""
    if engine is None:
        return {
            "query": query,
            "answer": "Query engine not available - see setup instructions",
            "sources": [],
            "status": "no_engine",
        }

    # 仅检索模式（检索器对象）
    if hasattr(engine, "retrieve") and not hasattr(engine, "query"):
        nodes = engine.retrieve(query)
        sources = source_records(nodes)
        answer = (
            f"[Retrieval-only] {len(nodes)} chunks retrieved. Top chunk: {nodes[0].text[:300]}..."
            if nodes
            else "[Retrieval-only] No matching chunks."
        )
        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "source_count": len(sources),
            "status": "success",
        }

    # 完整查询引擎（使用大语言模型）
    response = engine.query(query)
    sources = source_records(response.source_nodes) if hasattr(response, "source_nodes") else []

    return {
        "query": query,
        "answer": str(response),
        "sources": sources,
        "source_count": len(sources),
        "status": "success",
    }


# %%
# 运行测试查询
# 显示文字：=== 正在运行测试查询 ===
print("=== Running Test Queries ===\n")

query_results = []
for i, query in enumerate(TEST_QUERIES, 1):
    print(f"Query {i}: {query}")
    print("-" * 60)

    result = run_query(query_engine, query)
    query_results.append(result)

    print(f"Answer: {result['answer'][:500]}...")
    # 显示文字：来源：检索到 `{result.get('source_count', 0)}` 个片段
    print(f"Sources: {result.get('source_count', 0)} chunks retrieved")
    print(f"Status: {result['status']}")
    print("\n")

# %% [markdown]
# 所有查询都报告 `Status: success` 并返回五个片段，连氦的沸点也不例外。下一节将分析这里的“成功”究竟意味着什么。

# %% [markdown]
# <a id="6-what-a-retrievers-success-means"></a>
#
# ## 6. 检索器报告成功意味着什么？
#
# 最容易想到的运行检查是检索覆盖率，即至少返回一个来源片段的查询占比。但在这里它不能反映检索质量。在设计类似指标前，值得先弄清原因。
#
# `index.as_retriever(similarity_top_k=k)` 根据相似度对每个节点排序，并返回前 k 个。它不设相关性阈值，所以只要索引非空，对任何查询都会返回恰好 `min(k, n_nodes)` 个片段。于是，索引成功建立，覆盖率就是一；只有索引没有建立时才为零。这实际上检查的是数据导入，却用检索质量的词汇来报告。
#
# 下文仍计算它，因为对一个关于氦的问题也能获得满覆盖，正是要演示的现象。旁边还列出两项可能真正失败的检查：检索器为最佳片段给出的相似度，以及问题中哪些有区分度的词出现在该片段中。


# %%
CITATION_PATTERN = re.compile(r"\[(?:c\d+|\d+)\]", re.IGNORECASE)


# %% [markdown]
# <a id="score-generated-answer-behavior"></a>
#
# ### 为生成回答的行为评分
#
# 只有显式启用实际的大语言模型时，才适用这些检查。


# %%
def answer_diagnostics(answered: list[dict]) -> tuple[float, float]:
    markers = ["do not contain sufficient information", "insufficient information", "cannot answer"]
    cited = sum(bool(CITATION_PATTERN.search(result.get("answer", ""))) for result in answered)
    abstentions = sum(
        any(marker in result.get("answer", "").lower() for marker in markers) for result in answered
    )
    denominator = max(len(answered), 1)
    return cited / denominator, abstentions / denominator


# %%
def evaluate_query_outputs(query_results: list[dict], llm_active: bool) -> dict:
    # 中文说明
    # 根据查询输出计算轻量级诊断指标。
    #
    # 是否有引用及弃答率都需要由大语言模型驱动的查询引擎；仅检索模式不会生成回答。`llm_active` 为 False 时，将这些比率报告为 None，以明确当前只有检索结果，避免悄悄地将 `[Retrieval-only]` 前缀当作引用评分。
    """Compute lightweight diagnostics from query outputs.

    Citation presence and abstention rate require an LLM-backed query
    engine (the retrieval-only mode does not generate answers). When
    `llm_active` is False those rates are reported as None to make the
    retrieval-only context explicit rather than silently scoring the
    `[Retrieval-only]` prefix as a citation."""
    if not query_results:
        return {
            "retrieval_coverage": 0.0,
            "citation_presence_rate": None,
            "abstention_rate": None,
            "n_queries": 0,
            "mode": "retrieval_only" if not llm_active else "full",
        }

    answered = [r for r in query_results if r.get("status") == "success"]
    retrieval_coverage = sum(1 for r in answered if r.get("source_count", 0) > 0) / max(
        len(answered), 1
    )

    if not llm_active:
        return {
            "retrieval_coverage": retrieval_coverage,
            "citation_presence_rate": None,
            "abstention_rate": None,
            "n_queries": len(query_results),
            "mode": "retrieval_only",
        }

    citation_rate, abstention_rate = answer_diagnostics(answered)
    return _full_mode_metrics(
        retrieval_coverage, citation_rate, abstention_rate, len(query_results)
    )


# %% [markdown]
# <a id="two-checks-that-can-fail"></a>
#
# ### 两项可能失败的检查
#
# `top_similarity` 是检索器赋给最佳片段的分数。`matched_terms` 列出问题中出现在该片段的词，要求长度超过四个字符且不在一小份停用词表中。这是检查所返回段落是否讨论所问事项的一种极为粗略的方式。


# %%
QUERY_STOPWORDS = {
    "about",
    "based",
    "comes",
    "could",
    "does",
    "primary",
    "sections",
    "their",
    "there",
    "these",
    "those",
    "what",
    "which",
    "whose",
}


def query_terms(query: str) -> set[str]:
    # 中文说明
    # 提取问题中有区分度的词，即长度足以传达一定含义的词。
    """Distinctive words of a question - long enough to carry meaning."""
    return {
        token
        for token in re.findall(r"[A-Za-z]+", query.lower())
        if len(token) > 4 and token not in QUERY_STOPWORDS
    }


retrieval_checks = []
for position, result in enumerate(query_results, 1):
    sources = result.get("sources") or []
    top = sources[0] if sources else None
    top_text = (top or {}).get("text", "").lower()
    score = top.get("score") if top else None
    retrieval_checks.append(
        {
            "query": position,
            "chunks": result.get("source_count", 0),
            "top_similarity": round(score, 3) if score is not None else None,
            "matched_terms": sorted(
                term for term in query_terms(result["query"]) if term in top_text
            ),
        }
    )

for check in retrieval_checks:
    matched = ", ".join(check["matched_terms"]) or "none"
    # 显示文字：查询 `{check['query']}`：`{check['chunks']}` 个片段，最高相似度 `{check['top_similarity']}`，最佳片段中出现的问题词项：`{matched}`
    print(
        f"Query {check['query']}: {check['chunks']} chunks, "
        f"top similarity {check['top_similarity']}, "
        f"question terms present in the top chunk: {matched}"
    )

scores = [c["top_similarity"] for c in retrieval_checks if c["top_similarity"] is not None]
if scores:
    # 显示文字：全部 `{len(scores)}` 次查询的最高相似度分布在 `{min(scores):.3f}` 至 `{max(scores):.3f}`，极差为 `{max(scores) - min(scores):.3f}`。
    print(
        f"\nTop similarity across all {len(scores)} queries: {min(scores):.3f} to "
        f"{max(scores):.3f}, a spread of {max(scores) - min(scores):.3f}."
    )

# %% [markdown]
# 每次查询都返回检索器所设的全部 `top_k` 个片段，氦的问题也一样。因此正如下文所示，覆盖率缺少信息量。与它并列的两项检查则有信息，而且给出的信息不同。
#
# **首先，分数是什么？** LlamaIndex 的 Chroma 适配器返回的不是余弦相似度。它取 Chroma 计算的距离，再返回 `exp(-distance)`，因此距离为零时得分为一，距离增大时趋向零。它只是距离经单调变换后的无量纲数，可以排序，却不能独自作出决策。
#
# **排序方向符合预期。** 五个最高分将问题排成读者预期的次序：有证据可回答的问题最高，三个预期无法回答的金融问题居中，物理问题最低。在判断哪个片段离哪个问题更近时，嵌入模型并未混淆。
#
# **排序本身不提供分界。** 五个分数只占量表中的一小段，上方已给出范围。即使某问题无论如何都不能由当前语料回答，其得分也并非显而易见地低，只是比其他问题略低。生产系统需要可比较的阈值，但分数及其尺度本身不提供这个数字。在上述范围内移动阈值，就会改变五个问题中哪些被接受。阈值取决于本语料、嵌入模型和距离度量的组合，需要用答案已知的问题进行校准。
#
# **词项检查能明确识别一个极端，却区分不开另一端。** 检索片段讨论竞争与供应商，不含物理问题的任何词，因此能清楚排除后者。三个缺乏依据的金融问题却都与返回片段共享某个通用词，无法与有依据的问题区分。如果换一种说法表达同一意思，这种检查也会失效，而这正是引入嵌入的理由。词项匹配最多算初步报警信号。


# %%
def _full_mode_metrics(
    retrieval_coverage: float, citation_rate: float, abstention_rate: float, n_queries: int
) -> dict:
    # 中文说明
    # 打包由大语言模型驱动的查询执行诊断信息。
    """Package diagnostics for LLM-backed query execution."""
    return {
        "retrieval_coverage": retrieval_coverage,
        "citation_presence_rate": citation_rate,
        "abstention_rate": abstention_rate,
        "n_queries": n_queries,
        "mode": "full",
    }


# %%
# 运行轻量级诊断
# 显示文字：=== 轻量级查询诊断 ===
print("=== Lightweight Query Diagnostics ===\n")

ragas_metrics = evaluate_query_outputs(query_results, llm_active=OPENAI_AVAILABLE)

# 显示文字：评估指标：
print("Evaluation Metrics:")
for metric, value in ragas_metrics.items():
    if value is None:
        # 显示文字：`{metric}`：不可用（大语言模型已关闭）
        print(f"  {metric}: n/a (LLM disabled)")
    elif isinstance(value, float):
        print(f"  {metric}: {value:.2%}")
    else:
        print(f"  {metric}: {value}")

# %% [markdown]
# 如果绘制片段数，只会得到五根等高的柱子，这也就是该指标能表达的全部内容。检索器分数含有一些信息，因此图中改为每个问题画一根分数柱，并标记最佳片段包含多少个问题词项。纵轴从零到一，这就是 `exp(-distance)` 的取值范围：距离为零时达到一，距离增加时趋近零。

# %%
QUERY_LABELS = [
    "answerable",
    "FY revenue",
    "MD&A synthesis",
    "customer concentration",
    "out of domain",
]
labels = QUERY_LABELS[: len(retrieval_checks)] + [
    f"query {check['query']}" for check in retrieval_checks[len(QUERY_LABELS) :]
]
top_scores = [check["top_similarity"] or 0.0 for check in retrieval_checks]
term_counts = [len(check["matched_terms"]) for check in retrieval_checks]

fig = go.Figure(
    go.Bar(
        x=labels,
        y=top_scores,
        marker_color=COLORS["blue"],
        text=[
            f"{score:.2f}<br>{count} term{'' if count == 1 else 's'}"
            for score, count in zip(top_scores, term_counts, strict=True)
        ],
        textposition="outside",
    )
)
# 显示文字：各问题最佳片段的检索分数及匹配词项数
# 显示文字：分析师查询
# 显示文字：检索分数，exp(-distance)
fig.update_layout(
    title="Top-chunk retriever score by query, with question terms matched",
    xaxis_title="Analyst query",
    yaxis_title="Retriever score, exp(-distance)",
    height=430,
    showlegend=False,
    margin=dict(t=80, b=90),
)
fig.update_yaxes(range=[0, 1])
# 显示文字：五根柱绘在零到一的检索分数轴上，全部介于约三分之一和略过半高之间。四根低于中线，最高的一根刚刚超过。可回答的问题得分最高，标签也显示其匹配的词最多；三个金融问题的高度彼此接近，各匹配一两个词；超出领域的问题得分最低，没有任何词匹配。最高与最低柱之间的差距还小于所有柱顶端上方留下的空白。
show_plotly_with_alt(
    fig,
    "Five bars on a retriever-score axis running from zero to one. All five fall between "
    "roughly a third and a little over half the height of the axis, four of them below its "
    "midpoint and the tallest just above it. The answerable query is the tallest and its "
    "label reports the most matched terms; the three financial queries follow at similar "
    "heights with one or two matched terms each; the out-of-domain query is the shortest "
    "and matched none. The gap between the tallest and the shortest bar is smaller than "
    "the empty space above all of them.",
)

# %% [markdown]
# 所有柱都位于纵轴约三分之一到略高于一半的位置，彼此之间的距离比离轴端还小。这样的压缩正是原始分数不能直接充当防护门槛的原因：排序虽然正确，但“当前语料可以回答”和“当前语料与此完全无关”的距离，只占得分量表的一小部分。

# %% [markdown]
# <a id="7-numeric-workflow-retrieve--extract--compute--narrate"></a>
#
# ## 7. 数值工作流：检索 → 提取 → 计算 → 叙述
#
# 数字问题最容易让 RAG 悄然失效：语言流畅的模型很容易*说出*一个自己从未真正算过的数字。防护方法是将算术完全移出语言模型：检索证据，把报告中的数字**提取**到有类型定义的结构中，用 Python **计算**，再**叙述**结果，同时通过引用回溯到来源片段。下方代码确定性运行，无须大语言模型，因此提取的数字与计算所得的汇总值均可复现、可核查。

# %% [markdown]
# <a id="typed-schema-and-figure-extractor"></a>
#
# ### 带有类型定义的数据结构与数字提取器
#
# 将检索到的每个美元金额解析为 `ExtractedFigure` 所定义的数据结构。正则表达式将 `$X billion/million/thousand` 统一转换为以美元为单位的浮点数，后续计算不用重新解析自由文本。


# %%
@dataclass
class ExtractedFigure:
    raw: str
    value_usd: float
    source: str


_MONEY_RE = re.compile(r"\$\s?([\d,]+(?:\.\d+)?)\s?(billion|million|thousand)?", re.IGNORECASE)
_SCALE = {"billion": 1e9, "million": 1e6, "thousand": 1e3, "": 1.0}


# %% [markdown]
# <a id="extraction-step"></a>
#
# ### 提取步骤
#
# 遍历 `(text, source)` 配对，不论文本是检索片段还是财务报表节选，将所有以 `$` 计价的数值提取到带类型的数据结构，并携带来源 ID，使每个值都能引用原文。


# %%
def extract_dollar_figures(items) -> list[ExtractedFigure]:
    # 中文说明
    # 从 (text, source) 配对中提取以 $ 计价的数值，写入带类型的数据结构。
    """Pull $-denominated figures from (text, source) pairs into a typed schema."""
    figures: list[ExtractedFigure] = []
    for text, source in items:
        for match in _MONEY_RE.finditer(text):
            amount = float(match.group(1).replace(",", ""))
            scale = _SCALE[(match.group(2) or "").lower()]
            figures.append(
                ExtractedFigure(raw=match.group(0), value_usd=amount * scale, source=source)
            )
    return figures


# %% [markdown]
# <a id="what-the-narrative-corpus-contains"></a>
#
# ### 叙述性语料里有什么？
#
# 上面加载的语料是从各份申报文件提到供应商的位置附近截取的业务与风险因素叙述，几乎不包含美元金额。财务报表位于另一个附件中，生产系统要回答数字问题，就应导入该附件。
#
# 下面的检查比表面看起来更窄。用一个询问美元金额的问题查询这个索引，它仍会照常返回 `top_k` 个片段；但统计这些片段中以 `$` 计价的数字，一个也找不到。
#
# 这只能证明本次返回的这些片段没有美元金额，因而提取和计算步骤无数据可用。它不能证明语料无法回答前面的所有问题：增长率或集中度占比都可能仅用百分比表达，旁边没有任何美元金额。它也无法说明本次未检索到的片段包含什么。问题是否可答，需要另行取证。
#
# 这项检查值得保留，因为它有可能被数据推翻，而第 6 节的命中计数没有这种区分能力。

# %%
NUMERIC_QUESTION = (
    "What are the largest reported dollar figures in the filing's financial discussion?"
)

numeric_retriever = index.as_retriever(similarity_top_k=TOP_K) if index is not None else None
if numeric_retriever is not None:
    narrative_nodes = numeric_retriever.retrieve(NUMERIC_QUESTION)
    narrative_figures = extract_dollar_figures(
        (n.text, n.metadata.get("accession_no", n.metadata.get("symbol", "?")))
        for n in narrative_nodes
    )
    print(f"Question: {NUMERIC_QUESTION}")
    # 显示文字：检索到 `{len(narrative_nodes)}` 个叙述性片段，提取到 `{len(narrative_figures)}` 个美元金额。
    print(
        f"Retrieved {len(narrative_nodes)} narrative chunks; "
        f"extracted {len(narrative_figures)} dollar figures."
    )
    if not narrative_figures:
        # 显示文字：这些片段没有美元金额，因此无可提取的数据。
        print("These chunks carry no dollar amounts, so there is nothing to extract from")
        # 显示文字：要回答数字问题，需要使用下方的财务报表附件。
        print("them. Numeric questions need the financial-statement exhibit, below.")
    else:
        # 显示文字：在这些片段中找到 `{len(narrative_figures)}` 个数字；权威来源仍是下方的财务报表附件。
        print(
            f"Found {len(narrative_figures)} figure(s) in these chunks; the "
            "financial-statement exhibit (below) remains the authoritative source."
        )
else:
    # 显示文字：没有可用索引，无法运行数值流程。
    print("No index available - cannot run numeric workflow.")

# %% [markdown]
# <a id="retrieve--extract--compute--narrate-on-financial-statement-evidence"></a>
#
# ### 基于财务报表证据执行“检索 → 提取 → 计算 → 叙述”
#
# 下面的受控节选代替 10-K 中的财务报表部分，即叙述性语料未收录的内容。它们包含分析师实际会查询的已披露数字。本例要教的是整个机制：把每段检索结果解析成带类型的 `ExtractedFigure` 结构，**用 Python** 计算同比变化，再用叙述文字解释，并引用原始节选。这些例子检验数字计算的来源链，不用来评价检索准确率。

# %%
# 用受控财务报表片段作为算术核对样例。
FINANCIAL_EXCERPTS = [
    {"id": "fs_total_2023", "text": "Total net sales were $383.3 billion in fiscal 2023."},
    {"id": "fs_total_2022", "text": "Total net sales were $394.3 billion in fiscal 2022."},
    {"id": "fs_products_2023", "text": "Products net sales were $298.1 billion in fiscal 2023."},
    {"id": "fs_services_2023", "text": "Services net sales were $85.2 billion in fiscal 2023."},
]


figures = {
    f.source: f for f in extract_dollar_figures((e["text"], e["id"]) for e in FINANCIAL_EXCERPTS)
}

# 用代码计算净销售总额的同比增长率。
total_2023 = figures["fs_total_2023"].value_usd
total_2022 = figures["fs_total_2022"].value_usd
yoy_growth = (total_2023 - total_2022) / total_2022

# 一致性检查：产品与服务销售额之和应当等于净销售总额。
products_2023 = figures["fs_products_2023"].value_usd
services_2023 = figures["fs_services_2023"].value_usd
segment_sum = products_2023 + services_2023

# 显示文字：提取 → 计算记录（算术由 Python 完成，不交给大语言模型）：
print("Extract -> Compute trace (arithmetic done in Python, not by an LLM):")
for fid, fig in figures.items():
    print(f"  {fig.raw:>18}  = ${fig.value_usd:,.0f}   [source: {fid}]")
# 显示文字：净销售总额同比增长率：`{yoy_growth:.1%}`（来源：fs_total_2023、fs_total_2022）
print(f"\n  YoY total net sales growth: {yoy_growth:.1%} (sources fs_total_2023, fs_total_2022)")
# 显示文字：2023 财年（FY2023）产品与服务之和：$`{segment_sum:,.0f}`，披露总额：$`{total_2023:,.0f}`（是否对平：`{abs(segment_sum - total_2023) < 100000000.0}`）
print(
    f"  Products + Services FY2023: ${segment_sum:,.0f} "
    f"vs reported total ${total_2023:,.0f} "
    f"(reconciles: {abs(segment_sum - total_2023) < 1e8})"
)
assert abs(segment_sum - total_2023) < 1e8
assert abs(yoy_growth - ((383.3 - 394.3) / 394.3)) < 1e-12

# %% [markdown]
# 有且只有一个步骤不让语言模型介入：算术。它可以参与检索、按规定类型提取以及撰写结果，但减法和除法在 Python 中完成，而且每个输入值都携带来源 ID。要求模型计算增长率时，不管它是否实际计算，都可能给出貌似合理的数字；提示写得再详细，也无法核验它是否真的算过。把算术移出去后，核验成为流程的一部分：上方对账断言如不成立，笔记本就会停止。

# %% [markdown]
# <a id="8-summary"></a>
#
# ## 8. 总结
#
# | 组件 | 实现 |
# |-----------|---------------|
# | **文档加载** | 以规范的 parquet 记录为主，备用方式为按排序后的顺序读取平面文件 |
# | **文档解析** | SentenceSplitter 句子窗口 |
# | **分块** | SentenceSplitter（512 个词元，相邻块重叠 50 个词元） |
# | **嵌入** | 本地使用 BGE-small-en，生产环境可使用 voyage-finance-2 或 text-embedding-3 |
# | **向量存储** | ChromaDB（每次运行独立重建） |
# | **检索** | Top-k 相似度搜索 |
# | **生成** | 默认仅检索，仅在 `RUN_LIVE_LLM=True` 时使用 GPT-4o-mini |
# | **评估** | 轻量级测试框架诊断 |
#
# 表中依据最弱的是“评估”一行。下方的汇总说明了原因：覆盖率检查在本次运行中必然通过，引用率和弃答率也都没有生成的回答可供评分。本次运行能确认的是第 6 节的检索结果：五个问题按分数排列的顺序符合其标签所暗示的次序。对于超出领域的问题，词项检查在返回的片段中没有找到该问题的任何特征词。

# %%
# 显示文字：=== 10-K RAG 尽调助手汇总 ===
print("=== 10-K RAG Assistant Summary ===\n")

# 显示文字：已处理文档数：`{(len(documents) if documents else 0)}`
print(f"Documents processed: {len(documents) if documents else 0}")
# 显示文字：已执行查询数：`{len(query_results)}`
print(f"Queries executed: {len(query_results)}")
# 显示文字：成功查询数：`{sum((1 for r in query_results if r['status'] == 'success'))}`
print(f"Successful queries: {sum(1 for r in query_results if r['status'] == 'success')}")
print(f"Retrieval top_k: {TOP_K}")

if ragas_metrics:
    # 显示文字：测试框架指标：
    print("\nHarness Metrics:")
    for metric, value in ragas_metrics.items():
        if value is None:
            # 显示文字：`{metric}`：不可用（大语言模型已关闭）
            print(f"  {metric}: n/a (LLM disabled)")
        elif isinstance(value, float):
            print(f"  {metric}: {value:.2%}")
        else:
            print(f"  {metric}: {value}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **命中数不能衡量这里的检索质量。** `similarity_top_k` 不设相关性阈值，对索引提出任何问题都返回 k 个片段，哪怕问的是语料未覆盖的公司或年份也一样。因此，本例的检索覆盖率为百分之百，连氦的沸点也包含在内。如果一项检查只有在“索引没有建成”时才会失败，它实际检查的是导入过程。
#
# 2. **相似度分数可用于排序，但决策还需要阈值。** 五个最高分将这组问题正确排序，有根据的可答问题位居第一，超出领域的排在最后，说明嵌入确实起了作用。然而这五个分数都落在一个不含零的狭窄区间内；氦的问题只是比其他问题得分稍低，没有从结果中消失。要根据排序决定接受还是弃答，就要设定阈值，并用已知答案的问题在本语料和模型上进行校准。实际工作在于校准，单独一个分数构不成防护门槛。
#
# 3. **能问哪些问题取决于语料，而判断是否可答则需要证据。** 当前语料只保留供应商讨论附近的叙述节选，所以三个金融问题原本就预期难以回答，但预期并非测量。本次运行实际证实的范围较窄：为美元金额问题检索的片段都没有美元金额，提取步骤没有可用输入。语料中其他未被该查询命中的位置是否记载了用百分比表达的营收增长率，则是另一个问题；必须专门查找证据，不能因为五个片段里没有就作结论。
#
# 4. **算术交给模型以外的程序。** 先检索，按类型提取，在 Python 中计算，再带着来源 ID 叙述结果。即便没有算过，模型也可能给出貌似合理的数字，单看回答看不出区别。
#
# 5. **这里声明了引用与弃答约定，尚未用生成回答检验。** `RUN_LIVE_LLM` 关闭，因此 `CITATION_PROMPT` 没有发送，两项比率以“不可用”报告，而不会被视为通过。[评估笔记本 `04_ragas_evaluation`](04_ragas_evaluation.ipynb)使用能实际触发检查的测试样例检验这些指标。
#
# **下一步**：[ESG 分析 `06_esg_rag_vs_finetune`](06_esg_rag_vs_finetune.ipynb) 对比检索方法与微调分类器。
