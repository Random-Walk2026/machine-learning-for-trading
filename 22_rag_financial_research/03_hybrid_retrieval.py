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
# <a id="hybrid-retrieval-with-reciprocal-rank-fusion"></a>
#
# # 使用倒数排名融合的混合检索
#
# **Docker 镜像**：`ml4t-gpu`
#
# **第 22 章：面向金融研究的 RAG**（第 22.5 节）
#
# 在同一个 10-K 文本段落语料库上比较四种检索流程：BM25、稠密嵌入检索、用倒数排名融合合并前两者的结果，以及用交叉编码器对融合结果重排序。
#
# 由于这个语料库没有人工标注，四种流程的排名依据是按词项重合规则算出的评估分数。这条规则与 BM25 使用相同的信号。在报告任何排名之前，本文会先指出这一点，随后用一节量化两者的一致程度。实验的结论并非某个检索器胜出，而是不能用词项匹配规则生成的标签来决定该选词法检索器还是语义检索器。本笔记本将通过具体实现展示原因。
#
# **学习目标**
#
# 完成本笔记本后，你将能够：
#
# - 不借助检索库，根据公式实现 BM25，使用固定版本的编码器实现稠密检索，并对两者的结果进行倒数排名融合。
# - 说明倒数排名融合能做到哪些分数加权混合做不到的事，以及为什么这一点在两个检索器评分尺度不同时很重要。
# - 衡量代理标签规则与按该规则评估的检索器之间的依赖程度，并识别基准评估中可能存在的循环论证。
# - 以 Precision@k 自身的上限而非 1 为参照来解读该指标。
# - 解释为什么交叉编码器重排序器可以改善排序，却同时降低基准得分。
#
# **前提条件**
#
# - 通过 `data.load_sec_filings` 读取的 SP100 10-K 语料库。
#   [`01_sec_filing_pipeline`](01_sec_filing_pipeline.ipynb) 说明了所存文本的内容，本笔记本的段落取自这些文本。
# - `sentence-transformers` 和一块支持 CUDA 的 GPU。`REQUIRE_GPU` 不允许在 CPU 上运行。
# - [`02_domain_embeddings_comparison`](02_domain_embeddings_comparison.ipynb) 构建了同类代理标签，并衡量了这类标签的另一个弱点。
#
# **书中对应内容**：第 22.5 节介绍混合检索架构、RRF 的推导和向量数据库的选择标准。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 这些参数控制查询数量和检索深度，使词法检索、稠密检索、融合和重排序流程之间的比较可以复现。

# %%
# 中文说明
# 混合检索 - 使用倒数排名融合结合 BM25 + 语义搜索。
"""Hybrid Retrieval - BM25 + semantic search with Reciprocal Rank Fusion."""

import re
from collections import defaultdict

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch

# 可视化
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

# ML4T 配置
from data import load_sec_filings
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
MAX_QUERIES = 0
MAX_DOCUMENTS = 0
TOP_K = 10
BM25_K1 = 1.5  # 词项重复出现时，其得分贡献趋于饱和的速度
BM25_B = 0.75  # 长文档因篇幅较长而受到的惩罚程度
RRF_K = 60  # 融合时的名次偏移量，值越大，各列表前几名之间的贡献差距越小
RERANK_CANDIDATES = 50
FINAL_TOP_K = 5
REQUIRE_GPU = True
SEED = 42
# 固定版本，避免重新运行时用于评分的编码器在不知不觉中发生变化。
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CROSS_ENCODER_REVISION = "c5ee24cb16019beea0893ab7796b1df96625c6b8"

# %% [markdown]
# 设置随机种子的代码紧跟在参数单元格之后，因为 papermill 对 `SEED` 的覆盖必须在任何随机操作之前生效。

# %%
set_global_seeds(SEED)

if REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError("This production retrieval benchmark requires a CUDA-capable GPU.")
RETRIEVAL_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# 显示文字：稠密检索设备：`{RETRIEVAL_DEVICE}`
print(f"Dense retrieval device: {RETRIEVAL_DEVICE}")

# %%
# 显示文字：查询数量上限：`{(MAX_QUERIES if MAX_QUERIES > 0 else 'all configured queries')}`
print(f"Query cap: {MAX_QUERIES if MAX_QUERIES > 0 else 'all configured queries'}")
# 显示文字：Top-K 检索深度：`{TOP_K}`
print(f"Top-K retrieval: {TOP_K}")

# %% [markdown]
# `RERANK_CANDIDATES` 指定交叉编码器要评分的候选池大小，`FINAL_TOP_K` 指定生产流程会将多少条排名靠前的结果交给生成环节，这遵循本章的检索、重排序、生成模式。单阶段检索器仍按 `TOP_K` 评估，因此无论生产流程最终保留多少条结果，四种方法的评估深度都相同。

# %% [markdown]
# <a id="1-the-corpus-and-the-labels"></a>
#
# ## 1. 语料库与标签
#
# 我们从 SP100 语料库加载真实的 10-K 申报文件文本，并将其切分成可供检索的段落。这些段落自然包含精确词项（股票代码、申报受理编号）、概念性内容（风险因素、竞争），以及两者混用的表述，与分析师实际检索申报文件的方式一致。
#
# `TOP_K` 决定每个检索器有多少个结果位置可用于返回带标签的文档，因而也决定了下文各项指标的宽松程度。

# %%
# 通过标准加载器从 SP100 语料库加载真实的 10-K 申报文件文本块
SAMPLE_SYMBOLS = ["AAPL", "MSFT", "AMZN", "JNJ", "BA", "ADBE", "ABT", "AMGN"]
filings_df = (
    load_sec_filings(form_type="10-K", universe="sp100", symbols=SAMPLE_SYMBOLS)
    .sort(["filing_date", "symbol"], descending=[True, False])
    .unique(subset=["symbol"], keep="first")
    .sort("symbol")
)

raw_chunks = []
for row in filings_df.iter_rows(named=True):
    symbol = row["symbol"]
    text = row["text"]
    if not text or len(text) < 200:
        continue
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if len(s.strip()) > 40]
    for j in range(0, len(sentences) - 1, 2):
        chunk = ". ".join(sentences[j : j + 2]) + "."
        if 80 < len(chunk) < 600:
            raw_chunks.append({"symbol": symbol, "text": f"[{symbol}] {chunk}"})

# 显示文字：已从申报文件语料库切分出 `{len(raw_chunks)}` 个段落
print(f"Chunked {len(raw_chunks)} passages from filing corpus")


# %% [markdown]
# <a id="select-a-reproducible-document-sample"></a>
#
# ### 抽取可复现的文档样本
#
# 这个辅助函数负责按给定种子抽样并分配稳定的文档 ID，将这两项操作与随后生成语料库的步骤分开。


# %%
def sample_document_corpus(
    chunks: list[dict], max_documents: int, seed: int
) -> list[dict[str, str]]:
    # 中文说明
    # 按给定的随机种子抽取语料，并按原文顺序分配稳定的 ID。
    """Select a seeded corpus and assign stable IDs in source order."""
    rng = np.random.default_rng(seed)
    n_docs = min(max_documents if max_documents > 0 else 200, len(chunks))
    sample_idx = rng.choice(len(chunks), size=n_docs, replace=False)
    return [
        {"id": f"doc_{i + 1:03d}", "text": chunks[idx]["text"], "source": "10k_filing"}
        for i, idx in enumerate(sorted(sample_idx))
    ]


# %% [markdown]
# <a id="materialize-the-retrieval-corpus"></a>
#
# ### 生成检索语料库
#
# 使用给定种子的抽样函数抽取一次样本，然后向所有检索方法提供一一对应的文本数组和文档 ID 数组。两百个段落足以让两种检索器都有选错的余地，同时规模又足够小，交叉编码器不到一分钟就能处理完一遍。


# %%
DOCUMENT_CORPUS = sample_document_corpus(raw_chunks, MAX_DOCUMENTS, SEED)

documents = [d["text"] for d in DOCUMENT_CORPUS]
doc_ids = [d["id"] for d in DOCUMENT_CORPUS]

# 显示文字：文档语料库：`{len(documents)}` 篇文档
print(f"Document corpus: {len(documents)} documents")


# %% [markdown]
# <a id="the-labels-and-what-they-are-made-of"></a>
#
# ### 标签及其生成规则
#
# 这个语料库没有人工标注，因此我们用一条规则判定相关性：统计文档中出现了多少个长度超过三个字符的查询词元，将得分最高的三篇文档标为相关，同分时按文档 ID 排序。
#
# 可以把这条规则与本笔记本在两节之后实现的 BM25 对照起来看。BM25 同样统计文档中出现的查询词元，区别仅在于它按逆文档频率加权，并按文档长度做归一化。标签规则相当于不加权的 BM25。
#
# 因此，在即将比较的四个检索器中，有一个本身就是评估它们所用机制的简化形式。评估之后有一节专门衡量这种关系带来的优势，结果表明优势很大。


# %%
def lexical_token_set(text: str) -> set[str]:
    # 中文说明
    # 返回代理标签规则使用的规范化词元集合。
    """Return normalized lexical tokens used by the proxy-label contract."""
    return {token for token in re.findall(r"\b\w+\b", text.lower()) if len(token) > 3}


# %% [markdown]
# <a id="rank-documents-by-exact-token-overlap"></a>
#
# ### 按完全匹配的词元数对文档排序
#
# 筛选函数使用统一的词元规则，同分时按固定的文档 ID 排序，为每个查询选出最多三篇按代理规则判定为相关的文档。


# %%
def find_proxy_docs(query: str, corpus: list[dict]) -> list[str]:
    # 中文说明
    # 在词项重合数大于零的文档中，返回重合数最高的至多三篇。
    """Return up to three documents with the highest positive lexical overlap."""
    query_terms = lexical_token_set(query)
    scored = []
    for doc in corpus:
        overlap = len(query_terms & lexical_token_set(doc["text"]))
        if overlap > 0:
            scored.append((overlap, doc["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [doc_id for _overlap, doc_id in scored[:3]]


# %% [markdown]
# <a id="build-the-labelled-query-set"></a>
#
# ### 构建带标签的查询集
#
# 为三类查询（精确型、概念型、混合型）配上各自的伪相关性标签，以便按同一套代理真值评估每个检索器。

# %%
# 基于真实 10-K 申报文件内容的测试查询
TEST_QUERIES = []
query_specs = [
    # 明确提及公司名称或具体事物的查询。
    ("How does Apple compete against low-cost competitors?", "exact"),
    ("What intellectual property protections does the company have?", "exact"),
    ("What are the company's product development capabilities?", "exact"),
    ("pharmaceutical products and regulatory requirements", "exact"),
    ("aircraft defense manufacturing operations", "exact"),
    # 换一种说法表达相同主题，不提供可供匹配的名称。
    ("What competitive threats does the company face?", "conceptual"),
    ("How does the company protect against imitation?", "conceptual"),
    ("What risks affect the company's technology strategy?", "conceptual"),
    ("How does the company develop innovative products?", "conceptual"),
    ("What operational challenges exist in manufacturing?", "conceptual"),
    # 采用关键词片段，而非问句。
    ("company hardware software integration strategy", "mixed"),
    ("customer acquisition costs and retention", "mixed"),
    ("supply chain risk management approach", "mixed"),
    ("regulatory compliance investment requirements", "mixed"),
    ("market share competition pricing pressure", "mixed"),
]

for query, qtype in query_specs:
    relevant = find_proxy_docs(query, DOCUMENT_CORPUS)
    if not relevant:
        raise ValueError(f"No positive lexical overlap for query: {query}")
    TEST_QUERIES.append((query, qtype, relevant))

if MAX_QUERIES > 0:
    TEST_QUERIES = TEST_QUERIES[:MAX_QUERIES]

N_QUERIES = len(TEST_QUERIES)
# 显示文字：测试查询数：`{N_QUERIES}`
print(f"Test queries: {N_QUERIES}")

# %% [markdown]
# 这三类表述是设计查询时按措辞划分的，本笔记本没有验证它们是否确实具有相应特性。这样分组是因为人们通常预期，按字面表述的查询适合 BM25，而换一种说法的查询适合稠密编码器。第 7 节考察了数据是否支持这一预期，答案是否定的。

# %% [markdown]
# <a id="2-bm25-implementation"></a>
#
# ## 2. BM25 的实现
#
# BM25（Best Matching 25）是一种基于词袋的检索函数，根据词频和逆文档频率对文档排序。
#
# 它有两个常量，都在参数单元格中声明：
#
# - `BM25_K1` 决定词项重复出现时得分贡献趋于饱和的速度。取值较小时，第二次出现带来的分数增量远小于第一次。
# - `BM25_B` 决定长文档因篇幅较长受到多大惩罚，取零时不惩罚，取一时惩罚完全与文档长度成正比。


# %%
def bm25_tokenize(text: str) -> list[str]:
    # 中文说明
    # 按单词边界切分并转为小写，这是 BM25 评分所用的分词规则。
    """Split on word boundaries and lowercase - the token contract BM25 scores on."""
    return re.findall(r"\b\w+\b", text.lower())


# %% [markdown]
# <a id="corpus-statistics-for-bm25"></a>
#
# ### BM25 所需的语料库统计量
#
# 预先一次性算好词元数和文档频率，简化后续评分。


# %%
def build_bm25_index(
    documents: list[str],
) -> tuple[list[list[str]], set[str], dict[str, int], list[int], float]:
    # 中文说明
    # 对语料库分词并统计文档频率。
    """Tokenize the corpus and compute document-frequency statistics."""
    doc_tokens = [bm25_tokenize(doc) for doc in documents]
    vocab: set[str] = set()
    doc_freqs: dict[str, int] = defaultdict(int)
    doc_lens: list[int] = []

    for tokens in doc_tokens:
        doc_lens.append(len(tokens))
        unique_tokens = set(tokens)
        vocab.update(unique_tokens)
        for token in unique_tokens:
            doc_freqs[token] += 1

    avgdl = float(np.mean(doc_lens))
    return doc_tokens, vocab, doc_freqs, doc_lens, avgdl


# %% [markdown]
# <a id="bm25-scoring"></a>
#
# ### BM25 评分
#
# 使用标准 BM25 公式，为一个查询计算整个语料库中每篇文档的得分，并明确展示评分过程，便于后续调试。


# %%
def compute_bm25_scores(
    query: str,
    doc_tokens: list[list[str]],
    doc_freqs: dict[str, int],
    doc_lens: list[int],
    avgdl: float,
    k1: float,
    b: float,
) -> np.ndarray:
    # 中文说明
    # 使用 BM25 公式，针对一个查询为语料库中的所有文档评分。
    """Score the full corpus for one query using the BM25 formula."""
    query_tokens = bm25_tokenize(query)
    n_docs = len(doc_tokens)
    scores = np.zeros(n_docs)

    for i, tokens in enumerate(doc_tokens):
        doc_len = doc_lens[i]
        term_freqs = defaultdict(int)
        for token in tokens:
            term_freqs[token] += 1

        for q_term in query_tokens:
            df = doc_freqs.get(q_term)
            if df is None:
                continue
            tf = term_freqs[q_term]
            idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / avgdl)
            scores[i] += idf * numerator / denominator

    return scores


# %% [markdown]
# <a id="build-compact-display-previews"></a>
#
# ### 生成简短的展示预览
#
# 这个辅助函数只截短向读者展示的预览。检索评估和后续的交叉编码器评分仍使用完整段落。


# %%
def passage_preview(text: str, limit: int = 100) -> str:
    # 中文说明
    # 返回简短的展示预览，保留评分文本原样。
    """Return a compact display preview without altering scoring text."""
    suffix = "..." if len(text) > limit else ""
    return text[:limit] + suffix


# %% [markdown]
# <a id="preserve-full-retrieval-records"></a>
#
# ### 保留完整的检索记录
#
# 检索结果既保留评分所需的完整文本，也单独提供简短预览，因此展示格式不会改变后续模型的输入。


# %%
def make_retrieval_result(rank: int, doc_id: str, score: float, text: str) -> dict:
    # 中文说明
    # 保留完整段落供后续评分，并添加展示预览。
    """Keep the full passage for downstream scoring and add a display preview."""
    return {
        "rank": rank,
        "doc_id": doc_id,
        "score": score,
        "text": text,
        "preview": passage_preview(text),
    }


# %% [markdown]
# <a id="wrap-the-bm25-scoring-primitives"></a>
#
# ### 封装 BM25 的基础评分操作
#
# 检索器保存语料库统计量，同分时按文档 ID 确定次序，并以统一格式输出含全文的检索结果。


# %%
class BM25Retriever:
    # 中文说明
    # 用于精确词项匹配的 BM25 检索实现。
    """BM25 retrieval implementation for exact lexical matching."""

    def __init__(self, documents: list, k1: float = BM25_K1, b: float = BM25_B):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.doc_tokens, self.vocab, self.doc_freqs, self.doc_lens, self.avgdl = build_bm25_index(
            documents
        )

    def score(self, query: str) -> np.ndarray:
        return compute_bm25_scores(
            query, self.doc_tokens, self.doc_freqs, self.doc_lens, self.avgdl, self.k1, self.b
        )

    def retrieve(self, query: str, top_k: int = 5) -> list:
        scores = self.score(query)
        top_indices = sorted(
            range(len(scores)), key=lambda index: (-float(scores[index]), doc_ids[index])
        )[:top_k]
        return [
            make_retrieval_result(rank + 1, doc_ids[idx], scores[idx], self.documents[idx])
            for rank, idx in enumerate(top_indices)
        ]


# %%
# 初始化 BM25 检索器
bm25 = BM25Retriever(documents)
# 显示文字：BM25 索引已建好：共 `{len(bm25.vocab)}` 个不同词项
print(f"BM25 index built: {len(bm25.vocab)} unique terms")

# 测试查询
test_result = bm25.retrieve("AAPL revenue Q4 2023", top_k=3)
# 显示文字：BM25 测试查询：'AAPL revenue Q4 2023'
print("\nBM25 test query: 'AAPL revenue Q4 2023'")
for r in test_result:
    # 显示文字：`{r['rank']}`. `{r['doc_id']}`（得分：`{r['score']:.3f}`）
    print(f"  {r['rank']}. {r['doc_id']} (score: {r['score']:.3f})")

# %% [markdown]
# 在语料库中少见的词项具有较高的逆文档频率，因此，只要查询包含这样的词，含有该词的段落就会排到前面。这正是 BM25 在申报文件检索中难以替代的原因：区分目标段落与其他段落的线索往往只有一个表格编号或股票代码。

# %% [markdown]
# <a id="3-semantic-retrieval-with-embeddings"></a>
#
# ## 3. 使用嵌入进行语义检索
#
# 语义搜索使用稠密嵌入来捕捉关键词精确匹配之外的含义。它适用于：
# - 换一种说法的查询
# - 概念相似性匹配
# - 跨语言检索


# %%
def build_semantic_index(documents: list[str], model_name: str) -> tuple[object, np.ndarray]:
    # 中文说明
    # 使用 sentence-transformers 生成稠密文档嵌入。
    """Create dense document embeddings via sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, revision=DENSE_REVISION, device=RETRIEVAL_DEVICE)
    parameter_device = next(model.parameters()).device
    if REQUIRE_GPU and parameter_device.type != "cuda":
        raise RuntimeError(f"Dense encoder parameters are on {parameter_device}, not CUDA.")
    embeddings = model.encode(documents, show_progress_bar=False)
    # 显示文字：语义索引已建好：`{embeddings.shape}`；参数所在设备=`{parameter_device}`
    print(f"Semantic index built: {embeddings.shape}; parameters={parameter_device}")
    return model, embeddings


# %% [markdown]
# 显示设备的这一行用于核查运行环境：即使模型悄悄回退到 CPU，也照样会输出数值。`REQUIRE_GPU` 会阻止这种运行，以免耗上一小时还没人察觉。
# %% [markdown]
# <a id="semantic-similarity-scoring"></a>
#
# ### 语义相似度评分
#
# 将一个查询的嵌入与预先算好的语料库文档嵌入比较，明确展示稠密检索器如何计算相似度分数。


# %%
def semantic_similarity_scores(query: str, model, embeddings: np.ndarray) -> np.ndarray:
    # 中文说明
    # 计算一个查询的嵌入与语料库中各文档嵌入之间的余弦相似度。
    """Compute cosine similarity between one query and the embedded corpus."""
    query_embedding = model.encode([query], show_progress_bar=False)[0]
    doc_norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query_embedding)
    return np.dot(embeddings, query_embedding) / (doc_norms * query_norm + 1e-8)


# %% [markdown]
# <a id="semantic-retriever-wrapper"></a>
#
# ### 封装语义检索器
#
# 封装后的语义检索器与 BM25 在本笔记本中的 API 保持一致，嵌入和评分辅助函数则明确展示稠密检索的各个步骤。


# %%
class SemanticRetriever:
    # 中文说明
    # 使用稠密嵌入和余弦相似度进行语义检索。
    """Semantic retrieval using dense embeddings and cosine similarity."""

    def __init__(self, documents: list, model_name: str = DENSE_MODEL):
        self.documents = documents
        self.model_name = model_name
        self.model, self.embeddings = build_semantic_index(documents, model_name)

    def score(self, query: str) -> np.ndarray:
        return semantic_similarity_scores(query, self.model, self.embeddings)

    def retrieve(self, query: str, top_k: int = 5) -> list:
        scores = self.score(query)
        top_indices = sorted(
            range(len(scores)), key=lambda index: (-float(scores[index]), doc_ids[index])
        )[:top_k]
        return [
            make_retrieval_result(rank + 1, doc_ids[idx], scores[idx], self.documents[idx])
            for rank, idx in enumerate(top_indices)
        ]


# %%
# 初始化语义检索器
semantic = SemanticRetriever(documents)

# 测试查询
test_result = semantic.retrieve("What are the main risks facing the company?", top_k=3)
# 显示文字：语义检索测试查询：'What are the main risks facing the company?'
print("\nSemantic test query: 'What are the main risks facing the company?'")
for r in test_result:
    # 显示文字：`{r['rank']}`. `{r['doc_id']}`（得分：`{r['score']:.3f}`）
    print(f"  {r['rank']}. {r['doc_id']} (score: {r['score']:.3f})")

# %% [markdown]
# 稠密检索器会返回与查询没有任何共同特征词的段落。这样做是否更好，要由评估来判断。可以确定的是，它给出了不同的结果；只有两个检索器的结果存在分歧，才值得将它们融合。

# %% [markdown]
# <a id="4-reciprocal-rank-fusion-rrf"></a>
#
# ## 4. 倒数排名融合（RRF）
#
# RRF 将多个检索器的排名列表合并为一个排名。核心公式为：
#
# $$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$
#
# 其中：
# - $R$ 是检索方法的集合
# - $k$ 是一个常数（通常为 60），用于减弱靠前名次的影响
# - $\text{rank}_r(d)$ 是文档 $d$ 在检索器 $r$ 中的名次
#
# **RRF 的优点：**
# - 无需学习融合权重，本笔记本固定取 k=60
# - 不易受评分尺度差异的影响
# - 即使各列表的结果没有重合，也能顺利融合

# %% [markdown]
# <a id="rrf-scoring-function"></a>
#
# ### RRF 评分函数
#
# 融合算法的核心是对每篇文档，将它在各检索器列表中名次加上偏移量后的倒数求和。常数 $k=60$ 减弱了靠前结果的影响，使融合更稳健。


# %%
def reciprocal_rank_fusion(ranked_lists: list[list], k: int = RRF_K) -> list:
    # 中文说明
    # 使用倒数排名融合合并多个排名列表。
    #
    # 参数：
    #     ranked_lists：由各个有序文档 ID 列表组成的列表 [[doc1, doc2, ...], ...]
    #     k：平滑常数（默认值为 60）
    #
    # 返回值：
    #     融合后的排名，以 (doc_id, rrf_score) 元组列表表示
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion.

    Args:
        ranked_lists: List of ranked document ID lists [[doc1, doc2, ...], ...]
        k: Smoothing constant (default 60)

    Returns:
        Fused ranking as list of (doc_id, rrf_score) tuples
    """
    rrf_scores = defaultdict(float)

    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list, 1):
            rrf_scores[doc_id] += 1.0 / (k + rank)

    sorted_docs = sorted(rrf_scores.items(), key=lambda item: (-item[1], item[0]))
    return sorted_docs


# %% [markdown]
# <a id="hybrid-retriever"></a>
#
# ### 混合检索器
#
# 分别运行 BM25 和语义检索，再用 RRF 融合两者的排名列表。每个检索器取回 `2 * top_k` 个候选结果，确保两个列表有足够的重合，使融合有意义。


# %%
def format_fused_results(fused: list[tuple[str, float]], top_k: int) -> list:
    # 中文说明
    # 为融合排名中的文档 ID 附上完整的评分文本和单独的预览。
    """Attach full scoring text and separate previews to fused identities."""
    results = []
    for doc_id, rrf_score in fused[:top_k]:
        doc_idx = doc_ids.index(doc_id)
        results.append(
            make_retrieval_result(
                len(results) + 1,
                doc_id,
                rrf_score,
                documents[doc_idx],
            )
        )
    return results


# %% [markdown]
# <a id="combine-lexical-and-semantic-rankings"></a>
#
# ### 合并词法检索和语义检索的排名
#
# 混合检索器在同一语料库上运行两种第一阶段检索方法，再对它们各自排好序的文档 ID 列表进行倒数排名融合，其中 k 取固定值。


# %%
class HybridRetriever:
    # 中文说明
    # 使用 RRF 将 BM25 与语义搜索结合起来进行混合检索。
    """
    Hybrid retrieval combining BM25 and semantic search with RRF.
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        semantic_retriever: SemanticRetriever,
        rrf_k: int = RRF_K,
    ):
        self.bm25 = bm25_retriever
        self.semantic = semantic_retriever
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 5) -> list:
        # 中文说明
        # 使用 RRF 融合进行混合检索。
        """
        Retrieve using hybrid RRF fusion.
        """
        # 获取两个检索器各自的排名
        bm25_results = self.bm25.retrieve(query, top_k=top_k * 2)
        semantic_results = self.semantic.retrieve(query, top_k=top_k * 2)

        # 按排名顺序提取文档 ID
        bm25_ranking = [r["doc_id"] for r in bm25_results]
        semantic_ranking = [r["doc_id"] for r in semantic_results]

        # 应用 RRF
        fused = reciprocal_rank_fusion([bm25_ranking, semantic_ranking], k=self.rrf_k)
        return format_fused_results(fused, top_k)


# %%
# 初始化混合检索器
hybrid = HybridRetriever(bm25, semantic)

# 测试查询：预计两种方法都能发挥作用
test_result = hybrid.retrieve("Apple supply chain concentration Asia", top_k=3)
# 显示文字：混合检索测试查询：'Apple supply chain concentration Asia'
print("\nHybrid test query: 'Apple supply chain concentration Asia'")
for r in test_result:
    # 显示文字：`{r['rank']}`. `{r['doc_id']}`（得分：`{r['score']:.4f}`）
    print(f"  {r['rank']}. {r['doc_id']} (score: {r['score']:.4f})")

# %% [markdown]
# 融合后的分数很小，彼此也很接近，这正是这种设计的用意：RRF 只看名次，从不使用任何一个检索器的原始分数。因此，无论 BM25 给出的是个位数分数，还是语义检索给出小于一的余弦值，只要名次相同，对融合分数的贡献就相等。整个过程无需校准，任何一个检索器都无法仅凭较大的评分尺度主导融合结果。

# %% [markdown]
# <a id="5-re-ranking-the-candidate-set"></a>
#
# ## 5. 对候选集重排序
#
# RRF 是一种很有效的第一阶段融合方法，但前 k 个结果中仍可能混有相关段落和仅与主题略有关系的段落。第二阶段的重排序器将查询与每个候选段落配对，再对每一对的相关性进行更细致的评分。在生产环境中，这一步常用交叉编码器。这里在交叉编码器可用时使用它，否则回退到一条结合词法与语义信息的确定性代理规则。
#
# <a id="cross-encoder-style-re-ranker"></a>
#
# ### 交叉编码器式重排序器
#
# 重排序器接收混合检索的候选列表，并用以下两种方式之一重新排序：
# - 使用 sentence-transformers 的交叉编码器，或
# - 使用备用评分规则，对覆盖查询词项、精确匹配数值以及在第一阶段排名靠前的候选段落给予加分。


# %%
def reranker_tokenize(text: str) -> list[str]:
    # 中文说明
    # 启发式备用评分所用的分词规则。
    """Token contract for the heuristic fallback score."""
    return re.findall(r"\b\w+\b", text.lower())


# %% [markdown]
# <a id="optional-cross-encoder-backend"></a>
#
# ### 可选的交叉编码器后端
#
# 优先使用真正的交叉编码器；若不可用，则回退到确定性的启发式方法，以便本笔记本仍可运行。


# %%
def load_cross_encoder(model_name: str):
    # 中文说明
    # 加载交叉编码器重排序器。仅在缺少 sentence-transformers 时回退到确定性的启发式方法。如果模型加载失败，则抛出异常，让用户看到错误，避免悄然降级。
    """Load a cross-encoder reranker. Falls back to a deterministic heuristic
    only when sentence-transformers is missing - model-loading failures
    raise so the user sees them rather than silently degrading."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        # 显示文字：重排序器后端：启发式备用方案（缺少 sentence-transformers）
        print("Re-ranker backend: heuristic fallback (sentence-transformers missing)")
        return None, "heuristic"

    model = CrossEncoder(model_name, revision=CROSS_ENCODER_REVISION, device=RETRIEVAL_DEVICE)
    parameter_device = next(model.model.parameters()).device
    if REQUIRE_GPU and parameter_device.type != "cuda":
        raise RuntimeError(f"Cross-encoder parameters are on {parameter_device}, not CUDA.")
    # 显示文字：重排序器后端：cross_encoder（`{model_name}`）；参数所在设备=`{parameter_device}`
    print(f"Re-ranker backend: cross_encoder ({model_name}); parameters={parameter_device}")
    return model, "cross_encoder"


# 保留启发式分支，是为了让读者在没有模型时也能读懂本笔记本。一旦进入这个分支，构建重排序器的单元格就会抛出异常，因此本笔记本中的数值都不可能来自该分支。
# %% [markdown]
# <a id="heuristic-fallback-score"></a>
#
# ### 启发式备用评分
#
# 对查询词项重合、数值精确匹配和第一阶段名次靠前的情况给予加分，让备用规则也能近似反映重排序器试图学习的相关性。


# %%
def heuristic_rerank_score(query: str, candidate: dict) -> float:
    query_tokens = reranker_tokenize(query)
    doc_tokens = reranker_tokenize(candidate["text"])
    if not query_tokens:
        return 0.0

    overlap = len(set(query_tokens) & set(doc_tokens)) / len(set(query_tokens))
    numeric_bonus = sum(
        0.1 for token in query_tokens if any(ch.isdigit() for ch in token) and token in doc_tokens
    )
    rank_bonus = 1.0 / (candidate["rank"] + 1)
    return overlap + numeric_bonus + 0.15 * rank_bonus


# %% [markdown]
# <a id="re-ranking-wrapper"></a>
#
# ### 封装重排序器
#
# 这个类在真正的交叉编码器和确定性的启发式方法之间作出选择，然后统一候选结果的格式，供后续评估使用。


# %%
class CrossEncoderReranker:
    # 中文说明
    # 交叉编码器可用时，用它对检索到的候选结果重排序。
    """Re-rank retrieved candidates with a cross-encoder when available."""

    def __init__(self, model_name: str = CROSS_ENCODER_MODEL):
        self.model_name = model_name
        self.model, self.backend = load_cross_encoder(model_name)

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        if not candidates:
            return []

        if self.model is not None:
            pairs = [(query, c["text"]) for c in candidates]
            scores = self.model.predict(pairs)
        else:
            scores = [heuristic_rerank_score(query, c) for c in candidates]

        reranked = [
            {
                "doc_id": candidate["doc_id"],
                "score": float(score),
                "text": candidate["text"],
                "preview": candidate["preview"],
                "first_stage_rank": candidate["rank"],
            }
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda item: (-item["score"], item["doc_id"]))
        return [
            {
                "rank": idx + 1,
                "doc_id": candidate["doc_id"],
                "score": candidate["score"],
                "text": candidate["text"],
                "preview": candidate["preview"],
            }
            for idx, candidate in enumerate(reranked[:top_k])
        ]


# %% [markdown]
# <a id="two-stage-retriever"></a>
#
# ### 两阶段检索器
#
# 这个封装遵循 §22.5 的模式：混合检索先广泛收集 `n_candidates` 个候选结果（默认为 `RERANK_CANDIDATES=50`），重排序器为每个查询与候选结果的组合评分，最后仅返回前 k 项。生产流程将 `FINAL_TOP_K=5` 个文本块传给大语言模型，而下文的对比评估对同一个含 50 个候选结果的池进行重排序，再报告前 `TOP_K` 项的结果，确保四种方法的评估深度相同。


# %%
class TwoStageRetriever:
    # 中文说明
    # 先执行混合检索，再进行交叉编码器式重排序。
    """Hybrid retrieval followed by cross-encoder-style reranking."""

    def __init__(
        self,
        base_retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        n_candidates: int = 50,
    ):
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.n_candidates = n_candidates

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        candidates = self.base_retriever.retrieve(query, top_k=self.n_candidates)
        return self.reranker.rerank(query, candidates, top_k=top_k)


# %%
reranker = CrossEncoderReranker()
if reranker.backend != "cross_encoder":
    raise RuntimeError("Production completeness requires the cross-encoder reranker.")
two_stage = TwoStageRetriever(hybrid, reranker, n_candidates=RERANK_CANDIDATES)

# 生产流程的截取方式：对 50 个候选结果重排序，保留前 FINAL_TOP_K 个文本块。
test_result = two_stage.retrieve("Apple supply chain concentration Asia", top_k=FINAL_TOP_K)
# 显示文字：两阶段检索测试查询：'Apple supply chain concentration Asia'
print("\nTwo-stage test query: 'Apple supply chain concentration Asia'")
# 显示文字：（重排序候选池大小=`{RERANK_CANDIDATES}`，最终保留数量=`{FINAL_TOP_K}`）
print(f"(rerank pool={RERANK_CANDIDATES}, final cut={FINAL_TOP_K})")
for r in test_result:
    # 显示文字：`{r['rank']}`. `{r['doc_id']}`（得分：`{r['score']:.4f}`）
    print(f"  {r['rank']}. {r['doc_id']} (score: {r['score']:.4f})")

# %% [markdown]
# 交叉编码器同时读取查询和段落，而双编码器做不到这一点：它为每篇文档计算一次嵌入，计算时看不到查询。交叉编码器为此付出的代价是无法预先计算相关性分数，所以它只处理 50 个候选结果，而非整个语料库。

# %% [markdown]
# <a id="6-comparative-evaluation"></a>
#
# ## 6. 对比评估
#
# 我们使用上文定义的词法代理标签，评估三种第一阶段检索方法，以及加入重排序的两阶段检索器。由于标签依据词项重合情况确定，并非来自人工判断，这项比较只能用于诊断检索机制，不能作为生产部署的依据。部署之前，应使用人工标签重新测试每种候选方法。

# %% [markdown]
# <a id="the-three-metrics-and-the-ceiling-on-one-of-them"></a>
#
# ### 三项指标及其中一项的上限
#
# Precision@k 是检索到的前 k 篇文档中带相关标签的文档所占的比例。每个查询最多只有三个相关标签，而 `TOP_K` 为十，因此无论检索效果多好，精确率都不可能超过十分之三。召回率和 MRR 则都可以达到一。解读精确率这一列时，应以结果部分输出的上限为参照，并优先参考另外两项指标。


# %%
def evaluate_retriever(retriever, queries: list, top_k: int = 5) -> pl.DataFrame:
    # 中文说明
    # 根据代理标签评估检索器，为每个查询计算 Precision@k、召回率和 MRR。
    """Score a retriever against the proxy labels: Precision@k, recall and MRR per query."""
    results = []

    for query, query_type, relevant_docs in queries:
        retrieved = retriever.retrieve(query, top_k=top_k)
        retrieved_ids = [r["doc_id"] for r in retrieved]

        # 计算指标
        hits_at_k = len(set(retrieved_ids) & set(relevant_docs))
        precision = hits_at_k / top_k
        recall = hits_at_k / len(relevant_docs) if relevant_docs else 0

        # MRR：取首个相关结果名次的倒数
        mrr = 0.0
        for rank, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant_docs:
                mrr = 1.0 / rank
                break

        results.append(
            {
                "query": query[:40] + "..." if len(query) > 40 else query,
                "query_type": query_type,
                "precision": precision,
                "recall": recall,
                "mrr": mrr,
                "hits": hits_at_k,
            }
        )

    return pl.DataFrame(results)


# %%
# 显示文字：=== 评估检索方法 ===
print("=== Evaluating Retrieval Methods ===\n")

# 评估各个方法
bm25_results = evaluate_retriever(bm25, TEST_QUERIES, top_k=TOP_K)
bm25_results = bm25_results.with_columns(pl.lit("BM25").alias("method"))

semantic_results = evaluate_retriever(semantic, TEST_QUERIES, top_k=TOP_K)
semantic_results = semantic_results.with_columns(pl.lit("Semantic").alias("method"))

hybrid_results = evaluate_retriever(hybrid, TEST_QUERIES, top_k=TOP_K)
hybrid_results = hybrid_results.with_columns(pl.lit("Hybrid (RRF)").alias("method"))

two_stage_results = evaluate_retriever(two_stage, TEST_QUERIES, top_k=TOP_K)
two_stage_results = two_stage_results.with_columns(pl.lit("Hybrid + Rerank").alias("method"))

# 合并结果
all_results = pl.concat([bm25_results, semantic_results, hybrid_results, two_stage_results])

# %% [markdown]
# <a id="7-results-and-what-the-label-rule-did-to-them"></a>
#
# ## 7. 评估结果及标签规则对结果的影响

# %%
# 总体比较
overall = (
    all_results.group_by("method")
    .agg(
        pl.col("precision").mean().alias("avg_precision"),
        pl.col("recall").mean().alias("avg_recall"),
        pl.col("mrr").mean().alias("avg_mrr"),
    )
    .sort(["avg_mrr", "method"], descending=[True, False])
)

# 显示文字：=== 总体表现 ===
print("=== Overall Performance ===\n")
overall

# %%
best_proxy_row = overall.row(0, named=True)
proxy_mrr = dict(zip(overall["method"], overall["avg_mrr"], strict=True))
proxy_precision = dict(zip(overall["method"], overall["avg_precision"], strict=True))
# 如果一个查询的标签数少于 TOP_K，带标签的文档就无法占满所有返回位置；即使标签数多于 TOP_K，精确率也不能超过 1。应先求每个查询的精确率上限，再取平均值，不要假定每个查询都是三个标签对应十个返回位置。
precision_ceiling = float(
    np.mean([min(len(relevant), TOP_K) / TOP_K for _, _, relevant in TEST_QUERIES])
)
display(
    Markdown(f"""
The highest agreement with the label rule is **{best_proxy_row["method"]}** at an MRR of
{best_proxy_row["avg_mrr"]:.3f}. Adding the cross-encoder to that pipeline takes it to
{proxy_mrr["Hybrid + Rerank"]:.3f}, a fall of
{(proxy_mrr["Hybrid (RRF)"] - proxy_mrr["Hybrid + Rerank"]) / proxy_mrr["Hybrid (RRF)"]:.0%}.
The dense retriever on its own reaches {proxy_mrr["Semantic"]:.3f}.

Every precision figure in the table above is against a ceiling of
{precision_ceiling:.2f} rather than 1, because a query carries at most
{max(len(relevant) for _, _, relevant in TEST_QUERIES)} labels against a cut of {TOP_K}:
{best_proxy_row["method"]} at {proxy_precision[best_proxy_row["method"]]:.2f} is
{proxy_precision[best_proxy_row["method"]] / precision_ceiling:.0%} of what is reachable.
The next section is about why the ordering here should not be read as a ranking of
retrievers.
""")
)

# %%
# 按查询类型细分
by_type = (
    all_results.group_by(["method", "query_type"])
    .agg(
        pl.col("precision").mean().alias("avg_precision"),
        pl.col("mrr").mean().alias("avg_mrr"),
    )
    .sort(["query_type", "avg_mrr", "method"], descending=[False, True, False])
)

# 显示文字：=== 各查询类型的表现 ===
print("\n=== Performance by Query Type ===\n")
by_type

# %% [markdown]
# <a id="the-label-rule-reads-bm25s-signal"></a>
#
# ### 标签规则与 BM25 使用相同的信号
#
# 这项评估对四个检索器进行排名。其中的 BM25 按查询与文档共有词元的加权计数为文档打分，而标签规则对同一批词元做不加权计数。如果两者高度一致，那么 BM25 在表中的名次衡量的只是它与这条规则有多相似，说明不了检索效果。
#
# 下面的单元格直接衡量这种一致性：对于每个查询，分别按标签规则的词元重合数和 BM25 得分对整个语料库排序，然后计算两种排序之间的 Spearman 秩相关系数。对稠密检索器也计算它与标签规则之间的相关系数，作为对照。


# %%
def spearman(a: np.ndarray, b: np.ndarray) -> float:
    # 中文说明
    # 计算秩相关系数，并列项取平均名次。两种评分中都有大量文档同得零分。
    """Rank correlation, ties averaged - both scores are heavily tied at zero."""
    ranked = [pl.Series(values).rank(method="average").to_numpy() for values in (a, b)]
    centred = [values - values.mean() for values in ranked]
    denominator = np.sqrt((centred[0] ** 2).sum() * (centred[1] ** 2).sum())
    return float((centred[0] * centred[1]).sum() / denominator) if denominator else 0.0


label_overlap = {
    query: np.array(
        [len(lexical_token_set(query) & lexical_token_set(doc["text"])) for doc in DOCUMENT_CORPUS]
    )
    for query, _, _ in TEST_QUERIES
}
agreement = pl.DataFrame(
    {
        "query_type": [t for _, t, _ in TEST_QUERIES],
        "bm25_vs_labels": [spearman(label_overlap[q], bm25.score(q)) for q, _, _ in TEST_QUERIES],
        "dense_vs_labels": [
            spearman(label_overlap[q], semantic.score(q)) for q, _, _ in TEST_QUERIES
        ],
    }
)
agreement_summary = agreement.group_by("query_type").agg(
    pl.col("bm25_vs_labels").mean().round(3),
    pl.col("dense_vs_labels").mean().round(3),
)
agreement_summary

# %%
bm25_agreement = float(agreement["bm25_vs_labels"].mean())
dense_agreement = float(agreement["dense_vs_labels"].mean())
total_labels = int(sum(len(relevant) for _, _, relevant in TEST_QUERIES))
hits_by_method = dict(
    all_results.group_by("method").agg(pl.col("hits").sum()).iter_rows()  # noqa: B905
)
rerank_hits = hits_by_method["Hybrid + Rerank"]
fusion_hits = hits_by_method["Hybrid (RRF)"]
if rerank_hits > fusion_hits:
    rerank_vs_fusion = "it finds more of them, and the MRR above says it ranks them lower"
elif rerank_hits < fusion_hits:
    rerank_vs_fusion = "it finds fewer of them, and ranks those it finds lower"
else:
    rerank_vs_fusion = (
        "it finds the same number, and the MRR above differs anyway - which can come from "
        "the ordering, from a different spread of hits across the queries, or from both"
    )
conceptual_bm25 = float(
    by_type.filter((pl.col("method") == "BM25") & (pl.col("query_type") == "conceptual"))[
        "avg_mrr"
    ][0]
)
exact_bm25 = float(
    by_type.filter((pl.col("method") == "BM25") & (pl.col("query_type") == "exact"))["avg_mrr"][0]
)

display(
    Markdown(f"""
Averaged over the {N_QUERIES} queries, BM25's document ordering correlates with the label
rule's at **{bm25_agreement:.2f}**. The dense retriever's correlates at
**{dense_agreement:.2f}**.

That is the benchmark, not a property of the retrievers. BM25 is being scored against a
coarser version of itself, and the dense encoder is being scored against a rule that ignores
everything it was trained to represent.

Two consequences are visible in the table above, and both run against what the query
registers were set up to show. BM25 reaches an MRR of **{conceptual_bm25:.2f}** on the
register named for paraphrase and **{exact_bm25:.2f}** on the one named for literal
matching - the opposite ordering to the one the names imply. And the cross-encoder, the only
component here trained on human relevance judgments, is the component the benchmark
penalises most heavily. Neither is a finding about retrieval. Both are the label rule
showing through.

What the reranker does is visible in the recall column rather than in MRR. It retrieves
**{rerank_hits}** of the {total_labels} labelled documents inside the top {TOP_K} against the
fusion's **{fusion_hits}**: {rerank_vs_fusion}. Reordering by one notion of relevance and
scoring by another separates the two columns like this whenever the two notions differ.
""")
)

# %% [markdown]
# <a id="8-the-four-methods-as-a-chart"></a>
#
# ## 8. 四种方法的图形比较
#
# 下图展示前面相同的 MRR 数值，分别给出总体结果和按查询表述类型细分的结果。两幅子图的纵轴上限都是 1，因为这是 MRR 可达到的上限。同一种方法在两图中使用相同颜色，方便对照。

# %%
method_order = ["BM25", "Semantic", "Hybrid (RRF)", "Hybrid + Rerank"]
colors = dict(zip(method_order, ml4t_palette(len(method_order), categorical=True), strict=True))

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("All queries", "By query register"),
    horizontal_spacing=0.12,
)
fig.add_trace(
    go.Bar(
        x=overall["method"].to_list(),
        y=overall["avg_mrr"].to_list(),
        marker_color=[colors[m] for m in overall["method"]],
        text=[f"{v:.2f}" for v in overall["avg_mrr"]],
        textposition="outside",
        showlegend=False,
    ),
    row=1,
    col=1,
)
for method in method_order:
    subset = by_type.filter(pl.col("method") == method).sort("query_type")
    fig.add_trace(
        go.Bar(
            name=method,
            x=subset["query_type"].to_list(),
            y=subset["avg_mrr"].to_list(),
            marker_color=colors[method],
        ),
        row=1,
        col=2,
    )

# 显示文字：各检索方法在不同查询表述类型下相对于词法代理标签的平均倒数排名
fig.update_layout(
    title="Mean reciprocal rank against the lexical proxy, by method and register",
    height=500,
    showlegend=True,
    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    barmode="group",
    margin=dict(t=90, b=100),
)
# 显示文字：相对于代理标签的 MRR
fig.update_yaxes(title_text="MRR against the proxy labels", range=[0, 1], row=1, col=1)
fig.update_yaxes(title_text="MRR against the proxy labels", range=[0, 1], row=1, col=2)
# 显示文字：两幅柱状图的纵轴均为平均倒数排名，刻度从零到一。左图汇总所有查询：RRF 融合最高，BM25 略低，加入重排序的流程明显低于 BM25，稠密检索器最低。右图按查询表述类型比较同样的四种方法：在概念型查询中，BM25 和融合方法均达到纵轴上限；在精确型查询中，所有方法的得分都下降，BM25 降幅最大，融合方法得分最高；在混合型查询中，BM25 与融合方法得分接近，均高于其余两种方法。稠密检索器在三组中的柱子都最低。
show_plotly_with_alt(
    fig,
    "Two bar panels on a mean-reciprocal-rank scale running from zero to one. Left, over all "
    "queries: the RRF fusion stands highest, BM25 just below it, the reranked pipeline well "
    "below that, and the dense retriever lowest. Right, the same four methods grouped by "
    "register: on the conceptual register BM25 and the fusion both reach the top of the axis; "
    "on the exact register every method falls, BM25 furthest, leaving the fusion highest; on "
    "the mixed register BM25 and the fusion stand close together above the other two. The "
    "dense retriever is the lowest bar in all three groups.",
)

# %% [markdown]
# 左图展示了上一节解释过的排名：与标签规则最接近的两个检索器位居前两位，交叉编码器对融合结果重排序后，得分反而低于重排序之前。右图按查询表述类型分别展示排名。从这里可以看出，各类型的名称并不能反映命名时预期的检索表现。

# %% [markdown]
# <a id="9-query-enhancement-hyde"></a>
#
# ## 9. 查询增强：HyDE
#
# **假设文档嵌入（HyDE）**先用大语言模型为查询生成一个假设性答案，再对该答案而非原始查询进行嵌入。这能弥合分析师提问时的措辞与文档表达同一信息时所用词汇之间的差距。
#
# **HyDE 工作流程**：
# 1. **查询**：“有哪些供应链风险？”
# 2. **大语言模型生成假设性答案**：“公司面临重大供应链风险，包括供应链在地理上集中于亚洲...”
# 3. **对假设性答案进行嵌入**（而非对原始查询进行嵌入）
# 4. **检索文档**，找出与假设性答案相似的文档
#
# **预期收益**：用答案的形式来表示查询，再对其进行嵌入，以弥合用词差异。**本笔记本没有实现或评测 HyDE**，因此上文的结果无法说明它是否有效。
#
# **权衡**：这种方法在检索过程中增加了一次生成调用，因此延迟会上升，而假设性答案中的幻觉还会影响搜索方向。同时保留词法检索作为备用方案，可以限制这种影响。

# %% [markdown]
# <a id="10-key-insights"></a>
#
# ## 10. 主要见解
#
# <a id="what-each-method-is-for"></a>
#
# ### 各种方法的用途
#
# 下表说明各种方法的工作机制。第 7 节已通过测量揭示了原因：上面的运行结果不足以判断哪种检索方法更好，因此表中的方法并非按实验表现排列。
#
# | 查询模式 | 适用机制 | 示例 |
# |---|---|---|
# | 股票代码、表格编号、申报受理编号 | BM25：稀有词元的逆文档频率高 | “AAPL 10-K”、“8-K 表格” |
# | 精确数值和日期 | BM25：数字本身就是词元 | “2023 年 Q4 营收” |
# | 没有显著特征词的问题 | 稠密检索：嵌入匹配无需共有词元 | “有哪些风险？” |
# | 同义改写 | 稠密检索：两种表述在嵌入空间中彼此接近 | 用“利润率”匹配“毛利率” |
# | 同时包含两类需求 | 融合：无需让某一个检索器全面胜出 | “苹果 供应链 亚洲 风险” |
#
# <a id="what-to-do-with-this-in-production"></a>
#
# ### 在生产环境中如何应用
#
# 1. **先取得标签，再选择方法。** 第 7 节展示了当基准标签来自某个候选方法时，评估会是什么样子。由熟悉该领域的人评判的一百个查询与文档配对，比再多基于代理标签评分的比较都更有参考价值。
#
# 2. **先融合，再调参。** RRF 只有一个参数，且无需校准。因此，当两个检索器给出不同结果时，使用 RRF 融合的成本最低。应依据人工评判的标签调整 k，切勿依据代理标签调参。
#
# 3. **重排序会增加延迟，其效果也需要单独验证。** 重排序器对每个查询与候选段落的组合评分，因此无法预先算好分数。在本例中，它还降低了代理评分。只有人工相关性判断才能说明这样的重排序是否有所改善。

# %%
# 显示文字：=== 本次运行结果汇总 ===
print("=== The run, in one place ===\n")
for method in method_order:
    row = overall.filter(pl.col("method") == method).row(0, named=True)
    hits = int(all_results.filter(pl.col("method") == method)["hits"].sum())
    # 显示文字：`{method:<16}` MRR `{row['avg_mrr']:.3f}`  召回率 `{row['avg_recall']:.3f}`  P@`{TOP_K}` `{row['avg_precision']:.3f}`（上限 `{precision_ceiling:.2f}`）  已检出 `{hits}` 篇，共 `{total_labels}` 篇标记为相关的文档
    print(
        f"{method:<16} MRR {row['avg_mrr']:.3f}  recall {row['avg_recall']:.3f}  "
        f"P@{TOP_K} {row['avg_precision']:.3f} (ceiling {precision_ceiling:.2f})  "
        f"{hits} of {total_labels} labelled documents retrieved"
    )
# 显示文字：RRF 常数 k=`{hybrid.rrf_k}`；重排候选数 `{RERANK_CANDIDATES}`；重排器后端 `{reranker.backend}`
print(
    f"\nRRF constant k={hybrid.rrf_k}; rerank pool {RERANK_CANDIDATES}; "
    f"reranker backend {reranker.backend}"
)
# 显示文字：`{len(documents)}` 篇文档，`{len(TEST_QUERIES)}` 个查询，`{total_labels}` 个标签
print(f"{len(documents)} documents, {len(TEST_QUERIES)} queries, {total_labels} labels")
# 显示文字：标签规则的排序与 BM25 排序的相关系数：`{bm25_agreement:.2f}`；与稠密检索排序的相关系数：`{dense_agreement:.2f}`
print(
    f"Label rule vs BM25 ordering: {bm25_agreement:.2f}; vs dense ordering: {dense_agreement:.2f}"
)

# %% [markdown]
# <a id="production-vector-database-support"></a>
#
# ### 生产环境中向量数据库对混合检索的支持
#
# | 数据库 | 混合检索支持方式 | 说明 |
# |----------|----------------|-------|
# | Pinecone | 原生支持 | sparse_values + 稠密向量 |
# | Weaviate | 原生支持 | 用 alpha 加权融合 BM25F 与向量检索的得分 |
# | Qdrant | 原生支持 | 用 RRF 融合稀疏检索与稠密检索的排名 |
# | Milvus | 原生支持 | 稀疏与稠密向量的混合索引 |
# | ChromaDB | 手动实现 | 需外接 BM25 并融合排名 |
# | pgvector | 手动实现 | 结合 pg_trgm 实现关键词检索 |
#
# LlamaIndex 和 LangChain 为混合检索提供了统一的抽象接口，
# 可用于多种后端。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **若代理标签规则与某个检索器采用相同的机制，就不能用它来评定该检索器的名次。** 第 7 节测量了标签规则给出的文档排序与各检索器排序之间的相关性。词项匹配规则与 BM25 的一致程度远高于它与稠密编码器的一致程度。因此，表中的名次虽以基准测试结果的形式呈现，却在一定程度上衡量了检索器与标签规则的相似性。这是本笔记本中最具普适性的结论：只要评估标签由某个参评对象生成，就会出现这种情况。
#
# 2. **查询类别的名称描述的是措辞，并不能说明检索器的实际表现。** BM25 在“改写”类查询上的得分高于“字面匹配”类查询。按预期会胜出的检索器来命名一组查询，体现的是一种假设，而本次实验并不支持它。
#
# 3. **倒数排名融合无需校准。** 它只使用名次，不使用原始得分，因此，无论检索器输出的是个位数的分值还是余弦相似度，相同名次对融合得分的贡献都相等。常数 $k=60$ 减弱了各列表中靠前名次的影响。它是唯一需要调节的参数，应依据人工判定的相关性标签来调节。
#
# 4. **Precision@k 的上限取决于标签数量。** 如果只有三篇文档标记为相关，而检索结果取前十篇，精确率最高只能达到十分之三。如果以一为上限来解读精确率这一列，这里的每种方法看起来都会像是失败了。
#
# 5. **本笔记本介绍了 HyDE，但没有评测它。** 第 9 节说明了 HyDE 的工作方式。本笔记本没有实现它，因此这里的结果既不能支持也不能否定它的效果。
#
# **下一篇**：[`04_ragas_evaluation`](04_ragas_evaluation.ipynb) 从检索、回答是否有据可依以及是否恰当拒答三个方面评估完整的 RAG 流程。
