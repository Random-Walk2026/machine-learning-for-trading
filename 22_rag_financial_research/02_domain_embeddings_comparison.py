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
# <a id="domain-specific-embeddings-for-financial-rag"></a>
#
# # 金融 RAG 的领域专用嵌入
#
# **Docker 镜像**：`ml4t-gpu`
#
# **第 22 章：面向金融研究的 RAG**（第 22.4 节）
#
# 两个开放权重嵌入模型分别为同一组 10-K 段落建立索引，并响应相同的十五个查询。哪个模型的检索效果更好？本笔记本值得关注的并非这个问题的答案。没有人工标注时，这里能做的评估不足以给出答案，因此本笔记本量化了评估的局限，而没有据此断定模型的优劣。
#
# 这两个模型分别是 BGE-large 和 MiniLM，均锁定版本并在本地运行。OpenAI 和 Voyage AI 的候选模型也已接入，但只有在关闭 `USE_LOCAL_MODELS_ONLY` 并设置相应密钥后才会启用。因此，按随附配置运行不会产生费用，也不会访问任何外部服务。
#
# **学习目标**
#
# 学完本笔记本后，你将能够：
#
# - 基于未标注的语料库构建检索评估，并指出哪些部分来自测量，哪些部分依赖假设。
# - 将 Precision@k 或 MRR 的差距换算为它所代表的文档数，并判断这个数量是否足以支持模型排名。
# - 根据选取标签的候选文档池大小，说明以词项重合衡量相关性能够检测到什么，又会遗漏什么。
# - 在一块 GPU 上，用两个锁定版本的开放权重嵌入模型处理相同的语料库和查询集，全程无需调用托管 API。
#
# **前置条件**
#
# - 通过 `data.load_sec_filings` 读取的 SP100 10-K 语料库。请注意 [`01_sec_filing_pipeline`](01_sec_filing_pipeline.ipynb) 对该语料库的说明：对于其中大部分申报文件，存储的文本只是首次提及供应商处前后的一段文字，并非整份年报。下文的段落取自这些文本，本笔记本中的每项得分也都受这一取材范围的影响。
# - `sentence-transformers` 和一块支持 CUDA 的 GPU。`REQUIRE_GPU` 会拒绝在 CPU 上运行，以免花一小时才得到一组无人用来比较的数字。
# - 可选：`OPENAI_API_KEY`、`VOYAGE_API_KEY`。
#
# **本书相关内容**：第 22.4 节讨论了领域嵌入、FinMTEB 基准和 Matryoshka 嵌入压缩。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 这里固定查询数和文档数的上限，以便后续排名的变化能够归因于嵌入的变化，而非检索工作量的变化。

# %%
# 中文说明
# 领域专用嵌入 - 比较用于金融检索的嵌入模型。
"""Domain-Specific Embeddings - Compare embedding models for financial retrieval."""

import hashlib
import json
import os
import warnings
from collections import Counter
from pathlib import Path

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
MAX_QUERIES = 0  # 0 表示使用下方 FINANCIAL_QUERIES 中的所有查询
MAX_DOCUMENTS = 0  # 0 表示使用 DEFAULT_DOCUMENT_CAP
DEFAULT_DOCUMENT_CAP = 200  # 保留的段落数上限；语料库中的段落较少，因此不会触及该上限
USE_LOCAL_MODELS_ONLY = True
REQUIRE_GPU = True
SEED = 42
MODEL_REVISIONS = {
    "BAAI/bge-large-en-v1.5": "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
}
MODEL_QUERY_PREFIXES = {
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "sentence-transformers/all-MiniLM-L6-v2": "",
}
EXPECTED_INPUT_SHA256 = "d0d8021167f79c49e0a5a4420294c9ff2f3534e4c9eb10f580c3e3901fb4945b"

# %%
set_global_seeds(SEED)

if REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError("This production benchmark requires a CUDA-capable GPU.")
EMBEDDING_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# 显示文字：计算嵌入的设备：`{EMBEDDING_DEVICE}`
print(f"Embedding device: {EMBEDDING_DEVICE}")

# %% [markdown]
# `MAX_QUERIES` 和 `MAX_DOCUMENTS` 表示数量上限，而非实际数量。设为零时，本笔记本使用查询列表中的所有查询和语料库生成的全部文档，但文档数仍受 `DEFAULT_DOCUMENT_CAP` 限制。构建文档集和查询集时会分别打印实际数量，因为仅凭一个从未触及的上限，无法知道实际处理了多少数据。

# %%
DOCUMENT_CAP = MAX_DOCUMENTS if MAX_DOCUMENTS > 0 else DEFAULT_DOCUMENT_CAP
# 显示文字：查询数上限：    `{(MAX_QUERIES if MAX_QUERIES > 0 else 'none')}`
print(f"Query cap:    {MAX_QUERIES if MAX_QUERIES > 0 else 'none'}")
# 显示文字：文档数上限： `{DOCUMENT_CAP}`
print(f"Document cap: {DOCUMENT_CAP}")

# %% [markdown]
# <a id="1-the-passages-being-retrieved-over"></a>
#
# ## 1. 用于检索的段落
#
# 选取八个股票代码，取各自最新的 10-K 申报文件，将文本切成每段两句话。文本来自真实的申报文件，并非合成片段，因此其中的用词值得用嵌入来表示。根据 [`01_sec_filing_pipeline`](01_sec_filing_pipeline.ipynb) 的说明，这些文本大多取自各份申报文件中讨论供应商的部分。在这里，供应链查询能匹配的内容就比收入确认之类的查询更多，下文的得分也反映了这一点。
#
# 在计算任何嵌入之前，先用预先锁定的哈希值核验语料库。如果重新生成的语料库与原版不符，程序就会停止运行，以免所有结果在不知不觉中发生变化。


# %%
def sha256_file(path: Path) -> str:
    # 中文说明
    # 返回本地文件的 SHA-256 摘要。
    """Return the SHA-256 digest of a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# %%
input_path = (
    Path(os.getenv("ML4T_DATA_PATH", "data"))
    / "equities/fundamentals/10k/sp100/reference/all_10k_filings.parquet"
)
INPUT_SHA256 = sha256_file(input_path)
if INPUT_SHA256 != EXPECTED_INPUT_SHA256:
    raise RuntimeError(f"Unexpected 10-K corpus identity: {INPUT_SHA256}")
# 显示文字：输入文件的 SHA-256：`{INPUT_SHA256}`
print(f"Input SHA-256: {INPUT_SHA256}")

# %%
SAMPLE_SYMBOLS = ["AAPL", "MSFT", "AMZN", "JPM", "JNJ", "XOM", "BA", "ADBE"]
filings_df = (
    load_sec_filings(form_type="10-K", universe="sp100", symbols=SAMPLE_SYMBOLS)
    .sort(["filing_date", "symbol"], descending=[True, False])
    .unique(subset=["symbol"], keep="first")
    .sort("symbol")
)

chunks = []
for row in filings_df.iter_rows(named=True):
    symbol = row["symbol"]
    text = row["text"]
    if not text or len(text) < 200:
        continue
    # 按 "*. *" 边界分句，跳过残句，每两句组成一段。
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if len(s.strip()) > 40]
    for j in range(0, len(sentences) - 1, 2):
        chunk = ". ".join(sentences[j : j + 2]) + "."
        if 80 < len(chunk) < 600:
            chunks.append(f"[{symbol}] {chunk}")

# 只有切出的段落数超过上限时，才通过抽样将其减至上限。未超过上限时再抽样，只会打乱语料库的顺序，除此之外没有任何变化，看似做了选择，实际没有取舍。
if len(chunks) > DOCUMENT_CAP:
    rng = np.random.default_rng(SEED)
    keep = sorted(rng.choice(len(chunks), size=DOCUMENT_CAP, replace=False))
    FINANCIAL_DOCUMENTS = [chunks[i] for i in keep]
else:
    FINANCIAL_DOCUMENTS = list(chunks)

FINANCIAL_DOCUMENT_IDS = [
    hashlib.sha256(document.encode()).hexdigest() for document in FINANCIAL_DOCUMENTS
]
CORPUS_SHA256 = hashlib.sha256("\n".join(FINANCIAL_DOCUMENT_IDS).encode()).hexdigest()

# 显示文字：共切出 `{len(chunks)}` 个段落，来自 `{len(SAMPLE_SYMBOLS)}` 个股票代码
print(f"Chunked {len(chunks)} passages from {len(SAMPLE_SYMBOLS)} symbols")
# 显示文字：实际保留 `{len(FINANCIAL_DOCUMENTS)}` 个段落，上限为 `{DOCUMENT_CAP}`
print(f"Kept {len(FINANCIAL_DOCUMENTS)} against a cap of {DOCUMENT_CAP}")
# 显示文字：各股票代码的段落数：`{dict(sorted(Counter((d[1:d.index(']')] for d in chunks)).items()))}`
print(f"Passages per symbol: {dict(sorted(Counter(d[1 : d.index(']')] for d in chunks).items()))}")
# 显示文字：所选语料库的 SHA-256：`{CORPUS_SHA256}`
print(f"Selected corpus SHA-256: {CORPUS_SHA256}")
assert FINANCIAL_DOCUMENTS, "The filing slice did not produce any retrieval documents."
assert len(set(FINANCIAL_DOCUMENT_IDS)) == len(FINANCIAL_DOCUMENT_IDS)

# %% [markdown]
# 下文所有模型都按完全相同的顺序处理这份列表，因此得分差异来自嵌入本身。

# %%
FINANCIAL_QUERIES = [
    # 涉及产品、知识产权和合规的表述。
    ("What competitive threats does the company face from low-cost competitors?", "technical"),
    ("How does the company protect its intellectual property?", "technical"),
    ("What are the company's key product development strategies?", "technical"),
    ("Describe the company's approach to hardware and software integration", "technical"),
    ("What regulatory compliance requirements affect operations?", "technical"),
    # 涉及风险因素的表述。第一个查询问的正是截取语料时所依据的主题，解读风险类查询的结果时要记住这一点。
    ("What are the main risks to the company's supply chain?", "risk"),
    ("How does the company manage concentration risk in its customer base?", "risk"),
    ("What cybersecurity risks does the company disclose?", "risk"),
    ("How do currency fluctuations affect international operations?", "risk"),
    ("What legal proceedings or litigation risks exist?", "risk"),
    # 一般性业务表述，没有可用于匹配的专门术语。
    ("How large is the company's workforce?", "general"),
    ("What markets does the company operate in?", "general"),
    ("How does the company distribute its products?", "general"),
    ("What is the company's competitive position?", "general"),
    ("What recent acquisitions or divestitures has the company made?", "general"),
]

if MAX_QUERIES > 0:
    FINANCIAL_QUERIES = FINANCIAL_QUERIES[:MAX_QUERIES]

N_QUERIES = len(FINANCIAL_QUERIES)

queries_df = pl.DataFrame(
    {"query": [q[0] for q in FINANCIAL_QUERIES], "query_type": [q[1] for q in FINANCIAL_QUERIES]}
)
QUERY_SHA256 = hashlib.sha256(json.dumps(FINANCIAL_QUERIES, sort_keys=True).encode()).hexdigest()

# 显示文字：查询集：`{N_QUERIES}` 个查询
print(f"\nQuery set: {N_QUERIES} queries")
# 显示文字：查询集的 SHA-256：`{QUERY_SHA256}`
print(f"Query-set SHA-256: {QUERY_SHA256}")
queries_df.group_by("query_type").len()

# %% [markdown]
# 查询分为三类，每类五个。五个查询的样本量很小，因此后文的分组结果只能反映这五个查询的表现，不能视作该类查询的固有特征。第 5 节将结合具体数量再谈这一点。

# %% [markdown]
# <a id="2-embedding-model-implementations"></a>
#
# ## 2. 嵌入模型的实现
#
# 我们比较以下几种嵌入方案：
#
# | 模型类别 | 候选模型示例 | 说明 |
# |--------------|-------------------|-------|
# | 通用 API  | text-embedding-*  | 表现强劲的基线，托管服务 |
# | 金融 API  | 针对金融领域适配的 API 模型 | 面向特定领域，托管服务 |
# | 开放权重  | BGE / MiniLM / E5 类模型 | 可在本地控制，成本安排灵活 |

# %% [markdown]
# <a id="openai-embeddings"></a>
#
# ### OpenAI 嵌入
#
# 这项托管 API 服务提供高质量的通用嵌入。使用它需要设置环境变量 `OPENAI_API_KEY`。它提供了一个通用基线，用来判断针对金融领域的专门化是否有价值。


# %%
def get_openai_embeddings(texts: list, model: str = "text-embedding-3-small") -> np.ndarray | None:
    # 中文说明
    # 从 OpenAI API 获取嵌入。
    #
    # 如果 API 不可用，则返回 None。
    """
    Get embeddings from OpenAI API.

    Returns None if API unavailable.
    """
    import os

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        # 显示文字：未设置 OpenAI API 密钥，跳过 `{model}`
        print(f"  OpenAI API key not set - skipping {model}")
        return None

    try:
        from openai import OpenAI

        client = OpenAI()

        response = client.embeddings.create(input=texts, model=model)

        embeddings = np.array([item.embedding for item in response.data])
        print(f"  {model}: {embeddings.shape}")
        return embeddings

    except Exception as e:
        # 显示文字：`{model}` 出错：`{e}`
        print(f"  {model} error: {e}")
        return None


# %% [markdown]
# <a id="voyage-finance-embeddings"></a>
#
# ### Voyage 金融嵌入
#
# 这个领域专用嵌入候选模型适用于涉及 WACC、EBITDA、基点等金融术语的专业查询。
#
# 按随附配置运行时，该模型保持关闭。配置密钥后可以使用它；它是这里唯一直接用金融文本训练的候选模型，并非事后才针对金融文本做适配。


# %%
def get_voyage_embeddings(texts: list, model: str = "voyage-finance-2") -> np.ndarray | None:
    # 中文说明
    # 从 Voyage AI API 获取嵌入。
    #
    # voyage-finance-2 专门针对金融文本训练。
    """
    Get embeddings from Voyage AI API.

    voyage-finance-2 is specifically trained for financial text.
    """
    import os

    api_key = os.getenv("VOYAGE_API_KEY")
    if not api_key:
        # 显示文字：未设置 Voyage API 密钥，跳过 `{model}`
        print(f"  Voyage API key not set - skipping {model}")
        return None

    try:
        import voyageai

        client = voyageai.Client()
        result = client.embed(texts, model=model)

        embeddings = np.array(result.embeddings)
        print(f"  {model}: {embeddings.shape}")
        return embeddings

    except Exception as e:
        # 显示文字：`{model}` 出错：`{e}`
        print(f"  {model} error: {e}")
        return None


# %% [markdown]
# <a id="local-open-weight-embeddings"></a>
#
# ### 本地开放权重嵌入模型
#
# BGE-large 和 MiniLM 是公开的开放权重模型，这里锁定其版本，用作对照。FinE5 未列入本地候选模型，因为其官方仓库只发布了模型卡，没有提供运行所需的文件。FinE5 可通过单独的托管服务使用，因此读者不能指望通过 `from_pretrained()` 从 Hugging Face 下载该模型。


# %%
def get_sentence_transformer_embeddings(
    texts: list[str], model_name: str, input_type: str
) -> np.ndarray:
    # 中文说明
    # 使用 sentence-transformers 在本地免费获取嵌入。
    #
    # 本地候选模型必须参与评估，因此模型加载或编码一旦失败，就会抛出异常。
    """
    Get embeddings from sentence-transformers (local, free).

    Local candidates are mandatory, so any model-load or encoding failure raises.
    """
    warnings.filterwarnings(
        "ignore",
        message="'return' in a 'finally' block",
        category=SyntaxWarning,
    )
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_name,
        revision=MODEL_REVISIONS[model_name],
        device=EMBEDDING_DEVICE,
        local_files_only=True,
    )
    model_device = next(model.parameters()).device
    if REQUIRE_GPU and model_device.type != "cuda":
        raise RuntimeError(f"{model_name} parameters are on {model_device}, not CUDA.")

    prefix = MODEL_QUERY_PREFIXES[model_name] if input_type == "query" else ""
    model_inputs = [f"{prefix}{text}" for text in texts]
    embeddings = model.encode(model_inputs, show_progress_bar=False, normalize_embeddings=True)

    print(f"  {model_name} ({input_type}): {embeddings.shape}; parameters={model_device}")
    return embeddings


# %% [markdown]
# <a id="3-generate-embeddings-for-comparison"></a>
#
# ## 3. 生成用于比较的嵌入
#
# 依次使用各个模型处理文档和查询。由于训练方式不同，BGE-large 需要查询前缀，MiniLM 则不需要。这里已分别处理，无需读者自行添加。

# %%
# 显示文字：=== 正在生成文档嵌入 ===
print("=== Generating Document Embeddings ===\n")

document_embeddings = {}
query_embeddings = {}

# 默认使用两个可在本地运行的开源模型，以确保每次比较都会执行真实的检索任务。只有配置了相应的 API 密钥，才会加入通过 API 调用的候选模型。
MODELS: list = [
    (
        "bge-large",
        lambda texts, input_type: get_sentence_transformer_embeddings(
            texts, "BAAI/bge-large-en-v1.5", input_type
        ),
    ),
    (
        "minilm",
        lambda texts, input_type: get_sentence_transformer_embeddings(
            texts, "sentence-transformers/all-MiniLM-L6-v2", input_type
        ),
    ),
]

# %%
if not USE_LOCAL_MODELS_ONLY:
    if os.getenv("OPENAI_API_KEY"):
        MODELS.append(
            (
                "openai-small",
                lambda texts, _input_type: get_openai_embeddings(texts, "text-embedding-3-small"),
            )
        )
        MODELS.append(
            (
                "openai-large",
                lambda texts, _input_type: get_openai_embeddings(texts, "text-embedding-3-large"),
            )
        )
    if os.getenv("VOYAGE_API_KEY"):
        MODELS.append(
            (
                "voyage-finance",
                lambda texts, _input_type: get_voyage_embeddings(texts, "voyage-finance-2"),
            )
        )

# %%
# 显示文字：本次运行使用的模型：
print("Models in run:", [m[0] for m in MODELS])

# %% [markdown]
# <a id="embed-the-corpus-and-query-set"></a>
#
# ### 为语料库和查询集生成嵌入
#
# 每个候选模型处理的文档和查询都相同，因此得分差异来自嵌入本身。上面的输出列出了通过环境检查的候选模型，下文的得分就来自这些模型。

# %%
for model_name, embed_fn in MODELS:
    # 显示文字：正在使用 `{model_name}` 生成嵌入...
    print(f"Embedding with {model_name}...")

    # 生成文档嵌入
    doc_emb = embed_fn(FINANCIAL_DOCUMENTS, "document")
    if doc_emb is not None:
        document_embeddings[model_name] = doc_emb

    # 生成查询嵌入
    query_texts = [q[0] for q in FINANCIAL_QUERIES]
    query_emb = embed_fn(query_texts, "query")
    if query_emb is not None:
        query_embeddings[model_name] = query_emb

# 显示文字：已生成嵌入的模型：`{list(document_embeddings.keys())}`
print(f"\nModels with embeddings: {list(document_embeddings.keys())}")
required_local_models = {"bge-large", "minilm"}
missing_local_models = required_local_models - document_embeddings.keys()
if missing_local_models:
    raise RuntimeError(f"Missing required local embedding results: {missing_local_models}")

# %% [markdown]
# 缺少密钥只会缩小候选模型范围，没有其他影响。两个本地模型都必须参与比较，只要缺少其中一个就会抛出异常，以免比较在没有提示的情况下只剩一个模型。

# %% [markdown]
# <a id="4-scoring-the-retrieval-and-what-the-score-is-against"></a>
#
# ## 4. 如何为检索结果评分，评分以什么为参照
#
# 评估检索质量，需要将检索结果与一组被判定为正确答案的文档进行比较。这个语料库没有人工标注，因此本笔记本根据词项重合情况构建这样一组文档，再衡量检索结果与之相符的程度：
#
# - **余弦相似度**用于按文档与查询的相似程度排序。
# - **Precision@k** 统计前 k 篇文档中有多少篇属于代理规则选出的集合。
# - **平均倒数排名**衡量该集合中的文档最早出现在多靠前的位置。
#
# 薄弱之处在于代理规则。构建代理规则的小节会先量化它的局限，再用它给模型评分。此后的每个数字都应解读为检索结果与词项重合规则的一致程度，不能直接解读为检索质量。

# %% [markdown]
# <a id="cosine-similarity"></a>
#
# ### 余弦相似度
#
# 每个模型对应一个查询与文档的相似度矩阵。两个模型返回的都已经是单位向量，因此下面的归一化只是出于保险，并不会改变向量。


# %%
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # 中文说明
    # 计算查询嵌入与文档嵌入之间的余弦相似度矩阵。
    """Compute cosine similarity matrix between query and document embeddings."""
    # 归一化
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)

    # 计算相似度
    return np.dot(a_norm, b_norm.T)


# %% [markdown]
# <a id="the-proxy-labels-and-the-pool-they-are-drawn-from"></a>
#
# ### 代理标签及其候选文档池
#
# 先从查询中去掉停用词，再统计余下的词项有多少出现在每篇文档中，将得分最高的三篇文档标为相关。
#
# 这条规则有两个特点，决定了该如何解读下文的所有结果。第一，它偏重对查询词项的字面覆盖，因此检索器能靠词项匹配得分，却无法因识别出同义改写而得分，而识别同义改写恰恰是嵌入本应带来的能力。
#
# 第二，只有得分有别时，“得分最高的三篇”才能单凭分数排出来。重合词项数是一个不大的整数，因此排名第三的文档往往与许多其他文档同分，这时由文档文本的哈希值决定谁获得标签。下面的代码单元直接衡量这种情况：对于每个查询，记录第三个标签对应的词项重合得分，以及语料库中有多少篇文档得到同样的分数。


# %%
STOPWORDS = {
    "what",
    "is",
    "the",
    "how",
    "are",
    "does",
    "explain",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "for",
    "has",
    "have",
    "been",
}


def get_relevance_labels(query: str, documents: list[str], document_ids: list[str]) -> list[bool]:
    # 中文说明
    # 将与查询重合词项最多的三篇文档标为相关。
    #
    # 同分时按文档 ID 排序，因此标签集合与文档在语料库中的顺序无关。没有词项重合的文档一律不标记，所以匹配文档不足三篇的查询，其正例也不足三个。
    """Label the three documents with the highest query-term overlap as relevant.

    Ties break on the document id, so the label set does not depend on corpus
    order. Documents with no overlap are never labelled, so a query matching
    fewer than three documents gets fewer than three positives.
    """
    query_terms = [w.lower().strip("?.,") for w in query.split() if w.lower() not in STOPWORDS]

    if len(documents) != len(document_ids):
        raise ValueError("documents and document_ids must have the same length")
    overlap = [sum(1 for term in query_terms if term in doc.lower()) for doc in documents]
    positive = [index for index, score in enumerate(overlap) if score > 0]
    ranked = sorted(positive, key=lambda index: (-overlap[index], document_ids[index]))[:3]
    return [index in ranked for index in range(len(documents))]


# %%
for query, _query_type in FINANCIAL_QUERIES:
    if not any(get_relevance_labels(query, FINANCIAL_DOCUMENTS, FINANCIAL_DOCUMENT_IDS)):
        raise ValueError(f"No lexical-proxy positive document for query: {query}")


# %%
def overlap_scores(query: str, documents: list[str]) -> list[int]:
    # 中文说明
    # 统计每篇文档与查询重合的词项数，分配标签时按此数量排序。
    """Query-term overlap count for every document, the quantity the labels rank on."""
    terms = [w.lower().strip("?.,") for w in query.split() if w.lower() not in STOPWORDS]
    return [sum(1 for term in terms if term in doc.lower()) for doc in documents]


def cutoff_and_ties(
    query: str, documents: list[str], document_ids: list[str]
) -> tuple[int, int, int]:
    # 中文说明
    # 最后一个标签对应的词项重合得分、同分文档数，以及这些文档中获得标签的数量。
    """Overlap score of the last label, how many documents share it, how many of those got a label."""
    scores = overlap_scores(query, documents)
    labelled = [
        i for i, keep in enumerate(get_relevance_labels(query, documents, document_ids)) if keep
    ]
    cutoff = min(scores[i] for i in labelled)
    tied = sum(1 for score in scores if score == cutoff)
    labelled_at_cutoff = sum(1 for i in labelled if scores[i] == cutoff)
    return cutoff, tied, labelled_at_cutoff


cutoffs = [
    cutoff_and_ties(q, FINANCIAL_DOCUMENTS, FINANCIAL_DOCUMENT_IDS) for q, _ in FINANCIAL_QUERIES
]
proxy_ties = (
    pl.DataFrame(
        {
            "query_type": [t for _, t in FINANCIAL_QUERIES],
            "query": [q for q, _ in FINANCIAL_QUERIES],
            "cutoff_overlap": [c for c, _, _ in cutoffs],
            "tied_at_cutoff": [t for _, t, _ in cutoffs],
            "labels_from_tie": [n for _, _, n in cutoffs],
        }
    )
    .with_columns(
        (pl.col("tied_at_cutoff") - pl.col("labels_from_tie")).alias("tied_but_unlabelled")
    )
    .sort("tied_but_unlabelled", descending=True)
)
proxy_ties.with_columns(pl.col("query").str.slice(0, 44))

# %% [markdown]
# `cutoff_overlap` 是已标记文档中最低的词项重合得分。`tied_at_cutoff` 统计语料库中得到这一分数的全部文档，`labels_from_tie` 表示三个标签中有多少个分给了这些文档，`tied_but_unlabelled` 表示剩余的文档数。这些文档与获得标签的文档得分完全相同，却因为同分时按文档文本的哈希值取舍而没有获得标签。
#
# 检索器即使返回这些文档也得不到分数。当最后一列高达几十篇时，哪些文档刚好能入选已不是相关性判断的问题，而像是抛硬币，检索器必须恰好猜中结果。
#
# 注意，这里没有衡量查询用词有多常见。在这个语料库中，与最多文档有词项重合的那个查询，其标签的任意性反而属于最低之列，因为只有少数文档能达到获得标签所需的分数。


# %% [markdown]
# ### Precision@k
#
# 该指标表示检索结果前 k 篇文档中带有代理标签的比例。并非每个 k 对应的上限都是 1：每个查询最多只有三篇带标签的文档，因此无论检索效果多好，Precision@5 都不可能超过五分之三。P@3 和 P@5 的量尺由此不同，数值从前者到后者降低是计算方式所致，并不表示检索效果下降。


# %%
def stable_rank_indices(similarities: np.ndarray, document_ids: list[str]) -> list[int]:
    # 中文说明
    # 按得分降序排列，同分时按固定不变的文档标识排序。
    """Rank scores descending with immutable document identity as the tie-break."""
    return sorted(
        range(len(similarities)),
        key=lambda index: (-float(similarities[index]), document_ids[index]),
    )


# %% [markdown]
# 计算 Precision@k 时使用这一稳定排序规则。


# %%
def compute_precision_at_k(
    similarities: np.ndarray, relevance: list, document_ids: list[str], k: int = 3
) -> float:
    # 中文说明
    # 计算单个查询的 Precision@k。
    """Compute Precision@k for a single query."""
    top_k_indices = stable_rank_indices(similarities, document_ids)[:k]
    top_k_relevant = sum(relevance[i] for i in top_k_indices)
    return top_k_relevant / k


# %% [markdown]
# <a id="mean-reciprocal-rank"></a>
#
# ### 平均倒数排名
#
# 对每个查询，取第一篇带标签文档的排名倒数，再对所有查询求平均值。当每个查询的第一条结果都带有标签时，该指标达到 1。与 Precision@k 不同，它的上限不取决于 k。


# %%
def compute_mrr(similarities: np.ndarray, relevance: list, document_ids: list[str]) -> float:
    # 中文说明
    # 计算单个查询的平均倒数排名。
    """Compute Mean Reciprocal Rank for a single query."""
    ranked_indices = stable_rank_indices(similarities, document_ids)
    for rank, idx in enumerate(ranked_indices, 1):
        if relevance[idx]:
            return 1.0 / rank
    return 0.0


# %%
# 显示文字：=== 正在计算检索指标 ===
print("=== Computing Retrieval Metrics ===\n")

results = []

for model_name in document_embeddings:
    if model_name not in query_embeddings:
        continue

    doc_emb = document_embeddings[model_name]
    q_emb = query_embeddings[model_name]

    # 计算相似度矩阵
    sim_matrix = cosine_similarity(q_emb, doc_emb)

    # 逐个评估查询
    for i, (query, query_type) in enumerate(FINANCIAL_QUERIES):
        relevance = get_relevance_labels(query, FINANCIAL_DOCUMENTS, FINANCIAL_DOCUMENT_IDS)

        p_at_1 = compute_precision_at_k(sim_matrix[i], relevance, FINANCIAL_DOCUMENT_IDS, k=1)
        p_at_3 = compute_precision_at_k(sim_matrix[i], relevance, FINANCIAL_DOCUMENT_IDS, k=3)
        p_at_5 = compute_precision_at_k(sim_matrix[i], relevance, FINANCIAL_DOCUMENT_IDS, k=5)
        mrr = compute_mrr(sim_matrix[i], relevance, FINANCIAL_DOCUMENT_IDS)

        results.append(
            {
                "model": model_name,
                "query": query[:50] + "..." if len(query) > 50 else query,
                "query_type": query_type,
                "precision_at_1": p_at_1,
                "precision_at_3": p_at_3,
                "precision_at_5": p_at_5,
                "mrr": mrr,
                "n_relevant": sum(relevance),
            }
        )

results_df = pl.DataFrame(results)
# 显示文字：已评估 `{len(results)}` 个查询与模型的组合
print(f"Evaluated {len(results)} query-model combinations")

# %% [markdown]
# 共三十行：两个模型分别处理十五个查询，对同一查询均依据相同的标签评分。

# %% [markdown]
# <a id="5-results"></a>
#
# ## 5. 结果
#
# 先看两种汇总结果，再看它们背后的文档数。这些汇总结果能否支持任何结论，取决于实际的文档数。

# %%
if len(results) == 0:
    raise RuntimeError(
        "No embedding model produced results. Install sentence-transformers "
        "or enable a configured managed embedding service and re-run."
    )

# %%
# 按模型汇总
model_summary = (
    results_df.group_by("model")
    .agg(
        pl.col("precision_at_1").mean().alias("avg_p@1"),
        pl.col("precision_at_3").mean().alias("avg_p@3"),
        pl.col("precision_at_5").mean().alias("avg_p@5"),
        pl.col("mrr").mean().alias("avg_mrr"),
    )
    .sort(["avg_mrr", "model"], descending=[True, False])
)

# 显示文字：=== 模型比较（总体） ===
print("=== Model Comparison (Overall) ===\n")
model_summary

# %% [markdown]
# 解读 `avg_p@5` 时，应以五分之三为上限，而非一。

# %%
# 按模型和查询类别汇总
type_summary = (
    results_df.group_by(["model", "query_type"])
    .agg(
        pl.col("precision_at_3").mean().alias("avg_p@3"),
        pl.col("mrr").mean().alias("avg_mrr"),
    )
    .sort(["query_type", "avg_mrr", "model"], descending=[False, True, False])
)

# 显示文字：=== 按查询类别比较模型 ===
print("\n=== Model Comparison by Query Type ===\n")
type_summary

# %% [markdown]
# <a id="the-same-difference-counted-in-documents"></a>
#
# ### 用文档数看同一个差距
#
# 在十五个查询上比较两个模型，百分比差距看似很大，实际可能只差几篇文档。在据此给模型排名之前，先把它换算回文档数。

# %%
top3_hits = (
    results_df.with_columns((pl.col("precision_at_3") * 3).round().cast(pl.Int64).alias("hits"))
    .group_by("model")
    .agg(pl.col("hits").sum().alias("top3_hits"))
    .sort("top3_hits", descending=True)
)
available = int(
    sum(
        min(
            sum(get_relevance_labels(q, FINANCIAL_DOCUMENTS, FINANCIAL_DOCUMENT_IDS)),
            3,
        )
        for q, _ in FINANCIAL_QUERIES
    )
)
lead, trail = top3_hits.row(0, named=True), top3_hits.row(-1, named=True)
hit_gap = lead["top3_hits"] - trail["top3_hits"]
p3 = dict(zip(model_summary["model"], model_summary["avg_p@3"], strict=True))
relative_gap = (p3[lead["model"]] - p3[trail["model"]]) / max(p3[trail["model"]], 1e-9)

display(
    Markdown(f"""
Across all {N_QUERIES} queries there are **{available}** proxy-labelled documents that a
top-3 could contain. `{lead["model"]}` retrieves **{lead["top3_hits"]}** of them and
`{trail["model"]}` retrieves **{trail["top3_hits"]}**, a gap of
**{hit_gap}** document{"" if hit_gap == 1 else "s"}.

The same gap as a ratio of the two Precision@3 averages
({p3[lead["model"]]:.1%} against {p3[trail["model"]]:.1%}) is
**{relative_gap:+.1%}**, which is the form it takes in a benchmark table. Both numbers
describe {hit_gap} document{"" if hit_gap == 1 else "s"} out of {available}, over
{len(FINANCIAL_DOCUMENTS)} passages, and a run on a different set of symbols could order the
models the other way.
"""),
)

# %% [markdown]
# <a id="6-the-comparison-as-a-chart"></a>
#
# ## 6. 用图表比较模型
#
# 左图是总体 Precision@3，右图是按查询类别分组的 MRR。两图的纵轴上限均为 1，方便对照指标可达到的上限解读柱高，而不只是比较各柱的相对高度。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Precision@3, all queries", "MRR by query register"),
    horizontal_spacing=0.15,
)
fig.add_trace(
    go.Bar(
        x=model_summary["model"].to_list(),
        y=model_summary["avg_p@3"].to_list(),
        marker_color=COLORS["blue"],
        text=[f"{v:.1%}" for v in model_summary["avg_p@3"].to_list()],
        textposition="outside",
        showlegend=False,
    ),
    row=1,
    col=1,
)

query_types = sorted(type_summary["query_type"].unique().to_list())
query_colors = dict(zip(query_types, ml4t_palette(len(query_types), categorical=True), strict=True))
for qtype in query_types:
    subset = type_summary.filter(pl.col("query_type") == qtype).sort("model")
    fig.add_trace(
        go.Bar(
            name=qtype,
            x=subset["model"].to_list(),
            y=subset["avg_mrr"].to_list(),
            text=[f"{v:.2f}" for v in subset["avg_mrr"].to_list()],
            textposition="outside",
            marker_color=query_colors[qtype],
        ),
        row=1,
        col=2,
    )

# 显示文字：各模型与词项重合规则的一致程度：总体及按查询类别分组的结果
fig.update_layout(
    title="Lexical-proxy agreement by model, overall and by query register",
    height=440,
    showlegend=True,
    legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
    margin=dict(t=110, b=85),
)
fig.update_yaxes(title_text="Precision@3", range=[0, 1], row=1, col=1)
fig.update_yaxes(title_text="MRR", range=[0, 1], row=1, col=2)
# 显示文字：两幅柱状图的纵轴范围均为零到一。左图展示两个模型的 Precision@3，两根柱子的高度接近，都在纵轴的五分之一左右。右图展示各模型在三类查询上的平均倒数排名。对 bge-large，风险类最高，技术类次之，一般类明显最低。minilm 在三类查询上的高低顺序相同，数值普遍更低，只有一般类略高于 bge-large。
show_plotly_with_alt(
    fig,
    "Two bar panels, both on a scale running from zero to one. Left: Precision@3 for the two "
    "models, with bars around a fifth of the way up the axis and near enough the same height "
    "as each other. Right: mean reciprocal rank split into three query registers for each "
    "model. Within bge-large the risk register stands highest, technical next and general "
    "lowest by a wide margin; minilm repeats that order at lower values, except on the "
    "general register, where minilm stands slightly above bge-large.",
)

# %% [markdown]
# 右图的每根柱子都是五个查询的平均值，因此同一类别内两个模型的先后只取决于少数几篇文档。按类别展示结果，是为了说明一个总体指标可能掩盖排名反转，不能据此给模型逐类排名。

# %% [markdown]
# <a id="7-what-this-evaluation-can-and-cannot-decide"></a>
#
# ## 7. 这项评估能确定什么，不能确定什么
#
# <a id="what-it-decides"></a>
#
# ### 能确定什么
#
# 它能确定这条流程可以正常运行：两个嵌入维度不同的模型都能从锁定的版本加载，在同一设备上为同一语料库生成嵌入，并输出可用于计算指标的排名。选模型之前就值得先跑通这部分，因为读者针对自己的语料库需要重建的正是这条流程。
#
# <a id="what-it-does-not-decide"></a>
#
# ### 不能确定什么
#
# 它不能确定该部署哪个模型。原因见上文的文档数以及代理标签一节中统计同分情况的那一列：两个模型只差一篇文档，而且对于其中若干查询，评分所用的标签最终由同分排序规则决定，查询本身无法决定哪些文档应当入选。
#
# <a id="what-would-decide-it"></a>
#
# ### 怎样才能作出选择
#
# 需要从分析师实际提出的问题中选取查询，由人工判断文档相关性。查询集应足够大，使两个模型的差距能超过一篇文档。还需要在相同的工作负载下测量延迟和成本，因为检索效果只好一点、成本却高出十倍的嵌入模型并不更好。语料库也要按生产环境中的方式截取：这里截取的是提及供应商处前后的文本，第一节已说明这为何会影响结果。

# %%
best_model = model_summary.row(0, named=True)
baseline_model = model_summary.row(-1, named=True)

# 显示文字：=== 本次运行结果与词项重合规则的一致程度 ===
print("=== Lexical-proxy agreement, this run ===\n")
for row in model_summary.iter_rows(named=True):
    # 显示文字：`{row['model']:<12}` P@1 `{row['avg_p@1']:.3f}`  P@3 `{row['avg_p@3']:.3f}`  P@5 `{row['avg_p@5']:.3f}`（上限 0.600）  MRR `{row['avg_mrr']:.3f}`
    print(
        f"{row['model']:<12} P@1 {row['avg_p@1']:.3f}  P@3 {row['avg_p@3']:.3f}  "
        f"P@5 {row['avg_p@5']:.3f} (ceiling 0.600)  MRR {row['avg_mrr']:.3f}"
    )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 下文所有数字均直接取自本次运行结果，没有预先写入正文。

# %%
slice_leaders = (
    type_summary.sort(["query_type", "avg_mrr", "model"], descending=[False, True, False])
    .group_by("query_type", maintain_order=True)
    .first()
)
leader_text = ", ".join(
    f"{row['query_type']}: {row['model']} at {row['avg_mrr']:.2f}"
    for row in slice_leaders.iter_rows(named=True)
)
worst_tie = proxy_ties.row(0, named=True)
tie_threshold = 8
arbitrary = proxy_ties.filter(pl.col("tied_but_unlabelled") >= tie_threshold).height
per_register = queries_df.group_by("query_type").len().sort("len")["len"].unique().sort().to_list()
register_count = (
    f"{per_register[0]}" if len(per_register) == 1 else f"{per_register[0]} to {per_register[-1]}"
)

display(
    Markdown(
        f"""
1. **The two models are separated by {hit_gap} document{"" if hit_gap == 1 else "s"}.**
   `{lead["model"]}` puts {lead["top3_hits"]} proxy-labelled documents into a top-3 and
   `{trail["model"]}` puts {trail["top3_hits"]}, out of {available} available. The
   Precision@3 averages for the same two models, {p3[lead["model"]]:.1%} against
   {p3[trail["model"]]:.1%}, are that fact in a form that looks larger than it is.
2. **Some of the labels are decided by a hash, not by the query.** In {arbitrary} of the
   {N_QUERIES} queries there are {tie_threshold} or more documents that score exactly as
   well as a label the rule awarded and did not get one. The worst,
   "{worst_tie["query"]}", cuts off at an overlap of {worst_tie["cutoff_overlap"]}:
   {worst_tie["tied_at_cutoff"]} documents reach it, {worst_tie["labels_from_tie"]} of the
   three labels come out of that tie, and the other {worst_tie["tied_but_unlabelled"]} score
   nothing for a retriever that returns them.
3. **Precision@5 has a lower ceiling than Precision@3.** With three labels per query it
   cannot exceed three in five, so a P@5 below a P@3 is arithmetic rather than a decline in
   retrieval.
4. **The registers do not agree on an ordering.** Highest MRR by register:
   {leader_text}. Each of those averages {register_count} queries, which is enough to show
   that one aggregate can hide a reversal and not enough to say which model owns a
   register.
5. **The run is reproducible and costs nothing.** Pinned BGE-large and MiniLM revisions, a
   hashed corpus and query set, one GPU, no managed API. That is what makes it worth
   rebuilding against labels that mean something.
"""
    )
)

# %%
completion_record = {
    "input_sha256": INPUT_SHA256,
    "selected_corpus_sha256": CORPUS_SHA256,
    "query_sha256": QUERY_SHA256,
    "documents": len(FINANCIAL_DOCUMENTS),
    "queries": len(FINANCIAL_QUERIES),
    "models": sorted(document_embeddings),
    "model_revisions": MODEL_REVISIONS,
    "device": EMBEDDING_DEVICE,
    "results": model_summary.to_dicts(),
}
print(f"COMPLETION_RECORD={json.dumps(completion_record, sort_keys=True)}")

# %% [markdown]
# **下一步**：[`03_hybrid_retrieval`](03_hybrid_retrieval.ipynb) 通过倒数排名融合，将这些嵌入的检索结果与 BM25 关键词检索结果相结合，并依据同类代理规则为融合后的排名评分。
