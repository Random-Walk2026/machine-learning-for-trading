<a id="financial-news-archives"></a>

# 财经新闻档案

本目录的两套新闻语料均通过 Hugging Face Hub 分发，用于情感分析、从文本构造信号，以及检验新闻与收益率关系的实验。

| 数据集 | 记录数 | 覆盖时间 | 磁盘占用 | 来源 |
| ----------------------- | -------------------------------------------- | ---------- | ------ | --------------------------------------------------- |
| FNSPID | 15.7M 条标题，涉及 4,775 家标普 500 指数成分公司 | 1999-2023 | 1M 条样本约 50 MB；全量约 3 GB | Hugging Face 上的 `Zihan1004/FNSPID` |
| 彭博新闻档案 | 约 470k 条新闻记录，另附结构化金融数据 | 2006-2013 | 约 940 MB | Hugging Face 镜像档案 |

二者都是 Hugging Face 上的公开数据集，**无须 API 密钥**。使用免费的 Hugging Face 账户登录（`huggingface-cli login`）可提高下载速度和可靠性。

## FNSPID

这个大型财经新闻数据集将新闻标题与股票代码对应起来。第 10 章用它构建新闻情感特征，并开展收益归因实验。

- **来源与引用**：Zhao 等，《FNSPID：综合性金融新闻时间序列数据集》（FNSPID: A Comprehensive Financial News Dataset in Time Series），*arXiv:2402.06698*（2024）。GitHub：https://github.com/Zdong104/FNSPID_Financial_News_Dataset.
- **许可**：Hugging Face 数据集页面列出的许可证是 `cc-by-4.0`。只要注明 FNSPID 论文出处，即可免费用于包括商业用途在内的各种目的。
- **磁盘占用**：默认的 1M 条样本约占 50 MB；全量数据约占 3 GB。
- **运行时间**：下载 1M 条样本约需 30 秒；全量下载约需 10 分钟。

<a id="download"></a>

### 下载

```bash
# 1M sample (default, recommended — ~50 MB)
uv run python data/alternative/news/fnspid_download.py

# Larger samples
uv run python data/alternative/news/fnspid_download.py --sample 2000000
uv run python data/alternative/news/fnspid_download.py --sample 0   # full ~15.7M rows

# Preview
uv run python data/alternative/news/fnspid_download.py --dry-run
```

<!-- ml4t-zh-fence:daf8b82ee744b5f2 -->
**代码注释（中文对照）**

- 第 1 行：1M 条样本（默认，也是推荐选项，约 50 MB）
- 第 4 行：较大规模的样本
- 第 6 行：全量数据约 15.7M 行
- 第 8 行：预览
<!-- /ml4t-zh-fence -->

输出目录为 `$ML4T_DATA_PATH/alternative/news/fnspid/`：

```
fnspid_1000k.parquet      # 1M sample (default)
fnspid_2000k.parquet      # when --sample 2000000 is used
fnspid_full.parquet       # --sample 0
```

<!-- ml4t-zh-fence:d025abd5371262ce -->
**围栏内容（中文对照）**

```text
fnspid_1000k.parquet      # 1M 条样本（默认）
fnspid_2000k.parquet      # 指定 --sample 2000000 时生成
fnspid_full.parquet       # --sample 0
```
<!-- /ml4t-zh-fence -->

<a id="loading"></a>

### 加载

```python
from data import load_fnspid

news = load_fnspid()                                               # newest sample on disk
aapl = load_fnspid(symbols=["AAPL", "MSFT"],
                   start_date="2020-01-01", end_date="2023-12-31")
```

<!-- ml4t-zh-fence:21dfa6f033603a15 -->
**代码注释（中文对照）**

- 第 3 行：磁盘上最新的样本
<!-- /ml4t-zh-fence -->

数据列为 `symbol`、`timestamp`、`title`、`body`、`source` 和 `url`。

<a id="consumers"></a>

### 使用该数据的示例

- **第 10 章**：`07_news_return_signals.py`、`08_text_feature_evaluation.py`。

<a id="bloomberg-news-archive"></a>

## 彭博新闻档案

档案将彭博新闻的标题、正文与结构化金融时间序列汇集在一起，通过 Hugging Face 上的镜像分发。它用作辅助语料，供情感分析、主题分析实验和跨数据集稳健性检验使用。

- **来源**：Hugging Face 上的彭博档案镜像。
- **许可**：新闻原文的版权归彭博所有。镜像档案按 Hugging Face 条款分发，**仅供研究使用**，禁止商业再分发。凡超出个人学习范围的用途，请先查阅 Hugging Face 上的数据集说明卡。
- **磁盘占用**：总计约 940 MB，其中新闻约 460 MB，结构化数据约 480 MB。
- **运行时间**：约 3-5 分钟。

<a id="download-1"></a>

### 下载

```bash
uv run python data/alternative/news/bloomberg_download.py
```

输出目录为 `$ML4T_DATA_PATH/alternative/news/bloomberg/`：

```
bloomberg_news.parquet                   # headline + body corpus (~460 MB)
bloomberg_financial_data.parquet.gzip    # structured financial fields (~480 MB)
.cache/huggingface/download/             # HF download staging (safe to wipe)
```

<!-- ml4t-zh-fence:85343a31a49f0446 -->
**围栏内容（中文对照）**

```text
bloomberg_news.parquet                   # 新闻标题和正文语料（约 460 MB）
bloomberg_financial_data.parquet.gzip    # 结构化金融字段（约 480 MB）
.cache/huggingface/download/             # HF 下载暂存区（可安全清理）
```
<!-- /ml4t-zh-fence -->

<a id="loading-1"></a>

### 加载

```python
from data import load_bloomberg_news
df = load_bloomberg_news(start_date="2010-01-01", end_date="2013-12-31")
```

加载函数读取 ``bloomberg_news.parquet``（含标题与正文的语料），并将文章发布时间统一返回为 ``timestamp``。需要结构化金融数据时，仍须直接读取相应文件。彭博语料是 FNSPID 的补充，构建新流程时优先使用 ``load_fnspid()``。

<a id="consumers-1"></a>

### 使用该数据的示例

- **第 22 章**：比较 ESG 研究中的检索增强生成与模型微调（``06_esg_rag_vs_finetune.py``）。
