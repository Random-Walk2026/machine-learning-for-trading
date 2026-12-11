<a id="chapter-10-text-feature-engineering"></a>

# 第 10 章　文本特征工程（Chapter 10: Text Feature Engineering）

本章从词典、词袋和 TF-IDF 讲起。正是这些基准方法，让大规模分析金融文本成为可能。它们速度快、容易解释，也容易适应特定领域，至今仍有用处。但现代交易还需要理解上下文、近义关系和否定表达，并辨别同一词在不同用法中的含义，这些都超出了基准方法的能力。

<a id="learning-objectives"></a>

## 学习目标

- 比较词汇特征、静态嵌入、序列模型和 Transformer，辨别各种表示保留和丢失了哪些信息。
- 解释 Transformer 的自注意力如何产生上下文嵌入，以及这种表示为何能处理早期自然语言处理方法面临的一词多义、长距离依赖等问题。
- 将预训练模型检查点、按需进行的领域适配和针对具体任务的微调结合起来，完成金融文本分类或信息抽取。
- 设计情绪、叙事意外程度或结构化事件信号等文本特征。时间戳、模型训练截止日和聚合规则都须符合决策时点的信息边界。
- 结合预测期限、数据覆盖和事件时间对齐来评估文本信号，不能仅凭基准测试准确率下结论。
- 上线前，利用词元级归因等诊断手段审查和调试 NLP 特征，并对其进行压力测试。

<a id="sections"></a>

## 章节内容

<a id="101-lexical-and-statistical-models"></a>

### 10.1 词汇模型与统计模型

本节介绍使大规模金融文本分析成为可能的三种基准方法：词典、词袋和 TF-IDF。它们速度快、容易解释、易于适配金融领域，因此仍有价值。但它们无法表示上下文、近义关系和否定表达，也无法识别词义怎样随用法而变，单靠它们还不足以满足现代交易研究。

- [`03_sentiment_evolution`](03_sentiment_evolution.ipynb) — 在同一项情绪分析任务上比较三代文本特征：基于计数的词典、静态嵌入和微调后的编码器。由于模型检查点已有自己的训练数据，这次比较并非严格的受控实验。需要 `ml4t-py312` 镜像，数据来自 Financial PhraseBank。

<a id="102-static-embeddings"></a>

### 10.2 静态嵌入

从词频统计迈向现代表示学习的第一大步，是利用共现关系学习稠密的语义表示。同样的思路也能走出文本领域，例如从投资组合持仓学习资产嵌入。不过静态嵌入仍是中间阶段：金融语境经常改变词义，每个词只用一个向量并不足够。

- [`01_word2vec_training`](01_word2vec_training.ipynb) — 用 Financial PhraseBank 中的金融句子从头训练 Word2Vec，观察用相邻词定义一个词能捕捉什么，又会遗漏什么。需要 `ml4t-py312` 镜像。
- [`02_asset_embeddings`](02_asset_embeddings.ipynb) — 把同一个 skip-gram 训练目标用于投资组合：将一份 13F 持仓清单看作文档，将一个股票代码看作一个词。使用 13F 机构持仓数据，需要 `ml4t-py312` 镜像，在 CPU 上约需六分钟。

<a id="103-sequential-models"></a>

### 10.3 序列模型

在静态嵌入与 Transformer 之间，RNN 和 LSTM 构成了重要的过渡。本节解释它们解决了什么、有哪些问题未能解决，以及研究者为何转向其他架构。当长距离依赖、顺序计算和扩大模型规模成为瓶颈时，Transformer 式的注意力就从一项值得探索的技术发展为实践中的常用方案。

<a id="104-transformers"></a>

### 10.4 Transformer 模型

本节集中讨论模型架构，涵盖自注意力、多头注意力、位置编码、BERT 类编码器、金融领域专用的模型检查点，以及领域适配、微调和模型选择对实际应用的影响。由此，读者可以从 NLP 方法的发展历程过渡到当代工具，理解金融文本分类、嵌入生成以及基于表示学习的特征工程如何实现。

- [`04_bert_finetuning`](04_bert_finetuning.ipynb) — 用 Financial PhraseBank 对预训练编码器进行句子分类微调，并核查微调开始之前，该检查点已经见过哪些数据。
- [`05_financial_ner_finetuning`](05_financial_ner_finetuning.ipynb) — 用模板生成的实体语料做命名实体识别，把任务表述为文本片段标注。评分对象是实体片段的边界，而非整句话。
- [`06_finbert_cross_dataset`](06_finbert_cross_dataset.ipynb) — 在 FinMarBa 数据集上评估模型。这里的标签定义与模型训练时采用的定义不同，第二个数据集中的一个字段有助于解释评分为何下降。

<a id="105-the-modern-feature-extraction-workflow"></a>

### 10.5 现代文本特征提取流程

本节是本章的实践重点。再好的文本模型，要成为可交易信号，也必须使时间戳、实体匹配、资料修订、聚合规则、模型训练截止日和评估流程都严格遵守决策时点的信息边界。本节把表示模型与具体特征联系起来，包括情绪、叙事意外程度、主题暴露、结构化事件抽取和可解释的诊断指标。这样，NLP 才能从基准测试走向适合系统化交易的研究与生产流程。

- [`07_news_return_signals`](07_news_return_signals.ipynb) — 将 FNSPID 新闻文本转换为带日期的因子：计算情绪，根据 Bhargava 等人（2023）的方法衡量叙事意外程度，再通过聚合规则为每个因子确定可用于决策的时间戳。
- [`08_text_feature_evaluation`](08_text_feature_evaluation.ipynb) — 读取 Notebook 07 的输出，通过日度信息系数、多空收益序列及覆盖情况，检验信号能否预测收益。这和检验信号的构建过程是否合理是两个问题。
- [`09_filing_text_signals`](09_filing_text_signals.ipynb) — 用信息密集的申报文本取代新闻标题。利用 SEC 10-Q 管理层讨论与分析（MD&A）面板，对标普 500 公司 10-Q 申报材料的 MD&A 逐句评分，以提交日期为时间锚点。在 GPU 上约需七分钟。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 10_text_feature_engineering/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "10_text_feature_engineering"
```

<a id="docker-image-split-chapter-specific"></a>

### 本章各 Notebook 所需的 Docker 镜像

有三个 Notebook 需要 `ml4t-py312` 镜像，因为 `gensim` 没有适配 Python 3.14 的 wheel 安装包。

```bash
docker compose --profile py312 run --rm py312 \
  python 10_text_feature_engineering/01_word2vec_training.py
```

| Notebook | 镜像 |
|---|---|
| `01_word2vec_training` | `ml4t-py312`（使用 gensim 的 Word2Vec） |
| `02_asset_embeddings` | `ml4t-py312`（使用 gensim 的 Word2Vec） |
| `03_sentiment_evolution` | `ml4t-py312`（使用 gensim 的 GloVe 加载器） |
| `04_bert_finetuning` | `ml4t-gpu`（建议使用支持 GPU 的 PyTorch） |
| `05_financial_ner_finetuning` | `ml4t-gpu`（建议使用支持 GPU 的 PyTorch） |
| `06_finbert_cross_dataset` | `ml4t-gpu`（建议使用支持 GPU 的 PyTorch） |
| `07_news_return_signals` | `ml4t-gpu`（建议使用支持 GPU 的 PyTorch） |
| `08_text_feature_evaluation` | `ml4t`（仅用 CPU 计算 IC 并做五分位数组诊断） |
| `09_filing_text_signals` | `ml4t-gpu`（建议使用支持 GPU 的 PyTorch） |

<a id="runtime-callouts"></a>

### 运行时间说明

> `02_asset_embeddings` 约需 5–6 分钟。在约 500 个 13F 组合上用 gensim 训练 skip-gram，运行速度主要取决于 CPU。
>
> `09_filing_text_signals` 在 GPU 上约需 7 分钟。FinBERT 对标普 500 公司申报文件中的 MD&A 内容逐句评分，建议使用 GPU。

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇教程都可独立阅读，注册账户即可免费阅读全文。

**基础**

- [训练神经网络（Training Neural Networks）](https://ml4trading.io/primer/training-neural-networks/)

**进阶**

- [文本信号评估中对数据覆盖情况的考量与事件时间对齐（Coverage-Aware Evaluation and Event-Time Alignment for Text Signals）](https://ml4trading.io/primer/coverage-aware-evaluation-and-event-time-alignment-for-text-signals/)
- [金融 NLP 中的领域适配与任务微调（Domain Adaptation vs. Task Fine-Tuning in Financial NLP）](https://ml4trading.io/primer/domain-adaptation-vs-task-fine-tuning-in-financial-nlp/)
- [自注意力与上下文嵌入（Self-Attention and Contextual Embeddings）](https://ml4trading.io/primer/self-attention-and-contextual-embeddings/)
- [长上下文编码器何时值得使用（When Long-Context Encoders Earn Their Keep）](https://ml4trading.io/primer/when-long-context-encoders-earn-their-keep/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Allen Huang et al.** (2020). [FinBERT—A Deep Learning Approach to Extracting Textual Information](https://doi.org/10.2139/ssrn.3910214). *SSRN Electronic Journal*.（FinBERT：用深度学习提取文本信息）
- **Ashish Vaswani et al.** (2017). [Attention Is All You Need](http://arxiv.org/abs/1706.03762). *arXiv:1706.03762 [cs]*.（注意力机制足矣）
- **Benjamin Warner et al.** (2024). [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference](https://arxiv.org/abs/2412.13663v2).（更智能、更好、更快、更长：一种支持快速、节省内存和长上下文微调与推理的现代双向编码器）
- **Dogu Araci** (2019). [FinBERT: Financial Sentiment Analysis with Pre-trained Language Models](https://doi.org/10.48550/arXiv.1908.10063).（FinBERT：使用预训练语言模型进行金融情绪分析）
- **Edward J. Hu et al.** (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685v2).（LoRA：大语言模型的低秩适配）
- **Jacob Devlin et al.** (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://doi.org/10.18653/v1/N19-1423). *Association for Computational Linguistics*.（BERT：面向语言理解的深层双向 Transformer 预训练）
- **Jeffrey Pennington et al.** (2014). [GloVe: Global Vectors for Word Representation](https://doi.org/10.3115/v1/D14-1162). *Association for Computational Linguistics*.（GloVe：用于词语表示的全局向量）
- **Leland Bybee et al.** (2023). [Narrative Asset Pricing: Interpretable Systematic Risk Factors from News Text](https://doi.org/10.1093/rfs/hhad042). *The Review of Financial Studies*.（叙事资产定价：从新闻文本中提取可解释的系统性风险因子）
- **Leland Bybee et al.** (2024). [Business News and Business Cycles](https://doi.org/10.1111/jofi.13377). *The Journal of Finance*.（商业新闻与经济周期）
- **Nils Reimers and Iryna Gurevych** (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](http://arxiv.org/abs/1908.10084). *arXiv:1908.10084 [cs]*.（Sentence-BERT：使用孪生 BERT 网络构建句子嵌入）
- **Paul C. Tetlock** (2005). [Giving Content to Investor Sentiment: The Role of Media in the Stock Market](https://doi.org/10.2139/ssrn.685145).（赋予投资者情绪以具体内容：媒体在股票市场中的作用）
- **Qianqian Xie et al.** (2024). [Finben: A holistic financial benchmark for large language models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/adb1d9fa8be4576d28703b396b82ba1b-Abstract-Datasets_and_Benchmarks_Track.html). *Advances in Neural Information Processing Systems*.（Finben：大语言模型的综合金融基准测试）
- **Rajeev Bhargava et al.** (2023). [Quantifying Narratives and Their Impact on Financial Markets](https://doi.org/10.3905/jpm.2023.1.472). *The Journal of Portfolio Management*.（量化叙事及其对金融市场的影响）
- **Scott M Lundberg et al.** (2017). [A Unified Approach to Interpreting Model Predictions](http://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions.pdf). *Curran Associates, Inc.*.（解释模型预测的统一方法）
- **Sepp Hochreiter and Jürgen Schmidhuber** (1996). LSTM can solve hard long time lag problems. *MIT Press*.（LSTM 能够处理困难的长时间滞后问题）
- **Shijie Wu et al.** (2023). [BloombergGPT: A Large Language Model for Finance](https://arxiv.org/abs/2303.17564v3).（BloombergGPT：面向金融的大语言模型）
- **Stephen Robertson and Hugo Zaragoza** (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019). *Found. Trends Inf. Retr.*.（概率相关性框架：BM25 及其扩展）
- **Tim Loughran and Bill Mcdonald** (2011). [When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks](https://doi.org/10.1111/j.1540-6261.2010.01625.x). *The Journal of Finance*.（何时“负债”并非负面用语？文本分析、词典与 10-K 年报）
- **Tim Loughran and Bill McDonald** (2020). [Textual Analysis in Finance](https://doi.org/10.1146/annurev-financial-012820-032249). *Annual Review of Financial Economics*.（金融领域的文本分析）
- **Tomas Mikolov et al.** (2013). [Efficient estimation of word representations in vector space](http://arxiv.org/abs/1301.3781). *arXiv preprint arXiv:1301.3781*.（在向量空间中高效估计词语表示）
- **Xavier Gabaix et al.** (2025). [Asset Embeddings](https://doi.org/10.3386/w33651).（资产嵌入）
