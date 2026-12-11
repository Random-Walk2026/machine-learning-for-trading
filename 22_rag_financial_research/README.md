<a id="chapter-22-rag-for-financial-research"></a>

# 第 22 章　面向金融研究的检索增强生成（Chapter 22: RAG for Financial Research）

当任务从预测固定标签变为开放式分析，文本分类便不够用。大语言模型（LLM）将工作从提取特征扩展到回答分析师式的问题，但模型“幻觉”随即成为金融应用的核心障碍。在影响重大的金融场景中，生成式 AI 必须立足于可核验的证据，才能成为可用的研究工具。

<a id="learning-objectives"></a>

## 学习目标

- 解释模型幻觉为何使金融领域无法接受脱离依据的 LLM 输出，以及为什么检索增强生成（RAG）是核心的架构应对方案。
- 设计从文档摄取、检索到有据生成的金融 RAG 流程，涵盖结构感知解析、分块、元数据、嵌入与引用支持。
- 比较通用及领域专用嵌入模型，在目标语料上结合实际检索指标和延迟取舍评估质量。
- 结合语义搜索、词法搜索、元数据过滤及重排序，提高金融文档检索的精确率与召回率。
- 用约束式提示、引用核查及经工具验证的计算，使回答更忠于资料、更易审计，数字也更可靠。
- 区分检索、上下文、综合、计算及应否拒答环节的错误，定位 RAG 故障，并对各环节做有针对性的评估与改进。
- 判断金融应用何时用 RAG、何时用微调，解释 RAG 如何作为工具嵌入更广泛的智能体工作流程。

<a id="sections"></a>

## 章节内容

<a id="221-from-feature-extraction-to-generation"></a>

### 22.1 从提取特征到生成回答

对开放式分析而言，文本分类无法满足固定标签预测之外的需求。LLM 使系统可以回答分析师提出的问题，但金融应用首先要面对幻觉。本章的主线是，让生成内容依托可核实的证据，而不把模型本身当成权威答案来源。

<a id="222-grounding-llms-with-retrieval-augmented-generation"></a>

### 22.2 用检索增强生成为 LLM 提供依据

介绍 RAG 如何通过架构应对幻觉，按工程步骤拆解为建索引、检索与生成。简单的基准方案不难理解，但朴素的流程遇到复杂的真实金融文档很快就会失灵。模型的价值在于能够综合检索到的证据，而不在于看起来“知道”答案。

<a id="223-intelligent-document-ingestion"></a>

### 22.3 智能文档摄取

RAG 的质量在检索前就已受到文档摄取方式的影响，取决于如何解析、切分和标注申报文件及相关文档。固定大小的切块会割裂表格、标题和时间语境，并破坏引用的可追溯性。因此，处理金融语料必须采用结构感知解析、处理多模态内容并保留丰富的元数据。摄取不当会在不易察觉的情况下影响所有下游环节。一旦语义单元切分有误，嵌入和提示都无法恢复已经丢失的信息。

- [`01_sec_filing_pipeline`](01_sec_filing_pipeline.ipynb) — - 比较两种为下游 RAG 系统摄取 SEC 申报文件的实用方法。 - 添加按历史时点筛选和追溯引用所需的元数据。

<a id="224-domain-specific-embeddings"></a>

### 22.4 金融领域专用嵌入

通用嵌入往往难以充分处理金融检索中的术语、实体、法规和数量概念，领域适配因而很重要。同时还要考虑基准测试、目标语料上的专门评估、嵌入维度及存储取舍。检索质量决定系统是否找得到支撑可信回答的证据。

- [`02_domain_embeddings_comparison`](02_domain_embeddings_comparison.ipynb) — 在合成数据上比较用于金融文档检索的不同嵌入模型。

<a id="225-hybrid-retrieval-and-vector-databases"></a>

### 22.5 混合检索与向量数据库

仅靠语义搜索无法应对金融查询。股票代码、申报文件类型及各种编号等精确用词往往很关键。将向量搜索、词法排序及元数据过滤结合，适合作为常规做法。这样既能处理措辞不同、语义接近的问题，也能覆盖分析师日常使用的多种查询。

- [`03_hybrid_retrieval`](03_hybrid_retrieval.ipynb) — 使用 cross_encoder 数据演示多种检索方法的组合，即混合检索。

<a id="226-re-ranking-and-constraint-based-prompting"></a>

### 22.6 重排序与约束式提示

找到候选证据之后，要使回答更精确、经得起追问。交叉编码器重排序、管理上下文窗口、要求引用的提示设计，以及由工具核验的数值计算，使 LLM 专注于综合证据。金融回答除了听来合理，还必须有出处、计算可靠并便于审计。

- [`05_10k_rag_assistant`](05_10k_rag_assistant.ipynb) — 演示用于分析 SEC 10-K 年报的生产级检索增强生成（RAG）系统。示例使用 data、documents、parquet_documents 数据。

<a id="227-diagnosing-rag-pipeline-bottlenecks"></a>

### 22.7 诊断 RAG 流程瓶颈

将 RAG 作为可测量和调试的系统，分别定位检索、上下文、综合、计算和拒答失效。结合 RAGAs、逐项主张核查及生产环境可观测性进行评估和迭代。团队须先查清错误回答源于检索、排序、提示还是算术，才能有系统地改进。

- [`04_ragas_evaluation`](04_ragas_evaluation.ipynb) — 本 Notebook 实现了一套面向金融场景的评估工具……
- [`08_rag_security`](08_rag_security.ipynb) — 演示如何对基于文档证据的金融助手开展攻防评估。当 RAG 面对不可信或具有对抗性的文档语料时，这项评估尤其重要。

<a id="228-applications-and-strategic-choices"></a>

### 22.8 应用与技术路线选择

本节结合具体的金融应用说明这套架构，重点介绍 10-K 年报尽调助手，并比较两种 ESG 分析方法。本节也最清楚地界定了微调与 RAG 各自适用的任务。微调适合需要反复输出标签的任务，RAG 适合从不断更新的文档中检索证据并据此推理。这一区分将技术设计上的取舍与组织层面的决策联系起来，帮助团队明确自己究竟要构建怎样的 AI 工作流程。

- [`05_10k_rag_assistant`](05_10k_rag_assistant.ipynb) — 演示用于分析 SEC 10-K 申报文件的生产级检索增强生成（RAG）系统。示例使用 data、documents、parquet_documents 数据。
- [`06_esg_rag_vs_finetune`](06_esg_rag_vs_finetune.ipynb) — 使用 finbert_pipeline 数据比较两种环境、社会与治理（ESG）分析方法。
- [`07_institutional_holdings_graph`](07_institutional_holdings_graph.ipynb) — 根据 13F 持仓数据构建以机构和股票为两类节点的二部图，并从中提取共同持股相似度、机构动量和持仓拥挤度信号，用于 alpha 研究。

<a id="229-introducing-agentic-frameworks"></a>

### 22.9 智能体框架入门

RAG 并不是终点，它可以成为多步骤智能体流程中的一个工具。介绍控制器、工具和记忆的架构，并将有据可查的文档检索与代码、API 和数据库纳入同一系统。这样即可从带引用的问答走向目标导向的分析流程，同时让证据约束继续发挥控制作用。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 22_rag_financial_research/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "22_rag_financial_research"
```

<a id="references"></a>

## 参考文献

- **Aditya Kusupati et al.** (2024). [Matryoshka Representation Learning](https://doi.org/10.48550/arXiv.2205.13147).（俄罗斯套娃式表示学习）
- **Alejandro Lopez-Lira** (2023). [Risk Factors That Matter: Textual Analysis of Risk Disclosures for the Cross-Section of Returns](https://doi.org/10.2139/ssrn.3313663).（哪些风险因素重要：从风险披露文本分析收益横截面）
- **Alejandro Lopez-Lira and Yuehua Tang** (2025). [Can ChatGPT Forecast Stock Price Movements? Return Predictability and Large Language Models](https://doi.org/10.48550/arXiv.2304.07619).（ChatGPT 能预测股票价格走势吗？收益可预测性与大语言模型）
- **Alejandro Lopez-Lira et al.** (2025). [The Memorization Problem: Can We Trust LLMs' Economic Forecasts?](https://doi.org/10.2139/ssrn.5217505).（记忆问题：大语言模型的经济预测值得信赖吗？）
- **Allen Huang et al.** (2020). [FinBERT—A Deep Learning Approach to Extracting Textual Information](https://doi.org/10.2139/ssrn.3910214). *SSRN Electronic Journal*.（FinBERT：用深度学习提取文本信息）
- **Ashish Vaswani et al.** (2017). [Attention Is All You Need](http://arxiv.org/abs/1706.03762). *arXiv:1706.03762 [cs]*.（注意力机制足矣）
- **Chanyeol Choi et al.** (2025). [FinDER: Financial Dataset for Question Answering and Evaluating Retrieval-Augmented Generation](https://doi.org/10.48550/arXiv.2504.15800).（FinDER：用于问答和评估检索增强生成的金融数据集）
- **Dongyu Ru et al.** (2024). [RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation](https://doi.org/10.48550/arXiv.2408.08067).（RAGChecker：用于诊断检索增强生成的细粒度框架）
- **Gordon V. Cormack et al.** (2009). [Reciprocal rank fusion outperforms condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). *Association for Computing Machinery*.（倒数排名融合优于孔多塞法和单独的排序学习方法）
- **Guido Baltussen et al.** (2025). [Natural Language Processing for Asset Managers: Turning Text into Alpha](https://doi.org/10.3905/jpm.2025.1.784). *The Journal of Portfolio Management*.（面向资产管理者的自然语言处理：将文本转化为 alpha）
- **Hoyoung Lee et al.** (2025). [Your AI, Not Your View: The Bias of LLMs in Investment Analysis](https://doi.org/10.48550/arXiv.2507.20957).（你的 AI 未必代表你的观点：投资分析中大语言模型的偏差）
- **Hugo Bowne-Anderson** (2025). [Stop Building AI Agents: Use Smarter LLM Workflows](https://decodingml.substack.com/p/stop-building-ai-agents).（停止构建 AI 智能体：改用更合理的大语言模型工作流程）
- **Jason Wei et al.** (2023). [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://doi.org/10.48550/arXiv.2201.11903).（思维链提示可激发大语言模型的推理能力）
- **Lingyun Zhao et al.** (2020). [A BERT based Sentiment Analysis and Key Entity Detection Approach for Online Financial Texts](http://arxiv.org/abs/2001.05326). *arXiv:2001.05326 [cs]*.（基于 BERT 的在线金融文本情绪分析与关键实体检测方法）
- **Luyu Gao et al.** (2022). [Precise Zero-Shot Dense Retrieval without Relevance Labels](https://doi.org/10.48550/arXiv.2212.10496).（无需相关性标签的精确零样本稠密检索）
- **Manuel Faysse et al.** (2025). [ColPali: Efficient Document Retrieval with Vision Language Models](https://doi.org/10.48550/arXiv.2407.01449).（ColPali：使用视觉语言模型高效检索文档）
- **Nelson F. Liu et al.** (2023). [Lost in the Middle: How Language Models Use Long Contexts](https://doi.org/10.48550/arXiv.2307.03172).（迷失于中段：语言模型如何使用长上下文）
- **Nils Reimers and Iryna Gurevych** (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](http://arxiv.org/abs/1908.10084). *arXiv:1908.10084 [cs]*.（Sentence-BERT：使用孪生 BERT 网络构建句子嵌入）
- **Orion Weller et al.** (2025). [On the Theoretical Limitations of Embedding-Based Retrieval](https://doi.org/10.48550/arXiv.2508.21038).（基于嵌入的检索方法的理论局限）
- **Patrick Lewis et al.** (2021). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://doi.org/10.48550/arXiv.2005.11401).（用于知识密集型 NLP 任务的检索增强生成）
- **Preetha Saha et al.** (2025). [Large Language Model Agents for Investment Management: Foundations, Benchmarks, and Research Frontiers](https://doi.org/10.2139/ssrn.5447274).（用于投资管理的大语言模型智能体：基础、基准与研究前沿）
- **Qianqian Xie et al.** (2023). [Pixiu: A large language model, instruction data and evaluation benchmark for finance](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6a386d703b50f1cf1f61ab02a15967bb-Abstract-Datasets_and_Benchmarks.html). *arXiv preprint arXiv:2306.05443*.（貔貅：金融大语言模型、指令数据与评估基准）
- **Qianqian Xie et al.** (2024). [Finben: A holistic financial benchmark for large language models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/adb1d9fa8be4576d28703b396b82ba1b-Abstract-Datasets_and_Benchmarks_Track.html). *Advances in Neural Information Processing Systems*.（Finben：大语言模型的综合金融基准测试）
- **Rodrigo Nogueira and Kyunghyun Cho** (2020). [Passage Re-ranking with BERT](https://doi.org/10.48550/arXiv.1901.04085).（使用 BERT 对段落重新排序）
- **Shahul Es et al.** (2025). [Ragas: Automated Evaluation of Retrieval Augmented Generation](https://doi.org/10.48550/arXiv.2309.15217).（Ragas：检索增强生成的自动化评估）
- **Shunyu Yao et al.** (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://doi.org/10.48550/arXiv.2210.03629).（ReAct：在语言模型中协同推理与行动）
- **Stephen Robertson and Hugo Zaragoza** (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019). *Found. Trends Inf. Retr.*.（概率相关性框架：BM25 及其扩展）
- **Tim Loughran and Bill Mcdonald** (2011). [When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks](https://doi.org/10.1111/j.1540-6261.2010.01625.x). *The Journal of Finance*.（何时“负债”并非负面用语？文本分析、词典与 10-K 年报）
- **Xu Liu et al.** (2024). [Moirai-MoE: Empowering Time Series Foundation Models with Sparse Mixture of Experts](https://doi.org/10.48550/arXiv.2410.10469).（Moirai-MoE：用稀疏混合专家增强时间序列基础模型）
- **Yangyang Yu et al.** (2024). [FinCon: A Synthesized LLM Multi-Agent System with Conceptual Verbal Reinforcement for Enhanced Financial Decision Making](https://doi.org/10.48550/arXiv.2407.06567).（FinCon：通过概念性语言强化增强金融决策的集成式 LLM 多智能体系统）
- **Yaxuan Kong et al.** (2024). [Large Language Models for Financial and Investment Management: Models, Opportunities, and Challenges](https://doi.org/10.3905/jpm.2024.1.646). *The Journal of Portfolio Management*.（面向金融与投资管理的大语言模型：模型、机会与挑战）
- **Yixuan Tang and Yi Yang** (2025). [FinMTEB: Finance Massive Text Embedding Benchmark](https://doi.org/10.48550/arXiv.2502.10990).（FinMTEB：大规模金融文本嵌入基准）
- **Ziang Fang and Jason Moore** (2025). What AI Can (and Can't Yet) Do for Alpha.（人工智能在寻找 alpha 方面能做什么，又有哪些暂时做不到）
