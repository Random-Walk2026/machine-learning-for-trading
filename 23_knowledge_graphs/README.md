<a id="chapter-23-knowledge-graphs-for-financial-ai"></a>

# 第 23 章　面向金融人工智能的知识图谱（Chapter 23: Knowledge Graphs for Financial AI）

向量检索让有证据支撑的金融问答成为可能，但相似度搜索面对的仍是彼此独立的文本块。涉及持股链、供应商网络、传染路径或关系变化时点的问题，需要明确的结构，单靠文本模糊匹配难以回答。知识图谱把实体表示为节点、把有类型的关系表示为边、把来源记录为属性，使分析查询能够沿关系追踪、核验并复用证据。

本章讨论构建、查询、特征工程及评估方法，使金融知识图谱具有实际价值。图谱构建首先是实体身份、模式和来源治理问题。本章将 Graph RAG 介绍为确定性的关系检索，把图结构转化为防止信息泄漏的机器学习特征，并将统计金融网络的文献与显式知识图谱流程联系起来。最后用三个时间戳维护时序完整性，讨论怎样通过工程选择保持系统可审计。

<a id="learning-objectives"></a>

## 学习目标

- 区分真正需要图结构的金融问题，以及更适合用表格数据库或向量检索解决的问题。
- 设计紧凑、类型明确且可审计的金融知识图谱，使实体标识稳定、关系词汇有限，并为每条边记录来源。
- 构建并验证 LLM 辅助抽取流程，把披露文件转为可重放的图对象，同时控制模式一致性、重复记录与时间一致性。
- 说明 Graph RAG 与向量检索的区别，结合受约束的自然语言转查询与确定性的数据库执行，实现安全的关系查询流程。
- 将图结构转换成防止泄漏的机器学习特征，包括拓扑、拥挤度、集中度及跨图交互项。
- 结合预测、组合构建和风险分析，实际评估显式知识图谱、统计金融网络及学习得到的图表示。
- 利用三个时间戳及按披露时间设定的截止规则，防止图查询、特征生成和回测中的时间泄漏。
- 围绕图数据库、本体范围、查询安全和模式演进，为面向生产的金融系统作出合理工程选择。

<a id="chapter-sections"></a>

## 章节内容

| # | 标题 | 核心思路 |
|------|--------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| 23.1 | 何时需要关系结构来理解金融问题 | 当问题涉及多跳查询、结构性拥挤或关系随时间变化时，采用图结构的额外成本才有充分理由。 |
| 23.2 | 构建金融知识图谱 | 将 LLM 抽取与实体标识、模式和来源约定相结合，让图谱可以重放和审计。 |
| 23.3 | Graph RAG：确定性关系推理 | 五阶段架构把关系逻辑交给数据库执行，把自然语言生成交给 LLM。 |
| 23.4 | 从图谱到机器学习特征 | 将中心性、拥挤度、共同持股及跨图交互关系转为供下游模型使用的表格特征。 |
| 23.5 | 金融网络：从相关性到投资组合 | 解释经典最小生成树（MST）和相关网络怎样补充显式知识图谱，以及图神经网络（GNN）的实际用武之地。 |
| 23.6 | 时序完整性与防泄漏评估 | 分别记录事件、披露、抽取三个时间戳，并按截止时点安全生成特征。 |
| 23.7 | 构建支持知识图谱的流程：工程决策 | 考虑生产环境中的引擎选型、本体范围、自然语言转 Cypher 的安全性以及模式版本管理。 |

<a id="notebooks"></a>

## Notebook

<a id="graph-construction"></a>

### 图谱构建

| Notebook | 学习内容 |
|----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| [`01_sp100_sec_download`](01_sp100_sec_download.ipynb) | 从 SEC EDGAR 载入并检查标普 100 成份公司的 10-K 和 8-K 申报文件，在图谱抽取开始前核查覆盖率和文本质量。 |
| [`02_supply_chain_kg_construction`](02_supply_chain_kg_construction.ipynb) | 用 Qwen2.5-7B 从 10-K 年报中抽取供应商、客户和竞争对手关系，解析实体身份，将三元组载入 Neo4j，再将供应链图可视化。 |
| [`05_institutional_holdings_kg`](05_institutional_holdings_kg.ipynb) | 根据 EDGAR 的 13F 披露构建机构持仓属性图，演示共同持股与拥挤度查询，计算持仓集合之间的 Jaccard 共同持股相似度。 |
| [`08_8k_event_extraction`](08_8k_event_extraction.ipynb) | 从 SEC 8-K 文件提取结构化事件四元组，通过 FinReflectKG 的 CheckRules 规则校验，规范实体格式，暂存仍不符合模式的记录，再以可重放的运行标识将事件图载入 Neo4j。 |

<a id="retrieval-and-evaluation"></a>

### 检索与评估

| Notebook | 学习内容 |
|----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| [`03_graph_rag_qa`](03_graph_rag_qa.ipynb) | 在 13F 持仓图上实现受控的自然语言转 Cypher 问答，强制每条生成的查询通过只读模式验证，指定查询日期，并限制返回行数。 |
| [`04_rag_comparison_benchmark`](04_rag_comparison_benchmark.ipynb) | 在真实 13F 持仓数据上对照图检索与嵌入检索。对直接查找和涉及多个实体的问题，分别测量支持证据的召回率及检索用掉的词元数。 |

<a id="graph-derived-features-and-networks"></a>

### 图派生特征与金融网络

| Notebook | 学习内容 |
|----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| [`09_knowledge_graph_features`](09_knowledge_graph_features.ipynb) | 将供应链拓扑指标（PageRank、中介中心性、HHI）、13F 持仓拥挤度和跨图交互结合，生成适用于梯度提升模型的表格特征矩阵。 |
| [`10_network_portfolio_construction`](10_network_portfolio_construction.ipynb) | 用美国股票数据构建相关网络与最小生成树，按中心性给资产排序，利用网络实现组合分散化，再进行传染模拟。 |
| [`06_gnn_feature_engineering`](06_gnn_feature_engineering.ipynb) | 在股票相关网络上训练简化的图注意力网络（GAT），生成关系嵌入，再比较只用表格特征的岭回归与拼接了所学嵌入的混合模型。 |

<a id="temporal-integrity"></a>

### 时序完整性

| Notebook | 学习内容 |
|----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| [`07_dynamic_kg_temporal`](07_dynamic_kg_temporal.ipynb) | 区分事件、披露和抽取时间，从 8-K 事件图中构造防泄漏的历史快照；测量关系更替与中心性漂移，同时核实没有混入截止日后的信息。 |

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 23_knowledge_graphs/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "23_knowledge_graphs"

# 无图形界面运行（不需要显示器）
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 23_knowledge_graphs/<notebook>.py
```

`02_supply_chain_kg_construction`、`05_institutional_holdings_kg`、`08_8k_event_extraction`、`03_graph_rag_qa` 和 `07_dynamic_kg_temporal` 均需连接正在运行的 Neo4j 实例。供应链及 8-K 流程的本地 LLM 抽取通过兼容 vLLM 的端点调用 Qwen2.5-7B。

<a id="dependencies"></a>

## 依赖关系

**上游依赖**

- 第 4 章（基本面与另类数据）提供 13F 机构持仓加载器。
- 第 10 章（文本特征工程）介绍命名实体识别与申报文件解析方法。
- 第 22 章（面向金融研究的 RAG）提供检索增强生成基础。

**下游用途**

- 第 12 章（表格数据进阶模型）使用跨图特征。
- 第 14 章（潜在因子模型）使用共同持股与拥挤度特征。
- 第 24 章（自主智能体）使用结构化检索、记忆与证据追踪。

**本章专用软件库**

- `neo4j`：图数据库驱动程序（Cypher 客户端）。
- `networkx`：图分析与最小生成树构建。
- `torch_geometric`：图注意力网络实现。
- `edgartools`：摄取 SEC EDGAR 申报文件。
- `sentence-transformers`：RAG 检索对照实验的嵌入基准。

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**进阶**

- [用图中心性衡量结构性风险（Graph Centrality as a Structural Risk Signal）](https://ml4trading.io/primer/graph-centrality-as-a-structural-risk-signal/)

**高级**

- [金融统计网络与过滤相关图（Statistical Financial Networks and Filtered Correlation Graphs）](https://ml4trading.io/primer/statistical-financial-networks-and-filtered-correlation-graphs/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Abhinav Arun et al.** (2025). [FinReflectKG -- MultiHop: Financial QA Benchmark for Reasoning with Knowledge Graph Evidence](https://doi.org/10.48550/arXiv.2510.02906).（FinReflectKG–MultiHop：依托知识图谱证据推理的金融问答基准）
- **Abhinav Arun et al.** (2025). [FinReflectKG: Agentic Construction and Evaluation of Financial Knowledge Graphs](https://doi.org/10.1145/3768292.3770363). *Association for Computing Machinery*.（FinReflectKG：用智能体构建与评估金融知识图谱）
- **Andrew G. Haldane and Robert M. May** (2011). [Systemic risk in banking ecosystems](https://doi.org/10.1038/nature09659). *Nature*.（银行生态系统中的系统性风险）
- **Boci Peng et al.** (2024). [Graph Retrieval-Augmented Generation: A Survey](https://doi.org/10.48550/arXiv.2408.08921).（图检索增强生成综述）
- **Chanyeol Choi et al.** (2025). [FinDER: Financial Dataset for Question Answering and Evaluating Retrieval-Augmented Generation](https://doi.org/10.48550/arXiv.2504.15800).（FinDER：用于问答和评估检索增强生成的金融数据集）
- [Connected Stocks - ANTÓN - 2014 - The Journal of Finance - Wiley Online Library](https://onlinelibrary.wiley.com/doi/10.1111/jofi.12149?saml_referrer).（相互关联的股票（Antón，2014，《金融学期刊》，Wiley 在线图书馆））
- **Darren Edge et al.** (2025). [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://doi.org/10.48550/arXiv.2404.16130).（从局部到全局：用 Graph RAG 面向特定查询进行摘要）
- **Dawei Cheng et al.** (2020). [Knowledge Graph-based Event Embedding Framework for Financial Quantitative Investments](https://doi.org/10.1145/3397271.3401427). *Association for Computing Machinery*.（基于知识图谱的金融量化投资事件嵌入框架）
- **Gautier Marti et al.** (2021). [A Review of Two Decades of Correlations, Hierarchies, Networks and Clustering in Financial Markets](https://doi.org/10.1007/978-3-030-65459-7_10). *Springer International Publishing*.（金融市场中相关性、层次、网络与聚类的二十年研究综述）
- **Gueorgui S. Konstantinov and Frank J. Fabozzi** (2025). [When Factors Collide: Mapping Causal Spillovers across Global Asset Networks](https://doi.org/10.3905/jpm.2025.1.795). *The Journal of Portfolio Management*.（因子碰撞时：描绘全球资产网络中的因果溢出）
- **Gueorgui S. Konstantinov et al.** (2023). [Financial Networks and Portfolio Management](https://doi.org/10.3905/jpm.2023.1.525). *The Journal of Portfolio Management*.（金融网络与投资组合管理）
- **Mark Weber et al.** (2019). [Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics](https://doi.org/10.48550/arXiv.1908.02591).（比特币反洗钱：用图卷积网络开展金融取证实验）
- **Natthawut Kertkeidkachorn et al.** (2023). [FinKG: A Core Financial Knowledge Graph for Financial Analysis](https://doi.org/10.1109/ICSC56153.2023.00020).（FinKG：用于金融分析的核心金融知识图谱）
- **Patrick Lewis et al.** (2021). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://doi.org/10.48550/arXiv.2005.11401).（用于知识密集型 NLP 任务的检索增强生成）
- **Petar Veličković et al.** (2018). [Graph Attention Networks](https://doi.org/10.48550/arXiv.1710.10903).（图注意力网络）
- **R. N. Mantegna** (1999). [Information and hierarchical structure in financial markets](https://doi.org/10.1016/S0010-4655(99)00302-1). *Computer Physics Communications*.（金融市场中的信息与层次结构）
- **Robin Greenwood and David Thesmar** (2011). [Stock price fragility](https://doi.org/10.1016/j.jfineco.2011.06.003). *Journal of Financial Economics*.（股票价格脆弱性）
- **Rui Miao et al.** (2019). [A Dynamic Financial Knowledge Graph Based on Reinforcement Learning and Transfer Learning](https://doi.org/10.1109/BigData47090.2019.9005691).（基于强化学习与迁移学习的动态金融知识图谱）
- **Samreen Zehra et al.** (2021). [Financial Knowledge Graph Based Financial Report Query System](https://doi.org/10.1109/ACCESS.2021.3077916). *IEEE Access*.（基于金融知识图谱的财务报告查询系统）
- **Sarah Elhammadi et al.** (2020). [A High Precision Pipeline for Financial Knowledge Graph Construction](https://doi.org/10.18653/v1/2020.coling-main.84). *International Committee on Computational Linguistics*.（高精度金融知识图谱构建流程）
- **Thomas N. Kipf and Max Welling** (2017). [Semi-Supervised Classification with Graph Convolutional Networks](https://doi.org/10.48550/arXiv.1609.02907).（使用图卷积网络进行半监督分类）
- **William L. Hamilton et al.** (2018). [Inductive Representation Learning on Large Graphs](https://doi.org/10.48550/arXiv.1706.02216).（大规模图上的归纳表示学习）
- **Xiaohui Victor Li and Francesco Sanna Passino** (2024). [FinDKG: Dynamic Knowledge Graphs with Large Language Models for Detecting Global Trends in Financial Markets](https://doi.org/10.1145/3677052.3698603). *Association for Computing Machinery*.（FinDKG：结合大语言模型的动态知识图谱，用于发现全球金融市场趋势）

[交互图与原书图 23.3 中文图注](visualizations/README.zh-CN.md)
