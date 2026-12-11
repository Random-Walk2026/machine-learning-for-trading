<a id="machine-learning-for-trading-3rd-edition"></a>

# 《机器学习交易》第三版

> **关于此中文学习版**　本分支译自 [Stefan Jansen 的原项目](https://github.com/stefan-jansen/machine-learning-for-trading)。原著及配套材料的署名、许可与数据权利声明请见[本页版权说明](#license)。中文分支为读者学习而维护。笔记本保留作者在英文版上运行得到的数值与执行记录；图表说明和已保存输出中的中文为阅读对照。
>
> 获取中文分支可运行 `git clone --branch zh-CN https://github.com/Random-Walk2026/machine-learning-for-trading.git`。下文保留了作者安装英文原版的命令。

[![读者安装检查](https://github.com/stefan-jansen/machine-learning-for-trading/actions/workflows/reader-install.yml/badge.svg?branch=main)](https://github.com/stefan-jansen/machine-learning-for-trading/actions/workflows/reader-install.yml) [![Discord](https://img.shields.io/badge/Discord-join%20the%20readers-5865F2?logo=discord&logoColor=white)](https://discord.gg/Jdh9EANngc)

**从获取数据到实盘执行，亲手构建、测试并部署机器学习驱动的交易策略。**

本仓库是 [Stefan Jansen](https://www.linkedin.com/in/applied-ai/) 所著[*《机器学习交易》第三版*](https://amzn.to/4eigy2F)的配套代码。27 章、九项案例研究，全部围绕一套端到端的工作流程重新编排：怎样把一个研究想法变成能在真实市场里运行、并能持续运转的交易策略？

<p align="center">
  <a href="https://amzn.to/4eigy2F"><img src="assets/cover.png" width="45%" alt="《机器学习交易》第三版封面"></a>
</p>

<p align="center">
  <a href="https://amzn.to/4eigy2F">获取本书</a> ·
  <a href="https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_hero_home">ml4trading.io</a> ·
  <a href="#courses-and-workshops">课程与免费直播</a> ·
  <a href="https://ml4trading.io/primer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_hero_primer">112 篇基础知识导读</a> ·
  <a href="https://discord.gg/Jdh9EANngc">Discord</a>
</p>

**要找第二版？** 完整、稳定的第二版保存在 `second-edition` 分支。运行 `git checkout second-edition`，文件就会回到第二版书中所写的位置。

**选哪个版本取决于你的学习目标，很多读者会搭配使用。** 第二版每章讲解一类机器学习算法，有些还从零开始实现。例如，在 [`13_unsupervised_learning/03_clustering_algorithms/`](https://github.com/stefan-jansen/machine-learning-for-trading/tree/second-edition/13_unsupervised_learning/03_clustering_algorithms) 中，`06_gaussian_mixture_models.ipynb` 带你走过期望最大化算法的各个步骤，然后才拟合混合模型；同目录的 `02_kmeans_implementation.ipynb` 则手写 k 均值算法。第三版关注如何把模型变成可以实盘运行并长期维护的策略。因此，这里的笔记本选定一种方法，解释为什么这样配置，随后便进入下一环节。两个版本共同覆盖的方法包括线性模型、树模型与梯度提升、聚类、降维和基本神经网络架构。要系统学习这些算法本身，可以读第二版；第三版新增的方法则只有这一版才有。配套的[基础知识导读](https://ml4trading.io/primer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_reading_path)以每页一个概念的形式讲解相关统计知识。

<a id="contents"></a>

## 目录

- [第三版有哪些新内容](#whats-new-in-the-third-edition)
- [九项案例研究](#nine-case-studies)，贯穿本版的主线
- [课程与工作坊](#courses-and-workshops)
- [逐章阅读代码](#the-code-chapter-by-chapter)，共 27 章
- [快速开始](#quick-start)：安装、下载数据并运行第一本笔记本
- [配套资源](#companion-resources)：基础知识导读、智能体技能和六个 Python 库
- [仓库目录结构](#repository-layout)
- [读者社区](#community)：加入 Discord

---

<a id="whats-new-in-the-third-edition"></a>

## 第三版有哪些新内容

全书沿同一条路径展开：从数据基础设施和策略研究出发，跨过把调参与评估区分开的*证据边界*，再进入部署与监控。策略优势开始衰减时，反馈机制会促使团队重新训练、暂停或退役该策略。

<p align="center">
  <img src="assets/workflow.png" width="90%" alt="ML4T 工作流程：先搭建数据基础设施并开展策略研究，以证据边界区分调参与评估；部署后依据监控反馈决定重训、暂停或退役。">
</p>

[全书流程图、第 6–10 章插图及公式英文标注的中文对照](assets/chapter_figures/README.zh-CN.md)

前两版按技术逐项推进，第三版从头到尾走完同一套流程，并补充了以下内容：

- **更多建模工具**：从梯度提升（XGBoost、LightGBM、CatBoost），到深度时间序列架构（PatchTST、iTransformer、TSMixer、TCN、Mamba），再到较新的表格数据模型与潜在因子模型（TabPFN、TabM、条件自编码器和监督式自编码器）。
- **专门讨论策略设计的章节**：交易成本和风险管理首次各自成章，与投资组合构建、策略综合分析相衔接。由此可以跟踪一个原始信号怎样变成明确持仓规模、同时考虑成本与风险的组合。
- **完整的生产环节**：包括实盘交易系统（盈透证券、Alpaca、QuantConnect）、MLOps 与治理（漂移检测、安全上线、熔断机制、特征库、实验跟踪），以及把建成的策略持续*运行*下去所面临的实际问题。
- **生成式人工智能**：以美国证券交易委员会（SEC）披露文件为依据的检索增强生成、知识图谱与图检索增强生成（Graph RAG），以及由多个自主智能体协作的研究系统。
- **因果机器学习**：使用双重机器学习（Double ML）、贝叶斯结构时间序列和因果发现，分辨真实效应与虚假相关。
- **强化学习**：最优执行、考虑库存的做市和深度对冲。
- **合成金融数据**：介绍 TimeGAN、Tail-GAN、Sig-CWGAN 和基于扩散模型的生成器，用于历史数据不足时的验证。

研究方法的严谨性贯穿全书。书中明确划出探索与验证之间的*证据边界*，始终采用向前滚动交叉验证，并正面处理会让大多数回测悄然失去效力的多重检验与过拟合问题。介绍的工具包括折减夏普比率（Deflated Sharpe Ratio）、Rademacher Anti-Serum 和 White 现实检验（White’s Reality Check）；同时还用保形预测给出可信的不确定性估计。

数据层改用 **Polars**，通过表达式快速处理数据。每章均提供**可复现的 Docker 环境**，便于在不同机器上重现结果。PyTorch、LightGBM、Optuna 和 Plotly 则补全了建模与可视化工具。

<a id="nine-case-studies"></a>

### 九项案例研究

贯穿第三版的主线是**[九项案例研究](case_studies/)**。ETF、加密资产永续合约、日内股票、期权、外汇、期货和股票因子面板，全都走过*同一套*流程：从原始数据和标签出发，构建特征与模型，进行回测、分析成本、叠加风险管理，最后评估是否具备部署条件。把同一套严谨流程用到九个差异显著的市场，可以看清它在哪里有效、在哪里失效，以及背后的原因。

| 案例研究 | 资产类别 | 频率 | 研究内容 |
|---|---|---|---|
| [ETF](case_studies/etfs/) | 跨资产类别的 ETF | 日度 | 100 只 ETF 的跨资产动量与均值回归 |
| [加密资产永续合约](case_studies/crypto_perps_funding/) | 加密资产 | 每 8 小时 | 永续合约的资金费率套利 |
| [纳斯达克 100](case_studies/nasdaq100_microstructure/) | 股票 | 15 分钟 | 从订单流与限价订单簿（LOB）中提取日内微观结构信号 |
| [标普 500 股票与期权](case_studies/sp500_equity_option_analytics/) | 股票与期权 | 日度 | 用隐含波动率特征改进选股 |
| [美国公司特征](case_studies/us_firm_characteristics/) | 股票 | 月度 | 公司层面的特征面板，包括规模、价值、动量和质量 |
| [外汇货币对](case_studies/fx_pairs/) | 外汇 | 日度 | 主要货币对的套息和动量 |
| [CME 期货](case_studies/cme_futures/) | 期货 | 日度 | 商品与金融期货的期限结构及展期收益信号 |
| [标普 500 期权](case_studies/sp500_options/) | 期权 | 日度 | 仅使用期权的策略，包括跨式组合与 Delta 对冲头寸 |
| [美国股票](case_studies/us_equities_panel/) | 股票 | 日度 | 广泛覆盖美国股票横截面，考察经典因子暴露 |

---

<a id="courses-and-workshops"></a>

## 课程与工作坊

直播班、单日工作坊和免费讲座均在 [Maven](https://maven.com/stefan-jansen?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_stefan_jansen) 排期。以下列表每天根据该课程表生成。

<!-- offerings:all start -->
<a id="machine-learning-for-trading"></a>

### 机器学习交易

从头到尾学习本仓库实现的工作流程。

| 时间 | 课程 | 学完后能做什么 |
|---|---|---|
| 自定进度 | [基础课程](https://maven.com/stefan-jansen/ml4t-foundations?utm_source=github&utm_medium=readme&utm_campaign=foundations_self_paced&utm_content=readme_offering_ml4t_foundations) | 自己搭建端到端的机器学习交易流程，收集证据，明确它能够支持哪些结论、还有哪些结论得不到支持。 |
| 2026 年 12 月 12 日 | [AI 智能体时代的机器学习交易](https://maven.com/stefan-jansen/ml4t-ai-agents?promoCode=ML4T-WS-50&utm_source=github&utm_medium=readme&utm_campaign=trading_workshop_20261212&utm_content=readme_offering_ml4t_ai_agents) | 从一个 ETF 策略构想出发，完成贴近实际的交易模拟。 |
| 2027 年 2 月 11 日至 4 月 29 日 | [从研究到生产](https://maven.com/stefan-jansen/research-to-production?utm_source=github&utm_medium=readme&utm_campaign=r2p_20270211&utm_content=readme_offering_research_to_production) | 从研究问题起步，形成已核算成本并纳入监控的策略，并留下让他人能够核查结果的完整证据记录。 |

**免费直播**，所有报名者均会收到录像：[《机器学习交易》第三版：从数据到 AI 智能体](https://maven.com/p/71e502?utm_source=github&utm_medium=readme&utm_campaign=lesson_71e502&utm_content=readme_lesson_71e502)（12 月 23 日星期三，美国东部时间上午 11:00／UTC 16:00）· [利用 AI 智能体构建机器学习交易策略](https://maven.com/p/f4e7f5?utm_source=github&utm_medium=readme&utm_campaign=lesson_f4e7f5&utm_content=readme_lesson_f4e7f5)（1 月 21 日星期四，美国东部时间上午 11:00／UTC 16:00）。

**近期讲座**，报名后可免费获取录像：[机器学习交易研究的开源工具](https://maven.com/p/bb56cd?utm_source=github&utm_medium=readme&utm_campaign=trading_ll_20261125&utm_content=readme_recording_bb56cd)（11 月 25 日）· [利用 AI 智能体搭建机器学习交易研究流程](https://maven.com/p/b7d06f?utm_source=github&utm_medium=readme&utm_campaign=trading_ll_20261118&utm_content=readme_recording_b7d06f)（11 月 18 日）。

<a id="agentic-systems"></a>

### 智能体系统

设计推理过程可供审查的多智能体系统。

| 时间 | 课程 | 学完后能做什么 |
|---|---|---|
| 2027 年 2 月 6 日 | [智能体工程：构建、评估并部署 AI 智能体](https://maven.com/stefan-jansen/agent-engineering?utm_source=github&utm_medium=readme&utm_campaign=agent_workshop_20270206&utm_content=readme_offering_agent_engineering) | 从智能体基础入手，完成一个实际运行的多智能体系统，并用配套评测工具检验系统是否有效。 |

**免费直播**，所有报名者均会收到录像：[如何使用 ReAct、反思和规划构建 AI 智能体](https://maven.com/p/c08373?utm_source=github&utm_medium=readme&utm_campaign=lesson_c08373&utm_content=readme_lesson_c08373)（1 月 7 日星期四，美国东部时间上午 11:00／UTC 16:00）。

**近期讲座**，报名后可免费获取录像：[如何评估 AI 智能体：从运行轨迹到发布决策](https://maven.com/p/1829d6?utm_source=github&utm_medium=readme&utm_campaign=lesson_1829d6&utm_content=readme_recording_1829d6)（12 月 10 日）。

*两个班期之间，可通过 [**Insights** 通讯](https://insights.ml4trading.io/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home)按周跟进这些主题。每一期都从具体资料讲起。*
<!-- offerings:all end -->

---

<a id="the-code-chapter-by-chapter"></a>

## 逐章阅读代码

每章对应一个目录，打开后首先看到章节指南。指南标出了各小节对应的实现笔记本，并列出每本笔记本所需的数据。纸书不刊登代码清单，本仓库就是查看具体实现的地方：读完一章，再打开对应目录。全书以导论开篇、以总结收尾，中间六个部分与研究工作流程一一对应。

<a id="introduction"></a>

### 导论

| 章节 | 内容 |
|---|---|
| **[1. 研究流程就是你的交易优势](01_process_is_edge/)** | 为什么流程纪律比模型的复杂程度更重要；如何把 ML4T 工作流程理解为从研究通往生产的体系；如何从因子收益和宏观指标中识别市场状态，以及怎样划定探索与验证之间的证据边界。 |

<a id="part-i---financial-data-chapters-2-5"></a>

### 第一部分　金融数据（第 2–5 章）

后续研究都建立在本部分介绍的市场、金融工具与基础设施上。内容包括数据来源分类、把交易所原始消息汇总成可直接构造特征的行情柱、使用各历史时点可知的基本面数据，以及为稳健性验证构建合成历史序列。

| 章节 | 内容 |
|---|---|
| **[2. 金融数据全景](02_financial_data_universe/)** | 考察八类资产，量化幸存者偏差，对 Parquet、DuckDB、kdb+、TimescaleDB 等存储方案进行基准测试，并介绍贯穿全书的数据质量框架。 |
| **[3. 市场微观结构](03_market_microstructure/)** | 解析纳斯达克 ITCH 消息，利用多种来源重建限价订单簿，验证 Lee–Ready 成交方向分类并比较不同的行情柱采样法。本章样本中，成交金额柱的收益率分布最接近正态分布。 |
| **[4. 基本面数据与另类数据](04_fundamental_alternative_data/)** | 构建遵循历史时点的 SEC EDGAR 数据流程，跨标识符体系匹配实体，分析宏观与商品基本面，并评估加密资产链上数据和预测市场（Kalshi、Polymarket）等另类数据。 |
| **[5. 合成金融数据](05_synthetic_data/)** | 介绍 TimeGAN、Tail-GAN、Sig-CWGAN、Diffusion-TS 及基于大语言模型的表格数据生成，并从保真度、实用性与隐私三个维度评估各方法。 |

<a id="part-ii---research-design-and-feature-engineering-chapters-6-10"></a>

### 第二部分　研究设计与特征工程（第 6–10 章）

先界定交易问题，再把数据变成可输入模型的信号。研究设计、标签、特征和评估方式共同决定了模型实际上能学到什么。

| 章节 | 内容 |
|---|---|
| **[6. 策略研究框架](06_strategy_definition/)** | 界定标的范围、决策时间表、成本模型、评估规程和运行日志。引入九项案例研究，以及贯穿第 7 至 20 章的向前滚动交叉验证规范。 |
| **[7. 定义学习任务](07_defining_the_learning_task/)** | 构建远期收益率、三重障碍和趋势扫描标签；使用信息系数、分位数组分析、可行性筛查；通过 BH-FDR 和折减夏普比率控制多重检验，并检查因果解释是否合理。 |
| **[8. 金融特征工程](08_financial_features/)** | 从价格等行情数据构建动量、反转、波动率、流动性、微观结构五类特征，再加入结构性、跨品种、宏观和日历特征，通过稳健性检验选择特征。 |
| **[9. 从模型中提取特征](09_model_based_features/)** | 从拟合后的模型提取平稳性诊断、卡尔曼滤波、傅里叶和小波频谱特征、GARCH 波动率和隐马尔可夫模型的状态概率。所有特征均遵守相应历史时点的信息可得性。 |
| **[10. 文本特征工程](10_text_feature_engineering/)** | 从词袋走向 Transformer，介绍 TF-IDF、Word2Vec 与 GloVe 嵌入、LSTM 序列模型、FinBERT 情绪分析、金融命名实体识别的微调，以及怎样把新闻与收益率联系起来构造信号。 |

<a id="part-iii---model-development-chapters-11-15"></a>

### 第三部分　模型开发（第 11–15 章）

在相同的九项案例研究中应用五类模型。每一类都以线性模型为比较基准。

| 章节 | 内容 |
|---|---|
| **[11. 机器学习流程](11_ml_pipeline/)** | 以岭回归、LASSO 和弹性网络作为后续模型必须超越的基准，用逻辑回归预测方向，通过 SHAP 解释模型，并以保形预测刻画不确定性。对比九项案例的实证结果。 |
| **[12. 梯度提升与高级表格数据模型](12_gradient_boosting/)** | 通过 Optuna 对 XGBoost、LightGBM 和 CatBoost 做多目标调参，与深度表格模型 TabPFN 和 TabM 比较；以 TreeSHAP 解释模型。在多数案例中，梯度提升是表现最好的表格数据模型。 |
| **[13. 时间序列深度学习](13_dl_time_series/)** | 结合围绕 LTSF-Linear 的争论，考察 LSTM、N-BEATS、PatchTST、iTransformer、TFT、TSMixer、TCN 和 Mamba，给出选择框架，并用跨数据集的证据说明增加深度在何种情况下有用。 |
| **[14. 潜在因子模型](14_latent_factors/)** | PCA 特征投资组合、具有时变载荷的 IPCA、条件与监督式自编码器、随机折现因子（SDF）的对抗估计，以及收益率曲线分解。 |
| **[15. 因果机器学习](15_causal_estimation/)** | 用双重机器学习分离因子的处理效应，用贝叶斯结构时间序列估计事件影响，并通过 PCMCI、NOTEARS 和 VAR-LiNGAM 做因果发现。 |

<a id="part-iv---strategy-implementation-chapters-16-20"></a>

### 第四部分　策略实施（第 16–20 章）

让预测落到可部署的策略上，依次研究回测、投资组合构建、成本、风险和综合分析。

| 章节 | 内容 |
|---|---|
| **[16. 策略模拟](16_strategy_simulation/)** | 把回测当作证伪手段。明确交易规程、比较向量化与事件驱动引擎、建立 ETF 基准并开展市场状态诊断，再用折减夏普比率、Rademacher Anti-Serum 和 White 现实检验控制过拟合。 |
| **[17. 投资组合构建](17_portfolio_construction/)** | 从模型评分到投资组合，介绍均值–方差优化及其陷阱、层次风险平价、凯利准则、基于保形预测的仓位管理和深度学习资产配置，并在受控条件下对比不同的配置方法。 |
| **[18. 交易成本](18_transaction_costs/)** | 交易成本分类、买卖价差估计、市场冲击校准、执行算法（VWAP、TWAP、Almgren–Chriss）以及交易成本分析，并说明不同资产类别的盈亏平衡成本为何相差很大。 |
| **[19. 风险管理](19_risk_management/)** | 用 VaR 和 CVaR 衡量尾部风险，控制回撤与路径风险，按因子和行业分解风险，开展压力测试，使用自适应风险控制、深度对冲和紧急停机机制。叠加风险控制的效果取决于具体策略。 |
| **[20. 策略综合分析](20_strategy_synthesis/)** | 九项实验揭示了从预测到策略的哪些规律？考察信息系数（IC）与夏普比率的脱钩、投资管理基本定律的诊断、不同模型家族的逐层比较、扣除成本后收益能否保留，以及策略在留出集上失效的方式。 |

<a id="part-v---advanced-ai-chapters-21-24"></a>

### 第五部分　高级人工智能（第 21–24 章）

介绍强化学习、大语言模型、知识图谱和自主智能体在金融领域的应用。

| 章节 | 内容 |
|---|---|
| **[21. 用强化学习执行交易与对冲](21_rl_execution_hedging/)** | 把金融问题表述为马尔可夫决策过程（MDP），介绍 DQN、PPO、SAC、最优执行、管理库存的做市、用 PFHedge 进行深度对冲、以逆强化学习还原策略，以及模拟与实盘的差距。 |
| **[22. 面向金融研究的检索增强生成](22_rag_financial_research/)** | 用 SEC 披露文件为生成内容提供依据。讲解数据导入、领域专用嵌入、混合检索与重排、带约束的提示、评估与失败诊断，以及向智能体工作流程过渡的方式。 |
| **[23. 知识图谱](23_knowledge_graphs/)** | 图基础设施的投入在什么情况下划算？从 SEC 文件构图，用 Graph RAG 支持多跳推理，将图神经网络生成的嵌入向量与图的中心性指标作为机器学习特征，分析金融网络并防止时间信息泄漏。 |
| **[24. 自主智能体](24_autonomous_agents/)** | 介绍 ReAct、思维树（Tree of Thoughts）和 Reflexion 架构、记忆系统、工具接口约定、工程栈（LangGraph、Claude SDK）、能维护状态的股票研究智能体、通过对抗式辩论开展的多智能体预测，以及生产环境中的可靠性。 |

<a id="part-vi---production-chapters-25-26"></a>

### 第六部分　生产运行（第 25–26 章）

把策略投入实盘，建立交易系统以及维持其持续运行所需的基础设施。

| 章节 | 内容 |
|---|---|
| **[25. 实盘交易系统](25_live_trading/)** | 用一套框架连接研究与生产，对接盈透证券和 Alpaca，使用 QuantConnect 等托管平台，管理订单生命周期、验证流程并检查上线准备是否充分。 |
| **[26. MLOps 与治理](26_mlops_governance/)** | 区分流程偏离和业绩衰减两类失效原因，介绍漂移检测、安全发布模型、熔断机制、特征库和实验跟踪。 |

<a id="conclusion"></a>

### 总结

| 章节 | 内容 |
|---|---|
| **[27. 系统化的优势](27_systematic_edge/)** | 系统化研究理念、量化职业路径、学习资源、研究前沿，以及怎样建立自己的交易优势。本章与第 1 章首尾呼应：持久的优势来自研究流程。 |

---

<a id="quick-start"></a>

## 快速开始

**初次接触本仓库，建议依次阅读下面三份指南。**

1. **[这个仓库能帮你完成哪些工作](docs/what-this-is.md)**。安装之前花五分钟，了解哪些结果能用一条命令复现，修改配置能实现什么，哪些任务需要较多算力或按许可使用的数据，以及作者没有承诺提供哪些功能。
2. **[安装指南](docs/installation.md)**。详细介绍 Linux、Windows WSL2、macOS、Docker 和 GPU 的安装方法。
3. **[运行笔记本](docs/running-notebooks.md)**。了解案例研究流程、运行日志，以及怎样在保留已下载结果的前提下开展实验。

下列命令都应在自己电脑的终端中输入，并**从仓库根目录**运行。GitHub 网页不用于执行这些命令。刚开始使用命令行，可以先读**[开始之前](docs/installation.md#before-you-begin)**。

<a id="1-clone-and-install"></a>

### 1. 克隆仓库并安装

```bash
git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
cd machine-learning-for-trading
cp .env.example .env   # 默认配置可直接使用，开始学习时无需修改
```

接下来选一种环境。**方案 A：Docker。** 镜像自带所有依赖，无需编译器：

```bash
docker compose pull ml4t
```

**方案 B：本地 `uv` 环境。** 适用于 macOS、Linux 或 WSL2。请使用 `uv` 自带的安装程序。许多现行系统没有 `pip`，或者会拒绝通过它安装：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env   # 安装程序给出的命令，让当前终端立即在 PATH 中找到 uv
uv sync
```

方案 B 会从源代码编译若干依赖，`scikit-learn` 就是其中之一。因此，需要 C/C++ 编译器以及 Python 头文件。在 Ubuntu、Debian 和 WSL2 上使用 `sudo apt install build-essential python3-dev`，在 macOS 上使用 `xcode-select --install`。请预留约 **16 GB** 磁盘空间，其中环境约 11 GB，免费数据集约 4 GB，Git 历史约 0.9 GB。

| 平台 | 建议方案 | 理由 |
|---|---|---|
| Linux | 两种均可 | 每次发布都会验证两条安装路径。 |
| 搭载 Apple Silicon 的 macOS | **B** | 每次发布前都会在真实硬件上走一遍本地安装流程。主要在两种情况下值得为 Docker 腾出磁盘空间：需要运行那十二本预先执行过、没有 arm64 构建版本的 `ml4t-py312` 笔记本，或者需要做第 2 章容器化数据库的基准测试。 |
| 搭载 Intel 处理器的 macOS | **A** | PyTorch 没有发布 macOS x86_64 的 wheel 安装包，因此本地方案无法解析依赖。 |
| Windows | 两种均可，但都须**在 WSL2 内**运行 | 以管理员身份打开 PowerShell，运行 `wsl --install -d Ubuntu`，重启后再运行一遍。第一次通常只安装 WSL 运行时，没有安装 Linux 发行版。随后在 Ubuntu 终端中按照 Linux 安装步骤操作。直接安装到 Windows 的 Python 环境中无法正常工作，也不在本书支持范围内。 |

<a id="2-download-data"></a>

### 2. 下载数据

多数笔记本都需要数据集。可以先下载无需 API 密钥的免费数据：

```bash
uv run python data/download_all.py --free-only
```

该命令会获取七个数据集，总计约 **4 GB**，用时约十二分钟。其中绝大部分是第 4 章才开始使用的公司特征面板。如果想先下载约 75 MB，等章节用到该面板时再补上，可以运行：

```bash
uv run python data/download_all.py --free-only --skip-firm-characteristics
```

使用 Docker 时，用的是容器内的 Python。请在 Jupyter Lab 的终端（**File → New → Terminal，即“文件 → 新建 → 终端”**）运行同样的命令，省略 `uv run`。**[数据指南](data/README.md)**逐项介绍数据集、API 密钥配置、加载器和分层存储。

**可选：下载预计算结果。** 如果想直接研究第 11–20 章已发布的九项案例，无需重新训练，可以下载经过验证的登记库、预测结果、模型文件和回测产物：

```bash
uv run python scripts/download_artifacts.py
```

<a id="3-run-notebooks"></a>

### 3. 运行笔记本

先用下面这条命令确认安装。它会为每个组件打印一行 PASS 或 FAIL；只要有必需组件未通过，就会以非零状态码退出：

```bash
uv run python scripts/verify_installation.py                     # 方案 B
docker compose run --rm ml4t python scripts/verify_installation.py   # 方案 A
```

笔记本以成对的 [Jupytext](https://jupytext.readthedocs.io/) 文件保存，一份是 `.py` 源文件，另一份是由其生成的 `.ipynb`。`uv sync` 已经安装了 Jupyter Lab。在仓库根目录按以下两种方式中的**一种**启动它：

```bash
# 方案 B：本地 uv。请打开终端打印的完整网址，包括访问令牌。
ML4T_DATA_PATH="${ML4T_DATA_PATH:-$PWD/data}" uv run jupyter lab

# 方案 A：Docker。随后在浏览器中打开 http://localhost:8888，无需令牌。
docker compose up ml4t
```

本地启动命令前的 `ML4T_DATA_PATH` 为加载器提供绝对路径。Jupyter 会以每本笔记本所在的章节目录作为工作目录；若不指定数据位置，加载器就会在章节目录中查找并报告数据集缺失。命令会沿用你已导出的变量值，未设置时默认使用仓库的 `data/` 目录。Docker 路径无需此前缀，Compose 文件已经在容器内设置了该变量。**[运行笔记本](docs/running-notebooks.md)**提供第一本笔记本的操作示例，并详细介绍案例流程、Papermill 参数和开展实验的方法。

<a id="docker-images"></a>

### Docker 镜像

多数笔记本都能使用默认的 **ml4t** 镜像。少数需要专用镜像，相应笔记本会在开头说明。完整细节见 **[Docker 环境指南](envs/README.md)**。

| 镜像 | 涵盖内容 | 何时使用 |
|---|---|---|
| `ml4t` | 全部 27 章及 9 项案例（CPU） | 默认选择 |
| `ml4t-gpu` | 同一个 `ml4t` 镜像，通过 NVIDIA 运行时（`--profile gpu`）运行 | 深度学习章节 |
| `ml4t-py312` | Python 3.12，供 signatory、esig、gensim、tfcausalimpact 使用 | 约 10 本笔记本 |
| `benchmark` | 数据库客户端（TimescaleDB、ClickHouse、QuestDB、InfluxDB） | 第 2 章的存储基准测试 |
| `rapids` | RAPIDS cuML 与 LightGBM CUDA，需在本地构建 | 第 12 章的一项 GPU 基准测试 |

---

<a id="companion-resources"></a>

## 配套资源

各章会用到以下三类内容。正文未逐一转载，读者可在[配套网站](https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home)查阅。

- **[112 篇基础知识导读](https://ml4trading.io/primer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_primer)**。这些免费公开的讲解每页介绍一个概念，补足章节假定读者已经掌握的知识，例如限价订单簿的运作机制、双时态数据模型、分数阶差分、因子研究中的多重检验、保形预测、折减夏普比率、层次风险平价、Almgren–Chriss 交易执行和向前滚动验证。无需安装软件，注册免费账号即可阅读。
- **[61 项智能体技能](https://ml4trading.io/skills/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_skills)**。这些是供编程智能体使用的任务操作指南，每一项都包含人工研究中同样必要的检查，以防范前视偏差、信息泄漏和多重检验问题。它们覆盖整个研究循环，包括构建行情柱和三重障碍标签、选择特征、剔除重叠样本的向前滚动交叉验证、成本模型与绩效报告、仓位管理、紧急停机和实盘监控。技能目录可免费浏览；打开详细说明需要网站账号。技能以 Markdown 编写，采用 Apache-2.0 许可。通过 `scripts/install.sh` 从 [`ml4t/skills`](https://github.com/ml4t/skills) 安装时，脚本会将它们平铺到你的智能体读取技能的目录。
- **[六个 Python 库](https://ml4trading.io/libraries/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_libraries)**。各库分别承载工作流程的一个阶段，共同支撑笔记本使用的研究流程。每个库都是可用于生产的独立软件包，自带文档，也可单独使用。

| 库 | 阶段 | 用途 | 源代码 |
|---|---|---|---|
| [`ml4t-data`](https://ml4trading.io/docs/data/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_data) | 数据 | 通过一个接口从 19 家以上的供应商获取市场数据 | [`ml4t/data`](https://github.com/ml4t/data) |
| [`ml4t-engineer`](https://ml4trading.io/docs/engineer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_engineer) | 信号 | 构建特征、标签与非传统行情柱，准备数据集并防止信息泄漏 | [`ml4t/engineer`](https://github.com/ml4t/engineer) |
| [`ml4t-models`](https://ml4trading.io/docs/models/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_models) | 模型 | 为金融场景提供潜在因子、随机折现因子（SDF）、直接预测和投资组合学习方法 | [`ml4t/models`](https://github.com/ml4t/models) |
| [`ml4t-diagnostic`](https://ml4trading.io/docs/diagnostic/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_diagnostic) | 评估 | 检验特征、诊断策略、计算折减夏普比率 | [`ml4t/diagnostic`](https://github.com/ml4t/diagnostic) |
| [`ml4t-backtest`](https://ml4trading.io/docs/backtest/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_backtest) | 策略 | 模拟真实成交条件的事件驱动回测 | [`ml4t/backtest`](https://github.com/ml4t/backtest) |
| [`ml4t-live`](https://ml4trading.io/docs/live/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_live) | 部署 | 对接经纪商开展生产交易 | [`ml4t/live`](https://github.com/ml4t/live) |

---

<a id="repository-layout"></a>

## 仓库目录结构

```text
machine-learning-for-trading/
├── 01_process_is_edge/ … 27_systematic_edge/   27 章，每章均含成对的 Jupytext .py 与 .ipynb 文件和一份 README
├── case_studies/   九个数据集贯穿完整流程（第 6 章 → 第 20 章）
├── data/   各数据集的下载脚本和加载器 → data/README.md
├── utils/   共享配置、路径、绘图样式、建模与交叉验证代码 → utils/README.md
├── scripts/   读者工具（检查安装、同步笔记本、管理研究产物）→ scripts/README.md
├── tests/   通过 CI 执行 Papermill 笔记本和单元检查 → tests/README.md
├── envs/   各镜像的 Dockerfile → envs/README.md
├── docs/   仓库能力说明、安装指南与运行笔记本指南
├── docker-compose.yml   全部 Docker 服务
├── pyproject.toml · uv.lock   由 uv 锁定的依赖项
└── matplotlibrc   图形样式，在仓库根目录运行时自动应用
```

---

<a id="community"></a>

## 读者社区

读者可以在 ML4T Discord 上一起研读材料，讨论某一章或某个案例、解决数据与安装问题，也可以交流自己用这六个库在做的项目。直播课学员的班级频道也设在同一个服务器上。

[加入 Discord](https://discord.gg/Jdh9EANngc)。

---

<a id="contributing-and-feedback"></a>

## 参与贡献与反馈

发现错误、失效的链接，或者有改进建议？欢迎读者指正、提问，这些反馈帮助作者持续更新代码。

- **报告问题**：[在 GitHub 上新建 issue](https://github.com/stefan-jansen/machine-learning-for-trading/issues)。
- **网站与联系方式**：[ml4trading.io](https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home)。

---

<a id="license"></a>

## 许可与版权

代码采用 [MIT 许可证](LICENSE)。书籍内容 © 2026 Stefan Jansen，保留所有权利。

`data/equities/market/sp500/daily_bars.parquet` 的版权归 AlgoSeek LLC 所有。AlgoSeek 授权本仓库向本书读者再分发该文件，并保留对它的全部权利。使用该数据发表成果时，请注明来源为 [algoseek.com](https://algoseek.com)。MIT 许可证适用于代码，该数据文件另按上述授权使用。详见[数据指南](data/README.md#attribution)。

<p align="center">
  <a href="https://amzn.to/4eigy2F">获取本书</a> •
  <a href="https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home">ml4trading.io</a> •
  <a href="https://github.com/stefan-jansen/machine-learning-for-trading">GitHub</a>
</p>
