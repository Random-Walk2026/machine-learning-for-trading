<a id="chapter-24-autonomous-agents"></a>

# 第 24 章　自主智能体（Chapter 24: Autonomous Agents）

量化金融日益依赖能够超越固定预测函数的系统。先前各章用机器学习模型从结构化数据估计收益或其他目标；本章转向智能体工作流程。系统会收集证据、调用工具、维护状态、协调中间步骤，并产出可供复核、重放、评分及审计的记录。

<a id="learning-objectives"></a>

## 学习目标

- 说明智能体流程在哪些量化金融任务中增添价值，何时用传统统计方法、规则系统或批处理流程更合适。
- 区分 ReAct、思维树（Tree of Thoughts）与 Reflexion 的作用，并为证据驱动的金融任务选取合适的推理预算。
- 设计明确的状态与记忆模式，支持来源追溯、检查点、重放、模式演进及事件揭晓后的评估。
- 为研究、预测和流程智能体制定稳健的工具契约、结构化输出、来源策略及上下文设计规则。
- 比较单智能体、多智能体及操作执行器式架构，规划从 Notebook 原型到运营服务的迁移，同时保持过程可见、可控。
- 构建证据优先的预测流程，涵盖结构化输出提取、轨迹检查、可重放记录、预测聚合、校准及评估。
- 设计权限及操作范围有界的研究迭代执行器，调用编程、数据、登记库和技能检索工具，同时保留可审计性与人工复核。
- 定义使智能体输出可供决策使用的运营、统计及安全控制，包括历史时点完整性、考虑数据污染的测试、可观测性、策略门槛、沙箱隔离及人工审批边界。

<a id="sections"></a>

## 章节内容

<a id="241-from-prediction-functions-to-agentic-workflows"></a>

### 24.1 从预测函数到智能体工作流程

大语言模型改变了量化工作的结构（Korinek，2025）。传统流程通过固定变换将工程化特征映射到输出：模型接收特征向量，返回预测。**智能体流程增加了一个自适应层**，可以检查证据、判断还缺哪些信息、调用工具检索这些信息，并在生成输出前更新持久状态。

- [`01_react_reasoning`](01_react_reasoning.ipynb) - 重放已录制的 ReAct 会话，展示服务提供方的选择、范围受限的搜索和原始消息轨迹。合成流程测试均有明确标记。
- [`02_tool_contracts`](02_tool_contracts.ipynb) - 使用明确标记的合成搜索样例，演示带类型约束的工具模式、参数验证、来源追溯，以及如何按域名筛选返回结果。
- [`03_state_and_memory`](03_state_and_memory.ipynb) - 使用明确标记的教学样例，演示显式状态、检查点的保存与恢复，以及针对覆盖度、时效性和一致性设置的放行条件。
- [`04_research_agent`](04_research_agent.ipynb) - 只有在证据已留存且预测理由附有引用时，才接纳取值有限的预测概率。证据不足时不作预测，运行失败时保留已有轨迹。
- [`05_aggregation_math`](05_aggregation_math.ipynb) - 使用明确标记的数学样例，演示预测聚合、两种概率极端化方法（线性 Neyman 极端化和对数赔率极端化），以及如何在留出数据上拟合 Platt 校准模型。
- [`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb) - 将对获接纳的智能体预测取平均、可选辩论、监督智能体附有引用的高置信度更新，以及固定的 AIA 对数赔率修正串联起来。10 月新录制的运行保留了针对一个尚未揭晓的问题实际发生的模型与工具调用。
- [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) - 保存并恢复一组历史问题，对十道题中的八道评分，并区分正当评分与诊断指标。演示留出拟合、覆盖度、范围受限的搜索策略及若干注入检测测试。
- [`10_framework_comparison`](10_framework_comparison.ipynb) - 使用原生 Python 和 LangGraph 分别执行相同的流程阶段，包括一次合成的拒答测试。CrewAI 仅展示配置，未声称已实际运行，也未报告运行时长。

<a id="242-cognitive-architectures--how-agents-reason"></a>

### 24.2 认知架构：智能体如何推理

推理模式是智能体设计的基础，同时只是系统的一层。这些模式继承了思维链提示（Wei 等，2023）的研究，即显式展示中间推理步骤，可以在无需微调时提高多步任务准确性。Li 等（2025）综述了从快速模式匹配到审慎多步搜索的 LLM 推理架构。在生产环境中，推理质量还取决于工具契约、状态可见性和评估基础设施，后文将逐一讨论。本节介绍三种核心框架，并解释各自的额外复杂度何时值得。

- [`01_react_reasoning`](01_react_reasoning.ipynb) - 重放已录制的 ReAct 会话，展示服务提供方的选择、范围受限的搜索及原始消息轨迹。用合成数据进行的流程测试均明确标注。

<a id="243-agent-memory--state-persistence-and-replay"></a>

### 24.3 智能体记忆：状态、持久化与重放

选好推理模式后，下一步是设计记忆。在金融智能体流程中，记忆决定系统是否可测试、可审计。单次提示或许就能产生貌似合理的回答，但能持续使用的流程需要在多个时间尺度上显式保留记忆：单个推理步内、整个任务会话内，以及相隔数周或数月的不同会话间。

- [`03_state_and_memory`](03_state_and_memory.ipynb) - 用有明确标记的教学样例，演示显式状态、检查点的保存与恢复，以及覆盖率、新鲜度和一致性检查。

<a id="244-tool-integration--contracts-controls-and-context-engineering"></a>

### 24.4 工具集成：契约、控制与上下文设计

状态定义好后，下一个需要控制的环节是工具集成。工具把模型推理变成可核验的操作，例如取得股票报价、查询披露文件索引或计算滚动统计量。在金融应用中，工具设计对智能体质量的影响往往超过提示设计，甚至超过模型选择。

- [`02_tool_contracts`](02_tool_contracts.ipynb) - 用带标识的合成搜索样例，演示具有类型约束的工具模式、参数验证、来源记录和对返回域名的筛选。

<a id="245-the-engineering-stack--frameworks-and-migration"></a>

### 24.5 工程技术栈：框架与迁移

已明确工具与状态需求后，选择框架便是实现问题。常见比较只问哪个软件库的基准分数最高，但对金融智能体流程，更具约束力的通常是状态是否可见、能否重放及策略能否强制执行。应当问，哪个框架最能支撑目标流程要求的控制措施。

- [`10_framework_comparison`](10_framework_comparison.ipynb) - 在共用阶段上运行原生 Python 与 LangGraph，包括一次合成拒答测试。CrewAI 只展示配置，未声称实际执行，也未报告运行时间。

<a id="246-designing-the-research-agent-at-the-heart-of-the-pipeline"></a>

### 24.6 设计预测流程中的核心研究智能体

先在单智能体场景落实前几节的设计。流程只读并由证据驱动，通过网络搜索及已提供的材料，为一个事件问题给出概率预测。每项获准采用的预测都须留存证据，且理由中须注明引用。先持久保存足够材料供重放和核查，再将同样的控制组合进多智能体流程。输出模式含有概率字段，并不代表原始研究概率已经校准。

- [`04_research_agent`](04_research_agent.ipynb) - 只有预测概率有限、保留了证据且理由附有引用时才接纳结果。缺乏支持时拒答，发生故障时保留部分运行轨迹。

<a id="247-multi-agent-forecasting-systems"></a>

### 24.7 多智能体预测系统

*§24.6* 建立了单智能体研究基准。本节将其扩展为多智能体预测架构，以提高概率预测的质量、支持追溯并使评估可复现。综合项目构建的是预测系统，不承担自主交易引擎的职能。其设计借鉴了 AIA Forecaster 和 AlphaAgents。

- [`05_aggregation_math`](05_aggregation_math.ipynb) - 使用明确标记的数学样例，演示预测聚合、两种概率极端化方法（线性 Neyman 极端化和对数赔率极端化），以及如何在留出数据上拟合 Platt 校准模型。
- [`06_multi_agent_research`](06_multi_agent_research.ipynb) - 重放并行研究智能体的运行，比较结果对聚合方式的敏感性。各智能体意见一致或存在分歧，都不足以证明它们提供了独立信息，也不足以证明预测准确。
- [`07_adversarial_debate`](07_adversarial_debate.ipynb) - 重放看多与看空双方的辩论，跟踪双方概率估计之差，并演示如何检测共识。估计值发生变化，本身不能证明预测有所改善。
- [`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb) - 将对获接纳的智能体预测取平均、可选辩论、监督智能体附有引用的高置信度更新，以及固定的 AIA 对数赔率修正串联起来。10 月新录制的运行保留了针对一个尚未揭晓的问题实际发生的模型与工具调用。
- [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) - 保存并恢复一组历史问题，对十道题中的八道评分，并区分正当评分与诊断指标。演示留出拟合、覆盖度、范围受限的搜索策略及若干注入检测测试。
- [`10_framework_comparison`](10_framework_comparison.ipynb) - 使用原生 Python 和 LangGraph 分别执行相同的流程阶段，包括一次合成的拒答测试。CrewAI 仅展示配置，未声称已实际运行，也未报告运行时长。

<a id="248-the-ml4t-research-agent"></a>

### 24.8 ML4T 研究智能体

*§24.6* 与 *§24.7* 的流程以返回一个校准概率告终。这类系统有其价值，配套网站也运行了在线多智能体预测器；但它们交付的更接近事件预测，与本书前几部分逐步建立的系统化交易研究流程仍有距离。*第 20 章* 已让九个案例走过该研究流程，抵达第一个决策节点。

- [`11_research_operator`](11_research_operator.ipynb) - 重放两次存档的操作执行器实验，考察它如何使用案例产物。实时 Bash 默认在宿主机上运行，除非调用方另行提供外部隔离。

<a id="249-preparing-for-production"></a>

### 24.9 为生产环境做准备

预测智能体原型即使在 Notebook 里表现不错，仍可能在生产中失败。常见原因包括非确定性、隐性数据泄漏、观测能力薄弱及成本失控。定义好综合项目架构后，下一步是建立运营稳健性，让关于预测质量的说法经得起决策检验。本章通过实际演示完成过渡：系列 Notebook 最后使用配置方案、预测市场连接器、持久存储、评估命令与发布任务，将预测流程包装为生产演示系统。

- [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) - 保存并恢复历史题组，对十道题中的八道评分，并区分正当评分与诊断指标。演示留出拟合、覆盖、受限搜索策略及若干注入检测测试。

<a id="2410-security-and-governance"></a>

### 24.10 安全与治理

以 *§24.9* 的生产控制为基础，本节明确金融智能体的安全与治理要求。安全始于架构：默认只读预测和研究，可以减少攻击面，简化策略执行。生产演示也遵守该边界，获取市场数据、搜索证据、保存预测并发布产物，不会自动下单或投入资金。无论选用哪个框架，只要接触金融数据或为决策者提供输出，就应在部署前落实这里的控制。

- [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) - 保存并恢复历史题组，对十道题中的八道评分，并区分正当评分与诊断指标。演示留出拟合、覆盖、受限搜索策略及若干注入检测测试。

<a id="running-the-notebooks"></a>

## 运行 Notebook

默认离线模式重放已存的模型与工具调用，或使用明确标注的数学及故障样例。历史记录附带来源及其局限。实时模式需配置模型和搜索提供方，集成不可用时会明确报错。

恢复的已结算题组用来演示评分与数据污染，不构成无污染的预测能力测试。10 月新录制的样本验证了系统确曾在未结算问题上执行，当时没有可报告的准确率。示例展示公开的 AIA 原则，未复现桥水的专有提示、数据或其报告的表现。

确实需要付费或本地模型调用时才设置 RUN_LIVE。解读概率之前，查看存档题目、结算规则、信息截止日、消息、证据及状态。有引用就可以查验来源，但不能仅凭引用存在就认定理由中的每项主张可靠。

```bash
# 从仓库根目录运行
uv run python 24_autonomous_agents/<notebook>.py

# 禁用网络和凭据，验证所有 Notebook
uv run python scripts/verify_ch24_notebooks.py
```

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**进阶**

- [正当评分规则（Proper Scoring Rules）](https://ml4trading.io/primer/proper-scoring-rules/)
- [金融事件预测的正当评分规则（Proper Scoring Rules for Financial Event Forecasts）](https://ml4trading.io/primer/proper-scoring-rules-for-financial-event-forecasts/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Irene Aldridge et al.** (2025). [Agentic Artificial Intelligence in Finance: A Comprehensive Survey](https://doi.org/10.2139/ssrn.5803628).（金融领域的智能体人工智能：综合综述）
- **Rohan Alur et al.** (2025). [AIA Forecaster: Technical Report](https://doi.org/10.48550/arXiv.2511.07678).（AIA Forecaster 技术报告）
- **Andrew Ang et al.** (2026). [The Self Driving Portfolio: Agentic Architecture for Institutional Asset Management](https://doi.org/10.48550/arXiv.2604.02279).（自驱动投资组合：面向机构资产管理的智能体架构）
- **Chanyeol Choi et al.** (2025). [FinDER: Financial Dataset for Question Answering and Evaluating Retrieval-Augmented Generation](https://doi.org/10.48550/arXiv.2504.15800).（FinDER：用于问答和评估检索增强生成的金融数据集）
- **Francesco A. Fabozzi and Marcos López de Prado** (2025). [Implementing AI Foundation Models in Asset Management: A Practical Guide](https://doi.org/10.3905/jpm.2025.1.778). *The Journal of Portfolio Management*.（在资产管理中实施 AI 基础模型：实务指南）
- **Ziang Fang and Jason Moore** (2025). What AI Can (and Can't Yet) Do for Alpha.（人工智能在寻找 alpha 方面能做什么，又有哪些暂时做不到）
- **Yaxuan Kong et al.** (2024). [Large Language Models for Financial and Investment Management: Models, Opportunities, and Challenges](https://doi.org/10.3905/jpm.2024.1.646). *The Journal of Portfolio Management*.（面向金融与投资管理的大语言模型：模型、机会与挑战）
- **Anton Korinek** (2025). [AI Agents for Economic Research](https://doi.org/10.3386/w34202).（用于经济学研究的 AI 智能体）
- **Hoyoung Lee et al.** (2025). [Your AI, Not Your View: The Bias of LLMs in Investment Analysis](https://doi.org/10.48550/arXiv.2507.20957).（你的 AI 未必代表你的观点：投资分析中大语言模型的偏差）
- **Zhong-Zhi Li et al.** (2025). [From System 1 to System 2: A Survey of Reasoning Large Language Models](https://doi.org/10.48550/arXiv.2502.17419).（从系统一到系统二：具备推理能力的大语言模型综述）
- **Alejandro Lopez-Lira** (2025). [Can Large Language Models Trade? Testing Financial Theories with LLM Agents in Market Simulations](https://doi.org/10.48550/arXiv.2504.10789).（大语言模型能交易吗？在市场模拟中用 LLM 智能体检验金融理论）
- **Alejandro Lopez-Lira et al.** (2025). [The Memorization Problem: Can We Trust LLMs' Economic Forecasts?](https://doi.org/10.2139/ssrn.5217505).（记忆问题：大语言模型的经济预测值得信赖吗？）
- **OWASP** (2025). [OWASP Top 10 for LLM Applications 2025](https://genai.owasp.org/resource/owasp-top-10-for-llm-applications-2025/).（OWASP 2025 年大语言模型应用十大风险）
- **Noah Shinn et al.** (2023). [Reflexion: Language Agents with Verbal Reinforcement Learning](https://doi.org/10.48550/arXiv.2303.11366).（Reflexion：使用语言强化学习的语言智能体）
- **Jason Wei et al.** (2023). [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://doi.org/10.48550/arXiv.2201.11903).（思维链提示可激发大语言模型的推理能力）
- **Qianqian Xie et al.** (2024). [Finben: A holistic financial benchmark for large language models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/adb1d9fa8be4576d28703b396b82ba1b-Abstract-Datasets_and_Benchmarks_Track.html). *Advances in Neural Information Processing Systems*.（Finben：大语言模型的综合金融基准测试）
- **Shunyu Yao et al.** (2023). [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://doi.org/10.48550/arXiv.2305.10601).（思维树：用大语言模型进行审慎的问题求解）
- **Shunyu Yao et al.** (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://doi.org/10.48550/arXiv.2210.03629).（ReAct：在语言模型中协同推理与行动）
- **Yangyang Yu et al.** (2024). [FinCon: A Synthesized LLM Multi-Agent System with Conceptual Verbal Reinforcement for Enhanced Financial Decision Making](https://doi.org/10.48550/arXiv.2407.06567).（FinCon：通过概念性语言强化增强金融决策的集成式 LLM 多智能体系统）
- **Yangyang Yu et al.** (2025). [Finmem: A performance-enhanced llm trading agent with layered memory and character design](https://ieeexplore.ieee.org/abstract/document/11112648/). *IEEE Transactions on Big Data*.（Finmem：通过分层记忆与角色设计提高性能的 LLM 交易智能体）
- **Tianjiao Zhao et al.** (2025). [AlphaAgents: Large Language Model based Multi-Agents for Equity Portfolio Constructions](https://doi.org/10.48550/arXiv.2508.11152).（AlphaAgents：利用大语言模型多智能体构建股票组合）

[预测运行记录、评估题复核与研究操作记录中文对照](forecast_traces.zh-CN.md)
