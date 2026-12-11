<a id="chapter-26-mlops-and-governance"></a>

# 第 26 章　机器学习运维与治理（Chapter 26: MLOps and Governance）

模型已通过所有回测，经第 25 章的部署验证上线，真正的资金正在系统中流转。接下来的问题是如何保持运行，以及无法正常运行时怎样安全失效。市场状态改变，竞争者发现相似信号，模型学到的关系逐渐减弱，部署后的模型都会衰减。交易业务能否盈利、会不会反而损耗资本，往往取决于多快发现衰减，以及系统能多安全地响应。

本章构建研究原型走向生产所需的上线后基础设施。§26.1 的失效分类贯穿全章：*技术失效*是验证问题，即相同输入产生不同输出；*统计失效*是表现问题，即相同输出已不能预测收益。混淆两者会浪费时间与资金。接下来建立三层机制：检测（滚动指标、漂移诊断、在线检测器）、响应（影子模式、A/B、分阶段放量）及自动安全控制（多层熔断）。特征库、登记库和 CI/CD 等 MLOps 工具用于支撑这些机制，应按团队成熟度配置。

全部七个 Notebook 都读取 `us_equities_panel` 案例的真实产物，包括留出集边界、保存的预测流、特征面板，以及记录每次训练运行的 SQLite 登记库。熔断器 Notebook 用 SPY 在 2020 年抛售期间的实际路径驱动市场风险规则；只有延迟序列是合成的，因为仓库未保存实测系统延迟。此处不涉及连接经纪商。

各 Notebook 都在 `parameters` 单元集中绑定设置，并在 Settings 小节说明各参数决定什么。改变窗口、阈值和模型配置时，无需修改读取它们的代码。

<a id="learning-objectives"></a>

## 学习目标

1. 区分技术流程偏离和统计表现衰减，分别选择相应的诊断与响应流程。
2. 建立结合数据完整性门槛、滚动业绩指标、回测与实盘对照及执行质量检查的实时监测框架。
3. 对生产产物实施漂移诊断，包括 PSI、K-S 检验、基于 SHAP 的特征监测以及 ADWIN 式方法和 DDM 等在线检测器。
4. 利用影子模式、现任与候选模型的对照、明确的晋级标准、分阶段放量门槛及经过验证的回滚流程，设计安全的模型更新。
5. 在交易、策略、组合和系统各层实施熔断，明确恢复和人工覆盖的规则。
6. 评估并按实际需要配置 MLOps 工具，包括特征库、数据版本及沿袭、模型登记、实验跟踪与 CI/CD 控制。

<a id="chapter-sections"></a>

## 章节内容

| § | 标题 | 核心思路 |
|------|---------------------------------------|----------------------------------------------------------------------------------------------------------|
| 26.1 | 实盘交易失效的两个来源 | 区分技术性和统计性失效，这一分类贯穿其余各节。 |
| 26.2 | 表现监测 | 滚动指标、告警阈值、仪表板，以及回测表现到实盘的兑现比例。 |
| 26.3 | 漂移检测 | 用 PSI 与 K-S 检验数据漂移，用 SHAP 监测特征漂移，用 ADWIN 式方法和 DDM 检测概念漂移。 |
| 26.4 | 安全更新模型 | 先运行影子模式，再做资金设限的 A/B 测试，最后分阶段放量，各步都设置明确的晋级标准与回滚机制。 |
| 26.5 | 熔断器与安全控制 | 针对损失、持仓、异常和基础设施的多层熔断器，以及闭合、断开和半开三个生命周期状态。 |
| 26.6 | MLOps 基础设施概览 | 按运营成熟度配置特征库、数据版本管理、模型登记库和 CI/CD。 |
| 26.7 | 小结 | 三层治理模型，从检测、响应到自动安全控制。 |

<a id="notebooks"></a>

## Notebook

<a id="detection-262263"></a>

### 检测（§26.2–§26.3）

| Notebook | 学习内容 |
|---------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`01_drift_monitoring`](01_drift_monitoring.ipynb) | 使用案例的留出集预测流构建图 26.2 的四面板漂移仪表板：各特征的总体稳定性指数（PSI）、上线时与最近一期预测分数的密度、滚动信息系数及命中率。先验证特征面板，再测量变化，以区分数据源故障与真正的分布变化。把稳定性指数与 Kolmogorov–Smirnov 检验结合解读。所有告警阈值都是显式参数，并注明选择理由。**这项演示需要留出集预测，而该案例的登记库目前尚未存有这组数据。** |
| [`02_online_drift_detection`](02_online_drift_detection.ipynb) | 对两个线性模型配置一年的真实预测误差运行两种顺序检测器：用双窗口检验判断误差幅度均值是否偏移，以及按漂移检测方法（DDM）的思路监测表现不佳日的频率。各检测器均在评估期以外的数据上校准，再将告警与使用上一年数据校准的波动代理对齐。计算告警距最近市场动荡阶段的时间时保留正负号。在对比检测行为前，先检查两套配置确实产生不同的预测流。 |

<a id="response-264"></a>

### 响应（§26.4）

| Notebook | 学习内容 |
|---------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`03_safe_model_rollout`](03_safe_model_rollout.ipynb) | 让候选模型在影子模式下运行，利用真实预测产物将它与已部署模型对照。评估开始前就固定五项晋级标准的阈值。其中，夏普比率的改善须达到规定的最低幅度，仅有正向改善还不够。观测期也须达到规定的最短时长，另有两项检查用于确认候选模型交易的仍是同类投资组合。是否晋级直接由检查结果决定，因此重新构建案例时，报告会反映本次评估的实际结果。只要有一项未通过，流程就到此为止。五项全部通过后，才开始 A/B 测试并分阶段投入资金。 |

<a id="automated-safety-265"></a>

### 自动安全控制（§26.5）

| Notebook | 学习内容 |
|----------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`04_circuit_breakers`](04_circuit_breakers.ipynb) | 建立具有闭合、断开和半开三种状态的状态机，并设置四种暂停规则：相对运行峰值的回撤、单个交易时段亏损、连续交易时段亏损和系统延迟。设计重点是半开状态；单凭计时器重新闭合，会在原先导致停机的环境中贸然恢复交易。管理日志记录每次状态转移，便于事后重建暂停过程。以 SPY 在 2020 年抛售中的实际路径驱动风险规则，基础设施熔断器采用合成延迟序列。 |

<a id="mlops-infrastructure-266"></a>

### MLOps 基础设施（§26.6）

| Notebook | 学习内容 |
|----------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`05_feast_feature_store`](05_feast_feature_store.ipynb) | 用案例本身的特征表手工实现特征库自动化的控制逻辑：为特征视图设置实体键、事件时间戳与有效时长；按历史时点进行离线关联，并设置保护以防越过留出边界；按实盘方式查询指定时点最近可得的值；最后测量偷看未来一个交易时段对实际提供的特征向量有多大影响。 |
| [`05b_feast_live`](05b_feast_live.ipynb) | 用相同产物端到端运行 Feast，逐项核对其结果与手写关联。特征库主要靠配置，配错时间戳字段或有效时长，程序仍可运行但答案会错，核对因此至关重要。先将事件限定为双方均有的键，因为特征库会沿用最近一次取值，精确键关联则不会。需要 `feast>=0.40`。 |
| [`06_mlflow_experiments`](06_mlflow_experiments.ipynb) | 将案例登记库作为实验跟踪器，重建可搜索的运行目录，从某条目录记录追溯到复现所需文件。把同一目录记入 MLflow，核验两边的查询返回相同运行且顺序一致。按信息系数排序只是描述预测表现，应与决定是否部署分开。 |

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录以生产模式运行
uv run python 26_mlops_governance/01_drift_monitoring.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "26_mlops_governance"

# 执行 Notebook 并保留其输出
uv run jupyter nbconvert --to notebook --execute --inplace \
  26_mlops_governance/01_drift_monitoring.ipynb
```

运行这些 Notebook 时请勿设置 `MPLBACKEND=Agg` 或 `PLOTLY_RENDERER=json`，任一设置都会抑制本应保存在已执行 Notebook 中的图表。

<a id="dependencies"></a>

## 依赖关系

**上游章节**

* 第 11 章（机器学习流程）：提供全章使用的登记库模式（`training_runs`、`prediction_sets`、`backtest_runs`）。
* 第 16 章（策略模拟）：提供 `06_mlflow_experiments` 读取的基准回测指标。
* 第 19 章（风险管理）：提供 §26.5 复用的回撤和限额框架。
* 第 25 章（实盘交易系统）：介绍本章监测工作流之前所需的部署验证。

**后续引用**：无。第 26 章完成实施部分；第 27 章回顾当完整流程作为一个持续验证的系统运行时，系统化优势体现在哪里。

**主要外部软件库**：§26.6 用 Feast（>= 0.40）进行实际集成；MLflow（3.x）用于实验跟踪，SciPy 用于 Kolmogorov–Smirnov 检验，`ml4t-data` 和 `ml4t-diagnostic` 提供数据加载、指标及案例登记库接口。

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [假设检验与 p 值（Hypothesis Testing and P-Values）](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)

**进阶**

- [交易系统中的现任–挑战者模型评估与影子模式（Champion-Challenger Evaluation and Shadow Mode in Trading Systems）](https://ml4trading.io/primer/champion-challenger-evaluation-and-shadow-mode-in-trading-systems/)
- [漂移检测与触发条件设计（Drift Detection and Trigger Design）](https://ml4trading.io/primer/drift-detection-and-trigger-design/)
- [训练与服务偏差、按历史时点关联与特征库（Training-Serving Skew, Point-in-Time Joins, and Feature Stores）](https://ml4trading.io/primer/training-serving-skew-point-in-time-joins-and-feature-stores/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- Bailey, David H., and Marcos López de Prado. 2014. ["The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality."](https://doi.org/10.2139/ssrn.2460551) SSRN.（折减夏普比率：校正选择偏差、回测过拟合与非正态性）
- Bifet, Albert, and Ricard Gavaldà. 2007. ["Learning from Time-Changing Data with Adaptive Windowing."](https://doi.org/10.1137/1.9781611972771.42) *Proceedings of the 2007 SIAM International Conference on Data Mining*.（通过自适应窗口从随时间变化的数据中学习）
- Board of Governors of the Federal Reserve System. 2011. [*Supervisory Guidance on Model Risk Management — SR Letter 11-7*.](https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm)（模型风险管理监管指引：SR 11-7 号函）
- Capponi, Agostino, Chengpiao Huang, J. Antonio Sidaoui, Kaizheng Wang, and Jiacheng Zou. 2025. ["The Nonstationarity-Complexity Tradeoff in Return Prediction."](https://doi.org/10.2139/ssrn.5980654) SSRN.（收益预测中非平稳性与复杂性的权衡）
- Gama, João, Pedro Medas, Gladys Castillo, and Pedro Rodrigues. 2004. ["Learning with Drift Detection."](https://doi.org/10.1007/978-3-540-28645-5_29) *Advances in Artificial Intelligence – SBIA 2004*.（使用漂移检测进行学习）
- Harvey, Campbell R., Yan Liu, and Heqing Zhu. 2016. ["…and the Cross-Section of Expected Returns."](https://doi.org/10.1093/rfs/hhv059) *Review of Financial Studies* 29 (1): 5–68.（……与预期收益的横截面）
- Hinder, Fabian, Valerie Vaquet, and Barbara Hammer. 2023. ["One or Two Things We know about Concept Drift — A Survey on Monitoring Evolving Environments."](https://doi.org/10.48550/arXiv.2310.15826) arXiv:2310.15826.（关于概念漂移的若干认识：监测演化环境研究综述）
- Korn, Olaf, Philipp M. Möller, and Christian Schwehm. 2022. ["Drawdown Measures: Are They All the Same?"](https://doi.org/10.3905/jpm.2022.1.346) *The Journal of Portfolio Management* 48 (5): 104–120.（回撤指标都一样吗？）
- Lopez de Prado, Marcos, Alexander Lipton, and Vincent Zoonekynd. 2025. ["How to Use the Sharpe Ratio."](https://doi.org/10.2139/ssrn.5520741) SSRN.（如何使用夏普比率）
- Lu, Jie, Anjin Liu, Fan Dong, Feng Gu, Joao Gama, and Guangquan Zhang. 2018. ["Learning under Concept Drift: A Review."](https://doi.org/10.1109/TKDE.2018.2876857) *IEEE Transactions on Knowledge and Data Engineering*.（概念漂移下的学习：综述）
- Lundberg, Scott M., and Su-In Lee. 2017. ["A Unified Approach to Interpreting Model Predictions."](http://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions.pdf) *NeurIPS 30*.（解释模型预测的统一方法）
- McLean, R. David, and Jeffrey Pontiff. 2016. ["Does Academic Research Destroy Stock Return Predictability?"](https://doi.org/10.1111/jofi.12365) *Journal of Finance* 71 (1): 5–32.（学术研究会摧毁股票收益的可预测性吗？）
- Paleyes, Andrei, Raoul-Gabriel Urma, and Neil D. Lawrence. 2023. ["Challenges in Deploying Machine Learning: A Survey of Case Studies."](https://doi.org/10.1145/3533378) *ACM Computing Surveys* 55 (6): 1–29.（部署机器学习的挑战：案例综述）
- Sculley, D., Gary Holt, Daniel Golovin, Eugene Davydov, Todd Phillips, Dietmar Ebner, Vinay Chaudhary, Michael Young, Jean-François Crespo, and Dan Dennison. 2015. ["Hidden Technical Debt in Machine Learning Systems."](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) *NeurIPS 28*.（机器学习系统中的隐性技术债务）
- Studer, Stefan, Thanh Binh Bui, Christian Drescher, Alexander Hanuschkin, Ludwig Winkler, Steven Peters, and Klaus-Robert Müller. 2021. ["Towards CRISP-ML(Q): A Machine Learning Process Model with Quality Assurance Methodology."](https://doi.org/10.3390/make3020020) *Machine Learning and Knowledge Extraction* 3 (2): 392–413.（迈向 CRISP-ML(Q)：引入质量保证方法的机器学习流程模型）
- Varma, Samir. 2025. ["The False Promise of Drawdown Rules: New Evidence and a Better Framework."](https://doi.org/10.3905/jpm.2025.1.765) *The Journal of Portfolio Management* 52 (1): 145–161.（回撤规则的虚幻承诺：新证据与更好的框架）
