<a id="chapter-6-strategy-research-framework"></a>

# 第 6 章　策略研究框架

交易策略是一套能够执行的决策流程。给出信号或模型只是其中一部分，还须明确交易者在作出决定时怎样操作，并按实盘条件评估。本章区分实盘交易循环与研究循环，说明如果希望通过历史检验了解未来表现，反复试验就必须遵循纪律。各案例覆盖不同资产类别、决策频率与市场结构，使读者看到同一套研究逻辑必须能够适用于差异很大的实施环境。

<a id="learning-objectives"></a>

## 学习目标

* 将策略构想放到策略分类图中，指出其所属策略家族、可能的优势来源，以及决定可行性的主要约束和失效方式。
* 以决策时点为准，定义并记录有版本的交易设置：什么可以交易、何时决策、哪些信息可用、如何将评分变为仓位，以及哪些约束和成本足以影响结果。
* 从经济意义上明确何为“更好”，在研究和评估中分别使用模型诊断、信号诊断与策略结果回答各自对应的问题。
* 设计时间序列评估方案，保持时间顺序、防止样本重叠造成的信息泄漏，并将模型选择与最终业绩估计分开。
* 先建立范围较窄的基线，检查时点、覆盖与交易强度是否合理，再扩大搜索范围。
* 用简单的试验分类和自动运行日志，让整个搜索过程可以审计、复现和计数。

<a id="sections"></a>

## 各节内容

<a id="61-from-idea-to-evidence-with-the-ml4t-workflow"></a>

### 6.1 运用 ML4T 流程，从构想到证据

本节阐明全章的核心：交易策略除了信号或模型，还包含可以实际执行的决策流程。策略需要在决策当下定义，并像实盘交易那样接受评估。区分实盘交易循环与研究循环，可以看清为何历史测试要对未来行为有所说明，就必须对反复迭代加以约束。案例覆盖各种资产类别、决策频率与市场结构，展示同样的研究逻辑如何经受不同实施环境的检验。

<a id="62-mapping-strategies-and-sources-of-edge"></a>

### 6.2 策略分类与交易优势的来源

建模之前先给构想分类。策略家族帮助判断能否实施，优势来源帮助判断能否持久。两者结合，研究者既要考察某种模式能否回测，也要追问它在经济上是否合理、能否执行，以及计入成本、约束和竞争后能否继续成立。这样可以把模糊的交易故事转成可检验的经济假设，并明确它在什么情况下会失效。

<a id="63-defining-the-trading-setup"></a>

### 6.3 定义交易设置

将策略分类图转成具有版本记录的交易设置。要让实验结果可以比较，需要固定若干约束：可交易规则、决策时间表、评分到交易的映射、仓位等约束以及有实质影响的成本。区分参数调优与交易机制的改变，可以判断自己究竟还在改进同一策略，还是已经在不知不觉中改变了策略的结构。

<a id="64-setting-objectives-and-evaluation-metrics"></a>

### 6.4 确定研究目标与评估指标

策略研究中“更好”究竟意味着什么？模型诊断、信号诊断和策略结果分别回答不同的问题，不能用同一指标代替。分清用途，也有助于避免用模拟组合的最终业绩直接优化每个微小决定。后者很容易导致回测过拟合。

<a id="65-evaluation-protocol-for-time-series"></a>

### 6.5 时间序列的评估方案

本节是全章的方法核心。先解释为何假设观测独立同分布的标准验证方法不适用于金融时间序列，再介绍滚动前推评估、标签和特征的缓冲区、封存留出集、嵌套滚动前推及组合式变体。这些方法让“样本外”具有可操作的含义，包括哪些数据允许使用、如何遵守时间顺序，以及如何管理模型筛选与最终业绩估计之间的界限。

<a id="66-establishing-a-baseline-checkpoint"></a>

### 6.6 建立基线检查点

范围较窄的基线也可以成为管理研究质量的工具。在大规模搜索之前，先检查时点、覆盖和交易强度是否合理，及早排除脆弱的交易设置，之后才有依据扩大特征集合或模型类别。这样设计基线，可以减少在无效或经济上缺少依据的方向上浪费的工作。

<a id="67-search-accounting-and-run-logging"></a>

### 6.7 搜索计数与运行日志

本节说明怎样留下可以审计的实验记录。目标既包括软件工程意义上的复现，也包括统计意义上的搜索计数。反复迭代之后，若要让业绩结论仍然可信，必须知道尝试过什么、从中选择了什么，还有哪些数据专门保留作验证。对“策略、试验家族、单项试验、一次运行”加以区分，便为全书的研究记录提供了统一用语。

<a id="notebooks"></a>

## 笔记本

| 笔记本 | 学习内容 | 对应小节 |
|----------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|---------|
| [`01_where_ideas_come_from`](01_where_ideas_come_from.ipynb) | 将策略故事变成可观测的证据。用 SLOW/WRONG/RISK（反应缓慢、定价错误、承担风险）分类说明优势的来源，再按五分位分组考察条件收益率，结合跨历史时期的压力测试与换手率检查，检验跨资产动量是否留下可观测的迹象。 | §6.1–§6.2 |
| [`02_cv_foundations`](02_cv_foundations.ipynb) | 从基本原理理解滚动前推交叉验证，涵盖决策时点的信息可用性、标签缓冲（剔除重叠样本）、特征缓冲（隔离期）、遵循交易日历的划分、嵌套滚动前推，以及组合式剔除交叉验证（CPCV）。 | §6.5 |
| [`03_case_study_overview`](03_case_study_overview.ipynb) | 横向比较九个案例研究的资产类别、标的池、成本类别和评估方案，并查看预测覆盖的时间轴（图 6.5）。 | §6.3 |

<a id="running-the-notebooks"></a>

## 运行笔记本

```bash
# 从仓库根目录运行
uv run python 06_strategy_definition/<notebook>.py

# 测试模式：通过 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "06_strategy_definition"
```

<!-- primers start -->
<a id="background-primers"></a>

## 基础知识读本

本章方法的零基础介绍见 [ml4trading.io/primer](https://ml4trading.io/primer/)。每篇读本均可独立阅读，注册账户即可免费阅读全文。

**基础读本**

- [按历史时点取数与决策时点的正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)
- [时间序列的滚动前推验证](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Brian Hurst et al.** 《趋势跟随投资的百年证据》（A Century of Evidence on Trend-Following Investing）.
- **Christoph Bergmeir et al.** (2018). [《关于交叉验证在自回归时间序列预测评估中的有效性》（A note on the validity of cross-validation for evaluating autoregressive time series prediction）](https://doi.org/10.1016/j.csda.2017.11.003). *Computational Statistics & Data Analysis*.
- **Clifford S. Asness et al.** (2013). [《无处不在的价值与动量》（Value and Momentum Everywhere）](https://www.jstor.org/stable/42002613). *The Journal of Finance*.
- **David H. Bailey and Marcos Lopez de Prado** (2014). [《折减夏普比率：校正选择偏差、回测过拟合与非正态性》（The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality）](https://doi.org/10.2139/ssrn.2460551).
- **David H. Bailey et al.** (2015). [《回测过拟合的概率》（The Probability of Backtest Overfitting）](https://doi.org/10.2139/ssrn.2326253).
- **Giuseppe A. Paleologo** (2025). 《量化投资要素》（The Elements of Quantitative Investing）. *John Wiley & Sons*.
- **Kent Daniel and Tobias J. Moskowitz** (2016). [《动量崩盘》（Momentum crashes）](https://doi.org/10.1016/j.jfineco.2015.12.002). *Journal of Financial Economics*.
- **Marcos Lopez de Prado** (2018). 《金融机器学习进阶》（Advances in Financial Machine Learning）. *John Wiley & Sons*.
- **Narasimhan Jegadeesh and Sheridan Titman** (1993). [《买入赢家、卖出输家的收益：对股票市场效率的启示》（Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency）](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x). *The Journal of Finance*.
- **R. David McLean and Jeffrey Pontiff** (2016). [《学术研究会破坏股票收益率的可预测性吗？》（Does Academic Research Destroy Stock Return Predictability?）](https://doi.org/10.1111/jofi.12365). *Journal of Finance*.
- **Ron Kohavi** (1995). 《利用交叉验证和自助法估计准确率并进行模型选择的研究》（A study of cross-validation and bootstrap for accuracy estimation and model selection）. *Morgan Kaufmann Publishers Inc.*.
- **Stephen Bates et al.** (2021). [《交叉验证估计的是什么？估计效果如何？》（Cross-validation: what does it estimate and how well does it do it?）](https://doi.org/10.1080/01621459.2023.2197686).
- **Tobias J. Moskowitz et al.** (2011). [《时间序列动量》（Time Series Momentum）](https://doi.org/10.2139/ssrn.2089463).
