<a id="chapter-7-defining-the-learning-task"></a>

# 第 7 章　定义学习任务

特征研究早在建模之前便已开始。本章只在训练集上拟合预处理步骤，以一致的规则处理异常值，明确选择数据表示，并把缺失值的处理方式记录下来，从而将经过核验的原始行情变成稳定、符合评估方案的输入。这些工作使不同试验可以比较、过程可以审计，也能防止数据泄漏使后续信号评估失去意义。

<a id="learning-objectives"></a>

## 学习目标

* 构建遵循训练与评估样本划分的预处理流水线，为标签和特征的计算提供稳定、可审计的输入。
* 定义符合交易执行条件的标签，包括固定期限和事件型标签；诊断标签重叠、结果何时确定以及隐含的交易强度。
* 针对连续目标和离散目标选用适当诊断方法，逐折评估成组的特征和标签，考察稳定性、关系形态与可行性。
* 通过换手率、盈亏平衡交易成本、流动性或容量检查，筛选可以实际实施的候选方案。
* 明确实际搜索过的候选集合，区分探索与确认，并对各折的汇总指标进行适当的多重检验校正，以考虑搜索偏差。
* 检查所设想的作用机制是否合理，区分可能稳定发挥作用的信号渠道，以及受混杂影响的代理变量、时间错位造成的假象和聚合效应。

<a id="sections"></a>

## 各节内容

<a id="71-data-preprocessing-and-encodings"></a>

### 7.1 数据预处理与编码

特征研究从建模之前开始。对已经验证的原始行情，只在训练样本上拟合预处理步骤，一致地处理异常值，明确数据的表示形式和缺失处理规则，就能得到稳定、符合研究方案的输入。目的在于使结果可比、流程可审计，并阻断会让后续信号评估失去意义的数据泄漏。

- [`01_data_quality_diagnostics`](01_data_quality_diagnostics.ipynb) _（约需 9 GB 内存）_ — 对 ML4T 的所有数据集做标准化诊断调查。这一步只评估数据状况，不执行清洗。
- [`02_preprocessing_pipeline`](02_preprocessing_pipeline.ipynb) _（约需 12 GB 内存）_ — 对确实需要清洗的数据集实际开展清洗，并演示预处理怎样遵循样本划分。核心示例是 SplitAwarePreprocessor 类，它可防止前视偏差。
- [`10_ml4t_library_ecosystem`](10_ml4t_library_ecosystem.ipynb) — 介绍第 7–12 章贯穿使用的 ml4t 库：数据加载器 ml4t-data、特征计算工具 ml4t-engineer，以及评估工具 ml4t-diagnostic。使用 etfs 数据。

<a id="72-label-engineering"></a>

### 7.2 标签工程

定义预测目标时要考虑真实交易条件。本节从与交易执行一致的固定期限标签，讲到阈值型、自适应和事件型标签，再分析样本重叠、标签结果确定的时间以及隐含的交易强度，如何决定标签在实务中的含义。即使只错开一根 K 线、选错阈值，或忽视标签重叠，也可能制造出一进入实盘便消失的信号。

- [`03_label_methods`](03_label_methods.ipynb) — 以真实 ETF 数据演示机器学习交易策略的主要标签方法。全书各建模章节在选择和配置标签时，都可参考本笔记本。
- [`04_maximum_favorable_adverse_excursion`](04_maximum_favorable_adverse_excursion.ipynb) — 用实证数据为三重障碍法的参数选择提供依据。通过分析实际价格在持有期内的有利与不利变动幅度，确定合理阈值，避免随意决定障碍宽度。
- `case_studies/etfs/02_labels`
- `case_studies/crypto_perps_funding/02_labels`
- `case_studies/nasdaq100_microstructure/02_labels`
- `case_studies/sp500_equity_option_analytics/02_labels`
- `case_studies/cme_futures/02_labels`
- `case_studies/sp500_options/02_labels`
- `case_studies/us_equities_panel/02_labels`
- `case_studies/us_firm_characteristics/02_labels`
- `case_studies/fx_pairs/02_labels`

<a id="73-univariate-feature-label-evaluation"></a>

### 7.3 特征与标签的单变量评估

本节建立全书第一层系统的候选信号筛选。依次检验：特征在决策时点是否正确，是否与标签相关，二者的关系形态是否支持合理的仓位映射，以及考虑换手、成本和流动性之后在经济上是否可行。这样，因子研究就形成了一套可审计的筛选流程，不会只追逐某个看起来诱人的统计量。

- [`05_signal_evaluation`](05_signal_evaluation.ipynb) — 通过信息系数（IC）、分位数组合收益和组间收益差等指标评估单因子，回答“该因子在横截面上有预测力吗？在哪个期限上起作用？”使用 etfs 数据。
- [`06_ic_inference`](06_ic_inference.ipynb) — 讨论 IC 的统计推断。我们有多大把握认为某个信号的 IC 有别于噪声？对具有自相关性的 IC 序列做异方差与自相关一致（HAC）调整，再用分块自助法构建稳健的置信区间。

<a id="74-search-accounting-and-multiple-testing"></a>

### 7.4 搜索计数与多重检验

量化研究最常见的失误之一，是在大规模搜索之后轻信表现最好的候选。本节定义搜索集合、区分探索与确认，并引入控制族错误率（FWER）和错误发现率（FDR）等校正方法。显著性取决于尝试过多少变体，以及怎样从中选择。防止过拟合因此落实为对研究搜索过程的明确记录与核算。

- [`07_multiple_testing`](07_multiple_testing.ipynb) — 考察“因子动物园”问题。一次检验大量信号时，即使各信号的统计推断得当，选择偏差仍会抬高其中“最佳”信号的表现。本笔记本介绍 FDR 控制和考虑复杂度的校正方法。

<a id="75-from-correlation-to-causality"></a>

### 7.5 从相关走向因果

对已经通过统计筛选的特征，本节再用因果思维尝试证伪。绘制小型有向无环图（DAG），检查机制是否说得通，辨别信号究竟反映可持续的作用渠道，还是受混杂影响的代理变量、时间错位或错误聚合的结果。这些检查不能“证明因果关系”，但可以及早淘汰薄弱的解释，让后面的多变量研究从定义更清晰的假设出发。

- [`08_causal_sanity_checks`](08_causal_sanity_checks.ipynb) — 实现用于特征评估的简便证伪检验：检查观察到的特征与结果之间的关联，是否与提出的机制相符，以补充第 7.3 节基于相关性的 IC 分析。

<a id="running-the-notebooks"></a>

## 运行笔记本

```bash
# 从仓库根目录运行
uv run python 07_defining_the_learning_task/<notebook>.py

# 测试模式：通过 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "07_defining_the_learning_task"
```

<a id="memory-and-runtime-callouts"></a>

### 内存与运行时间说明

> 内存：`01_data_quality_diagnostics` 的常驻内存（RSS）峰值约为 9 GB，建议系统内存 ≥16 GB。
> 内存：`02_preprocessing_pipeline` 的常驻内存（RSS）峰值约为 12 GB，建议系统内存 ≥24 GB。
> 运行时间：`08_causal_sanity_checks` 约需 6 分钟（在多个特征和预测期限上做 200 次置换，构建零假设分布）。

<!-- primers start -->
<a id="background-primers"></a>

## 基础知识读本

本章方法的零基础介绍见 [ml4trading.io/primer](https://ml4trading.io/primer/)。每篇读本均可独立阅读，注册账户即可免费阅读全文。

**基础读本**

- [因果、混杂与好信号为什么也可能误导](https://ml4trading.io/primer/causality-confounding-and-why-good-signals-can-be-misleading/)
- [假设检验与 p 值](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)
- [动量与均值回归](https://ml4trading.io/primer/momentum-and-mean-reversion/)
- [多重检验与研究者的陷阱](https://ml4trading.io/primer/multiple-testing-and-the-researchers-trap/)
- [按历史时点取数与决策时点的正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)
- [简单收益率与对数收益率](https://ml4trading.io/primer/simple-returns-vs-log-returns/)
- [信息系数](https://ml4trading.io/primer/the-information-coefficient/)
- [交易成本：价差、滑点与市场冲击](https://ml4trading.io/primer/trading-costs-spread-slippage-and-market-impact/)
- [波动率：已实现波动率、隐含波动率及其聚集现象](https://ml4trading.io/primer/volatility-realized-implied-and-why-it-clusters/)
- [时间序列的滚动前推验证](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

**进阶读本**

- [用于有依赖性的数据的分块自助法与置换检验](https://ml4trading.io/primer/block-bootstrap-and-permutation-testing-for-dependent-data/)
- [文本信号：考虑覆盖范围的评估与事件时间对齐](https://ml4trading.io/primer/coverage-aware-evaluation-and-event-time-alignment-for-text-signals/)
- [从信息系数到信息比率](https://ml4trading.io/primer/from-information-coefficient-to-information-ratio/)
- [HAC 标准误与稳健推断](https://ml4trading.io/primer/hac-standard-errors-and-robust-inference/)
- [标签重叠：为何有效样本比想象中少](https://ml4trading.io/primer/label-overlap-why-your-sample-is-smaller-than-you-think/)
- [因子研究中的多重检验：搜索带来的发现代价](https://ml4trading.io/primer/multiple-testing-in-factor-research-the-search-tax-on-discovery/)
- [可复现性争论之后：多重检验、研究复现与因子动物园](https://ml4trading.io/primer/multiple-testing-replication-and-the-factor-zoo-after-the-replication-wars/)
- [解读信息系数：稳定性、ICIR 与随期限衰减](https://ml4trading.io/primer/reading-the-information-coefficient-stability-icir-and-horizon-decay/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- [《一种简单的序贯拒绝式多重检验程序（JSTOR）》（A Simple Sequentially Rejective Multiple Test Procedure on JSTOR）](https://www.jstor.org/stable/4615733?seq=1).
- **Clifford S. Asness et al.** (2013). [《无处不在的价值与动量》（Value and Momentum Everywhere）](https://www.jstor.org/stable/42002613). *The Journal of Finance*.
- **David H. Bailey and Marcos Lopez de Prado** (2014). [《折减夏普比率：校正选择偏差、回测过拟合与非正态性》（The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality）](https://doi.org/10.2139/ssrn.2460551).
- **David H. Bailey et al.** (2015). [《回测过拟合的概率》（The Probability of Backtest Overfitting）](https://doi.org/10.2139/ssrn.2326253).
- **Yoav Benjamini and Yosef Hochberg** (1995). [《控制错误发现率：一种实用且检验力强的多重检验方法》（Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing）](https://www.jstor.org/stable/2346101). *Journal of the Royal Statistical Society. Series B (Methodological)*.
- **Andrew Y. Chen and Tom Zimmermann** (2021). [《开源横截面资产定价》（Open Source Cross-Sectional Asset Pricing）](https://doi.org/10.2139/ssrn.3604626).
- **Carlos Cinelli and Chad Hazlett** (2020). [《理解敏感性：拓展遗漏变量偏差的分析》（Making sense of sensitivity: extending omitted variable bias）](https://www.jstor.org/stable/26895067). *Journal of the Royal Statistical Society. Series B (Statistical Methodology)*.
- **Kent Daniel and Tobias J. Moskowitz** (2016). [《动量崩盘》（Momentum crashes）](https://doi.org/10.1016/j.jfineco.2015.12.002). *Journal of Financial Economics*.
- **Paul Glasserman et al.** (2025). [《隔夜新闻能解释隔夜收益吗？》（Does Overnight News Explain Overnight Returns?）](https://doi.org/10.48550/arXiv.2507.04481).
- **Richard C.. Grinold and Ronald N.. Kahn** (2000). 《主动投资组合管理：获取优异收益与控制风险的量化方法》（Active portfolio management: A quantitative approach for providing superior returns and controlling risk）. *McGraw-Hill*.
- **Campbell R. Harvey et al.** (2016). [《……以及预期收益率的横截面》（...and the Cross-Section of Expected Returns）](https://doi.org/10.1093/rfs/hhv059). *Review of Financial Studies*.
- **Kewei Hou et al.** (2020). [《复现市场异象》（Replicating Anomalies）](https://doi.org/10.1093/rfs/hhy131). *The Review of Financial Studies*.
- **Narasimhan Jegadeesh and Sheridan Titman** (1993). [《买入赢家、卖出输家的收益：对股票市场效率的启示》（Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency）](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x). *The Journal of Finance*.
- **Theis Ingerslev Jensen et al.** (2022). 《金融学存在可复现性危机吗？》（Is There a Replication Crisis in Finance?）.
- **R. David McLean and Jeffrey Pontiff** (2016). [《学术研究会破坏股票收益率的可预测性吗？》（Does Academic Research Destroy Stock Return Predictability?）](https://doi.org/10.1111/jofi.12365). *Journal of Finance*.
- **Whitney K. Newey and Kenneth D. West** (1986). [《一种简单、半正定且对异方差与自相关一致的协方差矩阵》（A Simple, Positive Semi-Definite, Heteroskedasticity and AutocorrelationConsistent Covariance Matrix）](https://papers.ssrn.com/abstract=225071).
- **Judea Pearl** (2019). [《因果推断的七种工具及对机器学习的思考》（The seven tools of causal inference, with reflections on machine learning）](https://doi.org/10.1145/3241036). *Communications of the ACM*.
- **Marcos Lopez de Prado** (2018). 《金融机器学习进阶》（Advances in Financial Machine Learning）. *John Wiley & Sons*.
