<a id="chapter-15-causal-machine-learning"></a>

# 第 15 章　因果机器学习（Chapter 15: Causal Machine Learning）

第 7 章用因果思维初步证伪研究假设：用有向无环图（DAG）记录对机制的假设，区分混杂变量、中介变量和碰撞点，并对单个特征做合理性检查。这些双变量诊断一次只检查一个特征，找不出多变量混杂。本章介绍通过初筛的特征接下来需要用到的多变量估计方法。

本章回答的问题比预测更难：针对高维混杂因素进行正交化后，处理效应有多大？相对数据构造的反事实，某次离散事件是否真的推动了价格？多变量系统中，哪些变量以多长的滞后驱动另一些变量？三个问题各有适用方法：用双重机器学习处理连续处理变量，用贝叶斯结构时间序列研究离散事件，用因果发现学习结构。每种估计方法都有必须说清并检验的假设。

再精巧的估计方法也无法挽救识别失败。可信的因果研究首先要明确定义处理、结果、目标估计量和调整集，再做验证与反驳检验，最终辨认哪些主张经受住了审查、哪些已经站不住脚。

<a id="learning-objectives"></a>

## 学习目标

- 以处理、结果、目标估计量和反事实界定因果问题，并用 DAG 论证所选调整集有效。
- 用安慰剂检验、敏感性分析和子样本稳定性检查等验证与反驳工具，评估因果主张是否足够稳健，能否为交易研究提供依据。
- 存在高维混杂变量时，用双重机器学习估计连续处理变量的因果效应，按时间顺序交叉拟合，严格限定处理前可用的信息。
- 用贝叶斯结构时间序列构造数据驱动的反事实，估计离散事件的影响，同时评估控制序列受到溢出影响的风险。
- 通过 PCMCI、NOTEARS 和 VAR-LiNGAM 等因果发现方法提出候选结构，将结果视为待进一步验证的假设。
- 区分预测信号与因果效应。解读跨数据集证据时，考虑混杂偏差、多重检验，以及“统计显著”和“通过反驳检验”之间的差距。

<a id="sections"></a>

## 章节内容

<a id="151-from-theory-to-estimation"></a>

### 15.1 从理论到估计

从 §7.5 的定性 DAG 评估走向定量估计，将连续处理效应、离散事件影响、结构发现三类因果问题分别对应到具体估计方法与 Python 软件库。

- [`01_library_overview`](01_library_overview.ipynb) — 根据问题类型、处理类型和数据结构，在 EconML、DoWhy、CausalML、Tigramite 和 causal-learn 之间选择。在平均处理效应（ATE）真值已知的合成数据上演示各库的核心 API，使它们可以在同等条件下比较。

<a id="152-identification-and-validation"></a>

### 15.2 识别与验证

不论采用哪种估计方法，先界定处理、结果与目标估计量，用 DAG 和后门准则选择有效调整集。若后门调整不可信，则比较工具变量、双重差分、断点回归及事件研究反事实等其他识别设计。

<a id="153-validation-and-refutation"></a>

### 15.3 验证与反驳

一项因果主张需要经过安慰剂与负对照检验，评估对遗漏混杂的敏感度，并在不同样本、模型设定及结果变量上检查稳定性。这些诊断能削弱主张，却不能证明其必然成立。

- [`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb) — 在加密资产资金费率场景中演示完整的 DoWhy 验证流程。以相同的极端溢价为处理，分别考察未来收益和溢价回归两种结果。结合后门估计、OLS 与 HAC 推断、按预测期限清除重叠的训练/测试划分及整套反驳检验，说明选择哪个结果变量会怎样影响因果结论的可信度。

<a id="154-isolating-factor-effects-with-dml"></a>

### 15.4 用双重机器学习分离因子效应

本节解释双重机器学习（DML）背后的残差对残差回归、交叉拟合和正交得分，并将其用于 ETF 和加密资产动量、按市场状态确定仓位，以及“因子动物园”的验证。这些应用反复表明，控制混杂后，表面上的因子关系可能减弱、发生变化或消失。

- [`03_econml_dml`](03_econml_dml.ipynb) — 估计跳过最近一个月的 6-1 动量对 ETF 未来 21 日收益率的因果效应。将朴素 OLS 与 DML（EconML 的 LinearDML 和手工实现）比较，演示 HAC 调整后标准误的增大、带隔离期的前向交叉拟合和区块置换反驳检验，并通过比较线性学习器与梯度提升学习器，考察估计结果对辅助模型选择的敏感性。
- [`04_dml_crypto_regime`](04_dml_crypto_regime.ipynb) — 用 DML 估计加密资产永续合约资金费溢价的 z 分数对未来 8 小时收益率的影响，按波动状态估计子组效应，并在单一模型中检验状态交互效应。演示如何构建全市场状态指标、采用多种区块大小进行区块置换反驳检验，以及 EconML 如何区分控制变量 W 和效应修饰变量 X。
- [`05_momentum_causal_trading`](05_momentum_causal_trading.ipynb) — 用 CausalForestDML 估计各市场状态下的条件平均处理效应（CATE），并检验计入交易成本后，按估计的因果效应确定仓位能否取得优于朴素基准和经验规则基准的样本外表现。如果训练期的异质性持续存在，按因果效应调整仓位可以减轻表现衰减，但无法挽救在样本外方向反转的信号。
- [`11_factor_zoo_validation`](11_factor_zoo_validation.ipynb) — 用 LASSO 进行双重选择，再以所选控制变量的并集估计因子载荷（Belloni、Chernozhukov 和 Hansen，2014；Feng、Giglio 和 Xiu，2020），以检验哪些因子对一只留出的宽基 ETF 仍有边际定价能力。因子集由 PCA 因子和管理型投资组合的候选因子组成。若结果变量落在控制变量的列空间内，检验就会沦为同义反复；本例展示了单独留出用作结果变量的 ETF 如何打破这一循环。
- [`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb) — 比较两个结果变量的反驳检验结果，也为本节关于结果变量选择的讨论提供了依据。

<a id="155-measuring-event-impact-with-bayesian-structural-time-series"></a>

### 15.5 用贝叶斯结构时间序列衡量事件影响

本节从连续暴露转向离散事件，将事件研究表述为构造反事实的问题。以 FOMC 公告为例，说明贝叶斯结构时间序列（BSTS）能揭示什么，以及控制序列受到事件溢出影响时该方法如何失效。

- [`06_fed_announcement_bsts`](06_fed_announcement_bsts.ipynb) - 用 BSTS 研究四次 FOMC 公告对美国国债 ETF IEF 的影响。采用日对数收益率，使累积效应以收益率为单位。该笔记本使用 `tfcausalimpact`，并针对每次事件进行两类检查：将控制序列作为目标，以及进行安慰剂检验。这些诊断均未在修正后的运行中发现异常，但事件时间按日确定，控制序列也可能受到轻微的溢出影响，因此估计结果仍依赖模型。

<a id="156-causal-discovery-from-observational-data"></a>

### 15.6 从观测数据发现因果结构

当因果结构未知时，用 PCMCI、NOTEARS、VAR-LiNGAM 和格兰杰因果分析生成假设。这些方法不能直接给出因果真相，其结论高度依赖各自假设。

- [`07_tigramite_time_series`](07_tigramite_time_series.ipynb) — 在四资产宏观面板（GLD、IEF、SPY、VIX）上演示 PCMCI，以 ParCorr 条件独立性检验筛查滞后联系，用区块自助法检验稳定性，并与成对格兰杰因果检验相比。结果为阴性：没有哪条滞后边的稳定性超过稳健性门槛。
- [`08_neural_causal_discovery`](08_neural_causal_discovery.ipynb) — 在相同的七只 ETF 面板上运行 NOTEARS、VAR-LiNGAM（手工及 causal-learn 两种实现）、PCMCI 与格兰杰因果检验，便于直接对比。通过已知数据生成过程的合成验证、区块自助稳定性检验及效应量解读，展示不同方法如何从零条边到数十条边得出不同结果。
- [`09_adia_causal_benchmark`](09_adia_causal_benchmark.ipynb) — 在简化环境中复现 ADIA Lab 因果发现挑战（Olivetti 等，2026）：监督分类器从手工构建的因果特征学习变量角色，并与 PC 算法基准比较。监督方法在这里胜出，体现的是已知合成机制下的摊销推断，不能据此认定它能把因果识别能力迁移到其他场景。

<a id="157-case-study-causal-evidence"></a>

### 15.7 案例研究的因果证据

汇总九个案例的 DML 估计，对每个主要处理变量设两道关：HAC 显著性与区块置换反驳检验。证据显示混杂偏差普遍存在，也说明预测力和因果效应属于不同的研究对象。

- [`10_case_study_insights`](10_case_study_insights.ipynb) — 查询各案例的因果实验登记库，生成跨数据集的 DML 效应森林图及 HAC 置信区间，与朴素 OLS 对照混杂偏差，列出 HAC 显著性与反驳结果的交叉表，以及多个期限的覆盖情况。这里提供全章综合分析，各案例详见 `case_studies/{cs}/12_causal_dml.py`。

<a id="158-summary"></a>

### 15.8 小结

将方法选择归纳为按假设脆弱程度排列的顺序，并联系后续应用：第 17 章在组合构建中按因果可信度为因子加权，第 19 章在风险管理中确定仓位时考虑效应估计的不确定性。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 15_causal_estimation/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "15_causal_estimation"

# 无图形界面运行（不需要显示器）
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 15_causal_estimation/<notebook>.py
```

> `08_neural_causal_discovery` 从头运行约需 40 分钟，包括 NOTEARS 区块自助法和 PCMCI 条件独立性搜索。
>
> `06_fed_announcement_bsts` 需要 `ml4t-py312` Docker 镜像中的 `/opt/bsts/bin/python`。使用独立解释器，可满足 `tfcausalimpact` 对 NumPy 1 和 pandas 2.2 的要求，同时让其他 Notebook 继续使用该镜像原有的 NumPy 2 签名计算环境。

<a id="dependencies"></a>

## 依赖关系

**上游章节**：第 7 章（§7.5）介绍 DAG、结构角色和单特征合理性检查，本章推广到多变量情形。

**下游章节**：第 17 章（组合构建）可按因果可信度为因子加权；第 19 章（风险管理）可在确定仓位时计入效应的不确定性。

**主要软件库**：`econml`、`dowhy`、`tfcausalimpact`、`tigramite`、`causal-learn`、`lightgbm`，以及提供 HAC 推断和反驳工具的 `ml4t-diagnostic`。

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [因果关系、混杂以及好信号为何也会误导（Causality, Confounding, and Why Good Signals Can Be Misleading）](https://ml4trading.io/primer/causality-confounding-and-why-good-signals-can-be-misleading/)

**进阶**

- [因果 DAG 中的后门调整与控制变量选择（Backdoor Adjustment and Control Selection in Causal DAGs）](https://ml4trading.io/primer/backdoor-adjustment-and-control-selection-in-causal-dags/)
- [金融市场中的干扰、溢出和对稳定单元处理值假设（SUTVA）的违反（Interference, Spillovers, and SUTVA Violations in Financial Markets）](https://ml4trading.io/primer/interference-spillovers-and-sutva-violations-in-financial-markets/)
- [潜在结果与鲁宾因果模型（Potential Outcomes and the Rubin Causal Model）](https://ml4trading.io/primer/potential-outcomes-and-the-rubin-causal-model/)
- [BSTS 反事实真正学到了什么（What the BSTS Counterfactual Actually Learns）](https://ml4trading.io/primer/what-the-bsts-counterfactual-actually-learns/)

**高级**

- [时间序列的贝叶斯推断与马尔可夫链蒙特卡洛（Bayesian Inference and MCMC for Time Series）](https://ml4trading.io/primer/bayesian-inference-and-mcmc-for-time-series/)
- [观测性金融研究中的敏感性分析、安慰剂与负对照（Sensitivity Analysis, Placebos, and Negative Controls in Observational Finance）](https://ml4trading.io/primer/sensitivity-analysis-placebos-and-negative-controls-in-observational-finance/)
- [正交化为何有效：双重机器学习背后的机制（Why Orthogonalization Works: The Mechanism Behind Double Machine Learning）](https://ml4trading.io/primer/why-orthogonalization-works-the-mechanism-behind-double-machine-learning/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Aapo Hyvärinen et al.** (2010). [Estimation of a Structural Vector Autoregression Model Using Non-Gaussianity](https://www.jmlr.org/papers/v11/hyvarinen10a.html). *Journal of Machine Learning Research*.（利用非高斯性估计结构向量自回归模型）
- **Alexander Reisach et al.** (2021). [Beware of the Simulated DAG! Causal Discovery Benchmarks May Be Easy to Game](https://proceedings.neurips.cc/paper_files/paper/2021/hash/e987eff4a7c7b7e580d659feb6f60c1a-Abstract.html). *Curran Associates, Inc.*.（当心模拟 DAG！因果发现基准测试可能很容易被取巧利用）
- **Alexandre Belloni et al.** (2012). [Inference on Treatment Effects After Selection Amongst High-Dimensional Controls](https://doi.org/10.48550/arXiv.1201.0224).（从高维控制变量中进行选择后的处理效应推断）
- **Ali Shojaie and Emily B. Fox** (2022). [Granger Causality: A Review and Recent Advances](https://doi.org/10.1146/annurev-statistics-040120-010930). *Annual Review of Statistics and Its Application*.（格兰杰因果关系：综述与新进展）
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).（折减夏普比率：校正选择偏差、回测过拟合与非正态性）
- **Emanuele Olivetti et al.** (2026). [Can AI Learn Causal Structure? Evidence from ADIA Lab's Causal Discovery Challenge](https://doi.org/10.2139/ssrn.6125566).（人工智能能学习因果结构吗？来自 ADIA Lab 因果发现挑战的证据）
- **Guanhao Feng et al.** (2020). [Taming the Factor Zoo: A Test of New Factors](https://doi.org/10.1111/jofi.12883). *The Journal of Finance*.（驯服因子动物园：新因子的检验方法）
- **Guido W. Imbens and Joshua D. Angrist** (1994). [Identification and Estimation of Local Average Treatment Effects](https://doi.org/10.2307/2951620). *Econometrica*.（局部平均处理效应的识别与估计）
- **Jakob Runge et al.** (2019). [Inferring causation from time series in Earth system sciences](https://doi.org/10.1038/s41467-019-10105-3). *Nature Communications*.（从地球系统科学的时间序列推断因果关系）
- **Kay H. Brodersen et al.** (2015). [Inferring causal impact using Bayesian structural time-series models](https://doi.org/10.1214/14-AOAS788). *The Annals of Applied Statistics*.（使用贝叶斯结构时间序列推断因果影响）
- **Marcos Lopez de Prado** (2022). [Causal Factor Investing: Can Factor Investing Become Scientific?](https://doi.org/10.2139/ssrn.4205613).（因果因子投资：因子投资能成为一门科学吗？）
- **Peter Spirtes et al.** (2000). Causation, Prediction, and Search.（因果、预测与搜索）
- **Victor Chernozhukov et al.** (2018). [Double/debiased machine learning for treatment and structural parameters](https://doi.org/10.1111/ectj.12097). *The Econometrics Journal*.（处理效应及结构参数的双重／去偏机器学习）
- **Xun Zheng et al.** (2018). [DAGs with NO TEARS: Continuous Optimization for Structure Learning](https://doi.org/10.48550/arXiv.1803.01422).（无泪的 DAG：用连续优化学习结构）
