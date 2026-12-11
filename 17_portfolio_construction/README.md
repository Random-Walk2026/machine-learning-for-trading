<a id="chapter-17-portfolio-construction"></a>

# 第 17 章　投资组合构建（Chapter 17: Portfolio Construction）

本章解释为什么仅有好的预测还不足以构成投资组合。资产配置将预期收益、风险估计和可承受风险的约束结合起来，据此确定实际持仓权重、杠杆和再平衡决策。这一步很重要，因为细小的建模选择既可能放大微弱的交易优势，也可能因持仓集中、仓位不稳或过度换手而毁掉原本很强的交易优势。

<a id="learning-objectives"></a>

## 学习目标

- 用预期收益、协方差、约束、杠杆和调仓选择，正式描述组合构建问题。
- 在第 16 章的回测报告上，补充能区分不同配置方法的指标，尤其是相对基准表现、集中度、分散程度和实施稳定性。
- 解释等权、波动率倒数加权及相关启发式配置为何仍是难以超越的基准。
- 用收缩估计、现实约束及考虑换手的正则化进行均值–方差优化。
- 将凯利仓位，尤其是分数凯利，理解为以对数增长为原则、把信号强度转化为仓位大小的方法。
- 构建并评估层次配置，优先保持分散结构稳定，避免直接对协方差矩阵求逆。
- 在统一的研究协议下比较不同配置方法，同时控制选择配置方法所产生的偏差和其他形式的过拟合。

<a id="sections"></a>

## 章节内容

<a id="171-defining-the-allocation-problem"></a>

### 17.1 定义资产配置问题

本节解释为什么仅有好的预测还不足以构成投资组合。资产配置将预期收益、风险估计和可承受风险的约束结合起来，据此确定实际持仓权重、杠杆和再平衡决策。这个环节中细小的建模选择既可能放大微弱的交易优势，也可能因持仓集中、仓位不稳或过度换手而毁掉原本很强的交易优势。

<a id="172-a-portfolio-construction-workflow"></a>

### 17.2 组合构建的研究流程

本节把组合构建整理成有文档记录的研究流程，使原本藏在 Notebook 代码中的优化器调用及其决策依据清晰可查。编写配置方法说明表、控制信息泄漏、对齐估计窗口，并将预测与仓位确定分开，这些做法使整个配置环节可供审计，也让问题更容易定位。这样可以防止组合设计本身成为新的隐性过拟合来源。

<a id="173-portfolio-evaluation-metrics"></a>

### 17.3 组合评估指标

扩展第 16 章的报告，加入能区分配置方法的指标，包括相对基准表现、持仓集中度、分散程度和实施稳定性。仅看夏普比率无法完成比较，报告还应包含信息比率、主动份额、赫芬达尔指数（HHI）、风险贡献和杠杆稳定性。配置质量体现在组合结构、稳定程度及收益上。

- [`01_portfolio_metrics`](01_portfolio_metrics.ipynb) — 使用 `ml4t-diagnostic` 代替已停止维护的 pyfolio，从已登记的 ETF 配置回测计算风险收益、回撤及相对基准统计量。说明各指标忽略了什么、滚动指标怎么读，以及如何整理成可分享的报告。使用 etfs 数据。

<a id="174-defining-baseline-allocators"></a>

### 17.4 建立基准配置方法

先建立稳健的基准，再考虑复杂优化。等权、波动率倒数加权、波动率目标、信号得分加权、风险平价、保形区间定仓和凯利仓位都是值得认真比较的方法。复杂配置若不能可靠超过这些简单规则，就很难为额外的估计负担找到理由。

- [`04_kelly_criterion`](04_kelly_criterion.ipynb) — 从二元赌局推导凯利准则，推广到连续收益和多资产组合，并说明承受如此算出的杠杆需要什么条件。使用 etfs 数据。
- [`05_factor_allocation_evidence`](05_factor_allocation_evidence.ipynb) — 依据近一个世纪的 AQR 和 Fama–French 因子收益，考察哪些收益来源能彼此分散风险。讨论研究界已测试数百个候选因子时适用的显著性门槛、八类资产中价值与动量的相关性，以及事后选定的危机窗口能说明什么、又无法证明什么。
- [`07_conformal_position_sizing`](07_conformal_position_sizing.ipynb) — 按每个实体的保形预测区间宽度确定仓位，无需协方差矩阵。在已登记的 ETF 和 CME 期货预测上，与等权及得分加权比较。使用 etfs 和 cme_futures 数据。

<a id="175-mean-variance-optimization-and-the-markowitz-curse"></a>

### 17.5 均值–方差优化与马科维茨诅咒

均值–方差优化（MVO）是经典但脆弱的框架。预期收益有噪声、协方差求逆不稳定，都可导致极端权重。收缩、因子结构和明确约束能发挥正则化作用。金融实践仍大量使用 MVO，本节说明怎样在承认这些现实局限时使用它。

- [`02_mean_variance_optimization`](02_mean_variance_optimization.ipynb) — 从头构建有效前沿，求出最大夏普比率组合和最小方差组合。在一个窗口估计后固定权重，随后在较晚的窗口评估，并与三种无需估计预期收益的启发式配置相比。使用 etfs 数据。
- [`03_robust_optimization`](03_robust_optimization.ipynb) — 演示处理估计误差的两条路线：Ledoit–Wolf 收缩改善估计本身；风险平价、最小方差和最小条件回撤通过改变优化目标，减少对估计量的依赖。使用 etfs 数据。

<a id="176-optimizing-for-stability-with-hierarchical-risk-parity"></a>

### 17.6 用层次风险平价优化稳定性

层次风险平价（HRP）优先追求稳定性，可替代基于矩阵求逆的优化。将相关资产聚类，再按层次分配资金，强调分散结构，避免 MVO 一些最严重的估计问题。它回答一个实务难题：协方差估计嘈杂且优化器不稳定代价高时，怎样构建分散的组合？

- [`06_hierarchical_risk_parity`](06_hierarchical_risk_parity.ipynb) — 按聚类、准对角化和递归二分三个步骤实现 HRP，追踪权重集中度的来源，再以前向滚动验证对比收缩 MVO 与两种启发式配置。使用 etfs 数据。

<a id="177-comparing-allocator-performance"></a>

### 17.7 比较配置方法的表现

公平比较要求输入和回测协议一致，考虑各方法耗用的自由度，并防止不断尝试配置直到某一种表现良好所产生的过拟合。本节只改变资产配置方法。

- [`08_library_comparison`](08_library_comparison.ipynb) — 用同一组估计矩，在 PyPortfolioOpt、Riskfolio-Lib 和 skfolio 中求解可比较的配置。对齐优化目标后，检查各结果是否在求解器的容差范围内一致，再将各组权重固定，到同一个后续窗口评分。使用 etfs 数据。
- [`09_allocator_comparison`](09_allocator_comparison.ipynb) — _运行约 6 分钟。_ 对同一个岭回归信号比较等权、波动率倒数加权、收缩 MVO 和 HRP。打开留出集前就选定配置方法，留出集仅用于描述该选择随后的表现。使用 etfs 数据。

<a id="178-deep-learning-for-portfolio-construction"></a>

### 17.8 用深度学习构建组合

端到端组合学习用直接将特征映射为仓位的策略，取代模块化的“先预测、再优化”，并以组合层面的目标训练。好处是梯度按经过风险缩放和扣除成本后的组合收益奖励模型；代价是预测误差、仓位、换手与敞口控制交织在同一损失曲面上。这些方法使用的预测输入与经典配置不同，因此用简单启发式规则作基准，不直接与 MVO 论高低。

- [`11_dl_portfolio_allocation`](11_dl_portfolio_allocation.ipynb) — 按 Zhang、Zohren 与 Roberts（2020）的方法，训练一个用 softmax 输出头直接生成纯多头权重的 LSTM，优化可微的夏普比率损失，与等权和波动率倒数加权比较。使用 etfs 数据。
- [`12_vlstm_portfolio`](12_vlstm_portfolio.ipynb) — 在 LSTM 编码器前加入 TFT 式变量选择网络，输出标量信号，通过波动率目标层转化为多空仓位，并在训练损失内计入换手成本。使用 etfs 数据。
- [`13_deepm_regime_robust`](13_deepm_regime_robust.ipynb) — 实现 DeePM 框架（Wood、Roberts 与 Zohren，2026）。其 SoftMin 目标惩罚最差滚动窗口的表现；以相同架构在移除该惩罚后重新训练，进行消融对比。使用 etfs 数据。

跨案例的资产配置方法比较见第 20 章的 [`20_strategy_synthesis/05_portfolio_allocation`](../20_strategy_synthesis/05_portfolio_allocation.ipynb)。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 17_portfolio_construction/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "17_portfolio_construction"
```

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [协方差矩阵及其估计为何失灵（Covariance Matrices, Estimation, and Why They Break）](https://ml4trading.io/primer/covariance-matrices-estimation-and-why-they-break/)
- [特征值、特征向量与协方差的几何解释（Eigenvalues, Eigenvectors, and the Geometry of Covariance）](https://ml4trading.io/primer/eigenvalues-eigenvectors-and-the-geometry-of-covariance/)
- [夏普比率：定义、年化与估计噪声（Sharpe Ratio: Definition, Annualization, and Estimation Noise）](https://ml4trading.io/primer/sharpe-ratio-definition-annualization-and-estimation-noise/)
- [偏差与方差的权衡（The Bias-Variance Tradeoff）](https://ml4trading.io/primer/the-bias-variance-tradeoff/)
- [交易成本：买卖价差、滑点与市场冲击（Trading Costs: Spread, Slippage, and Market Impact）](https://ml4trading.io/primer/trading-costs-spread-slippage-and-market-impact/)
- [波动率：已实现波动率、隐含波动率及波动率聚集的原因（Volatility: Realized, Implied, and Why It Clusters）](https://ml4trading.io/primer/volatility-realized-implied-and-why-it-clusters/)

**进阶**

- [CAPM、APT 与 Fama–French 模型：从贝塔到多因子定价（CAPM, APT, and Fama-French: From Beta to Multifactor Pricing）](https://ml4trading.io/primer/capm-apt-and-fama-french-from-beta-to-multifactor-pricing/)
- [用于组合配置的协方差收缩估计（Covariance Shrinkage for Portfolio Allocation）](https://ml4trading.io/primer/covariance-shrinkage-for-portfolio-allocation/)
- [估计误差与马科维茨诅咒（Estimation Error and the Markowitz Curse）](https://ml4trading.io/primer/estimation-error-and-the-markowitz-curse/)
- [金融市场中的干扰、溢出和对稳定单元处理值假设（SUTVA）的违反（Interference, Spillovers, and SUTVA Violations in Financial Markets）](https://ml4trading.io/primer/interference-spillovers-and-sutva-violations-in-financial-markets/)
- [多资产组合中的凯利准则与分数凯利（Kelly Criterion and Fractional Kelly for Multi-Asset Portfolios）](https://ml4trading.io/primer/kelly-criterion-and-fractional-kelly-for-multi-asset-portfolios/)
- [组合构建：从预测走向持仓（Portfolio Construction as the Translation Layer）](https://ml4trading.io/primer/portfolio-construction-as-the-translation-layer/)
- [正则化的几何意义：岭回归、LASSO 与弹性网如何发挥作用（Regularization Geometry: How Ridge, LASSO, and Elastic Net Actually Work）](https://ml4trading.io/primer/regularization-geometry-how-ridge-lasso-and-elastic-net-actually-work/)

**高级**

- [Black–Litterman 模型与基于观点的资产配置（Black-Litterman and Views-Based Allocation）](https://ml4trading.io/primer/black-litterman-and-views-based-allocation/)
- [因子模拟组合（Factor-Mimicking Portfolios）](https://ml4trading.io/primer/factor-mimicking-portfolios/)
- [参数不确定性下的对冲（Hedging Under Parameter Uncertainty）](https://ml4trading.io/primer/hedging-under-parameter-uncertainty/)
- [层次风险平价：聚类、准对角化与递归二分（Hierarchical Risk Parity: Clustering, Quasi-Diagonalization, and Recursive Bisection）](https://ml4trading.io/primer/hierarchical-risk-parity-clustering-quasi-diagonalization-and-recursive-bisection/)
- [金融 PCA 中的随机矩阵理论（Random Matrix Theory for PCA in Finance）](https://ml4trading.io/primer/random-matrix-theory-for-pca-in-finance/)
- [风险贡献、风险平价，以及资金权重为何会误导（Risk Contribution, Risk Parity, and Why Capital Weights Mislead）](https://ml4trading.io/primer/risk-contribution-risk-parity-and-why-capital-weights-mislead/)
- [自相关与非正态收益下的夏普比率（Sharpe Ratio Under Autocorrelation and Non-Normal Returns）](https://ml4trading.io/primer/sharpe-ratio-under-autocorrelation-and-non-normal-returns/)
- [金融统计网络与过滤相关图（Statistical Financial Networks and Filtered Correlation Graphs）](https://ml4trading.io/primer/statistical-financial-networks-and-filtered-correlation-graphs/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Adir Saly-Kaufmann et al.** (2026). [Deep Learning for Financial Time Series: A Large-Scale Benchmark of Risk-Adjusted Performance](https://doi.org/10.48550/arXiv.2603.01820).（金融时间序列深度学习：风险调整表现的大规模基准测试）
- **Alexandre Antonov et al.** (2024). [Overcoming Markowitz's Instability with the Help of the Hierarchical Risk Parity (HRP): Theoretical Evidence](https://doi.org/10.2139/ssrn.4748151).（用层次风险平价（HRP）克服马科维茨优化的不稳定性：理论证据）
- **Andrew Ang and Geert Bekaert** (2002). [International Asset Allocation With Regime Shifts](https://doi.org/10.1093/rfs/15.4.1137). *Review of Financial Studies*.（状态转换下的国际资产配置）
- **Ashwin Alankar et al.** (2023). [Fairy Tails: Lessons from 150 Years of Drawdowns](https://doi.org/10.3905/jpm.2023.1.503). *The Journal of Portfolio Management*.（尾部故事：150 年回撤史的教训）
- **Brian Hurst** (2010). Understanding Risk Parity.（理解风险平价）
- **Clifford Asness et al.** (2017). [Contrarian Factor Timing Is Deceptively Difficult](https://doi.org/10.3905/jpm.2017.43.5.072). *Journal of Portfolio Management*.（逆向因子择时比看上去更难）
- **Gautier Marti et al.** (2021). [A Review of Two Decades of Correlations, Hierarchies, Networks and Clustering in Financial Markets](https://doi.org/10.1007/978-3-030-65459-7_10). *Springer International Publishing*.（金融市场中相关性、层次、网络与聚类的二十年研究综述）
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.（量化投资基础）
- **Harry Markowitz** (1952). Portfolio selection. *The journal of finance*.（投资组合选择）
- **Jacques Joubert et al.** (2024). [Enhanced Backtesting for Practitioners](https://doi.org/10.3905/jpm.2024.1.637). *The Journal of Portfolio Management*.（面向从业者的改进回测方法）
- **Kieran Wood et al.** (2026). [DeePM: Regime-Robust Deep Learning for Systematic Macro Portfolio Management](https://doi.org/10.48550/arXiv.2601.05975).（DeePM：用于系统化宏观组合管理、对市场状态具有稳健性的深度学习）
- **Marcos Lopez de Prado** (2016). [A Robust Estimator of the Efficient Frontier](https://doi.org/10.2139/ssrn.3469961).（有效前沿的一种稳健估计方法）
- **Marcos Lopez de Prado** (2016). [Building Diversified Portfolios that Outperform Out-of-Sample](https://doi.org/10.2139/ssrn.2708678).（构建在样本外取得优异表现的分散化组合）
- **Olaf Korn et al.** (2022). [Drawdown Measures: Are They All the Same?](https://doi.org/10.3905/jpm.2022.1.346). *The Journal of Portfolio Management*.（回撤指标都一样吗？）
- **Olivier Ledoit and Michael Wolf** (2003). [Improved estimation of the covariance matrix of stock returns with an application to portfolio selection](https://doi.org/10.1016/S0927-5398(03)00007-0). *Journal of Empirical Finance*.（改进股票收益协方差矩阵的估计及其在投资组合选择中的应用）
- **Richard C.. Grinold and Ronald N.. Kahn** (2000). Active portfolio management: A quantitative approach for providing superior returns and controlling risk. *McGraw-Hill*.（主动投资组合管理：争取超额收益与控制风险的量化方法）
- **Ross French** (2024). [Sizing Matters: Optimal Scaling of Long and Short Exposures in Equity Portfolios](https://doi.org/10.3905/jpm.2024.1.596). *The Journal of Portfolio Management*.（仓位大小很重要：股票组合多空敞口的最优缩放）
- **Sébastien Maillard et al.** (2008). [On the Properties of Equally-Weighted Risk Contributions Portfolios](https://doi.org/10.2139/ssrn.1271972). *SSRN Electronic Journal*.（等风险贡献组合的性质）
- **Theis Ingerslev Jensen et al.** (2024). [Machine Learning and the Implementable Efficient Frontier](https://doi.org/10.2139/ssrn.4187217).（机器学习与可实施的有效前沿）
- **Thomas Raffinot** (2016). [Hierarchical Clustering Based Asset Allocation](https://papers.ssrn.com/abstract=2840729).（基于层次聚类的资产配置）
- **Tom Liu and Stefan Zohren** (2023). [Multi-Factor Inception: What to Do with All of These Features?](https://doi.org/10.48550/arXiv.2307.13832).（多因子之始：如何处理这么多特征？）
- **Victor DeMiguel et al.** (2009). [Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?](https://doi.org/10.1093/rfs/hhm075). *The Review of Financial Studies*.（最优分散与朴素分散：1/N 组合策略究竟有多低效？）
- **Vincent Tan and Stefan Zohren** (2025). [Estimation of Large Financial Covariances: A Cross-Validation Approach](https://doi.org/10.3905/jpm.2024.1.669). *The Journal of Portfolio Management*.（大型金融协方差矩阵估计：交叉验证方法）
- **Yijie Wang et al.** (2025). [Machine Learning Meets Markowitz](https://doi.org/10.2139/ssrn.5947774).（当机器学习遇上马科维茨）
- **Yizhan Shu and John M. Mulvey** (2025). [Dynamic Factor Allocation Leveraging Regime-Switching Signals](https://doi.org/10.3905/jpm.2024.1.649). *The Journal of Portfolio Management*.（利用状态转换信号进行动态因子配置）
- **Zihao Zhang et al.** (2020). [Deep Learning for Portfolio Optimization](https://doi.org/10.3905/jfds.2020.1.042). *The Journal of Financial Data Science*.（面向组合优化的深度学习）
