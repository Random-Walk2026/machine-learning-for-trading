<a id="chapter-18-transaction-costs"></a>

# 第 18 章　交易成本（Chapter 18: Transaction Costs）

交易成本贯穿整个研究流程。它影响因子评价、模拟、组合构建、风险管理和生产监测，不能只在回测结束时扣除一次。许多策略的预测并没有错，失败的原因是忽略了实际如何成交。

<a id="learning-objectives"></a>

## 学习目标

- 指出从因子评估、回测到组合构建、风险管理与上线监测，交易成本在哪些环节进入 ML4T 流程。
- 区分显性成本、隐性成本及容量相关成本，并为每种成分选择对应的建模方法。
- 解释执行成本怎样随市场状态、日内流动性、波动率和执行紧迫程度而变化。
- 选择并校准回测的基准成本模型，从价差假设到线性及平方根冲击模型；缺乏实际成交数据时，在研究中采用保守默认值。
- 比较 TWAP、VWAP、自适应参与率和 Almgren–Chriss 式最优执行等方法，分析其市场冲击、时机风险与信号衰减的取舍。
- 用交易成本分析拆解已实现成本、诊断模型误设并重新校准事前假设。
- 运用盈亏平衡换手率、最低所需优势、剩余待实现 alpha（alpha-to-go）、容量分析及预先约定的停用标准，判断扣除成本后策略在经济上是否仍可行。

<a id="sections"></a>

## 章节内容

<a id="181-where-costs-enter-the-ml4t-workflow"></a>

### 18.1 交易成本在哪些环节进入 ML4T 流程

本节把成本放到整个流程中考察。它约束因子评估、模拟、组合构建、风险管理和生产监测，作用远超过回测中的一次调整。本章的核心判断是，许多策略失败在实施环节，即使其预测本身没有问题。

- [`01_cost_taxonomy`](01_cost_taxonomy.ipynb) — 比较本书七类资产的交易所收费结构和价差状态，据此计算各案例实现盈亏平衡所需的 alpha。使用 cme_futures、crypto_perps、etfs 及另外 3 项数据。
- [`03_market_impact_calibration`](03_market_impact_calibration.ipynb) — 用真实市场数据校准冲击模型，从纳斯达克 100 的成交分类数据估计 Kyle 的 λ，描绘日内成交量分布，并估计各资产类别的策略容量上限。使用 cme_futures、crypto_perps、etfs 及另外 5 项数据。

<a id="182-a-cost-taxonomy-for-practitioners"></a>

### 18.2 实务中的交易成本分类

本节将交易成本分为显性成本、隐性成本和容量相关成本，并说明每一类需要怎样建模。区分这些成本，有助于找出从毛收益到净收益的具体损耗来源，避免用一个笼统的滑点假设涵盖所有成本。

- [`01_cost_taxonomy`](01_cost_taxonomy.ipynb) — 梳理本书七类资产的交易成本，比较交易所收费结构、价差状态，以及各案例在相应条件下达到盈亏平衡所需的 alpha。使用 cme_futures、crypto_perps、etfs 及另外 3 项数据。
- [`02_spread_estimation`](02_spread_estimation.ipynb) — 使用两种经典估计量从 OHLCV 数据估计买卖价差，以实际观测的市场微观结构数据验证估计结果，并将这两种方法应用于全部七类资产。使用 cme_futures、crypto_perps、etfs 及另外 5 项数据。
- [`12_commission_slippage_comparison`](12_commission_slippage_comparison.ipynb) — 并列比较 ml4t.backtest.models 中全部 6 种佣金模型和 5 种滑点模型。在多个交易规模下，用各模型分别计算同一笔交易的成本，为 4 类资产定义成本模型组合，并衡量模型选择对损益的影响，以及这种影响如何随调仓频率变化。

<a id="183-the-microstructure-regime-link"></a>

### 18.3 交易成本与市场微观结构状态

成本参数会变，应视日内时段、波动率、流动性和市场压力而定。若把危机时期的执行当作常态，或假设今天的价差与盘口深度会一直稳定，设计再好的成本模型也可能误导。

- [`02_spread_estimation`](02_spread_estimation.ipynb) — 采用两种经典估计法，从 OHLCV 数据推估买卖价差，以真实微观结构数据加以验证，再应用于七类资产。使用 cme_futures、crypto_perps、etfs 及另外 5 项数据。
- [`03_market_impact_calibration`](03_market_impact_calibration.ipynb) — 用真实市场数据校准冲击模型，从纳斯达克 100 的成交分类数据估计 Kyle 的 λ，描绘日内成交量分布，并估计各资产类别的策略容量上限。使用 cme_futures、crypto_perps、etfs 及另外 5 项数据。

<a id="184-baseline-backtesting-cost-models"></a>

### 18.4 回测中的基准成本模型

从仅考虑价差的假设，逐步过渡到线性滑点及平方根冲击模型。本节提供可在研究回测中使用的工具，同时解释简单模型何时足够、何时过于乐观，以及为什么保守校准往往适合作为起点。

- [`03_market_impact_calibration`](03_market_impact_calibration.ipynb) — 用真实市场数据校准冲击模型，从纳斯达克 100 的成交分类数据估计 Kyle 的 λ，描绘日内成交量分布，并估计各资产类别的策略容量上限。使用 cme_futures、crypto_perps、etfs 及另外 5 项数据。
- [`06_ml4t_execution_demo`](06_ml4t_execution_demo.ipynb) — 使用 etfs 数据演示如何通过 ml4t.backtest.execution 模块构建现实的执行成本模型。该库提供四种市场冲击模型。

<a id="185-execution-algorithms-as-controls-not-magic"></a>

### 18.5 用执行算法管理权衡

TWAP、VWAP 和随市场状态调整的参与率，是管理权衡的办法，无法消除交易成本。要把执行设计与信号半衰期、紧迫性和容量联系起来。如何成交属于策略设计本身，不能留到最后再交给交易台考虑。

- [`04_vwap_twap_execution`](04_vwap_twap_execution.ipynb) — 在合成数据上实现最常见的两种执行基准。
- [`07_ml4t_volume_participation`](07_ml4t_volume_participation.ipynb) — 在合成数据上演示如何使用 ml4t.backtest.execution 中的 VolumeParticipationLimit，模拟更符合机构交易实际的订单执行。
- [`08_ml_dynamic_execution`](08_ml_dynamic_execution.ipynb) — 研究如何用机器学习根据实时行情动态调整执行策略。用模型预测更合适的执行参数，而不必始终遵循固定的 VWAP/TWAP 计划。

<a id="186-optimizing-execution-with-almgren-chriss-as-a-unifying-framework"></a>

### 18.6 用 Almgren–Chriss 统一框架优化执行

Almgren–Chriss 把冲击、时机风险和紧迫性纳入同一个清楚的框架。其价值在于让研究者有条理地判断执行是否可行、把组合目标与实际交易条件联系起来，而不在于算出一张完美的交易时刻表。

- [`05_almgren_chriss_optimal_execution`](05_almgren_chriss_optimal_execution.ipynb) — 实现 Almgren–Chriss（2001）的经典最优执行框架，推导执行策略的有效前沿，计算最优执行轨迹，并演示交易成本分析（TCA）的方法。

<a id="187-transaction-cost-analysis-and-model-validation"></a>

### 18.7 交易成本分析与模型验证

通过执行缺口、成本分解、考虑市场状态的基准比较和校准，把实际成交转化为模型反馈。这样，成本假设便可依据实盘证据逐项检验、拆解和修正，形成从研究到执行再回到研究的闭环。

- [`01_cost_taxonomy`](01_cost_taxonomy.ipynb) — 比较本书七类资产的交易所收费结构和价差状态，据此计算各案例实现盈亏平衡所需的 alpha。使用 cme_futures、crypto_perps、etfs 及另外 3 项数据。
- [`10_gross_vs_net_performance`](10_gross_vs_net_performance.ipynb) — 提供完整框架，分析策略毛表现（理论值）与净表现（实现值）之间的差距。这是对任何交易策略都不可少的现实检验。

<a id="188-designing-practical-cost-guardrails"></a>

### 18.8 制定可执行的成本控制规则

建立盈亏平衡换手率、最低所需优势、剩余待实现 alpha、容量分析和停用标准等决策规则。正视交易摩擦后，据此判断策略能否部署、能否扩大规模、是否需要修改，或者应当放弃。

- [`03_market_impact_calibration`](03_market_impact_calibration.ipynb) — 用真实市场数据校准冲击模型，从纳斯达克 100 的成交分类数据估计 Kyle 的 λ，描绘日内成交量分布，并估计各资产类别的策略容量上限。使用 cme_futures、crypto_perps、etfs 及另外 5 项数据。
- [`09_frequency_tradeoff`](09_frequency_tradeoff.ipynb) — 在合成数据上演示不同调仓频率下，信号质量和交易成本之间的关键权衡。
- [`10_gross_vs_net_performance`](10_gross_vs_net_performance.ipynb) — 提供完整框架，分析策略毛表现（理论值）与净表现（实现值）之间的差距。这是对任何交易策略都不可少的现实检验。
- [`11_cost_cliff`](11_cost_cliff.ipynb) — 展示交易成本对日内策略的显著影响。按毛收益看似出色的策略，在现实成本下往往无法盈利，或仅接近盈亏平衡。

跨案例比较扣除成本后哪些策略仍有收益，见第 20 章 [`20_strategy_synthesis/06_cost_survival`](../20_strategy_synthesis/06_cost_survival.ipynb)。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 18_transaction_costs/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "18_transaction_costs"
```

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [交易成本：买卖价差、滑点与市场冲击（Trading Costs: Spread, Slippage, and Market Impact）](https://ml4trading.io/primer/trading-costs-spread-slippage-and-market-impact/)

**进阶**

- [执行缺口与交易成本分析（Implementation Shortfall and Transaction Cost Analysis）](https://ml4trading.io/primer/implementation-shortfall-and-transaction-cost-analysis/)
- [与交易工具相适配的成本模型（Instrument-Appropriate Transaction Cost Models）](https://ml4trading.io/primer/instrument-appropriate-transaction-cost-models/)
- [用换手率检验收益能否抵御成本（Turnover as a Cost-Survival Diagnostic）](https://ml4trading.io/primer/turnover-as-a-cost-survival-diagnostic/)

**高级**

- [Almgren–Chriss 最优执行（Almgren-Chriss Optimal Execution）](https://ml4trading.io/primer/almgren-chriss-optimal-execution/)
- [缺乏弹性的市场与资金流驱动的价格（Inelastic Markets and Flow-Driven Prices）](https://ml4trading.io/primer/inelastic-markets-and-flow-driven-prices/)
- [平方根市场冲击与基于参与率的成本模型（Square-Root Market Impact and Participation-Based Cost Models）](https://ml4trading.io/primer/square-root-market-impact-and-participation-based-cost-models/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Albert S. Kyle** (1985). [Continuous Auctions and Insider Trading](https://doi.org/10.2307/1913210). *Econometrica*.（连续竞价与内幕交易）
- **Ananth Madhavan** (2002). [Market Microstructure: A Practitioner's Guide](https://www.jstor.org/stable/4480415). *Financial Analysts Journal*.（市场微观结构：从业者指南）
- **Andrea Frazzini et al.** (2018). [Trading Costs](https://doi.org/10.2139/ssrn.3229719).（交易成本）
- **Anna A. Obizhaeva and Jiang Wang** (2013). [Optimal trading strategy and supply/demand dynamics](https://doi.org/10.1016/j.finmar.2012.09.001). *Journal of Financial Markets*.（最优交易策略与供需动态）
- **Bence Toth et al.** (2011). [Anomalous price impact and the critical nature of liquidity in financial markets](https://doi.org/10.1103/PhysRevX.1.021006). *Physical Review X*.（异常价格冲击与金融市场中流动性的临界特性）
- **Christopher Schwarz et al.** (2022). [The 'Actual Retail Price' of Equity Trades](https://doi.org/10.2139/ssrn.4189239).（股票交易的“实际零售价格”）
- **Damian Eduardo Taranto et al.** (2018). [Linear models for the impact of order flow on prices. I. History dependent impact models](https://doi.org/10.1080/14697688.2017.1395903). *Quantitative Finance*.（订单流对价格冲击的线性模型（一）：依赖历史的冲击模型）
- **Dmitriy Muravyev and Neil D. Pearson** (2020). [Option Trading Costs Are Lower than You Think](https://doi.org/10.2139/ssrn.2580548).（期权交易成本低于你的预期）
- **Emilio Said** (2022). [Market Impact: Empirical Evidence, Theory and Practice](http://arxiv.org/abs/2205.07385).（市场冲击：实证证据、理论与实践）
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.（量化投资基础）
- **Hector Chan** (2022). [Market Impact Decay and Capacity](https://doi.org/10.3905/jpm.2022.1.382). *The Journal of Portfolio Management*.（市场冲击衰减与策略容量）
- **James O'Donovan and Gloria Yang Yu** (2024). [A Transaction Cost Perspective on Option Anomalies](https://doi.org/10.2139/ssrn.4806038).（从交易成本视角看期权异象）
- **Jean-Philippe Bouchaud** (2022). [The inelastic market hypothesis: a microstructural interpretation](https://doi.org/10.1080/14697688.2022.2068052). *Quantitative Finance*.（市场缺乏弹性假说的微观结构解释）
- **Joel Hasbrouck** (1991). [Measuring the Information Content of Stock Trades](https://doi.org/10.2307/2328693). *The Journal of Finance*.（衡量股票成交的信息含量）
- **Marco Avellaneda and Sasha Stoikov** (2008). [High-frequency trading in a limit order book](https://doi.org/10.1080/14697680701381228). *Quantitative Finance*.（限价订单簿中的高频交易）
- **Nikolaus Hautsch and Ruihong Huang** (2012). [The market impact of a limit order](https://doi.org/10.1016/j.jedc.2011.09.012). *Journal of Economic Dynamics and Control*.（限价订单的市场冲击）
- **Nina Karnaukh et al.** (2015). [Understanding FX Liquidity](https://doi.org/10.2139/ssrn.2329738).（理解外汇市场流动性）
- **Rama Cont et al.** (2014). [The Price Impact of Order Book Events](https://doi.org/10.1093/jjfinec/nbt003). *Journal of Financial Econometrics*.（订单簿事件的价格冲击）
- **Robert Almgren and Neil Chriss** (2001). [Optimal execution of portfolio transactions](https://doi.org/10.21314/jor.2001.041). *The Journal of Risk*.（投资组合交易的最优执行）
- **Ryan Donnelly** (2022). [Optimal Execution: A Review](https://doi.org/10.1080/1350486X.2022.2161588). *Applied Mathematical Finance*.（最优执行综述）
- **Steven L. Heston et al.** (2023). [Option Momentum](https://papers.ssrn.com/abstract=4113680).（期权动量）
- **Tarun Chordia et al.** (2000). [Commonality in liquidity](https://doi.org/10.1016/S0304-405X(99)00057-4). *Journal of Financial Economics*.（流动性的共性）
- **Thomas Ho and Hans R. Stoll** (1981). [Optimal dealer pricing under transactions and return uncertainty](https://doi.org/10.1016/0304-405X(81)90020-9). *Journal of Financial Economics*.（交易和收益不确定下的交易商最优定价）
- **Xavier Gabaix and Ralph S. J. Koijen** (2021). [In Search of the Origins of Financial Fluctuations: The Inelastic Markets Hypothesis](https://doi.org/10.3386/w28967).（探寻金融波动的起源：市场缺乏弹性假说）
- **Yakov Amihud** (2002). [Illiquidity and stock returns: cross-section and time-series effects](https://doi.org/10.1016/S1386-4181(01)00024-6). *Journal of Financial Markets*.（非流动性与股票收益：横截面和时间序列效应）
- **Yuki Sato and Kiyoshi Kanazawa** (2024). [Does the square-root price impact law belong to the strict universal scalings?: quantitative support by a complete survey of the Tokyo stock exchange market](https://doi.org/10.48550/arXiv.2411.13965).（平方根价格冲击定律是否属于严格的普适标度规律？来自东京证券交易所全市场调查的定量支持）
- **Yuriy Nevmyvaka et al.** (2006). [Reinforcement learning for optimized trade execution](https://doi.org/10.1145/1143844.1143929). *Association for Computing Machinery*.（用于优化交易执行的强化学习）
- **Zoltan Eisler et al.** (2010). [The price impact of order book events: market orders, limit orders and cancellations](https://doi.org/10.48550/arXiv.0904.0900).（订单簿事件的价格冲击：市价单、限价单和撤单）
