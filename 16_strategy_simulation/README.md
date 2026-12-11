<a id="chapter-16-strategy-simulation"></a>

# 第 16 章　策略模拟（Chapter 16: Strategy Simulation）

回测不能证明策略有效。它的作用是在现实假设下有系统地寻找策略失效的条件，能经受住这种检验的结果才值得报告。由此，泄漏检查、执行假设是否现实、成本敏感性和市场状态诊断都直接构成证据，不能留到最后当作例行手续。

先建模拟器，再建策略，以便将每个后续结果追溯到明确的时间、成交、成本和记账规则。然后逐一测量这些规则的影响，使两个引擎结果不一致时有据可查。最后讨论一个足以动摇许多已报告夏普比率的问题：选中这条看似不错的策略之前，总共看过多少条？

<a id="learning-objectives"></a>

## 学习目标

- 明确写出回测交易协议，包括信号时点、执行、调仓、仓位大小、成本、约束、数据可用性与基准选择。
- 从交易协议的实际含义、对状态的依赖及适用场景区分向量化和事件驱动回测，理解各自的优势和局限。
- 构建并解读透明的非机器学习基准策略，为后续模型比较提供稳定的参照。
- 用一套核心报告来评估策略，包括毛收益与净收益、回撤、换手、基准比较、成本敏感性以及按市场状态拆分的诊断。
- 区分单一固定策略的估计误差与考虑搜索过程的推断，借助置信区间、折减夏普比率和 Rademacher Anti-Serum 界判断所报告的夏普比率是否可信。
- 解释预测质量与交易质量为何会分离，以及为何不能仅用信息系数来挑选可部署的策略。

<a id="sections"></a>

## 章节内容

<a id="161-backtesting-as-falsification"></a>

### 16.1 将回测视为证伪

确立全章的证据标准：结果须经得起主动寻找反例的检验，外观出色还不够。没有单独归属于本节的 Notebook，后面的每个 Notebook 都是这一原则的实例。

<a id="162-specifying-your-backtest-protocol"></a>

### 16.2 明确回测协议

把证伪落实为具体检查清单。只有写明信号时序、调仓、仓位规模、成交、成本及约束，结果才有可解释性。文献中的许多分歧，究其原因在于协议不同，而未必是对信号质量有分歧。

- [`01_backtest_first_principles`](01_backtest_first_principles.ipynb) - 用 Polars 和 NumPy 构建组合模拟器，采用下一开盘价成交、按比例收费、现金约束，随后在完全相同的日期上回测十只 ETF 的风险调整动量规则与 60/40 基准组合。依据事先写明的通过/不通过标准打分，结果有两项未达标。
- [`08_signal_method_comparison`](08_signal_method_comparison.ipynb) - 用三种规则将登记库中的模型预测变成仓位：一种使用固定零阈值，另两种使用百分位数。计算各规则的触发频率和状态切换频率，并解释为何这两种频率都不是换手率。
- [`02_futures_backtesting`](02_futures_backtesting.ipynb) - 另介绍期货特有的协议设定：合约乘数、每手佣金和跨夜交易时段的边界。

<a id="163-vectorized-and-event-driven-backtesting"></a>

### 16.3 向量化回测与事件驱动回测

从模拟的实际含义比较数组运算与顺序模拟。策略看似不变，现金释放时点、订单执行顺序、成交约定及对当前状态的依赖仍可改变结果。区别不限于所用软件库。

- [`03_single_asset_vectorbt`](03_single_asset_vectorbt.ipynb) - 在 VectorBT 中对 BTC/USDT 日线运行 RSI 均值回归规则。与买入持有在同样本金和成本下比较，并扫描阈值：结果曲面沿一个方向平坦，沿另一个方向则有变化。
- [`04_single_asset_ml4t_backtest`](04_single_asset_ml4t_backtest.ipynb) - 在事件驱动的 `ml4t-backtest` 引擎中运行同一规则，与向量化结果逐根价格柱对齐。此外还核对交易日志，计算每笔已平仓交易期间的最大有利与不利价格变动。
- [`05_stateful_strategies`](05_stateful_strategies.ipynb) - 三种无法用简单数组运算表示的策略：读取自身已实现盈亏来决定仓位的凯利策略；依据第一条腿的实际成交量来确定对冲规模的双腿配对交易；以及按回撤触发的熔断机制。
- [`02_futures_backtesting`](02_futures_backtesting.ipynb) - 对比考虑合约乘数的期货模拟与假设乘数为一的反事实模拟，二者重放相同的目标合约数。
- [`06_framework_parity`](06_framework_parity.ipynb) - 对同一 ETF 策略，分别用数组运算与顺序引擎运行，并对齐每交易一美元的成本。两种结果的差距呈累积趋势，而非来回摆动。
- [`07_engine_divergence_anatomy`](07_engine_divergence_anatomy.ipynb) - 每次只改一项配置并测量其影响，包括股数取整、预留佣金、成交顺序和调仓模式。有一项的影响恰好为零，因为执行器根本不会进入相应状态，这与影响很小是两回事。
- [`15_lean_engine_parity`](15_lean_engine_parity.ipynb)、[`17_backtrader_zipline_engine_parity`](17_backtrader_zipline_engine_parity.ipynb)、[`18_vectorbt_engine_parity`](18_vectorbt_engine_parity.ipynb) — 分别检查跨框架审计中 LEAN、Backtrader/Zipline 和 VectorBT 的结果，与相应 ML4T 配置核对成交、估值和期末价值。对不支持的资产模型明确标出，不用近似模型补齐。
- [`16_case_study_lean_parity`](16_case_study_lean_parity.ipynb) - 汇总全部审计，包括五个引擎和五个案例中只计引擎调用的运行时间对比。

<a id="164-an-auditable-non-ml-baseline"></a>

### 16.4 可审计的非机器学习基准

特意选取简单的 ETF 规则作为全章基础。后续模型有一个可靠、固定的参照，不会因为对手过弱或不断变化而显得优越。

- [`01_backtest_first_principles`](01_backtest_first_principles.ipynb) - 构建该基准，以同一协议运行并与 60/40 组合对比。

<a id="165-understanding-performance-metrics"></a>

### 16.5 理解业绩指标

界定后续章节沿用的报告内容。重点不在公式，而在于毛收益、净收益、夏普比率的不确定性、换手率和基准比较必须出现在同一份报告中。

- [`09_performance_reporting`](09_performance_reporting.ipynb) - 从协议对齐的 BTC 回测中编制报告，列示相对基准的累计收益、敞口、回撤、滚动夏普比率、月度收益及日收益分布。
- [`04_single_asset_ml4t_backtest`](04_single_asset_ml4t_backtest.ipynb) - 另将交易日志与引擎自身的账目核对，使报告可审计。

<a id="166-diagnosing-the-economic-value"></a>

### 16.6 诊断经济价值

汇总业绩可能严重掩盖问题。两项诊断分别揭示不同市场环境下的表现，以及调高成本假设后仍能保留多少收益。

- [`10_regime_backtest_analysis`](10_regime_backtest_analysis.ipynb) - 按波动与趋势状态拆分基准策略，用对数收益按状态分解最严重的回撤。结果发现危机状态的尾部并不比平常更差，原因是该规则会在收益率曲线平坦时买入债券，在股票危机日实际承受亏损的机会已经很少。
- [`14_cost_sensitivity`](14_cost_sensitivity.ipynb) - 在一组成本假设上逐点重跑策略，用两种方式报告盈亏平衡费率，并用美元逐项解释毛收益到净收益的差距。费用对最终价值的影响并不限于实际支付的金额。

<a id="167-statistical-inference-and-backtest-overfitting"></a>

### 16.7 统计推断与回测过拟合

过拟合也发生在策略选择阶段。即使没有真实优势，在大量变体中挑选也会抬高表观夏普比率。推断时必须纳入搜索过的整组策略，而不仅是最终胜出的那个。

- [`11_sharpe_ratio_inference`](11_sharpe_ratio_inference.ipynb) - 检视单一固定策略夏普比率的抽样分布，计算考虑偏度与峰度后的标准误，并估计要积累多少历史数据，才能将给定的夏普比率与零区分。
- [`12_dsr_validation`](12_dsr_validation.ipynb) - 介绍折减夏普比率和回测过拟合概率。对相同的观测夏普比率，按已测试策略数量做折减，再用组合对称交叉验证估计过拟合概率。
- [`13_ras_protocol`](13_ras_protocol.ipynb) - Rademacher Anti-Serum 界按整个候选集合的复杂度扣减，而非仅按尝试次数扣减，因此每个候选都会受到惩罚，并非只有最大值受罚。

<a id="168-summary"></a>

### 16.8 小结

重申回测作为证伪方法的原则，并将本章的基准交给第 17 至 19 章使用。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 16_strategy_simulation/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "16_strategy_simulation"

# 无图形界面运行（不需要显示器）
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 16_strategy_simulation/<notebook>.py
```

> 四个一致性验证 Notebook（第 15 至 18 个）直接读取仓库内的审计文件
> `resources/framework_parity_audit.json`，无需调用外部引擎。要重新生成该文件，
> 需要安装 LEAN、Backtrader、Zipline Reloaded 以及两个版本的 VectorBT，
> 这些软件超出 `ml4t` 镜像所含范围。

<a id="dependencies"></a>

## 依赖关系

**上游章节**：第 6 章定义用于评判回测的策略条款表。第 7 章（§7.5）介绍信息系数；信息系数为何会与交易表现分离，是本章反复探讨的问题。

**下游章节**：第 17 章（组合构建）、第 18 章（交易成本）与第 19 章（风险管理）沿用这里的模拟器和报告框架。第 18 章用随订单规模及市场成交量变化的模型取代 §16.6 的固定费率。

**主要软件库**：`ml4t-backtest` 提供事件驱动引擎、配置选项和交易分析；`ml4t-diagnostic` 提供组合统计、夏普推断、折减夏普比率、Rademacher 界和报告图表；`vectorbt` 用于向量化对照。全章还使用 `polars`、`numpy` 和 `plotly`。

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [假设检验与 p 值（Hypothesis Testing and P-Values）](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)
- [多重检验与研究者的陷阱（Multiple Testing and the Researcher’s Trap）](https://ml4trading.io/primer/multiple-testing-and-the-researchers-trap/)
- [夏普比率：定义、年化与估计噪声（Sharpe Ratio: Definition, Annualization, and Estimation Noise）](https://ml4trading.io/primer/sharpe-ratio-definition-annualization-and-estimation-noise/)
- [信息系数（The Information Coefficient）](https://ml4trading.io/primer/the-information-coefficient/)
- [交易成本：买卖价差、滑点与市场冲击（Trading Costs: Spread, Slippage, and Market Impact）](https://ml4trading.io/primer/trading-costs-spread-slippage-and-market-impact/)

**进阶**

- [用于相关数据的区块自助法与置换检验（Block Bootstrap and Permutation Testing for Dependent Data）](https://ml4trading.io/primer/block-bootstrap-and-permutation-testing-for-dependent-data/)
- [从信息系数到信息比率（From Information Coefficient to Information Ratio）](https://ml4trading.io/primer/from-information-coefficient-to-information-ratio/)
- [留出集上的表现衰减与失效模式诊断（Holdout Decay and Failure-Mode Diagnosis）](https://ml4trading.io/primer/holdout-decay-and-failure-mode-diagnosis/)
- [标签重叠：为何有效样本比你以为的更少（Label Overlap: Why Your Sample Is Smaller Than You Think）](https://ml4trading.io/primer/label-overlap-why-your-sample-is-smaller-than-you-think/)
- [因子研究中的多重检验：搜索对发现结果的影响（Multiple Testing in Factor Research: The Search Tax on Discovery）](https://ml4trading.io/primer/multiple-testing-in-factor-research-the-search-tax-on-discovery/)
- [复现争论后的多重检验、研究复现与因子动物园（Multiple Testing, Replication, and the Factor Zoo After the Replication Wars）](https://ml4trading.io/primer/multiple-testing-replication-and-the-factor-zoo-after-the-replication-wars/)
- [调参中的选择偏差：为什么最佳验证分数会误导你（Selection Bias in Model Tuning: Why Your Best Validation Score Lies）](https://ml4trading.io/primer/selection-bias-in-model-tuning-why-your-best-validation-score-lies/)
- [用换手率检验收益能否抵御成本（Turnover as a Cost-Survival Diagnostic）](https://ml4trading.io/primer/turnover-as-a-cost-survival-diagnostic/)
- [策略集合的 White 真实性检验与 SPA 自助法推断（White's Reality Check and SPA Bootstrap Inference for Strategy Families）](https://ml4trading.io/primer/whites-reality-check-and-spa-bootstrap-inference-for-strategy-families/)
- [相同权重为何可能代表不同策略（Why Identical Weights Can Mean Different Strategies）](https://ml4trading.io/primer/why-identical-weights-can-mean-different-strategies/)

**高级**

- [折减夏普比率与考虑搜索过程的回测推断（Deflated Sharpe Ratio and Search-Aware Backtest Inference）](https://ml4trading.io/primer/deflated-sharpe-ratio-and-search-aware-backtest-inference/)
- [自相关与非正态收益下的夏普比率（Sharpe Ratio Under Autocorrelation and Non-Normal Returns）](https://ml4trading.io/primer/sharpe-ratio-under-autocorrelation-and-non-normal-returns/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Andrew Ang and Geert Bekaert** (2002). [International Asset Allocation With Regime Shifts](https://doi.org/10.1093/rfs/15.4.1137). *Review of Financial Studies*.（状态转换下的国际资产配置）
- **Andrew W. Lo** (2002). [The Statistics of Sharpe Ratios](https://doi.org/10.2469/faj.v58.n4.2453).（夏普比率的统计学）
- **Ashwin Alankar et al.** (2023). [Fairy Tails: Lessons from 150 Years of Drawdowns](https://doi.org/10.3905/jpm.2023.1.503). *The Journal of Portfolio Management*.（尾部故事：150 年回撤史的教训）
- **Campbell R. Harvey et al.** (2016). [...and the Cross-Section of Expected Returns](https://doi.org/10.1093/rfs/hhv059). *Review of Financial Studies*.（……与预期收益的横截面）
- **David H. Bailey and Marcos Lopez de Prado** (2012). [The Sharpe Ratio Efficient Frontier](https://doi.org/10.2139/ssrn.1821643).（夏普比率的有效前沿）
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).（折减夏普比率：校正选择偏差、回测过拟合与非正态性）
- **David H. Bailey et al.** (2014). [Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance](https://doi.org/10.1090/noti1105). *Notices of the American Mathematical Society*.（伪数学与金融江湖术：回测过拟合对样本外业绩的影响）
- **David H. Bailey et al.** (2015). [The Probability of Backtest Overfitting](https://doi.org/10.2139/ssrn.2326253).（回测过拟合的概率）
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.（量化投资基础）
- **Halbert White** (2000). [A Reality Check for Data Snooping](https://www.jstor.org/stable/2999444). *Econometrica*.（对数据窥探的真实性检验）
- **Jacques Joubert et al.** (2024). [Enhanced Backtesting for Practitioners](https://doi.org/10.3905/jpm.2024.1.637). *The Journal of Portfolio Management*.（面向从业者的改进回测方法）
- **Jacques Joubert et al.** (2024). [The Three Types of Backtests](https://doi.org/10.2139/ssrn.4897573).（三类回测）
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.（金融机器学习进阶）
- **Marcos Lopez de Prado et al.** (2025). [How to Use the Sharpe Ratio](https://doi.org/10.2139/ssrn.5520741).（如何使用夏普比率）
- **Narasimhan Jegadeesh and Sheridan Titman** (1993). [Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x). *The Journal of Finance*.（买入赢家与卖出输家的收益：对股票市场效率的启示）
- **Peter Reinhard Hansen** (2005). [A Test for Superior Predictive Ability](https://doi.org/10.1198/073500105000000063). *Journal of Business & Economic Statistics*.（优越预测能力检验）
- **R. David McLean and Jeffrey Pontiff** (2016). [Does Academic Research Destroy Stock Return Predictability?](https://doi.org/10.1111/jofi.12365). *Journal of Finance*.（学术研究会摧毁股票收益的可预测性吗？）
- **Sture Holm** (1979). [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733). *Scandinavian Journal of Statistics*.（一种简单的逐步拒绝多重检验程序）
- **Yoav Benjamini and Yosef Hochberg** (1995). [Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing](https://www.jstor.org/stable/2346101). *Journal of the Royal Statistical Society. Series B (Methodological)*.（控制错误发现率：一种实用且有力的多重检验方法）

[回测框架一致性审计：中文字段说明](resources/framework_parity_audit.zh-CN.md)
