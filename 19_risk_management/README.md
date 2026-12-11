<a id="chapter-19-risk-management"></a>

# 第 19 章　风险管理（Chapter 19: Risk Management）

本章开篇将风险管理放在系统设计阶段，说明为何仅靠事后报告不足以支持策略部署。部署策略之前，必须先明确限额、风险处置升级规则及治理文档，并确保这些安排可供审计，且只依赖相应时点已经可得的信息。

<a id="learning-objectives"></a>

## 学习目标

- 用风险价值（VaR）和条件风险价值（CVaR）衡量尾部风险，结合市场状态进行条件估计，并考虑流动性来解读结果。
- 用回撤深度、持续时间、恢复时间等依赖路径的指标评估路径风险。
- 将组合风险分解为市场、因子、行业、地区及宏观敞口，区分有意承担和无意引入的风险。
- 设计并解读历史、假设和反向压力测试，让收益、成本、波动率与相关性假设一起接受检验。
- 仅使用决策时已知的信息，构建波动率目标、敞口上限、单仓退出等自适应风控措施。
- 明确紧急停机开关、漂移监测及风险治理文档，使回测策略能部署为交易系统。

<a id="sections"></a>

## 章节内容

<a id="191-turning-your-backtest-winner-into-a-tradable-system"></a>

### 19.1 将回测胜出的策略变成可交易系统

本节将风险管理放在系统设计阶段，说明为何仅靠事后报告不足以支持策略部署。部署策略之前，必须先明确限额、风险处置升级规则及治理文档，并确保这些安排可供审计，且只依赖相应时点已经可得的信息。

- [`01_var_cvar`](01_var_cvar.ipynb) — 本笔记本演示如何用历史法、参数法和 Cornish–Fisher 法计算 VaR 与 CVaR，并通过回测将估计值与实际损失对照验证。这些尾部风险指标是风险预算和监管报告的基础。
- [`06_stress_testing`](06_stress_testing.ipynb) — 本笔记本演示历史危机重放、假设情景和蒙特卡洛模拟等压力测试方法。我们将历史危机作为典型市场状态的实例，用以观察策略在极端条件下的表现。

<a id="192-a-practical-risk-taxonomy-for-quant-strategies"></a>

### 19.2 量化策略的实用风险分类

列出生产中可能出问题的地方，将市场、因子、杠杆、集中度、流动性、模型和运营风险分别对应到可观测指标及控制工具，使抽象类别落实为监控和组合管理规则。

- [`04_factor_exposure`](04_factor_exposure.ipynb) — 采用回归将组合风险分解为因子成分，估计市场、规模、价值、盈利能力及投资因子的敞口，并跟踪它们如何随时间变化。
- [`06_stress_testing`](06_stress_testing.ipynb) — 演示历史危机重放、假设情景和蒙特卡洛模拟等压力测试方法。将以往危机当作极端市场状态的样本，观察策略在这种环境下如何表现。

<a id="193-measuring-the-tail-var-and-cvar"></a>

### 19.3 用 VaR 与 CVaR 衡量尾部

从一般性波动转向下行风险。VaR 给出损失门槛，却没有道出越过门槛后的损失程度，后者可由 CVaR 补充。与单一无条件数值相比，分市场状态并考虑流动性的尾部估计更符合实际。

- [`01_var_cvar`](01_var_cvar.ipynb) — 演示 VaR 与 CVaR 的历史法、参数法及 Cornish–Fisher 法，并通过回测与实际损失比较来验证估计。这些尾部风险指标是风险预算和监管报告的基础。

<a id="194-drawdowns-path-risk-and-time-to-recovery"></a>

### 19.4 回撤、路径风险与恢复时间

把视角从某一时点的损失转向投资者实际经历的过程。考察回撤深度、持续时间、恢复时间及其他路径风险指标。策略可能因亏损而失败，也可能因为亏损发生的方式令配置资金的人或运营团队无法承受。

- [`01_var_cvar`](01_var_cvar.ipynb) — 演示 VaR 与 CVaR 的历史法、参数法及 Cornish–Fisher 法，并通过回测与实际损失比较来验证估计。这些尾部风险指标是风险预算和监管报告的基础。
- [`02_exit_strategies`](02_exit_strategies.ipynb) — 探索保护利润和限制损失的退出策略。比较固定止损、移动止损、随波动率调整的退出及混合方法，分析来回触发的损耗，以及保护持仓与过早退出之间的取舍。
- [`03_position_sizing_mae_mfe`](03_position_sizing_mae_mfe.ipynb) — 演示仓位管理和用最大不利/有利变动（MAE/MFE）校准止损。实现固定比例和基于波动率的定仓，再用每笔交易期间的价格变动分析优化止损位置。
- [`10_ml4t_backtest_risk_demo`](10_ml4t_backtest_risk_demo.ipynb) — 演示 ml4t.backtest.risk 模块，即第 19 章风险管理概念在软件库中的实现，包括可用于生产的止损规则、规则组合及组合层紧急停机开关。

<a id="195-decomposing-factor-sector-and-macro-exposures"></a>

### 19.5 分解因子、行业与宏观敞口

追问组合风险来自哪里。通过因子、行业、地域及宏观分解，判断表现来自有意配置的敞口、偶然押注，还是原有投资假设从未考虑的风险。

- [`04_factor_exposure`](04_factor_exposure.ipynb) — 采用回归将组合风险分解为因子成分，估计市场、规模、价值、盈利能力及投资因子的敞口，并跟踪它们如何随时间变化。
- [`05_trade_shap_diagnostics`](05_trade_shap_diagnostics.ipynb) — 演示 ml4t.diagnostic.evaluation 中的 TradeShapAnalyzer，将 SHAP 解释与实际交易结果联系起来，以便有系统地改进。逐笔 SHAP 归因有助于回答“这笔交易为什么失败”。

<a id="196-stress-testing-and-scenario-analysis"></a>

### 19.6 压力测试与情景分析

风险衡量还须超越对历史的拟合。通过重放危机、构建假设冲击矩阵和做反向压力测试，在市场真正施压之前找出脆弱环节。

- [`06_stress_testing`](06_stress_testing.ipynb) — 演示历史危机重放、假设情景和蒙特卡洛模拟等压力测试方法。将以往危机当作极端市场状态的样本，观察策略在这种环境下如何表现。

<a id="197-adaptive-risk-controls-without-leakage"></a>

### 19.7 无信息泄漏的自适应风险控制

本节聚焦实盘操作。说明波动率目标、敞口上限、收紧换手约束和单仓退出如何随环境变化而调整，同时防止把未来信息偷偷带入回测。

- [`02_exit_strategies`](02_exit_strategies.ipynb) — 探索保护利润和限制损失的退出策略。比较固定止损、移动止损、随波动率调整的退出及混合方法，分析来回触发的损耗，以及保护持仓与过早退出之间的取舍。
- [`07_drift_detection`](07_drift_detection.ipynb) — 演示生产环境下机器学习交易系统的漂移检测。当实盘数据分布偏离训练分布，模型表现可能在没有明显告警时逐步恶化。
- [`08_ml_exit_signals`](08_ml_exit_signals.ipynb) — 演示双模型退出择时架构：入场模型寻找高收益机会，退出模型预测不利变动。
- [`09_deep_hedging`](09_deep_hedging.ipynb) — 演示深度对冲（Buehler 等，2019），训练神经网络学习对冲仓位，在计入交易成本后最小化期末损益的 CVaR。§19.7 用波动率目标、分状态限额和止损等规则构建自适应控制，这里则由网络端到端优化同一风险目标，把 §19.3 的风险测量与学习得出的控制联系起来。
- [`11_systematic_risk_sweep`](11_systematic_risk_sweep.ipynb) — 用一维扫描、二维网格搜索及经 MAE/MFE 校准的止损，有系统地优化 StopLoss、TakeProfit 和 TrailingStop 等单仓退出规则。遍历整个参数空间，将夏普比率与 Calmar 比率间的权衡画成热力图，让数据呈现较优的风控区域，避免只凭经验挑 3–5 个配置。

<a id="198-applying-kill-switches-and-risk-governance"></a>

### 19.8 实施紧急停机与风险治理

将指标和控制措施落实为组织流程。明确什么情况构成失败、如何逐级处理、何时需要重新研究，以及希望经受真实市场检验的策略为何必须配备漂移检测与书面治理规则。

- [`07_drift_detection`](07_drift_detection.ipynb) — 演示生产环境下机器学习交易系统的漂移检测。当实盘数据分布偏离训练分布，模型表现可能在没有明显告警时逐步恶化。
- [`10_ml4t_backtest_risk_demo`](10_ml4t_backtest_risk_demo.ipynb) — 演示 ml4t.backtest.risk 模块，即第 19 章风险管理概念在软件库中的实现，包括可用于生产的止损规则、规则组合及组合层紧急停机开关。

跨案例比较附加风险控制的效果，见第 20 章 [`20_strategy_synthesis/07_regime_risk`](../20_strategy_synthesis/07_regime_risk.ipynb)。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录运行
uv run python 19_risk_management/<notebook>.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "19_risk_management"
```

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [波动率：已实现波动率、隐含波动率及波动率聚集的原因（Volatility: Realized, Implied, and Why It Clusters）](https://ml4trading.io/primer/volatility-realized-implied-and-why-it-clusters/)

**进阶**

- [具有相关性的金融时间序列的自助法（Bootstrap Methods for Dependent Financial Time Series）](https://ml4trading.io/primer/bootstrap-methods-for-dependent-financial-time-series/)
- [漂移检测与触发条件设计（Drift Detection and Trigger Design）](https://ml4trading.io/primer/drift-detection-and-trigger-design/)
- [用含噪的波动率代理指标评估预测（Forecast Evaluation with Noisy Volatility Proxies）](https://ml4trading.io/primer/forecast-evaluation-with-noisy-volatility-proxies/)
- [多资产组合中的凯利准则与分数凯利（Kelly Criterion and Fractional Kelly for Multi-Asset Portfolios）](https://ml4trading.io/primer/kelly-criterion-and-fractional-kelly-for-multi-asset-portfolios/)
- [利用 OHLC 数据中的价格区间估算波动率（Range-Based Volatility Estimators from OHLC Data）](https://ml4trading.io/primer/range-based-volatility-estimators-from-ohlc-data/)
- [系统化组合的压力测试与反向压力测试（Stress Testing and Reverse Stress Testing for Systematic Portfolios）](https://ml4trading.io/primer/stress-testing-and-reverse-stress-testing-for-systematic-portfolios/)
- [结构突变诊断与距上次突变时长特征（Structural Break Diagnostics and Time-Since-Break Features）](https://ml4trading.io/primer/structural-break-diagnostics-and-time-since-break-features/)
- [有限样本下的尾部风险估计（Tail-Risk Estimation Under Finite Samples）](https://ml4trading.io/primer/tail-risk-estimation-under-finite-samples/)
- [系统化策略的 VaR、CVaR 与预期尾部损失（Value-at-Risk, CVaR, and Expected Shortfall for Systematic Strategies）](https://ml4trading.io/primer/value-at-risk-cvar-and-expected-shortfall-for-systematic-strategies/)
- [风险控制中的波动率预测机制（Volatility Forecasting Mechanics for Risk Control）](https://ml4trading.io/primer/volatility-forecasting-mechanics-for-risk-control/)
- [将 GARCH、EGARCH 和 HAR 波动率模型用作特征提取器（Volatility Models as Feature Extractors: GARCH, EGARCH, and HAR）](https://ml4trading.io/primer/volatility-models-as-feature-extractors-garch-egarch-and-har/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Aaron Brixton et al.** (2022). [A Changing Stock-Bond Correlation](https://www.aqr.com/Insights/Research/Journal-Article/A-Changing-Stock-Bond-Correlation). *AQR Alternative Thinking*.（变化中的股债相关性）
- **A. E. Whalley and P. Wilmott** (1997). [An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs](https://doi.org/10.1111/1467-9965.00034). *Mathematical Finance*.（含交易成本的期权定价最优对冲模型的渐近分析）
- **Alan Moreira and Tyler Muir** (2017). [Volatility-Managed Portfolios](https://doi.org/10.1111/jofi.12513). *The Journal of Finance*.（波动率管理组合）
- **Andrew Ang and Allan Timmermann** (2011). [Regime Changes and Financial Markets](https://doi.org/10.2139/ssrn.1919497).（市场状态转换与金融市场）
- **Andrew J. Patton** (2011). [Volatility forecast comparison using imperfect volatility proxies](https://doi.org/10.1016/j.jeconom.2010.03.034). *Journal of Econometrics*.（使用不完美的波动率代理比较波动率预测）
- **Ashwin Alankar et al.** (2023). [Fairy Tails: Lessons from 150 Years of Drawdowns](https://doi.org/10.3905/jpm.2023.1.503). *The Journal of Portfolio Management*.（尾部故事：150 年回撤史的教训）
- **{Board of Governors of the Federal Reserve System** (2011). [Supervisory Guidance on Model Risk Management - SR Letter 11-7](https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm).（模型风险管理监管指引：SR 11-7 号函）
- **Brian Hurst** (2010). Understanding Risk Parity.（理解风险平价）
- **Campbell R. Harvey et al.** (2022). [An Investor’s Guide to Crypto](https://doi.org/10.2139/ssrn.4124576).（投资者的加密资产指南）
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.（量化投资基础）
- **G. William Schwert** (1989). [Why Does Stock Market Volatility Change Over Time?](https://doi.org/10.1111/j.1540-6261.1989.tb02647.x). *The Journal of Finance*.（为什么股票市场的波动率会随时间变化？）
- **H. Buehler et al.** (2019). [Deep hedging](https://doi.org/10.1080/14697688.2019.1571683). *Quantitative Finance*.（深度对冲）
- **Hervé Zumbach and Gilles Zumbach** (2025). [A Quantitative Approach to Historical Stress Tests](https://doi.org/10.3905/jpm.2025.1.742). *The Journal of Portfolio Management*.（历史压力测试的量化方法）
- **Kent Daniel and Tobias J. Moskowitz** (2016). [Momentum crashes](https://doi.org/10.1016/j.jfineco.2015.12.002). *Journal of Financial Economics*.（动量崩盘）
- **Kevin Khang** (2022). [Toward Regime-Aware Risk Forecasts](https://doi.org/10.3905/jpm.2022.48.5.049). *The Journal of Portfolio Management*.（迈向考虑市场状态的风险预测）
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.（金融机器学习进阶）
- **Michele Leonardo Bianchi et al.** (2023). [Fat and Heavy Tails in Asset Management](https://doi.org/10.3905/jpm.2023.1.501). *The Journal of Portfolio Management*.（资产管理中的肥尾与重尾）
- **Peter Reinhard Hansen and Asger Lunde** (2006). [Consistent ranking of volatility models](https://doi.org/10.1016/j.jeconom.2005.01.005). *Journal of Econometrics*.（波动率模型的一致性排序）
- **R. Cont** (2001). [Empirical properties of asset returns: stylized facts and statistical issues](https://doi.org/10.1080/713665670). *Quantitative Finance*.（资产收益的实证性质：典型事实与统计问题）
- **R. Douglas Martin et al.** (2024). [Minimum Downside Risk Portfolios](https://doi.org/10.3905/jpm.2024.1.642). *The Journal of Portfolio Management*.（最小下行风险组合）
- **R. Tyrrell Rockafellar and Stanislav Uryasev** (2000). [Optimization of conditional value-at-risk](https://doi.org/10.21314/JOR.2000.038). *The Journal of Risk*.（条件风险价值优化）
- **Samir Varma** (2025). [The False Promise of Drawdown Rules: New Evidence and a Better Framework](https://doi.org/10.3905/jpm.2025.1.765). *The Journal of Portfolio Management*.（回撤规则的虚幻承诺：新证据与更好的框架）
- **Sid Browne et al.** (2023). [Timing and Sizing Skills of Systematic Strategies across Time and Economic Regimes](https://doi.org/10.3905/jpm.2023.1.505). *The Journal of Portfolio Management*.（跨时期、跨经济状态的系统化策略择时与定仓能力）
- **Tim Bollerslev** (1986). [Generalized autoregressive conditional heteroskedasticity](https://doi.org/10.1016/0304-4076(86)90063-1). *Journal of Econometrics*.（广义自回归条件异方差）
- **Yizhan Shu and John M. Mulvey** (2025). [Dynamic Factor Allocation Leveraging Regime-Switching Signals](https://doi.org/10.3905/jpm.2024.1.649). *The Journal of Portfolio Management*.（利用状态转换信号进行动态因子配置）
