<a id="chapter-20-strategy-synthesis"></a>

# 第 20 章　策略综合分析（Chapter 20: Strategy Synthesis）

九个案例走完相同的标准化流程：数据、特征、标签、模型、预测、组合、成本和风险控制。根据最终的横截面结果，分析机器学习预测如何转化为交易策略。比较的单位是每个案例从信号到冻结留出集的全过程，不是跨案例的夏普比率排行榜。本章重在诊断：哪些环节放大或削弱了信号、不同交易设定受哪一类约束，以及下一轮研究最值得投入在哪里。

<a id="learning-objectives"></a>

## 学习目标

1. 将特征筛选记录作为后续策略研究的入口，并辨认哪些场合下特征层面过关有助于预判策略存续，哪些场合下没有这种关系。
2. 分别评估信号质量、信号向组合的转化、扣除成本后能否存续及跨时期稳定性。
3. 比较模型族走完整套流程后的表现，识别多个配置结果落在彼此测量误差范围内的情形。
4. 区分预测质量漂移、组合转化漂移和结构突变三种机制，据此诊断验证集与留出集的差异。
5. 在符合交易工具特点的成本模型、容量限制和多重检验校正等现实条件下评估策略。
6. 在第 6 章的迭代流程中确定下一轮重点，如重设标签、模型集成、特征工程或资产配置研究。
7. 使用面向实务的流程，从数据和诊断出发，经过信号生成和策略构建，最后在冻结留出集上验证。

<a id="chapter-sections"></a>

## 章节内容

| # | 标题 | 核心思路 |
|-------|-------------------------------------------------------------|-------------------------------------------------------------------------------------------------|
| 20.1 | 九个案例的全流程 | 各案例从信号到组合再到留出集的轨迹；适当时将排名第一附近的配置作为一组解读。 |
| 20.2 | 各案例的设置与特征评估 | 在控制错误发现率（FDR）下筛选特征；特征存续只能做初筛，不能据此预测策略是否存续。 |
| 20.3 | 信号质量与预测不确定性 | 同时考察 IC 及稳定性指标（ICIR、IC 为正的验证折比例、对检查点的敏感度），并讨论标签工程。 |
| 20.4 | 从信号到策略 | 对照主动管理基本定律，考察决策频率、投资广度与胜率，以及模型族的排名如何沿流程变化。 |
| 20.5 | 各案例的投资组合配置 | 横向比较配置方法：信号覆盖广时 HRP 胜出，弱信号下不同方法之间的差距扩大。 |
| 20.6 | 交易的现实条件：成本、容量与执行 | 逐案例比较成本假设与盈亏平衡点；追踪标普 500 期权持有到期（HTM）的逐层变化；解释按名义本金基点数计费为何不适用于期权。 |
| 20.7 | 风险控制与跨市场状态的稳定性 | 区分预测、组合转化及市场状态三种衰减机制；风险控制的效果因策略而异。 |
| 20.8 | 因果可信度与混杂偏差 | 将 DML 估计用作脆弱性指标，并考察发表标准对应的门槛与配套反驳检验。 |
| 20.9 | 局限性与实务工作流程 | 盘点约束，识别集成机会，排列工作步骤，并为各案例列出后续研究方向。 |

<a id="notebooks"></a>

## Notebook

| Notebook | 作用 |
|-----------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb) | 汇总各案例的登记库，在 `output/` 中生成全章共用的 Parquet 文件。 |
| [`02_feature_evaluation`](02_feature_evaluation.ipynb) | 构建跨案例的特征筛选漏斗（表 20.3），绘制比较特征存续与策略存续的图。 |
| [`03_signal_quality`](03_signal_quality.ipynb) | 按案例列出各模型族的平均 IC（表 20.4），绘制 IC 与夏普比率的散点图（图 20.2）。 |
| [`04_signal_to_strategy`](04_signal_to_strategy.ipynb) | 列出各模型族在流程各阶段的表现（表 20.5），用主动管理基本定律进行诊断（图 20.3），并比较选取前 K 名时不同 K 值下的结果（图 20.4）。 |
| [`05_portfolio_allocation`](05_portfolio_allocation.ipynb) | 列出表现最好的配置方法（表 20.6）及最好与最差方法之间的差距（表 20.7），考察配置方法与信号的相互作用。 |
| [`06_cost_survival`](06_cost_survival.ipynb) | 编制盈亏平衡评分表（表 20.8），绘制成本瀑布图（图 20.5），解读持有到期（HTM）策略在各阶段的变化。 |
| [`07_regime_risk`](07_regime_risk.ipynb) | 考察从验证期到留出期的表现衰减（图 20.6）及附加风险控制措施的影响（图 20.7）。 |
| [`08_recommendations`](08_recommendations.ipynb) | 汇总整套流程的证据（表 20.11），逐案例列出下一步工作，并说明集成策略。 |

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录按依赖顺序运行
uv run python 20_strategy_synthesis/01_aggregate_synthesis.py
uv run python 20_strategy_synthesis/02_feature_evaluation.py
# ……依次运行到 08_recommendations.py

# 无图形界面运行（不需要显示器）
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 20_strategy_synthesis/03_signal_quality.py

# 测试模式：使用 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "20_strategy_synthesis"
```

<a id="dependencies"></a>

## 依赖关系

上游依赖：`case_studies/` 下每个案例的 `run_log/registry.db` 都必须包含针对主要标签的训练、预测和回测记录。§20.8 还需要针对该标签的 `causal_runs` 记录。下列 Notebook 读取的留出集记录由各案例自己的 `NN_holdout_predictions` 和 `NN_holdout_backtest` 配对写入。第 20 章只读取这些结果。

下游依赖：无。第 20 章是整套流程的综合分析终点。

<!-- primers start -->
<a id="background-primers"></a>

## 预备知识

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础讲解本章用到的方法。每篇文章都可以独立阅读，注册账户即可免费阅读全文。

**基础**

- [多重检验与研究者的陷阱（Multiple Testing and the Researcher’s Trap）](https://ml4trading.io/primer/multiple-testing-and-the-researchers-trap/)
- [夏普比率：定义、年化与估计噪声（Sharpe Ratio: Definition, Annualization, and Estimation Noise）](https://ml4trading.io/primer/sharpe-ratio-definition-annualization-and-estimation-noise/)
- [信息系数（The Information Coefficient）](https://ml4trading.io/primer/the-information-coefficient/)

**进阶**

- [从信息系数到信息比率（From Information Coefficient to Information Ratio）](https://ml4trading.io/primer/from-information-coefficient-to-information-ratio/)
- [留出集上的表现衰减与失效模式诊断（Holdout Decay and Failure-Mode Diagnosis）](https://ml4trading.io/primer/holdout-decay-and-failure-mode-diagnosis/)
- [执行缺口与交易成本分析（Implementation Shortfall and Transaction Cost Analysis）](https://ml4trading.io/primer/implementation-shortfall-and-transaction-cost-analysis/)
- [与交易工具相适配的成本模型（Instrument-Appropriate Transaction Cost Models）](https://ml4trading.io/primer/instrument-appropriate-transaction-cost-models/)
- [损失函数、误差指标及其掩盖的信息（Loss Functions, Error Metrics, and What They Hide）](https://ml4trading.io/primer/loss-functions-error-metrics-and-what-they-hide/)
- [因子研究中的多重检验：搜索对发现结果的影响（Multiple Testing in Factor Research: The Search Tax on Discovery）](https://ml4trading.io/primer/multiple-testing-in-factor-research-the-search-tax-on-discovery/)
- [组合构建：从预测走向持仓（Portfolio Construction as the Translation Layer）](https://ml4trading.io/primer/portfolio-construction-as-the-translation-layer/)
- [解读信息系数：稳定性、ICIR 与期限衰减（Reading the Information Coefficient: Stability, ICIR, and Horizon Decay）](https://ml4trading.io/primer/reading-the-information-coefficient-stability-icir-and-horizon-decay/)
- [策略集合的 White 真实性检验与 SPA 自助法推断（White's Reality Check and SPA Bootstrap Inference for Strategy Families）](https://ml4trading.io/primer/whites-reality-check-and-spa-bootstrap-inference-for-strategy-families/)

**高级**

- [平方根市场冲击与基于参与率的成本模型（Square-Root Market Impact and Participation-Based Cost Models）](https://ml4trading.io/primer/square-root-market-impact-and-participation-based-cost-models/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Avramov, Cheng, and Metzker** (2020). [Machine Learning vs. Economic Restrictions](https://doi.org/10.2139/ssrn.3450322).（机器学习与经济约束）
- **Bailey and López de Prado** (2014). [The Deflated Sharpe Ratio](https://doi.org/10.2139/ssrn.2460551).（折减夏普比率）
- **Bryan T. Kelly and Dacheng Xiu** (2023). [Financial Machine Learning](https://doi.org/10.2139/ssrn.4501707).（金融机器学习）
- **Campbell R. Harvey and Yan Liu** (2019). [A Census of the Factor Zoo](https://doi.org/10.2139/ssrn.3341728).（因子动物园普查）
- **Chernozhukov et al.** (2018). [Double/Debiased Machine Learning for Treatment and Structural Parameters](https://doi.org/10.1111/ectj.12097).（处理效应与结构参数的双重／去偏机器学习）
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).（折减夏普比率：校正选择偏差、回测过拟合与非正态性）
- **Doron Avramov et al.** (2021). [Machine Learning vs. Economic Restrictions: Evidence from Stock Return Predictability](https://doi.org/10.2139/ssrn.3450322).（机器学习与经济约束：来自股票收益可预测性的证据）
- **Frazzini, Israel, and Moskowitz** (2018). [Trading Costs](https://doi.org/10.2139/ssrn.3229719).（交易成本）
- **Grinold and Kahn** (2000). *Active Portfolio Management*. Second edition.（主动投资组合管理（第二版））
- **Gu, Kelly, and Xiu** (2020). [Empirical Asset Pricing via Machine Learning](https://doi.org/10.1093/rfs/hhaa009).（基于机器学习的实证资产定价）
- **Harvey, Liu, and Zhu** (2016). [...and the Cross-Section of Expected Returns](https://doi.org/10.1093/rfs/hhv059).（……与预期收益的横截面）
- **Joachim Freyberger et al.** (2020). [Dissecting Characteristics Nonparametrically](https://doi.org/10.1093/rfs/hhz123). *The Review of Financial Studies*.（以非参数方法剖析公司特征）
- **López de Prado** (2016). [Building Diversified Portfolios that Outperform Out-of-Sample](https://doi.org/10.3905/jpm.2016.42.4.059).（构建在样本外取得优异表现的分散化组合）
- **McLean and Pontiff** (2016). [Does Academic Research Destroy Stock Return Predictability?](https://doi.org/10.1111/jofi.12365).（学术研究会摧毁股票收益的可预测性吗？）
- **Novy-Marx and Velikov** (2016). [A Taxonomy of Anomalies and Their Trading Costs](https://doi.org/10.1093/rfs/hhv063).（异象及其交易成本的分类）
- **O'Donovan and Yu** (2025). *Transaction Costs and Cost Mitigation in Option Investment Strategies*.（期权投资策略的交易成本与成本缓解）
- **Richard C.. Grinold and Ronald N.. Kahn** (2000). Active portfolio management: A quantitative approach for providing superior returns and controlling risk. *McGraw-Hill*.（主动投资组合管理：争取超额收益与控制风险的量化方法）
