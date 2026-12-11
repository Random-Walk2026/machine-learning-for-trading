<a id="chapter-8-financial-feature-engineering"></a>

# 第 8 章　金融特征工程

本章介绍如何按明确的步骤把交易故事转成特征规格。先对齐期限，再说明假定的经济驱动因素，并区分各变量的作用。通过这三道筛选，设计特征就成为提出可检验假设的过程，而非收集指标。然后选择参照系、表示方法与聚合方式，区分哪些选择确实改变特征的含义，哪些只是为了平滑噪声。

<a id="learning-objectives"></a>

## 学习目标

* 通过对齐期限、提出驱动因素假设并区分变量作用，把交易假设写成有记录的特征规格。
* 按经济假设和交易执行期限，选择特征的参照系、表示与聚合方法，分清哪些选择会改变假设，哪些只是控制噪声。
* 区分信号特征与状态变量，并判断何时应单独考察各自的边际作用，何时应构建交互项，何时应用作条件变量。
* 为价格衍生、结构与跨品种、环境背景等数据家族设计有代表性的特征规格，明确时间假设和可能失效的情形。
* 通过门控、缩放和条件化变体将信号与状态变量结合，并评估交互作用是否提供增量信息。
* 对变化缓慢、可能修订的数据遵循历史时点纪律，处理报告滞后、事件时点，以及与数据发布版本相对应的可用性规则。
* 通过一次只调整一个设计要素、同一家族内去重，以及考虑多重检验的初筛，控制特征搜索的自由度。

<a id="sections"></a>

## 各节内容

<a id="81-capturing-and-configuring-the-economic-drivers"></a>

### 8.1 识别经济驱动因素并将其落实到特征设置

将交易故事变成明确的特征规格，需要依次回答三个问题：期限是否对齐，假定由什么经济因素驱动，各变量分别起什么作用。这样设计特征，就是在明确提出假设。对参照系、表示与聚合方式的选择，也应区分哪些改变了特征所描述的经济含义，哪些只是在平滑噪声。

<a id="82-price-derived-features"></a>

### 8.2 由价格数据衍生的特征

本节使用最基本的市场数据构建可复用的特征家族，包括趋势、反转、波动率、流动性和微观结构。除介绍常见信号外，还说明各家族隐含的经济判断、适用期限，以及忽略成本、延迟或市场状态转换时会出现哪些可以辨认的失效模式。

- [`01_price_volume_features`](01_price_volume_features.ipynb) — 用单一资产的历史价格和成交量构建主要特征家族。这些特征是众多量化策略的基础，适用于各种可交易工具。
- [`02_microstructure_features`](02_microstructure_features.ipynb) — 微观结构特征捕捉日度 OHLCV 数据看不到的市场动态，可作为流动性、信息流和执行质量的代理指标。

<a id="83-structural-and-cross-instrument-features"></a>

### 8.3 结构特征与跨品种特征

将视野从单条序列的变换扩展到只有比较合约、资产和衍生品市场才会显现的信息。持有收益（carry）、相对价值、领先滞后关系、期权隐含特征，都从经济上有意义的角度拓展了特征范围。如何对齐到期日、如何定义可比标的组，以及采用何种期权曲面处理规则，会直接改变要检验的假设。

- [`03_structural_cross_instrument_features`](03_structural_cross_instrument_features.ipynb) — 展示依赖单一资产价格序列之外的数据的特征，包括期限结构、跨品种关系和衍生品价格隐含的量。这些特征反映的信息，从任一条独立价格历史中都看不到。

<a id="84-contextual-and-slow-moving-features"></a>

### 8.4 环境背景与变化缓慢的特征

基本面、日历与宏观经济变量通常作为状态变量进入机器学习系统，为变化较快的信号提供条件。本节最重要的实务约束是历史时点正确性。变化慢的数据有时比高频更新的数据更容易误导研究，因为报告滞后、事后修订和重复填充的数值都可以造成虚假证据。

- [`04_fundamentals_macro_calendar`](04_fundamentals_macro_calendar.ipynb) — 构建用于调节较快信号的慢变特征，包括 SEC XBRL 基本面（通过 ASOF 连接按历史时点对齐的价值与质量因子）、FRED 宏观指标（处理发布滞后的收益率曲线、VIX 状态和信用利差），以及日历编码（周期性的正弦和余弦、距事件发生的时间）。

<a id="85-cross-cutting-feature-types-and-the-limits-of-direct-aggregation"></a>

### 8.5 跨类别特征与直接聚合的局限

本节界定本章方法的适用范围。哪些情况下，采用固定规则的滚动变换就足够？当潜在状态、条件动态、周期强度或路径形态等隐藏结构决定结果时，又为何需要拟合模型和学习表示？这些问题为第 9 章的内容作铺垫。

<a id="86-combining-features-and-controlling-search"></a>

### 8.6 组合特征与控制搜索

除了明确特征设计的步骤，本章还解释如何管理组合特征的搜索。实际改进往往来自信号与状态的交互作用，但交互项会迅速增加搜索自由度。要维持结论的可信度，就要有纪律地采用门控、缩放及条件化变体，清除重复特征，并坚持一次只调整一个设计要素。

- [`05_feature_selection`](05_feature_selection.ipynb) — 不同的回看期、变换和交互形式会让特征工程流水线产生大量候选。本笔记本演示如何通过系统筛选与去重，留下规模可控、适合投入生产的一组特征。
- [`06_robustness_sensitivity`](06_robustness_sensitivity.ipynb) — 稳健的信号应能在合理的参数变动、市场状态变化以及不同实现选择下保持表现。通过参数遍历、按市场状态进行条件分析，以及信号与状态交互，学习怎样检验稳健性。
- [`07_event_studies`](07_event_studies.ipynb) — 事件研究测量特定事件前后的异常收益，例如信号触发、宏观数据发布和财报公布，从而评估这些事件的预测力。这是验证交易信号的一种重要方法。
- [`case_study_feature_summary`](case_study_feature_summary.ipynb) — 跨案例盘点特征：统计每个案例的特征数，用热力图显示各家族的使用范围（动量、波动率和收益率普遍使用；期货与外汇使用持有收益；期权案例使用期权隐含特征），再把注册表中每个案例最好的 IC 与标的池规模信息结合，展示广度与 IC 的关系。主动管理基本定律为 IR ≈ IC × √BR。

<a id="running-the-notebooks"></a>

## 运行笔记本

```bash
# 从仓库根目录运行
uv run python 08_financial_features/<notebook>.py

# 测试模式：通过 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "08_financial_features"
```

> 内存：`03_structural_cross_instrument_features` 扫描 AlgoSeek 标普 500 期权曲面时，常驻内存（RSS）峰值约为 7.4 GB。运行第 8.3 节时建议系统内存 ≥8 GB。

<!-- primers start -->
<a id="background-primers"></a>

## 基础知识读本

本章方法的零基础介绍见 [ml4trading.io/primer](https://ml4trading.io/primer/)。每篇读本均可独立阅读，注册账户即可免费阅读全文。

**基础读本**

- [因果、混杂与好信号为什么也可能误导](https://ml4trading.io/primer/causality-confounding-and-why-good-signals-can-be-misleading/)
- [动量与均值回归](https://ml4trading.io/primer/momentum-and-mean-reversion/)
- [按历史时点取数与决策时点的正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)
- [简单收益率与对数收益率](https://ml4trading.io/primer/simple-returns-vs-log-returns/)
- [信息系数](https://ml4trading.io/primer/the-information-coefficient/)
- [波动率：已实现波动率、隐含波动率及其聚集现象](https://ml4trading.io/primer/volatility-realized-implied-and-why-it-clusters/)

**进阶读本**

- [期货与永续合约的持有收益、基差与展期收益](https://ml4trading.io/primer/carry-basis-and-roll-yield-across-futures-and-perpetuals/)
- [金融机器学习中防止信息泄漏的类别变量编码](https://ml4trading.io/primer/leakage-safe-categorical-encoding-for-financial-ml/)
- [微观结构噪声与买卖价跳动](https://ml4trading.io/primer/microstructure-noise-and-bid-ask-bounce/)
- [按历史时点构建特征与数据版本](https://ml4trading.io/primer/point-in-time-feature-construction-and-data-vintages/)
- [利用开高低收（OHLC）数据构建基于价格区间的波动率估计量](https://ml4trading.io/primer/range-based-volatility-estimators-from-ohlc-data/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Albert S. Kyle** (1985). [《连续竞价与内幕交易》（Continuous Auctions and Insider Trading）](https://doi.org/10.2307/1913210). *Econometrica*.
- **Andrew Ang and Allan Timmermann** (2011). [《市场状态转换与金融市场》（Regime Changes and Financial Markets）](https://doi.org/10.2139/ssrn.1919497).
- **Ari Levine and Lasse Heje Pedersen** (2016). [《哪种趋势才是你的朋友？》（Which Trend Is Your Friend?）](https://doi.org/10.2469/faj.v72.n3.3). *Financial Analysts Journal*.
- **Brian Hurst et al.** 《趋势跟随投资的百年证据》（A Century of Evidence on Trend-Following Investing）.
- **Campbell R. Harvey et al.** (2016). [《……以及预期收益率的横截面》（...and the Cross-Section of Expected Returns）](https://doi.org/10.1093/rfs/hhv059). *Review of Financial Studies*.
- **Clifford S. Asness et al.** (2013). [《无处不在的价值与动量》（Value and Momentum Everywhere）](https://www.jstor.org/stable/42002613). *The Journal of Finance*.
- **David Easley et al.** (2021). [《机器时代的市场微观结构》（Microstructure in the Machine Age）](https://doi.org/10.1093/rfs/hhaa078). *The Review of Financial Studies*.
- **Dennis Yang and Qiang Zhang** (2000). [《基于最高价、最低价、开盘价和收盘价的不依赖漂移项的波动率估计》（Drift‐Independent Volatility Estimation Based on High, Low, Open, and Close Prices）](https://doi.org/10.1086/209650). *The Journal of Business*.
- **Eugene F. Fama and Kenneth R. French** (1992). [《股票预期收益率的横截面》（The Cross-Section of Expected Stock Returns）](https://doi.org/10.1111/j.1540-6261.1992.tb04398.x). *The Journal of Finance*.
- **Giuseppe A. Paleologo** (2025). 《量化投资要素》（The Elements of Quantitative Investing）. *John Wiley & Sons*.
- **Joseph D. Piotroski** (2000). [《价值投资：利用历史财务报表信息区分赢家与输家》（Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers）](https://doi.org/10.2307/2672906). *Journal of Accounting Research*.
- **Marcos Lopez de Prado** (2018). 《金融机器学习进阶》（Advances in Financial Machine Learning）. *John Wiley & Sons*.
- **Mark B. Garman and Michael J. Klass** (1980). [《论根据历史数据估计证券价格波动率》（On the Estimation of Security Price Volatilities from Historical Data）](https://www.jstor.org/stable/2352358). *The Journal of Business*.
- **Michael Parkinson** (1980). [《估计收益率方差的极值方法》（The Extreme Value Method for Estimating the Variance of the Rate of Return）](https://doi.org/10.1086/296071). *The Journal of Business*.
- **Narasimhan Jegadeesh and Sheridan Titman** (1993). [《买入赢家、卖出输家的收益：对股票市场效率的启示》（Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency）](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x). *The Journal of Finance*.
- **Peter Carr and Liuren Wu** (2009). [《方差风险溢价》（Variance Risk Premiums）](https://doi.org/10.1093/rfs/hhn038). *The Review of Financial Studies*.
- **Rama Cont et al.** (2014). [《订单簿事件对价格的影响》（The Price Impact of Order Book Events）](https://doi.org/10.1093/jjfinec/nbt003). *Journal of Financial Econometrics*.
- **Robert Novy-Marx** (2015). [《从根本上说，动量源于基本面动量》（Fundamentally, Momentum is Fundamental Momentum）](https://doi.org/10.3386/w20984).
- **Yakov Amihud** (2002). [《非流动性与股票收益率：横截面效应和时间序列效应》（Illiquidity and stock returns: cross-section and time-series effects）](https://doi.org/10.1016/S1386-4181(01)00024-6). *Journal of Financial Markets*.
- **Zura Kakushadze et al.** (2015). [《101 个公式化 Alpha 因子》（101 Formulaic Alphas）](https://doi.org/10.2139/ssrn.2701346).
