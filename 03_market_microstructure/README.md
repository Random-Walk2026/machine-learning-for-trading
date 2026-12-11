<a id="chapter-3-market-microstructure"></a>

# 第 3 章　市场微观结构

市场数据并非一串可以脱离交易机制解读的价格。本章说明买卖价差、挂单深度、流动性的恢复能力、订单类型和日内交易状态，如何共同影响成交质量以及交易和报价记录的含义。对于构建交易系统的读者，这意味着要把“价格数据”当作带有交易摩擦、参与者激励和时点效应的经济对象来研究。

<a id="learning-objectives"></a>

## 学习目标

* 解释流动性、订单类型、市场设计和日内交易状态如何塑造可观测的市场数据与执行质量。
* 区分 L1、L2、L3、TAQ 和包含额外字段的 K 线数据等主要行情产品，并为具体的研究或交易目标选择合适的数据。
* 解析交易所的逐条消息，重建单一交易场所的限价订单簿，并在过程中维护订单生命周期与数量核算必须满足的约束。
* 解读订单簿的关键指标和实证微观结构规律，同时认识到只观察单一场所公开挂单的局限。
* 构建并比较按时间、交易活动与信息采样的 K 线，判断何时需要辨别主动交易方向，并按 Lee–Ready 方法对齐成交与报价。
* 检查日内数据质量与交易时段划分，防止消息顺序、时间戳和交易日历错误污染后续分析。

<a id="sections"></a>

## 各节内容

<a id="31-how-microstructure-impacts-price-formation"></a>

### 3.1 微观结构如何影响价格形成

本节解释为什么不能把市场数据当成一串不受交易机制影响的价格。买卖价差、挂单深度、流动性恢复能力、订单类型和日内交易状态，既会改变成交质量，也会改变同一笔成交或报价的解读方式。构建交易系统时，需要把“价格数据”放到交易摩擦、参与者激励和时点效应中理解。

<a id="32-the-anatomy-of-modern-market-data-feeds"></a>

### 3.2 现代行情数据源的构成

本节梳理从最优买卖报价到完整逐笔委托消息的行情层次，说明数据选择本身就是策略选择。读者将了解 L1、L2、L3、TAQ、专有行情和供应商加工产品各自能揭示什么、又有哪些盲区，以及时间戳定义、延迟和市场碎片化为何会影响研究有效性和实盘可行性。

<a id="33-from-raw-messages-to-the-limit-order-book"></a>

### 3.3 从原始消息到限价订单簿

本节从交易所原始消息出发，依次解析、标准化并回放消息，验证和分析由此重建的单一交易场所订单簿。这一流程将消息流与订单簿状态联系起来，展示如何在状态更新时维持订单簿的不变量，并说明根据消息重建可见流动性能揭示什么、又有哪些局限。本节还将订单簿重建与具体的实证规律和实际研究产出联系起来，为本章提供实证依据。

- [`01_itch_parser`](01_itch_parser.ipynb) — 演示如何解析纳斯达克 TotalView-ITCH 二进制协议。理解 MBO（逐订单消息）数据，是根据市场微观结构构建机器学习特征的基础。（_运行约 22 分钟，约需 8 GB 内存_）
- [`02_itch_lob_reconstruction`](02_itch_lob_reconstruction.ipynb) — 使用 itch_messages 数据，从 ITCH 消息重建限价订单簿（LOB）。
- [`03_itch_lob_analysis`](03_itch_lob_analysis.ipynb) — 分析重建后的订单簿数据，展示有实证依据且具有预测能力的规律。这些规律为第 7 章的特征工程和第 19 章的执行成本建模提供依据。（_约需 13 GB 内存_）
- [`04_itch_order_lifecycle_analysis`](04_itch_order_lifecycle_analysis.ipynb) — 利用纳斯达克 ITCH 数据分析限价订单的完整生命周期，考察撤单率、订单随时间变化的特征，以及高频做市在现代市场中的作用。使用 message_type 与 nasdaq_itch 数据。（_约需 33 GB 内存_）
- [`05_itch_trading_activity`](05_itch_trading_activity.ipynb) — 用 TotalView-ITCH 数据概览纳斯达克交易活动，考察消息构成及成交量在不同证券之间的集中程度。（_约需 31 GB 内存_）
- [`06_itch_intraday_patterns`](06_itch_intraday_patterns.ipynb) — 以纳斯达克 ITCH 数据分析日内成交量，展示已有大量文献记录的 U 形规律。波动率方面的规律，包括价差动态和买卖价跳动，见 07_itch_stylized_facts.py。
- [`07_itch_stylized_facts`](07_itch_stylized_facts.ipynb) — 展示基本的微观结构规律，包括订单到达与撤单动态、买卖价跳动现象，以及不同股票之间的流动性差异。使用 add_cancel_for_ticker 数据。
- [`08_databento_lob_reconstruction`](08_databento_lob_reconstruction.ipynb) — 三部分系列的第 1 部分。系列依次讲解订单簿重建、订单流分析和 K 线采样校准。本笔记本使用 mbo_data 数据。
- [`09_databento_mbo_analysis`](09_databento_mbo_analysis.ipynb) — 三部分系列的第 2 部分。系列依次讲解订单簿重建、订单流分析和 K 线采样校准。本笔记本使用 databento_day 和 mbo_data 数据。
- [`10_iex_lob_reconstruction`](10_iex_lob_reconstruction.ipynb) — 使用 IEX 的免费历史行情演示订单簿重建，为前面采用纳斯达克 ITCH 的示例提供读者可自行运行的替代方案。使用 iex_hist 数据。
- [`11_algoseek_taq_eda`](11_algoseek_taq_eda.ipynb) — 2020 年 3 月 16 日，标普 500 指数下跌 12%，创 1987 年以来最大单日跌幅。开盘时指数下跌 7% 后触发熔断，交易暂停 15 分钟。（_约需 22 GB 内存_）
- [`12_algoseek_taq_lob_reconstruction`](12_algoseek_taq_lob_reconstruction.ipynb) — 每笔成交都有买方和卖方，其中一方主动跨越买卖价差以立即成交。（_约需 22 GB 内存_）
- [`13_algoseek_minute_bars_eda`](13_algoseek_minute_bars_eda.ipynb) — 全面考察 AlgoSeek 的 TAQ 分钟 K 线数据集。与简单的 OHLCV 数据相比，TAQ K 线包含 61 个预先计算的字段，用于描述每个交易分钟的微观结构，包括报价动态、成交执行、主动方行为和流动性状况。

<a id="34-the-art-of-sampling-from-ticks-to-bars"></a>

### 3.4 采样的选择：从逐笔记录到 K 线

构建 K 线的实质是设计测量方法。本节比较按时间、成交笔数、成交量、成交金额和信息量生成的 K 线，解释成交方向分类及 Lee–Ready 方法，并为选择简单的交易活动采样还是要求更高的不平衡采样提供依据。这直接关系到机器学习，因为采样规则会改变训练数据的统计性质。

- [`14_itch_bar_sampling`](14_itch_bar_sampling.ipynb) — 传统 OHLCV K 线以固定时间间隔采样，但市场不会以恒定速度产生新信息。
- [`15_itch_lee_ready`](15_itch_lee_ready.ipynb) — 以 DataBento 的真实主动方标签为基准，验证本书对 Lee–Ready 方法的实现。使用 databento_mbo 和 mbo_data 数据。
- [`16_itch_information_bars`](16_itch_information_bars.ipynb) — 本笔记本分为两个部分，使用 mbo_data 与 trades 数据。
- [`17_databento_bar_sampling`](17_databento_bar_sampling.ipynb) — 三部分系列的第 3 部分。顺序为重建订单簿、分析订单流、校准 K 线采样。本笔记本使用 mbo_data 与 multiday_trades 数据。

<a id="35-detecting-price-jumps-in-intraday-returns"></a>

### 3.5 检测日内收益率的价格跳跃

本节用双幂变差和 Lee–Mykland（2008）检验，将日内收益分解为连续变化和跳跃两部分。去掉跳跃后，已实现方差、厚尾收益和标签分布的形态都会变化。得到的跳跃特征会用于第 7 章的标签条件化，以及第 8 章的波动率状态特征。

- [`18_algoseek_jump_detection`](18_algoseek_jump_detection.ipynb) — 用 AlgoSeek 分钟 K 线将每日已实现方差拆分为连续成分（双幂变差）和跳跃成分。用经过多重检验校正的临界值执行 Lee–Mykland 非参数检验，定位各次跳跃的时间。对照简单的 |z|>4 规则：该规则只用一个全日波动率，忽略波动的日内形态，因而会漏掉大部分跳跃。最后输出按标的、按交易日组织的跳跃特征面板。

<a id="36-microstructure-data-quality-and-sessionization"></a>

### 3.6 微观结构数据的质量与交易时段划分

本节关注会在不知不觉中破坏日内研究的问题，包括消息顺序错误、时间戳混淆、陈旧报价、不合法的订单簿状态变化、错误的交易标记和交易时段边界。把数据质量落到必须维持的约束与可审计记录上，读者就能有针对性地检验微观结构数据。

<a id="running-the-notebooks"></a>

## 运行笔记本

```bash
# 从仓库根目录运行
uv run python 03_market_microstructure/<notebook>.py

# 测试模式：通过 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "03_market_microstructure"
```

<a id="memory-requirements"></a>

### 内存要求

ITCH 与 AlgoSeek-TAQ 笔记本会把多个交易日、多个标的的消息和逐笔数据分区实际载入内存。建议完整运行本章时至少准备 32 GB 系统内存，64 GB 更理想。如果相邻两次运行间不释放内存，下列五个高内存笔记本的累计用量会超过 100 GB。以下是在 64 GB 工作站上观测到的峰值常驻内存：

- `04_itch_order_lifecycle_analysis` — 峰值约 33 GB
- `05_itch_trading_activity` — 峰值约 31 GB
- `11_algoseek_taq_eda` — 峰值约 22 GB
- `12_algoseek_taq_lob_reconstruction` — 峰值约 22 GB
- `03_itch_lob_analysis` — 峰值约 13 GB

其余带编号的笔记本用 8 GB 内存即可顺利运行。工作站内存不足 32 GB 时，每次只运行一个高内存笔记本，并关闭其他占用大量资源的进程。两次运行之间重启内核，让 Polars 释放各线程的内存分配区。

<a id="runtime-requirements"></a>

### 运行时间要求

大多数笔记本不到一分钟即可完成。唯一耗时较长的是解析原始 ITCH 消息的笔记本：

- `01_itch_parser` — 实际耗时约 22 分钟，常驻内存峰值约 8 GB（一次扫描一个交易日的 423 百万条消息）。

<!-- primers start -->
<a id="background-primers"></a>

## 基础知识读本

本章方法的零基础介绍见 [ml4trading.io/primer](https://ml4trading.io/primer/)。每篇读本均可独立阅读，注册账户即可免费阅读全文。

**进阶读本**

- [限价订单簿的运作机制与排队优先级](https://ml4trading.io/primer/limit-order-book-mechanics-and-queue-priority/)
- [微观结构噪声与买卖价跳动](https://ml4trading.io/primer/microstructure-noise-and-bid-ask-bounce/)
- [成交方向判定与 Lee–Ready 算法](https://ml4trading.io/primer/trade-signing-and-the-lee-ready-algorithm/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Albert S. Kyle** (1985). [《连续竞价与内幕交易》（Continuous Auctions and Insider Trading）](https://doi.org/10.2307/1913210). *Econometrica*.
- **Ananth Madhavan** (2002). [《市场微观结构：从业者指南》（Market Microstructure: A Practitioner's Guide）](https://www.jstor.org/stable/4480415). *Financial Analysts Journal*.
- **Ananth Madhavan et al.** (1997). [《证券价格为何变化？纽约证券交易所股票的逐笔成交分析》（Why Do Security Prices Change? A Transaction-Level Analysis of NYSE Stocks）](https://www.jstor.org/stable/2962338). *The Review of Financial Studies*.
- **Andy Novocin and Bruce Weber** (2022). [《新兴技术与交易所交易平台的转型》（Emerging Technologies and the Transformation of Exchange Trading Platforms）](https://doi.org/10.3905/jpm.2022.1.390). *The Journal of Portfolio Management*.
- **Charles M. C. Lee and Mark J. Ready** (1991). [《根据日内数据推断成交方向》（Inferring Trade Direction from Intraday Data）](https://doi.org/10.1111/j.1540-6261.1991.tb02683.x). *The Journal of Finance*.
- **Craig W. Holden et al.** (2014). [《流动性的实证分析》（The Empirical Analysis of Liquidity）](https://doi.org/10.1561/0500000044). *Foundations and Trends® in Finance*.
- **Craig W. Holden et al.** (2023). [《眨眼之间：交易所至 SIP 的延迟与成交方向分类的准确率》（In the Blink of an Eye: Exchange-to-SIP Latency and Trade Classification Accuracy）](https://doi.org/10.2139/ssrn.4441422).
- **David Easley et al.** (2012). [《成交量时钟：透视高频交易范式》（The Volume Clock: Insights into the High Frequency Paradigm）](https://doi.org/10.2139/ssrn.2034858).
- **David Easley et al.** (2021). [《机器时代的市场微观结构》（Microstructure in the Machine Age）](https://doi.org/10.1093/rfs/hhaa078). *The Review of Financial Studies*.
- **Joel Hasbrouck and Gideon Saar** (2013). [《低延迟交易》（Low-Latency Trading）](https://doi.org/10.2139/ssrn.1695460).
- **Lawrence R. Glosten and Paul R. Milgrom** (1985). [《信息不对称程度各异的交易者参与时，专营商市场中的买价、卖价与成交价》（Bid, ask and transaction prices in a specialist market with heterogeneously informed traders）](https://doi.org/10.1016/0304-405X(85)90044-3). *Journal of Financial Economics*.
- **Marcos Lopez de Prado** (2018). 《金融机器学习进阶》（Advances in Financial Machine Learning）. *John Wiley & Sons*.
- **Martin D. Gould et al.** (2013). [《限价订单簿》（Limit Order Books）](http://arxiv.org/abs/1012.0349). *arXiv:1012.0349 [physics, q-fin]*.
- **Martin Reck** (2022). [《市场设计：从业者视角》（Market Design—A Practitioner’s Perspective）](https://doi.org/10.3905/jpm.2022.1.383). *The Journal of Portfolio Management*.
- **Matteo Aquilina et al.** (2021). [《量化高频交易的“军备竞赛”》（Quantifying the High-Frequency Trading “Arms Race”）](https://doi.org/10.3386/w29011).
- **Maureen O'Hara** (2011). 《市场微观结构理论》（Market Microstructure Theory）. *Wiley*.
- **Maureen O’Hara** (2015). [《高频市场微观结构》（High frequency market microstructure）](https://doi.org/10.1016/j.jfineco.2015.01.003). *Journal of Financial Economics*.
- **Nikolaus Hautsch and Ruihong Huang** (2012). [《限价订单的市场冲击》（The market impact of a limit order）](https://doi.org/10.1016/j.jedc.2011.09.012). *Journal of Economic Dynamics and Control*.
- **Ole E. Barndorff-Nielsen and Neil Shephard** (2004). [《已实现协变的计量分析：金融经济学中基于高频数据的协方差、回归与相关性》（Econometric Analysis of Realized Covariation: High Frequency Based Covariance, Regression, and Correlation in Financial Economics）](https://doi.org/10.1111/j.1468-0262.2004.00515.x). *Econometrica*.
- **Rama Cont et al.** (2014). [《订单簿事件对价格的影响》（The Price Impact of Order Book Events）](https://doi.org/10.1093/jjfinec/nbt003). *Journal of Financial Econometrics*.
- **Robert A. Schwartz et al.** (2022). [《股票市场结构与长期未解的问题：微观结构视角》（Equity Market Structure and the Persistence of Unsolved Problems: A Microstructure Perspective）](https://doi.org/10.3905/jpm.2022.1.384). *The Journal of Portfolio Management*.
- **SEC** (2020). [《关于美国资本市场算法交易的工作人员报告》（Staff Report on Algorithmic Trading in U.S. Capital Markets）](https://www.sec.gov/file/staff-report-algorithmic-trading-us-capital-markets).
- **Suzanne S. Lee and Per A. Mykland** (2008). [《金融市场中的跳跃：一种新的非参数检验与跳跃动态》（Jumps in Financial Markets: A New Nonparametric Test and Jump Dynamics）](https://doi.org/10.1093/rfs/hhm056). *The Review of Financial Studies*.
- **Yichi Zhang et al.** (2025). [《ClusterLOB：通过对限价订单簿中的订单聚类改进交易策略》（ClusterLOB: Enhancing Trading Strategies by Clustering Orders in Limit Order Books）](https://doi.org/10.48550/arXiv.2504.20349).
- **Zihao Zhang et al.** (2019). [《DeepLOB：用于限价订单簿的深度卷积神经网络》（DeepLOB: Deep Convolutional Neural Networks for Limit Order Books）](https://doi.org/10.1109/TSP.2019.2907260). *IEEE Transactions on Signal Processing*.
