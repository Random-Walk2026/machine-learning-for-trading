<a id="chapter-2-the-financial-data-universe"></a>

# 第 2 章　金融数据全景

在实际接触数据集之前，本章先帮助读者建立认识金融数据的框架。市场数据、基本面数据和另类数据只是分类的起点。每个数据集对时间戳、调整方式、标识符和历史修订都有自己的定义，这些选择共同决定了研究者手中的数据究竟代表什么。

<a id="learning-objectives"></a>

## 学习目标

* 区分市场数据、基本面数据与另类数据，解释数据集的定义如何影响每种来源在研究和交易中的含义。
* 比较主要资产类别在可观测性、市场惯例和工程约束上的差异，说明市场结构如何决定哪些现象可以测量和建模。
* 运用金融数据质量框架诊断常见问题，特别是使用了当时尚不可得的信息、幸存者偏差、公司行动处理错误，以及标识符错配。
* 从数据质量、法律与合规、技术和商业条件等方面对数据供应商开展尽职调查。
* 按研究与生产的需要选择存储和查询架构，判断何时使用分区文件、嵌入式分析数据库或独立数据库服务。

<a id="sections"></a>

## 各节内容

<a id="21-a-modern-taxonomy-of-financial-data"></a>

### 2.1 现代金融数据分类

本节先为接触任何数据集之前的准备工作建立概念框架。除了将数据划分为市场、基本面和另类三类，还要弄清每个数据集如何定义时间戳、调整方式、标识符与历史修订。这些选择直接决定数据在研究中的实际含义。

<a id="22-the-asset-class-market-data-landscape"></a>

### 2.2 不同资产类别的市场数据

从数据分类进一步看，同样称为“价格”“流动性”，甚至同样称为一个“数据集”，在股票、交易所交易产品（ETP）、期货、期权、数字资产、外汇、固定收益工具、互换和大宗商品市场中都可能意义不同。本节通过比较这些市场，说明工程上的取舍为什么离不开市场结构。

- [`01_us_equities_eda`](01_us_equities_eda.ipynb) — 介绍 Wiki Prices 数据集。这套美国股票价格数据不受幸存者偏差影响。要让回测贴近实际，首先需要理解幸存者偏差。
- [`02_corporate_actions`](02_corporate_actions.ipynb) — 演示拆股和股息分配如何造成历史价格序列不连续，并说明主要数据供应商采用的行业标准历史回溯调整方法。凡使用基于收益率的特征训练机器学习模型，都需要正确处理公司行动。
- [`03_etfs_eda`](03_etfs_eda.ipynb) — 介绍由 50 只 ETF 组成的标的池。贯穿全书的 ETF 轮动动量案例以此为基础。本笔记本考察其数据结构、覆盖范围、类别和数据质量。
- [`04_cme_futures_eda`](04_cme_futures_eda.ipynb) — 介绍本书提供的 CME 期货数据集，展示其数据结构、覆盖范围以及处理期货数据所需的关键概念。
- [`05_futures_session_aggregation`](05_futures_session_aggregation.ipynb) — 将按 UTC 存储的连续期货小时数据汇总为按实际交易时段划分的日 K 线。CME 期货交易时段在美国中部时间下午 4:00 结束，因此日线应以该时刻为界，不能按 UTC 午夜切分。
- [`06_futures_continuous`](06_futures_continuous.ipynb) — 处理期货分析中的关键难题：把逐一到期的合约连成连续价格序列。实现换月检测算法，并运用巴拿马调整法和比例调整法消除换月造成的人为价格跳跃，同时保留正确的收益率特征。
- [`07_sp500_options_eda`](07_sp500_options_eda.ipynb) — 全面考察 AlgoSeek 标普 500 期权分析数据集。期权数据与现货数据有本质区别，它包含对预期波动率、市场方向情绪和尾部风险的前瞻性信息，仅凭标的价格无法直接观察这些信息。
- [`08_options_greeks_computation`](08_options_greeks_computation.ipynb) — 从基本原理推导并实现 Black–Scholes 期权定价框架，计算隐含波动率和各项希腊字母风险指标，再与 AlgoSeek 期权数据中预先算好的数值进行核验。
- [`09_options_continuous`](09_options_continuous.ipynb) — 期权具有时间价值衰减的特性。与股票或期货不同，期权价格既反映标的敞口的价值，也反映距离到期还剩多少时间。
- [`10_crypto_perps_eda`](10_crypto_perps_eda.ipynb) — 介绍币安期货的加密货币数据，考察小时级开高低收与成交量（OHLCV）以及溢价指数，即永续期货与现货之间的价差。加密货币溢价套利案例以这些数据为基础。
- [`11_crypto_premium_analysis`](11_crypto_premium_analysis.ipynb) — 演示如何使用币安永续期货溢价指数数据，它是资金费率套利策略的基础。加载并探索主要加密货币的数据，分析溢价的变化，以识别潜在的套利机会。
- [`12_fx_pairs_eda`](12_fx_pairs_eda.ipynb) — 介绍来自 OANDA 的外汇数据集。外汇在场外交易，没有集中交易所，因此价格由多家流动性提供商的报价汇总而来。

<a id="23-a-due-diligence-framework-for-data-sourcing"></a>

### 2.3 数据采购尽职调查框架

本节是本章风险控制的核心。许多看似成功的研究结果其实是数据缺陷造成的假象。本节从通用数据质量维度、金融数据特有的问题、供应商评估和内部治理四个方面组织尽职调查，并将抽象的风险提示转化为操作规则，涵盖历史时点数据的正确性、幸存者偏差的处理、公司行动调整方法、标识符完整性、数据使用的法律权利和可复现的版本管理。

- [`13_data_quality_framework`](13_data_quality_framework.ipynb) — ml4t-data 库提供专门用于检查金融数据质量的工具。本笔记本使用 us_equities 数据演示完整的数据质量检查流程。
- [`14_point_in_time_validation`](14_point_in_time_validation.ipynb) — 有效的回测要求每个历史决策时点都只使用当时可获得的数据。使用决策时尚不可得的信息会引入前视偏差，使回测表现看起来优于实盘交易能够取得的表现。
- [`15_survivorship_bias_detection`](15_survivorship_bias_detection.ipynb) — 在量化金融中，幸存者偏差可能是最危险的数据污染形式。本笔记本使用美国股票数据集（US Equities，最初为 Quandl WIKI）的真实历史数据，展示这种偏差及其检测和量化方法。
- [`16_provider_comparison`](16_provider_comparison.ipynb) — 《机器学习交易》第三版，第 2 章：金融数据……

<a id="24-storing-data"></a>

### 2.4 数据存储

本节说明如何把严谨的数据管理要求落实到基础设施上。存储选择取决于访问模式、数据规模、并发需求和运维成熟度。本节用基准测试比较文件格式、嵌入式引擎和服务器数据库的取舍，给出现代研究流程通常可以采用的架构，也说明什么情况下值得引入更复杂的系统。

- [`17_complete_pipeline`](17_complete_pipeline.ipynb) — 把本章的概念串成一条端到端的数据流水线，使用 crypto_perps 和 wiki_provider 数据。
- [`18_data_management`](18_data_management.ipynb) — 前面的笔记本获取并验证了数据。本笔记本使用 universe 数据，演示如何用 ml4t-data 的生产环境功能大规模管理数据。
- [`19_incremental_updates`](19_incremental_updates.ipynb) — 上一本笔记本介绍了 DataManager 和 HiveStorage。本笔记本使用 all 与 treasury_yields 数据，聚焦 ml4t-data 最核心的用途：更新数据的完整流程。
- [`20_storage_benchmark_file`](20_storage_benchmark_file.ipynb) — 单独比较文件格式，不使用查询引擎。涉及 CSV、Parquet、Feather（Arrow IPC）和 HDF5，比较的操作包括写入、读取（强制将结果实际载入）、面向列的操作……
- [`21_storage_benchmark_database`](21_storage_benchmark_database.ipynb) — 需要 Docker。本笔记本依赖基准测试环境和数据库服务。
- [`22_pandas_polars_benchmark`](22_pandas_polars_benchmark.ipynb) — 在小、中、大（S/M/L）三种规模的合成金融数据上，比较 pandas 和 Polars 两种 DataFrame 引擎的读取、筛选、分组、连接及惰性运算。这项测试为第 2.4 节关于内存数据处理引擎的建议提供依据。

<a id="running-the-notebooks"></a>

## 运行笔记本

```bash
# 从仓库根目录运行
uv run python 02_financial_data_universe/<notebook>.py

# 测试模式：通过 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "02_financial_data_universe"
```

<a id="nb21-storage_benchmark_database-prerequisites"></a>

### 运行 NB21 storage_benchmark_database 的前置条件

`21_storage_benchmark_database` 会测试 7 种存储引擎（DuckDB、SQLite、TimescaleDB、ClickHouse、QuestDB、PostgreSQL 和 Polars Parquet）。其中 **DuckDB 和 SQLite 可以直接在本地运行**，无须额外配置。其余五种要先启动基准测试所需的服务：

```bash
docker compose --profile benchmark up -d
```

如果没有启动这些服务，NB21 会在不提示的情况下退回只测试 2 种引擎（DuckDB 与 SQLite），这样就无法复现第 2.4 节中各服务器数据库的对比结果。测试结束后，用 `docker compose --profile benchmark down` 停止这些服务。

<!-- primers start -->
<a id="background-primers"></a>

## 基础知识读本

本章方法的零基础介绍见 [ml4trading.io/primer](https://ml4trading.io/primer/)。每篇读本均可独立阅读，注册账户即可免费阅读全文。

**基础读本**

- [按历史时点取数与决策时点的正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)
- [简单收益率与对数收益率](https://ml4trading.io/primer/simple-returns-vs-log-returns/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Alex Lipton and Marcos Lopez de Prado** (2020). [《新冠疫情给量化投资的三点启示》（Three Quant Lessons from COVID-19）](https://doi.org/10.2139/ssrn.3580185).
- **B. Espen Eckbo and Markus Lithell** (2025). [《并购驱动的上市公司变动》（Merger-Driven Listing Dynamics）](https://doi.org/10.1017/S0022109023001394). *Journal of Financial and Quantitative Analysis*.
- **Charles M Jones** 《理解美国股票市场数据市场》（Understanding the Market for U.S. Equity Market Data）.
- **David Easley et al.** (2021). [《机器时代的市场微观结构》（Microstructure in the Machine Age）](https://doi.org/10.1093/rfs/hhaa078). *The Review of Financial Studies*.
- **David Vidal-Tomás** (2022). [《学术研究应使用哪些加密货币数据源？》（Which cryptocurrency data sources should scholars use?）](https://doi.org/10.1016/j.irfa.2022.102061). *International Review of Financial Analysis*.
- **Edwin J. Elton et al.** (1996). [《幸存者偏差与共同基金业绩》（Survivor Bias and Mutual Fund Performance）](https://doi.org/10.1093/rfs/9.4.1097). *The Review of Financial Studies*.
- **Florian Berg et al.** (2022). [《汇总中的分歧：ESG 评级为何出现差异》（Aggregate Confusion: The Divergence of ESG Ratings*）](https://doi.org/10.1093/rof/rfac033). *Review of Finance*.
- **Gene Ekster and Petter N. Kolm** (2020). [《投资管理中的另类数据：应用、挑战与估值》（Alternative Data in Investment Management: Usage, Challenges and Valuation）](https://doi.org/10.2139/ssrn.3715828).
- **Gueorgui S. Konstantinov** (2025). [《论系统化货币管理》（On Systematic Currency Management）](https://doi.org/10.3905/jpm.2025.1.724). *The Journal of Portfolio Management*.
- **Hunter Ng et al.** (2025). [《预测市场中的价格发现与交易》（Price Discovery and Trading in Prediction Markets）](https://doi.org/10.2139/ssrn.5331995).
- **Igor Makarov and Antoinette Schoar** (2020). [《加密货币市场中的交易与套利》（Trading and arbitrage in cryptocurrency markets）](https://doi.org/10.1016/j.jfineco.2019.07.001). *Journal of Financial Economics*.
- **Jacques Joubert et al.** (2024). [《回测的三种类型》（The Three Types of Backtests）](https://doi.org/10.2139/ssrn.4897573).
- **John Lehoczky and Mark Schervish** (2018). [《股票市场统计方法的概览与历史》（Overview and History of Statistics for Equity Markets）](https://doi.org/10.1146/annurev-statistics-031017-100518). *Annual Review of Statistics and Its Application*.
- **Kingsley Y L Fong et al.** (2017). [《全球研究应选用哪些流动性代理指标？》（What Are the Best Liquidity Proxies for Global Research?*）](https://doi.org/10.1093/rof/rfx003). *Review of Finance*.
- **Lin William Cong et al.** (2023). [《加密货币市场的虚假交易》（Crypto Wash Trading）](https://doi.org/10.1287/mnsc.2021.02709). *Management Science*.
- **Marcos Lopez de Prado** (2018). 《金融机器学习进阶》（Advances in Financial Machine Learning）. *John Wiley & Sons*.
- **Mark M. Carhart et al.** (2002). [《共同基金的存续问题》（Mutual Fund Survivorship）](https://doi.org/10.1093/rfs/15.5.1439). *The Review of Financial Studies*.
- **Maureen O’Hara** (2015). [《高频市场微观结构》（High frequency market microstructure）](https://doi.org/10.1016/j.jfineco.2015.01.003). *Journal of Financial Economics*.
- **Nina Karnaukh et al.** (2015). [《理解外汇流动性》（Understanding FX Liquidity）](https://doi.org/10.2139/ssrn.2329738).
- **SEC** (2020). [《关于美国资本市场算法交易的工作人员报告》（Staff Report on Algorithmic Trading in U.S. Capital Markets）](https://www.sec.gov/file/staff-report-algorithmic-trading-us-capital-markets).
- **Songrun He et al.** (2024). [《永续期货的基本原理》（Fundamentals of Perpetual Futures）](https://doi.org/10.48550/arXiv.2212.06888).
- **Tim Loughran and Bill McDonald** (2020). [《金融学中的文本分析》（Textual Analysis in Finance）](https://doi.org/10.1146/annurev-financial-012820-032249). *Annual Review of Financial Economics*.
- **Tyler Shumway** (1997). [《CRSP 数据中的退市偏差》（The Delisting Bias in CRSP Data）](https://doi.org/10.1111/j.1540-6261.1997.tb03818.x). *The Journal of Finance*.
- **William Beaver et al.** (2007). [《退市收益率及其对基于会计指标的市场异象的影响》（Delisting returns and their effect on accounting-based market anomalies）](https://doi.org/10.1016/j.jacceco.2006.12.002). *Journal of Accounting and Economics*.
- **Yin Luo et al.** (2014). 《量化投资的七宗罪》（Seven Sins of Quantitative Investing）.
