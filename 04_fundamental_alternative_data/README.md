<a id="chapter-4-fundamental-and-alternative-data"></a>

# 第 4 章　基本面数据与另类数据

本章说明如何把“只能使用决策当时已知的信息”落实到工程实践中。财务重述、修订后的申报文件、分类标准的变迁和公司行动，都可能在不知不觉中把未来信息带入回测。双时间存储、按历史时点查询，以及为每个来源明确应以哪个时间戳为准，是防止这些信息泄漏的实际工具。基本面流水线是否可靠，取决于它能否正确判断历史上的每个时点究竟可以使用哪些记录。

<a id="learning-objectives"></a>

## 学习目标

* 解释为何历史时点正确性和实体一致性是处理基本面数据与另类数据的核心工程约束。
* 为经常修订的金融数据集实现双时间存储和按历史时点查询。
* 利用 SEC EDGAR 和 XBRL 历史申报记录，构建可按历史时点还原公司基本面的流水线。
* 设计实体、证券与合约的映射流程，使其能确定在指定历史日期有效的映射关系，并在流程中运用确定性匹配、概率匹配和基于嵌入的匹配方法，设置适当的质量核验关口。
* 对宏观、商品和链上数据应用历史时点对齐规则，涵盖发布时间戳、数据的历史版本、合约映射和链上最终确认规则。
* 从增量信号、数据质量、法律与合规风险以及商业或工程可行性等方面评估另类数据集。
* 提取、清洗并存储 SEC 申报文件文本，构建可审计且能按历史时点还原的语料库，供后续自然语言处理特征工程使用。

<a id="sections"></a>

## 各节内容

<a id="41-the-point-in-time-pipeline"></a>

### 4.1 按历史时点取数的流水线

本节将历史时点正确性落到具体实现。财务重述、修订申报、分类标准的变迁和公司行动都可能悄悄向回测泄漏未来信息。防范这些问题，需要双时间存储、按时点查询，并根据数据来源确定应采信的时间戳。只有准确判断当时哪些信息已经可以使用，基本面数据流水线才能成立。

- [`01_academic_characteristics`](01_academic_characteristics.ipynb) — 读取 Chen、Pelger 和 Zhu（2021）的面板数据：50 年的美国股票月度观测，每条记录包含 46 项经过秩标准化的公司特征和下个月的超额收益率。底层数据通常需要订阅 WRDS，这份公开面板则可以免费获取。本笔记本确定样本划分边界、标准化方法，以及匿名标识符所能覆盖的范围；`us_firm_characteristics` 案例研究中的所有模型都沿用这些设定。

<a id="42-entity-resolution-and-mapping"></a>

### 4.2 实体识别与映射

多来源金融研究必须正确还原各历史时期发行人、证券和合约的身份，否则不同来源的数据就会接错。本节从确定性连接讲到模糊匹配、基于嵌入的匹配及其质量控制。实体识别不止于名称匹配，还须在资本结构的不同层次间建立在特定时期内有效的映射。一次错误连接就可能污染整条研究流水线。

- [`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb) — 使用 EdgarTools 库依次了解 EDGAR 的主要接口，包括根据中央索引键查找申报人、按表单类型筛选申报、从 10-K 的 XBRL 标签中提取三张财务报表，以及阅读 Form 4 交易记录和 Form 13F 持仓报告。
- [`03_sec_form4_insider_transactions`](03_sec_form4_insider_transactions.ipynb) — 从原始 XML 解析 Form 4 的内部人交易，用原文件的交易记录块逐项核对提取结果，并将反映自主决策的交易与占大多数的薪酬授予等事件区分开来。
- [`04_sec_xbrl_fundamentals`](04_sec_xbrl_fundamentals.ipynb) — 读取使用 SEC XBRL Frames API 整理的季度基本面面板，测量每个报告期结束后文件过多久才提交，并构建按时点查询，只返回指定日期已经公开的信息。
- [`05_entity_resolution`](05_entity_resolution.ipynb) — 分三步建立名称与标识符之间的映射：优先合并可用的标识符进行连接，再用模糊字符串评分和句子嵌入匹配名称。两种名称匹配方法都用同一组标注样本评分，并在这组样本上遍历模糊匹配的接受阈值，根据实测精确率和召回率选择阈值。

<a id="43-fundamentals-across-the-asset-class-spectrum"></a>

### 4.3 不同资产类别的基本面

本节将基本面的概念从股票扩展到宏观经济、商品和加密资产。尽管数据发布机制和可交易工具有所不同，按历史时点使用数据的原则同样适用。本节说明各资产类别在时间戳的取舍、修订历史、合约映射和链上最终确认方面有何差异，从而给出一套可在不同领域构建时间一致特征的通用框架。

- [`06_fred_macro_eda`](06_fred_macro_eda.ipynb) — 初识 FRED 宏观数据面板，了解各行对应的时间网格，以及在各序列的观测值都已向前填充到统一日度网格后，如何从文件中还原各序列的发布频率。
- [`07_macro_data_alignment`](07_macro_data_alignment.ipynb) — 将每条宏观观测的日期从它所衡量的期间改为可推定该值已经公开的日期。具体做法是根据各机构的发布日程，取可能发布区间中较晚的一端，再按推定日期做历史时点连接，重建日度面板。随后与首次公布值的档案对照，衡量仍然存在的修订。在这项校正工作中，有实际记录的时间戳可供依据的是核对修订这一步。
- [`08_futures_positioning`](08_futures_positioning.ipynb) — 将 CFTC 每周的交易者持仓报告转换为持仓信号。先区分共用同一产品代码的多个合约市场，再用净持仓序列自身一年的观测值对净持仓做标准化，最后按假定的可用日期将报告与交易时段对齐。由于报告本身没有时间戳，假定的可用日期特意设在预定发布日期之后。

<a id="44-understanding-alternative-data"></a>

### 4.4 理解另类数据

评估另类数据需要回答是否值得采购、是否能在工程上落地。本节提供具体的尽职调查框架，逐项考察新增信号、数据质量、法律风险与运营成本。很多看似有趣的数据集最终无法使用，是因为缺乏可靠依据、不能复现或无法部署。多数另类数据采购失误代价高昂，却可以事先识别。

- [`09_onchain_fundamentals`](09_onchain_fundamentals.ipynb) — 总锁仓价值（TVL）是去中心化金融中最接近基本面指标的量。本笔记本检验它能否预测以太币收益率，也说明仅凭一年的日度观测，对一个月预测期其实得不出多少结论。这正是严谨检验另类数据时经常遇到的结果。
- [`10_institutional_holdings_13f`](10_institutional_holdings_13f.ipynb) — 读取一整个季度的 Form 13F 申报，涵盖约七千名管理人的数百万条持仓。在做汇总前，每位管理人只留一份申报，剔除数字内部不一致的申报，所有分组都使用标识符，避免手工录入的名称造成混淆。
- [`11_defi_tvl_evaluation`](11_defi_tvl_evaluation.ipynb) — 用一个真实数据集回答有关信号、数据、法律和商业条件的四个问题。区分可单独否决方案的必要条件与只能用于排序的参考条件；依据哪项必要条件未通过作出决策，不用加权总分掩盖该问题。
- [`12_kalshi_prediction_markets`](12_kalshi_prediction_markets.ipynb) — 分析首个获得 CFTC 指定资格的预测市场：二元合约价格意味着什么，数据源实际提供哪种价格，同一事件的一系列阈值合约如何为整个分布定价，以及在用某个报价构建特征前，应如何考察其背后有多少实际交易。
- [`13_polymarket_prediction_markets`](13_polymarket_prediction_markets.ipynb) — 与上一个市场对照，这家未受监管的市场在 Polygon 区块链上以稳定币结算，不向美国人士开放。本笔记本区分哪些场所差异会改变数据本身，哪些只影响交易方式，并发现两个数据源之中有一方名为“交易量”的字段实际上并不表示交易量。

<a id="45-using-text-data-for-nlp-features"></a>

### 4.5 使用文本数据构建自然语言处理特征

本节展示将 SEC 申报文件转为可供模型使用的语料库的具体步骤：选择文档、提取章节、清洗文本并以正确的历史时点存储。这里先把工程基础讲清楚，将特征提取留给后面的自然语言处理章节。文本特征是否可信，取决于提取和存储过程能否被审计，时间上是否正确。

- [`14_text_data_extraction`](14_text_data_extraction.ipynb) — 从申报文件中可靠地提取目标章节。同一标题可能在目录、交叉引用和正文起始处多次出现，因此要定位真正的章节并验证提取结果。最后比较同一家公司连续两次申报的内容发生了哪些变化。

<a id="running-the-notebooks"></a>

## 运行笔记本

```bash
# 从仓库根目录运行
uv run python 04_fundamental_alternative_data/<notebook>.py

# 测试模式：通过 Papermill 缩小数据规模
uv run pytest tests/test_chapter_notebooks.py -v -k "04_fundamental_alternative_data"
```

<a id="required-environment-variables"></a>

### 需要设置的环境变量

第 4 章有些笔记本会访问外部 API，需要凭据或请求头中的身份信息：

- `EDGAR_IDENTITY` — SEC EDGAR 要求 `User-Agent` 使用 `"<Name> <email>"` 这种格式，并会拦截占位邮箱地址。此服务免费，无须开户或注册。在启动 Jupyter 前，请在仓库根目录的 `.env` 文件中找到 `EDGAR_IDENTITY=` 那一行，填上你自己的姓名和邮箱。

  本章有两本笔记本会实时访问 EDGAR，没有上述设置便无法运行，分别是 `02_sec_filing_explorer` 和 `14_text_data_extraction`。为 `03_sec_form4_insider_transactions` 提供数据的 `form4_download.py` 脚本也需要在下载时设置它。其余笔记本通过 `data` 加载器读取仓库中已提交的快照，不会访问 SEC，包括申报文件已在本地时的 `03`，以及 `04_sec_xbrl_fundamentals` 和 `10_institutional_holdings_13f`。
- `FRED_API_KEY` — 只有从 FRED 实时下载数据才需要此项。`06_fred_macro_eda` 和 `07_macro_data_alignment` 使用仓库里的 Parquet 快照，运行笔记本时无需设置。

第 4 章的每本笔记本都能在不到一分钟内完成，峰值内存低于 3 GB；本章没有需要额外预留较长时间或大量内存的笔记本。

<!-- primers start -->
<a id="background-primers"></a>

## 基础知识读本

本章方法的零基础介绍见 [ml4trading.io/primer](https://ml4trading.io/primer/)。每篇读本均可独立阅读，注册账户即可免费阅读全文。

**基础读本**

- [按历史时点取数与决策时点的正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)

**进阶读本**

- [双时间数据模型与按历史时点查询](https://ml4trading.io/primer/bitemporal-data-models-and-as-of-queries/)
- [按历史时点构建特征与数据版本](https://ml4trading.io/primer/point-in-time-feature-construction-and-data-vintages/)
- [带有效期的证券主数据与标识符历史](https://ml4trading.io/primer/time-valid-security-masters-and-identifier-histories/)
- [XBRL 基本面数据实务](https://ml4trading.io/primer/xbrl-fundamentals-in-practice/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Carol Alexander and Michael Dakos** (2019). [《加密货币数据与分析的批判性考察》（A Critical Investigation of Cryptocurrency Data and Analysis）](https://doi.org/10.2139/ssrn.3382828).
- **Dirk G. Baur and Lee A. Smales** (2022). [《比特币期货中的交易行为：跟随“聪明钱”》（Trading behavior in bitcoin futures: Following the “smart money”）](https://doi.org/10.1002/fut.22332). *Journal of Futures Markets*.
- **Florian Berg et al.** (2022). [《汇总中的分歧：ESG 评级为何出现差异》（Aggregate Confusion: The Divergence of ESG Ratings*）](https://doi.org/10.1093/rof/rfac033). *Review of Finance*.
- **Luyang Chen et al.** (2021). [《资产定价中的深度学习》（Deep Learning in Asset Pricing）](https://doi.org/10.48550/arXiv.1904.00745).
- **Si-An Chen et al.** (2023). [《TSMixer：面向时间序列预测的全多层感知机架构》（TSMixer: An All-MLP Architecture for Time Series Forecasting）](https://arxiv.org/abs/2303.06053v5).
- **Feng Chi et al.** (2024). [《大数据在金融中的使用与作用：来自金融分析师的证据》（The Use and Usefulness of Big Data in Finance: Evidence from Financial Analysts）](https://doi.org/10.2139/ssrn.4035037).
- **Dean Croushore** (2008). [《实时数据分析前沿》（Frontiers of Real-Time Data Analysis）](https://doi.org/10.2139/ssrn.1118356).
- **Kent Daniel and Sheridan Titman** (2006). [《市场对有形与无形信息的反应》（Market Reactions to Tangible and Intangible Information）](https://doi.org/10.1111/j.1540-6261.2006.00884.x). *The Journal of Finance*.
- **Gene Ekster and Petter N. Kolm** (2020). [《投资管理中的另类数据：应用、挑战与估值》（Alternative Data in Investment Management: Usage, Challenges and Valuation）](https://doi.org/10.2139/ssrn.3715828).
- **T. Clifton Green and Shaojun Zhang** (2024). [《主动资产管理中的另类数据》（Alternative Data in Active Asset Management）](https://doi.org/10.3905/jpm.2024.1.638). *The Journal of Portfolio Management*.
- **Campbell R. Harvey et al.** (2022). [《投资者的加密资产指南》（An Investor’s Guide to Crypto）](https://doi.org/10.2139/ssrn.4124576).
- **Harrison Hong et al.** (2000). [《坏消息传播缓慢：规模、分析师覆盖与动量策略的盈利能力》（Bad News Travels Slowly: Size, Analyst Coverage, and the Profitability of Momentum Strategies）](https://doi.org/10.1111/0022-1082.00206). *The Journal of Finance*.
- **Jacques Joubert et al.** (2024). [《面向从业者的改进回测方法》（Enhanced Backtesting for Practitioners）](https://doi.org/10.3905/jpm.2024.1.637). *The Journal of Portfolio Management*.
- **Natthawut Kertkeidkachorn et al.** (2023). [《FinKG：用于金融分析的核心金融知识图谱》（FinKG: A Core Financial Knowledge Graph for Financial Analysis）](https://doi.org/10.1109/ICSC56153.2023.00020).
- **Alfred Lehar and Christine A. Parlour** (2021). [《去中心化交易：Uniswap 自动做市商》（Decentralized Exchange: The Uniswap Automated Market Maker）](https://doi.org/10.2139/ssrn.3905316).
- **Yin Luo et al.** (2014). 《量化投资的七宗罪》（Seven Sins of Quantitative Investing）.
- **R. David McLean and Jeffrey Pontiff** (2016). [《学术研究会破坏股票收益率的可预测性吗？》（Does Academic Research Destroy Stock Return Predictability?）](https://doi.org/10.1111/jofi.12365). *Journal of Finance*.
- **Hunter Ng et al.** (2025). [《预测市场中的价格发现与交易》（Price Discovery and Trading in Prediction Markets）](https://doi.org/10.2139/ssrn.5331995).
- **Tobias Preis et al.** (2013). [《使用 Google 趋势量化金融市场中的交易行为》（Quantifying Trading Behavior in Financial Markets Using Google Trends）](https://doi.org/10.1038/srep01684). *Scientific Reports*.
- **Paul C. Tetlock** (2005). [《赋予投资者情绪以具体内涵：媒体在股票市场中的作用》（Giving Content to Investor Sentiment: The Role of Media in the Stock Market）](https://doi.org/10.2139/ssrn.685145).
- **Paul C. Tetlock** (2014). [《金融市场中的信息传递》（Information Transmission in Finance）](https://doi.org/10.1146/annurev-financial-110613-034449). *Annual Review of Financial Economics*.
