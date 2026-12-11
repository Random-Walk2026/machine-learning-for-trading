<a id="equity-data"></a>

# 股票数据

股票数据按**类型**存放，包括市场行情（OHLCV、期权和市场微观结构）、基本面（SEC 申报文件与 XBRL 财务数据）、持仓与交易披露（13F、Form 4），以及单独发布的公司特征数据集。

<a id="directory"></a>

## 目录

```
equities/
├── loader.py                # All equities loaders
├── README.md                # (this file)
│
├── market/                  # Market data (OHLCV, options, microstructure)
│   ├── us_equities/           # NASDAQ Data Link Wiki Prices (1962-2018)
│   ├── sp500/                 # AlgoSeek daily bars + options slices
│   ├── nasdaq100/             # AlgoSeek minute bars
│   ├── microstructure/        # TAQ / MBO / ITCH / IEX tick data
│   ├── sp500.csv              # Index reference file
│   └── us_equities_profile.json
│
├── fundamentals/            # SEC regulatory filings (text + XBRL)
│   ├── 10k/sp100/             # Per-ticker 10-K text (S&P 100)
│   ├── 10q/sp500/mda.parquet  # 10-Q MD&A aggregate (S&P 500)
│   ├── 8k/sp100/              # 8-K event filings (S&P 100)
│   ├── xbrl/                  # XBRL financial facts (CIK × quarter × concept)
│   ├── filings_download.py    # Unified 10-K / 10-Q / 8-K downloader
│   ├── xbrl_download.py
│   └── README.md
│
├── positioning/             # SEC regulatory filings (positions / insider activity)
│   ├── 13f/                   # 13F institutional holdings (per-cik + bulk)
│   ├── form4/                 # Form 4 insider transactions (raw XML)
│   ├── 13f_download.py
│   ├── form4_download.py
│   └── README.md
│
└── firm_characteristics/    # Standalone packaged dataset (Chen-Pelger-Zhu)
    ├── firm_characteristics_all.parquet
    ├── download.py
    └── README.md
```

<!-- ml4t-zh-fence:50b45ec7e9aaa2c9 -->
**围栏内容（中文对照）**

```text
equities/
├── loader.py                # 股票数据的全部加载函数
├── README.md                # （本文件）
│
├── market/                  # 市场行情（OHLCV、期权和市场微观结构）
│   ├── us_equities/           # NASDAQ Data Link 的 Wiki 行情（1962-2018）
│   ├── sp500/                 # AlgoSeek 日线及期权数据子集
│   ├── nasdaq100/             # AlgoSeek 分钟行情
│   ├── microstructure/        # TAQ、MBO、ITCH 和 IEX 逐笔数据
│   ├── sp500.csv              # 指数参考文件
│   └── us_equities_profile.json
│
├── fundamentals/            # SEC 监管申报（文本和 XBRL）
│   ├── 10k/sp100/             # 标普 100 公司按股票代码存放的 10-K 文本
│   ├── 10q/sp500/mda.parquet  # 标普 500 公司 10-Q 的 MD&A 汇总
│   ├── 8k/sp100/              # 标普 100 公司的 8-K 重大事项报告
│   ├── xbrl/                  # XBRL 财务数据项（CIK × 季度 × 财务概念）
│   ├── filings_download.py    # 10-K、10-Q 和 8-K 的统一下载器
│   ├── xbrl_download.py
│   └── README.md
│
├── positioning/             # SEC 监管申报（持仓与内部人交易）
│   ├── 13f/                   # 13F 机构持仓（按机构的 CIK 获取申报，另有批量数据）
│   ├── form4/                 # Form 4 内部人交易（原始 XML）
│   ├── 13f_download.py
│   ├── form4_download.py
│   └── README.md
│
└── firm_characteristics/    # 单独发布的数据集（Chen-Pelger-Zhu）
    ├── firm_characteristics_all.parquet
    ├── download.py
    └── README.md
```
<!-- /ml4t-zh-fence -->

<a id="loaders-all-in-equitiesloaderpy"></a>

## 数据加载函数（均位于 `equities/loader.py`）

<a id="market"></a>

### 市场行情

| 加载函数 | 数据集 |
| ---------------------------------- | ---------------------------------------------------------- |
| `load_sp500_index()` | 标普 500 指数 OHLCV 行情（随仓库提供） |
| `load_us_equities()` | 3,199 只美国股票，1962-2018 年，已停止更新；来自 NASDAQ Data Link |
| `load_sp500_daily_bars()` | 标普 500 股票每日 OHLCV 行情；来自 AlgoSeek |
| `load_sp500_options()` | 原始期权链（旧版）；来自 AlgoSeek |
| `load_sp500_options_eda()` | 供探索性分析使用的期权子集，含 8 个标的、覆盖 2019-2020 年；取自 AlgoSeek 精简数据 |
| `load_sp500_options_straddles_raw()` | 平值附近区间内的原始期权链，保留合约生命周期（2017-2021 年） |
| `load_sp500_options_surface()` | 每日隐含波动率曲面汇总 |
| `load_sp500_options_straddles()` | 每日平值跨式组合 |
| `load_nasdaq100_bars()` | 纳斯达克 100 分钟行情（重采样、报价及微观结构） |
| `load_nasdaq100_taq()` | TAQ 逐笔成交与报价数据（AAPL，2020-03-13 和 2020-03-16） |
| `load_mbo_data()` | Databento 的逐订单（MBO）订单簿数据 |
| `load_nasdaq_itch()` | 纳斯达克 ITCH 消息 |
| `load_iex_hist()` | IEX DEEP/TOPS 数据（免费） |

<a id="fundamentals"></a>

### 基本面

| 加载函数 | 数据集 |
| ---------------------------------- | ---------------------------------------------------------- |
| `load_sp500_10q_mda()` | 标普 500 公司 10-Q 季报中的“管理层讨论与分析”（MD&A）文本（2017-2021 年） |
| `load_sec_filings(form_type, universe)` | 汇集的 10-K、10-Q 或 8-K 申报文本 |
| `resolve_sec_filings_dir()` | 按股票代码分别存放申报文件的目录（第 22 章的 RAG） |
| `load_sec_xbrl_fundamentals()` | XBRL 财务数据项，按公司 CIK、季度和财务概念组织 |

<a id="positioning"></a>

### 持仓与交易披露

| 加载函数 | 数据集 |
| ---------------------------------- | ---------------------------------------------------------- |
| `load_institutional_holdings_13f()` | 13F 持仓，按 CIK 分开，包含选定的 10 家投资管理机构 |
| `load_13f_bulk_holdings(quarter)` | 全样本 13F 持仓（每季度约 3M 行） |
| `load_13f_stock_features()` | 股票层面的特征（持仓广度、集中度、持仓价值） |
| `load_13f_edges()` | 用于构图的关系列表，每条边由机构指向持有的股票 |

<a id="firm-characteristics"></a>

### 公司特征

| 加载函数 | 数据集 |
| ---------------------------------- | ---------------------------------------------------------- |
| `load_firm_characteristics()` | Chen–Pelger–Zhu 面板（约 180 个特征，含收益率与会计数据） |

<a id="quick-start"></a>

## 快速上手

```bash
# Market
uv run python data/equities/market/us_equities/download.py

# Fundamentals
uv run python data/equities/fundamentals/filings_download.py --form 10-Q --universe sp500
uv run python data/equities/fundamentals/xbrl_download.py

# Positioning
uv run python data/equities/positioning/13f_download.py
uv run python data/equities/positioning/form4_download.py --ticker TSLA --count 20

# Firm characteristics
uv run python data/equities/firm_characteristics/download.py
```

<!-- ml4t-zh-fence:1593440ff8ae5cb9 -->
**代码注释（中文对照）**

- 第 1 行：市场行情
- 第 4 行：基本面
- 第 8 行：持仓与交易披露
- 第 12 行：公司特征
<!-- /ml4t-zh-fence -->

<a id="book-usage"></a>

## 各章的用法

- **第 2 章**在 `02_financial_data_universe/*_eda.py` 中探索市场行情数据。
- **第 3 章**研究市场微观结构（TAQ、MBO、ITCH 和 IEX）。
- **第 4 章**使用基本面数据（XBRL、SEC 申报文件）以及持仓与交易披露（13F、Form 4）。
- **第 8 章**利用公司基本面与宏观数据构建横截面特征。
- **第 10 章**从 10-Q 的 MD&A 文本中提取信号，并用 13F 持仓构建资产嵌入表示。
- **第 11–14 章**以公司特征作为机器学习资产定价的标准基准。
- **第 16–20 章**开展纳斯达克 100 与标普 500 期权案例研究。
- **第 22–23 章**在标普 100 公司的 10-K 年报上进行检索增强生成（RAG），并构建机构持股图谱。

各类型子目录中的 README 分别给出许可、磁盘占用、下载命令及文件存放结构。
