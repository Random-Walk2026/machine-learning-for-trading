<a id="equity-fundamentals-sec-filings--xbrl"></a>

# 股票基本面：SEC 申报文件与 XBRL

本目录收录 SEC EDGAR 系统中的 10-K、10-Q、8-K 申报文本和 XBRL 财务数据项。原说明将这些数据列为公有领域（17 C.F.R. § 203.30-1）。SEC 要求下载时遵守**每秒 10 次请求**的上限，并通过 `User-Agent` 说明请求者身份。本目录的下载脚本会自动处理这些要求。

13F 机构持仓与 Form 4 内部人交易也来自 SEC 监管申报。这些记录的是持仓和交易，另存于 `../positioning/`，便于与公司基本面数据分别使用。

<a id="license--cost"></a>

## 许可与成本

- **许可**：原说明标注为公有领域，允许再分发；使用时注明来源为 SEC EDGAR（https://www.sec.gov/os/accessing-edgar-data）。
- **磁盘占用**：完整下载约 240 MB。标普 500 公司 10-Q 的 MD&A 文本约 190 MB，标普 100 公司 10-K 全文约 40 MB，8-K 约为每个股票代码 1-5 MB，XBRL 基本面数据约 5 MB。
- **运行时间**：主要受 SEC 每秒 10 次请求的上限约束。下载标普 500 公司 2017-2021 年 10-Q 的 MD&A 文本约需 4-5 小时。

<a id="datasets"></a>

## 数据集

| 申报表 | 公司范围 | 脚本 | 加载函数 |
| --- | --- | --- | --- |
| 10-K（年报） | 标普 100 | `filings_download.py --form 10-K --universe sp100` | `load_sec_filings(form_type="10-K")`、`resolve_sec_filings_dir` |
| 10-Q（季报中的 MD&A） | 标普 500 | `filings_download.py --form 10-Q --universe sp500` | `load_sp500_10q_mda`、`load_sec_filings(form_type="10-Q", universe="sp500")` |
| 8-K（重大事项报告） | 标普 100 | `filings_download.py --form 8-K --universe sp100` | `load_sec_filings(form_type="8-K")` |
| XBRL 基本面数据 | 默认选取 20 只美国大盘股 | `xbrl_download.py` | `load_sec_xbrl_fundamentals` |

<a id="download-commands"></a>

## 下载命令

```bash
# S&P 500 10-Q MD&A (~4-5 hours, rate-limited; writes 190 MB parquet)
uv run python data/equities/fundamentals/filings_download.py --form 10-Q --universe sp500 --years 2017-2021

# S&P 100 10-K full text (~1 hour for 2020-2025; writes ~40 MB)
uv run python data/equities/fundamentals/filings_download.py --form 10-K --universe sp100 --years 2020-2025

# S&P 100 8-K (event filings, lighter)
uv run python data/equities/fundamentals/filings_download.py --form 8-K --universe sp100 --years 2024-2025

# Smoke tests
uv run python data/equities/fundamentals/filings_download.py --form 10-Q --universe sp500 --sample 20
uv run python data/equities/fundamentals/filings_download.py --form 10-K --universe sp100 --sample 5

# XBRL fundamentals (20 large-cap CIKs × 2022-2024, ~2-3 min)
uv run python data/equities/fundamentals/xbrl_download.py
uv run python data/equities/fundamentals/xbrl_download.py --years 2020,2021,2022,2023,2024 \
    --concepts Assets,Revenues,NetIncomeLoss
uv run python data/equities/fundamentals/xbrl_download.py --ciks 320193
```

<!-- ml4t-zh-fence:04d1a9c1033d6f7a -->
**代码注释（中文对照）**

- 第 1 行：标普 500 公司 10-Q 的 MD&A（受请求限流影响，约需 4-5 小时，生成 190 MB 的 Parquet 文件）
- 第 4 行：标普 100 公司 10-K 全文（下载 2020-2025 年数据约需 1 小时，生成约 40 MB 的文件）
- 第 7 行：标普 100 公司的 8-K 重大事项报告（数据量较小）
- 第 10 行：基本功能检查
- 第 14 行：XBRL 基本面数据（20 家大盘公司的 CIK，2022-2024 年，约 2-3 分钟）
<!-- /ml4t-zh-fence -->

若下载中断，可用 `filings_download.py` 的 `--resume` 参数续传。

<a id="directory-layout"></a>

## 目录结构

先按申报表类型分目录，每个数据集都位于 `fundamentals/{form}/` 下。

```
$ML4T_DATA_PATH/equities/fundamentals/
├── 10k/
│   └── sp100/
│       ├── {TICKER}/{YEAR}.parquet          # Per-filing text
│       └── reference/
│           └── all_10k_filings.parquet      # Aggregate for fast bulk loading
├── 10q/
│   └── sp500/
│       └── mda.parquet                      # 10-Q MD&A aggregate (all tickers)
├── 8k/
│   └── sp100/
│       ├── {TICKER}/{YEAR}.parquet
│       └── reference/
│           └── all_8k_filings.parquet
└── xbrl/
    ├── fundamentals.parquet                 # CIK × quarter × concept panel
    └── filing_dates/CIK{cik}.parquet        # Per-CIK accession → filing_date, form cache
```

<!-- ml4t-zh-fence:c36b8d7444b20257 -->
**围栏内容（中文对照）**

```text
$ML4T_DATA_PATH/equities/fundamentals/
├── 10k/
│   └── sp100/
│       ├── {TICKER}/{YEAR}.parquet          # 按申报文件分别保存的文本
│       └── reference/
│           └── all_10k_filings.parquet      # 为快速批量加载而汇总
├── 10q/
│   └── sp500/
│       └── mda.parquet                      # 汇总所有股票代码的 10-Q MD&A
├── 8k/
│   └── sp100/
│       ├── {TICKER}/{YEAR}.parquet
│       └── reference/
│           └── all_8k_filings.parquet
└── xbrl/
    ├── fundamentals.parquet                 # CIK × 季度 × 财务概念面板
    └── filing_dates/CIK{cik}.parquet        # 按 CIK 缓存申报受理编号对应的 filing_date 和表格类型
```
<!-- /ml4t-zh-fence -->

<a id="loading"></a>

## 加载

```python
from data import (
    load_sec_filings,
    load_sp500_10q_mda,
    load_sec_xbrl_fundamentals,
)

# Aggregate 10-K full text for S&P 100
tenk = load_sec_filings(form_type="10-K", universe="sp100",
                        symbols=["AAPL", "MSFT"], start_date="2022-01-01")

# 10-Q MD&A for S&P 500
mda = load_sp500_10q_mda(symbols=["AAPL"], start_date="2020-01-01")

# XBRL fundamentals panel (use announcement_date for PIT backtesting)
fundamentals = load_sec_xbrl_fundamentals(
    symbols=["AAPL", "MSFT"], years=[2023, 2024],
    concepts=["Assets", "Revenues"],
)
```

<!-- ml4t-zh-fence:617f43993ee2644c -->
**代码注释（中文对照）**

- 第 7 行：汇总标普 100 公司的 10-K 全文
- 第 11 行：标普 500 公司的 10-Q MD&A
- 第 14 行：XBRL 基本面面板（回测按当时可得的信息取值时使用 announcement_date）
<!-- /ml4t-zh-fence -->

若缺少必要文件，加载函数会抛出 `DataNotFoundError`，并给出生成相应文件所需的完整下载命令。

<a id="consumers"></a>

## 使用这些数据的示例

- **第 4 章笔记本 02**：浏览 SEC 申报文件（10-K 文本）。
- **第 4 章笔记本 04**：XBRL 基本面数据与双时态的时点查询（PIT）写法。
- **第 8 章笔记本 04**：结合基本面与宏观数据构建横截面特征。
- **第 10 章笔记本 09**：从 10-Q 的 MD&A 文本中提取信号。
- **第 22 章笔记本 01–05、08**：在标普 100 公司 10-K 文本上搭建检索增强生成流程。
- **第 23 章**：提取 8-K 事件、构建供应链知识图谱，以及相关 RAG 基准评估。
