<a id="equity-positioning-13f--form-4"></a>

# 股票持仓与交易披露：13F 和 Form 4

这些 SEC 监管申报记录的是单只股票的**持仓情况**与**内部人交易活动**。原说明将这些 SEC EDGAR 数据列为公有领域。下载时应使用能说明请求者身份的 `User-Agent`，并遵守每秒 10 次请求的上限；本目录的下载器会自动处理。

<a id="datasets"></a>

## 数据集

| 数据集 | 申报表 | 覆盖范围 | 脚本 | 加载方式 |
| --- | --- | --- | --- | --- |
| 机构持仓 | 13F | 选定的 10 家投资管理机构（按 CIK 获取）或所有机构（批量获取） | `13f_download.py` | `load_institutional_holdings_13f`、`load_13f_stock_features`、`load_13f_edges`、`load_13f_bulk_holdings` |
| 内部人交易 | Form 4 | 用户选定的股票代码 | `form4_download.py` | 原始 XML，使用 `pathlib` 直接读取（见第 4 章笔记本 03） |

<a id="download-commands"></a>

## 下载命令

```bash
# === 13F (institutional holdings) ===

# per-cik (default): 10 curated managers, 4 most recent 13F-HR filings each
uv run python data/equities/positioning/13f_download.py
uv run python data/equities/positioning/13f_download.py --num-filings 8
uv run python data/equities/positioning/13f_download.py --max-institutions 3

# bulk: one or more quarterly filing windows (SEC's own labels)
uv run python data/equities/positioning/13f_download.py --mode bulk --quarters 2024Q3
uv run python data/equities/positioning/13f_download.py --mode bulk --quarters 2024Q2,2024Q3

# === Form 4 (insider transactions) ===

uv run python data/equities/positioning/form4_download.py --ticker TSLA --count 20
uv run python data/equities/positioning/form4_download.py --ticker TSLA,AAPL,MSFT --count 10
```

<!-- ml4t-zh-fence:c054eec520f98b07 -->
**代码注释（中文对照）**

- 第 1 行：=== 13F（机构持仓）===
- 第 3 行：按 CIK 下载（默认）：选定的 10 家投资管理机构，每家最近 4 份 13F-HR 申报
- 第 8 行：批量模式：选择一个或多个季度申报窗口（使用 SEC 的季度标记）
- 第 12 行：=== Form 4（内部人交易）===
<!-- /ml4t-zh-fence -->

<a id="directory-layout"></a>

## 目录结构

```
$ML4T_DATA_PATH/equities/positioning/
├── 13f/
│   ├── institutional_holdings.parquet       # per-cik: raw holdings (10 curated managers)
│   ├── institution_stock_edges.parquet      # per-cik: institution → stock edges
│   ├── stock_features.parquet               # per-cik: stock-level features
│   ├── coownership_matrix.npy               # per-cik: stock × stock similarity
│   ├── coownership_stocks.txt               # per-cik: row/col CUSIPs
│   └── bulk/
│       └── {YYYYQN}/
│           ├── institutional_holdings.parquet   # bulk: full-window universe (~3M rows)
│           └── bulk_13f.zip                     # cached raw SEC zip
└── form4/
    └── {TICKER}/{accession}.xml             # Raw Form 4 insider filings
```

<!-- ml4t-zh-fence:5b3fb01a32b09c6c -->
**围栏内容（中文对照）**

```text
$ML4T_DATA_PATH/equities/positioning/
├── 13f/
│   ├── institutional_holdings.parquet       # 按机构的 CIK 获取申报：原始持仓（选定的 10 家投资管理机构）
│   ├── institution_stock_edges.parquet      # 按机构的 CIK 获取申报：从机构指向股票的持股关系边
│   ├── stock_features.parquet               # 按机构的 CIK 获取申报：股票层面的特征
│   ├── coownership_matrix.npy               # 按机构的 CIK 获取申报：股票之间两两相似度
│   ├── coownership_stocks.txt               # 按机构的 CIK 获取申报：矩阵行列对应的 CUSIP 证券标识符
│   └── bulk/
│       └── {YYYYQN}/
│           ├── institutional_holdings.parquet   # 批量模式：整个申报窗口中的全部标的（约 3M 行）
│           └── bulk_13f.zip                     # 缓存的 SEC 原始 ZIP 压缩包
└── form4/
    └── {TICKER}/{accession}.xml             # 原始 Form 4 内部人申报
```
<!-- /ml4t-zh-fence -->

<a id="loading"></a>

## 加载

```python
from data import (
    load_institutional_holdings_13f,
    load_13f_stock_features,
    load_13f_edges,
    load_13f_bulk_holdings,
)

# 13F per-cik (curated managers)
holdings = load_institutional_holdings_13f(start_date="2024-01-01")
features = load_13f_stock_features()
edges = load_13f_edges()

# 13F bulk (full universe, one quarter)
q3_2024 = load_13f_bulk_holdings("2024Q3")
```

<!-- ml4t-zh-fence:a5f4a634379dbb3b -->
**代码注释（中文对照）**

- 第 8 行：按 CIK 读取 13F（选定的投资管理机构）
- 第 13 行：批量读取 13F（一个季度的全部机构）
<!-- /ml4t-zh-fence -->

持仓数据同时保留 SEC 的两个日期。`report_date` 是季末持仓的所属日期，`filing_date` 是这份申报实际对外公开的日期。

<a id="consumers"></a>

## 使用这些数据的示例

- **第 4 章笔记本 03**：解析 Form 4 内部人交易记录。
- **第 4 章笔记本 05**：通过 `--mode bulk` 分析全部机构的 13F 持仓。
- **第 10 章笔记本 02**：从 13F 持仓学习资产的嵌入表示。
- **第 22 章笔记本 07**：构建机构持股图谱和交易拥挤度信号。
- **第 23 章**：`09_knowledge_graph_features`、`05_institutional_holdings_kg`、`04_rag_comparison_benchmark`。
