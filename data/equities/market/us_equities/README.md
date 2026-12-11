<a id="us-equities-nasdaq-data-link-wiki-prices"></a>

# 美国股票（NASDAQ Data Link 的 WIKI 行情）

这套数据覆盖约 3,200 家美国公司，记录 1962-01-02 至 2018-03-27 的开盘价、最高价、最低价、收盘价和成交量（OHLCV）。它包含已退市的发行人，避免了只保留存续公司带来的幸存者偏差。NASDAQ Data Link 已于 2018 年 3 月停止更新，数据集已冻结，因此下载器只需写入一次，之后无须重复获取。

<a id="dataset"></a>

## 数据集

- **来源**：NASDAQ Data Link（原 Quandl）的 `WIKI/PRICES`
- **覆盖范围**：1962-01-02 至 2018-03-27 的每日 OHLCV，约 3,199 个美国股票代码
- **磁盘占用**：Parquet 文件约 650 MB
- **获取方式**：持有 NASDAQ Data Link API 密钥即可免费获取（https://data.nasdaq.com/sign-up）
- **标准字段**：`symbol`、`timestamp`（Date 类型）、`open`、`high`、`low`、`close`、`volume`、`adj_close` 等

<a id="download"></a>

## 下载

```bash
# One-off: ~several minutes, 650 MB
uv run python data/equities/market/us_equities/download.py

# Preview without hitting the API
uv run python data/equities/market/us_equities/download.py --dry-run

# Re-download even if the parquet is already on disk
uv run python data/equities/market/us_equities/download.py --force
```

<!-- ml4t-zh-fence:6a96ee2bb5952d78 -->
**代码注释（中文对照）**

- 第 1 行：一次性下载，约需几分钟，650 MB
- 第 4 行：预览下载计划，不发送 API 请求
- 第 7 行：即使磁盘上已有 Parquet 文件也重新下载
<!-- /ml4t-zh-fence -->

按以下顺序查找 API 密钥，找到第一项后即采用：

1. 命令行参数 `--api-key <key>`
2. 环境变量 `QUANDL_API_KEY`
3. 环境变量 `NASDAQ_DATA_LINK_API_KEY`
4. 仓库根目录的 `.env` 文件中的同名变量

输出文件为 `$ML4T_DATA_PATH/equities/us_equities/us_equities.parquet`。

<a id="loading"></a>

## 加载

```python
from data import load_us_equities

df = load_us_equities()                        # full universe
df = load_us_equities(symbols=["AAPL", "MSFT"])
df = load_us_equities(start_date="2000-01-01", end_date="2010-12-31")
df = load_us_equities(max_symbols=50)          # random 50 for prototyping
```

<!-- ml4t-zh-fence:12ac10b671bb2006 -->
**代码注释（中文对照）**

- 第 3 行：完整股票池
- 第 6 行：为开发原型随机选取 50 只股票
<!-- /ml4t-zh-fence -->

若 Parquet 文件缺失，加载函数会抛出 `DataNotFoundError`，并给出所需的完整下载命令。

<a id="consumers"></a>

## 使用该数据的示例

- `case_studies/us_equities_panel/` 是针对这一股票池的专门案例，覆盖第 7 章至第 20 章的研究流程。
- 第 2 章的探索性数据分析笔记本 `01_us_equities_eda.py` 检查了数据覆盖情况。
- 其他需要长期美国股市历史、并要求样本包含退市股票的章节，也可使用这套数据。
