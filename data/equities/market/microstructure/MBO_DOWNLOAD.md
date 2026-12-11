<a id="databento-mbo-download-manual"></a>

# 手动下载 Databento 逐订单数据（MBO）

第 3 章使用纳斯达克 TotalView-ITCH 行情源中 **NVDA** 的**逐订单（MBO）**数据，Databento 数据集代码为 `XNAS.ITCH`。原文在这里写的是一个交易周，下方实际指定的日期覆盖两个交易周。

获取这一小段数据时，建议**在 [Databento 下载中心](https://databento.com/portal/downloads)手动下载一次**。与准备 API 脚本相比，这样操作更简便，费用最多几美元。处理好的文件会在下载中心保留 30 天，其间可以重新下载。

如偏好 API 方式，可使用 [`mbo_download.py`](mbo_download.py)；相关说明见本文末尾。

---

<a id="what-you-need"></a>

## 所需条件

- 一个 Databento 账户。原文列出的新账户**免费额度为 $125**，足以覆盖这段数据的预计费用（**低于 $10**）。
- 在 `$ML4T_DATA_PATH/equities/market/microstructure/market_by_order/NVDA/` 下预留**约 1 GB**磁盘空间。

<a id="dataset-selection"></a>

## 选择数据集

| 字段 | 设置 |
| -------------------- | --------------------------- |
| 数据集 | `XNAS.ITCH` |
| 数据结构 | `mbo`（逐订单行情，Market by Order） |
| 标的代码 | `NVDA` |
| 代码体系／`stype` | `raw_symbol` |
| 开始日期 | `2024-11-04` |
| 结束日期 | `2024-11-15`（含当日） |
| 输出格式 | **Parquet**（`dbn.parquet`） |
| 压缩方式 | 不压缩或使用默认设置 |

共生成 10 个文件，每个交易日一个，分别对应 11 月 4-8 日及 11 月 11-15 日。

<a id="steps"></a>

## 操作步骤

1. 登录 Databento，打开**[下载中心（Download Center）](https://databento.com/portal/downloads)**。
2. 点击 **Get data**（获取数据）或 **New job**（新建任务），填写以下选项：
   - 数据集：`XNAS.ITCH`
   - 数据结构：`mbo`
   - 标的：`NVDA`（stype 选择 `raw_symbol`）
   - 日期范围：`2024-11-04` 至 `2024-11-15`
   - 输出格式：**Parquet**
3. 提交前查看费用估算。预计应**低于 $10**。
4. 提交任务。处理完成后文件会出现在下载中心，通常需几分钟。
5. 下载十个名为 `xnas-itch-YYYYMMDD.mbo.dbn.parquet` 的文件。

<a id="where-to-put-the-files"></a>

## 文件存放位置

将下载的文件直接放入以下目录：

```text
$ML4T_DATA_PATH/equities/market/microstructure/market_by_order/NVDA/
```

最终目录结构应如下所示：

```text
$ML4T_DATA_PATH/equities/market/microstructure/market_by_order/NVDA/
├── xnas-itch-20241104.mbo.dbn.parquet
├── xnas-itch-20241105.mbo.dbn.parquet
├── xnas-itch-20241106.mbo.dbn.parquet
├── xnas-itch-20241107.mbo.dbn.parquet
├── xnas-itch-20241108.mbo.dbn.parquet
├── xnas-itch-20241111.mbo.dbn.parquet
├── xnas-itch-20241112.mbo.dbn.parquet
├── xnas-itch-20241113.mbo.dbn.parquet
├── xnas-itch-20241114.mbo.dbn.parquet
└── xnas-itch-20241115.mbo.dbn.parquet
```

无须重命名或额外处理。加载函数按 `*.parquet` 匹配文件，Databento 提供的原始文件名可以直接使用。

<a id="verify"></a>

## 验证

在仓库根目录运行：

```bash
uv run python -c "
from data import load_mbo_data
files = load_mbo_data(symbols=['NVDA'], list_files=True)
print(f'{len(files)} file(s) found')
for f in files:
    print(' ', f.name)
"
```

应列出 10 个文件。可进一步查看第一行，检查字段是否符合预期：

```bash
uv run python -c "
import polars as pl
from data import load_mbo_data
files = load_mbo_data(symbols=['NVDA'], list_files=True)
df = pl.read_parquet(files[0])
print(df.shape, list(df.columns))
"
```

预期字段包括 `ts_event`、`action`、`side`、`price`、`size`、`order_id`、`flags` 和 `sequence`。单个交易日通常有 8-10 百万行。

如果下载中心的 30 天保留期限已过，可重新提交相同的任务，费用相同。

<a id="why-not-an-api-script-by-default"></a>

## 为什么默认选择手动下载

- 这次只需一个标的的十天数据。在下载中心提交一次任务，比设置 API 密钥和运行脚本更快。
- 文件会保留 30 天，因此部分下载失败时可以重新获取，无须重复计费。
- 环境中无须设置 `DATABENTO_API_KEY`。

<a id="api-alternative"></a>

## 通过 API 下载

如果已有 Databento API 密钥并希望自动下载，可使用 [`mbo_download.py`](mbo_download.py) 以程序方式完成相同的任务：

```bash
# Always estimate cost first
uv run python data/equities/market/microstructure/mbo_download.py --estimate-only

# Download (NVDA, Nov 2024 defaults)
uv run python data/equities/market/microstructure/mbo_download.py
```

<!-- ml4t-zh-fence:9da351522f91c24f -->
**代码注释（中文对照）**

- 第 1 行：务必先估算费用
- 第 4 行：下载数据（默认 NVDA，2024 年 11 月）
<!-- /ml4t-zh-fence -->

脚本写入相同的目标目录，生成的文件可以由加载函数直接读取。使用前须在 `.env` 中设置 `DATABENTO_API_KEY`。
