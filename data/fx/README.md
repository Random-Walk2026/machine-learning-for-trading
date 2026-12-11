<a id="fx-pairs-oanda"></a>

# 外汇货币对（OANDA）

本数据集包含 20 个主要外汇货币对的日线和 4 小时行情，可用于研究汇率动量和套息交易，以及校准成本模型，例如比较主要货币对与交叉盘的买卖价差和市场冲击。

<a id="dataset"></a>

## 数据集

- **来源**：OANDA REST v20 API（生产环境接口）。
- **覆盖时间**：日线历史回补自 2011-01-01 延续至今；4 小时行情自 2015 年起。
- **货币对**：共 20 个，包括 4 个主要货币对、3 个商品货币对和 13 个交叉盘。
- **磁盘占用**：合计约 22 MB，其中日线 Parquet 约 1.5 MB，4h Parquet 约 8.6 MB，此外还有按货币对建立的 Hive 分区。
- **运行时间**：刷新日线约需 3-5 分钟，刷新 4 小时行情约需 10-15 分钟（OANDA 请求上限为每分钟 120 次）。
- **API 密钥**：须提供 `OANDA_API_KEY`。可在 https://developer.oanda.com/ 注册免费模拟账户，也可以使用生产环境的凭据。
- **许可与署名**：OANDA API 条款允许将数据用于个人与教育用途（https://www.oanda.com/legal/api-terms-of-service）。不得再分发原始时间序列，可以发布收益率、特征或模型输出等衍生分析。

<a id="pairs"></a>

## 货币对列表

| 分组 | 货币对 |
| --------- | ---------------------------------------------------------------------------------------------------- |
| 主要货币对 | EUR_USD, GBP_USD, USD_JPY, USD_CHF |
| 商品货币对 | AUD_USD, USD_CAD, NZD_USD |
| 交叉盘 | EUR_GBP, EUR_JPY, EUR_CHF, EUR_CAD, EUR_AUD, GBP_JPY, GBP_CHF, GBP_AUD, AUD_JPY, CHF_JPY, CAD_JPY, NZD_JPY, AUD_NZD |

<a id="download"></a>

## 下载

```bash
uv run python data/fx/market/download.py              # full refresh (daily + 4h)
uv run python data/fx/market/download.py --dry-run    # plan only
```

<!-- ml4t-zh-fence:8989a6044a04eb3b -->
**代码注释（中文对照）**

- 第 1 行：完整刷新（日线和 4h 行情）
- 第 2 行：仅查看下载计划
<!-- /ml4t-zh-fence -->

输出位于 `$ML4T_DATA_PATH/fx/`，结构如下：

```
daily.parquet                 # consolidated daily bars (loader target for frequency="daily")
4h.parquet                    # consolidated 4-hour bars (loader target for frequency="4h")
fx_dictionary.parquet         # pair metadata (base/quote, group, OANDA instrument code)
ohlcv_daily/symbol=<PAIR>/data.parquet     # hive-partitioned per-symbol daily bars (provider-native)
ohlcv_4h/symbol=<PAIR>/data.parquet        # hive-partitioned per-symbol 4h bars
config.yaml                   # pair list + date range + API endpoint config
```

<!-- ml4t-zh-fence:16b80a2adb3bed93 -->
**围栏内容（中文对照）**

```text
daily.parquet                 # 汇总后的日线（frequency="daily" 时加载函数读取此文件）
4h.parquet                    # 汇总后的 4 小时行情（frequency="4h" 时加载函数读取此文件）
fx_dictionary.parquet         # 货币对元数据（基准货币、报价货币、分组及 OANDA 工具代码）
ohlcv_daily/symbol=<PAIR>/data.parquet     # 按货币对作 Hive 分区的日线（数据提供方的原生格式）
ohlcv_4h/symbol=<PAIR>/data.parquet        # 按货币对作 Hive 分区的 4h 行情
config.yaml                   # 货币对列表、日期范围及 API 接口配置
```
<!-- /ml4t-zh-fence -->

`load_fx_pairs()` 读取根目录中汇总好的 Parquet 文件。按货币对建立的 Hive 分区会保留，用于增量更新，也便于单独探索某个货币对。

<a id="loading"></a>

## 加载

```python
from data import load_fx_pairs

df = load_fx_pairs()                              # 4-hour bars (default)
df = load_fx_pairs(frequency="daily")
df = load_fx_pairs(pairs=["EUR_USD", "GBP_USD"])
df = load_fx_pairs(start_date="2020-01-01", end_date="2023-12-31")
```

<!-- ml4t-zh-fence:67043b1606cc349c -->
**代码注释（中文对照）**

- 第 3 行：4 小时行情（默认）
<!-- /ml4t-zh-fence -->

标准字段如下：

| 列名 | 类型 | 说明 |
| ----------- | -------- | --------------------------- |
| `symbol` | String | 货币对，例如 `EUR_USD` |
| `timestamp` | Datetime | 行情记录的时间戳（UTC） |
| `open` | Float | 期初价格（买卖报价中点） |
| `high` | Float | 最高价 |
| `low` | Float | 最低价 |
| `close` | Float | 期末价格 |
| `volume` | Int | 报价跳动次数（tick 成交量） |

<a id="consumers"></a>

## 使用该数据的示例

- **第 2 章**：`12_fx_pairs_eda.py`。
- **第 7 章**：`01_data_quality_diagnostics.py`。
- **第 16 章的验证代码**：`validation/weights.py`。
- **第 18 章**：`01_cost_taxonomy.py`、`02_spread_estimation.py`、`03_market_impact_calibration.py`。
- **`case_studies/fx_pairs/`**：从 `01_feasibility_analysis.py` 到 `19_strategy_analysis.py` 的完整研究流程。
