<a id="crypto-perpetuals--premium-index-binance"></a>

# 加密资产永续合约与溢价指数（币安）

本数据集涵盖 20 种主要加密资产永续合约，提供 1 小时频率的开盘价、最高价、最低价、收盘价和成交量（OHLCV），以及每 8 小时的溢价指数。现货与永续合约之间的基差（以溢价指数衡量）驱动资金费的收付。第 12 章和第 17 章的资金费率套利案例以这套数据为基础。

<a id="dataset"></a>

## 数据集

- **来源**：币安以 USDT 作保证金的期货市场，使用公开行情 REST 接口（`/fapi/v1/klines`、`/fapi/v1/premiumIndexKlines`）。
- **覆盖时间**：2021-01-01 至今。
- **标的**：20 种永续合约，按主题分为主流币、DeFi 和一层公链。
- **磁盘占用**：约 37 MB，包含永续合约行情与溢价数据，按 Hive 方式分区，另有合并后的 Parquet 文件。
- **运行时间**：完整刷新约需 8-12 分钟（20 个标的的 1 小时行情；币安的请求权重上限为每分钟 2400）。
- **API 密钥**：使用公开接口，无须密钥，详见 https://developers.binance.com/docs/derivatives/usds-margined-futures.
- **许可与署名**：根据币安 API 条款，公开行情可免费用于个人研究（https://www.binance.com/en/support/announcement/binance-api-terms-and-conditions-edff9a85aff24eb6afbe15fbe7cc5c47）。不得把原始 OHLCV 数据作为产品再分发，可以发布基于这些数据的衍生分析。

<a id="symbols"></a>

## 标的代码

| 分组 | 标的代码（20 个） |
| -------- | ---------------------------------------------------------------------------- |
| 主流币 | BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT, XRPUSDT, DOGEUSDT, ADAUSDT, AVAXUSDT, DOTUSDT, MATICUSDT |
| 去中心化金融（DeFi） | LINKUSDT, UNIUSDT, AAVEUSDT, MKRUSDT, COMPUSDT |
| 一层公链（Layer-1） | ATOMUSDT, NEARUSDT, APTUSDT, SUIUSDT, INJUSDT |

<a id="download"></a>

## 下载

```bash
uv run python data/crypto/market/download.py              # perps + premium index
uv run python data/crypto/market/download.py --dry-run    # plan only
```

<!-- ml4t-zh-fence:9f471e40ac97441e -->
**代码注释（中文对照）**

- 第 1 行：永续合约行情与溢价指数
- 第 2 行：仅查看下载计划
<!-- /ml4t-zh-fence -->

`$ML4T_DATA_PATH/crypto/` 下的输出结构如下：

```
perps_1h.parquet                           # consolidated 1-hour OHLCV (loader target)
premium_index_8h.parquet                   # consolidated 8-hour premium index (loader target)
ohlcv_1h/symbol=<SYM>/data.parquet         # hive-partitioned per-symbol 1h OHLCV
premium_index/symbol=<SYM>/data.parquet    # hive-partitioned per-symbol premium index
crypto_dictionary.parquet                  # symbol metadata (base, group, listing date)
perps_1h_profile.json                      # summary statistics
premium_index_8h_profile.json
config.yaml                                # symbol list + date range + API endpoint config
```

<!-- ml4t-zh-fence:9ab4acfea1685f46 -->
**围栏内容（中文对照）**

```text
perps_1h.parquet                           # 合并后的 1 小时 OHLCV 数据（加载函数读取此文件）
premium_index_8h.parquet                   # 合并后的 8 小时溢价指数（加载函数读取此文件）
ohlcv_1h/symbol=<SYM>/data.parquet         # 按合约代码作 Hive 分区的 1h OHLCV 数据
premium_index/symbol=<SYM>/data.parquet    # 按合约代码作 Hive 分区的溢价指数
crypto_dictionary.parquet                  # 合约元数据（基础资产、分组、上市日期）
perps_1h_profile.json                      # 汇总统计量
premium_index_8h_profile.json
config.yaml                                # 标的列表、日期范围及 API 接口配置
```
<!-- /ml4t-zh-fence -->

<a id="loading"></a>

## 加载

```python
from data import load_crypto_perps, load_crypto_premium

ohlcv = load_crypto_perps()                                    # all 20, 1-hour bars
ohlcv = load_crypto_perps(symbols=["BTCUSDT", "ETHUSDT"])
ohlcv = load_crypto_perps(start_date="2024-01-01")

premium = load_crypto_premium()                                # all 20, 8-hour premium
premium = load_crypto_premium(symbols=["BTCUSDT"])
```

<!-- ml4t-zh-fence:0b5a67f200676bb5 -->
**代码注释（中文对照）**

- 第 3 行：全部 20 个合约的 1 小时行情
- 第 7 行：全部 20 个合约的 8 小时溢价数据
<!-- /ml4t-zh-fence -->

两类数据的标准字段如下。

<a id="perpetual-ohlcv"></a>

### 永续合约 OHLCV 行情

| 列名 | 类型 | 含义 |
| ----------- | -------- | ----------------------- |
| `symbol` | String | 永续合约代码 |
| `timestamp` | Datetime | 行情记录的时间戳（UTC） |
| `open` | Float | 开盘价 |
| `high` | Float | 最高价 |
| `low` | Float | 最低价 |
| `close` | Float | 收盘价 |
| `volume` | Float | 成交量 |

<a id="premium-index"></a>

### 溢价指数

| 列名 | 类型 | 含义 |
| ---------------------- | -------- | ------------------------------- |
| `symbol` | String | 永续合约代码 |
| `timestamp` | Datetime | 资金费结算时间戳（UTC） |
| `premium_index_open` | Float | 资金费周期开始时的溢价指数 |
| `premium_index_high` | Float | 周期内溢价指数的最高值 |
| `premium_index_low` | Float | 周期内溢价指数的最低值 |
| `premium_index_close` | Float | 资金费周期结束时的溢价指数 |

<a id="consumers"></a>

## 使用该数据的示例

- **第 2 章**：`10_crypto_premium_eda.py`。
- **第 6 章**：`02_crypto_premium_setup.py`（策略定义）。
- **第 8 章**：`04_fundamentals_macro_calendar.py`、`07_event_studies.py`。
- **第 12 章**：`01_funding_rate_alpha.py`。
- **第 16 章**：`04_single_asset_ml4t_backtest.py`、`09_performance_reporting.py`。
- **`case_studies/crypto_perps_funding/`**：完整的资金费率套利研究流程（从 `01_feasibility_analysis.py` 到 `19_strategy_analysis.py`）。
