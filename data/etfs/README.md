<a id="etf-universe-yahoo-finance"></a>

# ETF 标的池（雅虎财经）

这里收录 100 只 ETF，分属九个主题类别，覆盖多种市场和资产。第 6 章的动量策略，以及贯穿第 11–20 章的 ETF 案例，都以这一组标的为研究对象。每日开盘价、最高价、最低价、收盘价和成交量（OHLCV）可追溯至 2006 年。

<a id="dataset"></a>

## 数据集

- **来源**：通过 Python 软件包 `yfinance` 获取雅虎财经（Yahoo Finance）的数据。
- **覆盖范围**：自 2006-01-01 至今的每日 OHLCV。
- **标的**：9 类，共 100 只 ETF。
- **磁盘占用**：约 29 MB。
- **运行时间**：完整刷新约需 2-3 分钟。yfinance 调用雅虎财经的公开接口，并对请求频率作少量限制。
- **API 密钥**：无须提供。
- **许可与署名**：雅虎财经数据可免费用于个人及教育用途（https://policies.yahoo.com/us/en/yahoo/terms/index.htm）。原始 OHLCV 数据不得再分发，可以发布衍生分析，例如收益率、特征和模型输出。发表结果时请注明数据来源为 Yahoo Finance。

<a id="categories"></a>

## 标的分类

| 类别 | 数量 | 标的代码 |
| ------------------------ | ----- | ------------------------------------------------------------------------------------------------ |
| 美国股票：宽基 | 10 | SPY, QQQ, IWM, DIA, VTI, MDY, IJR, RSP, IVW, IVE |
| 美国股票：投资风格 | 10 | VTV, VUG, MTUM, QUAL, VLUE, USMV, DVY, SDY, VIG, SCHD |
| 美国行业 | 13 | XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY, XLRE, VNQ, IYR |
| 国际发达市场 | 18 | EFA, VEA, VGK, IEFA, ACWI, ACWX, EWJ, EWG, EWU, EWT, EWH, EWQ, EWL, EWN, EWI, EWP, EWC, EWA |
| 新兴市场 | 11 | EEM, VWO, IEMG, FXI, MCHI, EWZ, EWY, EWW, INDA, EZA, THD |
| 固定收益 | 15 | AGG, BND, BNDX, TLT, IEF, SHY, GOVT, BIL, LQD, VCSH, HYG, JNK, TIP, EMB, MUB |
| 大宗商品 | 9 | GLD, IAU, SLV, PPLT, USO, UNG, DBC, GSG, DBA |
| 专门行业与主题 | 10 | IBB, XBI, SMH, SOXX, KRE, XME, OIH, XRT, ITB, ITA |
| 货币 | 4 | UUP, FXE, FXY, FXB |

所有代码及各自的类别标签见 `config.yaml`。

<a id="download"></a>

## 下载

```bash
uv run python data/etfs/market/download.py              # all 100 ETFs
uv run python data/etfs/market/download.py --symbol SPY # single symbol
uv run python data/etfs/market/download.py --dry-run    # plan only
```

<!-- ml4t-zh-fence:f11d342e0563bbd7 -->
**代码注释（中文对照）**

- 第 1 行：全部 100 只 ETF
- 第 2 行：单个标的
- 第 3 行：仅查看下载计划
<!-- /ml4t-zh-fence -->

数据在 `$ML4T_DATA_PATH/etfs/market/` 下按如下方式存放：

```
etf_universe.parquet                    # consolidated 100-ETF daily OHLCV (loader target)
ohlcv_1d/ticker=<TICKER>/...            # hive-partitioned per-symbol bars (provider-native)
etf_universe_dictionary.parquet         # symbol metadata (symbol, group, description)
etf_universe_metadata.json              # dataset metadata (row counts, date span)
```

<!-- ml4t-zh-fence:4380f48745b36b9d -->
**围栏内容（中文对照）**

```text
etf_universe.parquet                    # 汇总全部 100 只 ETF 的每日 OHLCV（加载函数读取此文件）
ohlcv_1d/ticker=<TICKER>/...            # 按标的代码作 Hive 分区的行情（数据提供方的原生格式）
etf_universe_dictionary.parquet         # 标的元数据（代码、类别、说明）
etf_universe_metadata.json              # 数据集元数据（行数、日期范围）
```
<!-- /ml4t-zh-fence -->

<a id="loading"></a>

## 加载

```python
from data import load_etfs

df = load_etfs()                                             # all 100 ETFs
df = load_etfs(symbols=["SPY", "QQQ", "IWM"])
df = load_etfs(start_date="2020-01-01", end_date="2024-12-31")
```

<!-- ml4t-zh-fence:92d79640c9ec03b5 -->
**代码注释（中文对照）**

- 第 3 行：全部 100 只 ETF
<!-- /ml4t-zh-fence -->

标准字段如下：

| 列名 | 类型 | 含义 |
| ----------- | -------- | ------------- |
| `symbol` | String | ETF 代码 |
| `timestamp` | Date | 交易日期 |
| `open` | Float | 开盘价 |
| `high` | Float | 最高价 |
| `low` | Float | 最低价 |
| `close` | Float | 收盘价 |
| `volume` | Int | 成交量 |

<a id="consumers"></a>

## 使用该数据的示例

- **第 2 章**：`01_etf_eda.py`。
- **第 6 章**：`01_etfs_setup.py`（策略定义）。
- **第 8 章**：`01_price_volume_features.py`、`03_structural_cross_instrument_features.py`、`05_feature_selection.py`、`06_robustness_sensitivity.py`、`07_event_studies.py`。
- **第 16 章**：`06_framework_parity.py`、`09_performance_reporting.py`、`11_sharpe_ratio_inference.py`。
- **第 18 章**：`01_cost_taxonomy.py`、`03_market_impact_calibration.py`、`06_ml4t_execution_demo.py`。
- **`case_studies/etfs/`**：这是为读者准备的主要案例，含从 `01_feasibility_analysis.py` 到 `20_strategy_analysis.py` 的完整流程。
