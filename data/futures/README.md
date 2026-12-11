<a id="cme-futures-databento"></a>

# CME 期货（Databento）

这套数据覆盖 30 个 CME 期货品种。每个品种都有近月连续合约以及后面两个到期月份的合约序列，同时提供日线和小时线，可用于期限结构分析、持有收益策略和 `cme_futures` 案例研究。

<a id="dataset"></a>

## 数据集

- **来源**：通过 Databento 获取 CME 的 `GLBX.MDP3` 数据集。
- **覆盖范围**：2011-01-01 至今，提供小时级 OHLCV 数据及由其汇总的日线数据。
- **品种**：共 30 个，涵盖股指、能源、金属、谷物、软商品、利率和货币。
- **到期序列**：每个品种均提供 V0（近月）、V1 和 V2。
- **磁盘占用**：合计约 400 MB，包括按 Hive 方式分区的小时数据和汇总后的日线数据。
- **运行时间**：完整刷新约需 20–40 分钟。Databento API 响应很快，瓶颈在于下载的数据量，而非请求频率限制。
- **API 密钥**：须提供 `DATABENTO_API_KEY`。
- **费用**：每个品种每年约 $0.05–0.10。完整刷新 30 个品种 × 15 年的数据约需 $20–50。**务必**先运行 `--estimate-only` 估价。Databento 新账户可获 $125 免费额度，足以下载默认的 ES、NQ 和 CL 演示子集，但不足以全量下载。（译注：原文所列的全量刷新费用 $20–50 低于 $125，与其关于额度不足的说法矛盾。）
- **许可与署名**：Databento 标准许可允许个人研究和分析。禁止将原始时间序列作为产品再分发，可以分发衍生分析结果。详见 https://databento.com/terms。

<a id="products"></a>

## 品种

| 类别 | 品种代码（30 个） |
| ------------- | --------------------------------------------------------- |
| 股指 | ES, NQ, RTY, YM |
| 能源 | CL, NG, RB, HO, BZ |
| 金属 | GC, SI, HG, PL |
| 谷物 | ZC, ZW, ZS, ZM, ZL, ZO |
| 软商品 | KC, CT, SB, CC, OJ |
| 利率 | ZB, ZN, ZF, ZT |
| 货币 | 6E, 6J |

<a id="download"></a>

## 下载

```bash
# === Market (Databento — paid, always estimate cost first) ===

uv run python data/futures/market/download.py --estimate-only

uv run python data/futures/market/download.py                        # full
uv run python data/futures/market/download.py --product ES --product NQ
uv run python data/futures/market/download.py --start-date 2020-01-01 --end-date 2023-12-31

# Individual contracts (ES and CL), needed by 06_futures_continuous to
# reconstruct the roll. download.py fetches only the continuous series, which
# have already been rolled, so the roll cannot be taught from them.

uv run python data/futures/market/databento_individual.py --estimate
uv run python data/futures/market/databento_individual.py              # ES and CL
uv run python data/futures/market/databento_individual.py --product ES

# Their contract definitions (symbol, expiration, multiplier, tick size), one
# snapshot a year; 06_futures_continuous reads the expirations. A few cents.

uv run python data/futures/market/databento_individual.py --definitions --estimate
uv run python data/futures/market/databento_individual.py --definitions

# === Positioning (CFTC CoT — free, weekly) ===

uv run python data/futures/positioning/cot_download.py               # all products, 2020-current
uv run python data/futures/positioning/cot_download.py --products ES,NQ,CL,GC --start-year 2010
```

<!-- ml4t-zh-fence:328ebaa2e7d74c05 -->
**代码注释（中文对照）**

- 第 1 行：=== 市场行情（Databento，收费；务必先估算费用）===
- 第 5 行：完整下载
- 第 9 行：以下为单个到期月份的合约（ES 和 CL），供 06_futures_continuous 用于
- 第 10 行：重建换月过程。download.py 只获取连续合约序列，而其中的换月
- 第 11 行：已经完成，无法通过它们演示换月步骤。
- 第 14 行：ES 和 CL 两个品种
- 第 17 行：相应的合约定义（代码、到期日、乘数、最小变动价位），每年取一次
- 第 18 行：快照；06_futures_continuous 读取其中的到期日。费用为几美分。
- 第 23 行：=== 持仓（CFTC CoT，免费，每周更新）===
- 第 25 行：全部产品，从 2020 年至今
<!-- /ml4t-zh-fence -->

输出位于 `$ML4T_DATA_PATH/futures/`，布局如下：

```
market/
├── continuous/
│   ├── hourly/product=<PROD>/year=<YYYY>/data.parquet   # raw from Databento
│   └── daily/continuous_daily.parquet                   # session-aligned daily
├── individual/{PRODUCT}/data.parquet                    # individual contract roll demo
├── contract_definitions.parquet                         # expirations of the individual contracts
└── config.yaml                                          # product list, tenors, Databento codes
positioning/
└── cot/{PRODUCT}.parquet                                # CFTC Commitment of Traders
```

<!-- ml4t-zh-fence:25e3538cde210c0b -->
**围栏内容（中文对照）**

```text
market/
├── continuous/
│   ├── hourly/product=<PROD>/year=<YYYY>/data.parquet   # 来自 Databento 的原始数据
│   └── daily/continuous_daily.parquet                   # 按交易时段对齐的日线
├── individual/{PRODUCT}/data.parquet                    # 使用单个到期合约进行换月的演示
├── contract_definitions.parquet                         # 各个合约的到期日
└── config.yaml                                          # 品种列表、到期序列和 Databento 代码
positioning/
└── cot/{PRODUCT}.parquet                                # CFTC 交易商持仓报告
```
<!-- /ml4t-zh-fence -->

<a id="cftc-commitment-of-traders-free"></a>

## CFTC 交易商持仓报告（免费）

每周按交易商类别提供一次持仓快照。持仓日期为周二，于周五发布。第 4 章笔记本 10 用这些数据构建情绪和持仓特征。

```python
from data.futures.loader import load_cot

df = load_cot(products=["ES"], start_date="2020-01-01", end_date="2024-12-31")
df = load_cot()  # everything available locally
```

<!-- ml4t-zh-fence:4683d89ac4607832 -->
**代码注释（中文对照）**

- 第 4 行：所有本地可用数据
<!-- /ml4t-zh-fence -->

字段包括 `product`、`report_type`、`report_date`、`open_interest`，以及各类交易商的多头、空头和净持仓。金融期货使用 `dealer_*`、`asset_mgr_*`、`lev_money_*`，商品期货使用 `commercial_*`、`managed_money_*`、`swap_*`。

<a id="loading"></a>

## 加载

```python
from data import load_cme_futures

df = load_cme_futures()                              # daily, all products, front + 2 tenors
df = load_cme_futures(frequency="hourly")            # hourly panel
df = load_cme_futures(products=["ES", "NQ", "CL"])
df = load_cme_futures(tenors=[0])                    # front month only
```

<!-- ml4t-zh-fence:dd96c775d6cba3ce -->
**代码注释（中文对照）**

- 第 3 行：日线，全部品种，近月及其后 2 个到期月份
- 第 4 行：小时面板
- 第 6 行：仅近月合约
<!-- /ml4t-zh-fence -->

按本书数据命名约定，CME 品种使用 `product`，而非 `symbol`。标准字段如下：

| 列名 | 类型 | 说明 |
| ----------- | -------- | ------------------------------------- |
| `product` | String | CME 品种代码，例如 ES |
| `tenor` | Int | 0 表示近月，1 表示下一个到期月份，2 表示再下一个 |
| `timestamp` | Datetime | 行情记录的时间戳（日线或小时线） |
| `open` | Float | 开盘价 |
| `high` | Float | 最高价 |
| `low` | Float | 最低价 |
| `close` | Float | 收盘价 |
| `volume` | Int | 成交量 |

<a id="consumers"></a>

## 使用这些数据的示例

- **第 2 章**：`05_futures_session_aggregation.py`、`06_cme_futures_eda.py`。
- **第 6 章**：`03_cme_futures_setup.py`（定义持有收益策略）。
- **第 12–17 章**：模型构建与回测。
- **`case_studies/cme_futures/`**：从 `01_feasibility_analysis.py` 至 `17_strategy_analysis.py` 的完整流程。
