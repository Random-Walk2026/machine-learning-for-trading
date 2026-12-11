<a id="prediction-markets"></a>

# 预测市场

本目录提供来自 Kalshi（受美国商品期货交易委员会 CFTC 监管）和 Polymarket（链上市场）的事件结果概率数据。书中将事件合约作为另类资产，与股票、加密资产和期货一同研究。

<a id="datasets"></a>

## 数据集

| 交易场所 | 频率 | 覆盖范围 | 加载函数 |
| --- | --- | --- | --- |
| Kalshi | 每日 OHLCV | 2021 年至今 | `load_kalshi` |
| Polymarket | 每日 OHLCV | 2020 年至今 | `load_polymarket` |

<a id="download"></a>

## 下载

```bash
# Both venues (~2 minutes, no API key)
uv run python data/prediction_markets/download.py

# Individual
uv run python data/prediction_markets/download.py --provider kalshi
uv run python data/prediction_markets/download.py --provider polymarket
```

<!-- ml4t-zh-fence:0f074008b0c76c40 -->
**代码注释（中文对照）**

- 第 1 行：两个场所一起下载（约 2 分钟，无须 API 密钥）
- 第 4 行：按场所分别下载
<!-- /ml4t-zh-fence -->

<a id="coverage-levers"></a>

### 调整下载范围

默认值位于 [`config.yaml`](config.yaml)。如只想更改本次运行的设置，可直接传入以下参数：

| 参数 | 适用范围 | 作用 |
| --- | --- | --- |
| `--start-date YYYY-MM-DD` | 两个平台 | 指定时间窗口的起点，覆盖 `start` |
| `--end-date YYYY-MM-DD` | 两个平台 | 指定时间窗口的终点，覆盖 `end` |
| `--max-markets-per-category N` | Polymarket | 限制每个类别最终保留的市场数 |
| `--search-results-per-query N` | Polymarket | 指定每次查询检索多少条结果，之后才应用每个类别的上限 |
| `--categories crypto,economics` | Polymarket | 替换类别列表；每个类别都必须有相应的 `search_terms` 条目 |

```bash
# Wider window, deeper search, more markets per bucket
uv run python data/prediction_markets/download.py \
    --provider polymarket \
    --start-date 2025-01-01 --end-date 2026-12-31 \
    --max-markets-per-category 10 \
    --search-results-per-query 25
```

<!-- ml4t-zh-fence:5c4a51f3a3b8a2c3 -->
**代码注释（中文对照）**

- 第 1 行：扩大日期范围、增加查询深度，并提高每类保留的市场数
<!-- /ml4t-zh-fence -->

每次运行都会先打印实际采用的参数值。使用 `--dry-run` 可以查看计划下载的内容，无须向 API 发送请求。

<a id="files-produced"></a>

## 输出文件

```
$ML4T_DATA_PATH/prediction_markets/
├── kalshi_events.parquet                  # Event-level OHLCV
├── kalshi_events_profile.json             # Schema + summary stats
├── polymarket_events.parquet
├── polymarket_events_profile.json
└── prediction_markets_metadata.parquet    # Combined event metadata
```

<!-- ml4t-zh-fence:be7ca35ee1a035cd -->
**围栏内容（中文对照）**

```text
$ML4T_DATA_PATH/prediction_markets/
├── kalshi_events.parquet                  # 按事件记录的 OHLCV 行情
├── kalshi_events_profile.json             # 数据结构与汇总统计量
├── polymarket_events.parquet
├── polymarket_events_profile.json
└── prediction_markets_metadata.parquet    # 合并的事件元数据
```
<!-- /ml4t-zh-fence -->

<a id="loading"></a>

## 加载

```python
from data import load_kalshi, load_polymarket

kalshi = load_kalshi(start_date="2025-10-01")
polymarket = load_polymarket(symbols=["WILL-BITCOIN-HIT-150K-BY-JUNE-2026:YES"])
```

两个加载函数均可通过 `symbols`、`start_date` 和 `end_date` 过滤数据，并以标准结构 `(timestamp, symbol, open, high, low, close, volume)` 返回结果。Polymarket 还返回 `category` 列，内容是提供方给出的类别标签。

<a id="consumers"></a>

## 使用这些数据的示例

- 第 2 章的跨资产探索性数据分析演示如何把事件合约当作资产来研究。
- 第 6 章的预测市场案例研究事件结算时与资金费率型信号类似的阿尔法。

<a id="license--cost--size"></a>

## 许可、成本与文件大小

- **Kalshi** 提供公开的 REST 接口，获取历史 K 线无须 API 密钥。Kalshi 的开发者条款允许将数据用于个人研究（https://kalshi.com/developers/terms）。发表研究结果时请注明来源为“Kalshi”。
- **Polymarket** 提供公开的 Gamma/CLOB 接口，获取历史 K 线无须 API 密钥。Polymarket 的服务条款允许以只读方式进行研究（https://polymarket.com/terms-of-service）。发表研究结果时请注明来源为“Polymarket”。
- **磁盘占用**：两个交易平台的数据合计不到 2 MB，仅含历史 OHLCV 数据，不含订单簿快照。
- **运行时间**：完整刷新约需 2 分钟。

<a id="notes"></a>

## 说明

Kalshi 受 CFTC 监管，采用现金结算。按原文所述，Polymarket 在链上以稳定币结算，美国用户无法访问该平台。下载器不以交易者身份进行认证，只获取历史 K 线。
