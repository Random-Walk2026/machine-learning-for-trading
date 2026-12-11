<a id="equity-microstructure-data"></a>

# 股票市场微观结构数据

第 3 章“市场微观结构”及相关章节使用本目录的逐笔数据。四个来源彼此独立，记录的精细程度和获取成本各有不同。

| 数据集 | 数据粒度 | 来源 | 获取方式 | 磁盘占用 |
|---------|-------------|--------|--------|------|
| [逐笔成交与报价（TAQ）](#trade--quotes-taq) | 逐笔（成交及全美最佳买卖报价 NBBO） | AlgoSeek 精简数据 | 下载后解压，无须账户 | 67 MB |
| [逐订单行情（MBO）](#market-by-order-mbo) | 单笔订单 | Databento `XNAS.ITCH` | 收费，约 $5，原文指出免费额度可覆盖 | 约 1 GB |
| [纳斯达克 ITCH](#nasdaq-itch) | 包含全部消息的原始二进制流 | 纳斯达克公开 FTP | 免费 | 每日 4-6 GB |
| [IEX HIST](#iex-hist) | 逐笔（TOPS 或 DEEP） | IEX 公开数据 | 免费 | 每日 150 MB 至 10 GB |

各加载函数都位于 `data/equities/loader.py`。若缺少数据，它们会抛出 `DataNotFoundError`，同时给出可直接运行的下载命令。

<a id="trade--quotes-taq"></a>

## 逐笔成交与报价（TAQ）

AlgoSeek 的 TAQ 精简子集覆盖 AAPL 在 2020-03-13（压力事件前）和 2020-03-16（新冠疫情期间的市场暴跌）这两天的数据。文件保留原有 Hive 分区结构，所以可以使用与完整商业数据相同的加载函数。

| 属性 | 说明 |
|----------|-------|
| **来源** | AlgoSeek，<https://algoseek.com/ml-for-trading/>，无须账户或 API 密钥 |
| **频率** | 逐笔，即每笔成交及 NBBO 报价事件 |
| **日期** | 2020-03-13、2020-03-16 |
| **标的** | AAPL |
| **行数** | 共 21,284,141 个事件，两天分别为 13,651,726 和 7,632,415 个 |
| **字段** | `timestamp`（µs）、`symbol`、`event_type`、`price`、`quantity`、`exchange`、`conditions` |
| **许可** | 商业数据，此精简子集按读者许可再分发 |

下载的压缩包是 `symbol=AAPL.zip`（67 MB）。包内已是 Parquet 格式，文件布局也符合加载函数的要求，解压即可。解压时要指定所需文件的模式：Dropbox 会在压缩包里额外写入一个根目录条目，如果不指定 `"*.parquet"`，解压程序即使已成功提取数据，也会发出警告并返回退出码 2。

```bash
unzip -q "symbol=AAPL.zip" "*.parquet" \
    -d "$ML4T_DATA_PATH/equities/market/microstructure/trade_and_quotes/symbol=AAPL"
```

纳斯达克 100 的分钟行情包不能用来替代逐笔数据。虽然名称中有“taq-ext”，里面保存的却是纳入报价信息的分钟聚合值，例如 `OpenBidPrice`、`TradeAtBid` 和 `NBBOQuoteCount`，无法还原每个事件，也无法据此重建订单簿。这个包应转换为分钟行情数据集，详见 [AlgoSeek 数据集](../../../README.md#algoseek-datasets)。

```python
from data import load_nasdaq100_taq
df = load_nasdaq100_taq(symbols=["AAPL"])
```

生成精简子集时所用的重编码脚本为 [`build_taq_slim.py`](build_taq_slim.py)，使用 zstd 的 22 级压缩并保留相同字段。

**相关笔记本**：`03_market_microstructure/11_algoseek_taq_eda.py`、`03_market_microstructure/12_algoseek_taq_lob_reconstruction.py`。

<a id="market-by-order-mbo"></a>

## 逐订单行情（MBO）

Databento `XNAS.ITCH` 的 MBO 数据记录了 NVDA 在 2024 年 11 月的 10 个交易日。数据包含完整的订单级消息（新增、撤单、修改、订单执行及成交），可用于重建订单簿。

| 属性 | 说明 |
|----------|-------|
| **来源** | Databento 下载中心或 API |
| **频率** | 逐笔，按订单记录 |
| **日期** | 2024-11-04 至 2024-11-15 |
| **标的** | NVDA |
| **磁盘占用** | 约 1 GB |
| **费用** | 约 $5，低于 $10；原文列出的新账户免费额度为 $125 |
| **字段** | `ts_event`、`symbol`、`action`、`side`、`price`、`size`、`order_id`、`flags` |
| **许可** | 按下载任务收费，禁止再分发 |

**建议手动下载**。在 Databento 下载中心中逐步操作的说明见 [`MBO_DOWNLOAD.md`](MBO_DOWNLOAD.md)。

也可以调用 API 下载，须提供 `DATABENTO_API_KEY`：

```bash
# Always estimate first to avoid surprise charges
uv run python data/equities/market/microstructure/mbo_download.py --estimate-only
uv run python data/equities/market/microstructure/mbo_download.py
```

<!-- ml4t-zh-fence:c36c334e061e44bc -->
**代码注释（中文对照）**

- 第 1 行：先估算费用，以免产生意料之外的收费
<!-- /ml4t-zh-fence -->

```python
from data import load_mbo_data
df = load_mbo_data(symbols=["NVDA"])
files = load_mbo_data(symbols=["NVDA"], list_files=True)  # lazy iteration
```

<!-- ml4t-zh-fence:46a3528d3ec9bf27 -->
**代码注释（中文对照）**

- 第 3 行：惰性迭代，按需逐项读取
<!-- /ml4t-zh-fence -->

**相关笔记本**：`03_market_microstructure/08_databento_lob_reconstruction.py`、`09_databento_mbo_analysis.py`、`17_databento_bar_sampling.py`。

<a id="nasdaq-itch"></a>

## 纳斯达克 ITCH

纳斯达克公开 FTP 镜像提供原始 TotalView-ITCH 消息流。数据包含全部订单簿消息，包括新增、撤单、删除、执行、成交、买卖盘失衡和状态变化。

| 属性 | 说明 |
|----------|-------|
| **来源** | 纳斯达克公开 FTP（`emi.nasdaq.com`） |
| **频率** | 逐笔，包含所有消息类型 |
| **日期** | 可选择多个样本日期，默认 2020-01-30 |
| **磁盘占用** | 每个日期 4-6 GB（压缩的二进制文件） |
| **费用** | 免费 |
| **许可** | NASDAQ ITCH 规范，教育用途不受限制 |

```bash
uv run python data/equities/market/microstructure/nasdaq_itch_download.py --list
uv run python data/equities/market/microstructure/nasdaq_itch_download.py --date 01302020
```

```python
from data import load_nasdaq_itch
messages = load_nasdaq_itch(date="20200130", msg_type="trade")
```

文件为原始二进制格式，下载脚本负责解析，解析结果保存在 `equities/market/microstructure/nasdaq_itch/messages/` 下。

**相关笔记本**：从 `03_market_microstructure/01_itch_parser.py` 到 `07_itch_stylized_facts.py`，另见 `14_itch_bar_sampling.py`、`15_itch_lee_ready.py` 和 `16_itch_information_bars.py`。

## IEX HIST

IEX 交易所的历史数据按 T+1 更新，滚动保留 12 个月。有两类行情源：TOPS 只记录最优一档，体量较小；要重建限价订单簿，应使用包含全部深度的 DEEP。

| 属性 | 说明 |
|----------|-------|
| **来源** | IEX 公开数据（iextrading.com/trading/market-data） |
| **频率** | 逐笔。TOPS 包含最优买卖报价及成交，DEEP 包含各档深度的更新 |
| **保留期限** | 滚动 12 个月 |
| **磁盘占用** | TOPS 每日约 150-500 MB，DEEP 每日约 5-10 GB |
| **费用** | 免费 |
| **许可** | [IEX 历史数据使用条款](https://www.iexexchange.io/legal/hist-data-terms)，使用时须注明来源 |

```bash
uv run python data/equities/market/microstructure/iex_download.py --list
uv run python data/equities/market/microstructure/iex_download.py --smallest     # tiny TOPS sample
uv run python data/equities/market/microstructure/iex_download.py --date 20241220 --deep
```

<!-- ml4t-zh-fence:abaa1f0395e0d95f -->
**代码注释（中文对照）**

- 第 2 行：很小的 TOPS 样本
<!-- /ml4t-zh-fence -->

```python
from data import load_iex_hist
df = load_iex_hist(feed="tops", data_type="trades", symbols=["AAPL"])
raw = load_iex_hist(feed="deep", get_raw_files=True)  # pcap paths for custom parsing
```

<!-- ml4t-zh-fence:28d3e77707037001 -->
**代码注释（中文对照）**

- 第 3 行：供自定义解析器使用的 pcap 文件路径
<!-- /ml4t-zh-fence -->

原始 pcap 文件须经解析才能使用。IEX 订单簿重建笔记本负责解析，并将结果写回标准路径 `iex/{feed}/parsed/`。

**相关笔记本**：`03_market_microstructure/10_iex_lob_reconstruction.py`。

<a id="expected-on-disk-layout"></a>

## 磁盘上的预期布局

```text
equities/market/microstructure/
├── trade_and_quotes/                   # AlgoSeek TAQ — what the loader scans.
│   └── symbol={SYMBOL}/date={YYYYMMDD}.parquet    # the published slice is symbol=AAPL
├── market_by_order/
│   └── {SYMBOL}/xnas-itch-{YYYYMMDD}.mbo.dbn.parquet
├── nasdaq_itch/
│   ├── raw/{date}.bin.gz               # binary downloads
│   └── messages/{msg_type}/{date}.parquet    # parsed
└── iex/
    ├── tops/{YYYYMMDD}.pcap.gz
    ├── tops/parsed/                    # populated by 10_iex_lob_reconstruction.py
    ├── deep/{YYYYMMDD}.pcap.gz
    └── deep/parsed/
```

<!-- ml4t-zh-fence:700998bbc76b6555 -->
**围栏内容（中文对照）**

```text
equities/market/microstructure/
├── trade_and_quotes/                   # AlgoSeek 的 TAQ 数据，加载器在这里查找文件。
│   └── symbol={SYMBOL}/date={YYYYMMDD}.parquet    # 公开提供的子集为 symbol=AAPL
├── market_by_order/
│   └── {SYMBOL}/xnas-itch-{YYYYMMDD}.mbo.dbn.parquet
├── nasdaq_itch/
│   ├── raw/{date}.bin.gz               # 原始二进制下载文件
│   └── messages/{msg_type}/{date}.parquet    # 解析后的数据
└── iex/
    ├── tops/{YYYYMMDD}.pcap.gz
    ├── tops/parsed/                    # 由 10_iex_lob_reconstruction.py 写入
    ├── deep/{YYYYMMDD}.pcap.gz
    └── deep/parsed/
```
<!-- /ml4t-zh-fence -->

<a id="dataset-card"></a>

## 数据集说明卡

运行可执行的数据集说明卡，可并排列出各个来源以供比较：

```bash
uv run python data/equities/market/microstructure/dataset_card.py
```

<a id="loader-surface"></a>

## 加载函数与返回结果

| 加载函数 | 返回值 | DataNotFoundError 显示的提示 |
|--------|---------|--------------------------|
| `load_nasdaq100_taq(symbols=...)` | 记录逐笔事件的 DataFrame | 下载链接及 `unzip` 命令 |
| `load_mbo_data(symbols=..., list_files=...)` | DataFrame 或 list[Path] | `mbo_download.py --estimate-only` |
| `load_nasdaq_itch(date=..., msg_type=...)` | DataFrame | `nasdaq_itch_download.py --date ...` |
| `load_iex_hist(feed=..., data_type=..., symbols=..., get_raw_files=...)` | DataFrame 或 list[Path] | `iex_download.py --smallest` 或 `--deep` |
