<a id="ml4t-data-infrastructure"></a>

# ML4T 数据基础设施

《机器学习交易》第三版（*Machine Learning for Trading, 3rd Edition*）的集中数据管理说明。

每个数据集都有独立目录，包含下载脚本、加载器、配置和探索性分析笔记本。各加载器使用一致的 API，返回 Polars DataFrame。

---

<a id="quick-start"></a>

## 快速开始

```bash
# 1. 在仓库根目录的 .env 文件中设置数据路径
ML4T_DATA_PATH=/path/to/your/data

# 2. 下载免费数据集（不需要 API 密钥）
uv run python data/download_all.py --free-only

# 3. 在笔记本中使用
from data import load_etfs
df = load_etfs()
```

---

<a id="dataset-catalog"></a>

## 数据集目录

下表按资产类别和数据类型组织。“类型”列对应第 2、4 章的数据分类体系：市场数据（OHLCV、微观结构、期权）、基本面（财务会计与监管申报）、持仓（仓位、内部人活动）、链上数据（加密资产原生基本面），以及跨资产数据（因子、宏观、预测市场、新闻和文本）。

| 数据集 | 资产类别 | 类型 | 频率 | 标的数 | 覆盖范围 | 来源 | 获取方式 |
| ------------------------ | ------------ | ------------- | ------------ | ------- | --------- | ---------------- | ------ |
| ETF 标的池 | 股票 | 市场 | 日频 | 100 | 2006-2025 | Yahoo Finance | No（无需密钥） |
| 美国股票 | 股票 | 市场 | 日频 | 3,199 | 1962-2018 | NASDAQ Data Link | Free（免费密钥） |
| 标普 500 K 线 | 股票 | 市场 | 日频 | 638 | 2017-2021 | AlgoSeek | No（无需密钥） |
| 标普 500 期权 | 股票 | 市场 | 日频 | 634 | 2017-2021 | AlgoSeek | Convert（转换） |
| 纳斯达克 100 K 线 | 股票 | 市场 | 分钟 | ~100 | 2020-2021 | AlgoSeek | Convert（转换） |
| TAQ 逐笔成交与报价 | 股票 | 市场 | 逐笔 | 1 | 2020 年 3 月 | AlgoSeek | Unzip（解压） |
| MBO 逐笔委托 | 股票 | 市场 | 逐笔 | 1 | 2024 年 11 月 | Databento | Manual（手动） |
| NASDAQ ITCH | 股票 | 市场 | 逐笔 | 全部 | 不固定 | NASDAQ FTP | No（无需密钥） |
| IEX DEEP/TOPS | 股票 | 市场 | 逐笔 | 全部 | 不固定 | IEX 公开数据 | No（无需密钥） |
| SEC XBRL 基本面 | 股票 | 基本面 | 季度 | 20 | 2022-2024 | SEC EDGAR | No（无需密钥） |
| SEC 10-K（标普 100） | 股票 | 基本面 | 年度 | ~100 | 2020-2025 | SEC EDGAR | No（无需密钥） |
| SEC 10-Q 的管理层讨论与分析（标普 500） | 股票 | 基本面 | 季度 | ~600 | 2017-2021 | SEC EDGAR | No（无需密钥） |
| SEC 8-K（标普 100） | 股票 | 基本面 | 事件 | ~100 | 2024-2025 | SEC EDGAR | No（无需密钥） |
| 13F 机构持仓 | 股票 | 持仓 | 季度 | 10 家机构 | 滚动更新 | SEC EDGAR | No（无需密钥） |
| Form 4 内部人交易 | 股票 | 持仓 | 事件 | 不固定 | 不固定 | SEC EDGAR | No（无需密钥） |
| 公司特征 | 股票 | 已打包 | 月频 | 已匿名化 | 1967-2016 | GitHub | No（无需密钥） |
| CME 期货 | 期货 | 市场 | 日频／小时 | 30 | 2011-2025 | Databento | Paid（付费） |
| CFTC 交易者持仓报告 | 期货 | 持仓 | 周频 | 25+ | 2020-2025 | CFTC 公开数据 | No（无需密钥） |
| 加密货币永续期货 | 加密资产 | 市场 | 1 小时 | 19 | 2020-2025 | 币安公开数据 | No（无需密钥） |
| 加密货币期货溢价 | 加密资产 | 市场 | 8 小时 | 19 | 2020-2025 | 币安公开数据 | No（无需密钥） |
| DefiLlama 总锁仓价值（TVL） | 加密资产 | 链上 | 日频 | 多条区块链 | 不固定 | DefiLlama | No（无需密钥） |
| CoinGecko OHLCV | 加密资产 | 链上 | 日频 | 不固定 | 365 天 | CoinGecko | No（无需密钥） |
| 外汇货币对 | 货币 | 市场 | 4 小时／日频 | 20 | 2011-2025 | OANDA | Free（免费密钥） |
| Fama–French 因子 | 跨资产 | 因子 | 月频 | 5 | 1926 年至今 | Ken French | No（无需密钥） |
| AQR 因子 | 跨资产 | 因子 | 月频 | 8 | 不固定 | AQR | No（无需密钥） |
| FRED 宏观数据 | 跨资产 | 宏观 | 不同频率 | 40 | 2000-2025 | FRED | Free（免费密钥） |
| Kalshi 事件 | 跨资产 | 预测市场 | 日频 | 不固定 | 2021-2025 | Kalshi 公开数据 | No（无需密钥） |
| Polymarket 事件 | 跨资产 | 预测市场 | 日频 | 不固定 | 2020-2025 | Polymarket 公开数据 | No（无需密钥） |
| FNSPID 新闻 | 跨资产 | 新闻 | 日频 | 4,775 | 1999-2023 | HuggingFace | No（无需密钥） |
| Bloomberg 新闻档案 | 跨资产 | 新闻 | 日频 | 混合 | 2006-2013 | HuggingFace | No（无需密钥） |
| Financial Phrasebank 金融情感语料 | 跨资产 | 文本 | 静态 | — | 不适用 | HuggingFace | No（无需密钥） |

**获取方式说明。** `No` 表示数据随仓库提供或可用脚本免认证下载。`Free` 表示用脚本下载，需要免费 API 密钥。`Paid` 表示用脚本访问计费 API（见各数据集的费用估算）。`Manual` 表示读者从托管网址或供应商门户下载，手动放到 `$ML4T_DATA_PATH` 下，不使用脚本；Databento MBO 的一次性下载有下文的分步说明。`Convert` 表示 AlgoSeek 公开托管压缩包，运行一个脚本即可转为加载器能读的格式。`Unzip` 表示 AlgoSeek 公开提供的 Parquet 已经采用加载器需要的布局，只须解压。后两类详见 [AlgoSeek 数据集](#algoseek-datasets)。

---

<a id="download-commands"></a>

## 下载命令

> **以下耗时均为粗略参考。** 实际所需时间
> 取决于网络带宽、供应商当时的请求限流以及磁盘
> 速度，无法保证每次运行耗时相同。

<a id="free-datasets-no-api-keys"></a>

### 免费数据集（不需要 API 密钥）

```bash
# All free datasets at once: about 4.1 GB and 12 minutes, of which the
# firm-characteristics dataset is 4.0 GB. Without it the whole set is ~75 MB:
uv run python data/download_all.py --free-only
uv run python data/download_all.py --free-only --skip-firm-characteristics

# Individual datasets (from repo root)
uv run python data/etfs/market/download.py                           # ~30s
uv run python data/crypto/market/download.py                         # ~10-15 min (see note)
uv run python data/factors/ff_download.py                     # ~5s
uv run python data/factors/aqr_download.py                    # ~5s
uv run python data/equities/firm_characteristics/download.py  # ~4.0 GB on disk, largest free dataset by far; downloads + converts (minutes, bandwidth-dependent)
uv run python data/futures/positioning/cot_download.py                    # ~2-3 min (CFTC CoT)
```

**关于加密货币数据的下载时间。** 币安公开 API 每次请求最多返回 1,500 行，服务器响应约需 1 秒。下载 19 个标的、5 年的小时数据约需调用 API 700 次。下载器会并行发送请求（并发数 5），整个过程仍约需 10-15 分钟。这是币安服务器限制请求速率的结果，并非程序故障。

如果结果缺少某个标的，脚本会列出名称并以非零状态退出。再次运行会重新获取所有标的，并与磁盘上已有的数据合并，因此上次失败的标的有机会在第二次补全。最终退出状态只取决于合并后的数据是否包含所有标的。传入 `--allow-partial` 可保留已获取的内容并以状态码 0 退出。

<a id="free-api-key-required"></a>

### 需要免费 API 密钥的数据

```bash
# FRED 宏观指标
uv run python data/macro/download.py

# 美国股票（NASDAQ Data Link，已冻结，数据止于 2018 年）
uv run python data/equities/market/us_equities/download.py

# 外汇货币对（OANDA）
uv run python data/fx/market/download.py              # 每 4 小时（默认）
uv run python data/fx/market/download.py --daily      # 日频
```

<a id="paid-api-key-databento"></a>

### 付费 API 密钥（Databento）

```bash
# CME 期货：务必先估算费用！
uv run python data/futures/market/download.py --estimate-only
uv run python data/futures/market/download.py
```

<a id="manual-download-databento-download-center"></a>

### 手动下载（Databento 下载中心）

第 3 章使用的 MBO 样本（NVDA，2024 年 11 月的 10 个交易日），最简便的获取方式是在 Databento 下载中心一次性下载。总费用低于 $10，可用 Databento 给新账户的 $125 免费额度覆盖，文件在 30 天内可供下载。

逐步说明见 `data/equities/market/microstructure/MBO_DOWNLOAD.md`。已拥有 `DATABENTO_API_KEY` 的读者也可使用 API 方案（`mbo_download.py`）。

<a id="algoseek-datasets"></a>

### AlgoSeek 数据集

本书使用四份 AlgoSeek 数据集。**其中三份公开发布在** <https://algoseek.com/ml-for-trading/>，可直接点击链接下载，无须账户、API 密钥或许可申请。**第四份是标普 500 日 K 线，已随仓库提供**，不用另行下载或配置。

| 数据集 | 压缩包 | 大小 | 内容 |
| --- | --- | --- | --- |
| 纳斯达克 100 分钟 K 线 | `nasdaq-100-constituents-taq-ext.zip` | 5.9 GB | 含延长交易时段的分钟 K 线，最多 90 个字段，覆盖 2020-01-02 至 2021-12-31 的 505 天 |
| 标普 500 期权 | `options_daily_greeks_sp500.zip` | 14.1 GB | 含希腊字母的日频期权链，覆盖 2017-2021 年的 1,259 个交易日、634 个标的 |
| 纳斯达克 100 逐笔 TAQ 数据 | `symbol=AAPL.zip` | 67 MB | AAPL 在 2020-03-13 和 2020-03-16 的逐笔成交及全美最优买卖报价（NBBO）事件，共 21,284,141 行 |
| 标普 500 日 K 线 | *（随本仓库提供）* | 8.6 MB | 含拆股因子的日频 OHLCV，覆盖 638 个标的，2017-01-03 至 2021-12-31 共 635,703 行 |

两个大压缩包采用 CSV 格式，而加载器都读取 Parquet，因此在下载后、运行笔记本前需要转换一次：

```bash
# 纳斯达克 100 分钟 K 线 -> equities/market/nasdaq100/minute_bars/
uv run python data/equities/market/algoseek_convert.py \
    --dataset nasdaq100-minute-bars --source ~/Downloads/nasdaq-100-constituents-taq-ext.zip

# 标普 500 原始期权链 -> equities/market/sp500/options/
uv run python data/equities/market/algoseek_convert.py \
    --dataset sp500-options --source ~/Downloads/options_daily_greeks_sp500.zip

# 然后生成期权笔记本实际加载的数据
uv run python data/equities/market/sp500/build_options_eda.py
uv run python data/equities/market/sp500/build_options_straddles_raw.py
uv run python data/equities/market/sp500/materialize_options.py
```

`--source` 也接受已经解压的目录。对于期权压缩包，这会明显快一些，因为包内含有 1,275,314 个 gzip 文件，若直接从 ZIP 读取，每次打开一个文件都要付出访问归档索引的开销。两种转换都支持断点续跑：期权转换从最后写完的日期继续，纳斯达克 100 转换则从上次暂存的最后一天继续，即使中断时只处理了半个月也可以接上。

**转换至少分配 2 GB 内存；处理期权压缩包应分配 3 GB。** 在上限为 2 GB 的容器中实测，转换全部 24 个月的纳斯达克 100 数据时，内存峰值为 1.4 GB：解析一天约占 50 MB，每个合并批次占几百 MB，其余由解释器和导入的库占用。期权压缩包尚未开始解析就多用约 0.9 GB，因为按日读取 ZIP 时，必须保留全部 1,275,314 个成员的索引。先解压既可避免这笔开销，也更快。在 Docker 中，实际限制取决于 Docker Desktop 自身的内存配额（Settings → Resources → Memory），而非主机内存。部分安装环境的默认配额太低，会导致转换被终止。内存不足时进程没有机会留下异常回溯，会不打印任何信息直接以状态码 137 退出；如果没有报错就停止，请先检查退出状态。

TAQ 逐笔数据已经是 Parquet，目录也符合加载器的扫描布局，只须解压。请指定要解压的归档成员；Dropbox 在该归档中留下了多余的根目录项，解压时若省略 `"*.parquet"`，会出现警告并以状态码 2 退出：

```bash
unzip -q "symbol=AAPL.zip" "*.parquet" \
    -d "$ML4T_DATA_PATH/equities/market/microstructure/trade_and_quotes/symbol=AAPL"
```

分钟 K 线不能替代逐笔数据。尽管文件名里有 `taq-ext`，它仍是把报价信息纳入计算的 K 线聚合数据；重建订单簿需要各条单独的事件。

标普 500 日 K 线无须任何准备步骤。`ML4T_DATA_PATH` 默认指向这里的 `data/` 目录，即使你将 `ML4T_DATA_PATH` 指到了别处，加载器仍可回退读取仓库中的副本：

```python
from data import load_sp500_daily_bars
bars = load_sp500_daily_bars(symbols=["AAPL"], start_date="2020-01-01")
```

<a id="attribution"></a>

#### 数据署名

`data/equities/market/sp500/daily_bars.parquet` 中的标普 500 日 K 线版权归 AlgoSeek LLC 所有（© AlgoSeek LLC）。本仓库经 AlgoSeek 许可，向《机器学习交易》（*Machine Learning for Trading*）的读者再分发这些数据。AlgoSeek 对数据保留一切权利。使用它发表任何成果时，请注明数据来源为 AlgoSeek（<https://algoseek.com>）。以上要求同样适用于从上述网页下载的三份数据集。

<a id="update-existing-data"></a>

### 更新已有数据

将数据集扩展到默认结束日期之后：

```bash
uv run python data/download_all.py --update
```

---

<a id="using-loaders"></a>

## 使用加载器

所有加载器均可从 `data` 导入，返回 Polars DataFrame：

```python
from data import (
    load_etfs,
    load_crypto_perps,
    load_crypto_premium,
    load_cme_futures,
    load_cot,
    load_fx_pairs,
    load_macro,
    load_us_equities,
    load_ff_factors,
    load_aqr_factors,
    load_firm_characteristics,
    load_nasdaq100_bars,
    load_sp500_daily_bars,
    load_sp500_options,
    load_sp500_options_eda,
    load_sp500_options_straddles_raw,
    load_sp500_options_surface,
    load_sp500_options_straddles,
    load_nasdaq100_taq,
    load_mbo_data,
    load_nasdaq_itch,
    load_iex_hist,
)

# 所有加载器均支持筛选
df = load_etfs(symbols=["SPY", "QQQ"], start_date="2020-01-01")

# 期货加载器的参数名是 'products'，这里不用 'symbols'。
futures = load_cme_futures(products=["ES", "NQ"], start_date="2020-01-01")

# 测试模式：限制为 N 个随机标的；固定随机种子可复现
df = load_etfs(max_symbols=15)
```

缺少数据时，加载器会抛出 `DataNotFoundError`，并附上下载说明。

---

<a id="api-keys"></a>

## API 密钥

入门时无须任何 API 密钥。运行 `cp .env.example .env` 后，即可按默认配置下载上表中的免费数据集。等读到某章需要使用带密钥的数据源时，再回到这里。

<a id="no-sign-up-at-all"></a>

### 完全不需要注册

| 提供方 | 变量 | 填写内容 |
| -------- | ----------------- | ---------------------------- |
| SEC | `EDGAR_IDENTITY` | 你本人的姓名和电子邮箱 |

SEC 要求每个 EDGAR 请求均带真实的 `User-Agent`，并拦截占位邮箱地址。这不是密钥，也无须注册，只要在 `.env` 中填入 `EDGAR_IDENTITY=Jane Doe jane@example.org` 即可。如果该项为空，第 04 章 NB02 和 NB14、第 22 章 NB01，以及 `form4_download.py` 和 `filings_download.py` 脚本均不会运行。此处其他来自 SEC 的数据集都是仓库已提交的快照，无须额外设置。

<a id="free-api-keys"></a>

### 免费 API 密钥

| 提供方 | 变量 | 注册入口 |
| ---------------- | ---------------- | ------------------------------------------------- |
| FRED | `FRED_API_KEY` | https://fred.stlouisfed.org/docs/api/api_key.html |
| NASDAQ Data Link | `QUANDL_API_KEY` | https://data.nasdaq.com/sign-up |
| OANDA | `OANDA_API_KEY` | https://www.oanda.com/ |

<a id="paid-api-keys"></a>

### 付费 API 密钥

| 提供方 | 变量 | 费用 |
| --------- | ------------------- | ---------------- |
| Databento | `DATABENTO_API_KEY` | $125 免费额度 |

<a id="configuration"></a>

### 配置

在你从 `.env.example` 复制得到的 `.env` 中，填写需要的几行：

```bash
# 无须注册，填写你本人的姓名和电子邮箱
EDGAR_IDENTITY=Jane Doe jane@example.org

# 免费 API 密钥
FRED_API_KEY=your-fred-key
QUANDL_API_KEY=your-nasdaq-key
OANDA_API_KEY=your-oanda-key

# Paid（付费）
DATABENTO_API_KEY=db-your-key
```

除非把数据集放在独立磁盘上，否则请让 `ML4T_DATA_PATH` 保持注释状态。默认位置为本仓库自己的 `data/` 目录，适用于全书各章。

在本地 `uv` 环境，导入 `utils` 时会加载 `.env`，所以笔记本能读取其中的设置，修改的值从下次重启内核起生效。使用 Docker 时，Compose 会在*创建*容器时读取 `.env`。请停止 Jupyter Lab 并重新运行 `docker compose up ml4t`；`docker compose restart` 不会载入新值。

---

<a id="directory-structure"></a>

## 目录结构

每个数据集的目录自成一体，包含下载脚本、加载器（也可能重新导出上级加载器），以及一份 README，提供 `DataNotFoundError` 向读者指引的完整说明。部分目录另含配置与探索性分析笔记本。

数据按**资产类别 × 数据类型**组织，与第 2、4 章的分类一致。每种资产都用 `market/` 存放 OHLCV 类行情，可另设 `fundamentals/`、`positioning/` 或其他类型的子目录。跨资产数据集（`factors/`、`macro/`、`prediction_markets/`、`alternative/`）位于顶层。

```
data/
├── __init__.py              # 统一导入所有加载器的入口
├── exceptions.py            # DataNotFoundError、DownloadError、MissingDependencyError
├── download_all.py          # 下载统筹脚本
├── README.md                # （本文件）
│
├── equities/                # 美国股票
│   ├── market/              # us_equities、sp500（日线和期权）、nasdaq100、微观结构数据
│   ├── fundamentals/        # 10-K / 10-Q / 8-K 申报文件和 XBRL 财务数据
│   ├── positioning/         # 13F 机构持仓、Form 4 内部人交易
│   ├── firm_characteristics/  # Chen–Pelger–Zhu 面板（独立打包的数据集）
│   └── loader.py            # 所有股票加载器位于同一模块
│
├── futures/                 # CME 期货
│   ├── market/              # Databento 连续合约与单个合约
│   ├── positioning/         # CFTC 交易者持仓报告（CoT）
│   └── loader.py
│
├── crypto/                  # 加密资产
│   ├── market/              # 币安永续期货 OHLCV 与溢价指数
│   ├── onchain/             # DefiLlama TVL 与 CoinGecko OHLCV
│   └── loader.py
│
├── fx/market/               # 外汇货币对（OANDA）
├── etfs/market/             # ETF 标的池（Yahoo）
│
├── factors/                 # Fama–French、AQR（跨资产学术数据）
├── macro/                   # FRED 宏观指标（跨资产）
├── prediction_markets/      # Kalshi 与 Polymarket 事件
│
└── alternative/             # 跨资产的第三方另类数据
    ├── news/                # Bloomberg、FNSPID
    └── text/                # Financial Phrasebook 情感基准
```

每个子目录负责相应数据的完整生命周期。打开任意末级目录的 README，就能找到下载命令和文件布局，无须另查顶层文档。

<a id="equities-loaders-all-in-equitiesloaderpy"></a>

### 股票数据加载器（均位于 `equities/loader.py`）

**市场数据（OHLCV、微观结构、期权）：**

| 加载器 | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_sp500_index()` | 标普 500 指数 OHLCV（1980-2025） | 随仓库提供 |
| `load_us_equities()` | 3,199 只美国股票（1962-2018） | NASDAQ Data Link |
| `load_sp500_daily_bars()` | 标普 500 日频 OHLCV（638 个标的，2017-2021） | AlgoSeek，随仓库提供 |
| `load_sp500_options()` | 原始期权链（旧版） | AlgoSeek |
| `load_sp500_options_eda()` | 供探索性分析使用的期权数据切片（8 个标的，2019-2020） | AlgoSeek（精简版） |
| `load_sp500_options_straddles_raw()` | 平值附近的原始期权链，保留合约生命周期（2017-2021） | AlgoSeek（精简版） |
| `load_sp500_options_surface()` | 日频隐含波动率曲面摘要 | 已预先生成并存储 |
| `load_sp500_options_straddles()` | 日频平值跨式组合 | 已预先生成并存储 |
| `load_nasdaq100_bars()` | 纳斯达克 100 K 线（默认分钟频率，支持重采样、报价及完整的微观结构） | AlgoSeek |
| `load_nasdaq100_taq()` | TAQ 逐笔数据（AAPL，2020-03-13 / 2020-03-16） | AlgoSeek |
| `load_mbo_data()` | MBO 逐笔委托订单簿数据 | Databento |
| `load_nasdaq_itch()` | NASDAQ ITCH 消息 | NASDAQ FTP |
| `load_iex_hist()` | IEX DEEP/TOPS 数据 | IEX（免费） |

**基本面（SEC 申报文件与 XBRL）：**

| 加载器 | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_sp500_10q_mda()` | 标普 500 的 10-Q 管理层讨论与分析文本（2017-2021） | SEC EDGAR |
| `load_sec_filings(form_type)` | 10-K / 10-Q / 8-K 汇总文本 | SEC EDGAR |
| `resolve_sec_filings_dir()` | 按股票代码组织的申报目录（第 22 章 RAG） | SEC EDGAR |
| `load_sec_xbrl_fundamentals()` | XBRL 财务事实（CIK × 季度 × 概念） | SEC XBRL Frames |

**持仓（13F）：**

| 加载器 | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_institutional_holdings_13f()` | 13F 持仓（按 CIK，精选 10 家管理机构） | SEC EDGAR |
| `load_13f_bulk_holdings(quarter)` | 13F 全样本（每季度约 3M 行，即约 300 万行） | SEC 批量数据 |
| `load_13f_stock_features()` | 个股特征（持仓广度、集中度） | 衍生计算 |
| `load_13f_edges()` | 机构 → 股票的边列表（图结构） | 衍生计算 |

**公司特征（已打包数据集）：**

| 加载器 | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_firm_characteristics()` | Chen–Pelger–Zhu 面板（约 180 个特征，包含收益率和会计数据） | GitHub |

---

<a id="storage-requirements"></a>

## 存储需求

每一行代表一套完整配置，不是在上一行上继续增加的数据量。前三种是在干净安装环境中实测的；下面另列的各项则为可额外添加的单个数据集大小。

| 配置 | 内容 | 大小 | 如何获取 |
| --- | --- | --- | --- |
| 最小配置 | ETF、加密资产、因子（Fama–French 和 AQR） | 约 70 MB | 上文各数据集自己的下载脚本 |
| 免费配置，不含公司特征 | 最小配置，加上 CFTC 持仓报告和预测市场 | 约 75 MB | `--free-only --skip-firm-characteristics` |
| **免费配置** | **上一行加上公司特征** | **约 4.1 GB** | **`--free-only`** |

`--free-only` 覆盖七份数据集，**不包含**宏观或外汇数据。读到需要它们的章节时，再使用各自的脚本下载。

| 可在任意配置上额外添加 | 大小 |
| --- | --- |
| 美国股票 | 约 670 MB |
| CME 期货 | 约 85 MB |
| AlgoSeek 纳斯达克 100 分钟 K 线 | 压缩包 5.9 GB，转换后 3.5 GB |
| AlgoSeek TAQ 逐笔数据 | 67 MB，无须转换 |
| AlgoSeek 标普 500 期权 | 压缩包 14.1 GB；原始数据转换时占用最高，笔记本实际读取的切片为 1.7 GB |
| ITCH、MBO | 约 1 GB，另加每个 ITCH 日期 4-6 GB |

表中未列标普 500 日 K 线，因为它随仓库提供。各 AlgoSeek 压缩包转换完毕后即可删除，此后不会再读取；转换器依靠已经写出的内容断点续跑。

多数读者会使用表中的**免费配置**，因为 README 提示运行的就是 `--free-only`。其大小由 75 MB 增加到 4.1 GB，完全是公司特征数据所致：它单独占用 4.0 GB，其中 `dl_asset_pricing` 源压缩包占 3.5 GB。

以上只计算数据。`uv` 环境在 Linux 上还需约 11 GB，在 macOS 上约需 3 GB；克隆的 Git 历史约为 0.9 GB。

---

<a id="canonical-schema"></a>

## 标准数据结构

所有加载器返回的数据均采用一致的列名：

- **实体列**：`symbol`（CME 期货例外，使用 `product`）
- **时间列**：`timestamp`（适用于日、小时、分钟和逐笔等所有频率）

笔记本应始终使用这些标准名称。如果历史数据文件沿用 `asset`、`date`、`ticker` 或 `pair` 等旧名称，加载器会自动将其标准化。
