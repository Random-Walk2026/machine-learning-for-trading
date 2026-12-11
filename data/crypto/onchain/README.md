<a id="on-chain--defi-metrics"></a>

# 链上与去中心化金融（DeFi）指标

第 4 章使用公开的链上指标，演示如何评估“另类”数据能否提供交易阿尔法。这里有两个数据来源，都无须密钥：

- **DefiLlama** 提供全链汇总及各条链分别统计的总锁仓价值（TVL），按日记录，有数年历史。
- **CoinGecko** 提供各币种的每日价格和交易量（简化版 OHLCV）。免费服务仅覆盖 365 天的窗口。

<a id="license--cost"></a>

## 许可与费用

- **DefiLlama** 使用公开 API，无须密钥，也没有公布限流额度。据 https://defillama.com/docs/api 所述，数据采用开放数据库许可证（`ODbL-1.0`）。使用这些数据发表成果时须注明来源为“DefiLlama”。
- **CoinGecko** 提供免费公开 API。免费服务可获取 365 天历史，每分钟约可发送 10-50 个请求。署名要求见 https://www.coingecko.com/en/api/terms.

默认下载总共占用不到 5 MB（1 个全链 TVL 文件、4 个分链 TVL 文件、1 个 ETH OHLCV 文件）。运行时间不到 1 分钟。

<a id="download"></a>

## 下载

```bash
# Default: total TVL + 4 major chains + ETH prices
uv run python data/crypto/onchain/download.py

# Just DefiLlama (total + chains)
uv run python data/crypto/onchain/download.py --dataset defillama

# Just ETH prices
uv run python data/crypto/onchain/download.py --dataset coingecko

# Custom chain set
uv run python data/crypto/onchain/download.py --chains Ethereum,Solana,Arbitrum

# Different coin (CoinGecko id, lowercase)
uv run python data/crypto/onchain/download.py --dataset coingecko --coins bitcoin
```

<!-- ml4t-zh-fence:d9f9d885295f9f5b -->
**代码注释（中文对照）**

- 第 1 行：默认下载全链 TVL、4 条主要公链的 TVL，以及 ETH 价格
- 第 4 行：只下载 DefiLlama 数据（全链汇总和分链数据）
- 第 7 行：只下载 ETH 价格
- 第 10 行：自定义要下载的公链集合
- 第 13 行：选择其他币种（使用小写的 CoinGecko 标识符）
<!-- /ml4t-zh-fence -->

输出位于 `$ML4T_DATA_PATH/crypto/onchain/`：

| 文件 | 来源 | 内容 |
| --- | --- | --- |
| `defillama_tvl_total.parquet` | DefiLlama | 所有链合计的 TVL |
| `defillama_tvl_<chain>.parquet` | DefiLlama | 单条链的 TVL，例如 `ethereum` 或 `solana` |
| `coingecko_<coin>.parquet` | CoinGecko | 每日的 `price_usd` 和 `volume_usd`（365 天窗口） |

所有文件的标准结构均包含 `timestamp`（Date 类型），外加一列或两列指标值。

<a id="loading"></a>

## 加载

```python
from data import load_defillama_chain_tvl, load_coingecko_ohlcv

total_tvl = load_defillama_chain_tvl()                # total across chains
eth_tvl   = load_defillama_chain_tvl("Ethereum")
eth_px    = load_coingecko_ohlcv()                    # ETH, default
btc_px    = load_coingecko_ohlcv("bitcoin")
```

<!-- ml4t-zh-fence:5e59fa68b1c2904e -->
**代码注释（中文对照）**

- 第 3 行：所有链合计
- 第 5 行：ETH（默认）
<!-- /ml4t-zh-fence -->

若找不到所需的 Parquet 文件，对应加载函数会抛出 `DataNotFoundError`，同时给出生成该文件的完整命令，其中包括正确的 `--chains` 或 `--coins` 参数。

<a id="rate-limits"></a>

## 请求频率限制

- **DefiLlama** 没有公布请求上限。本项目按顺序下载，不额外设置等待时间。
- **CoinGecko** 的免费服务每分钟约允许 10-50 次请求。下载器默认在两个币种之间等待 2s，足以下载第 4 章用到的少数币种。如需更高额度，可通过付费方案提高上限，或提供演示用 API 密钥。

<a id="consumers"></a>

## 使用该数据的示例

- 第 4 章笔记本 09，`09_onchain_fundamentals.py`
- 第 4 章笔记本 11，`11_defi_tvl_evaluation.py`（评估案例）
