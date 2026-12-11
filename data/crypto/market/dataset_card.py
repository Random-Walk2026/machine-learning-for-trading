# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="crypto-premium-index-dataset"></a>
#
# # 加密资产溢价指数数据集
#
# 本数据集提供永续合约的开盘价、最高价、最低价、收盘价和成交量（OHLCV），以及用于研究资金费率套利策略的溢价指数。
#
# | 属性 | 取值 |
# |---|---|
# | **提供方** | 币安公共 API |
# | **资产类别** | 加密货币 |
# | **频率** | OHLCV 为 1 小时，溢价指数为 8 小时 |
# | **交易标的** | 20 个永续合约 |
# | **覆盖期间** | 2020–2025 年 |
# | **大小** | 约 70 MB |
# | **API 密钥** | 无需密钥（免费） |
# | **加载函数** | `load_crypto_perps()`、`load_crypto_premium()` |

# %%
# 中文说明
# 加密资产溢价指数：下载、探索与更新流程。
"""Crypto Premium Index - download, explore, and update workflow."""

from pathlib import Path

import polars as pl
import yaml

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 加密资产的候选范围定义在`config.yaml`，按市场板块分成主流加密货币、去中心化金融（DeFi）代币和第一层区块链（Layer 1）。

# %%
# 读取并显示配置。
config_path = Path("config.yaml")
config = yaml.safe_load(config_path.read_text())
crypto_config = config["crypto"]

# 显示文字：=== 加密资产配置 ===
print("=== Crypto Configuration ===")
print(f"Provider: {crypto_config['provider']}")
print(f"Market: {crypto_config['market']}")
# 显示文字：日期范围：`{crypto_config['start']}` 至 `{crypto_config['end']}`
print(f"Date range: {crypto_config['start']} to {crypto_config['end']}")
# 显示文字：溢价指数的采样间隔：`{crypto_config['interval']}`
print(f"Premium interval: {crypto_config['interval']}")
print("\nCategories:")
for category, info in crypto_config["symbols"].items():
    symbols = info["symbols"]
    print(f"  {category}: {len(symbols)} tokens - {info['description']}")
    print(f"    {', '.join(symbols[:5])}{'...' if len(symbols) > 5 else ''}")

total_symbols = sum(len(info["symbols"]) for info in crypto_config["symbols"].values())
# 显示文字：合计：`{total_symbols}` 个交易标的
print(f"\nTotal: {total_symbols} symbols")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥设置
#
# **无需 API 密钥。** 币安公共 API 通过 data.binance.vision 免费提供历史数据。
#
# `ml4t-data`库会自动控制请求频率。

# %%
# 显示文字：使用币安公共 API 无需密钥，数据可免费获取。
print("Binance Public API requires no API key - data is freely available.")
print("Source: data.binance.vision")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# 下载使用`ml4t-data`库，负责以下事项：
#
# - 控制请求频率。
# - 验证数据。
# - 使用统一的数据结构输出。
#
# 可下载两类数据：
#
# - **OHLCV 数据**（每小时）：永续合约的价格和成交量。
# - **溢价指数**（每 8 小时）：反映永续合约价格与现货价格之间的基差。


# %%
def download_crypto_ohlcv(
    dry_run: bool = False, force: bool = False, symbols: list[str] | None = None
):
    # 中文说明
    # 从币安下载加密资产永续合约的 OHLCV 数据。
    #
    # 参数：
    #     dry_run：若为 True，只显示将要下载的内容。
    #     force：若为 True，即使数据已存在也重新下载。
    #     symbols：指定要下载的交易标的，默认取配置中的全部标的。
    """Download crypto perpetual futures OHLCV from Binance.

    Args:
        dry_run: If True, show what would be downloaded without doing it
        force: If True, re-download even if data exists
        symbols: Specific symbols to download (default: all from config)
    """
    from utils import ML4T_DATA_PATH

    # 读取配置。
    config = yaml.safe_load(config_path.read_text())
    crypto_config = config["crypto"]

    # 将分组列出的证券代码展开为一个列表。
    if symbols is None:
        symbols = []
        for category_info in crypto_config["symbols"].values():
            symbols.extend(category_info["symbols"])

    output_dir = ML4T_DATA_PATH / "crypto" / "market"
    output_path = output_dir / "perps_1h.parquet"

    # 显示文字：=== 加密资产 OHLCV 数据下载 ===
    print("=== Crypto OHLCV Download ===")
    print(f"Symbols: {len(symbols)}")
    # 显示文字：频率：1 小时
    print("Frequency: 1h")
    # 显示文字：日期范围：`{crypto_config['start']}` 至 `{crypto_config['end']}`
    print(f"Date range: {crypto_config['start']} to {crypto_config['end']}")
    print(f"Output: {output_path}")

    if dry_run:
        # 显示文字：[试运行] 将下载以下内容：
        print("\n[DRY RUN] Would download:")
        for symbol in symbols:
            print(f"  {symbol}")
        return

    # 检查已有数据。
    if output_path.exists() and not force:
        existing = pl.read_parquet(output_path)
        # 显示文字：数据已存在（`{len(existing):,}` 行）。
        print(f"\nData already exists ({len(existing):,} rows).")
        # 显示文字：如需重新下载，设置 force=True。
        print("Use force=True to re-download.")
        return existing

    # 初始化数据提供方。
    from ml4t.data.providers import BinancePublicProvider

    provider = BinancePublicProvider(market="spot")

    # 逐个下载交易标的。
    all_data = []
    print(f"\nDownloading {len(symbols)} symbols...")
    for symbol in symbols:
        print(f"  {symbol}...", end=" ", flush=True)
        try:
            df = provider.fetch_ohlcv(
                symbol=symbol,
                start=crypto_config["start"],
                end=crypto_config["end"],
                frequency="hourly",
            )
            df = df.with_columns(pl.lit(symbol).alias("symbol"))
            all_data.append(df)
            # 显示文字：成功（`{len(df):,}` 行）
            print(f"OK ({len(df):,} rows)")
        except Exception as e:
            # 显示文字：错误：`{e}`
            print(f"ERROR: {e}")

    if not all_data:
        raise RuntimeError("No data downloaded!")

    # 合并并保存数据。
    output_dir.mkdir(parents=True, exist_ok=True)
    combined = pl.concat(all_data)
    combined.write_parquet(output_path)

    print("\n=== Complete ===")
    # 显示文字：总行数：`{len(combined):,}`
    print(f"Total rows: {len(combined):,}")
    print(f"Symbols: {combined['symbol'].n_unique()}")
    # 显示文字：已保存至：`{output_path}`
    print(f"Saved to: {output_path}")

    return combined


def download_crypto_premium(
    dry_run: bool = False, force: bool = False, symbols: list[str] | None = None
):
    # 中文说明
    # 从币安下载加密资产溢价指数。
    #
    # 参数：
    #     dry_run：若为 True，只显示将要下载的内容。
    #     force：若为 True，即使数据已存在也重新下载。
    #     symbols：指定要下载的交易标的，默认取配置中的全部标的。
    """Download crypto premium index from Binance.

    Args:
        dry_run: If True, show what would be downloaded without doing it
        force: If True, re-download even if data exists
        symbols: Specific symbols to download (default: all from config)
    """
    from utils import ML4T_DATA_PATH

    # 读取配置。
    config = yaml.safe_load(config_path.read_text())
    crypto_config = config["crypto"]

    # 将分组列出的证券代码展开为一个列表。
    if symbols is None:
        symbols = []
        for category_info in crypto_config["symbols"].values():
            symbols.extend(category_info["symbols"])

    output_dir = ML4T_DATA_PATH / "crypto" / "market"
    output_path = output_dir / "premium_index_8h.parquet"

    # 显示文字：=== 加密资产溢价指数下载 ===
    print("=== Crypto Premium Index Download ===")
    print(f"Symbols: {len(symbols)}")
    # 显示文字：频率：8 小时（资金费率结算间隔）
    print("Frequency: 8h (funding rate interval)")
    print(f"Date range: {crypto_config['start']} to {crypto_config['end']}")
    print(f"Output: {output_path}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        for symbol in symbols:
            print(f"  {symbol}")
        return

    # 检查已有数据。
    if output_path.exists() and not force:
        existing = pl.read_parquet(output_path)
        print(f"\nData already exists ({len(existing):,} rows).")
        print("Use force=True to re-download.")
        return existing

    # 初始化数据提供方，溢价指数取自合约市场。
    from ml4t.data.providers import BinancePublicProvider

    provider = BinancePublicProvider(market="futures")

    # 显示文字：正在下载 `{len(symbols)}` 个交易标的的溢价指数……
    print(f"\nDownloading premium index for {len(symbols)} symbols...")
    premium_data = provider.fetch_premium_index_multi(
        symbols=symbols,
        start=crypto_config["start"],
        end=crypto_config["end"],
        interval="8h",
    )

    # 保存数据。
    output_dir.mkdir(parents=True, exist_ok=True)
    premium_data.write_parquet(output_path)

    print("\n=== Complete ===")
    # 显示文字：总行数：`{len(premium_data):,}`
    print(f"Total rows: {len(premium_data):,}")
    print(f"Symbols: {premium_data['symbol'].n_unique()}")
    print(f"Saved to: {output_path}")

    return premium_data


# %% [markdown]
# <a id="download-ohlcv-data"></a>
#
# ### 下载 OHLCV 数据

# %%
# 取消注释即可下载 OHLCV 数据。
# download_crypto_ohlcv()

# %% [markdown]
# <a id="download-premium-index"></a>
#
# ### 下载溢价指数

# %%
# 取消注释即可下载溢价指数。
# download_crypto_premium()

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）

# %%
download_crypto_ohlcv(dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载并探索数据
#
# 下载完成后，在本书各章可以使用下面的加载函数：

# %%
from data import load_crypto_perps, load_crypto_premium

# %% [markdown]
# <a id="perpetual-futures-ohlcv"></a>
#
# ### 永续合约 OHLCV 数据

# %%
# 加载小时级 OHLCV 数据。
perps = load_crypto_perps()

print(f"Shape: {perps.shape}")
print(f"Symbols: {perps['symbol'].n_unique()}")
# 显示文字：日期范围：`{perps['timestamp'].min()}` 至 `{perps['timestamp'].max()}`
print(f"Date range: {perps['timestamp'].min()} to {perps['timestamp'].max()}")
# 显示文字：内存占用：`{perps.estimated_size('mb'):.1f}` MB
print(f"Memory: {perps.estimated_size('mb'):.1f} MB")

# %%
# 数据结构
perps.schema

# %%
# 数据预览。
perps.head(10)

# %%
# 按交易标的统计成交量（以美元名义金额计）。
volume_by_symbol = (
    perps.group_by("symbol")
    .agg(
        (pl.col("volume") * pl.col("close")).sum().alias("total_volume_usd"),
        pl.len().alias("n_observations"),
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
    )
    .sort("total_volume_usd", descending=True)
)
volume_by_symbol

# %% [markdown]
# <a id="premium-index"></a>
#
# ### 溢价指数

# %%
# 加载 8 小时频率的溢价指数数据。
premium = load_crypto_premium()

print(f"Shape: {premium.shape}")
print(f"Symbols: {premium['symbol'].n_unique()}")
# 显示文字：日期范围：`{premium['timestamp'].min()}` 至 `{premium['timestamp'].max()}`
print(f"Date range: {premium['timestamp'].min()} to {premium['timestamp'].max()}")
# 显示文字：内存占用：`{premium.estimated_size('mb'):.1f}` MB
print(f"Memory: {premium.estimated_size('mb'):.1f} MB")

# %%
# 数据预览。
premium.head(10)

# %%
# 按交易标的统计溢价。溢价指数反映永续合约价格与现货价格之间的基差。
premium_stats = (
    premium.group_by("symbol")
    .agg(
        pl.col("premium_index_close").mean().alias("mean_premium"),
        pl.col("premium_index_close").std().alias("std_premium"),
        pl.col("premium_index_close").min().alias("min_premium"),
        pl.col("premium_index_close").max().alias("max_premium"),
    )
    .sort("mean_premium", descending=True)
)
premium_stats

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况
#
# 数据概况文件记录数据集的结构、统计特征与质量指标。

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH
from utils.paths import display_path

for dataset, filename in [
    ("OHLCV", "perps_1h_profile.json"),
    ("Premium", "premium_index_8h_profile.json"),
]:
    profile_path = ML4T_DATA_PATH / "crypto" / "market" / filename
    profile = load_profile(profile_path)
    if profile is None:
        # 显示文字：在 `{display_path(profile_path)}` 没有找到数据概况文件。
        print(f"No profile at {display_path(profile_path)}")
        # 显示文字：构建数据集的程序通过 ml4t.data.storage.data_profile 将概况文件写到数据旁边。项目没有单独生成概况文件的脚本，本笔记本也不会写入该文件。
        print(
            "Profiles are written next to the data by whatever builds the dataset, through\n"
            "ml4t.data.storage.data_profile. There is no separate profile-generating\n"
            "script, and nothing in this notebook writes one.\n"
        )
    else:
        # 显示文字：=== 加密资产 `{dataset}` 数据概况 ===
        print(f"=== Crypto {dataset} Profile ===")
        # 显示文字：写入方：`{profile.source}`
        print(f"Written by {profile.source}")
        print(profile.summary())
        print()

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载选项
#
# 加载函数支持按交易标的和日期范围筛选：

# %%
# 指定证券代码。
btc_eth = load_crypto_perps(symbols=["BTCUSDT", "ETHUSDT"])
# 显示文字：仅 BTC 和 ETH：`{btc_eth.shape}`
print(f"BTC + ETH only: {btc_eth.shape}")

# %%
# 日期范围。
recent = load_crypto_premium(start_date="2024-01-01")
# 显示文字：2024 年起的溢价指数：`{recent.shape}`
print(f"Premium 2024+: {recent.shape}")

# %%
# 组合使用筛选条件。
filtered = load_crypto_perps(
    symbols=["BTCUSDT", "ETHUSDT", "SOLUSDT"], start_date="2023-01-01", end_date="2023-12-31"
)
print(f"3 symbols, 2023: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 文档
#
# <a id="binance-public-api"></a>
#
# ### 币安公共 API
# - [币安公开数据](https://data.binance.vision/)
# - [API 文档](https://binance-docs.github.io/apidocs/spot/en/)
#
# <a id="premium-index"></a>
#
# ### 溢价指数
#
# 溢价指数衡量永续合约价格与现货价格之间的基差：
#
# $$\text{Premium} = \frac{P_{perp} - P_{spot}}{P_{spot}}$$
#
# 主要特征：
#
# - **正溢价**：永续合约相对现货溢价交易，反映看涨情绪。
# - **负溢价**：永续合约相对现货折价交易，反映看跌情绪。
# - **资金费率**：根据溢价推导，在本数据集中每 8 小时结算一次。
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
#
# - 成交量只反映币安交易所内的成交。
# - BTC、ETH 和主要替代币的数据始于 2020 年 1 月，在本样本中有 6 年历史。
# - 较新的代币（APT、SUI、INJ、ARB、OP）从各自上市之日开始覆盖（2022–2023 年）。
# - MATICUSDT 于 2024 年 9 月更名为 POLUSDT；旧代码的数据到此结束。
# - 8 小时时间间隔与资金费率结算时刻一致（UTC 00:00、08:00、16:00）。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 要获取最新数据，请重新执行下载：
#
# ```python
# # Update OHLCV data
# download_crypto_ohlcv()
#
# # Update premium index
# download_crypto_premium()
#
# # Force full re-download
# download_crypto_ohlcv(force=True)
# download_crypto_premium(force=True)
# ```
#
# <!-- ml4t-zh-fence:cce4e40acbd835be -->
# **代码注释（中文对照）**
#
# - 第 1 行：更新 OHLCV 数据。
# - 第 4 行：更新溢价指数。
# - 第 7 行：强制重新下载完整数据。
# <!-- /ml4t-zh-fence -->
#
# **提示**：重新下载之前，先更新`config.yaml`中的`end`日期。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |---|---|
# | 交易标的 | 20 个永续合约（主流加密货币、DeFi、L1） |
# | 数据频率 | 1 小时 OHLCV、8 小时溢价指数 |
# | 覆盖期间 | 2020–2025 年（BTC 和 ETH 有 6 年历史） |
# | 提供方 | 币安公开数据（免费） |
# | 配置 | `config.yaml` |
# | 加载函数 | `load_crypto_perps()`、`load_crypto_premium()` |
#
# **应用场景**：利用溢价向均值回归的特性研究资金费率套利策略。
