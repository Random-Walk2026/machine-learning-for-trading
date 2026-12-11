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
# <a id="us-equities-dataset"></a>
#
# # 美国股票数据集
#
# 美国股票历史数据来自 NASDAQ Data Link，原名 Quandl Wiki Prices。
#
# | 属性 | 取值 |
# |---|---|
# | **提供方** | NASDAQ Data Link |
# | **资产类别** | 美国股票 |
# | **频率** | 日频 |
# | **证券代码数** | 3,199 |
# | **覆盖期间** | 1962–2018 年 |
# | **大小** | 约 662 MB |
# | **API 密钥** | `QUANDL_API_KEY`（免费） |
# | **加载函数** | `load_us_equities()` |
#
# **注意**：这是一个**已冻结的数据集**，截至 2018 年，此后无法更新。

# %%
# 中文说明
# 美国股票：下载、探索以及了解本数据集更新限制的流程。
"""US Equities - download, explore, and update workflow."""

import os
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

# 加载环境变量。
load_dotenv()

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 美国股票数据来自 NASDAQ Data Link（原 Quandl Wiki Prices），属于**已冻结的数据集**。它没有本地配置文件，按提供方发布的版本直接下载。
#
# <a id="dataset-characteristics"></a>
#
# ### 数据集特征
#
# - **不含幸存者偏差**：纳入了已退市公司。
# - **覆盖期间**：1962-01-02 至 2018-03-27（已冻结）。
# - **复权价格**：针对拆股和股息作了调整。
# - **数据质量**：部分流动性较差的股票存在数据空档。

# %%
# 显示文字：=== 美国股票数据配置 ===
print("=== US Equities Configuration ===")
# 显示文字：提供方：NASDAQ Data Link（Wiki Prices）
print("Provider: NASDAQ Data Link (Wiki Prices)")
# 显示文字：覆盖期间：1962-01-02 至 2018-03-27（已冻结）
print("Coverage: 1962-01-02 to 2018-03-27 (FROZEN)")
# 显示文字：证券范围：约 3,199 家美国公司
print("Symbols: ~3,199 US companies")
# 显示文字：频率：日频开高低收与成交量（OHLCV）
print("Frequency: Daily OHLCV")
# 显示文字：本数据集已于 2018 年 3 月冻结，无法更新。
print("\nThis dataset is not updateable - frozen at March 2018.")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥设置
#
# NASDAQ Data Link 需要一把免费的 API 密钥。
#
# <a id="getting-an-api-key"></a>
#
# ### 申请 API 密钥
#
# 1. 打开 [NASDAQ Data Link](https://data.nasdaq.com/sign-up)。
# 2. 注册免费账户。
# 3. 依次打开 **Account Settings（账户设置）** 和 **API Key（API 密钥）**。
# 4. 将密钥加入仓库根目录的`.env`文件：
#
# ```bash
# QUANDL_API_KEY=your-api-key-here
# ```
#
# **提示**：环境变量可用旧名称`QUANDL_API_KEY`，也可用新名称`NASDAQ_DATA_LINK_API_KEY`，两种都受支持。

# %%
# 检查是否已配置 API 密钥。
api_key = os.getenv("QUANDL_API_KEY") or os.getenv("NASDAQ_DATA_LINK_API_KEY")
if api_key:
    # 显示文字：API 密钥：`{api_key[:8]}`……（已配置）
    print(f"API Key: {api_key[:8]}... (configured)")
else:
    # 显示文字：警告：在环境变量中没有找到 API 密钥。
    print("WARNING: No API key found in environment")
    print("Get free key at: https://data.nasdaq.com/sign-up")
    # 显示文字：将下列设置加入 .env 文件：QUANDL_API_KEY=your-key-here
    print("Add to .env file: QUANDL_API_KEY=your-key-here")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# 只需下载一次。这个数据集已经冻结，后续不会更新。


# %%
def download_us_equities(dry_run: bool = False, force: bool = False):
    # 中文说明
    # 从 NASDAQ Data Link 下载美国股票数据集。
    #
    # 参数：
    #     dry_run：若为 True，仅显示将要下载的内容。
    #     force：若为 True，即使数据已存在也重新下载。
    """Download US Equities dataset from NASDAQ Data Link.

    Args:
        dry_run: If True, show what would be downloaded without doing it
        force: If True, re-download even if data exists
    """
    from ml4t.data.providers.wiki_prices import WikiPricesProvider

    from utils import ML4T_DATA_PATH

    api_key = os.getenv("QUANDL_API_KEY") or os.getenv("NASDAQ_DATA_LINK_API_KEY")
    if not api_key and not dry_run:
        raise ValueError(
            "No API key found. Set QUANDL_API_KEY environment variable.\n"
            "Get free key at: https://data.nasdaq.com/sign-up"
        )

    output_dir = ML4T_DATA_PATH / "equities" / "market" / "us_equities"
    output_path = output_dir / "us_equities.parquet"

    # 显示文字：=== 美国股票数据下载 ===
    print("=== US Equities Download ===")
    # 显示文字：数据集：Quandl WIKI Prices
    print("Dataset: Quandl WIKI Prices")
    # 显示文字：覆盖期间：1962-01-02 至 2018-03-27（已冻结）
    print("Coverage: 1962-01-02 to 2018-03-27 (frozen)")
    # 显示文字：证券范围：约 3,199 家美国公司
    print("Symbols: ~3,199 US companies")
    # 显示文字：预计大小：约 650 MB
    print("Estimated size: ~650 MB")
    print(f"Output: {output_path}")

    if dry_run:
        # 显示文字：[试运行] 将下载以下内容：
        print("\n[DRY RUN] Would download:")
        # 显示文字：- 完整的 Wiki Prices 数据集
        print("  - Full Wiki Prices dataset")
        # 显示文字：- 只需下载一次（已冻结）
        print("  - One-time download (frozen dataset)")
        return

    # 检查已有数据。
    if output_path.exists() and not force:
        import polars as pl

        existing = pl.read_parquet(output_path)
        # 显示文字：数据已存在（`{len(existing):,}` 行）。
        print(f"\nData already exists ({len(existing):,} rows).")
        # 显示文字：如需重新下载，设置 force=True。
        print("Use force=True to re-download.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # 显示文字：正在下载……可能需要几分钟。
    print("\nDownloading... (this may take several minutes)\n")

    downloaded_path = WikiPricesProvider.download(
        output_path=output_dir,
        api_key=api_key,
    )

    # 如有需要，改为项目约定的标准文件名。
    if downloaded_path.name != "us_equities.parquet":
        final_path = output_dir / "us_equities.parquet"
        downloaded_path.rename(final_path)
        downloaded_path = final_path

    # 打印统计信息。
    provider = WikiPricesProvider(parquet_path=downloaded_path)
    stats = provider.get_dataset_stats()

    print("\n=== Complete ===")
    # 显示文字：总行数：`{stats['total_rows']:,}`
    print(f"Total rows: {stats['total_rows']:,}")
    print(f"Symbols: {stats['total_symbols']}")
    # 显示文字：日期范围：`{stats['date_range'][0]}` 至 `{stats['date_range'][1]}`
    print(f"Date range: {stats['date_range'][0]} to {stats['date_range'][1]}")
    # 显示文字：文件大小：`{stats['file_size_mb']:.1f}` MB
    print(f"File size: {stats['file_size_mb']:.1f} MB")
    # 显示文字：已保存至：`{downloaded_path}`
    print(f"Saved to: {downloaded_path}")


# %% [markdown]
# <a id="download-one-time"></a>
#
# ### 下载数据（仅需一次）

# %%
# 取消注释即可下载。
# download_us_equities()

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）

# %%
download_us_equities(dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载并探索数据
#
# 下载完成后，在本书各章可以使用下面的加载函数：

# %%
from data import load_us_equities

# 加载美国股票的全部数据。
df = load_us_equities()

print(f"Shape: {df.shape}")
print(f"Symbols: {df['symbol'].n_unique()}")
# 显示文字：日期范围：`{df['timestamp'].min()}` 至 `{df['timestamp'].max()}`
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
# 显示文字：内存占用：`{df.estimated_size('mb'):.1f}` MB
print(f"Memory: {df.estimated_size('mb'):.1f} MB")

# %%
# 数据结构
df.schema

# %%
# 数据预览。
df.head(10)

# %% [markdown]
# <a id="coverage-by-year"></a>
#
# ### 各年度的数据覆盖情况

# %%
# 统计每年有交易记录的证券代码数。
yearly = (
    df.with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(
        pl.col("symbol").n_unique().alias("n_symbols"),
        pl.len().alias("n_observations"),
    )
    .sort("year")
)
# 显示文字：逐年覆盖情况（最近 20 年）：
print("Coverage by year (last 20):")
yearly.tail(20)

# %% [markdown]
# <a id="top-symbols-by-volume"></a>
#
# ### 成交量居前的股票

# %%
# 按日均成交量列出排名靠前的股票。
top_volume = (
    df.group_by("symbol")
    .agg(
        pl.col("volume").mean().alias("avg_volume"),
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
        pl.len().alias("n_days"),
    )
    .sort("avg_volume", descending=True)
)
top_volume.head(20)

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH
from utils.paths import display_path

profile_path = ML4T_DATA_PATH / "equities" / "market" / "us_equities" / "us_equities_profile.json"
profile = load_profile(profile_path)

if profile is None:
    # 显示文字：在 `{display_path(profile_path)}` 没有找到数据概况文件。
    print(f"No profile at {display_path(profile_path)}")
    # 显示文字：构建数据集的程序通过 ml4t.data.storage.data_profile 将概况文件写到数据旁边。项目没有单独生成概况文件的脚本，本笔记本也不会写入该文件。
    print(
        "Profiles are written next to the data by whatever builds the dataset, through\n"
        "ml4t.data.storage.data_profile. There is no separate profile-generating script,\n"
        "and nothing in this notebook writes one."
    )
else:
    # 显示文字：=== 美国股票数据概况 ===
    print("=== US Equities Profile ===")
    # 显示文字：写入方：`{profile.source}`
    print(f"Written by {profile.source}")
    print(profile.summary())

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载选项
#
# 加载函数支持按证券代码和日期范围筛选：

# %%
# 指定证券代码。
tech_stocks = load_us_equities(symbols=["AAPL", "MSFT", "GOOGL"])
# 显示文字：科技股：`{tech_stocks.shape}`
print(f"Tech stocks: {tech_stocks.shape}")

# %%
# 日期范围。
recent = load_us_equities(start_date="2015-01-01")
print(f"2015 onwards: {recent.shape}")

# %%
# 组合使用筛选条件。
filtered = load_us_equities(
    symbols=["AAPL", "MSFT", "AMZN", "GOOGL", "FB"], start_date="2010-01-01", end_date="2018-12-31"
)
# 显示文字：5 只科技股，2010–2018 年：`{filtered.shape}`
print(f"5 tech stocks, 2010-2018: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 文档
#
# ### NASDAQ Data Link
# - [NASDAQ Data Link](https://data.nasdaq.com/)
# - [Wiki Prices 说明文档](https://data.nasdaq.com/databases/WIKIP)
# - [API 文档](https://docs.data.nasdaq.com/)
#
# <a id="dataset-columns"></a>
#
# ### 数据列
#
# | 列名 | 含义 |
# |---|---|
# | `date` | 交易日期 |
# | `symbol` | 股票代码 |
# | `open` | 开盘价（已调整） |
# | `high` | 最高价（已调整） |
# | `low` | 最低价（已调整） |
# | `close` | 收盘价（已调整） |
# | `volume` | 成交量 |
# | `adj_open` | 针对拆股和股息复权的开盘价 |
# | `adj_high` | 针对拆股和股息复权的最高价 |
# | `adj_low` | 针对拆股和股息复权的最低价 |
# | `adj_close` | 针对拆股和股息复权的收盘价 |
# | `adj_volume` | 复权成交量 |
# | `ex_dividend` | 除息金额 |
# | `split_ratio` | 拆股比例 |
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
#
# - **不含幸存者偏差**：纳入了已退市公司。
# - **复权价格**：针对拆股和股息作了调整。
# - **覆盖空档**：部分流动性较差的股票缺少个别交易日的数据。
# - **结束日期**：2018 年 3 月 27 日（数据集已冻结）。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# **这个数据集无法更新。**
#
# 2018 年 3 月，Quandl 停止免费维护 Wiki Prices，数据集随即冻结，无法取得 2018-03-27 之后的数据。
#
# <a id="alternatives-for-recent-data"></a>
#
# ### 获取较新数据的其他来源
#
# 对于 2018 年以后的美国股票数据，原文列出以下选择：
#
# | 提供方 | 覆盖期间 | 成本 |
# |---|---|---|
# | AlgoSeek | 2017–2021 年 | 随本仓库附带 |
# | 雅虎财经 | 持续更新 | 免费 |
# | Polygon.io | 持续更新 | 付费 |
# | Tiingo | 持续更新 | 基础服务免费，高级服务付费 |
#
# AlgoSeek 的标普 500 日线数据（638 个证券代码，2017–2021 年）随仓库附在`data/equities/market/sp500/daily_bars.parquet`，可用`load_sp500_daily_bars()`加载。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |---|---|
# | 证券范围 | 3,199 家美国公司 |
# | 数据频率 | 日频 OHLCV |
# | 覆盖期间 | 1962–2018 年（已冻结） |
# | 提供方 | NASDAQ Data Link（API 密钥免费） |
# | 加载函数 | `load_us_equities(symbols, start_date, end_date)` |
#
# **主要用途**：历史回测，以及在 2019 年以前的数据上训练机器学习模型。
# **局限**：数据集已冻结，最后一个月是 2018 年 3 月。
