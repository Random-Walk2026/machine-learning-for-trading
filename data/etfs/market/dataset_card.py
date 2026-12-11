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
# <a id="etf-universe-dataset"></a>
#
# # ETF 投资范围数据集
#
# 本数据集包括 9 个类别的 100 只 ETF，覆盖多种资产，可用于动量策略和跨资产策略研究。
#
# | 属性 | 取值 |
# |---|---|
# | **提供方** | 雅虎财经（Yahoo Finance） |
# | **资产类别** | 多资产（股票、固定收益、大宗商品、货币） |
# | **频率** | 日频 |
# | **证券代码数** | 100 只 ETF |
# | **覆盖期间** | 2006–2025 年 |
# | **大小** | 约 16 MB |
# | **API 密钥** | 无需密钥（免费） |
# | **加载函数** | `load_etfs()` |

# %%
# 中文说明
# ETF 投资范围：下载、探索与更新数据的流程。
"""ETF Universe - download, explore, and update workflow."""

import json
from pathlib import Path

import polars as pl
import yaml

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# ETF 投资范围定义在`config.yaml`中。这里列出的是**候选池**；在第 6 章定义策略时，还会依据流动性、可用历史长度和相关性聚类结果进一步筛选。

# %%
# 读取并显示配置。
config_path = Path("config.yaml")
config = yaml.safe_load(config_path.read_text())
etf_config = config["etfs"]

# 显示文字：=== ETF 配置 ===
print("=== ETF Configuration ===")
print(f"Provider: {etf_config['provider']}")
# 显示文字：日期范围：`{etf_config['start']}` 至 `{etf_config['end']}`
print(f"Date range: {etf_config['start']} to {etf_config['end']}")
# 显示文字：数据频率：`{etf_config['frequency']}`
print(f"Frequency: {etf_config['frequency']}")
print(f"\nCategories ({len(etf_config['tickers'])}):")
for category, info in etf_config["tickers"].items():
    symbols = info["symbols"]
    print(f"  {category}: {len(symbols)} ETFs")

total_etfs = sum(len(info["symbols"]) for info in etf_config["tickers"].values())
# 显示文字：合计：`{total_etfs}` 只 ETF
print(f"\nTotal: {total_etfs} ETFs")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥设置
#
# **无需 API 密钥。** 雅虎财经的数据免费向公众开放。
#
# `ml4t-data`库会自动控制请求频率，以免被雅虎财经拦截。

# %%
# 显示文字：雅虎财经的数据公开可用，无需 API 密钥。
print("Yahoo Finance requires no API key - data is publicly available.")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# 下载使用`ml4t-data`库。它会处理以下事项：
#
# - 控制请求频率（批次之间等待 1 秒）。
# - 失败的请求自动重试。
# - 使用统一的数据结构输出。
#
# **提示**：首次下载全部 100 只 ETF 通常需要约 2–3 分钟。


# %%
def download_etf_data(dry_run: bool = False, force: bool = False, symbols: list[str] | None = None):
    # 中文说明
    # 从雅虎财经下载 ETF 数据。
    #
    # 参数：
    #     dry_run：若为 True，仅显示将要下载的内容。
    #     force：若为 True，即使数据已存在也重新下载。
    #     symbols：指定需要下载的证券代码，默认取配置中的全部代码。
    """Download ETF data from Yahoo Finance.

    Args:
        dry_run: If True, show what would be downloaded without doing it
        force: If True, re-download even if data exists
        symbols: Specific symbols to download (default: all from config)
    """
    from ml4t.data.providers import YahooFinanceProvider

    from utils import ML4T_DATA_PATH

    # 读取配置。
    config = yaml.safe_load(config_path.read_text())
    etf_config = config["etfs"]

    # 将分组列出的证券代码展开为一个列表。
    if symbols is None:
        symbols = []
        for category_info in etf_config["tickers"].values():
            symbols.extend(category_info["symbols"])

    output_dir = ML4T_DATA_PATH / "etfs" / "market"
    output_path = output_dir / "etf_universe.parquet"

    # 显示文字：=== ETF 数据下载 ===
    print("=== ETF Download ===")
    print(f"Symbols: {len(symbols)}")
    # 显示文字：日期范围：`{etf_config['start']}` 至 `{etf_config['end']}`
    print(f"Date range: {etf_config['start']} to {etf_config['end']}")
    print(f"Output: {output_path}")

    if dry_run:
        # 显示文字：[试运行] 将下载以下内容：
        print("\n[DRY RUN] Would download:")
        for i, symbol in enumerate(symbols, 1):
            print(f"  {i:3}. {symbol}")
        return

    # 检查已有数据。
    if output_path.exists() and not force:
        existing = pl.read_parquet(output_path)
        existing_symbols = set(existing["symbol"].unique().to_list())
        missing = [s for s in symbols if s not in existing_symbols]
        if not missing:
            # 显示文字：全部 `{len(symbols)}` 只 ETF 的数据均已下载。
            print(f"\nAll {len(symbols)} ETFs already downloaded.")
            # 显示文字：如需重新下载，设置 force=True。
            print("Use force=True to re-download.")
            return existing
        # 显示文字：已找到 `{len(existing_symbols)}` 只 ETF 的数据，正在下载缺少的 `{len(missing)}` 只……
        print(f"Found {len(existing_symbols)} existing, downloading {len(missing)} missing...")
        symbols = missing

    # 初始化数据提供方并开始下载。
    provider = YahooFinanceProvider()
    print(f"\nDownloading {len(symbols)} ETFs...")

    etf_data = provider.fetch_batch_ohlcv(
        symbols=symbols,
        start=etf_config["start"],
        end=etf_config["end"],
        frequency="daily",
        chunk_size=50,
        delay_seconds=1.0,
    )

    # 如有已有数据，则将其与新下载的数据合并。
    if output_path.exists() and not force:
        existing = pl.read_parquet(output_path)
        etf_data = pl.concat([existing, etf_data])

    # 保存数据。
    output_dir.mkdir(parents=True, exist_ok=True)
    etf_data.write_parquet(output_path)

    print("\n=== Complete ===")
    # 显示文字：总行数：`{len(etf_data):,}`
    print(f"Total rows: {len(etf_data):,}")
    print(f"Symbols: {etf_data['symbol'].n_unique()}")
    # 显示文字：日期范围：`{etf_data['timestamp'].min()}` 至 `{etf_data['timestamp'].max()}`
    print(f"Date range: {etf_data['timestamp'].min()} to {etf_data['timestamp'].max()}")
    # 显示文字：已保存至：`{output_path}`
    print(f"Saved to: {output_path}")

    return etf_data


# %% [markdown]
# <a id="download-all-etfs"></a>
#
# ### 下载全部 ETF

# %%
# 取消注释即可下载全部 ETF 数据。
# download_etf_data()

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）
#
# 只查看将要下载的内容，不实际下载：

# %%
download_etf_data(dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载并探索数据
#
# 下载完成后，在本书各章可以使用下面的加载函数：

# %%
from data import load_etfs

# 加载全部 ETF 数据。
df = load_etfs()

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
# 数据预览
df.head(10)

# %% [markdown]
# <a id="coverage-by-symbol"></a>
#
# ### 各证券代码的数据覆盖情况

# %%
# 按证券代码统计覆盖情况和基本指标。
coverage = (
    df.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
        pl.len().alias("n_bars"),
        pl.col("volume").mean().alias("avg_daily_volume"),
    )
    .sort("avg_daily_volume", descending=True)
)
coverage.head(20)

# %% [markdown]
# <a id="category-summary"></a>
#
# ### 按类别汇总

# %%
# 根据配置建立证券代码与类别之间的映射。
category_map = {}
for category, info in etf_config["tickers"].items():
    for symbol in info["symbols"]:
        category_map[symbol] = category

df_with_cat = df.with_columns(pl.col("symbol").replace(category_map).alias("category"))

category_summary = (
    df_with_cat.group_by("category")
    .agg(
        pl.col("symbol").n_unique().alias("n_symbols"),
        pl.col("timestamp").min().alias("earliest"),
        pl.col("timestamp").max().alias("latest"),
        pl.col("volume").mean().alias("avg_volume"),
    )
    .sort("n_symbols", descending=True)
)
category_summary

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况
#
# 数据概况文件记录数据集的结构、统计特征与质量指标，保存在数据文件旁边。

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH

profile_path = ML4T_DATA_PATH / "etfs" / "market" / "etf_universe_profile.json"
profile = load_profile(profile_path)

if profile is None:
    # 显示文字：在 `{profile_path}` 没有找到数据概况文件。
    print(f"No profile at {profile_path}")
    # 显示文字：构建数据集的程序会通过 ml4t.data.storage.data_profile 将概况文件写到数据旁边；负责构建的可以是本目录中的下载脚本，也可以是它调用的 ml4t-data 加载器。项目没有单独生成概况文件的脚本，本笔记本也不会写入该文件。
    print(
        "Profiles are written next to the data by whatever builds the dataset - the\n"
        "download script in this directory, or the ml4t-data loader it drives - through\n"
        "ml4t.data.storage.data_profile. There is no separate profile-generating script,\n"
        "and nothing in this notebook writes one."
    )
else:
    # 显示文字：=== ETF 投资范围数据概况 ===
    print("=== ETF Universe Profile ===")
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
spy_qqq = load_etfs(symbols=["SPY", "QQQ"])
# 显示文字：只选 SPY 和 QQQ：`{spy_qqq.shape}`
print(f"SPY + QQQ only: {spy_qqq.shape}")

# %%
# 日期范围。
recent = load_etfs(start_date="2024-01-01")
print(f"2024 onwards: {recent.shape}")

# %%
# 组合使用筛选条件。
filtered = load_etfs(
    symbols=["SPY", "QQQ", "IWM", "TLT", "GLD"], start_date="2020-01-01", end_date="2023-12-31"
)
print(f"5 ETFs, 2020-2023: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 文档
#
# <a id="yahoo-finance"></a>
#
# ### 雅虎财经
# - [雅虎财经 API 文档（非官方）](https://python-yahoofinance.readthedocs.io/)
# - 请求频率限制：每小时约 2000 次请求（由 ml4t-data 处理）。
#
# <a id="etf-categories"></a>
#
# ### ETF 类别
#
# | 类别 | 数量 | 说明 |
# |---|---|---|
# | `us_equity_broad` | 10 | 大盘、中盘、小盘及等权重股票 |
# | `us_equity_style` | 10 | 价值、成长、动量、股息风格 |
# | `us_sectors` | 13 | SPDR 行业 ETF，以及房地产 |
# | `international_developed` | 18 | 欧洲、澳大拉西亚及远东（EAFE）、欧洲、日本，以及单一国家 ETF |
# | `emerging_markets` | 11 | 新兴市场宽基 ETF，以及中国、巴西、印度等市场 |
# | `fixed_income` | 15 | 美国国债、公司债、高收益债、美国通胀保值国债（TIPS） |
# | `commodities` | 9 | 黄金、白银、石油及综合大宗商品 |
# | `specialty` | 10 | 生物技术、半导体、地区银行等专项主题 |
# | `currency` | 4 | 美元、欧元、日元、英镑货币 ETF |
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
#
# - 成交量记录的是 ETF 本身的实际成交量。
# - 复权收盘价计入股息和拆股的影响。
# - 部分 ETF 的历史较短，可查看覆盖情况中的`first_date`。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 要获取最新数据，请重新执行下载：
#
# ```python
# # Update to latest available data
# download_etf_data()
#
# # Force full re-download
# download_etf_data(force=True)
# ```
#
# <!-- ml4t-zh-fence:f741653c47fbf509 -->
# **代码注释（中文对照）**
#
# - 第 1 行：更新至可获取的最新数据。
# - 第 4 行：强制重新下载完整数据。
# <!-- /ml4t-zh-fence -->
#
# **提示**：要延长数据的覆盖期间，在重新下载之前更新`config.yaml`中的`end`日期。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |---|---|
# | 证券代码 | 9 个类别，共 100 只 ETF |
# | 数据频率 | 日频 |
# | 覆盖期间 | 2006–2025 年 |
# | 提供方 | 雅虎财经（免费） |
# | 配置 | `config.yaml` |
# | 加载函数 | `load_etfs(symbols, start_date, end_date)` |
# | 数据概况 | `$ML4T_DATA_PATH/etfs/market/etf_universe_profile.json` |
#
# **提示**：这里列的是**候选池**。第 6 章会根据流动性、可用历史长度和相关性聚类结果，筛选出约 80 只 ETF。
