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
# <a id="fx-pairs-dataset"></a>
#
# # 外汇货币对数据集
#
# G10 主要货币对与交叉盘的开盘价、最高价、最低价、收盘价和成交量（OHLCV）。
#
# | 属性 | 取值 |
# |---|---|
# | **提供方** | OANDA |
# | **资产类别** | 货币 |
# | **频率** | 日线、4 小时线 |
# | **交易标的** | 20 个外汇货币对 |
# | **覆盖期间** | 2011–2025 年 |
# | **大小** | 约 17 MB |
# | **API 密钥** | `OANDA_API_KEY`（免费） |
# | **加载函数** | `load_fx_pairs()` |

# %%
# 中文说明
# 外汇货币对：下载、探索与更新数据的流程。
"""FX Pairs - download, explore, and update workflow."""

import os
from pathlib import Path

import polars as pl
import yaml
from dotenv import load_dotenv

# 加载环境变量。
load_dotenv()

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 外汇数据集的配置指定要下载的货币对、日期范围和可用的数据频率。所有参数均保存在`config.yaml`中。

# %%
# 读取并显示配置。
config_path = Path("config.yaml")
config = yaml.safe_load(config_path.read_text())

# 显示文字：=== 外汇数据配置 ===
print("=== FX Configuration ===")
print(f"Provider: {config['fx']['provider']}")
# 显示文字：日期范围：`{config['fx']['start']}` 至 `{config['fx']['end']}`
print(f"Date range: {config['fx']['start']} to {config['fx']['end']}")
print(f"Frequencies: {config['fx']['frequencies']}")
# 显示文字：按类别列出的货币对：
print("\nPairs by category:")
for category, info in config["fx"]["pairs"].items():
    pairs = info["pairs"]
    print(f"  {category.capitalize()} ({len(pairs)}): {', '.join(pairs)}")

total_pairs = sum(len(info["pairs"]) for info in config["fx"]["pairs"].values())
# 显示文字：合计：`{total_pairs}` 个货币对
print(f"\nTotal: {total_pairs} pairs")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥设置
#
# OANDA 为历史外汇数据提供免费的 API 访问。
#
# <a id="getting-an-oanda-api-key"></a>
#
# ### 获取 OANDA API 密钥
#
# 1. 在 [OANDA](https://www.oanda.com/) 注册免费模拟账户。
# 2. 在账户设置中打开 **Manage API Access（管理 API 访问）**。
# 3. 生成一个新的 API 令牌。
# 4. 将它添加到仓库根目录的`.env`文件中：
#
# ```bash
# OANDA_API_KEY=your-api-key-here
# ```
#
# 密钥通常形如`xxxxxxxx-yyyyyyyy`，两部分之间用连字符分隔。

# %%
# 检查是否已配置 API 密钥。
api_key = os.getenv("OANDA_API_KEY")
if api_key:
    # 显示密钥的一部分供核对（前 8 个字符）。
    print(f"OANDA_API_KEY: {api_key[:8]}... (configured)")
else:
    # 显示文字：警告：环境中未设置OANDA_API_KEY。
    print("WARNING: OANDA_API_KEY not set in environment")
    # 显示文字：将下列设置加入 .env 文件：OANDA_API_KEY=your-key-here
    print("Add to .env file: OANDA_API_KEY=your-key-here")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# 下载使用`ml4t-data`库，负责以下事项：
#
# - 控制请求频率（OANDA 每秒允许 100 个请求）。
# - 验证数据。
# - 使用统一的数据结构输出。
#
# **提示**：首次下载时，每种频率约需 30 秒（每种均有 20 个货币对）。


# %%
def download_fx_data(frequency: str = "4h", dry_run: bool = False):
    # 中文说明
    # 从 OANDA 下载外汇数据。
    #
    # 参数：
    #     frequency："daily"（日线）或 "4h"（4 小时线）。
    #     dry_run：若为 True，仅显示将要下载的内容。
    """Download FX data from OANDA.

    Args:
        frequency: "daily" or "4h"
        dry_run: If True, show what would be downloaded without doing it
    """
    from ml4t.data.providers.oanda import OandaProvider

    from utils import ML4T_DATA_PATH

    api_key = os.getenv("OANDA_API_KEY")
    if not api_key:
        raise ValueError("OANDA_API_KEY not set. See API Key Setup section.")

    # 读取配置。
    config = yaml.safe_load(config_path.read_text())
    fx_config = config["fx"]

    # 将分组列出的货币对展开为一个列表。
    pairs = []
    for category_info in fx_config["pairs"].values():
        pairs.extend(category_info["pairs"])

    output_dir = ML4T_DATA_PATH / "fx" / "market"
    output_path = output_dir / f"{frequency}.parquet"

    # 显示文字：=== 外汇数据下载（`{frequency}`）===
    print(f"=== FX Download ({frequency}) ===")
    print(f"Pairs: {len(pairs)}")
    # 显示文字：日期范围：`{fx_config['start']}` 至 `{fx_config['end']}`
    print(f"Date range: {fx_config['start']} to {fx_config['end']}")
    print(f"Output: {output_path}")

    if dry_run:
        # 显示文字：[试运行] 将下载以下内容：
        print("\n[DRY RUN] Would download:")
        for pair in pairs:
            print(f"  {pair}")
        return

    # 初始化数据提供方。
    provider = OandaProvider(api_key=api_key)

    # 逐个下载货币对。
    all_data = []
    print(f"\nDownloading {len(pairs)} pairs...")
    for pair in pairs:
        print(f"  {pair}...", end=" ", flush=True)
        try:
            # OANDA 使用EUR_USD格式，两个货币代码之间以下划线分隔。
            oanda_pair = f"{pair[:3]}_{pair[3:]}"
            df = provider.fetch_ohlcv(oanda_pair, fx_config["start"], fx_config["end"], frequency)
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
    print(f"Pairs: {combined['symbol'].n_unique()}")
    # 显示文字：日期范围：`{combined['timestamp'].min()}` 至 `{combined['timestamp'].max()}`
    print(f"Date range: {combined['timestamp'].min()} to {combined['timestamp'].max()}")
    # 显示文字：已保存至：`{output_path}`
    print(f"Saved to: {output_path}")

    return combined


# %% [markdown]
# <a id="download-daily-data"></a>
#
# ### 下载日线数据

# %%
# 取消注释即可下载日线数据。
# download_fx_data(frequency="daily")

# %% [markdown]
# <a id="download-4-hourly-data"></a>
#
# ### 下载 4 小时线数据

# %%
# 取消注释即可下载 4 小时线数据。
# download_fx_data(frequency="4h")

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）
#
# 只查看将要下载的内容，不实际下载：

# %%
download_fx_data(frequency="4h", dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载并探索数据
#
# 下载完成后，在本书各章可以使用下面的加载函数：

# %%
from data import load_fx_pairs

# 加载 4 小时线数据（默认频率）。
df = load_fx_pairs()

print(f"Shape: {df.shape}")
print(f"Pairs: {df['symbol'].n_unique()}")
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

# %%
# 可用的货币对。
print("Available pairs:")
for i, pair in enumerate(sorted(df["symbol"].unique().to_list()), 1):
    print(f"  {i:2}. {pair}")

# %% [markdown]
# <a id="coverage-by-pair"></a>
#
# ### 各货币对的数据覆盖情况

# %%
# 按货币对统计覆盖情况和基本指标。
coverage = (
    df.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
        pl.len().alias("n_bars"),
        pl.col("close").mean().alias("avg_price"),
    )
    .sort("symbol")
)
coverage

# %% [markdown]
# <a id="volatility-analysis"></a>
#
# ### 波动率分析

# %%
# 计算各货币对的年化波动率。
fx_vol = (
    df.with_columns(pl.col("close").pct_change().over("symbol").alias("returns"))
    .group_by("symbol")
    .agg(
        (pl.col("returns").std() * (252 * 6) ** 0.5).alias("annual_vol"),  # 4 小时线每天有 6 根。
    )
    .sort("annual_vol", descending=True)
)
fx_vol

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况
#
# 数据概况文件记录数据集的结构、统计特征与质量指标，保存在数据文件旁边。

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH
from utils.paths import display_path

profile_path = ML4T_DATA_PATH / "fx" / "market" / "4h_profile.json"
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
    # 显示文字：=== 外汇 4 小时线数据概况 ===
    print("=== FX 4h Profile ===")
    # 显示文字：写入方：`{profile.source}`
    print(f"Written by {profile.source}")
    print(profile.summary())

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载选项
#
# 加载函数支持按数据频率、货币对和日期范围筛选：

# %%
# 选择日频数据。
daily = load_fx_pairs(frequency="daily")
# 显示文字：日线数据：`{daily.shape}`
print(f"Daily data: {daily.shape}")

# %%
# 指定货币对。
majors = load_fx_pairs(pairs=["EUR_USD", "GBP_USD", "USD_JPY"])
# 显示文字：仅主要货币对：`{majors.shape}`
print(f"Majors only: {majors.shape}")

# %%
# 日期范围。
recent = load_fx_pairs(start_date="2024-01-01")
print(f"2024 onwards: {recent.shape}")

# %%
# 组合使用筛选条件。
filtered = load_fx_pairs(
    frequency="daily", pairs=["EUR_USD", "GBP_USD"], start_date="2020-01-01", end_date="2023-12-31"
)
# 显示文字：EUR/GBP 在 2020–2023 年的日线数据：`{filtered.shape}`
print(f"EUR/GBP daily 2020-2023: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 文档
#
# ### OANDA API
# - [OANDA REST API 文档](https://developer.oanda.com/rest-live-v20/introduction/)
# - [交易品种列表](https://developer.oanda.com/rest-live-v20/pricing-ep/)
#
# <a id="fx-market-conventions"></a>
#
# ### 外汇市场惯例
#
# - 货币对按“基础货币/报价货币”（BASE/QUOTE）排列。原文将 EUR/USD 的例子写为“每美元折合的欧元数”。译注：这里的方向写反了；与本仓库外汇案例采用的定义一致，EUR/USD 实际表示每欧元折合的美元数。
# - 主要货币对包含美元；交叉盘不包含美元。
# - 一个标准手等于 100,000 单位的基础货币。
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
#
# - OANDA 提供中间价，即买价与卖价的平均值。
# - 成交量仅反映 OANDA 平台内部的交易量，全球外汇市场的总成交量并不在内。
# - 周末的数据空档属正常情况（外汇市场从美国东部时间周五下午 5 点休市，到周日下午 5 点重新开市）。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 要取得最新数据，请重新执行下载：
#
# ```python
# # Update to latest available data
# download_fx_data(frequency="4h")
# download_fx_data(frequency="daily")
# ```
#
# <!-- ml4t-zh-fence:1026786cc9630915 -->
# **代码注释（中文对照）**
#
# - 第 1 行：更新至可获取的最新数据。
# <!-- /ml4t-zh-fence -->
#
# 如果配置中的结束日期超出已有数据的范围，`ml4t-data`库会自动增量更新。
#
# **提示**：要延长覆盖期间，在重新下载之前更新`config.yaml`中的`end`日期。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |---|---|
# | 货币对 | 20 个（4 个主要货币对、3 个商品货币对、13 个交叉盘） |
# | 数据频率 | 日线、4 小时线 |
# | 覆盖期间 | 2011–2025 年 |
# | 提供方 | OANDA（API 密钥免费） |
# | 配置 | `config.yaml` |
# | 加载函数 | `load_fx_pairs(frequency, pairs, start_date, end_date)` |
# | 数据概况 | `$ML4T_DATA_PATH/fx/market/{frequency}_profile.json` |
