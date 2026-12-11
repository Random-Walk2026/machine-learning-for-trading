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
# <a id="cme-futures-dataset"></a>
#
# # CME 期货数据集
#
# 由 Databento 提供的芝商所（CME Group）连续期货合约数据。
#
# | 属性 | 取值 |
# |---|---|
# | **提供方** | Databento |
# | **资产类别** | 期货（股指、利率、能源、金属、外汇及农产品） |
# | **频率** | 小时线，以及由小时线汇总的日线 |
# | **品种数** | 30 个核心品种，另有 6 个扩展品种 |
# | **覆盖期间** | 2011–2025 年 |
# | **大小** | 约 500 MB |
# | **API 密钥** | `DATABENTO_API_KEY`（**付费**） |
# | **加载函数** | `load_cme_futures()` |
#
# **注意**：Databento 是付费数据提供方。每次下载之前都应先估算费用。

# %%
# 中文说明
# CME 期货：下载、探索与更新数据的流程。
"""CME Futures - download, explore, and update workflow."""

import json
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
# 期货的品种范围定义在`config.yaml`。其中的 30 个核心品种涵盖股指、美国国债、能源、金属、货币和农产品。

# %%
# 读取并显示配置。
config_path = Path("config.yaml")
config = yaml.safe_load(config_path.read_text())

# 显示文字：=== CME 期货配置 ===
print("=== CME Futures Configuration ===")
print(f"Dataset: {config['dataset']}")
print(f"Schema: {config['schema']}")
# 显示文字：换月方式：`{config['roll_type']}`（按成交量）
print(f"Roll type: {config['roll_type']} (volume-based)")
# 显示文字：合约期限：`{config['tenors']}`（近月、次近月、第三近月）
print(f"Tenors: {config['tenors']} (front, second, third month)")
# 显示文字：日期范围：`{config['default_start']}` 至 `{config['default_end']}`
print(f"Date range: {config['default_start']} to {config['default_end']}")
# 显示文字：品种类别：
print("\nProduct categories:")

# 按类别统计品种数量。
categories = {}
for product, info in config["products"].items():
    cat = info.get("category", "unknown")
    categories[cat] = categories.get(cat, 0) + 1

for cat, count in sorted(categories.items()):
    print(f"  {cat}: {count} products")

# 显示文字：核心品种总数：`{len(config['products'])}`
print(f"\nTotal core products: {len(config['products'])}")
# 显示文字：扩展品种数：`{len(config.get('extension_products', {}))}`
print(f"Extension products: {len(config.get('extension_products', {}))}")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥设置
#
# **Databento 是付费数据提供方。** 按原文所列方案，新账户可获 125 美元免费额度。
#
# <a id="getting-a-databento-api-key"></a>
#
# ### 申请 Databento API 密钥
#
# 1. 到 [Databento](https://databento.com/signup) 注册（原文所列免费额度为 125 美元）。
# 2. 在控制台中打开 **API Keys（API 密钥）**。
# 3. 创建一把新的 API 密钥。
# 4. 将密钥加入仓库根目录的`.env`文件：
#
# ```bash
# DATABENTO_API_KEY=db-your-api-key-here
# ```
#
# <a id="cost-reference"></a>
#
# ### 费用参考
#
# | 数据类型 | 估算费用 |
# |---|---|
# | 小时级 OHLCV | 每个品种每年约 0.50–1.00 美元 |
# | 日频 OHLCV | 每个品种每年约 0.05–0.10 美元 |
# | 全部 30 个品种 × 15 年 | 约 75–100 美元 |
#
# **每次下载前都要先运行费用估算！**

# %%
# 检查是否已配置 API 密钥。
api_key = os.getenv("DATABENTO_API_KEY")
if api_key:
    # 显示部分密钥供核对。
    print(f"DATABENTO_API_KEY: {api_key[:8]}... (configured)")
else:
    # 显示文字：警告：环境中未设置DATABENTO_API_KEY。
    print("WARNING: DATABENTO_API_KEY not set in environment")
    print("Sign up at: https://databento.com/signup ($125 free credit)")
    # 显示文字：将下列设置加入 .env 文件：DATABENTO_API_KEY=db-your-key-here
    print("Add to .env file: DATABENTO_API_KEY=db-your-key-here")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# **重要**：每次下载之前都要先估算费用。
#
# 下载程序的做法如下：
#
# - 按品种和年份进行 Hive 分区，便于高效更新。
# - 每个品种只调用一次 API 就获取完整日期区间，以节约费用。
# - 将 V0、V1、V2 三个期限（近月、次近月、第三近月）的数据逐行堆叠存储。


# %%
def estimate_futures_cost(products: list[str] | None = None) -> float:
    # 中文说明
    # 估算从 Databento 下载数据的费用。
    #
    # 参数：
    #     products：指定需要估价的品种，默认使用配置中的所有品种。
    #
    # 返回值：
    #     以美元表示的预计费用。
    """Estimate download cost from Databento.

    Args:
        products: Specific products to estimate (default: all from config)

    Returns:
        Estimated cost in USD
    """
    import databento as db

    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        raise ValueError("DATABENTO_API_KEY not set. See API Key Setup section.")

    # 读取配置。
    config = yaml.safe_load(config_path.read_text())

    if products is None:
        products = list(config["products"].keys())

    client = db.Historical()
    total_cost = 0.0

    # 显示文字：=== 费用估算 ===
    print("=== Cost Estimation ===")
    print(f"Products: {len(products)}")
    print(f"Tenors: {config['tenors']}")
    # 显示文字：日期范围：`{config['default_start']}` 至 `{config['default_end']}`
    print(f"Date range: {config['default_start']} to {config['default_end']}")
    print()

    for product in products:
        product_info = config["products"].get(product, {})
        start = product_info.get("start", config["default_start"])

        # 构造连续合约代码。
        symbols = [f"{product}.{config['roll_type']}.{pos}" for pos in config["tenors"]]

        try:
            cost = client.metadata.get_cost(
                dataset=config["dataset"],
                symbols=symbols,
                schema=config["schema"],
                start=start,
                end=config["default_end"],
                stype_in="continuous",
            )
            total_cost += cost
            print(f"  {product}: ${cost:.2f}")
        except Exception as e:
            # 显示文字：`{product}`：错误——`{e}`
            print(f"  {product}: ERROR - {e}")

    print(f"\n{'=' * 40}")
    print(f"TOTAL ESTIMATED COST: ${total_cost:.2f}")
    print(f"{'=' * 40}")

    return total_cost


def download_futures_data(
    products: list[str] | None = None,
    dry_run: bool = True,  # 为避免误触下载，默认设置dry_run=True。
    force: bool = False,
):
    # 中文说明
    # 从 Databento 下载 CME 期货数据。
    #
    # 参数：
    #     products：指定下载的品种，默认为配置中的全部品种。
    #     dry_run：若为 True，只显示将要下载的内容（默认值为 True）。
    #     force：若为 True，即使数据已存在也重新下载。
    """Download CME futures data from Databento.

    Args:
        products: Specific products to download (default: all from config)
        dry_run: If True, show what would be downloaded without doing it (DEFAULT: True)
        force: If True, re-download even if data exists
    """
    import databento as db

    from utils import ML4T_DATA_PATH

    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        raise ValueError("DATABENTO_API_KEY not set. See API Key Setup section.")

    # 读取配置。
    config = yaml.safe_load(config_path.read_text())

    if products is None:
        products = list(config["products"].keys())

    output_dir = ML4T_DATA_PATH / "futures" / "market" / "continuous" / "hourly"

    # 显示文字：=== CME 期货数据下载 ===
    print("=== CME Futures Download ===")
    print(f"Products: {len(products)}")
    print(f"Tenors: {config['tenors']}")
    print(f"Date range: {config['default_start']} to {config['default_end']}")
    print(f"Output: {output_dir}")

    if dry_run:
        # 显示文字：[试运行] 将下载以下内容：
        print("\n[DRY RUN] Would download:")
        for product in products:
            product_info = config["products"].get(product, {})
            start = product_info.get("start", config["default_start"])
            print(f"  {product}: {start} to {config['default_end']}")
        # 显示文字：执行estimate_futures_cost() 查看预计费用。
        print("\nRun estimate_futures_cost() to see cost estimate.")
        # 显示文字：设为dry_run=False 才会实际下载。
        print("Set dry_run=False to actually download.")
        return

    # 初始化客户端。
    client = db.Historical()
    total_rows = 0

    print(f"\nDownloading {len(products)} products...")
    for product in products:
        product_info = config["products"].get(product, {})
        start = product_info.get("start", config["default_start"])

        # 检查已有数据。
        product_dir = output_dir / f"product={product}"
        if product_dir.exists() and not force:
            existing_years = list(product_dir.glob("year=*/data.parquet"))
            if existing_years:
                # 显示文字：`{product}`：数据已存在（覆盖 `{len(existing_years)}` 年）。若要重新下载，设置 force=True。
                print(
                    f"  {product}: Already exists ({len(existing_years)} years). Use force=True to re-download."
                )
                continue

        # 构造连续合约代码。
        symbols = [f"{product}.{config['roll_type']}.{pos}" for pos in config["tenors"]]

        print(f"  {product}...", end=" ", flush=True)
        try:
            data = client.timeseries.get_range(
                dataset=config["dataset"],
                symbols=symbols,
                schema=config["schema"],
                start=start,
                end=config["default_end"],
                stype_in="continuous",
            )

            df = data.to_df()
            if len(df) == 0:
                # 显示文字：警告（没有数据）
                print("WARNING (no data)")
                continue

            # 转换为 Polars 格式并添加元数据。
            df_pl = pl.from_pandas(df.reset_index())
            df_pl = df_pl.with_columns(pl.lit(product).alias("product"))

            # 从合约代码中提取期限序号，例如 ES.v.0 对应 0。
            if "symbol" in df_pl.columns:
                df_pl = df_pl.with_columns(
                    pl.col("symbol")
                    .str.extract(rf"\.{config['roll_type']}\.(\d+)$", 1)
                    .cast(pl.Int8)
                    .alias("tenor")
                )

            # 按年份分区。
            df_pl = df_pl.with_columns(pl.col("ts_event").dt.year().alias("year"))

            for year in df_pl["year"].unique().sort().to_list():
                year_data = df_pl.filter(pl.col("year") == year)
                year_dir = output_dir / f"product={product}" / f"year={year}"
                year_dir.mkdir(parents=True, exist_ok=True)
                year_data.sort(["ts_event", "symbol"]).write_parquet(year_dir / "data.parquet")

            total_rows += len(df_pl)
            # 显示文字：成功（`{len(df_pl):,}` 行）
            print(f"OK ({len(df_pl):,} rows)")

        except Exception as e:
            # 显示文字：错误：`{e}`
            print(f"ERROR: {e}")

    print("\n=== Complete ===")
    # 显示文字：总行数：`{total_rows:,}`
    print(f"Total rows: {total_rows:,}")
    print(f"Output: {output_dir}")


# %% [markdown]
# <a id="estimate-cost-always-do-this-first"></a>
#
# ### 估算费用（务必先执行这一步）

# %%
# 取消注释即可估算全部品种的费用。
# estimate_futures_cost()

# 仅估算指定品种的费用。
# estimate_futures_cost(products=["ES", "NQ", "CL", "GC"])

# %% [markdown]
# <a id="download-data"></a>
#
# ### 下载数据
#
# **注意**：这一步会消耗 Databento 账户额度！

# %%
# 默认为试运行，只显示将要下载的内容。
download_futures_data(dry_run=True)

# %%
# 核对费用估算后，取消注释才会实际下载。
# download_futures_data(dry_run=False)

# 只下载指定品种。
# download_futures_data(products=["ES", "NQ"], dry_run=False)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载并探索数据
#
# 下载完成后，在本书各章可以使用下面的加载函数：

# %%
from data import load_cme_futures

# 加载日频连续合约数据（默认）。
df = load_cme_futures(frequency="daily")

print(f"Shape: {df.shape}")
print(f"Products: {df['product'].n_unique()}")
# 显示文字：日期范围：`{df['session_date'].min()}` 至 `{df['session_date'].max()}`
print(f"Date range: {df['session_date'].min()} to {df['session_date'].max()}")
# 显示文字：内存占用：`{df.estimated_size('mb'):.1f}` MB
print(f"Memory: {df.estimated_size('mb'):.1f} MB")

# %%
# 数据结构
df.schema

# %%
# 数据预览。
df.head(10)

# %% [markdown]
# <a id="coverage-by-product"></a>
#
# ### 各品种的数据覆盖情况

# %%
# 按品种统计覆盖情况和基本指标。
coverage = (
    df.group_by("product")
    .agg(
        pl.col("session_date").min().alias("first_date"),
        pl.col("session_date").max().alias("last_date"),
        pl.len().alias("n_bars"),
        pl.col("volume").mean().alias("avg_volume"),
    )
    .sort("avg_volume", descending=True)
)
coverage

# %% [markdown]
# <a id="hourly-data"></a>
#
# ### 小时级数据

# %%
# 加载指定品种的小时级数据。
hourly = load_cme_futures(frequency="hourly", products=["ES", "NQ"])
# 显示文字：ES/NQ 的小时级数据：`{hourly.shape}`
print(f"Hourly ES/NQ: {hourly.shape}")
# 显示文字：日期范围：`{hourly['timestamp'].min()}` 至 `{hourly['timestamp'].max()}`
print(f"Date range: {hourly['timestamp'].min()} to {hourly['timestamp'].max()}")

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况
#
# 数据概况文件记录数据集的结构、统计特征与质量指标。

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH

profile_path = ML4T_DATA_PATH / "futures" / "market" / "continuous" / "hourly" / "_profile.json"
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
    # 显示文字：=== 期货数据概况 ===
    print("=== Futures Profile ===")
    # 显示文字：写入方：`{profile.source}`
    print(f"Written by {profile.source}")
    print(profile.summary())

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载选项
#
# 加载函数支持按数据频率、品种、合约期限和日期范围筛选：

# %%
# 选择日频数据（默认）。
daily = load_cme_futures(frequency="daily")
# 显示文字：日线数据：`{daily.shape}`
print(f"Daily data: {daily.shape}")

# %%
# 指定品种。
equities = load_cme_futures(products=["ES", "NQ", "YM", "RTY"])
# 显示文字：仅股指期货：`{equities.shape}`
print(f"Equity indices only: {equities.shape}")

# %%
# 指定合约期限（仅近月合约）。
front_month = load_cme_futures(tenors=[0])
# 显示文字：仅近月合约：`{front_month.shape}`
print(f"Front month only: {front_month.shape}")

# %%
# 日期范围。
recent = load_cme_futures(start_date="2024-01-01")
print(f"2024 onwards: {recent.shape}")

# %%
# 组合使用筛选条件。
filtered = load_cme_futures(
    frequency="daily",
    products=["ES", "CL", "GC"],
    tenors=[0],
    start_date="2020-01-01",
    end_date="2023-12-31",
)
# 显示文字：ES/CL/GC 的近月合约，2020–2023 年：`{filtered.shape}`
print(f"ES/CL/GC front month 2020-2023: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 文档
#
# ### Databento
# - [Databento 文档](https://databento.com/docs/)
# - [CME Globex 数据集](https://databento.com/docs/datasets/cme)
# - [连续合约](https://databento.com/docs/schemas/continuous)
#
# <a id="continuous-contract-construction"></a>
#
# ### 连续合约如何构建
#
# 这里采用**按成交量换月**的连续合约（代码后缀为`.v.`）：
#
# - 当前一交易日的下一个合约成交量大于当前合约时，进行换月。
# - 这种做法适合交易研究，因为在今天开盘时已经知道昨天的成交量。
#
# 可用的期限包括：
#
# - **V0**：近月合约（到期日最近）。
# - **V1**：次近月合约。
# - **V2**：第三近月合约。
#
# <a id="product-categories"></a>
#
# ### 品种分类
#
# | 类别 | 品种代码 | 说明 |
# |---|---|---|
# | 股指 | ES、NQ、YM、RTY | 标普 500、纳斯达克 100、道琼斯、罗素 2000 |
# | 美国国债 | ZN、ZB、ZF、ZT | 10 年、30 年、5 年、2 年期美国国债 |
# | 能源 | CL、NG、HO、RB | 原油、天然气、取暖油、汽油 |
# | 金属 | GC、SI、HG、PL | 黄金、白银、铜、铂金 |
# | 外汇 | 6E、6J、6B、6A、6C、6S | 欧元、日元、英镑、澳元、加元、瑞士法郎 |
# | 农产品 | ZC、ZS、ZW、ZM、ZL | 玉米、大豆、小麦、豆粕、豆油 |
# | 畜牧 | LE、HE、GF | 活牛、瘦肉猪、育肥牛 |

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 要获取最新数据，请执行：
#
# ```python
# # Estimate cost first!
# estimate_futures_cost()
#
# # Download updates (re-downloads full history)
# download_futures_data(dry_run=False)
#
# # Force re-download specific products
# download_futures_data(products=["ES", "NQ"], force=True, dry_run=False)
# ```
#
# <!-- ml4t-zh-fence:27d517f52d445a60 -->
# **代码注释（中文对照）**
#
# - 第 1 行：先估算费用！
# - 第 4 行：获取更新时会重新下载完整历史数据。
# - 第 7 行：强制重新下载指定品种。
# <!-- /ml4t-zh-fence -->
#
# **注意**：Databento 下载会替换完整的历史数据，不做增量更新。应安排好更新频率，尽量减少费用。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |---|---|
# | 品种 | 30 个核心品种，另有 6 个扩展品种 |
# | 数据频率 | 小时线（原始数据），日线（汇总所得） |
# | 覆盖期间 | 2011–2025 年 |
# | 提供方 | Databento（**付费**；原文所列免费额度为 125 美元） |
# | 配置 | `config.yaml` |
# | 加载函数 | `load_cme_futures(frequency, products, tenors, start_date, end_date)` |
#
# **重要**：下载之前务必先执行`estimate_futures_cost()`！
