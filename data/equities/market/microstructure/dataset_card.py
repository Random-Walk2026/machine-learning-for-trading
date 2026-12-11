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
# <a id="tick-data-dataset"></a>
#
# # 逐笔行情数据集
#
# 逐订单的逐笔行情数据，可用于分析订单簿和研究市场微观结构。
#
# | 属性 | 取值 |
# |---|---|
# | **提供方** | Databento（MBO）、纳斯达克 FTP（ITCH） |
# | **资产类别** | 美国股票 |
# | **频率** | 逐笔（微秒级） |
# | **覆盖期间** | 按所需时段获取 |
# | **大小** | MBO 约 500 MB，ITCH 每天约 5 GB |
# | **API 密钥** | MBO 使用`DATABENTO_API_KEY`（**付费**）；ITCH 无需密钥 |
# | **加载函数** | `load_mbo_data()`、`load_nasdaq_itch()` |
#
# **注意**：MBO 数据费用较高，每只证券每天约 0.50 美元。ITCH 免费，但需自行解析。

# %%
# 中文说明
# 逐笔行情：下载、探索与更新数据的流程。
"""Tick Data - download, explore, and update workflow."""

import os
from datetime import datetime, timedelta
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
# 有两个逐笔行情来源可供选择：
#
# | 来源 | 数据类型 | 费用 | 解析要求 |
# |---|---|---|---|
# | Databento MBO | 订单簿事件 | 每只证券每天约 0.50 美元 | 已预处理 |
# | 纳斯达克 ITCH | 交易所原始行情流 | 免费 | 需要解析 |
#
# **MBO（Market-By-Order，逐订单行情）**：已整理的订单簿事件，包括新增、修改、撤销和成交。
# **ITCH**：纳斯达克原生 TotalView-ITCH 5.0 消息，需要进行二进制解析。

# %%
# 显示文字：=== 逐笔行情数据配置 ===
print("=== Tick Data Configuration ===")
print()
# 显示文字：Databento 的 MBO 数据：
print("Databento MBO:")
# 显示文字：提供方：Databento API（XNAS.ITCH 数据集）
print("  Provider: Databento API (XNAS.ITCH dataset)")
# 显示文字：费用：每只证券每天约 0.45–0.50 美元
print("  Cost: ~$0.45-0.50 per symbol per day")
# 显示文字：默认证券代码：NVDA、SPY、TSLA
print("  Default symbols: NVDA, SPY, TSLA")
# 显示文字：格式：预处理后的 Parquet
print("  Format: Pre-processed Parquet")
print()
print("NASDAQ ITCH:")
# 显示文字：提供方：纳斯达克 FTP（免费）
print("  Provider: NASDAQ FTP (free)")
# 显示文字：费用：免费（需自行解析）
print("  Cost: Free (requires parsing)")
# 显示文字：文件大小：压缩后每天 4–6 GB
print("  File size: 4-6 GB per day (compressed)")
# 显示文字：格式：二进制（需要解析）
print("  Format: Binary (requires parsing)")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥设置
#
# <a id="databento-mbo-paid"></a>
#
# ### Databento MBO（付费）
#
# 使用 Databento 数据需要付费 API 密钥。按原文所列方案，新账户有 125 美元免费额度。
#
# 1. 在 [Databento](https://databento.com/signup) 注册。
# 2. 在控制台打开 **API Keys（API 密钥）**。
# 3. 将密钥添加到`.env`文件：
#
# ```bash
# DATABENTO_API_KEY=db-your-api-key-here
# ```
#
# <a id="nasdaq-itch-free"></a>
#
# ### 纳斯达克 ITCH（免费）
#
# 无需 API 密钥，可直接从纳斯达克 FTP 服务器免费获取。

# %%
# 检查 Databento API 密钥。
databento_key = os.getenv("DATABENTO_API_KEY")
if databento_key:
    print(f"DATABENTO_API_KEY: {databento_key[:8]}... (configured)")
else:
    # 显示文字：DATABENTO_API_KEY：尚未配置
    print("DATABENTO_API_KEY: Not configured")
    print("  Get key at: https://databento.com/signup ($125 free credit)")

print()
# 显示文字：纳斯达克 ITCH：无需 API 密钥（可免费访问 FTP）。
print("NASDAQ ITCH: No API key required (free FTP access)")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# **注意**：MBO 数据费用较高。每次下载之前务必先估算费用！

# %%
# 默认配置。
DEFAULT_MBO_SYMBOLS = ["NVDA", "SPY", "TSLA"]
DEFAULT_MBO_DAYS = 10


def get_trading_dates(start_date: str, end_date: str) -> list[str]:
    # 中文说明
    # 生成起止日期之间的交易日期列表；此处以工作日为准。
    """Generate list of trading dates (weekdays) between start and end."""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    dates = []
    current = start
    while current <= end:
        if current.weekday() < 5:  # 跳过周末。
            dates.append(current.strftime("%Y%m%d"))
        current += timedelta(days=1)

    return dates


def estimate_mbo_cost(
    symbols: list[str] | None = None,
    dates: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    # 中文说明
    # 估算 MBO 数据下载费用。
    #
    # 参数：
    #     symbols：证券代码列表（默认为 NVDA、SPY、TSLA）。
    #     dates：日期列表，格式为 YYYYMMDD。
    #     start_date：未传入日期列表时使用的起始日期（YYYY-MM-DD）。
    #     end_date：未传入日期列表时使用的结束日期（YYYY-MM-DD）。
    #
    # 返回值：
    #     包含费用估算结果的字典。
    """Estimate MBO download cost.

    Args:
        symbols: List of symbols (default: NVDA, SPY, TSLA)
        dates: List of dates in YYYYMMDD format
        start_date: Start date (YYYY-MM-DD) if not providing dates list
        end_date: End date (YYYY-MM-DD) if not providing dates list

    Returns:
        Cost estimate dictionary
    """
    if symbols is None:
        symbols = DEFAULT_MBO_SYMBOLS

    if dates is None and start_date and end_date:
        dates = get_trading_dates(start_date, end_date)
    elif dates is None:
        # 默认范围：10 个交易日。
        end = datetime(2024, 11, 15)
        start = end - timedelta(days=20)
        dates = get_trading_dates(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        dates = dates[-DEFAULT_MBO_DAYS:]

    cost_per_symbol_day = 0.50
    total_symbol_days = len(symbols) * len(dates)
    estimated_cost = total_symbol_days * cost_per_symbol_day

    # 显示文字：=== MBO 费用估算 ===
    print("=== MBO Cost Estimate ===")
    print(f"Symbols: {symbols}")
    # 显示文字：天数：`{len(dates)}`（`{dates[0]}` 至 `{dates[-1]}`）
    print(f"Days: {len(dates)} ({dates[0]} to {dates[-1]})")
    # 显示文字：证券代码与日期的组合总数：`{total_symbol_days}`
    print(f"Total symbol-days: {total_symbol_days}")
    # 显示文字：每只证券每天的费用：`{cost_per_symbol_day:.2f}` 美元
    print(f"Cost per symbol-day: ${cost_per_symbol_day:.2f}")
    print("")
    print(f"ESTIMATED COST: ${estimated_cost:.2f}")

    return {
        "symbols": symbols,
        "num_days": len(dates),
        "total_symbol_days": total_symbol_days,
        "estimated_cost_usd": estimated_cost,
    }


def download_mbo_data(
    symbols: list[str] | None = None,
    dates: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    dry_run: bool = True,  # 默认为 True，避免误触下载。
    force: bool = False,
):
    # 中文说明
    # 从 Databento 下载 MBO 逐笔行情数据。
    #
    # 参数：
    #     symbols：证券代码列表（默认为 NVDA、SPY、TSLA）。
    #     dates：日期列表，格式为 YYYYMMDD。
    #     start_date：未传入日期列表时使用的起始日期（YYYY-MM-DD）。
    #     end_date：未传入日期列表时使用的结束日期（YYYY-MM-DD）。
    #     dry_run：若为 True，只显示预计费用而不下载（默认值为 True）。
    #     force：若为 True，即使数据已存在也重新下载。
    """Download MBO tick data from Databento.

    Args:
        symbols: List of symbols (default: NVDA, SPY, TSLA)
        dates: List of dates in YYYYMMDD format
        start_date: Start date (YYYY-MM-DD) if not providing dates list
        end_date: End date (YYYY-MM-DD) if not providing dates list
        dry_run: If True, show cost estimate without downloading (DEFAULT: True)
        force: If True, re-download even if data exists
    """
    import databento as db

    from utils import ML4T_DATA_PATH

    if symbols is None:
        symbols = DEFAULT_MBO_SYMBOLS

    if dates is None and start_date and end_date:
        dates = get_trading_dates(start_date, end_date)
    elif dates is None:
        end = datetime(2024, 11, 15)
        start = end - timedelta(days=20)
        dates = get_trading_dates(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        dates = dates[-DEFAULT_MBO_DAYS:]

    output_dir = ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "market_by_order"

    # 显示文字：=== MBO 数据下载 ===
    print("=== MBO Data Download ===")
    print(f"Symbols: {symbols}")
    # 显示文字：日期：`{len(dates)}` 天（`{dates[0]}` 至 `{dates[-1]}`）
    print(f"Dates: {len(dates)} days ({dates[0]} to {dates[-1]})")
    print(f"Output: {output_dir}")

    # 每次都显示预计费用。
    estimate = estimate_mbo_cost(symbols, dates)

    if dry_run:
        # 显示文字：[试运行] 将下载以下内容：
        print("\n[DRY RUN] Would download:")
        for symbol in symbols:
            print(f"  {symbol}: {len(dates)} days")
        # 显示文字：设为dry_run=False 才会实际下载。
        print("\nSet dry_run=False to actually download.")
        # 显示文字：注意：预计会产生约 `{estimate['estimated_cost_usd']:.2f}` 美元的费用。
        print(f"WARNING: This will cost ~${estimate['estimated_cost_usd']:.2f}")
        return

    # 检查 API 密钥。
    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        raise ValueError("DATABENTO_API_KEY not set. See API Key Setup section.")

    client = db.Historical(api_key)

    # 显示文字：正在下载 `{len(symbols)}` 只证券、`{len(dates)}` 天的数据……
    print(f"\nDownloading {len(symbols)} symbols x {len(dates)} days...")
    for symbol in symbols:
        symbol_dir = output_dir / symbol
        symbol_dir.mkdir(parents=True, exist_ok=True)

        for date in dates:
            output_file = symbol_dir / f"{date}.parquet"

            if output_file.exists() and not force:
                # 显示文字：跳过 `{symbol}`/`{date}`（已存在）。
                print(f"  Skipping {symbol}/{date} (exists)")
                continue

            print(f"  {symbol}/{date}...", end=" ", flush=True)
            try:
                date_str = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
                data = client.timeseries.get_range(
                    dataset="XNAS.ITCH",
                    schema="mbo",
                    symbols=[symbol],
                    start=f"{date_str}T00:00:00",
                    end=f"{date_str}T23:59:59",
                )

                df = data.to_df()
                if len(df) > 0:
                    pl_df = pl.from_pandas(df.reset_index())
                    pl_df.write_parquet(output_file)
                    # 显示文字：成功（`{len(df):,}` 个事件）
                    print(f"OK ({len(df):,} events)")
                else:
                    # 显示文字：没有数据。
                    print("No data")
            except Exception as e:
                # 显示文字：错误：`{e}`
                print(f"ERROR: {e}")

    print("\n=== Complete ===")
    # 显示文字：数据已保存至：`{output_dir}`
    print(f"Data saved to: {output_dir}")


def download_nasdaq_itch(date: str = "01302020", dry_run: bool = False):
    # 中文说明
    # 下载纳斯达克 ITCH 示例数据。
    #
    # 参数：
    #     date：日期，格式为 MMDDYYYY（默认 01302020）。
    #     dry_run：若为 True，显示将要下载的内容。
    """Download NASDAQ ITCH sample data.

    Args:
        date: Date in MMDDYYYY format (default: 01302020)
        dry_run: If True, show what would be downloaded
    """
    from ml4t.data.providers.nasdaq_itch import ITCHSampleProvider

    from utils import ML4T_DATA_PATH

    output_dir = ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "nasdaq_itch" / "raw"

    # 显示文字：=== 纳斯达克 ITCH 数据下载 ===
    print("=== NASDAQ ITCH Download ===")
    # 显示文字：来源：纳斯达克 TotalView-ITCH 5.0
    print("Source: NASDAQ TotalView-ITCH 5.0")
    print("URL: https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/")
    # 显示文字：日期：`{date}`
    print(f"Date: {date}")
    print(f"Output: {output_dir}")
    print()
    # 显示文字：注意：每个文件大小为 4–6 GB！
    print("WARNING: Files are 4-6 GB each!")
    # 显示文字：下载可能需要 30–60 分钟。
    print("   Download may take 30-60 minutes.")
    # 显示文字：使用前必须解析，示例见第 4 章的笔记本。
    print("   Requires parsing before use (see Chapter 4 notebooks)")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        print(f"  {date}.NASDAQ_ITCH50.gz (~5 GB)")
        print("\nSet dry_run=False to actually download.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    provider = ITCHSampleProvider(download_path=output_dir)

    print(f"\nDownloading {date}.NASDAQ_ITCH50.gz...")
    output_path = provider.download(date_or_filename=date, output_path=output_dir)

    print("\n=== Complete ===")
    # 显示文字：数据已保存至：`{output_path}`
    print(f"Data saved to: {output_path}")
    # 显示文字：接下来的步骤：
    print("\nNext steps:")
    # 显示文字：1. 使用 Rust 解析器或 Python 解析二进制数据。
    print("  1. Parse the binary data using the Rust parser or Python")
    # 显示文字：2. 解析示例见第 4 章的笔记本。
    print("  2. See Chapter 4 notebooks for parsing examples")


# %% [markdown]
# <a id="estimate-mbo-cost-always-do-this-first"></a>
#
# ### 估算 MBO 费用（务必先执行这一步）

# %%
# 估算下载默认证券和日期所需的费用。
estimate_mbo_cost()

# %% [markdown]
# <a id="download-mbo-data"></a>
#
# ### 下载 MBO 数据

# %%
# 默认为试运行，只显示将要下载的内容。
download_mbo_data(dry_run=True)

# %%
# 查看预计费用后，取消注释才会实际下载。
# download_mbo_data(dry_run=False)

# %% [markdown]
# <a id="download-nasdaq-itch"></a>
#
# ### 下载纳斯达克 ITCH 数据

# %%
# 试运行。
download_nasdaq_itch(dry_run=True)

# %%
# 取消注释即可下载（4–6 GB，约需 30–60 分钟）。
# download_nasdaq_itch(dry_run=False)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载并探索数据
#
# 下载完成后，在本书各章可以使用下面的加载函数：

# %%
from data import load_mbo_data, load_nasdaq_itch

# %% [markdown]
# <a id="mbo-data-databento"></a>
#
# ### MBO 数据（Databento）

# %%
# 如果已有 MBO 数据，则加载。
mbo = load_mbo_data(symbols=["NVDA"], start_date="2024-11-04", end_date="2024-11-04")

print(f"Shape: {mbo.shape}")
print(f"Columns: {mbo.columns}")
# 显示文字：内存占用：`{mbo.estimated_size('mb'):.1f}` MB
print(f"Memory: {mbo.estimated_size('mb'):.1f} MB")

# %%
# 数据预览。
mbo.head(10)

# %%
# 各类事件的分布。
if "action" in mbo.columns:
    # 显示文字：事件类型：
    print("Event types:")
    mbo.group_by("action").len().sort("len", descending=True)

# %% [markdown]
# <a id="nasdaq-itch"></a>
#
# ### 纳斯达克 ITCH

# %%
# 若已取得并解析 ITCH 数据，则加载。
itch = load_nasdaq_itch()

print(f"Shape: {itch.shape}")
# 显示文字：内存占用：`{itch.estimated_size('mb'):.1f}` MB
print(f"Memory: {itch.estimated_size('mb'):.1f} MB")

# %%
# 各类消息的分布。
if "msg_type" in itch.columns:
    # 显示文字：消息类型：
    print("Message types:")
    itch.group_by("msg_type").len().sort("len", descending=True)

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况

# %%
from ml4t.data.storage.data_profile import get_profile_path, load_profile

from utils import ML4T_DATA_PATH

microstructure = ML4T_DATA_PATH / "equities" / "market" / "microstructure"

for name, data_path in [
    ("MBO", microstructure / "market_by_order"),
    ("ITCH", microstructure / "nasdaq_itch"),
]:
    profile_path = get_profile_path(data_path)
    profile = load_profile(profile_path)
    if profile is None:
        rel = profile_path.relative_to(ML4T_DATA_PATH)
        # 显示文字：在 $ML4T_DATA_PATH/`{rel}` 没有找到 `{name}` 的数据概况文件。
        print(f"No {name} profile at $ML4T_DATA_PATH/{rel}")
    else:
        print(f"=== {name} Profile ===")
        # 显示文字：写入方：`{profile.source}`
        print(f"Written by {profile.source}")
        print(profile.summary())

# 显示文字：本目录中的两个下载器直接写入供应商提供的原始记录，均未经过 ml4t.data.storage.data_profile，因此这两份数据目前都不附带概况文件。这个笔记本也不会写入概况文件。
print(
    "\nThe two downloaders in this directory write raw vendor captures and do not go\n"
    "through ml4t.data.storage.data_profile, so neither dataset carries a profile today.\n"
    "Nothing in this notebook writes one either."
)

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载选项
#
# 两个加载函数都支持按证券代码和日期筛选。

# %% [markdown]
# <a id="mbo-data"></a>
#
# ### MBO 数据

# %%
# 读取指定证券在指定日期的数据。
nvda = load_mbo_data(symbols=["NVDA"], start_date="2024-11-04", end_date="2024-11-04")
# 显示文字：NVDA 在 11 月 4 日的数据：`{nvda.shape}`
print(f"NVDA Nov 4: {nvda.shape}")

# %%
# 加载多个证券代码的数据。
multi = load_mbo_data(symbols=["NVDA", "SPY"], start_date="2024-11-04", end_date="2024-11-04")
print(f"NVDA + SPY: {multi.shape}")

# %% [markdown]
# <a id="nasdaq-itch"></a>
#
# ### 纳斯达克 ITCH

# %%
# 加载全部已解析消息。
itch_day = load_nasdaq_itch()
# 显示文字：ITCH 消息：`{itch_day.shape}`
print(f"ITCH messages: {itch_day.shape}")

# %%
# 只加载指定类型的消息。
# trades = load_nasdaq_itch(message_types=["P", "Q"])

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 文档
#
# ### Databento MBO
#
# - [Databento 文档](https://databento.com/docs/)
# - [XNAS.ITCH 数据集](https://databento.com/docs/datasets/xnas-itch)
# - [MBO 数据结构](https://databento.com/docs/schemas/mbo)
#
# <a id="mbo-event-types"></a>
#
# ### MBO 事件类型
#
# | 动作 | 含义 |
# |---|---|
# | `A` | 向订单簿添加订单 |
# | `M` | 修改已有订单 |
# | `C` | 撤销订单 |
# | `T` | 发生成交 |
# | `F` | 订单已全部成交 |
#
# <a id="nasdaq-itch"></a>
#
# ### 纳斯达克 ITCH
#
# - [纳斯达克 TotalView-ITCH](https://www.nasdaq.com/docs/TotalView-ITCH-5-0.pdf)
# - [纳斯达克 FTP](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/)
#
# <a id="itch-message-types"></a>
#
# ### ITCH 消息类型
#
# | 类型 | 含义 |
# |---|---|
# | `S` | 系统事件 |
# | `R` | 股票目录 |
# | `A` | 新增订单（不含市场参与者标识 MPID） |
# | `F` | 新增订单（含 MPID） |
# | `E` | 订单成交 |
# | `C` | 订单成交并给出成交价 |
# | `X` | 撤减订单数量 |
# | `D` | 删除订单 |
# | `U` | 替换订单 |
# | `P` | 普通成交（非交叉成交） |
# | `Q` | 交叉成交 |
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
#
# - **MBO**：已预处理，时间戳已整理，数据结构一致。
# - **ITCH**：原始二进制数据，需要解析并统一时间戳。
# - **MBO 费用**：每只证券每天约 0.45–0.50 美元。
# - **ITCH 大小**：压缩后每天 4–6 GB。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 逐笔行情通常按分析所需的**特定时段**单独下载。
#
# <a id="mbo-updates"></a>
#
# ### 更新 MBO 数据
#
# ```python
# # Download specific dates (ALWAYS estimate first!)
# estimate_mbo_cost(symbols=["AAPL"], start_date="2024-12-01", end_date="2024-12-05")
# download_mbo_data(symbols=["AAPL"], start_date="2024-12-01", end_date="2024-12-05", dry_run=False)
# ```
#
# <!-- ml4t-zh-fence:9d9fa63aa762a632 -->
# **代码注释（中文对照）**
#
# - 第 1 行：下载指定日期的数据（务必先估算费用）。
# <!-- /ml4t-zh-fence -->
#
# <a id="itch-updates"></a>
#
# ### 更新 ITCH 数据
#
# ```python
# # Download specific date
# download_nasdaq_itch(date="01152025", dry_run=False)
# ```
#
# <!-- ml4t-zh-fence:1d1a7df2ff496045 -->
# **代码注释（中文对照）**
#
# - 第 1 行：下载指定日期的数据。
# <!-- /ml4t-zh-fence -->
#
# <a id="cost-considerations"></a>
#
# ### 费用考量
#
# | 数据类型 | 费用 | 建议 |
# |---|---|---|
# | MBO | 每只证券每天约 0.50 美元 | 只下载所需时段 |
# | ITCH | 免费 | 按需下载（每天 5 GB） |
#
# **实践建议**：研究广泛的市场活动时使用 ITCH，分析指定证券时使用 MBO。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 来源 | 费用 | 格式 | 适用场景 |
# |---|---|---|---|
# | Databento MBO | 每只证券每天约 0.50 美元 | 预处理后的 Parquet | 分析指定证券 |
# | 纳斯达克 ITCH | 免费 | 原始二进制（每天 5 GB） | 分析广泛的市场活动 |
#
# **加载函数**：
# - `load_mbo_data(symbols, start_date, end_date)`——Databento MBO
# - `load_nasdaq_itch(date)`——纳斯达克 ITCH
#
# **主要用途**：重建订单簿、研究市场微观结构、分析做市活动。
# **重要**：下载 MBO 数据前务必先执行`estimate_mbo_cost()`！
