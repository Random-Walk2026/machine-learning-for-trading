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
# <a id="fred-macro-indicators-dataset"></a>
#
# # FRED 宏观经济指标数据集
#
# 本数据集包含美国国债收益率和经济指标，可用于识别和筛选市场状态。
#
# | 属性 | 取值 |
# |---|---|
# | **提供方** | FRED（美国联邦储备系统） |
# | **资产类别** | 宏观经济指标 |
# | **频率** | 国债收益率为日频，经济指标为月频 |
# | **时间序列** | 17 项以上指标 |
# | **覆盖期间** | 2000–2025 年 |
# | **大小** | 约 5 MB |
# | **API 密钥** | `FRED_API_KEY`（免费） |
# | **加载函数** | `load_macro()` |

# %%
# 中文说明
# FRED 宏观经济指标：下载、探索与更新流程。
"""FRED Macro Indicators - download, explore, and update workflow."""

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
# 宏观经济序列定义在`config.yaml`中。这里主要利用国债收益率来筛选市场状态，根据收益率曲线斜率区分市场偏好风险还是规避风险。

# %%
# 读取并显示配置。
config_path = Path("config.yaml")
config = yaml.safe_load(config_path.read_text())
macro_config = config["macro"]

# 显示文字：=== 宏观数据配置 ===
print("=== Macro Configuration ===")
print(f"Provider: {macro_config['provider']}")
# 显示文字：日期范围：`{macro_config['start']}` 至 `{macro_config['end']}`
print(f"Date range: {macro_config['start']} to {macro_config['end']}")
# 显示文字：序列分组：
print("\nSeries groups:")
for group_name, info in macro_config["series"].items():
    if isinstance(info, dict) and "symbols" in info:
        symbols = info["symbols"]
        print(f"  {group_name}: {info.get('description', '')}")
        for s in symbols:
            print(f"    - {s}")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥设置
#
# 访问 FRED 数据需要一把免费的 API 密钥。
#
# <a id="getting-a-fred-api-key"></a>
#
# ### 申请 FRED API 密钥
#
# 1. 打开 [FRED API 密钥申请页面](https://fredaccount.stlouisfed.org/login/secure/)。
# 2. 注册免费账户，或登录已有账户。
# 3. 进入 **API Keys（API 密钥）** 页面，生成一把新密钥。
# 4. 将它添加到仓库根目录的`.env`文件中：
#
# ```bash
# FRED_API_KEY=your-32-character-api-key
# ```
#
# FRED 免费提供服务，请求额度较宽裕（每分钟 120 次）。

# %%
# 检查是否已配置 API 密钥。
api_key = os.getenv("FRED_API_KEY")
if api_key:
    print(f"FRED_API_KEY: {api_key[:8]}... (configured)")
else:
    # 显示文字：警告：环境中未设置FRED_API_KEY。
    print("WARNING: FRED_API_KEY not set in environment")
    print("Get free key at: https://fredaccount.stlouisfed.org/login/secure/")
    # 显示文字：将下列设置加入 .env 文件：FRED_API_KEY=your-key-here
    print("Add to .env file: FRED_API_KEY=your-key-here")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# 下载程序会获取多条经济时间序列，并将它们对齐到同一日历的每日日期。各序列的原始频率各不相同，可能为日频、周频、月频或季频。

# %%
# 主要宏观指标及其原始频率。
FRED_SERIES = {
    # 日频序列。
    "DFF": ("Fed Funds Rate", "daily"),
    "DGS10": ("10-Year Treasury", "daily"),
    "DGS2": ("2-Year Treasury", "daily"),
    "DGS5": ("5-Year Treasury", "daily"),
    "DGS30": ("30-Year Treasury", "daily"),
    "T10Y2Y": ("10Y-2Y Spread", "daily"),
    "VIXCLS": ("VIX Volatility Index", "daily"),
    # 周频序列。
    "ICSA": ("Initial Jobless Claims", "weekly"),
    # 月频序列。
    "CPIAUCSL": ("CPI All Urban Consumers", "monthly"),
    "UNRATE": ("Unemployment Rate", "monthly"),
    "PAYEMS": ("Non-Farm Payrolls", "monthly"),
    "INDPRO": ("Industrial Production", "monthly"),
    # 季频序列。
    "GDP": ("Gross Domestic Product", "quarterly"),
}


def download_macro_data(
    dry_run: bool = False, force: bool = False, series: list[str] | None = None
):
    # 中文说明
    # 从 FRED 下载宏观经济数据。
    #
    # 参数：
    #     dry_run：若为 True，仅显示将要下载的内容。
    #     force：若为 True，即使数据已存在也重新下载。
    #     series：指定要下载的时间序列，默认为FRED_SERIES中的全部序列。
    """Download macro data from FRED.

    Args:
        dry_run: If True, show what would be downloaded without doing it
        force: If True, re-download even if data exists
        series: Specific series to download (default: all from FRED_SERIES)
    """
    from ml4t.data.providers import FREDProvider

    from utils import ML4T_DATA_PATH

    api_key = os.getenv("FRED_API_KEY")
    if not api_key and not dry_run:
        raise ValueError("FRED_API_KEY not set. See API Key Setup section.")

    # 读取日期范围配置。相对于本脚本解析路径，避免依赖启动时的工作目录；通过 papermill 或笔记本执行时，__file__ 未定义，因此回退到当前工作目录。
    try:
        here = Path(__file__).parent
    except NameError:
        here = Path.cwd()
    config = yaml.safe_load((here / "config.yaml").read_text())
    macro_config = config["macro"]

    if series is None:
        series_to_download = FRED_SERIES
    else:
        series_to_download = {s: FRED_SERIES[s] for s in series if s in FRED_SERIES}

    output_dir = ML4T_DATA_PATH / "macro"
    output_path = output_dir / "fred_macro.parquet"

    # 显示文字：=== 宏观数据下载 ===
    print("=== Macro Download ===")
    print(f"Series: {len(series_to_download)}")
    # 显示文字：日期范围：`{macro_config['start']}` 至 `{macro_config['end']}`
    print(f"Date range: {macro_config['start']} to {macro_config['end']}")
    print(f"Output: {output_path}")

    if dry_run:
        # 显示文字：[试运行] 将下载以下内容：
        print("\n[DRY RUN] Would download:")
        for series_id, (name, freq) in series_to_download.items():
            print(f"  {series_id:12s} ({freq:9s}) {name}")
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
    provider = FREDProvider(api_key=api_key)

    # 逐条下载时间序列。
    all_series = []
    print(f"\nDownloading {len(series_to_download)} series...")
    for series_id, (name, frequency) in series_to_download.items():
        print(f"  {series_id}...", end=" ", flush=True)
        try:
            df = provider.fetch_ohlcv(
                series_id,
                start=macro_config["start"],
                end=macro_config["end"],
                frequency=frequency,
            )
            # 将 close 列重命名为series_id。
            series_df = df.select(
                [
                    pl.col("timestamp").cast(pl.Date).alias("date"),
                    pl.col("close").alias(series_id.lower()),
                ]
            )
            all_series.append(series_df)
            # 显示文字：成功（`{len(df):,}` 条观测）
            print(f"OK ({len(df):,} obs)")
        except Exception as e:
            # 显示文字：错误：`{e}`
            print(f"ERROR: {e}")

    provider.close()

    if not all_series:
        raise RuntimeError("No series downloaded!")

    # 为对齐各序列建立日频日期范围。
    from datetime import datetime

    dates = pl.date_range(
        datetime.strptime(macro_config["start"], "%Y-%m-%d"),
        datetime.strptime(macro_config["end"], "%Y-%m-%d"),
        eager=True,
    )
    result = pl.DataFrame({"date": dates})

    # 合并各序列，用每个日期之前最新的可用值向前填充缺失记录。
    for series_df in all_series:
        series_col = [c for c in series_df.columns if c != "date"][0]
        result = result.join(series_df, on="date", how="left")
        result = result.with_columns(pl.col(series_col).forward_fill())

    # 保存数据。
    output_dir.mkdir(parents=True, exist_ok=True)
    result.write_parquet(output_path)

    print("\n=== Complete ===")
    # 显示文字：总行数：`{len(result):,}`
    print(f"Total rows: {len(result):,}")
    print(f"Columns: {len(result.columns)}")
    # 显示文字：已保存至：`{output_path}`
    print(f"Saved to: {output_path}")

    return result


# %% [markdown]
# <a id="download-all-series"></a>
#
# ### 下载全部时间序列

# %%
# 取消注释即可下载全部宏观数据。
# download_macro_data()

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）

# %%
download_macro_data(dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载并探索数据
#
# 下载完成后，在本书各章可以使用下面的加载函数：

# %%
from data import load_macro

# 加载全部宏观数据。
df = load_macro()

print(f"Shape: {df.shape}")
print(f"Columns: {df.columns}")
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
# <a id="treasury-yield-statistics"></a>
#
# ### 美国国债收益率统计

# %%
# 汇总美国国债收益率。
yield_cols = [c for c in df.columns if c.startswith("dgs")]
if yield_cols:
    print("Treasury Yield Summary:")
    for col in yield_cols:
        series = df[col].drop_nulls()
        # 显示文字：`{col.upper()}`：均值=`{series.mean():.2f}`%，最小值=`{series.min():.2f}`%，最大值=`{series.max():.2f}`%
        print(
            f"  {col.upper()}: mean={series.mean():.2f}%, min={series.min():.2f}%, max={series.max():.2f}%"
        )

# %% [markdown]
# <a id="yield-curve-slope"></a>
#
# ### 收益率曲线斜率

# %%
# 收益率曲线斜率（10 年期收益率减去 2 年期收益率）。
if all(c in df.columns for c in ["dgs10", "dgs2"]):
    df_with_slope = df.with_columns((pl.col("dgs10") - pl.col("dgs2")).alias("yield_curve_slope"))

    slope = df_with_slope["yield_curve_slope"].drop_nulls()
    print("\nYield Curve Slope (10Y - 2Y):")
    # 显示文字：均值：`{slope.mean():.2f}`%
    print(f"  Mean: {slope.mean():.2f}%")
    print(f"  Current: {slope[-1]:.2f}%")
    print(f"  % Inverted (< 0): {(slope < 0).sum() / len(slope) * 100:.1f}%")

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH

profile_path = ML4T_DATA_PATH / "macro" / "fred_macro_profile.json"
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
    # 显示文字：=== 宏观数据概况 ===
    print("=== Macro Profile ===")
    # 显示文字：写入方：`{profile.source}`
    print(f"Written by {profile.source}")
    print(profile.summary())

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载选项
#
# 加载函数支持按时间序列和日期范围筛选：

# %%
# 指定时间序列。
yields_only = load_macro(series=["DGS2", "DGS10", "DGS30"])
# 显示文字：仅美国国债收益率：`{yields_only.shape}`
print(f"Treasury yields only: {yields_only.shape}")

# %%
# 日期范围。
recent = load_macro(start_date="2020-01-01")
print(f"2020 onwards: {recent.shape}")

# %%
# 组合使用筛选条件。
filtered = load_macro(
    series=["DGS10", "DGS2", "VIXCLS"], start_date="2020-01-01", end_date="2023-12-31"
)
# 显示文字：收益率与 VIX，2020–2023 年：`{filtered.shape}`
print(f"Yields + VIX, 2020-2023: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 文档
#
# ### FRED API
# - [FRED API 文档](https://fred.stlouisfed.org/docs/api/)
# - [申请 API 密钥](https://fredaccount.stlouisfed.org/login/secure/)
# - 请求频率上限较宽裕，每分钟 120 次。
#
# <a id="regime-filtering"></a>
#
# ### 按市场状态筛选
#
# 收益率曲线斜率常用于识别市场状态：
#
# | 斜率范围 | 市场状态 | 含义 |
# |---|---|---|
# | > 0.5% | 偏好风险 | 经济正常扩张 |
# | 0% 至 0.5% | 谨慎 | 经济周期后段 |
# | < 0% | 规避风险 | 收益率曲线倒挂，提示衰退风险 |
#
# 第 6 章的策略根据这一状态调整信号权重。
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
#
# - 国债收益率为日频，周末和节假日除外。
# - 经济序列通过沿用最近一次观测值对齐到日频。
# - VIX 采用收盘值，并非日内最高值。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 要获取最新数据，请执行：
#
# ```python
# # Update all series
# download_macro_data()
#
# # Force full re-download
# download_macro_data(force=True)
# ```
#
# <!-- ml4t-zh-fence:1ca3e46bdc03d525 -->
# **代码注释（中文对照）**
#
# - 第 1 行：更新全部时间序列。
# - 第 4 行：强制重新下载完整数据。
# <!-- /ml4t-zh-fence -->
#
# **提示**：重新下载之前更新`config.yaml`中的`end`日期。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |---|---|
# | 时间序列 | 13 项以上，包括国债收益率和经济指标 |
# | 数据频率 | 日频（由各序列的原始频率对齐而来） |
# | 覆盖期间 | 2000–2025 年 |
# | 提供方 | FRED（API 密钥免费） |
# | 配置 | `config.yaml` |
# | 加载函数 | `load_macro(series, start_date, end_date)` |
#
# **主要用途**：用收益率曲线斜率筛选市场状态，决定相应状态下如何使用策略信号。
