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
# <a id="academic-factor-data-dataset"></a>
#
# # 学术研究因子数据集
#
# Fama–French 和 AQR 因子收益率，可用于基准比较和风险调整。
#
# | 属性 | 取值 |
# |---|---|
# | **提供方** | Ken French 数据库、AQR |
# | **资产类别** | 因子收益率 |
# | **频率** | 月频（也提供日频） |
# | **因子** | FF3、FF5、动量、QMJ、BAB |
# | **覆盖期间** | Fama–French 数据自 1926 年至今；AQR 数据因因子而异 |
# | **大小** | 约 5 MB |
# | **API 密钥** | 无需密钥（免费） |
# | **加载函数** | `load_ff_factors()`、`load_aqr_factors()` |

# %%
# 中文说明
# 学术因子数据：下载、探索与更新流程。
"""Academic Factor Data - download, explore, and update workflow."""

from pathlib import Path

import polars as pl

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 学术因子数据由**提供方自行定义**，没有本地配置文件。各提供方分别维护自己的因子定义和数据格式。

# %%
# 显示文字：=== 学术因子数据配置 ===
print("=== Academic Factor Configuration ===")
# 显示文字：Fama–French 因子（Ken French 数据库）：
print("\nFama-French (Ken French Library):")
# 显示文字：- FF3 三因子：Mkt-RF、SMB、HML
print("  - FF3: Mkt-RF, SMB, HML")
print("  - FF5: FF3 + RMW, CMA")
# 显示文字：- 动量因子：MOM
print("  - Momentum: MOM")
# 显示文字：- 覆盖期间：1926 年至今
print("  - Coverage: 1926-present")
# 显示文字：AQR 研究数据：
print("\nAQR Research:")
# 显示文字：- QMJ：做多高质量股票、做空低质量股票（Quality Minus Junk）
print("  - QMJ: Quality Minus Junk")
# 显示文字：- BAB：做多低贝塔、做空高贝塔（Betting Against Beta）
print("  - BAB: Betting Against Beta")
# 显示文字：- VME：价值减其他风格（Value Minus Everything）
print("  - VME: Value Minus Everything")
# 显示文字：- HML Devil：经过行业调整的价值因子
print("  - HML Devil: Industry-adjusted value")
# 显示文字：- 覆盖期间：因因子而异
print("  - Coverage: varies by factor")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥设置
#
# **无需 API 密钥。** Ken French 数据库和 AQR 的数据均免费向公众开放。

# %%
# 显示文字：Ken French 数据库：免费，无需 API 密钥。
print("Ken French Library: Free, no API key required")
print("  URL: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html")
# 显示文字：AQR 研究数据：免费，无需 API 密钥。
print("\nAQR Research: Free, no API key required")
print("  URL: https://www.aqr.com/Insights/Datasets")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# `ml4t-data`库负责下载和缓存因子数据。


# %%
def download_ff_factors(
    datasets: list[str] | None = None, frequency: str = "monthly", dry_run: bool = False
):
    # 中文说明
    # 下载 Fama–French 因子数据。
    #
    # 参数：
    #     datasets：指定要下载的数据集，默认为核心因子。
    #     frequency："monthly"（月频）或 "daily"（日频）。
    #     dry_run：若为 True，显示预定下载的内容。
    """Download Fama-French factor data.

    Args:
        datasets: Specific datasets to download (default: core factors)
        frequency: "monthly" or "daily"
        dry_run: If True, show what would be downloaded
    """
    from ml4t.data.providers.fama_french import FamaFrenchProvider

    from utils import ML4T_DATA_PATH

    output_dir = ML4T_DATA_PATH / "factors" / "fama-french"

    # 默认的核心数据集。
    if datasets is None:
        datasets = ["ff3", "ff5", "mom"]

    # 显示文字：=== Fama–French 数据下载 ===
    print("=== Fama-French Download ===")
    print(f"Datasets: {datasets}")
    # 显示文字：数据频率：`{frequency}`
    print(f"Frequency: {frequency}")
    print(f"Output: {output_dir}")

    if dry_run:
        # 显示文字：[试运行] 将下载以下内容：
        print("\n[DRY RUN] Would download:")
        for ds in datasets:
            print(f"  - {ds}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    provider = FamaFrenchProvider(cache_path=output_dir, use_cache=True)

    print(f"\nDownloading {len(datasets)} datasets...")
    for dataset in datasets:
        print(f"  {dataset}...", end=" ", flush=True)
        try:
            df = provider.fetch(dataset, frequency=frequency)
            # 显示文字：成功（`{len(df):,}` 行）
            print(f"OK ({len(df):,} rows)")
        except Exception as e:
            # 显示文字：错误：`{e}`
            print(f"ERROR: {e}")

    print("\n=== Complete ===")
    # 显示文字：数据已保存至：`{output_dir}`
    print(f"Data saved to: {output_dir}")


def download_aqr_factors(datasets: list[str] | None = None, dry_run: bool = False):
    # 中文说明
    # 下载 AQR 因子数据。
    #
    # 参数：
    #     datasets：指定要下载的数据集，默认为核心因子。
    #     dry_run：若为 True，显示预定下载的内容。
    """Download AQR factor data.

    Args:
        datasets: Specific datasets to download (default: core factors)
        dry_run: If True, show what would be downloaded
    """
    from ml4t.data.providers.aqr import AQRProvider

    from utils import ML4T_DATA_PATH

    output_dir = ML4T_DATA_PATH / "factors" / "aqr"

    # 默认的核心数据集。
    if datasets is None:
        datasets = ["qmj", "bab"]

    # 显示文字：=== AQR 数据下载 ===
    print("=== AQR Download ===")
    print(f"Datasets: {datasets}")
    print(f"Output: {output_dir}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        for ds in datasets:
            print(f"  - {ds}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    provider = AQRProvider(cache_path=output_dir)

    print(f"\nDownloading {len(datasets)} datasets...")
    for dataset in datasets:
        print(f"  {dataset}...", end=" ", flush=True)
        try:
            df = provider.fetch(dataset)
            print(f"OK ({len(df):,} rows)")
        except Exception as e:
            print(f"ERROR: {e}")

    print("\n=== Complete ===")
    print(f"Data saved to: {output_dir}")


# %% [markdown]
# <a id="download-fama-french-factors"></a>
#
# ### 下载 Fama–French 因子

# %%
# 取消注释即可下载。
# download_ff_factors()

# %% [markdown]
# <a id="download-aqr-factors"></a>
#
# ### 下载 AQR 因子

# %%
# 取消注释即可下载。
# download_aqr_factors()

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）

# %%
download_ff_factors(dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载并探索数据
#
# 下载完成后，在本书各章可以使用下面的加载函数：

# %%
from data import load_aqr_factors, load_ff_factors

# %% [markdown]
# <a id="fama-french-factors"></a>
#
# ### Fama–French 因子

# %%
# 加载 Fama–French 因子。
ff = load_ff_factors()

print(f"Shape: {ff.shape}")
print(f"Columns: {ff.columns}")
# 显示文字：日期范围：`{ff['timestamp'].min()}` 至 `{ff['timestamp'].max()}`
print(f"Date range: {ff['timestamp'].min()} to {ff['timestamp'].max()}")
# 显示文字：内存占用：`{ff.estimated_size('mb'):.1f}` MB
print(f"Memory: {ff.estimated_size('mb'):.1f} MB")

# %%
# 数据预览。
ff.tail(10)

# %%
# 计算因子的年化统计量。
factor_cols = [c for c in ff.columns if c not in ["timestamp", "date"]]
# 显示文字：因子年化统计量（%）：
print("Factor Annualized Statistics (%):")
for col in factor_cols[:6]:
    series = ff[col].drop_nulls()
    mean_annual = series.mean() * 12  # 将月频数值换算为年化数值。
    vol_annual = series.std() * (12**0.5)
    sharpe = mean_annual / vol_annual if vol_annual > 0 else 0
    # 显示文字：`{col:8s}`：均值=`{mean_annual:6.2f}`，波动率=`{vol_annual:6.2f}`，夏普比率=`{sharpe:.2f}`
    print(f"  {col:8s}: mean={mean_annual:6.2f}, vol={vol_annual:6.2f}, SR={sharpe:.2f}")

# %% [markdown]
# <a id="aqr-factors"></a>
#
# ### AQR 因子

# %%
# 加载 AQR 因子。
aqr = load_aqr_factors()

print(f"Shape: {aqr.shape}")
print(f"Columns: {aqr.columns}")
# 显示文字：日期范围：`{aqr['timestamp'].min()}` 至 `{aqr['timestamp'].max()}`
print(f"Date range: {aqr['timestamp'].min()} to {aqr['timestamp'].max()}")

# %%
# 数据预览。
aqr.tail(10)

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况

# %%
from ml4t.data.storage.data_profile import get_profile_path, load_profile

from utils import ML4T_DATA_PATH

for provider, subdir in [("Fama-French", "fama-french"), ("AQR", "aqr")]:
    profile_path = get_profile_path(ML4T_DATA_PATH / "factors" / subdir)
    profile = load_profile(profile_path)
    if profile is None:
        rel = profile_path.relative_to(ML4T_DATA_PATH)
        # 显示文字：在 $ML4T_DATA_PATH/`{rel}` 没有找到 `{provider}` 的数据概况文件。
        print(f"No {provider} profile at $ML4T_DATA_PATH/{rel}")
    else:
        print(f"=== {provider} Profile ===")
        # 显示文字：写入方：`{profile.source}`
        print(f"Written by {profile.source}")
        print(profile.summary())

# 显示文字：ff_download.py和aqr_download.py直接解压数据提供方发布的 CSV 文件，未经过 ml4t.data.storage.data_profile，因此目前两者都不附带数据概况文件。本笔记本也不会生成该文件。
print(
    "\nff_download.py and aqr_download.py unzip the providers' own CSV releases and do\n"
    "not go through ml4t.data.storage.data_profile, so neither carries a profile today.\n"
    "Nothing in this notebook writes one either."
)

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载选项
#
# 加载函数支持按数据频率和日期范围筛选：

# %%
# 选择日频数据。
ff_daily = load_ff_factors(frequency="daily")
# 显示文字：Fama–French 日频数据：`{ff_daily.shape}`
print(f"FF daily: {ff_daily.shape}")

# %%
# 日期范围。
recent_ff = load_ff_factors(start_date="2020-01-01")
print(f"FF 2020+: {recent_ff.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 文档
#
# <a id="fama-french-factors"></a>
#
# ### Fama–French 因子
#
# 以下因子来自 Ken French 数据库：
#
# | 因子 | 含义 |
# |---|---|
# | Mkt-RF | 市场超额收益率 |
# | SMB | 小盘股收益减大盘股收益（规模） |
# | HML | 高账面市值比股票收益减低账面市值比股票收益（价值） |
# | RMW | 高盈利能力股票收益减低盈利能力股票收益（盈利能力） |
# | CMA | 投资保守的企业股票收益减投资激进的企业股票收益（投资） |
# | Mom | 动量（过去 12 个月中剔除最近 1 个月后的累计收益率） |
#
# [Ken French 数据库](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
#
# <a id="aqr-factors"></a>
#
# ### AQR 因子
#
# AQR Capital 提供的其他因子：
#
# | 因子 | 含义 |
# |---|---|
# | QMJ | 高质量减低质量（盈利能力、成长性、安全性） |
# | BAB | 做多低贝塔、做空高贝塔（低贝塔溢价） |
# | VME | 价值减其他风格（价值因子的另一种构造） |
# | HML Devil | 经过行业调整的价值因子 |
#
# [AQR 数据集](https://www.aqr.com/Insights/Datasets)

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 要获取最新数据，请执行：
#
# ```python
# # Update Fama-French factors
# download_ff_factors()
#
# # Update AQR factors
# download_aqr_factors()
# ```
#
# <!-- ml4t-zh-fence:6e25c1ea96440339 -->
# **代码注释（中文对照）**
#
# - 第 1 行：更新 Fama–French 因子数据。
# - 第 4 行：更新 AQR 因子数据。
# <!-- /ml4t-zh-fence -->
#
# 因子数据通常每月更新一次。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |---|---|
# | 提供方 | Ken French、AQR |
# | 数据频率 | 月频、日频 |
# | 覆盖期间 | Fama–French 数据自 1926 年至今；AQR 数据因因子而异 |
# | API 密钥 | 无需密钥（免费） |
# | 加载函数 | `load_ff_factors()`、`load_aqr_factors()` |
#
# **主要用途**：风险归因、衡量阿尔法和因子投资研究。
