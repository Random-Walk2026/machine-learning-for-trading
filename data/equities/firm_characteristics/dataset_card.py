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
# <a id="firm-characteristics-dataset"></a>
#
# # 企业特征数据集
#
# 这份学术数据包含匿名化的企业特征，用于研究基于机器学习的资产定价。
#
# | 属性 | 取值 |
# |---|---|
# | **提供方** | GitHub（Chen、Pelger、Zhu，2020） |
# | **资产类别** | 美国股票（已匿名化） |
# | **频率** | 月频 |
# | **企业标识** | 已匿名化 |
# | **覆盖期间** | 1967–2016 年 |
# | **大小** | 约 258 MB |
# | **API 密钥** | 无需密钥（免费） |
# | **加载函数** | `load_firm_characteristics()` |
#
# **注意**：这是一个**静态学术数据集**。企业均已匿名化，数据无法更新。

# %%
# 中文说明
# 企业特征：下载、探索及了解数据更新限制的流程。
"""Firm Characteristics - download, explore, and update workflow."""

import polars as pl

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 这是 Chen、Pelger 和 Zhu（2020）的论文《资产定价中的深度学习》（Deep Learning in Asset Pricing）提供的**静态学术数据集**，没有本地配置文件。
#
# <a id="dataset-characteristics"></a>
#
# ### 数据集特征
#
# - **94 项企业特征**：包括会计比率、技术指标等。
# - **企业已匿名化**：不提供股票标识符，以防止针对特定股票进行数据挖掘。
# - **期间预先划分**：训练期为 1967–1989 年，测试期为 2000–2016 年。
# - **隔离期**：排除 1990–1999 年，以防止前视偏差。

# %%
# 显示文字：=== 企业特征数据配置 ===
print("=== Firm Characteristics Configuration ===")
# 显示文字：提供方：GitHub（Chen、Pelger、Zhu，2020）
print("Provider: GitHub (Chen, Pelger, Zhu 2020)")
# 显示文字：论文：《资产定价中的深度学习》（Deep Learning in Asset Pricing）
print("Paper: 'Deep Learning in Asset Pricing'")
# 显示文字：覆盖期间：1967–1989 年（训练集），2000–2016 年（测试集）
print("Coverage: 1967-1989 (train), 2000-2016 (test)")
# 显示文字：特征：94 项企业特征
print("Features: 94 firm characteristics")
# 显示文字：数据频率：月频
print("Frequency: Monthly")
# 显示文字：这是一份静态学术数据，已对企业进行匿名化处理。
print("\nThis is a static academic dataset. Firms are anonymized.")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥设置
#
# **无需 API 密钥。** 可通过 GitHub 免费获取这份数据集。

# %%
# 显示文字：数据通过 GitHub 提供，无需 API 密钥。
print("No API key required - data is hosted on GitHub.")
print("Source: https://github.com/jasonzy121/Deep_Learning_Asset_Pricing")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# 要生成`load_firm_characteristics()`所读取的数据，只有`data/equities/firm_characteristics/download.py`这一条途径。它从论文仓库链接到的 Google Drive 文件夹获取归档文件，再将公开发布的`char/*.npz`张量转换为`equities/firm_characteristics/firm_characteristics_{train,valid,test,all}.parquet`。转换的输入是这些张量，不是`RetChar.csv`。
#
# 企业身份信息保存在张量中。每个数据块都有固定的匿名企业轴，同一轴位置在块内始终对应同一企业，因此转换器能够生成`symbol`列。CSV 丢弃了这个轴，只能给出`permno`，加载器会拒绝这种结构。归档文件没有发布三个数据块之间的企业标识映射，所以转换时为各划分设置不同的标识偏移量，确保不同块的标识不会冲突。
#
# ```bash
# uv run python data/equities/firm_characteristics/download.py           # fetch and convert
# uv run python data/equities/firm_characteristics/download.py --check   # verify what is there
# uv run python data/equities/firm_characteristics/download.py --convert # convert an existing archive
# ```
#
# <!-- ml4t-zh-fence:c98fb62399f642f9 -->
# **代码注释（中文对照）**
#
# - 第 1 行：获取原始归档并转换格式。
# - 第 2 行：核验本地已有文件。
# - 第 3 行：转换本地已有的归档文件。
# <!-- /ml4t-zh-fence -->
#
# 旧版数据说明曾另附一个下载器，从`RetChar.csv`生成`firm_characteristics_{all,train,test}.parquet`，写入`academic/`目录。然而没有任何程序读取那个目录，加载器也不接受这种数据结构。因此，读者无论怎样找到这些文件，都无法通过项目的加载流程使用它们。

# %%
from utils import ML4T_DATA_PATH
from utils.paths import display_path

parquet_dir = ML4T_DATA_PATH / "equities" / "firm_characteristics"
present = sorted(path.name for path in parquet_dir.glob("firm_characteristics_*.parquet"))

# 显示文字：=== 企业特征数据下载 ===
print("=== Firm Characteristics Download ===")
print("Downloader: data/equities/firm_characteristics/download.py")
# 显示文字：写入位置：`{display_path(parquet_dir)}`
print(f"Writes to:  {display_path(parquet_dir)}")
print(f"Present:    {present or 'nothing yet - run the downloader'}")

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载并探索数据
#
# 下载完成后，在本书各章可以使用下面的加载函数：

# %%
from data import load_firm_characteristics

# 加载完整数据集。
df = load_firm_characteristics()

print(f"Shape: {df.shape}")
# 显示文字：日期范围：`{df['timestamp'].min()}` 至 `{df['timestamp'].max()}`
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# 统计特征数量，排除时间戳（timestamp）、企业标识（symbol）和收益率（ret）列。
feature_cols = [c for c in df.columns if c not in ["timestamp", "symbol", "ret"]]
# 显示文字：特征：`{len(feature_cols)}`
print(f"Features: {len(feature_cols)}")
# 显示文字：内存占用：`{df.estimated_size('mb'):.1f}` MB
print(f"Memory: {df.estimated_size('mb'):.1f} MB")

# %%
# 数据结构
df.schema

# %%
# 数据预览。
df.head(10)

# %% [markdown]
# <a id="feature-overview"></a>
#
# ### 特征概览

# %%
# 特征统计。
feature_cols = [c for c in df.columns if c not in ["timestamp", "symbol", "split", "ret"]]
# 显示文字：特征数量：`{len(feature_cols)}`
print(f"Number of features: {len(feature_cols)}")
# 显示文字：特征名称（前 20 项）：
print("\nFeature names (first 20):")
for col in feature_cols[:20]:
    print(f"  {col}")
if len(feature_cols) > 20:
    # 显示文字：……另有 `{len(feature_cols) - 20}` 项。
    print(f"  ... and {len(feature_cols) - 20} more")

# %% [markdown]
# <a id="traintest-split-coverage"></a>
#
# ### 训练集与测试集的时间覆盖

# %%
# 逐年统计覆盖情况。
yearly = (
    df.with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(
        pl.len().alias("n_observations"),
    )
    .sort("year")
)
print("Yearly coverage:")
yearly

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH

profile_path = (
    ML4T_DATA_PATH / "equities" / "firm_characteristics" / "firm_characteristics_all_profile.json"
)
profile = load_profile(profile_path)

if profile is None:
    # 显示文字：在 `{display_path(profile_path)}` 没有找到数据概况文件。
    print(f"No profile at {display_path(profile_path)}")
    # 显示文字：上面的下载程序通过 ml4t.data.storage.data_profile 将概况文件保存在数据文件旁边。再次运行该下载程序即可生成概况文件，没有单独用于生成概况的脚本。
    print(
        "The downloader above writes it, next to the data, through\n"
        "ml4t.data.storage.data_profile. Re-run it to produce one; there is no separate\n"
        "profile-generating script."
    )
else:
    # 显示文字：=== 企业特征数据概况 ===
    print("=== Firm Characteristics Profile ===")
    # 显示文字：写入方：`{profile.source}`
    print(f"Written by {profile.source}")
    print(profile.summary())

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载选项
#
# 加载函数可以读取完整数据集，也可以只读取预先划分的训练集或测试集：

# %%
# 加载训练集（1967–1989 年）。
train = load_firm_characteristics(split="train")
# 显示文字：训练集：`{train.shape}`，`{train['timestamp'].min()}` 至 `{train['timestamp'].max()}`
print(f"Train: {train.shape}, {train['timestamp'].min()} to {train['timestamp'].max()}")

# %%
# 加载测试集（2000–2016 年）。
test = load_firm_characteristics(split="test")
# 显示文字：测试集：`{test.shape}`，`{test['timestamp'].min()}` 至 `{test['timestamp'].max()}`
print(f"Test: {test.shape}, {test['timestamp'].min()} to {test['timestamp'].max()}")

# %%
# 加载完整数据集（默认）。
full = load_firm_characteristics()
print(f"Full: {full.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 文档
#
# <a id="source"></a>
#
# ### 来源
#
# - **论文**：Chen、Pelger、Zhu（2020），《资产定价中的深度学习》（Deep Learning in Asset Pricing）。
# - **GitHub**：https://github.com/jasonzy121/Deep_Learning_Asset_Pricing
# - **正式发表**：《管理科学》（Management Science），2024 年。
#
# <a id="dataset-columns"></a>
#
# ### 数据列
#
# | 列名 | 含义 |
# |---|---|
# | `date` | 月末日期 |
# | `permno` | 匿名企业标识符 |
# | `ret` | 股票月收益率 |
# | `me` | 股权市值 |
# | `bm` | 账面市值比 |
# | `mom12m` | 12 个月动量 |
# | `... (94 total)` | 各类企业特征 |
#
# <a id="traintest-split"></a>
#
# ### 训练集与测试集的划分
#
# | 划分 | 期间 | 用途 |
# |---|---|---|
# | 训练集 | 1967–1989 年 | 模型训练 |
# | 隔离期 | 1990–1999 年 | 从样本中排除，防止前视偏差 |
# | 测试集 | 2000–2016 年 | 样本外评估 |
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
#
# - **企业匿名化**：不提供股票标识符，以防止针对特定股票进行数据挖掘。
# - **截面排序**：各项特征均已做秩变换。
# - **缺失值**：某些企业特征存在数据空档。
# - **幸存者覆盖**：样本包含已退市企业。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# **这个数据集无法更新。**
#
# 它是随研究论文发布的静态学术数据，无法将覆盖范围延长至原始发布期间（截至 2016 年）之后。
#
# <a id="related-resources"></a>
#
# ### 相关资源
#
# 如需较新的企业特征数据，原文列出以下来源：
#
# | 资源 | 覆盖期间 | 获取方式 |
# |---|---|---|
# | WRDS/CRSP | 1926 年至今 | 订阅 |
# | Open Source Asset Pricing（开源资产定价） | 因资料而异 | 免费 |
# | Ken French 数据库 | 1926 年至今 | 免费，仅提供因子 |

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |---|---|
# | 特征 | 94 项企业特征 |
# | 频率 | 月频 |
# | 覆盖期间 | 1967–2016 年，其中 1990–1999 年为隔离期 |
# | 提供方 | GitHub（Chen、Pelger、Zhu，2020） |
# | 加载函数 | `load_firm_characteristics(split=None)` |
#
# **主要用途**：基于深度学习的资产定价研究（第 10–15 章）。
# **局限**：企业已匿名化，静态数据截至 2016 年。
