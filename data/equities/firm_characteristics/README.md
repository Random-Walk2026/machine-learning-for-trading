<a id="firm-characteristics-chen-pelger-zhu-2020"></a>

# 公司特征（Chen、Pelger 与 Zhu，2020）

这套匿名面板覆盖 1967-2016 年，约有 1.2M 条股票－月份观测，包含 46 项公司特征及其后续收益率。数据取自 Chen、Pelger 与 Zhu（2020）《资产定价中的深度学习》（*Deep Learning in Asset Pricing*）的复现资料。书中多处机器学习资产定价示例采用这套数据：这些示例更注重使用可复现的标准基准，对具体股票代码的解释并非重点。

<a id="dataset"></a>

## 数据集

- **来源**：GitHub 复现仓库（https://github.com/jasonzy121/Deep_Learning_Asset_Pricing），该仓库通过 Google Drive 提供已发表的数据。
- **覆盖范围**：1967-01 至 2016-12，按月观测，约 1.2M 行。
- **特征**：46 项公司特征（会计比率、基于价格的指标和各类动量指标）、178 项宏观指标，以及后续收益率。
- **磁盘占用**：原始 CSV 约 1.1 GB，转换后的 Parquet 约 500 MB。
- **获取方式**：公开下载，无须 API 密钥。
- **标准字段**：`symbol`（匿名整数标识符）、`timestamp`（按月记录的 Date 类型）、46 个特征列、`ret` 和 `split`。
- **标识符适用范围**：在作者发布的每一个张量内部，同一 `symbol` 始终表示同一家公司。由于原始归档未提供不同数据划分之间的标识符对照表，各个张量采用相互独立的编号空间，避免把恰好同号的公司误连起来。

<a id="pre-defined-splits"></a>

## 预先设定的数据划分

训练、验证和测试集的划分固定，与作者发布的张量一致：

| 数据子集 | 时段 |
| ----- | --------- |
| train（训练集） | 1967-1986 |
| valid（验证集） | 1987-1991 |
| test（测试集） | 1992-2016 |

<a id="download"></a>

## 下载

这是本书最大的免费数据集。从作者的 Google Drive 文件夹下载约 1.5 GB（仅 RetChar.csv 就约 1.1 GB），然后将张量转换为 Parquet。张量转换步骤可还原能跨期识别同一公司的匿名标识符；展平成表格的 CSV 并未保留这些标识符。耗时取决于网络带宽和磁盘速度，运行时会逐个文件显示进度。一条命令即可完成下载和转换，无须另行调用 `--convert`。

```bash
# Download the ~1.5 GB folder and convert to parquet in one step
uv run python data/equities/firm_characteristics/download.py

# Verify what's already on disk, do not refetch
uv run python data/equities/firm_characteristics/download.py --check

# Force a re-download even if files exist
uv run python data/equities/firm_characteristics/download.py --force

# Re-run only the tensor-to-Parquet conversion (files already downloaded)
uv run python data/equities/firm_characteristics/download.py --convert
```

<!-- ml4t-zh-fence:c6f665111b870abb -->
**代码注释（中文对照）**

- 第 1 行：一步下载约 1.5 GB 的文件夹并转换为 Parquet
- 第 4 行：核验磁盘上已有的文件，跳过重新下载
- 第 7 行：即使文件已经存在也强制重新下载
- 第 10 行：仅重新执行张量到 Parquet 的转换（文件已下载）
<!-- /ml4t-zh-fence -->

运行 `data/download_all.py` 也会自动获取该数据集。若要跳过它（例如网络按流量计费或存储空间有限），可传入 `--skip-firm-characteristics`。

输出位于 `$ML4T_DATA_PATH/equities/firm_characteristics/`，布局如下：

```
firm_characteristics_all.parquet      # full panel
firm_characteristics_train.parquet    # 1967-1986
firm_characteristics_valid.parquet    # 1987-1991
firm_characteristics_test.parquet     # 1992-2016
dl_asset_pricing/                     # raw CSV + NPZ staging
    RetChar.csv
    Macro.csv
    char/Char_{train,valid,test}.npz
    macro/macro_{train,valid,test}.npz
    RF/RF_{train,valid,test}_normalized_task_1.npz
```

<!-- ml4t-zh-fence:50ef2d8651debb1d -->
**围栏内容（中文对照）**

```text
firm_characteristics_all.parquet      # 完整面板
firm_characteristics_train.parquet    # 1967-1986
firm_characteristics_valid.parquet    # 1987-1991
firm_characteristics_test.parquet     # 1992-2016
dl_asset_pricing/                     # 原始 CSV 与 NPZ 的暂存目录
    RetChar.csv
    Macro.csv
    char/Char_{train,valid,test}.npz
    macro/macro_{train,valid,test}.npz
    RF/RF_{train,valid,test}_normalized_task_1.npz
```
<!-- /ml4t-zh-fence -->

暂存目录会保留，因此需要预先划分的 NPZ 数组（Chen–Pelger–Zhu 原始格式）的实验可直接读取这些文件。

<a id="loading"></a>

## 加载

```python
from data import load_firm_characteristics

df = load_firm_characteristics()                        # full panel
df = load_firm_characteristics(split="train")
df = load_firm_characteristics(split="test", include_macro=True)
```

<!-- ml4t-zh-fence:5ab4fbf678fbe4d1 -->
**代码注释（中文对照）**

- 第 3 行：完整面板
<!-- /ml4t-zh-fence -->

若标准格式的 Parquet 文件缺失，加载函数会抛出 `DataNotFoundError`，并提示所需的下载命令。

<a id="consumers"></a>

## 使用该数据的示例

- 第 10–16 章用它作为线性及非线性资产定价模型的标准基准。
- `case_studies/us_firm_characteristics/` 包含复现 Chen–Pelger–Zhu 研究的流程，涉及交叉验证、梯度提升模型、潜在因子和深度学习模型。
