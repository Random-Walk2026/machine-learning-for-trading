<a id="macroeconomic-indicators-fred"></a>

# 宏观经济指标（FRED）

圣路易斯联储的联邦储备经济数据库（FRED）提供约 40 条宏观经济和金融状况时间序列。书中多个章节用它们识别市场状态、构造宏观因子，以及在因果分析中设定控制变量。所有序列共同保存在一个宽表格式的 Parquet 文件中。

<a id="dataset"></a>

## 数据集

- **来源**：通过公开的 FRED REST API 获取圣路易斯联储 FRED 数据。
- **覆盖范围**：从 2000-01-01 至今，原始频率包括日、周、月。加载函数将结果按日对齐。
- **序列**：约 40 条，包括美国国债收益率、信用利差、波动率指数、实体经济指标和金融状况指数。
- **磁盘占用**：主 Parquet 文件、元数据和数据字典合计不足 1 MB。
- **运行时间**：FRED API 响应很快，完整刷新不到 2 分钟。
- **API 密钥**：须设置 `FRED_API_KEY`，可在 https://fred.stlouisfed.org/docs/api/api_key.html 免费申请。
- **许可与署名**：原说明将 FRED 数据列为公有领域，并指出该服务要求再次展示序列时注明出处。详见 https://fred.stlouisfed.org/legal/.

<a id="key-series"></a>

## 主要序列

| 类别 | 序列 |
| -------------------- | ------------------------------------------------------- |
| 美国国债收益率 | DGS1MO, DGS3MO, DGS6MO, DGS1, DGS2, DGS5, DGS10, DGS30 |
| 利差 | T10Y2Y, T10Y3M, BAMLH0A0HYM2, TEDRATE |
| 波动率 | VIXCLS, MOVE |
| 经济指标 | UNRATE, INDPRO, CPIAUCSL, PCEPI, GDP |
| 金融状况 | NFCI, STLFSI4 |

完整列表与说明见 `config.yaml` 和 `fred_macro_metadata.parquet`，可通过 `load_macro_metadata()` 加载元数据。

<a id="download"></a>

## 下载

```bash
uv run python data/macro/download.py           # full refresh
uv run python data/macro/download.py --dry-run # plan only
```

<!-- ml4t-zh-fence:9db7dbebe46c9b16 -->
**代码注释（中文对照）**

- 第 1 行：完整刷新
- 第 2 行：仅查看下载计划
<!-- /ml4t-zh-fence -->

`$ML4T_DATA_PATH/macro/` 下的输出结构如下：

```
fred_macro.parquet                # primary wide-format series (loader target)
fred_macro_metadata.parquet       # per-series metadata (name, group, description, source id)
fred_macro_dictionary.parquet     # code-book for series names
fred_macro_profile.json           # summary statistics
fred_macro_raw.parquet            # raw unprocessed pull (reserve)
fred_macro_raw_dictionary.parquet
fred_macro_raw_profile.json
```

<!-- ml4t-zh-fence:2246ab90eb8b7584 -->
**围栏内容（中文对照）**

```text
fred_macro.parquet                # 主要时间序列宽表（加载函数读取此文件）
fred_macro_metadata.parquet       # 各条序列的元数据（名称、分组、说明、来源标识）
fred_macro_dictionary.parquet     # 序列名称对照字典
fred_macro_profile.json           # 汇总统计量
fred_macro_raw.parquet            # 未经处理的原始下载数据（留作备用）
fred_macro_raw_dictionary.parquet
fred_macro_raw_profile.json
```
<!-- /ml4t-zh-fence -->

<a id="loading"></a>

## 加载

```python
from data import load_macro, load_macro_metadata

df = load_macro()                              # all series, wide format
df = load_macro(series=["DGS10", "DGS2", "VIXCLS"])
df = load_macro(start_date="2015-01-01", end_date="2023-12-31")

meta = load_macro_metadata()                   # series metadata table
```

<!-- ml4t-zh-fence:b7f5eb2ca3d240bd -->
**代码注释（中文对照）**

- 第 3 行：全部序列，宽表格式
- 第 7 行：序列元数据表
<!-- /ml4t-zh-fence -->

加载函数输出的标准字段如下：

| 列名 | 类型 | 说明 |
| ------------ | -------- | ------------------------------- |
| `timestamp` | Date | 观测日期 |
| `{SERIES}` | Float | 序列数值，每个序列代码对应一列 |

磁盘上的 Parquet 文件使用 `date`。`load_macro()` 在读取时将其更名为 `timestamp`，与本书通用的数据结构一致。

<a id="consumers"></a>

## 使用该数据的示例

- **第 4 章**：`06_fred_macro_eda.py`、`07_macro_data_alignment.py`。
- **第 7 章**：`08_causal_sanity_checks.py`。
- **第 8 章**：`04_fundamentals_macro_calendar.py`。
- **第 16 章**：`01_backtest_first_principles.py`、`06_framework_parity.py`。
- **第 18 章**：`02_spread_estimation.py`、`03_market_impact_calibration.py`。
