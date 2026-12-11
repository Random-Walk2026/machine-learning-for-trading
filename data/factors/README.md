<a id="factor-data-fama-french-aqr"></a>

# 因子数据（Fama–French 与 AQR）

这些学术因子收益率序列在第 16–20 章的回测绩效报告中用于因子归因，在第 10–14 章的因子建模中用作回归解释变量。两个数据源均可免费使用，均有日频和月频数据。

<a id="fama-french-ken-french-data-library"></a>

## Fama–French（Ken French 数据库）

- **来源**：Ken French 数据库（https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html）。
- **覆盖范围**：日频数据从 1926-07 延续至今，月频数据也从 1926-07 延续至今。
- **因子与组合**：FF3（Mkt-RF、SMB、HML，另含无风险利率 RF）、FF5（增加 RMW、CMA）以及动量因子（MOM）。另提供发达市场 FF3、按规模和账面市值比（B/M）排序的 25 个组合，以及按行业划分的 5 个组合的收益率。
- **磁盘占用**：合计约 1 MB。
- **运行时间**：不到 1 分钟，下载的是达特茅斯学院提供的小型 CSV 文件。
- **API 密钥**：无须提供。
- **许可与署名**：因子序列按 Ken French 的条款分发（https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html），注明来源即可免费用于学术用途或供个人使用。发表成果时请引用 Fama 与 French（1993、2015）。

<a id="aqr-aqr-data-sets"></a>

## AQR（AQR 数据集）

- **来源**：AQR 数据集（https://www.aqr.com/Insights/Datasets）。
- **覆盖范围**：起始时间因序列而异。QMJ 从 1957 年起，BAB 从 1931 年起，HML-Devil 从 1926 年起，VME 从 1972 年起，百年溢价序列从 1800 年代起。
- **因子与组合**：QMJ（做多优质、做空劣质公司，Quality Minus Junk）、BAB（押注低贝塔，Betting Against Beta）、HML-Devil（价值因子的 Devil 变体）、VME（跨市场价值与动量，Value/Momentum Everywhere），以及百年溢价、信用溢价、ESG 前沿、时间序列动量 TSMOM、6 个 QMJ 组合和 25 个 VME 组合。
- **磁盘占用**：约 12 MB。
- **运行时间**：约 1-2 分钟，下载格式为 Excel 工作簿。
- **API 密钥**：无须提供。
- **许可与署名**：AQR 允许用于个人研究，须注明 AQR Capital Management 首次介绍相应因子的白皮书。详见 https://www.aqr.com/Insights/Datasets，各数据集页面分别列出使用条款。

<a id="download"></a>

## 下载

```bash
# Fama-French — core (ff3, ff5, mom, daily + monthly)
uv run python data/factors/ff_download.py

# Fama-French — all 70+ datasets from the library
uv run python data/factors/ff_download.py --all

# Fama-French — single dataset
uv run python data/factors/ff_download.py --dataset ff5

# AQR — all four primary factor sets
uv run python data/factors/aqr_download.py
```

<!-- ml4t-zh-fence:efca1c6017cedeb4 -->
**代码注释（中文对照）**

- 第 1 行：Fama–French 核心数据（ff3、ff5、mom，日频和月频）
- 第 4 行：Fama–French 数据库中的全部 70+ 个数据集
- 第 7 行：Fama–French 单个数据集
- 第 10 行：AQR 的全部四组主要因子数据
<!-- /ml4t-zh-fence -->

输出位于 `$ML4T_DATA_PATH/factors/`，目录结构如下：

```
fama-french/
├── ff3_daily.parquet
├── ff3_monthly.parquet
├── ff5_daily.parquet
├── ff5_monthly.parquet
├── mom_daily.parquet
├── mom_monthly.parquet
├── ff3_developed_monthly.parquet
├── ind_5_monthly.parquet
├── port_size_monthly.parquet
└── bp_me_monthly.parquet
aqr/
├── qmj_factors.parquet          qmj_factors_daily.parquet      qmj_6_portfolios.parquet
├── bab_factors.parquet          bab_factors_daily.parquet
├── hml_devil.parquet            hml_devil_daily.parquet
├── vme_factors.parquet          vme_portfolios.parquet
├── century_premia.parquet       credit_premium.parquet
├── esg_frontier.parquet         tsmom.parquet
├── metadata.json
└── source/                      # raw Excel / CSV archives
```

<!-- ml4t-zh-fence:7408e24541ca0674 -->
**围栏内容（中文对照）**

```text
fama-french/
├── ff3_daily.parquet
├── ff3_monthly.parquet
├── ff5_daily.parquet
├── ff5_monthly.parquet
├── mom_daily.parquet
├── mom_monthly.parquet
├── ff3_developed_monthly.parquet
├── ind_5_monthly.parquet
├── port_size_monthly.parquet
└── bp_me_monthly.parquet
aqr/
├── qmj_factors.parquet          qmj_factors_daily.parquet      qmj_6_portfolios.parquet
├── bab_factors.parquet          bab_factors_daily.parquet
├── hml_devil.parquet            hml_devil_daily.parquet
├── vme_factors.parquet          vme_portfolios.parquet
├── century_premia.parquet       credit_premium.parquet
├── esg_frontier.parquet         tsmom.parquet
├── metadata.json
└── source/                      # 原始 Excel 或 CSV 归档文件
```
<!-- /ml4t-zh-fence -->

<a id="loading"></a>

## 加载

```python
from data import load_ff_factors, load_aqr_factors

# Fama-French
ff5 = load_ff_factors(dataset="ff5", frequency="daily")
ff3 = load_ff_factors(dataset="ff3", frequency="monthly")
mom = load_ff_factors(dataset="mom", frequency="monthly")
ff = load_ff_factors(
    dataset="ff5", frequency="daily",
    start_date="2010-01-01", end_date="2023-12-31",
)

# AQR
qmj = load_aqr_factors(dataset="qmj")
bab = load_aqr_factors(dataset="bab")
vme = load_aqr_factors(dataset="vme")
hml = load_aqr_factors(dataset="hml_devil")
```

<!-- ml4t-zh-fence:4849f0b34be642d2 -->
**代码注释（中文对照）**

- 第 3 行：法玛–弗伦奇因子（Fama-French）
<!-- /ml4t-zh-fence -->

两个加载函数都返回标准时间列 `timestamp`，各项因子分别占一列，类型为浮点数。FF 文件还包含无风险利率 `RF`，AQR 文件还按地域分别设列。

<a id="consumers"></a>

## 使用这些数据的示例

<a id="fama-french"></a>

### Fama–French
- **第 16 章**：`09_performance_reporting.py` 中的因子归因页。
- **全部 9 个案例**：`*_strategy_analysis.py` 使用 FF5 生成因子归因报告（`case_studies/utils/factor_attribution.py`）。

### AQR
- **第 10 章**：梳理各类因子，并以 AQR 对 QMJ 和 BAB 的研究作为主要参考。
- **第 14 章**：潜在因子模型以 AQR 的因子收益率作为比较基准。
