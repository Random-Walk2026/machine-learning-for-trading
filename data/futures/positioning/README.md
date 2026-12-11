<a id="futures-positioning-cftc-commitment-of-traders"></a>

# 期货持仓：CFTC 交易者持仓报告

这组每周持仓快照覆盖 CME、ICE 和 CBOT 的期货品种，按交易者类别列出持仓。快照反映周二的持仓，于美国东部时间周五下午 3:30 发布。数据免费，属于公有领域。第 4 章笔记本 10 用这些数据构建市场情绪和持仓特征，第 8 章和第 16 章将其用作期货策略的输入。

<a id="dataset"></a>

## 数据集

| 报告类型 | 交易者类别 | 品种 |
| --- | --- | --- |
| TFF（金融期货交易者报告，Traders in Financial Futures） | 交易商、资产管理机构、杠杆资金 | 金融期货（ES、NQ、6E、ZN 等） |
| 分项报告（Disaggregated） | 商业交易者、受托管理资金、掉期交易商 | 商品期货（CL、GC、ZC 等） |

`ml4t.data.cot` 库维护品种映射（`ml4t.data.cot.PRODUCT_MAPPINGS`），并按报告类型选择相应的处理方式。本目录的下载器封装了该库，将每个品种的数据分别保存为本地数据目录中的一个 Parquet 文件。

<a id="download"></a>

## 下载

```bash
# Default: all products in PRODUCT_MAPPINGS, 2020 through current year
uv run python data/futures/positioning/cot_download.py

# Subset of products + longer history
uv run python data/futures/positioning/cot_download.py --products ES,NQ,CL,GC --start-year 2010

# Override output root
uv run python data/futures/positioning/cot_download.py --data-path /tmp/ml4t-data
```

<!-- ml4t-zh-fence:c72d513eee9274e7 -->
**代码注释（中文对照）**

- 第 1 行：默认获取 PRODUCT_MAPPINGS 中所有产品从 2020 年至当年的数据
- 第 4 行：选取部分产品，并拉长历史区间
- 第 7 行：覆盖默认输出根目录
<!-- /ml4t-zh-fence -->

<a id="directory-layout"></a>

## 目录结构

```
$ML4T_DATA_PATH/futures/positioning/cot/
└── {PRODUCT}.parquet    # one parquet per product code (e.g., ES.parquet)
```

<!-- ml4t-zh-fence:3aa4a29432d29b0e -->
**围栏内容（中文对照）**

```text
$ML4T_DATA_PATH/futures/positioning/cot/
└── {PRODUCT}.parquet    # 每个产品代码一个 Parquet 文件（例如 ES.parquet）
```
<!-- /ml4t-zh-fence -->

<a id="schema"></a>

## 数据字段

具体列随报告类型而异，但都包含以下列：

| 列名 | 说明 |
| --- | --- |
| `product` | 交易所品种代码（ES、CL、GC 等） |
| `report_type` | 该行数据所出自的 CFTC 报告类型 |
| `report_date` | 周二的持仓快照日期 |
| `open_interest` | 未平仓合约总数 |

各报告按交易者类别列出多头、空头和净持仓，对应字段如下：

- **金融期货（TFF）**：`dealer_long/short/net`、`asset_mgr_long/short/net`、`lev_money_long/short/net`
- **商品期货（分项报告）**：`commercial_long/short/net`、`managed_money_long/short/net`、`swap_long/short/net`

<a id="loading"></a>

## 加载

```python
from data import load_cot, list_cot_products

# Everything available locally
df = load_cot()

# Subset + date filter
df = load_cot(products=["ES", "NQ"], start_date="2020-01-01", end_date="2024-12-31")

# Enumerate what's been downloaded
list_cot_products()  # -> ['CL', 'ES', 'GC', 'NQ', ...]
```

<!-- ml4t-zh-fence:47c625a929682d72 -->
**代码注释（中文对照）**

- 第 3 行：读取本地所有可用数据
- 第 6 行：选取部分产品并按日期筛选
- 第 9 行：列出已下载的产品
<!-- /ml4t-zh-fence -->

`load_cot()` 采用 `diagonal_relaxed` 模式拼接数据，因此即使金融和商品期货的列结构不同，也可以合并到同一张数据表中。

<a id="release-lag"></a>

## 发布时间滞后

CFTC 于美国东部时间周五下午 3:30 发布报告，持仓快照反映的是同一周**周二**的情况，两者相隔 3 天。在日线回测中，通常采用较保守的做法，从周二起加 +6 个日历日才将数据视为可得。

<a id="consumers"></a>

## 使用这些数据的示例

- **第 4 章笔记本 10**：持仓分析、z 分数和反向信号。
- **第 8 章**：futures_features.py（持仓特征类别）。
- **第 16 章**：使用 CoT 信号的期货策略。
