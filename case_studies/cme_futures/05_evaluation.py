# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="feature-evaluation---cme-futures"></a>
#
# # 特征评估 - CME 期货
#
# 以本案例要预测的远期收益率为依据，对上游两份笔记本构建的每个候选特征筛查一次。对每个特征，依次回答三个问题。做决策时，特征值是否可信？用它给下周收益率排序，效果是否优于随机排序？在前向滚动检验的各个年份里，排序效果是否一致，还是仅靠某一段表现良好的时期支撑？
#
# 每个特征的答案各记一条。本笔记本不做取舍：既不拟合模型，也不决定训练笔记本使用哪些特征，更不判断基于这些特征的策略能否盈利。第 7 章明确指出，逐一筛查特征是必要条件，但不是充分条件。
#
# **读取内容**：`features/financial.parquet`（由 `03_financial_features` 构建）、`features/model_based.parquet`（由 `04_model_based_features` 构建）、`labels/` 下的远期收益率标签（由 `02_labels` 构建），以及 `config/setup.yaml` 中的标签名称、前向滚动窗口设置和留出集起始日期。
#
# **写入内容**：`evaluation/triage_ledger.parquet`，每个特征占一行，记录筛查结论及其依据；`evaluation/ic_timeseries.parquet`，记录按日期计算的相关系数序列，本笔记本据此绘图。
#
# **学习目标**：
#
# - 衡量特征对下周收益率的排序能力：在每个决策日，对当日有报价的品种计算特征排名与收益率排名的相关系数，再对各日的相关系数取平均。
# - 加宽该均值的误差条，以反映相邻日期采用的价格窗口有重叠。因此，每日测量结果并不相互独立，有效观测数少于表面上的观测数。
# - 使用 Benjamini-Hochberg 方法控制所报告的发现中假发现所占的比例，校正同时检验所有候选特征而非单个特征所带来的影响。
# - 按前向滚动验证的年份拆分每个特征的结果，区分在整个样本期都有效的特征与仅靠某一时期支撑的特征。
# - 为每个特征记录保留、复查或弃用的决定及其依据。书中分别称之为 PROCEED、REVISE 和 STOP。
#
# **书中参考**：第 7 章第 7.3 节（单变量特征与标签评估）和第 7.4 节（搜索范围核算与多重检验）。第 8.6 节讨论组合使用特征时，如何控制超出逐一筛查范围的搜索。
#
# **先决条件**：先运行 `03_financial_features` 和 `04_model_based_features`。

# %%
# 中文说明
# 特征评估 - CME 期货。
#
# 以主要远期收益率标签为依据，筛查金融特征和模型衍生特征，并为每个特征写入一条筛查记录。
"""Feature Evaluation - CME Futures.

Screens the financial and model-based features against the primary forward-return
label and writes one triage record per feature.
"""

import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import (
    compute_ic_hac_stats,
    compute_ic_uncertainty,
    cross_sectional_ic_series,
)
from plotly.subplots import make_subplots

from case_studies.utils.feature_engineering import quantile_profile
from utils.artifact_specs import load_setup_config, resolve_label_buffer
from utils.cv_splits import generate_cv_splits
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import display_path, get_case_study_dir
from utils.style import COLORS, GRAY_FILLS, show_plotly_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 标签、标签对应的预测期限和留出集起始日期都从 `config/setup.yaml` 读取。训练笔记本也读取同一份配置，因此两边预测的收益率始终一致。以下阈值由本笔记本设定。每个阈值只赋值一次，正文和图题中不再重复其数值，因为同一阈值若写在两处，同一决策就有了两套依据。各阈值的用途如下：
#
# - **覆盖率**和**停滞率**是两项正确性检查。在参与筛查的大多数行中，特征必须有值，而且不能在大多数行中都只是重复上一交易日的数值。特征若大多缺失，就无法据以排名；若很少变化，就无法区分本周与上周的品种排名。
# - **假发现率水平**指在本笔记本判定为显著的特征中，我们愿意容许多少比例实际只是噪声。
# - **探索门槛**包含两个条件。即使特征单独检验时不显著，只要它在多数验证年份中方向一致，且平均相关系数的绝对值达到下限，仍会进入下一步。秩相关系数没有单位，也不能换算为收益率。因此，设定这一下限需要判断：对于要支付佣金、承担买卖价差和换月滑点的策略，多弱的关联仍值得采用。这个下限是明确设定的，并非估计值，第 6 节会说明这意味着什么。
# - **冗余阈值**用于判断两个特征是否应算作同一份证据：两者相关系数的绝对值超过该阈值时，就只报告为一份证据。
# - **最小横截面规模**规定某日至少要有多少个品种同时具备特征值和标签，才会采用当日的相关系数。仅凭少数几个品种算出的秩相关系数主要反映噪声。这个门槛不高于实际载入的品种数，因此缩小品种池时，门槛也会随之降低，不会在没有提示的情况下剔除所有日期。
# - **极值界限**界定哪些数值在质量检查中会被判为不可能出现，而不只是偏大：期货周收益率的绝对值若超过收益率界限，说明将相邻合约拼接为一条价格序列时向后复权出了错，并非市场真的出现了这样的波动。

# %%
CASE_STUDY_ID = "cme_futures"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

SETUP = load_setup_config(CASE_STUDY_ID)
eval_config = SETUP["evaluation"]
SECTORS = {
    product: sector
    for sector, products in SETUP["universe"]["product_groups"].items()
    for product in products
}

PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
assert LABEL_BUFFER, f"No label buffer configured for {PRIMARY_LABEL}"


def horizon_sessions(buffer_spec: str) -> int:
    # 中文说明
    # 根据 `setup.yaml` 中的缓冲期设置，确定标签向前覆盖的交易日数。
    """Sessions a label looks forward over, from its `setup.yaml` buffer."""
    return int(re.match(r"^(\d+)", buffer_spec).group(1))


PRIMARY_HORIZON = horizon_sessions(LABEL_BUFFER)
# 序列相关校正的带宽取标签的预测期限，因为逐日采样的远期收益率会在这一时间尺度上重叠。在这里根据标签推导带宽，无需手动填值，校正带宽就能始终与标签期限一致。
HAC_MAXLAGS = PRIMARY_HORIZON
# 列出案例中定义的所有远期收益率，主要收益率排在首位，用于比较不同预测期限的结果。
LABEL_HORIZONS = {PRIMARY_LABEL: PRIMARY_HORIZON} | {
    name: horizon_sessions(spec) for name, spec in SETUP["labels"]["variant_buffers"].items()
}

FDR_ALPHA = 0.05  # Benjamini-Hochberg 假发现率控制水平
NAIVE_T = 1.96  # 正态分布的双侧临界值，两档显著性检验都以此为判据
REDUNDANCY_CUT = 0.7  # |rho| 超过此阈值时，两个特征只算作一份证据
MIN_SIGN_CONSISTENCY = 0.60  # 探索路径要求的各折符号一致率
IC_THRESHOLD = 0.008  # 预测期限为一周时，探索路径要求的最低 |IC|
N_QUANTILES = 5
MIN_COVERAGE = 0.70  # 正确性检查要求的最低非空比例
MAX_STALENESS = 0.50  # 正确性检查允许的与上一交易日数值相同的最高比例
MAX_ABS_RETURN = 1.0  # 期货周收益率的绝对值超过此阈值，说明向后复权出错
MAX_ABS_FEATURE = 1e6  # 特征的绝对值超过此阈值，说明特征构建出错，该值无效
CROSS_SECTION_TARGET = 10  # 采用当日秩相关系数所需的最少品种数
MIN_IC_DATES = 20  # 汇总某个特征的 IC 序列所需的最少日期数
MIN_FOLD_DATES = 5  # 采用某一折的平均 IC 所需的该折最少日期数
LEADING_FOR_SERIES = 3  # IC 时间序列图按 |IC| 从大到小选取的特征数
ROLLING_DAYS = 126  # 绘制 IC 序列滚动均线所用的窗口交易日数，约为半年
RANKED_SHOWN = 25  # 排名图展示的特征数
FOLDS_SHOWN = 12  # 各折稳定性图展示的特征数
HORIZON_SHOWN = 8  # 预测期限对比图展示的特征数
SHAPE_SHOWN = 6  # 分位数组收益率图展示的特征数
TOP_PAIRS = 15  # 冗余分析图按相关程度列出的特征对数

# %% [markdown]
# <a id="the-data-this-screen-runs-on"></a>
#
# ## 筛查使用的数据
#
# 将三份上游产出合并为一张表，每个品种每个交易日占一行。`features/financial.parquet` 提供价格衍生特征，`features/model_based.parquet` 提供模型衍生特征，`labels/` 提供未来收益率。每个候选特征各占一列，所有特征都对照同一个标签列评估。
#
# **每个品种只取一份合约。** 一个期货品种有多份合约可供交易。每天，交易所都会为同一标的挂牌多个交割月份的合约，流程跟踪其中三份：*近月合约*，即最接近交割、交易也最活跃的合约，以及交割月份紧随其后的第一份和第二份*远月合约*。本次筛查只保留近月合约。同一品种的三份合约反映的是同一个市场。如果全部保留，每个交易日就会有约九十个实体参与秩相关计算，而独立实体只有三十个。用近乎重复的行计算相关系数，会让结果显得比实际更可靠。
#
# **不读取留出集。** 下文的所有计算结果都会为后续笔记本使用哪些特征提供依据，这本身就是一种选择。`config/setup.yaml` 指定了留出集的起始日期。这里计算任何统计量时都不使用当日及之后的数据行。留出集一直保留到最后，只使用一次，用来验证或否定最终结果。
#
# **从哪些行读取模型衍生特征。** `model_based.parquet` 中每个 `(timestamp, product, position)` 各占一行，没有 `fold` 列。文件中两类需要拟合的模型都按 `setup.yaml` 规定的时间表重新估计参数。计算某日的特征值时，所用的模型参数仅由严格早于该日的交易日数据估计。`04_model_based_features` 的 A 节说明了为什么仅划定前向滚动时段还不足以做到这一点。无论在哪一折读取，同一个特征值都是样本外的。每个值只有一个版本，无须按折编号选择。
#
# 筛查范围仍为五个验证窗口的并集，并不涵盖留出集之前的整个时段。价格衍生特征也在相同的数据行上评估。全时段的相关系数与仅在验证窗口内测得的相关系数不可直接比较。混用两者会让排名既反映特征差异，也同样反映窗口差异。此外，估计特征列所用的参数时已经用过训练期的数据，筛查不应报告这部分样本上的表现。

# %%
features = pl.read_parquet(CASE_DIR / "features" / "financial.parquet").filter(
    pl.col("position") == 0
)
temporal = pl.read_parquet(CASE_DIR / "features" / "model_based.parquet").filter(
    pl.col("position") == 0
)
label_df = pl.read_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet").filter(
    pl.col("position") == 0
)
label_col = [c for c in label_df.columns if c not in ("timestamp", "product", "position")][0]

HOLDOUT_START = date(*map(int, eval_config["holdout_start"].split("-")))

# position 始终固定为 0，并保留在键中，因此下文每次连接都使用写入数据文件时所用的同样三列。
JOIN_COLS = ["timestamp", "product", "position"]
DATE_COL = "timestamp"

# %% [markdown]
# <a id="the-universe"></a>
#
# ### 品种池
#
# 下表列出筛查中相互比较排名的三十个品种，分组沿用交易所和交易台的惯例。下文所有统计量中的“横截面”都是这个意思：在给定交易日，每个品种提供一个特征值和一个远期收益率，相关系数在表中各品种之间计算。
#
# 表中有两点会影响后续分析。各板块包含的品种数不同，因此，无论经济因素如何，品种较多的板块对横截面排名的影响都会大于品种较少的板块。各品种的首个交易日也不同，因此面板早期年份参与排名的品种少于后期。

# %%
universe = (
    label_df.with_columns(pl.col("product").replace_strict(SECTORS).alias("sector"))
    .group_by("sector", "product")
    .agg(pl.col(DATE_COL).min().alias("start"))
    .group_by("sector")
    .agg(
        pl.len().alias("n_products"),
        pl.col("product").sort().str.join(" ").alias("products"),
        pl.col("start").min().alias("earliest_start"),
        pl.col("start").max().alias("latest_start"),
    )
    .sort("sector")
)
with pl.Config(tbl_rows=universe.height, tbl_width_chars=170, fmt_str_lengths=40):
    display(universe)

# %% [markdown]
# <a id="the-walk-forward-folds"></a>
#
# ### 前向滚动验证的各折
#
# *前向滚动*是指把样本划分为连续的时间块，每块都有一个较早的训练窗口和一个较晚的验证窗口，训练窗口绝不延伸至验证窗口。因此，评估特征的日期总是晚于任何估计器在训练中见过的日期。窗口边界由 `generate_cv_splits` 根据 `config/setup.yaml` 中的设置确定，流程中的其他笔记本也都调用同一函数。这里直接推导边界，无须照抄，因此下方打印的时段也是 `04_model_based_features` 用来筛查的时段。
#
# 训练窗口结束与相应验证窗口开始之间的间隔等于标签的预测期限。如果不留间隔，最后几个训练日的收益率就要等到验证开始后才能确定，估计器因此会提前看到部分即将用于检验它的数据。出于同样的原因，每个验证窗口都必须在留出集开始之前留足余量：最后一个验证日所做决策的收益率，必须在留出期开始前就能观测到。因此，最后一折末尾的几个交易日要剔除。

# %%
splits = generate_cv_splits(
    label_df.select(DATE_COL).unique().sort(DATE_COL),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
)


def _as_date(value) -> date:
    return pd.Timestamp(value).date()


display(
    pl.DataFrame(
        [
            {
                "fold": split["fold"],
                "train_start": _as_date(split["train_start"]),
                "train_end": _as_date(split["train_end"]),
                "val_start": _as_date(split["val_start"]),
                "val_end": _as_date(split["val_end"]),
            }
            for split in splits
        ]
    ).sort("fold")
)

# %% [markdown]
# <a id="checking-the-artifact-is-keyed-the-way-this-notebook-believes-it-is"></a>
#
# ### 核对数据文件的键是否符合本笔记本的预期
#
# 上一版数据文件需要在本节做一些实质性处理：隐马尔可夫模型每折拟合一次，因此同一日期的值取决于读取的是哪一折。每个拟合列都必须从对应折的验证窗口取值，而无须拟合的列则要通过断言确认其在各折中完全相同，再读取一次。
#
# 转换后，这些步骤都省去了。现在，各拟合列都按时间表重新拟合得到，无论在哪里读取都是样本外的，且文件中每个键只对应一行。余下的工作是核实现有文件确实如此：如果出现 `fold` 列或重复键，就说明写入程序已经改动，而本单元格还没同步更新。

# %%
assert "fold" not in temporal.columns, (
    "model_based.parquet carries a fold column; this notebook reads the fold-free artifact "
    "04_model_based_features writes and would count a session once per fold"
)
assert temporal.select(JOIN_COLS).is_duplicated().sum() == 0, (
    "model_based.parquet is not one row per (timestamp, product, position)"
)
# 保留按原样写入的数据。下文的质量检查读取这份数据，因为训练笔记本会读取其中的每一行，而筛查用的数据框只保留验证窗口内的行。
temporal_artifact = temporal
temporal_feature_cols = [c for c in temporal.columns if c not in JOIN_COLS]
val_windows = {
    int(sp["fold"]): (_as_date(sp["val_start"]), _as_date(sp["val_end"])) for sp in splits
}
IN_VALIDATION = pl.any_horizontal(
    [(pl.col(DATE_COL) >= start) & (pl.col(DATE_COL) <= end) for start, end in val_windows.values()]
)
# 显示文字：模型衍生特征文件：共 `{len(temporal):,}` 行，以 `{JOIN_COLS}` 为键，日期从 `{temporal[DATE_COL].min()}` 至 `{temporal[DATE_COL].max()}`，无 fold 列。
print(
    f"Model-based artifact: {len(temporal):,} rows on {JOIN_COLS}, "
    f"{temporal[DATE_COL].min()} to {temporal[DATE_COL].max()}, no fold column."
)


# %% [markdown]
# <a id="assembling-the-table"></a>
#
# ### 合并数据表
#
# 剔除 `ls_signal` 和 `risk_adj_score`。这两列是本案例自身的复合交易信号，在下游由同表中的其他几列组合而成。因此在这里为它们评分，衡量的是组合效果，而非某个候选输入特征的效果。

# %%
COMPOSITE_COLS = ["ls_signal", "risk_adj_score"]
METADATA_COLS = {*JOIN_COLS, *COMPOSITE_COLS}
financial_cols = [c for c in features.columns if c not in METADATA_COLS]
temporal_cols = [c for c in temporal.columns if c not in JOIN_COLS]
all_feature_cols = financial_cols + temporal_cols

eval_panel = (
    features.drop(COMPOSITE_COLS, strict=False)
    .join(temporal, on=JOIN_COLS, how="left")
    .join(label_df, on=JOIN_COLS, how="inner")
    # 先排除留出集，再只保留验证窗口内的数据，供各项筛查使用。
    .filter(pl.col(DATE_COL) < HOLDOUT_START)
    .filter(IN_VALIDATION)
)
assert eval_panel[DATE_COL].max() < HOLDOUT_START

# 缩小品种池以加快开发时的运行速度。保持为零时，保留全部品种。
# `top_entities` 在行数相同时按品种代码决定取舍，原先就地排序时没有这样处理：在补齐的网格中，凡是整个窗口都有报价的品种，行数都相同，此时选中哪个就取决于数据框中的先后顺序。两处调用若将同一面板缩减到同一规模，就必须选出相同的品种池，否则一处保留的品种在与另一处连接时可能只匹配到空特征值，程序照常运行，却给出错误结果。
if MAX_SYMBOLS > 0:
    kept = top_entities(eval_panel, MAX_SYMBOLS, entity_col="product")
    eval_panel = eval_panel.filter(pl.col("product").is_in(kept))

n_rows = len(eval_panel)
n_symbols = eval_panel["product"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()
# 仅凭少数几个品种算出的秩相关系数主要反映噪声，因此只有当日横截面达到最小规模，该日才计入统计。门槛以实际载入的品种数为上限，这样即使缩小品种池，仍有数据可供测量，不至于剔除所有日期。
MIN_CROSS_SECTION = min(CROSS_SECTION_TARGET, n_symbols)

# 显示文字：正在对照 `{label_col}` 筛查 `{len(all_feature_cols)}` 个特征
print(f"Screening {len(all_feature_cols)} features against {label_col}")
# 显示文字：共 `{n_rows:,}` 条品种交易日记录，涵盖 `{n_symbols}` 个品种、`{n_dates}` 个交易日，日期从 `{eval_panel[DATE_COL].min()}` 至 `{eval_panel[DATE_COL].max()}`
print(
    f"  {n_rows:,} product-sessions, {n_symbols} products, {n_dates} sessions, "
    f"{eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}"
)
# 显示文字：`{len(financial_cols)}` 个价格衍生特征，`{len(temporal_cols)}` 个模型衍生特征
print(f"  {len(financial_cols)} price-derived, {len(temporal_cols)} model-derived")
# 显示文字：一个交易日至少有 `{MIN_CROSS_SECTION}` 个品种在两列中均有值，该日才计入统计
print(f"  a session counts once at least {MIN_CROSS_SECTION} products carry both columns")

# %% [markdown]
# <a id="what-each-folds-training-window-can-actually-supply"></a>
#
# ### 每折训练窗口实际能提供哪些数据
#
# 某个特征可能列在声明的特征集中，也出现在每个模型记录的规格里，却在某一折的训练行中几乎全部缺失。预热期长的特征本来就会如此：一年期滚动统计量要积累一年的数据才能得到第一个值；如果特征来自用历史数据拟合的模型，那么在历史数据足以拟合模型之前，也不可能有这个特征的值。
#
# 下游流程不会报错。缺失值填补器用训练数据的中位数填补缺失值，缩放器再将该中位数标准化为零，随后拟合照常进行。这一列虽然存在，却几乎不起作用，而在注册表中，它与真正包含变动信息的列看不出区别。只有特征在*每一行*训练数据中都缺失才会报错。这个检查能拦住的情况很有限：覆盖率为零时才会触发，哪怕覆盖率只有百分之一，也不会有任何提示。
#
# 因此，这里在拟合任何模型之前，就分别报告声明的两类特征的覆盖率。两类特征都从原始输出文件中读取，因为上面的筛查数据框只保留了验证窗口，而这里要考察的恰恰是训练行。现在，模型衍生列的覆盖率在各时段之间有差异，仅仅是因为它们的训练窗口不同，并非各时段的值分别来自不同的拟合。
#
# **这张表不修复任何问题，其目的也不在于修复。** 如果某一折中声明的一个特征几乎没有数据，还该不该在这一折上拟合模型？这关系到本案例要教给读者什么。答案应由读者查看数字后判断，不能让笔记本悄悄填补缺失值就绕过问题。

# %%
train_windows = {
    int(split["fold"]): (_as_date(split["train_start"]), _as_date(split["train_end"]))
    for split in splits
}


def _coverage_rows(
    frame: pl.DataFrame, columns: list[str], source: str, fold_id: int
) -> list[dict]:
    height = frame.height
    return [
        {
            "fold": fold_id,
            "source": source,
            "feature": column,
            "train_rows": height,
            "non_null_pct": (frame.get_column(column).drop_nulls().len() / height * 100)
            if height
            else 0.0,
        }
        for column in columns
    ]


fold_coverage_rows: list[dict] = []
for fold_id, (start, end) in sorted(train_windows.items()):
    in_window = pl.col(DATE_COL).is_between(start, end)
    fold_coverage_rows += _coverage_rows(
        features.filter(in_window), financial_cols, "price-derived", fold_id
    )
    fold_coverage_rows += _coverage_rows(
        temporal_artifact.filter(in_window),
        temporal_feature_cols,
        "model-derived",
        fold_id,
    )
fold_coverage = pl.DataFrame(fold_coverage_rows)

SPARSE_PCT = 5.0
sparse = fold_coverage.filter(pl.col("non_null_pct") < SPARSE_PCT).sort("fold", "feature")
# 显示文字：共 `{fold_coverage.height}` 个（折，特征）组合，分布在 `{len(train_windows)}` 折中
print(f"{fold_coverage.height} (fold, feature) pairs across {len(train_windows)} folds")
# 显示文字：有 `{sparse.height}` 个组合在对应折的训练窗口中非空比例低于 `{SPARSE_PCT:.0f}`%
print(f"{sparse.height} are below {SPARSE_PCT:.0f}% non-null in their fold's training window")

# %% tags=["results"]
# 列出所有在某一折中几乎没有值的特征，并展示折间覆盖率差异最大的列在各折的覆盖率。某个特征在这里缺失时，会填补其缺失值，仍保留该特征。
fold_coverage.filter(
    pl.col("feature").is_in(sparse.get_column("feature").unique().to_list())
).pivot(on="fold", index=["source", "feature"], values="non_null_pct").sort("source", "feature")

# %% [markdown]
# <a id="0-data-quality-gate"></a>
#
# ## 0. 数据质量检查
#
# 在考察特征有无预测能力之前，先检查数值是否有效：不能有无穷值，不能有整列缺失，也不能有大到只可能是构建出错的收益率。这项检查要捕捉的是不会当场报错的问题。衍生特征计算时除以零，或将相邻交割月份拼接成连续价格序列时向后复权出了错，都不会在这里自动报错。直到后面几份笔记本中，问题才会以无法解释的亏损或模型无法拟合的形式暴露出来。
#
# **这项检查有意比后面的筛查多读取一些行。** 筛查涉及选择，因此只在所有候选特征都有数据的验证窗口内进行。质量检查要判断的是数据文件本身是否可靠。训练笔记本读取各折训练窗口的数据，最早可追溯至面板起点，所以其中的错误值无论是否在本笔记本中接受过筛查，都会传入模型。因此，质量检查覆盖留出集之前的整个时段。检查到此为止有两个原因：一是检查会打印计数，若读取留出集的行，本笔记本的输出就会透露留出集的情况；二是检查可以中止运行，这样一来，本笔记本能否执行下去就会取决于它无权接触的数据。

# %%
sealed_features = features.filter(pl.col(DATE_COL) < HOLDOUT_START)
# 使用保留各折数据的原始文件，而非选取对应折后得到的数据框。原因见上方说明：每一折的值都有可能被训练笔记本读取。
sealed_temporal = temporal_artifact.filter(pl.col(DATE_COL) < HOLDOUT_START)
sealed_labels = label_df.filter(pl.col(DATE_COL) < HOLDOUT_START)

# 显示文字：价格衍生特征及标签：
print("Price-derived features and the label:")
quality_result = validate_modeling_inputs(
    features_df=sealed_features,
    label_df=sealed_labels,
    feature_cols=[c for c in features.columns if c not in set(JOIN_COLS)],
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="product",
    max_abs_return=MAX_ABS_RETURN,
    max_abs_feature=MAX_ABS_FEATURE,
    fail_on_critical=True,
)

# 显示文字：留出集开始前所有交易日的模型衍生特征及标签：
print("Model-derived features, every session before the holdout, and the label:")
temporal_quality = validate_modeling_inputs(
    features_df=sealed_temporal,
    label_df=sealed_labels,
    feature_cols=temporal_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="product",
    max_abs_return=MAX_ABS_RETURN,
    max_abs_feature=MAX_ABS_FEATURE,
    fail_on_critical=True,
)

# %% [markdown]
# <a id="1-can-the-value-be-trusted-at-decision-time"></a>
#
# ## 1. 决策时的特征值可信吗？
#
# 对每个特征检查两项属性，两者考察的都是这一列能否用来排名，尚不涉及它是否有预测能力。
#
# **覆盖率**是特征有值的行数占全部行数的比例。某个品种在某日没有特征值，就无法参与当日排名。因此，稀疏特征只能给品种池中不断变化的一个子集排名，其相关系数无法与在完整横截面上测得的相关系数直接比较。
#
# **停滞率**是特征值与同一品种上一交易日相同的行所占的比例。一个很少变化的特征，给本周品种排出的顺序几乎与上周完全相同，因此，无论它看似能预测什么，靠的都是这种持续性。变化慢本身并不代表有错，例如季度数据在两次发布之间保持不变完全合理。但对于每周决策一次的策略，一个几乎不变的列无法体现本周与下一周的差异。
#
# 任何一项未通过的特征都记为 STOP，不再参与后续筛查。
#
# 书中给出了流程在这一阶段的四项正确性检查。以上是其中两项。另外两项分别检查特征的时间戳是否对应其信息实际可得的时刻，以及特征和标签是否限定在同一组符合条件的行上。这两项在 `03_financial_features` 和 `04_model_based_features` 构建各列时就已处理，无法从它们写出的文件中重新推导。
#
# 覆盖率和停滞率都在验证窗口内计算。这样，按折拟合的特征只在它属于样本外的数据行上接受评估，不会把它尚无数据的时段也算进去。

# %%
coverage = {}
staleness = {}
for feat in all_feature_cols:
    coverage[feat] = eval_panel[feat].drop_nulls().len() / n_rows
    ordered = eval_panel.select(["product", DATE_COL, feat]).sort(["product", DATE_COL])
    unchanged = ordered.with_columns(
        (pl.col(feat) == pl.col(feat).shift(1).over("product")).alias("unchanged")
    )["unchanged"].sum()
    # 每个品种都有一行没有前一条观测，因此计算分母时要排除这些行。
    staleness[feat] = float(unchanged) / max(n_rows - n_symbols, 1)

correctness = {
    feat: coverage[feat] >= MIN_COVERAGE and staleness[feat] <= MAX_STALENESS
    for feat in all_feature_cols
}

n_pass = sum(correctness.values())
n_fail = len(correctness) - n_pass
# 显示文字：正确性检查：`{n_pass}` 个通过，`{n_fail}` 个未通过
print(f"Correctness gate: {n_pass} pass, {n_fail} fail")

if n_fail > 0:
    fail_df = (
        pl.DataFrame(
            {
                "feature": [f for f, ok in correctness.items() if not ok],
                "coverage": [coverage[f] for f, ok in correctness.items() if not ok],
                "staleness": [staleness[f] for f, ok in correctness.items() if not ok],
            }
        )
        .with_columns(
            pl.when(pl.col("coverage") < MIN_COVERAGE)
            .then(pl.lit("coverage"))
            .otherwise(pl.lit("staleness"))
            .alias("failed_on")
        )
        .sort(["failed_on", "feature"])
    )
    with pl.Config(tbl_rows=fail_df.height, fmt_str_lengths=40):
        display(fail_df)

# %% [markdown]
# <a id="2-does-the-feature-sort-next-weeks-returns"></a>
#
# ## 2. 特征能给下周收益率排序吗？
#
# 这里使用**信息系数**，简称 IC。每个交易日，先按特征值给各品种排名，再按这些品种随后实现的收益率排名，然后计算这两个排名的相关系数。这样每个交易日得到一个数，本节汇总的就是这些数构成的序列。之所以使用排名而非原始数值，一是因为多空组合依据品种的相对次序交易，并不取决于数值相差多少；二是因为用原始数值时，单个异常大的期货收益率就可能主导整个统计量。
#
# 该序列由 `cross_sectional_ic_series` 计算，特征和标签按交易日与品种同时匹配，因此每个交易日的相关系数只在当日横截面上计算。如果某日两列均有值的品种太少，就剔除该日；如果所有品种的特征值都相同，也剔除该日，因为只有特征值在参与排名的品种之间存在差异，才能计算相关系数。
#
# <a id="why-the-average-of-that-series-needs-a-wider-error-bar-than-it-looks-like-it-needs"></a>
#
# ### 为什么这个序列均值所需的误差条比直觉上更宽
#
# 标签覆盖未来若干个交易日，每个交易日都要测量一次，因此，相邻两次观测所用的价格窗口几乎完全重叠。这近乎把同一件事测量了两次。如果计算标准误时把这些观测视为相互独立，就会大幅高估样本包含的信息量。Newey-West 标准误校正的正是这一点：在选定的带宽内，逐个滞后阶数估计序列的自相关程度，并据此加宽误差条：
#
# $$N_{\text{eff}} \approx \frac{N}{1 + 2\sum_{k=1}^{q} w_k \hat{\rho}_k}$$
#
# 其中，$w_k$ 为 Bartlett 核权重，$\hat{\rho}_k$ 为估计的自相关系数。当标签窗口跨越 $h$ 个交易日且彼此重叠时，有效样本量约为 $N / h$，因此真实标准误约为未经校正的标准误的 $\sqrt{h}$ 倍。带宽取标签的预测期限，并从确定标签的同一配置项中读取，因而两者始终一致。
#
# 下面打印的三个计数与误差条衡量的是不同的量：它们表示在各自的校正方式下，有多少特征的 t 统计量超过固定临界值。校正越严格，通过的特征越少，但减少幅度与校正力度并不成正比。

# %%
evaluable_features = [f for f in all_feature_cols if correctness[f]]

ic_results = {}
ic_timeseries = {}
for feat in evaluable_features:
    valid = eval_panel.select([DATE_COL, "product", feat, label_col]).drop_nulls()
    ic_df = (
        cross_sectional_ic_series(
            valid.select([DATE_COL, "product", feat]),
            valid.select([DATE_COL, "product", label_col]),
            pred_col=feat,
            ret_col=label_col,
            date_col=DATE_COL,
            entity_col="product",
            method="spearman",
            min_obs=MIN_CROSS_SECTION,
        )
        # 某个交易日的有效品种数不足时，返回的 IC 为空值；若当日所有品种的特征值都相同，则返回 NaN，而 drop_nulls 不会移除 NaN。
        .drop_nulls("ic")
        .filter(pl.col("ic").is_not_nan())
        .sort(DATE_COL)
    )
    if len(ic_df) >= MIN_IC_DATES:
        # 估计器按存储顺序读取序列，因此调用方负责排序，上面的排序操作也显式写在调用处。
        ic_results[feat] = compute_ic_hac_stats(ic_df, ic_col="ic", maxlags=HAC_MAXLAGS)
        ic_timeseries[feat] = ic_df

# 显示文字：已计算出 `{len(ic_results)}` 个特征的 IC 序列，共有 `{len(evaluable_features)}` 个特征
print(f"Measured an IC series for {len(ic_results)} of {len(evaluable_features)} features")

# %% [markdown]
# <a id="is-it-the-same-in-every-validation-year"></a>
#
# ### 各验证年的 IC 方向是否一致？
#
# 如果一个特征的 IC 在一折为正、下一折为负，其均值就无法代表样本中的任何一个时期。衡量这种现象的指标是**符号一致率**，即平均 IC 与该特征的总体平均 IC 同号的验证窗口占比。
#
# 比较的基准是特征*自身*的方向。在所有窗口中 IC 都为负的特征，与在所有窗口中 IC 都为正的特征同样稳定，也同样可用：多空组合可以对前者按特征值从高到低做空。本面板中最强的关联都是负相关，因此，如果以符号为正来评判一致性，无论怎样设定门槛，这些特征都无法入选。


# %%
def fold_mean_ics(ts: pl.DataFrame) -> list[float]:
    # 中文说明
    # 计算 IC 序列在各折验证窗口内的均值。
    """Mean of an IC series inside each fold's validation window."""
    out = []
    for split in splits:
        window = ts.filter(
            (pl.col(DATE_COL) >= _as_date(split["val_start"]))
            & (pl.col(DATE_COL) <= _as_date(split["val_end"]))
        )
        if len(window) >= MIN_FOLD_DATES:
            out.append(window["ic"].mean())
    return out


fold_stats = {}
for feat in ic_results:
    fold_ics = fold_mean_ics(ic_timeseries[feat])
    if fold_ics:
        pooled_sign = np.sign(ic_results[feat]["mean_ic"])
        agreeing = sum(1 for ic in fold_ics if np.sign(ic) == pooled_sign and pooled_sign != 0)
        fold_stats[feat] = {
            "n_folds": len(fold_ics),
            "sign_consistency": agreeing / len(fold_ics),
            "worst_fold_ic": min(fold_ics),
            "best_fold_ic": max(fold_ics),
            "median_fold_ic": float(np.median(fold_ics)),
        }

n_consistent = sum(1 for s in fold_stats.values() if s["sign_consistency"] >= MIN_SIGN_CONSISTENCY)
# 显示文字：`{n_consistent}` 个特征在至少 `{MIN_SIGN_CONSISTENCY:.0%}` 的验证窗口中与自身的总体平均 IC 同号
print(
    f"{n_consistent} features keep their own sign in at least "
    f"{MIN_SIGN_CONSISTENCY:.0%} of the validation windows"
)

# %% [markdown]
# <a id="3-correcting-for-having-tested-every-feature-at-once"></a>
#
# ## 3. 对同时检验所有特征作多重检验校正
#
# 显著性水平为百分之五，意味着即使只有噪声，平均每二十次检验也会有一次达到显著水平。做几十次检验，即使所有特征都没有信息，也可以预期会有几项看似显著的发现。Benjamini-Hochberg 方法控制**错误发现率**，即在本笔记本判定为显著的特征中，将纯属噪声的特征所占比例的期望值控制在设定水平以内。具体做法是将 p 值从小到大排序，再将每个 p 值与随序位逐渐放宽的阈值比较。这比要求完全不出现假阳性宽松。目的是列出值得进一步研究的候选特征，而非证实单个论断时，这样的取舍更合适。
#
# **必须说明搜索范围，否则校正后的 p 值就没有意义。** 这里对两个上游笔记本输出的每个特征列，针对同一个标签各筛查一次。由价格衍生的列包括 `03_financial_features` 构建的期限结构、持有收益、动量、波动率、技术指标和日历特征族。由模型衍生的列则来自 `04_model_based_features` 中的三个特征族。两个笔记本在生成这些列时，都没有通过扫描参数网格来寻找与该标签的关联。因此，候选集本身并非搜索的产物，下方的计数也就适合作为分母。这项校正没有涵盖跨预测期的搜索，第 3.4 节会展示这部分搜索范围。
#
# 下方输出三个层次的结果。**未校正**时，两个问题都没有考虑。**Newey-West 校正**考虑了标签窗口重叠，但没有考虑检验次数。**错误发现率校正**两者都考虑。

# %%
feature_names = list(ic_results.keys())
p_values = [ic_results[f]["p_value"] for f in feature_names]

fdr_result = benjamini_hochberg_fdr(p_values, alpha=FDR_ALPHA, return_details=True)

# 汇总评估结果
eval_summary = pl.DataFrame(
    {
        "feature": feature_names,
        "source": ["temporal" if f in temporal_cols else "financial" for f in feature_names],
        "ic_mean": [ic_results[f]["mean_ic"] for f in feature_names],
        "hac_se": [ic_results[f]["hac_se"] for f in feature_names],
        "hac_t": [ic_results[f]["t_stat"] for f in feature_names],
        "hac_p": p_values,
        "fdr_p": list(fdr_result["adjusted_p_values"]),
        "fdr_sig": list(fdr_result["rejected"]),
        "naive_t": [ic_results[f]["naive_t_stat"] for f in feature_names],
    },
    schema_overrides={
        "ic_mean": pl.Float64,
        "hac_se": pl.Float64,
        "hac_t": pl.Float64,
        "hac_p": pl.Float64,
        "fdr_p": pl.Float64,
        "fdr_sig": pl.Boolean,
        "naive_t": pl.Float64,
    },
).sort(pl.col("ic_mean").cast(pl.Float64, strict=False).abs(), descending=True)

# 未校正这一层使用未经校正的 t 统计量。上面的 `p_values` 存放的是 Newey-West 检验的 p 值，如果在这里使用，两层就成了同一项检验。
n_significant_naive = sum(1 for f in feature_names if abs(ic_results[f]["naive_t_stat"]) > NAIVE_T)
n_significant_hac = sum(1 for f in feature_names if abs(ic_results[f]["t_stat"]) > NAIVE_T)
n_significant_fdr = int(fdr_result["n_rejected"])


def shrinkage(numerator: int, denominator: int) -> str:
    # 中文说明
    # 返回未校正检验判为显著的特征数是校正后检验的多少倍，或说明为何无法计算该比值。
    """How many times more features the uncorrected test announces, or why there is no ratio."""
    if denominator == 0:
        return "undefined - the corrected test announces nothing"
    return f"{numerator / denominator:.2f}x"


# 显示文字：搜索范围：`{len(feature_names)}` 个特征，一个标签
print(f"Searched set: {len(feature_names)} features, one label")
# 显示文字：未校正，|t| > `{NAIVE_T}`：      `{n_significant_naive}`
print(f"  uncorrected, |t| > {NAIVE_T}:      {n_significant_naive}")
# 显示文字：Newey-West 校正，|t| > `{NAIVE_T}`：       `{n_significant_hac}`
print(f"  Newey-West, |t| > {NAIVE_T}:       {n_significant_hac}")
# 显示文字：错误发现率校正，q < `{FDR_ALPHA}`：   `{n_significant_fdr}`
print(f"  false-discovery, q < {FDR_ALPHA}:   {n_significant_fdr}")
# 显示文字：未校正 / Newey-West 校正：      `{shrinkage(n_significant_naive, n_significant_hac)}`
print(f"  uncorrected / Newey-West:      {shrinkage(n_significant_naive, n_significant_hac)}")
# 显示文字：未校正 / 错误发现率校正： `{shrinkage(n_significant_naive, n_significant_fdr)}`
print(f"  uncorrected / false-discovery: {shrinkage(n_significant_naive, n_significant_fdr)}")

# %% [markdown]
# <a id="the-series-behind-the-average"></a>
#
# ### 均值背后的序列
#
# 上面每个数值都是对同一对象，即逐交易日 IC 序列的简要概括。一个看似不错的均值可能来自两种情形，单看汇总数值无法分辨。一种是关联只出现在某一段时期，该时段前后的序列都很平。另一种是序列在不同验证窗口之间变号，平均下来得到的数值并不代表任何一个时期的实际水平。因此，对于平均 IC 绝对值最大的特征，我们先画出序列，再看汇总值。
#
# 细线表示逐交易日 IC，在这样的时间尺度上主要是噪声。粗线表示约半年的滚动均值，可以看清关联集中出现在哪段时期。水平线标出全样本均值及其 Newey-West 区间。该区间反映均值的不确定性，而逐日序列本身的波动范围是另一个量，图中要比较的正是两者的差距。

# %%
series_features = eval_summary.head(LEADING_FOR_SERIES)["feature"].to_list()

fig = make_subplots(
    rows=len(series_features), cols=1, shared_xaxes=True, subplot_titles=series_features
)
for row, feat in enumerate(series_features, start=1):
    series = ic_timeseries[feat].sort(DATE_COL)
    bands = compute_ic_uncertainty(series, horizon=HAC_MAXLAGS, ic_col="ic")
    dates = series[DATE_COL].to_list()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=series["ic"].to_list(),
            mode="lines",
            line=dict(color=GRAY_FILLS["muted"], width=0.6),
            name="One session",
            legendgroup="session",
            showlegend=row == 1,
        ),
        row=row,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=series["ic"].rolling_mean(ROLLING_DAYS, min_samples=ROLLING_DAYS).to_list(),
            mode="lines",
            line=dict(color=COLORS["blue"], width=1.4),
            name="Rolling mean",
            legendgroup="rolling",
            showlegend=row == 1,
        ),
        row=row,
        col=1,
    )
    for value, dash, label, group in (
        (bands["mean_ic"], "solid", "Full-sample average", "mean"),
        (bands["ci_hac_lower"], "dot", "Its Newey-West interval", "band"),
        (bands["ci_hac_upper"], "dot", None, None),
    ):
        fig.add_hline(y=value, line=dict(color=COLORS["amber"], width=1, dash=dash), row=row, col=1)
        if label and row == 1:
            fig.add_trace(
                go.Scatter(
                    x=[dates[0]],
                    y=[value],
                    mode="lines",
                    line=dict(color=COLORS["amber"], width=1, dash=dash),
                    name=label,
                    legendgroup=group,
                ),
                row=row,
                col=1,
            )
    fig.add_hline(y=0, line=dict(color=GRAY_FILLS["border"], width=0.8), row=row, col=1)
# 显示文字：秩相关系数
fig.update_yaxes(title_text="Rank correlation")
# 显示文字：每日 IC 的波动幅度远大于其均值的绝对值
fig.update_layout(
    template="ml4t",
    height=200 * len(series_features) + 140,
    width=900,
    title_text="The daily IC swings far wider than the mean it averages to",
    legend=dict(orientation="h", y=-0.12),
)
# 显示文字：每个特征各有一幅时间序列图，上下排列。每幅图中的浅色线表示逐交易日秩相关系数，占据纵轴的大部分范围，数值随交易日在正负 0.5 左右之间波动。叠加的深色滚动均值线始终处于零附近的窄幅区间，水平线表示全样本均值，虚线标出该均值的 Newey-West 区间。逐交易日数值的波动幅度比均值的绝对值大一个数量级，这正是图中要展示的比较。
show_plotly_with_alt(
    fig,
    "One stacked time-series panel per feature. In each, the per-session rank correlation is a "
    "pale line filling most of the vertical range, swinging between roughly plus and minus 0.5 "
    "from one session to the next. Over it sit a dark rolling mean that stays within a narrow "
    "band near zero, a flat full-sample average line, and a dashed Newey-West interval around "
    "that average. The session-by-session scatter is an order of magnitude wider than the mean "
    "it averages to, which is the comparison the figure is making.",
)

# %% [markdown]
# <a id="every-feature-ranked-with-the-correction-attached"></a>
#
# ### 各特征的排名及校正结果
#
# 条形表示平均 IC，按大小排序，每个条形上的数字是对应的 Newey-West t 统计量。在本节和下一节中，颜色始终表示该特征是否通过错误发现率控制。要将条长和颜色结合起来看：即使某个条形名列最长的几个，也可能没有着色。这说明该特征的关联相对于其他特征较强，但相对于自身的不确定性仍然较弱。

# %%
top = eval_summary.head(min(RANKED_SHOWN, len(eval_summary))).sort("ic_mean")

SURVIVES, DOES_NOT = COLORS["blue"], GRAY_FILLS["muted"]

fig = go.Figure(
    go.Bar(
        x=top["ic_mean"].to_list(),
        y=top["feature"].to_list(),
        orientation="h",
        marker_color=[SURVIVES if sig else DOES_NOT for sig in top["fdr_sig"].to_list()],
        text=[f"t={value:.1f}" for value in top["hac_t"].to_list()],
        textposition="outside",
        showlegend=False,
    )
)
for colour, label in ((SURVIVES, "Clears false-discovery control"), (DOES_NOT, "Does not")):
    fig.add_trace(go.Bar(x=[None], y=[None], orientation="h", marker_color=colour, name=label))
fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
# t 统计量标在条形末端之外，因此坐标轴要在最长的条形外留出空间，否则最左侧的标签会与特征名称重叠。
ic_span = max(abs(value) for value in top["ic_mean"].to_list()) * 1.35
# 显示文字：各特征与未来收益率的平均秩相关系数
# 显示文字：与未来收益率的平均横截面秩相关系数
fig.update_layout(
    template="ml4t",
    height=620,
    width=900,
    title_text="Mean rank correlation with the forward return, by feature",
    xaxis_title="Mean cross-sectional rank correlation with the forward return",
    xaxis_range=[-ic_span, ic_span],
    yaxis_title="Feature",
    margin=dict(l=170),
    legend=dict(orientation="h", y=-0.14),
)
# 显示文字：水平条形图展示各特征与未来收益率的平均横截面秩相关系数。每个特征对应一个条形，从顶部最大的正值经过零排到底部最小的负值，每个条形都标有对应的 t 统计量。波动率特征族位于正值端，carry_21d 也在其中。mom_accel_long 独居负值端最下方，持有收益动量特征排在它上方。所有条形都很短，与零的距离只有零点零几。条形颜色表示是否通过错误发现率控制，整张图都使用表示未通过的颜色。
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the mean cross-sectional rank correlation with the forward return, "
    "one bar per feature, sorted from the most positive at the top through zero to the most "
    "negative at the bottom, with each bar annotated by its t-statistic. The volatility family "
    "occupies the positive end, with carry_21d among it; mom_accel_long sits alone at the "
    "negative end, with the carry-momentum features above it. Every bar is small, within a few "
    "hundredths of zero. Bars are shaded by whether they clear false-discovery control, and "
    "the whole chart is in the colour that does not.",
)

# %% [markdown]
# <a id="the-same-features-one-window-at-a-time"></a>
#
# ### 逐窗口查看同一批特征
#
# 上图的均值覆盖整个考察期。这里在每个验证窗口内分别计算同一个指标，每个点代表一个窗口，另用标记指出中位数。如果某个特征的点都在零的同一侧，总体均值就能反映该特征的方向。如果点分布在零的两侧，总体均值就是方向相反的时期之间的折中。这些点和中位数标记都取自符号一致率筛查所用的同一个函数，因此标出的值始终是图中各窗口数值的中位数。

# %%
fold_features = [f for f in eval_summary["feature"].to_list() if f in fold_stats][:FOLDS_SHOWN]
fig = go.Figure()
for feat in fold_features:
    per_fold = fold_mean_ics(ic_timeseries[feat])
    fig.add_trace(
        go.Scatter(
            x=per_fold,
            y=[feat] * len(per_fold),
            mode="markers",
            marker=dict(color=GRAY_FILLS["muted"], size=7),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[fold_stats[feat]["median_fold_ic"]],
            y=[feat],
            mode="markers",
            marker=dict(color=COLORS["amber"], size=11, symbol="diamond"),
            showlegend=False,
        )
    )
fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
# 显示文字：各领先特征在各窗口内的平均秩相关系数
# 显示文字：单个验证窗口内的平均秩相关系数（菱形标出各窗口的中位数）
fig.update_layout(
    template="ml4t",
    height=520,
    width=900,
    title_text="Each leading feature's mean rank correlation, window by window",
    xaxis_title="Mean rank correlation within one validation window (diamond marks the middle one)",
    margin=dict(l=170),
)
# 显示文字：点图中每个领先特征占一行。每行的灰色小点表示该特征在各验证窗口内的平均秩相关系数，琥珀色菱形标出这些窗口的中位数。竖线标示零值。十二行中有八行各有一个点落在竖线的另一侧，carry_momentum_5d 则有两个，这说明这些特征在部分窗口中发生了方向反转。有三行的点始终位于零线同一侧，分别是 ret_252d、carry_21d 和 mom_accel_long。每行的点都横跨图中相当一部分宽度，因此图中最突出的是各窗口之间的差异，单个窗口的位置并不突出。
show_plotly_with_alt(
    fig,
    "Dot plot with one row per leading feature. Each row shows the feature's mean rank "
    "correlation in each validation window as a small grey dot, with an amber diamond marking "
    "the middle window. A vertical rule marks zero. Eight of the twelve rows have one dot on "
    "the far side of that rule and carry_momentum_5d has two, so the feature's direction "
    "reverses in some window; three rows, ret_252d, carry_21d and mom_accel_long, keep every "
    "dot on one side. Within a row the dots are spread across much of the "
    "chart's width, so the disagreement between windows is the dominant feature of the "
    "picture rather than the position of any one of them.",
)

# %% [markdown]
# <a id="what-the-overlap-correction-costs"></a>
#
# ### 校正窗口重叠会使 t 统计量缩小多少？
#
# 每个点代表一个特征，横坐标为校正前的 t 统计量，纵坐标为校正后的 t 统计量。虚线表示两者相等的位置。如果点位于上半平面的虚线下方，或下半平面的虚线上方，就说明将重叠观测视为相互独立时，高估了该特征的证据强度。

# %%
fig = go.Figure(
    go.Scatter(
        x=eval_summary["naive_t"].to_list(),
        y=eval_summary["hac_t"].to_list(),
        mode="markers",
        marker=dict(
            color=[SURVIVES if s else DOES_NOT for s in eval_summary["fdr_sig"].to_list()],
            size=7,
        ),
        text=eval_summary["feature"].to_list(),
        showlegend=False,
    )
)
max_t = (
    max(
        eval_summary["naive_t"].cast(pl.Float64, strict=False).abs().max() or 1.0,
        eval_summary["hac_t"].cast(pl.Float64, strict=False).abs().max() or 1.0,
    )
    * 1.1
)
fig.add_trace(
    go.Scatter(
        x=[-max_t, max_t],
        y=[-max_t, max_t],
        mode="lines",
        line=dict(dash="dash", color=GRAY_FILLS["border"]),
        showlegend=False,
    )
)
# 显示文字：校正标签重叠后，每个 t 统计量都更接近零
# 显示文字：将各交易日视为相互独立时的 t 统计量
# 显示文字：Newey-West 校正后的 t 统计量
fig.update_layout(
    template="ml4t",
    height=480,
    width=760,
    title_text="Overlapping labels pull every t-statistic toward zero",
    xaxis_title="t-statistic treating each session as independent",
    yaxis_title="t-statistic after the Newey-West correction",
)
# 显示文字：散点图以假设各交易日相互独立时算出的 t 统计量为横坐标，以各特征经 Newey-West 校正后的 t 统计量为纵坐标，并以 45 度虚线为参照。每个点都落在虚线与横轴之间，没有点落在虚线上，因此每个校正值的绝对值都小于未校正值，而且离原点越远，差距越大。点的颜色表示特征是否通过错误发现率控制，所有点都使用表示未通过的颜色。
show_plotly_with_alt(
    fig,
    "Scatter plot of each feature's t-statistic after the Newey-West correction against the "
    "same t-statistic computed as if sessions were independent, with a dashed 45-degree "
    "reference line. Every point sits between that line and the horizontal axis rather than on "
    "it, so each corrected value is smaller in magnitude than the uncorrected one, and the gap "
    "widens with distance from the origin. Points are shaded by whether the feature clears "
    "false-discovery control, and all of them are in the colour that does not.",
)

# %% [markdown]
# 校正使各点向横轴移动，这正是 IC 序列存在正自相关时的结果：同一份证据只计算一次，消除了重复计数。随后，错误发现率控制再针对受检特征的数量施加第二重惩罚。图中以通过色标示的特征均通过了这两重校正。

# %% [markdown]
# <a id="the-same-features-against-the-other-forward-horizon"></a>
#
# ### 用另一预测期的收益率评估同一批特征
#
# 以上各项评估都使用同一个标签。本案例还构建了一个期限更长的未来收益率标签，两种期限的差异会影响策略能怎样运用特征。如果关联在一周期限上存在，到一个月时却已消失，那么无论均值如何，都不能据此持仓一个月。在每个已声明的预测期上重复测量，也能看清搜索范围有多大。筛查两个预测期后只报告表现较好的一个，同样构成搜索，而上面的错误发现率校正只接收了一组 p 值，无法涵盖这次搜索。
#
# 每个预测期都要按自身期限与留出集隔离。期限越长，未来收益率越晚才能确定。因此，某个交易日对于周度标签完全处于开发期内，其月度标签却可能要到留出期内才实现。为此，对每个预测期分别剔除向前推算该期限就会触及留出集的交易日。
#
# 计数依据的是每个*品种*自身的交易日，而非整个市场的交易日。各品种有报价的日期并不相同：在这个窗口中，股指合约有 2,170 个交易日有报价，谷物品种则超过 3,750 个。因此，市场的二十一个交易日对某个品种来说可能远不足二十一个交易日。按市场日历划界后留下的记录，其结果仍可能落入留出集。按品种分别计数，才能对每个品种执行含义相同的隔离规则。
#
# 对每个特征在每个预测期计算两个量。**平均 IC** 表示关联的水平。**IC 信息比率**是将均值除以各验证窗口均值的标准差，表示每单位不稳定性所对应的关联水平。这里特意按窗口而非按交易日计算该比率：预测期越长，相邻交易日的标签窗口重叠就越多，按交易日计算会让较长期限的表现显得更好，而这个原因与特征本身无关。

# %%
leaders = eval_summary.head(HORIZON_SHOWN)["feature"].to_list()
horizon_rows = []
for variant_label, variant_horizon in LABEL_HORIZONS.items():
    variant = (
        pl.read_parquet(CASE_DIR / "labels" / f"{variant_label}.parquet")
        .filter(pl.col("position") == 0)
        .select([*JOIN_COLS, variant_label])
    )
    # 标签按所属品种的实际交易日向前推算，而各品种的交易日并不相同。在该窗口的 3,853 个交易日中，RTY 有 2,170 天有报价，谷物品种则超过 3,750 天。因此，对部分日期不交易的品种，按市场日历推算的预测期终点会偏早，由此保留下来的记录，其结果要到留出期内才实现。所以要按各行所属品种的日历找出收益率最终确定的交易日，仅当该日在留出期开始之前才保留该行。
    sealed = (
        variant.sort(["product", DATE_COL])
        .with_columns(pl.col(DATE_COL).shift(-variant_horizon).over("product").alias("_settles"))
        .filter(pl.col("_settles").is_not_null() & (pl.col("_settles") < HOLDOUT_START))
        .drop("_settles")
    )
    joined = eval_panel.select([*JOIN_COLS, *leaders]).join(sealed, on=JOIN_COLS, how="inner")
    assert joined.is_empty() or joined[DATE_COL].max() < HOLDOUT_START
    for feat in leaders:
        valid = joined.select([DATE_COL, "product", feat, variant_label]).drop_nulls()
        series = (
            cross_sectional_ic_series(
                valid.select([DATE_COL, "product", feat]),
                valid.select([DATE_COL, "product", variant_label]),
                pred_col=feat,
                ret_col=variant_label,
                date_col=DATE_COL,
                entity_col="product",
                method="spearman",
                min_obs=MIN_CROSS_SECTION,
            )
            .drop_nulls("ic")
            .filter(pl.col("ic").is_not_nan())
            .sort(DATE_COL)
        )
        if len(series) < MIN_IC_DATES:
            continue
        window_means = fold_mean_ics(series)
        dispersion = float(np.std(window_means, ddof=1)) if len(window_means) > 1 else float("nan")
        horizon_rows.append(
            {
                "feature": feat,
                "horizon": variant_horizon,
                "ic_mean": float(series["ic"].mean()),
                "icir": float(np.mean(window_means)) / dispersion if dispersion else float("nan"),
            }
        )

horizon_ic = pl.DataFrame(horizon_rows)
# 显示文字：预测期对比：`{len(leaders)}` 个特征，涵盖 `{horizon_ic['horizon'].n_unique()}` 个已声明的预测期
print(
    f"Horizon profile: {len(leaders)} features across "
    f"{horizon_ic['horizon'].n_unique()} declared forward horizons"
)

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Average rank correlation", "Average divided by its spread across windows"),
    horizontal_spacing=0.12,
)
shown_direction = set()
for feat in leaders:
    profile = horizon_ic.filter(pl.col("feature") == feat).sort("horizon")
    if not len(profile):
        continue
    at_primary = profile.filter(pl.col("horizon") == PRIMARY_HORIZON)
    if not len(at_primary):
        continue
    positive = float(at_primary["ic_mean"][0]) > 0
    group = "Positive at the primary horizon" if positive else "Negative at the primary horizon"
    line = dict(color=COLORS["blue"] if positive else COLORS["copper"], width=1.6)
    for column, column_index in (("ic_mean", 1), ("icir", 2)):
        fig.add_trace(
            go.Scatter(
                x=profile["horizon"].to_list(),
                y=profile[column].to_list(),
                mode="lines+markers",
                line=line,
                opacity=0.85,
                name=group,
                legendgroup=group,
                showlegend=column_index == 1 and group not in shown_direction,
                hovertext=feat,
            ),
            row=1,
            col=column_index,
        )
    shown_direction.add(group)
fig.add_hline(y=0, line=dict(color=GRAY_FILLS["border"], width=0.8))
# 显示文字：所有领先特征在较长预测期上都保持原有方向
fig.update_layout(
    template="ml4t",
    height=460,
    width=980,
    title_text="Every leading feature keeps its direction at the longer horizon",
    legend=dict(orientation="h", y=-0.22),
)
for column_index in (1, 2):
    # 显示文字：预测期（交易日数）
    fig.update_xaxes(
        title_text="Forward horizon (sessions)",
        tickmode="array",
        tickvals=sorted(LABEL_HORIZONS.values()),
        row=1,
        col=column_index,
    )
# 显示文字：平均秩相关系数
fig.update_yaxes(title_text="Mean rank correlation", row=1, col=1)
# 显示文字：各窗口均值的平均值除以其标准差
fig.update_yaxes(title_text="Mean divided by its spread across windows", row=1, col=2)
# 显示文字：两幅斜率图并排展示，每幅图中每个领先特征对应一条线，连接该特征在 5 个交易日和 21 个交易日预测期上的数值。线条按该特征在主预测期上的相关系数符号着色。左图展示平均秩相关系数，正值组和负值组在两个预测期上都分居零线两侧，没有任何线条穿过零线。右图将各特征的均值除以其在不同窗口间的标准差。两组仍然分居零线两侧，而且从较短预测期到较长预测期，每条线都向零靠近。
show_plotly_with_alt(
    fig,
    "Two side-by-side slope panels, each with one line per leading feature joining its value at "
    "the 5-session horizon to its value at the 21-session horizon. Lines are coloured by their "
    "sign at the primary horizon. In the left panel, measuring the mean rank correlation, the "
    "positive and negative groups stay cleanly on their own sides of zero at both horizons and "
    "no line crosses over. The right panel divides each mean by its spread across windows; the "
    "same separation holds there, and every line moves toward zero from the shorter horizon "
    "to the longer.",
)

# %% [markdown]
# <a id="4-what-shape-is-the-relationship"></a>
#
# ## 4. 特征与收益率的关系呈什么形态？
#
# 相关系数可以说明特征与收益率联动，却无法说明模型能否用一条直线刻画这种关系。本节按特征值将品种分为五组，从最低组到最高组依次查看各组的平均收益率。如果分组收益率一路上升或一路下降，用一个系数就能刻画其趋势。如果走势在中途转向，则说明特征含有信息，但线性模型无法捕捉，后续笔记本中的树模型则有可能捕捉到。
#
# **在每个交易日内分别分组，每个交易日只计一次。** 与分组结果对照的相关系数按同一天内各品种的相对排名计算，因此分组也必须采用相同口径。如果将整张面板的所有行合在一起分一次组，就会把不同年份的观测值放在一起排序，让特征随时间的变化代替同一天各品种之间的差异。这样回答的是另一个问题，答案也不同。得到的分组走势甚至可能与旁边的相关系数相矛盾，而笔记本中并没有办法调和这两种结果。
#
# 每组绘出两个统计量。**均值**表示同时持有该组所有品种的组合能获得的收益率。**中位数**代表组内典型品种的收益率。两者不一致时，差异来自少数几个幅度很大的收益率，并不反映关系本身的形态，秩相关系数则更贴近中位数的走势。

# %% [markdown]
# 各子图优先展示通过错误发现率控制的特征，其余按相关系数绝对值从大到小补足。这样，即使通过的特征很少，图中仍有可供比较的信息。

# %%
fdr_shape = eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list()
top_features_for_shape = (
    fdr_shape + [f for f in eval_summary["feature"].to_list() if f not in fdr_shape]
)[:SHAPE_SHOWN]

QUANTILE_LABELS = [f"Q{i + 1}" for i in range(N_QUANTILES)]

monotonicity_scores = {}
quantile_spreads = {}
for feat in top_features_for_shape:
    profile = quantile_profile(
        eval_panel,
        feat,
        label_col,
        date_col=DATE_COL,
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_CROSS_SECTION,
    )
    if profile is None or profile.periods_used < MIN_IC_DATES:
        continue
    quantile_spreads[feat] = {
        "q_means": profile.means,
        "q_medians": profile.medians,
        "spread": profile.spread,
    }
    # 记录的形态得分是组序号与组内平均收益率之间的秩相关系数。各组收益率一路上升时得分为一，一路下降时为负一，中途转向时则接近零。
    monotonicity_scores[feat] = profile.monotonicity

# %%
if quantile_spreads:
    n_show = min(SHAPE_SHOWN, len(quantile_spreads))
    feats_to_show = list(quantile_spreads.keys())[:n_show]
    n_rows_fig = (n_show + 2) // 3
    fig = make_subplots(rows=n_rows_fig, cols=3, subplot_titles=feats_to_show, shared_yaxes=True)
    for idx, feat in enumerate(feats_to_show):
        r, c = divmod(idx, 3)
        fig.add_trace(
            go.Bar(
                x=QUANTILE_LABELS,
                y=quantile_spreads[feat]["q_means"],
                marker_color=COLORS["blue"],
                name="mean",
                legendgroup="mean",
                showlegend=idx == 0,
            ),
            row=r + 1,
            col=c + 1,
        )
        fig.add_trace(
            go.Scatter(
                x=QUANTILE_LABELS,
                y=quantile_spreads[feat]["q_medians"],
                mode="markers",
                marker=dict(color=COLORS["amber"], size=9, symbol="diamond"),
                name="median",
                legendgroup="median",
                showlegend=idx == 0,
            ),
            row=r + 1,
            col=c + 1,
        )
    # 所有子图使用同一纵轴范围，便于并排比较柱高。如果各图独立自动缩放，柱高就失去了可比性。
    span = max(
        abs(value)
        for feat in feats_to_show
        for key in ("q_means", "q_medians")
        for value in quantile_spreads[feat][key]
    )
    fig.update_yaxes(range=[-1.15 * span, 1.15 * span])
    # 显示文字：平均未来收益率
    fig.update_yaxes(title_text="Mean forward return", col=1)
    # 显示文字：各特征的分组收益走势与各自的相关方向一致
    fig.update_layout(
        template="ml4t",
        height=260 * n_rows_fig + 60,
        width=900,
        title_text="Each profile runs in the direction its own correlation gives it",
        legend=dict(orientation="h", y=-0.08),
    )
    # 显示文字：多幅小柱状图排列成网格，每个特征一幅，展示按该特征划分的五个等份组从 Q1 到 Q5 的平均未来收益率，每根柱子旁都有一个菱形标示中位数。所有子图共用同一纵轴刻度。四个波动率特征和 dist_from_6m_low 的分组收益率从 Q1 开始上升，在 Q4 达到峰值，到 Q5 略有回落。mom_accel_long 的分组收益率则呈阶梯式下降，Q1 和 Q2 较高，从 Q3 起接近零。各特征的走势都与自身秩相关系数的符号一致。中位数大多紧随均值变化，vol_63d 和 dist_from_6m_low 的 Q4 柱高则超过各自的中位数标记。
    show_plotly_with_alt(
        fig,
        "A grid of small bar charts, one per feature, each showing mean forward return across "
        "the five quintiles of that feature from Q1 to Q5, with a diamond marking the median "
        "beside every bar. All panels share one vertical scale. The four volatility features "
        "and dist_from_6m_low rise from Q1 to a peak at Q4 and ease at Q5, and mom_accel_long "
        "steps down, high in Q1 and Q2 and near zero from Q3 on, each matching the sign of its "
        "own rank correlation. The medians mostly track the means; the Q4 bars of vol_63d and "
        "dist_from_6m_low run past their markers.",
    )

# %% [markdown]
# 读这些子图时要看三点。第一，分组收益率是始终沿同一方向变化，还是中途转向，这决定了能否用单个系数刻画。第二，走势是否与该特征相关系数所指的方向一致。两者都在每个交易日内计算，因此方向通常一致，但它们毕竟是不同的统计量：如果分组走势两端平坦、中间转向，平均后可能指向任一方向。因此，当两者不一致时，应当查明原因，不能直接接受结果。第三，中位数标记是否与柱高同步变化。两者同步时，这一形态反映典型品种的表现。如果柱高远超中位数标记，该组均值就是由少数几个大幅收益拉高的。
#
# 分组收益率升至第四组、到第五组又回吐部分收益，这种形态很常见，值得与平坦走势区分开来。特征确实含有信息。用一个线性系数拟合所有排名时，局部反转只能被平均掉，而树模型可以单独区分最高组。

# %% [markdown]
# <a id="5-which-candidates-are-the-same-evidence-twice"></a>
#
# ## 5. 哪些候选特征重复提供了同一份证据？
#
# 如果两个特征只是名称不同，数值几乎一样，它们提供的信息就不会翻倍。但如果同时检验两者，筛查会将它们计为两项发现。如果用两者一起拟合模型，同一个效应就会分摊到两个系数上，两个系数随之反向变动。本节为此做两件事：按构建依据将特征归入不同特征族，再找出相关性高到应视为同一份证据的特征对，并按相关强度排序。
#
# 这里按名称分组，因为上游在构建特征时就按来源命名，例如，由期限结构构建的列带有期限结构前缀。这样归类成本很低，但有一个明确的薄弱点：一旦上游更改列名，该列就可能被归入兜底的“其他”类，因此也值得检查这一类，不能直接跳过。
#
# 各特征族的构建依据如下：
#
# - **持有收益** - 距交割最近的合约与其后一个交割月合约之间的价差，以及该价差的变化。当近月合约价格高于远月合约时，临近交割而向后展期的多头头寸会转入价格更低的合约，随后该合约价格向上收敛至现货价格。衡量这部分收益的标准指标就是价差大小。本族还包括由三个合约价格构成的期限曲线的曲率，用于判断价差是均匀扩大，还是使曲线发生弯曲。
# - **动量** - 不同回溯期的历史收益率及其变化率。
# - **波动率** - 品种自身收益率在多个回溯期内的已实现波动率，以及不同回溯期波动率之间的比值。
# - **夏普比率** - 历史收益率除以同一窗口内的波动率。
# - **技术指标** - 相对强弱指数、价格与移动平均线的距离、价格与滚动高点或低点的距离等图表指标。
# - **日历** - 交易日在一年中或展期周期中所处的位置。
# - **temporal_arima**、**temporal_regime**、**temporal_fft** - 三个模型衍生特征族，分别包括拟合后的时间序列模型给出的预测及其误差、处于模型拟合出的某一市场状态的概率，以及从价格序列的频率成分中提取的指标。


# %%
def assign_feature_family(name: str) -> str:
    # 中文说明
    # 根据特征名称，将其映射到构建该特征时所属的特征族。
    """Map a feature name to the family it was built from."""
    if any(k in name for k in ["carry", "curvature"]):
        return "carry"
    if name.startswith("ret_") or "mom" in name.lower():
        return "momentum"
    if name.startswith("vol_") or name in ("vr_63d",):
        return "volatility"
    if "sharpe" in name:
        return "sharpe"
    if any(name.startswith(p) for p in ["rsi", "ma_ratio", "dist_from", "ts_mom"]):
        return "technical"
    if any(k in name for k in ["month_", "quarter", "roll_", "season", "day_of_year"]):
        return "calendar"
    if any(k in name for k in ["rank", "composite", "ls_signal", "risk_adj"]):
        return "cross_sectional"
    return "other"


families = {feat: assign_feature_family(feat) for feat in all_feature_cols}

# 模型衍生列则按生成它们的估计器分组，因为同组特征共用的是模型，底层价格指标不一定相同。
for feat in temporal_cols:
    if "regime" in feat.lower() or "hmm" in feat.lower():
        families[feat] = "temporal_regime"
    elif "fft" in feat.lower() or "spectral" in feat.lower():
        families[feat] = "temporal_fft"
    elif "arima" in feat.lower():
        families[feat] = "temporal_arima"
    else:
        families[feat] = "temporal_other"

# %% [markdown]
# 计算两两相关系数时，只抽取部分交易日。这一指标衡量两个特征列之间的相关性，在样本期内变化缓慢，因此用几百个交易日就能获得与使用全部交易日同样好的估计，而计算成本仅为在整个面板上计算完整相关矩阵的一小部分。

# %%
CORRELATION_SAMPLE_SESSIONS = 200
sample_step = max(1, n_dates // CORRELATION_SAMPLE_SESSIONS)
sample_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]
corr_matrix = (
    eval_panel.filter(pl.col(DATE_COL).is_in(sample_dates))
    .select(evaluable_features)
    .to_pandas()
    .corr(method="spearman")
)

high_corr_pairs = [
    (corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j])
    for i in range(len(corr_matrix))
    for j in range(i + 1, len(corr_matrix))
    if abs(corr_matrix.iloc[i, j]) > REDUNDANCY_CUT
]
# 显示文字：`{len(high_corr_pairs)}` 个特征对的相关系数绝对值超过 `{REDUNDANCY_CUT:.2f}`，共 `{len(evaluable_features) * (len(evaluable_features) - 1) // 2}` 对
print(
    f"{len(high_corr_pairs)} feature pairs correlate above {REDUNDANCY_CUT:.2f}, "
    f"out of {len(evaluable_features) * (len(evaluable_features) - 1) // 2} pairs"
)

# %% [markdown]
# <a id="which-families-the-candidates-fall-into"></a>
#
# ### 候选特征分别属于哪些特征族？
#
# 每个特征族占一行，列出该族的特征数、这些特征与未来收益率的平均相关强度，以及其中通过错误发现率控制的特征数。相关系数绝对值的平均值表明哪些特征族值得关注，保留符号的平均值则表明族内特征方向是否一致，还是正负效应相互抵消。

# %%
fdr_sig_features = set(eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list())
fam_df = (
    pl.DataFrame(
        [
            {
                "feature": feat,
                "family": families.get(feat, "other"),
                "ic": ic_results[feat]["mean_ic"],
                "fdr_sig": feat in fdr_sig_features,
            }
            for feat in ic_results
        ]
    )
    .group_by("family")
    .agg(
        pl.len().alias("n_features"),
        pl.col("ic").abs().mean().alias("avg_abs_ic"),
        pl.col("ic").mean().alias("avg_ic"),
        pl.col("fdr_sig").sum().alias("n_fdr_sig"),
    )
    .sort("avg_abs_ic", descending=True)
)
with pl.Config(tbl_rows=fam_df.height):
    display(fam_df)

# %% [markdown]
# <a id="the-strongest-pairs"></a>
#
# ### 相关性最强的特征对
#
# 特征这么多，如果画出完整的相关矩阵，刻度标签会小得无法辨认，图中也大多是空白。这里要判断的是哪些特征对把同一份证据计算了两次，因此只对相关性最强的特征对排序。超过阈值的特征对数量由程序直接输出，不写死在标题里，因而不会过时。

# %%
ranked_pairs = sorted(high_corr_pairs, key=lambda item: -abs(item[2]))[:TOP_PAIRS]
if ranked_pairs:
    # 坐标轴以零为基准，按各特征对相关系数的实际范围延伸，这样即使所有相关系数同号，也不会空出半条坐标轴。
    rhos = [rho for _, _, rho in ranked_pairs]
    pair_range = [min(0.0, min(rhos)) - 0.05, max(0.0, max(rhos)) + 0.05]
    fig = go.Figure(
        go.Bar(
            x=[rho for _, _, rho in ranked_pairs][::-1],
            y=[f"{a} / {b}" for a, b, _ in ranked_pairs][::-1],
            orientation="h",
            marker_color=[
                COLORS["blue"] if rho > 0 else COLORS["copper"] for _, _, rho in ranked_pairs
            ][::-1],
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
    # 显示文字：相关性最强的特征对几乎重复提供了同一信息
    # 显示文字：两两 Spearman 秩相关系数
    # 显示文字：特征对
    fig.update_layout(
        template="ml4t",
        height=520,
        width=900,
        title_text="The strongest pairs are near-duplicates, not merely related",
        xaxis_title="Pairwise Spearman correlation",
        xaxis_range=pair_range,
        yaxis_title="Feature pair",
        margin=dict(l=260),
    )
    # 显示文字：水平条形图展示两两 Spearman 秩相关系数，每个特征对对应一个条形，按相关强度从上到下排列。除一对外，所有条形都向右超过 0.9，最强的一对接近 1.0。例外是 fft_spectral_entropy 与 fft_energy_126d，其条形向左越过负 0.9。条形从上到下仅略微缩短，整体看起来边缘几乎齐平，没有逐级衰减的形态。特征对的标签说明了原因：大多数配对要么是同一指标在两个窗口上的取值，要么是某个指标的数值与其自身的排名。
    show_plotly_with_alt(
        fig,
        "Horizontal bar chart of pairwise Spearman correlation, one bar per feature pair, "
        "sorted from the most correlated at the top. Every bar but one reaches past 0.9 to the "
        "right and the strongest approaches 1.0; the exception, fft_spectral_entropy against "
        "fft_energy_126d, reaches past minus 0.9 to the left. The bars shorten only slightly "
        "down the list, so the chart is a nearly flat block rather than a decaying one. The pair labels show why: "
        "most are the same quantity at two windows or a level beside its own rank.",
    )

# %% [markdown] tags=["results"]
# **在这些验证窗口中，展期收益水平及其变化与未来收益率的相关方向相反。本次筛选报告了这一现象，但未判定其成因。** 按教科书对展期收益的解释，近月合约价格高出远月合约最多的品种，能让向后续合约展期的多头持有者获益。因此，按展期收益排序时，通常做多排名靠前的品种。本例中，衡量展期收益水平的特征符合这一方向：`carry_21d` 是 21 个交易日的平均展期收益，其 Newey-West t 统计量在本次筛选中最大，且在全部五个窗口中均保持同号。`carry_pct` 和 `carry_rank` 的相关方向相同，但相关性较弱。衡量变化的特征则方向相反：`carry_momentum_5d` 和 `carry_momentum_21d` 的相关系数均为负，表明展期收益刚刚上升的品种，在随后一周的表现逊于展期收益刚刚下降的品种。对整个特征族取平均时，两个方向的效应几乎相互抵消。
#
# 现有证据与两种解释都相符，无法区分二者。一种解释是，展期收益的变化反映了独立于展期收益溢价的短期反转效应。另一种解释是，短期内观察到的是展期收益水平本身的均值回归。无论哪种解释成立，将水平与变化并列排序都会混合符号相反的效应。本次筛选无法判定哪种解释成立：在单个窗口、单一预测期限上计算单变量相关系数，无法回答这个问题，同时纳入这两列特征的模型才适合用来分析。筛选应当让读者看到相关系数的正负号，不能让按绝对值排序掩盖方向，因此排名图保留了正负号。

# %% [markdown]
# <a id="6-one-decision-per-feature"></a>
#
# ## 6. 为每个特征作出一项决策
#
# 按以下规则，为每个特征赋予书中表 7.2 所列三种结果之一。
#
# | 决策 | 判据 | 路径 |
# |----------|----------|-------|
# | **STOP** | 覆盖率或数值停滞率未达标 | - |
# | **PROCEED** | 通过错误发现率控制 | 确认 |
# | **PROCEED** | 在足够多的验证窗口中与自身总体平均相关系数同号，*且*平均相关系数的绝对值达到下限 | 探索 |
# | **REVISE** | 其余情况 | - |
#
# **通往 PROCEED 的两条路径满足其一即可，无须同时满足。** 因此，进入 PROCEED 的特征数可能超过通过错误发现率控制的特征数，两组特征不能等同看待。每一行的 `note` 列都记录了实际采用的路径。只看决策而忽略这一列，就会把已获确认与尚未获确认的特征视为同样的发现。
#
# **探索路径用于过滤候选特征，不构成统计检验。** 第 7.4 节区分了探索与确认两个环节：探索环节依据稳定性决定哪些特征进入下一步，并不以显著性峰值为准。这里采用的就是探索路径。之所以设置这条路径，是因为按周评估三十个品种的横截面时，错误发现率控制往往会让所有特征都无法过关。如果筛选给出的候选名单为空，后续建模笔记本就无从据此判断哪些候选特征值得投入算力。相关系数下限体现了一项判断：考虑到策略需要承担 `config/setup.yaml` 为回测设定的佣金、买卖价差和展期滑点，多弱的关联仍值得纳入策略？秩相关系数无法直接换算为收益率，因此不能根据这些成本算出下限。正因如此，这个下限是明确设定的，通过这条路径进入 PROCEED 的特征也未得到任何检验的确认。
#
# **REVISE 表示尚未排除。** 它既不是较弱的 PROCEED，也不代表否决。它只说明本次筛选没有找到该特征单独有效的证据。一个特征单独使用时可能毫无价值，与其他特征结合时却可能有用。只有 STOP 表示这一列本身不可用。

# %%
triage = {}
for feat in all_feature_cols:
    if not correctness[feat]:
        triage[feat] = ("STOP", "correctness_fail")
        continue

    if feat not in ic_results:
        triage[feat] = ("REVISE", "insufficient_data")
        continue

    is_fdr_sig = feat in fdr_sig_features
    sign_con = fold_stats.get(feat, {}).get("sign_consistency", 0)
    abs_ic = abs(ic_results[feat]["mean_ic"])

    if is_fdr_sig:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif sign_con >= MIN_SIGN_CONSISTENCY and abs_ic >= IC_THRESHOLD:
        triage[feat] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feat] = ("REVISE", "not_significant_standalone")

# %% [markdown]
# <a id="the-record-this-notebook-hands-on"></a>
#
# ### 本笔记本输出的记录
#
# 每个候选特征占一行，记录相应的决策及其全部依据。读者即使对规则有异议，也无须重新运行筛选就能审视这些依据。`20_strategy_synthesis/02_feature_evaluation` 读取全部九个案例研究的这份文件，比较各案例筛选出了多少项发现。
#
# 逐交易日的相关系数序列以长表格式保存在同一目录中。上文的每个标量都是对这一原始序列的概括，第 3 节的图也据此绘制。

# %%
ledger_rows = []
for feat in all_feature_cols:
    decision, note = triage[feat]
    row = {
        "feature": feat,
        "family": families.get(feat, "other"),
        "source": "temporal" if feat in temporal_cols else "financial",
        "ic_mean": ic_results.get(feat, {}).get("mean_ic"),
        "hac_t": ic_results.get(feat, {}).get("t_stat"),
        "hac_p": ic_results.get(feat, {}).get("p_value"),
        "fdr_p": None,
        "fdr_sig": False,
        "sign_consistency": fold_stats.get(feat, {}).get("sign_consistency"),
        "worst_fold_ic": fold_stats.get(feat, {}).get("worst_fold_ic"),
        "monotonicity": monotonicity_scores.get(feat),
        "coverage": coverage[feat],
        "staleness": staleness[feat],
        "decision": decision,
        "note": note,
    }
    match = eval_summary.filter(pl.col("feature") == feat)
    if len(match) > 0:
        row["fdr_p"] = match["fdr_p"][0]
        row["fdr_sig"] = bool(match["fdr_sig"][0])
    ledger_rows.append(row)

triage_ledger = pl.DataFrame(ledger_rows)
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")

ic_ts_all = pl.concat(
    [ts.with_columns(pl.lit(feat).alias("feature")) for feat, ts in ic_timeseries.items()]
)
ic_ts_all.write_parquet(EVAL_DIR / "ic_timeseries.parquet")

# 显示文字：已写入 `{display_path(EVAL_DIR / 'triage_ledger.parquet')}`，共 `{triage_ledger.height}` 行
print(f"Wrote {display_path(EVAL_DIR / 'triage_ledger.parquet')}, {triage_ledger.height} rows")
# 显示文字：已写入 `{display_path(EVAL_DIR / 'ic_timeseries.parquet')}`，共 `{ic_ts_all.height}` 行
print(f"Wrote {display_path(EVAL_DIR / 'ic_timeseries.parquet')}, {ic_ts_all.height} rows")

# %% [markdown]
# <a id="how-the-decisions-divide-and-by-which-route"></a>
#
# ### 按决策结果和路径统计特征数

# %%
decision_summary = (
    triage_ledger.group_by("decision", "note")
    .agg(pl.len().alias("n_features"))
    .sort(["decision", "n_features"], descending=[False, True])
)
with pl.Config(tbl_rows=decision_summary.height, fmt_str_lengths=40):
    display(decision_summary)

# %% [markdown] tags=["results"]
# **本次筛选得出了什么结论，这些结论有多大分量。** 本例没有任何特征通过错误发现率控制。这反映了测量本身的特点，并非筛选出了问题。在任一交易日，基于三十个品种计算的横截面秩相关系数所含的信息都很有限。由于相邻交易日的周度收益率标签彼此重叠，各日观测远非独立，因此每个均值所依据的有效样本量只占交易日数的一小部分。在这样的条件下，关联必须足够强，才能通过多重检验校正。
#
# **所有进入 PROCEED 的特征都走的是探索路径。** 共有五个验证窗口，因此符号一致率只有六种可能取值。过关的门槛是至少三个窗口的相关系数与该特征的总体平均相关系数同号。即使没有实质关联，也大约有一半的机会过关。因此，这条路径只能排除局限于单一时段的相关性，无法证明更多。如果读者把记录表中经此路径晋级的特征当成一项发现，就会被自己的归纳误导。这正是每一行都要记录晋级路径的原因。
#
# 本笔记本并不对整个案例研究下结论。逐一筛选特征是必要的，但仅凭这一步还不够。这些特征中是否有可用于交易的信号，要由后续笔记本中的回测来判断。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **在 p 值旁注明搜索规模。** 上述三种口径得出的特征数相差很大。这一差距是检验全部特征而非仅检验一个特征所付出的代价。不知道搜索范围，就无法解读由此得出的显著性结论。因此，笔记本直接打印实际搜索的范围，而不只用文字描述。
# 2. **在特征处于样本外的区间衡量关联。** 逐折拟合的特征只有在各自的验证窗口内才是样本外的。如果在整个开发期衡量覆盖率，得到的只是这些窗口恰好覆盖的时间比例，正确性检查便会把这一设计特性误判为特征列有问题。在相同的数据行上筛选全部候选特征，也能确保排名反映的是特征之间的差异，而非窗口之间的差异。
# 3. **以特征自身的相关方向判断稳定性。** 相关系数始终为负的特征与始终为正的特征同样可用。如果规则只统计正相关窗口，那么无论设定什么阈值，可靠的反向预测因子都无法晋级。
# 4. **按计算秩相关时的排序方式分组。** 如果把整张面板合在一起划分分位数组，而不在每个交易日内单独划分，分组结果回答的是特征随时间变化的问题，旁边的相关系数回答的却是特征在不同品种之间有何差异的问题。这样一来，两者即使结论不一致，也可能看似相互印证。
# 5. **对案例研究设定的每个预测期限重复测量。** 筛选两个期限却只报告表现较好的一个，本身就是一次搜索。多重检验校正没有收到这次搜索的信息，也就无法将它计入。
# 6. **明确每种决策能说明什么。** 只有 STOP 表示特征列不可用。经确认路径进入 PROCEED 的特征是一项发现，经探索路径进入 PROCEED 的特征仍是候选项，REVISE 则既不表示认可，也不表示否决。
#
# **已知局限。** 本次筛选逐一评估特征，因此无法识别只有与另一特征结合才提供信息的特征。筛选只对一个标签进行了详细分析，另一个标签仅用于比较不同预测期限的结果。五个窗口的符号一致率是一项粗略的统计量。探索路径的相关系数下限来自对成本的判断，并非根据数据估计得出，因此是整套规则中最值得商榷的部分。
#
# **哪些笔记本会读取这些记录。** `20_strategy_synthesis/02_feature_evaluation`（第 20 章）加载全部九个案例研究的记录表，比较各案例的发现。从 [`06_linear`](06_linear.ipynb)（第 11 章）开始，后续建模笔记本通过 `load_modeling_dataset` 加载完整特征集，再结合各自的模型选择特征。它们不读取这份记录表。这里的决策记录了单变量筛选能够得出的结论，并不用于过滤下游模型的输入。
