# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# <a id="etfs-which-features-carry-information-about-the-forward-return"></a>
#
# # ETF：哪些特征包含未来收益的信息？
#
# 第 8、9 章为本案例构建了两张特征矩阵。`financial.parquet` 存放按历史日线直接计算的滚动收益、波动率及振荡指标；`04_model_based_features` 写出 `model_based.parquet`，列是按前滚窗口拟合的模型输出。此前两本笔记本都未回答这些特征能否预测未来。本篇逐项评估这一问题。
#
# 衡量指标是**信息系数**，简称 IC。每个日期分别按特征值和其后一个月实现的收益给 ETF 排名，计算两个排名的相关系数。这样每日一个数值，组成开发样本上的时间序列。其后均是对这条序列的推断：考虑相邻月度收益窗口的重叠后，平均关联还有多少证据？再考虑同时对所有特征都检验了同一个问题后，又剩多少？这种关联在不同前滚窗口里是否都成立，还是仅靠一段有利行情？
#
# **学习目标。** 完成本篇后，你将能：
#
# - 逐日衡量每项特征给资产排序的能力，结合之后实现的收益阅读整条序列与均值。
# - 根据重叠远期收益引起的序列依赖修正 t 统计量，并说明修正削弱了多少表面显著性。
# - 根据同时进行的检验数调整结果，并在结果旁报告搜索规模，便于判断这里的 p 值有多强的证据意义。
# - 根据各窗口的效应符号，区分在各前滚窗口中均有效的特征与只在某段时期有效的特征。
# - 识别近乎同一测量的特征对，避免误以为同族特征众多就是独立佐证。
#
# **书中对应内容**：第 7 章第 7.3 节（单变量特征—标签评估）、第 7.4 节（搜索统计和多重检验）。有关搜索控制，还可参见第 8.6 节。
#
# **准备工作**：`02_labels` 已写出远期收益标签，`03_financial_features` 和 `04_model_based_features` 已写出 `features/financial.parquet` 与 `features/model_based.parquet`。
#
# **写入内容。** `evaluation/triage_ledger.parquet` 为每个候选特征写一行，包含统计量及 PROCEED、REVISE 或 STOP 判定；`evaluation/ic_timeseries.parquet` 存放生成这些统计量的每日序列。`20_strategy_synthesis/02_feature_evaluation.py` 读取该台账，比较九个案例的结论。从 `06_linear` 起，各建模笔记本仍使用完整特征矩阵训练，这项筛查只提供证据，不直接删特征。

# %%
# 中文说明
# 特征评估——ETF 案例。
"""Feature evaluation - ETFs case study."""

import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, compute_ic_uncertainty
from plotly.subplots import make_subplots
from scipy.stats import spearmanr

import utils.style as style
from case_studies.utils.feature_engineering import (
    assign_families,
    families_from_config,
    quantile_profile,
)
from utils.artifact_specs import load_setup_config, resolve_label_buffer
from utils.cv_splits import generate_cv_splits
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import get_case_study_dir

COLORS = style.COLORS
GRAY_FILLS = style.GRAY_FILLS

# %% tags=["parameters"]
# 正式运行的默认参数
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="settings-and-what-each-one-decides"></a>
#
# ## 各项设置决定什么
#
# 筛查、分级判定和图表依赖的设置都在此处确定。案例已经声明的设置取自 `config/setup.yaml`，由本笔记本决定的设置则写成具名常量。在下文再次手填某个阈值，会让同一项决定有两个定义来源。
#
# 其中四项来自配置。**主标签**是下文所有统计量所针对的远期收益。其**期限**决定了隔离留出期所需的缓冲宽度，也决定了标准误修正的带宽，因为按日取样的一个月远期收益与下一日的观测仅有一个交易日不重叠。自**留出边界**当天起，任何数据行都不得用于本笔记本的分析。**前滚折**也依据同一配置重新推导，无需预先存储。
#
# 其余设置由本笔记本决定，读者可以根据自己的数据作出不同选择。
#
# - 当日有报价的 ETF 必须达到一定数量，截面秩相关才有意义。数量不足时，该日期不计入序列。
# - 特征必须在大部分行上有值，才具备筛查条件，而且其值必须随日期变化。如果面板中一半的行都重复前一日的值，这一列反映的是行情数据源的状况。
# - 假发现水平规定晋级特征中允许的假发现比例。
# - 探索路径的阈值规定了值得用于月度调仓的最小平均秩相关。符号一致率门槛规定了至少多大比例的前滚历史必须方向一致，才能视为稳定。
# - 两项特征的排名一致程度超过冗余阈值时，将两者合计为一份证据。

# %%
CASE_STUDY_ID = "etfs"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

SETUP = load_setup_config(CASE_STUDY_ID)
eval_config = SETUP["evaluation"]

PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
assert LABEL_BUFFER, f"No label buffer configured for {PRIMARY_LABEL}"
HAC_MAXLAGS = int(re.match(r"^(\d+)", LABEL_BUFFER).group(1))
LABEL_HORIZON = HAC_MAXLAGS
HOLDOUT_START = date.fromisoformat(eval_config["holdout_start"])

MIN_CROSS_SECTION_TARGET = 10  # 每日计算截面秩相关所需的最少 ETF 数
IC_THRESHOLD = 0.01  # 探索路径允许晋级的最小平均 IC 幅度
N_QUANTILES = 5  # 关系形状诊断中每天划分的组数
MIN_COVERAGE = 0.70  # 数据质量门槛要求的非空比例
MAX_STALENESS = 0.50  # 数据质量门槛允许的相对前日未变化比例
FDR_ALPHA = 0.05  # 晋级结果中允许的假发现比例
NAIVE_T = 1.96  # 比较朴素估计与 HAC 估计时使用的双侧正态临界值
MIN_SIGN_CONSISTENCY = 0.60  # 探索路径要求的各折符号一致率
REDUNDANCY_CUT = 0.7  # 两项特征合并视为一份证据的 |rho| 阈值

# 显示文字：标签：`{PRIMARY_LABEL}`，期限为 `{LABEL_HORIZON}` 个交易日的远期收益。
# 相邻标签共享其中 `{LABEL_HORIZON - 1}` 个交易日。因此标准误修正允许 `{HAC_MAXLAGS}` 个交易日的依赖，隔开留出期的缓冲宽度为 `{LABEL_HORIZON}` 个交易日。
# 留出期：自 `{HOLDOUT_START}` 起的数据均不用于本篇分析。
# 前滚设计：共 `{eval_config['n_splits']}` 折，每折训练 `{eval_config['train_size']}`、验证 `{eval_config['val_size']}`。
print(
    f"Label: {PRIMARY_LABEL}, a forward return over {LABEL_HORIZON} trading sessions.\n"
    f"Consecutive labels therefore share {LABEL_HORIZON - 1} of those sessions, so the\n"
    f"  standard-error correction is given {HAC_MAXLAGS} sessions of dependence to allow for,\n"
    f"  and the holdout seal is {LABEL_HORIZON} sessions wide.\n"
    f"Holdout: dates from {HOLDOUT_START} onward inform nothing in this notebook.\n"
    f"Walk-forward design: {eval_config['n_splits']} folds, "
    f"{eval_config['train_size']} of training and {eval_config['val_size']} of validation each."
)

# %% [markdown]
# <a id="a-the-panel-this-is-measured-on"></a>
#
# ## A. 在哪个面板上衡量
#
# 输入三个文件：两张特征矩阵和远期收益标签。按日期及 ETF 连接，两者的组合是本案例中每行的标识。
#
# 基于模型的矩阵要先限制范围再筛查。其中各列来自模型：描述宽基市场平静或承压的两状态模型、十条参考价格序列的滤波变换，以及逐 ETF 的波动率模型。`04_model_based_features` 使用**重估日程**：先预热，在截至当时的全部数据上拟合，再用这组参数生成随后直至下次重估前的数值，一直推进到历史末端。没有观测参与估计用于描述自身的参数，因此某日期只有一个值，不同窗口中的模型都读同一个值；表中每个日期和 ETF 只有一行。
#
# 一个**前滚窗口**（折）由两段相邻日期范围构成：先是用于拟合模型的历史，然后是模型未看过的区段。筛查使用后者。在训练日期计算秩相关只是在衡量描述对拟合样本的契合程度，而且后续模型也在验证日期评分。因此**评估面板取各验证区间的并集**，两张矩阵均限于这一面板筛查。
#
# 下方单元也支持旧版产物：当时 `04` 在每折内拟合，相同日期会按折重复写出。对这种结构不能只按日期筛选，每行只能保留在生成它的那一折的验证区间内。分支的注释说明了何时可移除这段兼容处理。

# %%
JOIN_COLS = ["timestamp", "symbol"]
DATE_COL = "timestamp"

features = pl.read_parquet(CASE_DIR / "features" / "financial.parquet").with_columns(
    pl.col("timestamp").cast(pl.Date)
)
model_based_artifact = pl.read_parquet(CASE_DIR / "features" / "model_based.parquet").with_columns(
    pl.col("timestamp").cast(pl.Date)
)
label_df = pl.read_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet").with_columns(
    pl.col("timestamp").cast(pl.Date)
)
label_col = [c for c in label_df.columns if c not in ("timestamp", "symbol")][0]

financial_cols = [c for c in features.columns if c not in JOIN_COLS]
model_based_cols = [c for c in model_based_artifact.columns if c not in (*JOIN_COLS, "fold")]

# 显示文字：financial.parquet：`{features.height:,}` 行，`{len(financial_cols)}` 个特征，日期自 `{features[DATE_COL].min()}` 至 `{features[DATE_COL].max()}`
# model_based.parquet：`{model_based_artifact.height:,}` 行，`{len(model_based_cols)}` 个特征，`{('one row per date, ETF and fold' if 'fold' in model_based_artifact.columns else 'one row per date and ETF')}`
# `{PRIMARY_LABEL}`.parquet：`{label_df.height:,}` 行，标签列 `{label_col!r}`
print(
    f"financial.parquet:   {features.height:,} rows, {len(financial_cols)} features, "
    f"{features[DATE_COL].min()} to {features[DATE_COL].max()}\n"
    f"model_based.parquet: {model_based_artifact.height:,} rows, {len(model_based_cols)} features, "
    f"{'one row per date, ETF and fold' if 'fold' in model_based_artifact.columns else 'one row per date and ETF'}\n"
    f"{PRIMARY_LABEL}.parquet:  {label_df.height:,} rows, label column {label_col!r}"
)

# %% [markdown]
# <a id="what-is-in-the-feature-set"></a>
#
# ### 特征集中有什么
#
# `config/setup.yaml` 声明本案例的特征登记表，每族一行，说明读取什么、回看多远，以及用于基金间排序还是刻画排序时的市场环境。`03_financial_features` 据此构建矩阵，此处使用同一份登记表，使前后两处对同一特征的归类一致。登记表只覆盖价格衍生矩阵，其中没有模型生成的列，因此后者按生成它们的模型命名。

# %%
FAMILY_REGISTER = families_from_config(SETUP)
families = assign_families(financial_cols, FAMILY_REGISTER)


def model_based_family(column: str) -> str:
    # 中文说明
    # 根据产生它的模型，为一列模型特征命名。
    """Name a model-based column by the model that produced it."""
    if column.startswith("regime_"):
        return "market regime (HMM)"
    if column.startswith("ffd_"):
        return "fractional differencing"
    return "conditional volatility (GARCH)"


families |= {c: model_based_family(c) for c in model_based_cols}

all_feature_cols = financial_cols + model_based_cols
source_of = {c: ("financial" if c in financial_cols else "model-based") for c in all_feature_cols}

inventory = (
    pl.DataFrame(
        {
            "family": [families[c] for c in all_feature_cols],
            "source": [source_of[c] for c in all_feature_cols],
            "feature": all_feature_cols,
        }
    )
    .group_by(["source", "family"])
    .agg(pl.len().alias("features"), pl.col("feature").sort().str.join(", ").alias("columns"))
    .sort(["source", "features"], descending=[False, True])
)
display(inventory)

# %% [markdown]
# <a id="the-walk-forward-folds"></a>
#
# ### 前滚验证折
#
# `generate_cv_splits` 依据标签表的日期及 `config/setup.yaml` 声明的设计推导折边界。`04_model_based_features` 正是通过它决定各行所属的折，`load_modeling_dataset` 也通过它服务各建模笔记本，因此同一折编号在各处都对应相同的一对日期区间。
#
# 按时间顺序编号，折 0 最早，编号最大的折终止于留出边界附近。每个验证区间都在边界前预留足够间隔，使最后一个验证日的远期收益能在留出期开启前实现。

# %%
splits = generate_cv_splits(
    label_df.select(DATE_COL).unique().sort(DATE_COL),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
)


def _as_date(value) -> date:
    return pd.Timestamp(value).date()


for split in splits:
    # 显示文字：第 `{split['fold']}` 折：训练 `{_as_date(split['train_start'])}` → `{_as_date(split['train_end'])}`，验证 `{_as_date(split['val_start'])}` → `{_as_date(split['val_end'])}`
    print(
        f"  Fold {split['fold']}: train {_as_date(split['train_start'])} → "
        f"{_as_date(split['train_end'])}, validation {_as_date(split['val_start'])} → "
        f"{_as_date(split['val_end'])}"
    )

# %% [markdown]
# <a id="restricting-to-validation-and-sealing-the-holdout"></a>
#
# ### 限定验证区间并隔离留出期
#
# 两个筛选条件共同确定评估面板。第一个条件只保留日期落在某一折验证区间内的模型特征行，使每只 ETF 在每个日期只有一个值。下方的断言检验这一点，因为两个验证区间如果重叠，同一特征在同一日期就会悄然出现两个值。
#
# 第二个条件用于隔离留出期。判断哪些特征具有预测力时，不能使用留出期的信息。仅在决策日期上截断会留下漏洞。例如，边界前一周的决策日所对应的远期收益要到留出期内才实现。保留这行数据就会把留出期价格带入秩相关计算、多重检验调整和分级判定。因此，截断依据是标签对应的**收益期末日期**。从决策日出发，沿标签自身的交易日历往未来数满一个标签期限，即得该日期。

# %%
val_windows = {int(s["fold"]): (_as_date(s["val_start"]), _as_date(s["val_end"])) for s in splits}
IN_VALIDATION = pl.any_horizontal(
    [(pl.col(DATE_COL) >= start) & (pl.col(DATE_COL) <= end) for start, end in val_windows.values()]
)
if "fold" in model_based_artifact.columns:
    # 以折为键的旧产物会为每折重复记录同一日期，各副本由各自折的参数生成，单纯按日期过滤会留下多个数值。每行只保留在产生它的折的验证范围内，也就排除了追加的留出折。`04` 现在按重估日程每个日期、每个 ETF 只写一行。待测试数据仓库的中间产物由新版本重新生成后，可删除此分支。
    model_based = (
        model_based_artifact.filter(pl.col("fold").is_in(list(val_windows)))
        .filter(
            pl.col("fold").replace_strict({f: s for f, (s, _) in val_windows.items()}, default=None)
            <= pl.col(DATE_COL)
        )
        .filter(
            pl.col(DATE_COL)
            <= pl.col("fold").replace_strict(
                {f: e for f, (_, e) in val_windows.items()}, default=None
            )
        )
        .drop("fold")
    )
else:
    model_based = model_based_artifact.filter(IN_VALIDATION)
assert model_based.select(JOIN_COLS).is_duplicated().sum() == 0, (
    "validation windows overlap; a fitted feature would take two values on one date"
)

# %%
eval_panel = features.join(model_based, on=JOIN_COLS, how="left")
assert eval_panel.height == features.height, "the model-based join changed the panel's row count"
eval_panel = eval_panel.join(label_df, on=JOIN_COLS, how="inner")

last_signal_date = (
    label_df.select(DATE_COL)
    .unique()
    .sort(DATE_COL)
    .with_columns(pl.col(DATE_COL).shift(-LABEL_HORIZON).alias("_label_end"))
    .filter(pl.col("_label_end") < HOLDOUT_START)[DATE_COL]
    .max()
)
n_before_seal = eval_panel.height
eval_panel = eval_panel.filter(pl.col(DATE_COL) <= last_signal_date).filter(IN_VALIDATION)
assert eval_panel[DATE_COL].max() <= last_signal_date

# 若数量相同，`top_entities` 以证券代码打破平局，本地排序过去未这么做。相同报价期间的 ETF 行数相同，先前会由表的物理行序决定入选者。两个调用者将相同面板缩减到相同规模时，必须选出同一标的池，否则某处保留的标的在另一处连接时可能没有特征。
if MAX_SYMBOLS > 0:
    kept = top_entities(eval_panel, MAX_SYMBOLS)
    eval_panel = eval_panel.filter(pl.col("symbol").is_in(kept))

n_rows = eval_panel.height
n_symbols = eval_panel["symbol"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()

# 每日有报价的 ETF 数量要足够，截面秩相关才有意义。下限随实际载入的标的范围调整，以免精简运行把全部特征都排除。
MIN_CROSS_SECTION = min(MIN_CROSS_SECTION_TARGET, n_symbols)

# 显示文字：按标签实现日期截断后再限定到验证区间：`{n_before_seal:,}` → `{n_rows:,}` 行。
# 在 `{HOLDOUT_START}` 前完全实现远期收益的最后一个决策日为 `{last_signal_date}`。
# 评估面板：`{n_symbols}` 只 ETF、`{n_dates:,}` 个日期，自 `{eval_panel[DATE_COL].min()}` 至 `{eval_panel[DATE_COL].max()}`；`{len(all_feature_cols)}` 个候选特征。
# 只有至少 `{MIN_CROSS_SECTION}` 只 ETF 同时具有该特征与标签，当日才会进入序列。
print(
    f"Cut on the date the label finishes, then narrowed to the validation ranges: "
    f"{n_before_seal:,} -> {n_rows:,} rows.\n"
    f"The last date whose forward return finishes before {HOLDOUT_START} is "
    f"{last_signal_date}.\n"
    f"Evaluation panel: {n_symbols} ETFs over {n_dates:,} dates, "
    f"{eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}, "
    f"{len(all_feature_cols)} candidate features.\n"
    f"A date enters the series once {MIN_CROSS_SECTION} ETFs carry both the feature and the label."
)

# %% [markdown]
# <a id="b-is-the-artifact-sound-and-is-each-column-usable"></a>
#
# ## B. 检查产物是否完好、各列能否用于筛查
#
# 这是两个不同问题，分别读取不同的行。
#
# 第一个检查 `03` 与 `04` 写出的产物本身：有没有无论如何筛查都不可用的值，例如无穷大、负价格，或大到只可能因价格复权失误产生的月收益？后续模型会读取各折训练范围，最早可到面板起点，所以验证范围以外的坏值仍会进入训练。此处检查封存边界之前的完整历史，且读取模型特征产物写出时的版本，不限于上面验证筛选后的行。与本篇其余步骤一样，仍在留出边界前结束。输入有缺陷会让后续分析失去意义，检查失败会抛出异常。

# %%
sealed_features = features.filter(pl.col(DATE_COL) <= last_signal_date)
sealed_model_based = model_based_artifact.filter(pl.col(DATE_COL) <= last_signal_date)
sealed_labels = label_df.filter(pl.col(DATE_COL) <= last_signal_date)

validate_modeling_inputs(
    features_df=sealed_features,
    label_df=sealed_labels,
    feature_cols=financial_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="symbol",
    max_abs_return=1.0,  # 21 日 ETF 收益若高于此阈值，视为价格复权错误
    fail_on_critical=True,
)
validate_modeling_inputs(
    features_df=sealed_model_based,
    label_df=sealed_labels,
    feature_cols=model_based_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="symbol",
    max_abs_return=1.0,
    fail_on_critical=True,
)

# %% [markdown]
# 第二个问题针对各个列。先把一类数据分开：收益率曲线水平、滤波后的参考序列及状态概率等，描述整个市场，同一天每只 ETF 的值都相同，无法据此给基金排序，截面秩相关也没有定义。下文的筛查不能据此判断它们的价值，所以单独列出。

# %%
cs_std_df = eval_panel.group_by(DATE_COL).agg([pl.col(f).std().alias(f) for f in all_feature_cols])
date_level_features = {
    feat
    for feat in all_feature_cols
    if (mean_std := cs_std_df[feat].drop_nulls().mean()) is not None and mean_std < 1e-10
}
cross_sectional_features = [f for f in all_feature_cols if f not in date_level_features]
# 显示文字：有 `{len(date_level_features)}` 列在每个日期对整个截面取相同数值：
#   `{', '.join(sorted(date_level_features))}`
# 另有 `{len(cross_sectional_features)}` 列随 ETF 而变，进入后续筛查。
print(
    f"{len(date_level_features)} columns take one value across the whole cross-section on "
    f"each date:\n  {', '.join(sorted(date_level_features))}\n"
    f"{len(cross_sectional_features)} columns vary across ETFs and go on to the screen."
)

# %% [markdown]
# 对其余列，先判断在上述面板上是否具备筛查条件：
#
# - **覆盖率**为特征非空的行数占比。如果不足面板的 `MIN_COVERAGE`，实际参与排序的是比策略将交易的标的范围更小且不同的截面。
# - **停滞率**为特征与该 ETF 前一个日期的值相同的行数占比。高于 `MAX_STALENESS` 时更新太少，计算每日秩相关主要是在反复读取同一份排序。
#
# 任一项不合格就记为 STOP，不再参与后续筛选。市场级特征也计算这两项并写入台账，但不以此作决定：不能给各 ETF 排名的变量，即使更新频繁也不会因此适用于截面排名。

# %%
coverage = {}
staleness = {}

for feat in all_feature_cols:
    col = eval_panel[feat]
    coverage[feat] = col.drop_nulls().len() / n_rows

    unchanged = (
        eval_panel.sort(JOIN_COLS)
        .select((pl.col(feat) == pl.col(feat).shift(1).over("symbol")).alias("same"))["same"]
        .sum()
    )
    staleness[feat] = float(unchanged) / max(n_rows - n_symbols, 1)

correctness = {
    feat: coverage[feat] >= MIN_COVERAGE and staleness[feat] <= MAX_STALENESS
    for feat in all_feature_cols
}
failed = [f for f in cross_sectional_features if not correctness[f]]
n_gate_pass = len(cross_sectional_features) - len(failed)
# 显示文字：覆盖与停滞检查：`{len(cross_sectional_features)}` 个截面特征中有 `{n_gate_pass}` 个通过，另有 `{len(failed)}` 个记为 STOP
print(
    f"Coverage and staleness: {n_gate_pass} of {len(cross_sectional_features)} "
    f"cross-sectional columns pass, {len(failed)} recorded STOP"
)

if failed:
    display(
        pl.DataFrame(
            {
                "feature": failed,
                "family": [families[f] for f in failed],
                "coverage": [round(coverage[f], 3) for f in failed],
                "staleness": [round(staleness[f], 3) for f in failed],
            }
        )
    )

# %% [markdown]
# <a id="how-much-independent-evidence-the-panel-really-holds"></a>
#
# ### 面板实际包含多少独立证据
#
# 面板每只 ETF 每日一行，但两个维度的每行都不能当成一个独立观测。
#
# 横跨 ETF 看，检验所用的观测也不是一行。第 C 节把同一天整个截面汇成一个 IC，再在这条每日序列上计算平均与标准误。此外，基金走势彼此相关，即使尚未用指标汇总，同一天的四十行也远非四十个独立观测。
#
# 横跨日期看，观测也有重叠。按日读取的 $h$ 个交易日远期收益，与相邻观测共享其中 $h-1$ 个交易日，相邻日期实际在给几乎同一段价格评分。将日期数除以预测期限，可粗算互不重叠的区块数：
#
# $$N_{\text{eff}} \approx \frac{N_{\text{dates}}}{h}$$
#
# 所以证据规模约为数十个独立区块，并非数万行。在解读 p 值前应先明确这一点。此处只是解释上方行数不代表独立样本量；真正的重叠修正由下一节的标准误调整完成。

# %%
n_eff_dates = n_dates // LABEL_HORIZON
# 显示文字：面板记录：`{n_rows:,}` 行（`{n_dates:,}` 个日期 × `{n_symbols}` 只 ETF）
# 每日一个信息系数，共 `{n_dates:,}` 个
# 大致独立的区块：约 `{n_eff_dates:,}` 个（`{n_dates:,}` 个日期，标签期限 `{LABEL_HORIZON}` 个交易日），数量缩小约 `{n_dates / n_eff_dates:.0f}` 倍。
print(
    f"Panel rows: {n_rows:,} ({n_dates:,} dates x {n_symbols} ETFs)\n"
    f"Information coefficients, one per date: {n_dates:,}\n"
    f"Roughly independent blocks among them: ~{n_eff_dates:,} "
    f"(the {n_dates:,} dates over a {LABEL_HORIZON}-session label), "
    f"a factor of {n_dates / n_eff_dates:.0f} fewer."
)

# %% [markdown]
# <a id="c-does-the-feature-rank-the-cross-section-the-way-the-return-does"></a>
#
# ## C. 特征对截面的排序是否与未来收益一致？
#
# 每个日期，将当日有报价的 ETF 分别按特征及其随后实现的收益排序，求两种排序的相关，即每日一个信息系数。之所以取排名，是因为排序策略实际使用的是相对次序，也可避免单个异常收益支配相关系数。
#
# 对每日序列取平均，可衡量特征与标签的关联。但检验该均值是否异于零，不能直接套用教科书里的独立样本 t 检验，因为相邻日期使用重叠收益窗口，序列天然相关。Newey–West 估计器以给定带宽（允许相依的相邻日期跨度）修正标准误，通常使其变大。长度 $h$ 个交易日的窗口重叠 $h-1$ 日，这里令带宽等于标签期限，足以覆盖重叠。直接由标签推导带宽，可防标签变化后修正参数却仍是旧值。

# %%
evaluable_features = [f for f in all_feature_cols if correctness[f]]

# %% [markdown]
# 只需遍历一次日期，即可在每日截面上计算各特征的秩相关。只有足够多的 ETF 在同日具有特征及标签，才将该日计入对应序列。这样避免了覆盖稀疏的列仅凭少数配对得到的相关，与在整个标的池中测得的相关享有同一权重。

# %%
cs_features = [f for f in evaluable_features if f not in date_level_features]
eval_sub = eval_panel.select([DATE_COL, *cs_features, label_col]).drop_nulls(subset=[label_col])

dates_list = eval_sub[DATE_COL].unique().sort().to_list()
n_total = len(dates_list)
ic_series_data = {feat: [] for feat in cs_features}

for i, dt in enumerate(dates_list):
    cross_section = eval_sub.filter(pl.col(DATE_COL) == dt)
    label_arr = cross_section[label_col].to_numpy()
    label_valid = ~np.isnan(label_arr)

    for feat in cs_features:
        feat_arr = cross_section[feat].to_numpy()
        valid_mask = label_valid & ~np.isnan(feat_arr)
        if int(valid_mask.sum()) >= MIN_CROSS_SECTION:
            ic_val, _ = spearmanr(feat_arr[valid_mask], label_arr[valid_mask])
            if not np.isnan(ic_val):
                ic_series_data[feat].append((dt, float(ic_val), int(valid_mask.sum())))

    if (i + 1) % 1000 == 0:
        # 显示文字：`{i + 1}`/`{n_total}` 个日期
        print(f"  {i + 1}/{n_total} dates")

# 显示文字：`{n_total}`/`{n_total}` 个日期
print(f"  {n_total}/{n_total} dates")

# %% [markdown]
# 计算标准误前先按日期排序。估计器按输入次序取值；若顺序错误，就会计算本不相邻的日期之间的依赖。

# %%
MIN_IC_DATES = 20  # 汇总特征序列所需的最少日期数

ic_results = {}
ic_timeseries = {}
for feat in cs_features:
    data = ic_series_data[feat]
    if len(data) < MIN_IC_DATES:
        continue
    dates_f, ics_f, nobs_f = zip(*data, strict=False)
    ic_df = pl.DataFrame({DATE_COL: list(dates_f), "ic": list(ics_f), "n_obs": list(nobs_f)}).sort(
        DATE_COL
    )
    ic_results[feat] = compute_ic_hac_stats(ic_df, ic_col="ic", maxlags=HAC_MAXLAGS)
    ic_timeseries[feat] = ic_df

# 显示文字：全部 `{len(all_feature_cols)}` 个候选中为 `{len(ic_results)}` 个计算出 IC 序列。其余有 `{len(date_level_features)}` 个没有截面变化，`{len(failed)}` 个未通过覆盖或停滞门槛，`{len(cs_features) - len(ic_results)}` 个可用日期少于 `{MIN_IC_DATES}` 个。
print(
    f"An IC series was computed for {len(ic_results)} of the {len(all_feature_cols)} candidates. "
    f"Of the rest, {len(date_level_features)} carry no cross-sectional variation, "
    f"{len(failed)} failed the coverage or staleness gate, and "
    f"{len(cs_features) - len(ic_results)} had fewer than {MIN_IC_DATES} usable dates."
)

# %% [markdown]
# <a id="d-does-it-hold-across-the-walk-forward-windows-or-in-one-of-them"></a>
#
# ## D. 关联在各个前滚窗口都成立，还是只在其中一段成立？
#
# 八年平均值可能来自平常的八年，也可能来自格外显著的一年，对未来的启示很不一样。因此按各折自身的验证窗口切割序列，沿用本流程一致的折编号，计算每折的平均 IC、折间中位数和离散度、最差的一折，以及有多少历史区段的方向一致。
#
# 方向一致性以特征**自身整体**的符号为参照。在每个窗口都为负的特征与一直为正的特征同样稳定，排序策略只需反向读取即可。如果只统计正值折数，最可靠的反向预测特征反而会得到零分。

# %%
MIN_FOLD_DATES = 5  # 报告一折平均 IC 所需的最少日期数


def per_fold_mean_ics(feat: str) -> list[float]:
    # 中文说明
    # 按本筛查规则，求每折验证窗口内的平均 IC。
    """Mean IC inside each fold's validation window, under the screen's own rule."""
    ts = ic_timeseries[feat]
    out = []
    for start, end in val_windows.values():
        window = ts.filter((pl.col(DATE_COL) >= start) & (pl.col(DATE_COL) <= end))
        if len(window) >= MIN_FOLD_DATES:
            out.append(float(window["ic"].mean()))
    return out


fold_stats = {}
for feat in ic_results:
    fold_ics = per_fold_mean_ics(feat)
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
# 显示文字：为 `{len(fold_stats)}` 个特征计算了分折统计，其中 `{n_consistent}` 个在至少 `{MIN_SIGN_CONSISTENCY:.0%}` 的折中保持了自身整体符号。
print(
    f"Fold statistics for {len(fold_stats)} features. {n_consistent} of them keep their own "
    f"overall sign in at least {MIN_SIGN_CONSISTENCY:.0%} of the folds."
)

# %% [markdown]
# <a id="e-what-the-search-costs"></a>
#
# ## E. 搜索的统计代价
#
# 上面针对同一标签、用同一水平检验多个特征，部分结果仅因偶然而过线：在百分之五水平下，平均每二十项零效应检验就会有一项偶然通过。数量取决于总检验数，解读 p 值必须知道搜索规模。**被搜索的集合包括所有通过数据质量门槛并产生 IC 序列的特征**，下方会把其数量与结果并列打印。
#
# Benjamini–Hochberg 程序对多重检验作出调整，控制的是*平均*假发现比例。若许多相似的搜索都使用本程序，所有晋级项中为假的比例平均不超过设定水平。这适用于选择一组特征的情形，保证却弱于直觉：它无法断定本次具体晋级集的假发现率，实际可以高于该水平，也可能为零。
#
# 下方有三个计数，差距对应两项代价。朴素显著性忽略标签重叠；考虑滞后的计数反映重叠的代价；再考虑检验次数，得到控制假发现后的计数。

# %%
feature_names = list(ic_results.keys())
p_values = [ic_results[f]["p_value"] for f in feature_names]

fdr_result = benjamini_hochberg_fdr(p_values, alpha=FDR_ALPHA, return_details=True)

eval_summary = pl.DataFrame(
    {
        "feature": feature_names,
        "source": [source_of[f] for f in feature_names],
        "ic_mean": [ic_results[f]["mean_ic"] for f in feature_names],
        "hac_se": [ic_results[f]["hac_se"] for f in feature_names],
        "hac_t": [ic_results[f]["t_stat"] for f in feature_names],
        "hac_p": p_values,
        "fdr_p": [float(p) for p in fdr_result["adjusted_p_values"]],
        "fdr_sig": [bool(r) for r in fdr_result["rejected"]],
        "naive_t": [ic_results[f]["naive_t_stat"] for f in feature_names],
    }
).sort(pl.col("ic_mean").cast(pl.Float64, strict=False).abs(), descending=True)

n_significant_naive = sum(1 for f in feature_names if abs(ic_results[f]["naive_t_stat"]) > NAIVE_T)
n_significant_hac = sum(1 for f in feature_names if abs(ic_results[f]["t_stat"]) > NAIVE_T)
n_significant_fdr = int(fdr_result["n_rejected"])


def survivor_share(remaining: int, started: int) -> str:
    # 中文说明
    # 计算校正后还保留多少朴素显著结果，或说明一个也没有。
    """How much of the naive count a correction leaves, or that it leaves none."""
    if remaining == 0:
        return "nothing left"
    return f"{remaining / started:.0%} of the naive count"


# 显示文字：搜索范围：`{len(feature_names)}` 项特征，各自针对 `{label_col}` 检验一次。
#   将各日视为独立时，|t| > `{NAIVE_T}`：`{n_significant_naive}`
#   修正重叠标准误后，|t| > `{NAIVE_T}`：`{n_significant_hac}`（`{survivor_share(n_significant_hac, n_significant_naive)}`）
#   Benjamini–Hochberg 校正，q < `{FDR_ALPHA}`：`{n_significant_fdr}`（`{survivor_share(n_significant_fdr, n_significant_naive)}`）
print(
    f"Searched set: {len(feature_names)} features, each tested once against {label_col}.\n"
    f"  |t| > {NAIVE_T} treating dates as independent: {n_significant_naive}\n"
    f"  |t| > {NAIVE_T} with the overlap-aware standard error: {n_significant_hac} "
    f"({survivor_share(n_significant_hac, n_significant_naive)})\n"
    f"  Benjamini-Hochberg at q < {FDR_ALPHA}: {n_significant_fdr} "
    f"({survivor_share(n_significant_fdr, n_significant_naive)})"
)

# %% [markdown]
# <a id="the-series-behind-the-average"></a>
#
# ### 平均值背后的序列
#
# 此前每项统计都以一个数概括一条序列，但平均会抹去两种重要现象：关联可能只出现在某次事件附近，也可能中途换向。因此在进一步汇总前，为平均关联幅度最大的三个特征绘制时间序列。粗线是六个月移动均值，一对点线标出考虑重叠后的全样本均值区间。区间相对此坐标轴很窄：日度序列的摆动比均值位置的不确定性大一个数量级。

# %%
LEADING_FOR_SERIES = 3
ROLLING_DAYS = 126
series_features = eval_summary.head(LEADING_FOR_SERIES)["feature"].to_list()

fig = make_subplots(
    rows=len(series_features), cols=1, shared_xaxes=True, subplot_titles=series_features
)
for row, feat in enumerate(series_features, start=1):
    series = ic_timeseries[feat]
    bands = compute_ic_uncertainty(series, horizon=LABEL_HORIZON, ic_col="ic")
    dates = series[DATE_COL].to_list()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=series["ic"].to_list(),
            mode="lines",
            line=dict(color=GRAY_FILLS["muted"], width=0.6),
            showlegend=False,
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
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    for value, dash in (
        (bands["mean_ic"], "solid"),
        (bands["ci_hac_lower"], "dot"),
        (bands["ci_hac_upper"], "dot"),
    ):
        fig.add_hline(y=value, line=dict(color=COLORS["amber"], width=1, dash=dash), row=row, col=1)
    fig.add_hline(y=0, line=dict(color=GRAY_FILLS["border"], width=0.8), row=row, col=1)
# 显示文字：每日 IC 的波动远大于其平均值
fig.update_layout(
    template="ml4t",
    height=200 * len(series_features) + 80,
    width=900,
    title_text="The daily IC swings far wider than the mean it averages to",
)
# 显示文字：秩 IC
fig.update_yaxes(title_text="Rank IC")
# 显示文字：自上而下每个面板对应一项领先特征。浅色每日秩 IC 在约 -0.75 至 +0.75 间剧烈波动，深色滚动均值约在 -0.1 至 +0.35 之间。虚线标出全样本均值，各面板的滚动线都曾反复穿越它。
style.show_plotly_with_alt(
    fig,
    "One stacked panel per leading feature, each showing the daily rank IC as a pale noisy "
    "series swinging between about -0.75 and +0.75 and a dark rolling mean that stays within "
    "roughly -0.1 to +0.35. Dashed reference lines mark the full-sample mean, which every "
    "panel's rolling line crosses repeatedly.",
)

# %% [markdown]
# <a id="every-feature-ranked-by-how-strongly-it-ranks"></a>
#
# ### 按截面排序能力为各特征排名
#
# 显示平均关联幅度最大的特征，并在每条旁标注修正重叠后的 t 统计量，便于同时看效应大小及证据力度。蓝色表示通过假发现控制，灰色表示其余；本节各图均使用这一颜色约定。

# %%
top_n = min(25, len(eval_summary))
top = eval_summary.head(top_n).sort("ic_mean")

SURVIVES, DOES_NOT = COLORS["blue"], GRAY_FILLS["muted"]

fig = go.Figure(
    go.Bar(
        x=top["ic_mean"].to_list(),
        y=top["feature"].to_list(),
        orientation="h",
        marker_color=[SURVIVES if s else DOES_NOT for s in top["fdr_sig"].to_list()],
        text=[f"t={value:.1f}" for value in top["hac_t"].to_list()],
        textposition="outside",
        showlegend=False,
    )
)
fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
# 在最长条的末端外留出位置，显示 t 统计量标签。
ic_span = max(abs(value) for value in top["ic_mean"].to_list()) * 1.35
# 显示文字：波动率较高的基金未来收益排名较高，近期表现较强的则较低
# 显示文字：平均截面秩 IC，附修正重叠后的 t 统计量
fig.update_layout(
    template="ml4t",
    height=620,
    width=900,
    title_text="Volatility ranks the cross-section upward and recent strength downward",
    xaxis_title="Mean cross-sectional rank IC, with the overlap-aware t-statistic",
    xaxis_range=[-ic_span, ic_span],
    yaxis_title="Feature",
    margin=dict(l=170),
)
# 显示文字：各特征的平均截面秩 IC 由水平条按序展示，每条标注修正重叠的 t 统计量。波动率及距低点距离类特征为正，最高约 +0.08，t 约为 2.4 至 3.3；动量、振荡及回撤特征为负，最低约 -0.09，t 在 -1.1 至 -2.8 间。
style.show_plotly_with_alt(
    fig,
    "Horizontal bars of mean cross-sectional rank IC per feature, sorted, with each bar "
    "annotated by its overlap-aware t-statistic. The volatility and distance-from-low features "
    "run positive to about +0.08 with t near 2.4 to 3.3, and the momentum, oscillator and "
    "drawdown features run negative to about -0.09 with t between -1.1 and -2.8.",
)

# %% [markdown]
# <a id="the-same-association-fold-by-fold"></a>
#
# ### 在各折分别检查同一关联
#
# 每行一个特征，每个点表示该特征在一个折的验证窗口内的平均 IC。琥珀色菱形为折间中位数。如果所有点都落在零的同一侧，表示各时期方向一致；若横跨零线，整体平均值便不足以说明该特征在不同时期均有相同行为。

# %%
FOLDS_SHOWN = 12
fold_features = [f for f in eval_summary["feature"].to_list() if f in fold_stats][:FOLDS_SHOWN]
fig = go.Figure()
for feat in fold_features:
    per_fold = per_fold_mean_ics(feat)
    first = feat == fold_features[0]
    fig.add_trace(
        go.Scatter(
            x=per_fold,
            y=[feat] * len(per_fold),
            mode="markers",
            marker=dict(color=GRAY_FILLS["muted"], size=7),
            name="one fold",
            legendgroup="fold",
            showlegend=first,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[fold_stats[feat]["median_fold_ic"]],
            y=[feat],
            mode="markers",
            marker=dict(color=COLORS["amber"], size=11, symbol="diamond"),
            name="median fold",
            legendgroup="median",
            showlegend=first,
        )
    )
fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
# 显示文字：每个领先特征都至少在一个折中改变过符号
# 显示文字：折内验证区间的平均秩 IC
fig.update_layout(
    template="ml4t",
    height=520,
    width=900,
    title_text="Every leading feature changes sign in at least one fold",
    xaxis_title="Mean rank IC within the fold's validation range",
    yaxis_title="Feature",
    legend=dict(orientation="h", y=-0.12),
    margin=dict(l=170),
)
# 显示文字：每行对应一个领先特征，灰点表示每折的平均秩 IC，琥珀色菱形表示分折结果的中位数。所有行的零线两边均有点，因此各特征都在至少一折改变过符号。单项特征的折间离散比特征之间的差距还大。
style.show_plotly_with_alt(
    fig,
    "One row per leading feature, with a grey dot for each fold's mean rank IC and an amber "
    "diamond at the median fold. Every row has dots on both sides of the zero line, so each "
    "feature changes sign in at least one fold, and the spread within a feature is wider than "
    "the gap between features.",
)

# %% [markdown]
# <a id="what-the-overlap-correction-costs"></a>
#
# ### 重叠修正削弱了多少证据
#
# 对同一 t 统计量分别按各日期独立、按相邻标签存在重叠计算。点若落在虚线对角线上，表示重叠修正未改变结果。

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
# 显示文字：标签重叠使每项 t 统计量在校正后都更接近零
# 显示文字：朴素 t 统计量
# 显示文字：HAC 修正的 t 统计量
fig.update_layout(
    template="ml4t",
    height=480,
    width=760,
    title_text="Overlapping labels pull every t-statistic toward zero",
    xaxis_title="Naive t",
    yaxis_title="HAC t",
)
# 显示文字：散点图对照各特征的 HAC t 统计量与朴素 t 统计量，以对角虚线标明相等。所有点都在对角线与水平零线之间。朴素值约从 -10 到 +11，HAC 值约在 -3 至 +3.5 间，说明重叠修正把各项 t 统计量都拉近了零。
style.show_plotly_with_alt(
    fig,
    "A scatter of each feature's HAC t-statistic against its naive one, with a dashed diagonal "
    "marking equality. Every point sits between the diagonal and the horizontal zero line - "
    "naive values spread from about -10 to +11 while the HAC values stay inside roughly -3 to "
    "+3.5 - so correcting for overlap shrinks every t-statistic toward zero.",
)

# %% [markdown]
# 所有点都位于对角线的内侧，原值离零最远的那些缩减最多：按每日独立观测算出的 t 值若为十，考虑重叠后约只相当于三。随后还要为同时进行多项检验调整，最后的假发现控制计数由此而来。

# %% [markdown]
# <a id="f-is-the-relationship-shaped-like-something-a-model-can-use"></a>
#
# ## F. 这种关系的形状能否被模型利用？
#
# 秩相关表明排序含有信息，却没有说明信息是否均匀分布在整个排序上。这会影响模型利用信息的方式。因此，我们在每个日期按特征给 ETF 排序，等分为五组，再计算各组收益的平均值：先在同一日期内取平均，再跨日期取平均。这样每个日期的权重相同，交易活跃的年份不会压过清淡的年份。
#
# 分组须在**每个日期内部**进行。如果把整个面板合起来只划分一次，2016 年的观测就会跟 2023 年的观测一起排序。特征随时间推移产生的漂移会决定每一行归入哪一组，这时分组图回答的问题就与旁边列出的秩相关不同了。
#
# 每组同时绘出均值和中位数。均值对应持有该组 ETF 的组合能获得的收益；中位数描述组内一只典型 ETF 的表现。二者相距很远时，说明只有少数几次大幅波动支撑着该组的平均收益。

# %% [markdown]
# 面板先展示通过错误发现率控制的特征，再展示其余特征中关联最强者。这样即便很少有特征通过，诊断图仍有内容可看。

# %%
fdr_shape = eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list()
ranked_shape = eval_summary["feature"].to_list()
top_features_for_shape = (fdr_shape + [f for f in ranked_shape if f not in fdr_shape])[:6]

QUANTILE_LABELS = [f"Q{i + 1}" for i in range(N_QUANTILES)]
MIN_SHAPE_DATES = 20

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
    if profile is None or profile.periods_used < MIN_SHAPE_DATES:
        continue
    quantile_spreads[feat] = {
        "q_means": profile.means,
        "q_medians": profile.medians,
        "spread": profile.spread,
    }
    # 台账的单调性列给出分组序号与组内平均收益之间的秩相关：收益从头到尾上升为 +1，从头到尾下降为 -1，中途转向则接近零。
    monotonicity_scores[feat] = profile.monotonicity

# 显示文字：已为 `{len(quantile_spreads)}` 个特征算出各分组的收益概况。
print(f"Bucket profiles built for {len(quantile_spreads)} features.")

# %%
if quantile_spreads:
    n_show = min(6, len(quantile_spreads))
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
    # 所有面板使用同一纵轴范围，以便比较高度。该范围包含零，其余边界根据实际数值确定。
    profile_values = [
        value
        for feat in feats_to_show
        for key in ("q_means", "q_medians")
        for value in quantile_spreads[feat][key]
    ]
    lo, hi = min(0.0, min(profile_values)), max(0.0, max(profile_values))
    pad = 0.15 * (hi - lo)
    fig.update_yaxes(range=[lo - pad, hi + pad])
    # 显示文字：每个面板中，排名最低的一组收益也最低
    fig.update_layout(
        template="ml4t",
        height=260 * n_rows_fig + 60,
        width=900,
        title_text="The lowest-returning bucket is the bottom-ranked one in every panel",
        legend=dict(orientation="h", y=-0.08),
    )
    # 显示文字：平均远期收益
    fig.update_yaxes(title_text="Mean forward return", col=1)
    # 显示文字：每个小图对应一个领先特征，五根柱表示从 Q1 到 Q5 五个分位组的平均远期收益，琥珀色菱形表示中位数。在所有面板中，Q1 的柱子都最低，高度约为其他柱子的四分之一，而 Q2 至 Q5 彼此接近。因此，信号能区分垫底的那一组，却无法为整个横截面排出高低。
    style.show_plotly_with_alt(
        fig,
        "A grid of panels, one per leading feature, each with five bars for quintiles Q1 to Q5 of "
        "mean forward return and an amber diamond for the median. In every panel Q1 is the lowest "
        "bar at roughly a quarter of the others, while Q2 through Q5 sit close together, so the "
        "signal separates the bottom bucket rather than ordering the whole cross-section.",
    )

# %% [markdown]
# 如果从一端到另一端持续上升或下降，单个线性系数就足以表达这种形状，`06_linear` 中的岭回归和弹性网拟合也只能表达这样的走势。如果面板一端出现转折，信息仍在，但单个系数会在拟合时将这个转折平均掉；`07_gbm` 中的树集成可以在转折处划分样本。如果中位数标记离柱顶很远，该组的平均值主要来自少数几次大幅波动，组内处于中间位置的 ETF 并没有这样的表现。

# %% [markdown]
# <a id="g-which-of-these-are-the-same-evidence-twice"></a>
#
# ## G. 哪些特征重复提供了同一份证据？
#
# 上述步骤都不能防止两个特征衡量同一件事。63 个交易日和 126 个交易日的波动率，是用快慢两种尺度做同一项测量；振荡指标与价格相对其自身移动平均线的比值，是对同一段近期价格路径的两种整理方式。把它们分别计数，容易把一个特征族成员众多误认为它们相互独立地印证了同一结论。
#
# 因此，我们从面板中抽取部分日期，计算每对入选特征的秩相关，再对超过 `REDUNDANCY_CUT` 的特征对计数并排序。抽样可以降低计算成本；如此强的相关性不取决于小数点最后一位。

# %%
sample_step = max(1, n_dates // 200)
sample_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]
corr_matrix = (
    eval_panel.filter(pl.col(DATE_COL).is_in(sample_dates))
    .select(evaluable_features)
    .to_pandas()
    .corr(method="spearman")
)

high_corr_pairs = []
cols = corr_matrix.columns
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        if abs(corr_matrix.iloc[i, j]) > REDUNDANCY_CUT:
            high_corr_pairs.append((cols[i], cols[j], float(corr_matrix.iloc[i, j])))

# 显示文字：每隔 `{sample_step}` 个日期抽样一次，`{len(evaluable_features) * (len(evaluable_features) - 1) // 2:,}` 对特征中有 `{len(high_corr_pairs)}` 对的相关程度超过 |rho| = `{REDUNDANCY_CUT}`。
print(
    f"{len(high_corr_pairs)} of the "
    f"{len(evaluable_features) * (len(evaluable_features) - 1) // 2:,} feature pairs agree "
    f"above |rho| = {REDUNDANCY_CUT}, sampled every {sample_step} dates."
)

# %% [markdown]
# <a id="where-the-association-sits-by-family"></a>
#
# ### 各特征族的关联强度与方向
#
# 台账将特征划分为读者在分析时自然会采用的类别，我们按这些类别汇总关联：一族之内平均关联有多强，各特征是否指向同一方向，还是在族内相互抵消。如果各特征在方向上互不一致，这个族名所涵盖的就是几个不同的信号，不能说整个族携带同一个信号。

# %%
fdr_sig_set = set(eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list())

family_summary = (
    pl.DataFrame(
        {
            "family": [families[f] for f in ic_results],
            "ic": [ic_results[f]["mean_ic"] for f in ic_results],
            "fdr_sig": [f in fdr_sig_set for f in ic_results],
        }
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

fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=family_summary["avg_abs_ic"].to_list()[::-1],
        y=family_summary["family"].to_list()[::-1],
        orientation="h",
        marker_color=GRAY_FILLS["muted"],
        name="average |IC| in the family",
    )
)
fig.add_trace(
    go.Scatter(
        x=family_summary["avg_ic"].to_list()[::-1],
        y=family_summary["family"].to_list()[::-1],
        mode="markers",
        marker=dict(color=COLORS["amber"], size=11, symbol="diamond"),
        name="average IC, signs kept",
    )
)
fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
# 显示文字：只有部分特征族方向一致，其余特征族在内部相互抵消
# 显示文字：同一特征族各成员的横截面秩 IC 均值
# 显示文字：特征族
fig.update_layout(
    template="ml4t",
    height=460,
    width=900,
    title_text="Only some families point one way; the rest cancel out inside themselves",
    xaxis_title="Mean cross-sectional rank IC across the family's features",
    yaxis_title="Feature family",
    legend=dict(orientation="h", y=-0.18),
    margin=dict(l=200),
)
# 显示文字：横向条形表示各特征族内秩 IC 的绝对值均值，琥珀色菱形表示保留正负号的 IC 均值。条件波动率族与波动率族的符号各自一致，菱形靠近条形末端；振荡指标族与风险调整动量族的方向同样一致，但指向另一侧，菱形向左偏离零点的距离与条形长度相当。只有区间与回撤族、横截面位置族的菱形靠近零点，而对应的条形长得多，这就是族内正负抵消的样子。
style.show_plotly_with_alt(
    fig,
    "Horizontal bars of the average absolute rank IC within each feature family, with an amber "
    "diamond for the average signed IC. Conditional volatility and volatility keep their "
    "sign, their diamonds sitting near the end of their bars, and the oscillator and "
    "risk-adjusted-momentum families point as consistently the other way, their diamonds "
    "as far to the left as their bars are long. Only range-and-drawdown and cross-sectional "
    "position have a diamond near zero against a much longer bar, which is what cancelling "
    "inside a family looks like.",
)

# %% [markdown]
# <a id="the-pairs-that-are-one-measurement"></a>
#
# ### 两个特征其实是同一项测量
#
# 这么多特征的完整相关矩阵会使刻度标签难以辨认，大部分图面也都用不上。读者真正想问的问题更具体：哪些特征对相当于把同一项测量记录了两次？因此，这里直接按相关程度列出最强的特征对。

# %%
TOP_PAIRS = 15
ranked_pairs = sorted(high_corr_pairs, key=lambda item: -abs(item[2]))[:TOP_PAIRS]
if ranked_pairs:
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
    # 显示文字：相关性最强的几对特征几乎重复
    # 显示文字：成对 Spearman 相关系数
    # 显示文字：特征对
    fig.update_layout(
        template="ml4t",
        height=520,
        width=900,
        title_text="The strongest pairs are near-duplicates, not merely related",
        xaxis_title="Pairwise Spearman correlation",
        xaxis_range=[-1, 1],
        yaxis_title="Feature pair",
        margin=dict(l=300),
    )
    # 显示文字：横条表示相关性最高的各对特征之间的 Spearman 相关系数，横轴范围为 -1 至 1。所有条形都为正且靠近右侧边缘，大致均超过 0.9，可见相关性最强的几对特征近乎重复。
    style.show_plotly_with_alt(
        fig,
        "Horizontal bars of pairwise Spearman correlation for the most correlated feature pairs, on "
        "an axis spanning -1 to 1. Every bar is positive and close to the right edge, above about "
        "0.9, so the strongest pairs are near-duplicates rather than merely related.",
    )

# %% [markdown]
# 排名靠前的特征对，有的是用两种窗口长度进行同一项测量，有的是对同一段近期价格路径的两种表达，还有的是两只跟踪重叠市场的 ETF 各自经过滤波的序列。后续步骤不必从每对特征中删去一个。`06_linear` 中的岭回归和弹性网惩罚会共同收缩这两个相关特征的回归系数，避免其中一个特征独自承担两者的效应；`07_gbm` 中的树集成则用分裂时恰好可用的那个特征划分样本。特征对的数量会影响对本节结果的解读：一个特征族有八个成员超过阈值，并不等于有八份独立证据。

# %% [markdown]
# <a id="h-the-decision-each-feature-gets"></a>
#
# ## H. 给每个特征作出决定
#
# | 决定 | 条件 | 分支 |
# |----------|------|-----|
# | **PROCEED（继续）** | 在 `FDR_ALPHA` 水平通过 Benjamini-Hochberg 检验 | 确认 |
# | **PROCEED（继续）** | 至少在 `MIN_SIGN_CONSISTENCY` 的折中保持自身方向，且平均 IC 的绝对值至少为 `IC_THRESHOLD` | 探索 |
# | **STOP（停止）** | 未通过覆盖率或陈旧性筛查 | - |
# | **REVISE（修订）** | 其他所有情况 | - |
#
# 两条晋级规则是**或**的关系，不要求**同时满足**，因此晋级集合可能大于通过错误发现率控制的集合。台账的 `note` 列记录了每个特征因哪条规则而晋级。只看总数而不查看该列，会把探索分支的晋级结果算在确认分支头上。
#
# 之所以设立第二个分支，是因为在这么大范围的搜索中，控制错误发现率后可能一个特征也留不下来；如果筛查给出一张空清单，读者仍然不知道该优先研究哪些特征。按第 7.4 节的定义，它是一道探索性过滤条件，并非统计检验：`IC_THRESHOLD` 明确给出了我们认为什么样的最小关联值得带入月度再平衡，这个判断不是根据数据推导的。通过它晋级的特征仍未获得验证。
#
# 在整个横截面上只取一个值的列记为 REVISE。这些列无法计算横截面 IC，这里也就没有据以评判它们的依据。模型笔记本用于训练的特征矩阵仍然保留这些列。

# %%
triage = {}
for feat in all_feature_cols:
    if feat in date_level_features:
        triage[feat] = ("REVISE", "date_level_feature")
        continue

    if not correctness[feat]:
        triage[feat] = ("STOP", "correctness_fail")
        continue

    if feat not in ic_results:
        triage[feat] = ("REVISE", "insufficient_data")
        continue

    is_fdr_sig = feat in fdr_sig_set
    sign_con = fold_stats.get(feat, {}).get("sign_consistency", 0)
    abs_ic = abs(ic_results[feat]["mean_ic"])

    if is_fdr_sig:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif sign_con >= MIN_SIGN_CONSISTENCY and abs_ic >= IC_THRESHOLD:
        triage[feat] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feat] = ("REVISE", "not_significant_standalone")

# %%
ledger_rows = []
for feat in all_feature_cols:
    decision, note = triage[feat]
    row = {
        "feature": feat,
        "family": families[feat],
        "source": source_of[feat],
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
        row["fdr_p"] = float(match["fdr_p"][0])
        row["fdr_sig"] = bool(match["fdr_sig"][0])
    ledger_rows.append(row)

triage_ledger = pl.DataFrame(ledger_rows)
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")

ic_ts_all = pl.concat(
    [ts.with_columns(pl.lit(feat).alias("feature")) for feat, ts in ic_timeseries.items()]
)
ic_ts_all.write_parquet(EVAL_DIR / "ic_timeseries.parquet")

print(
    f"evaluation/triage_ledger.parquet: {triage_ledger.height} features, one row each.\n"
    f"evaluation/ic_timeseries.parquet: {ic_ts_all.height:,} rows, the per-date series behind them."
)

# %% [markdown]
# <a id="the-funnel-end-to-end"></a>
#
# ### 从头到尾看筛选漏斗
#
# 每个候选特征最终都被归入三种决定中的一种。下图给出完整路径：最初提供多少特征，其中多少能在 ETF 之间排序，多少通过覆盖率与陈旧性筛查，多少通过错误发现率控制，以及最后有多少晋级。最后两根条形之间的差距来自探索分支。

# %%
proceed_features = sorted(f for f, (d, _) in triage.items() if d == "PROCEED")
revise_features = [f for f, (d, _) in triage.items() if d == "REVISE"]
stop_features = [f for f, (d, _) in triage.items() if d == "STOP"]

funnel_stages = [
    ("Candidate features", len(all_feature_cols)),
    ("Vary across the cross-section", len(cross_sectional_features)),
    ("Cleared coverage and staleness", n_gate_pass),
    ("Cleared false-discovery control", n_significant_fdr),
    ("Promoted (PROCEED)", len(proceed_features)),
]
fig = go.Figure(
    go.Bar(
        x=[n for _, n in funnel_stages][::-1],
        y=[stage for stage, _ in funnel_stages][::-1],
        orientation="h",
        marker_color=[COLORS["blue"] if i == 4 else GRAY_FILLS["muted"] for i in range(5)][::-1],
        text=[str(n) for _, n in funnel_stages][::-1],
        textposition="outside",
        showlegend=False,
    )
)
# 显示文字：晋级集合大于通过错误发现率控制的集合
# 显示文字：特征数
fig.update_layout(
    template="ml4t",
    height=380,
    width=900,
    title_text="The promoted set is wider than what clears false-discovery control",
    xaxis_title="Features",
    xaxis_range=[0, len(all_feature_cols) * 1.15],
    margin=dict(l=250),
)
# 显示文字：漏斗有五行，分别统计通过各轮筛选的特征数，并标出数量。从候选集合开始，经过横截面可排序性和覆盖率筛查，条形逐渐变短；错误发现率控制一行计数为零，因此没有条形。但下方的晋级一行又出现了一根较长的条形，长度仍小于覆盖率一行。它与错误发现率控制一行之间的差距正是标题所指。
style.show_plotly_with_alt(
    fig,
    "A funnel of five rows counting the features surviving each screen, each labelled with its "
    "count. The rows narrow from the candidate set down through the cross-sectional and "
    "coverage screens, and the false-discovery row counts zero, so it draws no bar at all - "
    "yet the promoted row beneath it is longer than the coverage row is short of, which is "
    "the gap the title names.",
)

# %% [markdown] tags=["results"]
# **筛查得出了什么决定，依据又是什么？** 每个候选特征在 `evaluation/triage_ledger.parquet` 中都有一个决定，另有 `note` 记录产生该决定的规则。**这个面板中没有任何特征通过错误发现率控制**，因此确认分支一次也没有触发，上述所有晋级均来自探索分支，`note` 的取值全都是 `stable_and_above_threshold`。
#
# 这反映出如此规模的面板能提供多少证据。筛查本身并没有出错。按日抽取月度远期收益时，近似独立的观测数量见 C 节的输出。在这么广泛的搜索中，现有证据量不足以让所采用的错误发现率控制水平拒绝任何原假设。探索分支保留的是在各折保持自身方向、且关联强度超过阈值的那批特征。其中任何一个都还没有得到确认。将晋级数量读成已确认特征的数量，说明漏看了 `note` 列。
#
# 这份笔记本没有给整个案例定论。逐个特征筛查是必要条件，却不足以证明可交易；能否实际交易要留待几个阶段之后的回测判断。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **报告 p 值时一并给出搜索规模。** E 节的三个计数，对“这些特征中有多少含有信息”给出了三个答案。它们之间的差距反映了标签相互重叠的代价，以及一次性询问所有特征的代价。如果不知道结论来自多大范围的搜索，就无法解读显著性声明。
#
# 2. **把标准误带宽绑定到标签期限。** 重叠的远期收益使相邻日期之间存在依赖，而这种依赖能延伸多远取决于标签期限。传入期限而不是手填滞后数，才能在更改期限时保持修正方法与标签一致。
#
# 3. **在所有特征均可用的那些行上筛查每个特征。** 在折内拟合的特征只在该折的验证范围内可用。如果按整个历史区间计算覆盖率，得到的只是各折覆盖了多少历史，覆盖率关卡就会把设计本身的性质误判为列有缺陷。在各验证区间的并集上测量，才能将它们与相邻的价格衍生特征放在同一口径下比较。
#
# 4. **某列无法计算一项统计量，并不能说明该列的好坏。** 描述市场整体状况的变量在同一横截面内取值相同，因此不存在横截面秩相关。它会被记为待定，不会被赋予零分；模型笔记本训练时使用的矩阵仍包含这一列。
#
# 5. **计算独立证据有多少。** 同一族的特征往往高度相关，对特征对排序可以找出哪些是同一测量的重复记录。一族中多个成员超过冗余阈值，不能算作多项独立发现。
#
# **已知局限。** 逐个研究特征，无法知道将多个特征放在一起会怎样；这要从 `06_linear` 开始衡量。本次筛查只针对主标签，所以无法发现仅在其他期限上有预测力的特征。探索分支的阈值来自对月度再平衡所需要的关联强度的判断，没有从数据中估计出来。采用其他期限或成本水平的读者应设定自己的阈值，并明确说明。
#
# **下一步**：`06_linear` 根据整个特征矩阵拟合正则化线性模型，`20_strategy_synthesis/02_feature_evaluation` 将本台账与其他八个案例研究的台账放在一起解读。
