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
# <a id="sp-500-equity-option-analytics-feature-evaluation"></a>
#
# # 标普 500 股票期权分析：特征评估
#
# 本案例研究现已构建两组特征。第一组是 `03_financial_features` 从期权曲面和股价中提取的八个特征族，包括横截面排名、隐含波动率水平、隐含波动率动态、偏斜与期限结构、方差风险溢价、已实现波动率、股票动量和曲面质量。第二组是 `04_model_based_features` 用 GJR-GARCH 模型拟合的三个条件波动率估计量。本笔记本以配置中指定为主标签的未来股票收益率为参照，逐一筛查这些特征。
#
# 筛查的核心统计量是**信息系数**：在每个交易日，计算各股票的特征值与其随后收益率之间的秩相关系数。每日一个系数构成一个序列，可依次回答三个问题：按特征给股票排序，能否排出其实际收益率的高低？这种关联在每个滚动前推验证窗口中都成立，还是只在一个窗口中成立？同时检验整个候选集，会使表现最佳的特征结果的可信度打多少折扣？最终针对每个特征记录一项判定。
#
# 两个上游笔记本都把特征是否具有预测力的问题留到这里，因此都未据此筛查特征。下游也不按这里的判定筛选特征：从第 11 章开始，模型都使用整个特征矩阵训练，由正则化决定各特征的作用。记录为 STOP 表示对特征的判断，并不会替读者把它过滤掉。
#
# 以下所有统计量仅使用开发期的交易日计算。这里从不读取 2021 年留出集，直到第 20 章才将其用于唯一选定的配置，且仅使用一次。
#
# **学习目标**
#
# - 每个交易日计算一次股票横截面秩相关系数，再对所得序列取平均，以衡量候选特征能否按股票下一周的实际收益率排序。
# - 考虑到相邻的五日收益率有四个交易日重合，相邻交易日提供的信息几乎相同，据此放宽均值的不确定性区间。
# - 对同时进行的一组检验校正显著性，以免判为具有预测力的特征数仅仅反映进行这么多次检验时本就预期出现的偶然发现数。
# - 区分关联方向在两个验证窗口中保持一致的候选特征与方向发生反转的候选特征，并记录每个特征属于哪一类。
#
# **书中参考章节**：§7.3（单变量特征与标签评估）和 §7.4（计入搜索次数与多重检验）。关于搜索控制，另可参考 §8.6。
#
# **读取内容**：`features/financial.parquet`、`features/model_based.parquet`、`labels/fwd_ret_5d.parquet`，以及 `config/setup.yaml` 中的评估配置块。
#
# **写入内容**：`evaluation/triage_ledger.parquet`，每个特征一行，供 `20_strategy_synthesis/02_feature_evaluation.py` 读取，以便并列比较九个案例研究的筛查结果。另写入 `evaluation/ic_timeseries.parquet`，其中保留了逐日序列，下文各图和汇总统计均来自这些逐日观测值。
#
# **前置条件**：必须已运行 `03_financial_features.py` 和 `04_model_based_features.py`。

# %%
# 中文说明
# 标普 500 股票期权分析：特征评估。
"""S&P 500 Equity Option Analytics: Feature Evaluation."""

import warnings
from datetime import date

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, compute_ic_uncertainty
from plotly.subplots import make_subplots
from scipy.stats import spearmanr
from scipy.stats import t as student_t

import utils.style as style
from case_studies.utils.cv_window import fold_boundary_date, modeling_fold_boundaries
from case_studies.utils.feature_engineering import (
    assign_families,
    families_from_config,
    quantile_profile,
    register_frame,
)
from utils.cv_splits import load_evaluation_config
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import display_path, get_case_study_dir

# 仅屏蔽指定类别的警告，估计量自身发出的带宽缺失警告仍会显示。
warnings.filterwarnings("ignore", category=FutureWarning)

# 将 ML4T Plotly 模板（配色、字体、网格线）注册为默认模板，
# 并提供本书的调色板，使所有图表都从 utils.style 取色。
style.apply_ml4t_style()
COLORS = style.COLORS
GRAY_FILLS = style.GRAY_FILLS
show_plotly_with_alt = style.show_plotly_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 这里有两类常量。读者将本笔记本用于自己的数据时，需要区分二者。第一类描述案例研究本身，从 `config/setup.yaml` 读取，在该文件中修改后，本笔记本也会随之调整。这类常量指定主标签、标签的预测期限、留出集的起始日期，以及矩阵应包含哪些特征族。第二类反映本次筛查自身的判断：覆盖率、稳定性或效应量达到什么水平才算足够。这些标准无法由配置文件决定，因此在这里明确给出，下文也会结合每项标准如何影响判定来展示。
#
# 计算秩相关系数所需的最小横截面规模就是其中一项。低于此下限时，参与排序的股票太少，相关系数没有意义，因此求平均时跳过该交易日。小规模运行加载的股票比正式运行少，所以在面板构建完成后，以下限不超过实际加载的股票数为准。这样，门槛会随数据规模缩小，避免在没有提示的情况下剔除所有交易日。

# %%
CASE_STUDY_ID = "sp500_equity_option_analytics"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

JOIN_COLS = ["timestamp", "symbol"]
DATE_COL = "timestamp"

setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
PRIMARY_LABEL = setup["labels"]["primary"]
PRIMARY_LABEL_FILE = f"{PRIMARY_LABEL}.parquet"
# `5D` -> 5 个交易日。该期限有两处用途：确定在留出集边界前剔除多少个开发期交易日，
# 以及确定第 2 节中
# Newey-West 校正的带宽。
LABEL_HORIZON_SESSIONS = int(str(setup["labels"]["horizons"][PRIMARY_LABEL]).rstrip("Dd"))
HAC_MAXLAGS = LABEL_HORIZON_SESSIONS
FEATURE_FAMILIES = families_from_config(setup)
GARCH_FAMILY = "conditional volatility"

# 本次筛查设定的阈值。
COVERAGE_MIN = 0.70
STALENESS_MAX = 0.50
FDR_ALPHA = 0.05
SIGN_CONSISTENCY_MIN = 0.60
REDUNDANCY_CUT = 0.70
IC_THRESHOLD = 0.005
N_QUANTILES = 5
MIN_CROSS_SECTION_DEFAULT = 20  # 下文以实际加载的股票数为上限
NON_FEATURE_COLS = {"fold", "is_holdout"}  # 键和标志列，不属于候选特征

# %%
# 显示文字：从 config/setup.yaml 读取的案例研究设置：
print("Read from config/setup.yaml - what this case study is:")
# 显示文字：主标签为 `{PRIMARY_LABEL}`，即未来 `{LABEL_HORIZON_SESSIONS}` 个交易日的收益率。每个特征都以该标签为参照进行筛查。相隔一个交易日的两个标签有 `{LABEL_HORIZON_SESSIONS - 1}` 个交易日重合，各自覆盖的交易日数为 `{LABEL_HORIZON_SESSIONS}`，因此显著性检验必须计入这种重叠。
print(
    f"  The primary label is {PRIMARY_LABEL}, the return over the next "
    f"{LABEL_HORIZON_SESSIONS} sessions. Every feature is screened against it, and "
    f"because two labels one session apart cover {LABEL_HORIZON_SESSIONS - 1} of the "
    f"same {LABEL_HORIZON_SESSIONS} sessions, the significance test has to price that "
    f"overlap in."
)
# 显示文字：留出集始于 `{setup['evaluation']['holdout_start']}`。这里的任何统计量都不能使用留出期的信息，无论是直接使用，还是通过在边界之后才确定的标签间接使用。
print(
    f"  The holdout begins {setup['evaluation']['holdout_start']}. No statistic here "
    f"may reach it, either directly or through a label that settles after it."
)
# 显示文字：滚动前推方案指定了 `{setup['evaluation']['n_splits']}` 折。特征的关联方向必须在这么多个独立窗口中保持一致，这也是此类检验至少需要的窗口数。
print(
    f"  The walk-forward scheme declares {setup['evaluation']['n_splits']} folds. That "
    f"is how many separate windows a feature has to agree with itself across, and this "
    f"is as few as such a test can have."
)
# 显示文字：本次筛查的阈值：达到什么水平才算足够？
print("\nThis screen's own bounds - how much is enough:")
# 显示文字：特征至少要有 `{COVERAGE_MIN:.0%}` 的行含有观测值，否则在衡量它与标签的关联之前就会被剔除，因为稀疏期权曲面未覆盖的股票并非股票池的随机样本。
print(
    f"  A feature is dropped before its association is measured unless at least "
    f"{COVERAGE_MIN:.0%} of its rows carry a value, because the names a thin surface "
    f"is missing are not a random sample of the universe."
)
# 显示文字：如果超过 `{STALENESS_MAX:.0%}` 的行重复前一交易日的数值，该特征也会被剔除。这是数据源停止更新时的典型表现，此时测出的相关性实际反映的是旧值的沿用。
print(
    f"  It is also dropped if more than {STALENESS_MAX:.0%} of its rows repeat the "
    f"previous session's value, which is what a stopped feed looks like and would "
    f"show up as a correlation that is really the carry-forward."
)
# 显示文字：在本笔记本最终判为具有预测力的特征中，允许错误发现所占的预期比例最高为 `{FDR_ALPHA:.0%}`。
print(
    f"  Of the features this notebook ends up calling predictive, it accepts that up "
    f"to {FDR_ALPHA:.0%} of them are false."
)
# 显示文字：折间一致性的门槛是至少 `{SIGN_CONSISTENCY_MIN:.0%}` 的折与该特征的总体估计同号。只有两折时，这一比例门槛实际上只区分两折是否都一致。
print(
    f"  Fold agreement is set at {SIGN_CONSISTENCY_MIN:.0%} of folds sharing the "
    f"feature's own sign; with two folds that is a yes or no, not a proportion."
)
# 显示文字：未达显著性的特征要入选，其平均信息系数的绝对值至少须达到 `{IC_THRESHOLD}`。第 3 节说明设定这一效应量下限的依据。
print(
    f"  The effect-size floor for promotion without significance is a mean absolute "
    f"information coefficient of {IC_THRESHOLD}; section 3 says what sets the level."
)
# 显示文字：一旦两个特征的秩相关系数绝对值超过 `{REDUNDANCY_CUT}`，就视为它们以不同名称给出了同一种排序，此后只选其中一个作为这对特征的代表。
print(
    f"  Two features are treated as one ordering under two names once their rank "
    f"correlation exceeds {REDUNDANCY_CUT} in absolute value, and only one of them "
    f"then stands for the pair."
)

# %% [markdown]
# <a id="0-load-the-artifacts-and-build-the-evaluation-panel"></a>
#
# ## 0. 加载数据文件并构建评估面板
#
# 输入有三项：`03_financial_features` 生成的金融特征、`04_model_based_features` 生成的条件波动率估计量，以及主标签。金融特征列由可观测的价格和期权曲面经确定性变换得到，每个 `(timestamp, symbol)` 对应一行，可直接按键连接。
#
# **基于模型的特征文件现在也按同样的方式连接，以前的做法则不同。**
# `04_model_based_features` 按预定计划，利用每只股票自身的历史数据重新拟合 GJR-GARCH，而非仅在每折的训练窗口内拟合一次。因此，`model_based.parquet` 中每个 `(timestamp, symbol)` 对应一行，没有 `fold` 列。每个值都来自其标注交易日之前最近一次估计的参数，训练行与验证行均如此。因此，无须切除样本内的那部分数据，也不会混淆数据来自哪一折。
#
# 这样一来，本笔记本过去在此处使用的一整套机制都可以移除，包括逐折过滤、用于发现验证窗口重叠的唯一性检查，以及因只保留验证行而设置的受限筛查窗口。现在，只要按计划生成了 GARCH 值，相应的列就有定义，即每只股票自身的预热期结束后的每个交易日都有值。
#
# **新出现的是历史较短的股票存在空值。** 在一只股票度过预热期之前，按计划重新拟合的模型不会为其输出任何值；如果它在面板中上市较晚，可能直到面板结束都未度过预热期。旧设计不会产生这种空值：它在每折的整个训练窗口上拟合，再向前回填整个窗口，因此列值之所以完整，恰恰是因为拟合时用了相对于该行而言的未来数据。下文会剔除这些行并统计数量，而不会因其存在而报错。如果保留这些行，金融特征就会在缺少模型特征的行上得到评估，而本节的目的正是在相同的行上比较两类特征。

# %%
features = pl.read_parquet(CASE_DIR / "features" / "financial.parquet")
temporal = pl.read_parquet(CASE_DIR / "features" / "model_based.parquet")
label_df = pl.read_parquet(CASE_DIR / "labels" / PRIMARY_LABEL_FILE)

for name, frame in (("financial", features), ("model_based", temporal), (PRIMARY_LABEL, label_df)):
    missing = sorted(set(JOIN_COLS) - set(frame.columns))
    if missing:
        msg = f"{name} does not carry the canonical key columns {missing}: {frame.columns}"
        raise KeyError(msg)

label_col = next(c for c in label_df.columns if c not in JOIN_COLS)
cv_config = load_evaluation_config(CASE_STUDY_ID)

# 显示文字：金融特征：`{features.shape[0]:,}` 行 x `{features.shape[1]}` 列
print(f"Financial features: {features.shape[0]:,} rows x {features.shape[1]} columns")
# 显示文字：基于模型的特征：`{temporal.shape[0]:,}` 行 x `{temporal.shape[1]}` 列
print(f"Model-based features: {temporal.shape[0]:,} rows x {temporal.shape[1]} columns")
# 显示文字：标签 `{label_col}`：`{label_df.shape[0]:,}` 行
print(f"Label {label_col}: {label_df.shape[0]:,} rows")

# %%
financial_cols = [c for c in features.columns if c not in JOIN_COLS and c not in NON_FEATURE_COLS]
temporal_cols = [c for c in temporal.columns if c not in JOIN_COLS and c not in NON_FEATURE_COLS]

# 上游使用的折来自阶段 04 调用的同一个生成器，因此折标识在连接两侧的含义一致。
# 阶段 04 额外追加的、覆盖整个开发窗口的折
# 不在此列表中，因此这里不会选到它。
producer_folds = modeling_fold_boundaries(CASE_STUDY_ID, PRIMARY_LABEL)
if not producer_folds:
    msg = f"No canonical modeling folds for {CASE_STUDY_ID}/{PRIMARY_LABEL}"
    raise RuntimeError(msg)
# 该生成器用 pandas 的 `DatetimeIndex` 为标签时间轴建立索引，因此无论标签 parquet 文件中存储的是什么数据类型，
# 返回的边界都是 `Timestamp`。第 3 节将每折的结束时间与
# 配置中以日历日期表示的 `holdout_start_date` 比较，而 `Timestamp` 与 `date` 比较时
# 会抛出异常，无法返回比较结果。在这里统一转换一次，
# 下文就能直接比较和筛选各个时间区间，无须再次解析。
_SPAN_FIELDS = ("train_start", "train_end", "val_start", "val_end")
producer_folds = [
    {**f, **{field: fold_boundary_date(f[field]) for field in _SPAN_FIELDS}} for f in producer_folds
]

# 文件中每个键已经只对应一行，而且从参数拟合时间来看，每行都是样本外观测：
# 参数拟合严格早于该行对应的交易日。这里仍需裁剪时间范围，
# 以便下文在与下游模型评分相同的验证窗口中进行筛查，
# 而非使用整个面板。
temporal_oos = temporal.filter(
    (pl.col(DATE_COL) >= min(f["val_start"] for f in producer_folds))
    & (pl.col(DATE_COL) <= max(f["val_end"] for f in producer_folds))
)
if temporal_oos.select(JOIN_COLS).n_unique() != len(temporal_oos):
    msg = "model_based.parquet is not one row per (timestamp, symbol)"
    raise ValueError(msg)

# 可用于筛查 GARCH 列的窗口。按设计，这些列在窗口外没有值，并非数据缺失，
# 因此第 1 节计算比例时使用该窗口的行数作分母，
# 而非整个开发期面板的行数。
TEMPORAL_WINDOW = (
    min(f["val_start"] for f in producer_folds),
    max(f["val_end"] for f in producer_folds),
)

for f in producer_folds:
    # 显示文字：第 `{f['fold']}` 折：拟合期为 `{f['train_start']}` 至 `{f['train_end']}`，保留期为 `{f['val_start']}` 至 `{f['val_end']}`
    print(
        f"fold {f['fold']}: fitted {f['train_start']} to {f['train_end']}, "
        f"kept {f['val_start']} to {f['val_end']}"
    )
# 显示文字：基于模型的特征行数：文件中有 `{len(temporal):,}` 行 -> 仅从验证窗口取出 `{len(temporal_oos):,}` 行（`{TEMPORAL_WINDOW[0]}` 至 `{TEMPORAL_WINDOW[1]}`）
print(
    f"Model-based rows: {len(temporal):,} in the artifact -> {len(temporal_oos):,} taken "
    f"from validation windows only ({TEMPORAL_WINDOW[0]} to {TEMPORAL_WINDOW[1]})"
)

# 使用左连接，面板因此保留所有金融特征行，验证窗口外的 GARCH 列
# 取空值。需要核对连接后的行数：
# 右表若有重复键，面板中的对应行就会在没有提示的情况下成倍增加。
eval_panel = features.join(temporal_oos, on=JOIN_COLS, how="left")
if len(eval_panel) != len(features):
    msg = f"Model-based join changed the panel row count: {len(features):,} -> {len(eval_panel):,}"
    raise ValueError(msg)
eval_panel = eval_panel.join(label_df, on=JOIN_COLS, how="inner")

# 在筛查窗口内，GARCH 列为空表示该股票尚未度过预热期，并非因为当日不在计划的输出范围内。
# 需要剔除这些行，而且必须在此处剔除，
# 不能在 `temporal_oos` 上提前剔除：上面用的是左连接，
# 仅从右表删除这些行，连接时它们仍会以空值重新出现。只有在连接后剔除，
# 第 1 节才能用同一份样本评估两类特征，这正是该节比较的目的。
# 窗口之外，这些列按设计就没有值，相应的行保留。
_in_window = (pl.col(DATE_COL) >= TEMPORAL_WINDOW[0]) & (pl.col(DATE_COL) <= TEMPORAL_WINDOW[1])
_window_rows = eval_panel.filter(_in_window).height
eval_panel = eval_panel.filter(~_in_window | pl.all_horizontal(pl.col(temporal_cols).is_not_null()))
_dropped = _window_rows - eval_panel.filter(_in_window).height
if _dropped:
    # 显示文字：已剔除 `{_dropped:,}` 行，筛查窗口内共有 `{_window_rows:,}` 行（剔除比例为 `{_dropped / _window_rows:.2%}`）。剔除的行所对应的股票尚未度过 GARCH 预热期，现在两类特征均在相同的行上评估。
    print(
        f"Dropped {_dropped:,} of {_window_rows:,} rows in the screening window "
        f"({_dropped / _window_rows:.2%}) whose security had not cleared its GARCH burn-in, so "
        "both feature families are now measured on the same rows."
    )

all_feature_cols = financial_cols + temporal_cols

if MAX_SYMBOLS > 0:
    # 使用 `top_entities` 取代原先在此处缩减股票池的做法。筛选规则相同，都是选取观测次数最多的股票，
    # 但处理并列的方式不同：原先只按行数排序，行数相同时，
    # 由数据框中的顺序决定选哪只股票，而该顺序在不同运行或不同调用方之间并不稳定。两个阶段
    # 若将同一面板缩减至相同规模，就必须得到相同的股票池，否则仅被其中一个阶段选中的股票
    # 在另一阶段的特征就会为空，运行看似正常，结果却是错的。
    eval_panel = eval_panel.filter(
        pl.col("symbol").is_in(top_entities(eval_panel, MAX_SYMBOLS, entity_col="symbol"))
    )

# %% [markdown]
# <a id="hold-back-the-2021-window-and-the-sessions-whose-labels-reach-it"></a>
#
# ### 留出 2021 年窗口，并剔除标签延伸至该窗口的交易日
#
# 两个上游笔记本都将检验特征预测力的问题留给本笔记本，因此下文的覆盖率、陈旧率、信息系数及其显著性、多重检验校正、折间稳定性和特征分类判定，均仅依据开发期交易日计算。
#
# 仅剔除日期在 2021 年的交易日还不够。开发期最后一个交易日所作决策对应的标签，是随后五个交易日的收益率，而这五天都在 2021 年，因此该决策的标签已经包含了留出期的信息。为此，还要剔除开发期最后五个交易日。这称为**隔离期**：留出足够宽的间隔，使边界一侧保留的任何观测都不会到另一侧才得知结果。间隔宽度等于标签的预测期限，按面板自身交易日历上的交易日计数，而非按自然日计数。

# %%
holdout_start = str(cv_config["holdout_start"])[:10]
holdout_start_date = date.fromisoformat(holdout_start)

dev_sessions = eval_panel.filter(pl.col(DATE_COL) < holdout_start_date)[DATE_COL].unique().sort()
if dev_sessions.len() > LABEL_HORIZON_SESSIONS:
    embargo_cutoff = dev_sessions[-(LABEL_HORIZON_SESSIONS + 1)]
    eval_panel = eval_panel.filter(pl.col(DATE_COL) <= embargo_cutoff)
else:
    eval_panel = eval_panel.filter(pl.col(DATE_COL) < holdout_start_date)

# 显示文字：留出集始于 `{holdout_start}`。评估期为 `{eval_panel[DATE_COL].min()}` 至 `{eval_panel[DATE_COL].max()}`，共 `{eval_panel[DATE_COL].n_unique():,}` 个开发期交易日，已扣除边界处 `{LABEL_HORIZON_SESSIONS}` 个交易日的隔离期。
print(
    f"Holdout begins {holdout_start}. Evaluating "
    f"{eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}: "
    f"{eval_panel[DATE_COL].n_unique():,} development sessions, after a "
    f"{LABEL_HORIZON_SESSIONS}-session embargo at the boundary."
)

n_rows = len(eval_panel)
n_symbols = eval_panel["symbol"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()
MIN_CROSS_SECTION = min(MIN_CROSS_SECTION_DEFAULT, n_symbols)
# 显示文字：面板有 `{n_rows:,}` 行，涵盖 `{n_symbols}` 只股票和 `{n_dates:,}` 个交易日。只有当日至少有 `{MIN_CROSS_SECTION}` 只股票同时具备特征值和标签时，该交易日才计入均值。
print(
    f"Panel: {n_rows:,} rows, {n_symbols} symbols, {n_dates:,} sessions. "
    f"A session enters the average only with at least {MIN_CROSS_SECTION} names "
    f"carrying both the feature and the label."
)

# %% [markdown]
# <a id="what-is-being-screened"></a>
#
# ### 筛查哪些特征
#
# 候选集包括 `config/setup.yaml` 的登记表中声明的特征（每个特征族一行），以及 `04_model_based_features` 生成的条件波动率列。登记表在任何检验开始之前就确定了搜索范围：它列明有哪些特征族、每个特征族使用什么输入，以及旨在捕捉什么。如果某列在登记表中没有对应条目，程序就会报错，以免用未经声明的名称筛查该列。`lookback` 表示该特征族最长的窗口回溯多少个交易日，`lag` 表示经过多久才能获知输入。凡从期权曲面读取的输入均滞后一个交易日，因为曲面摘要标注的是其所概括行情的收盘时间，直到下一次决策时才会使用。

# %%
families = assign_families(financial_cols, FEATURE_FAMILIES) | dict.fromkeys(
    temporal_cols, GARCH_FAMILY
)
register = register_frame(FEATURE_FAMILIES, financial_cols).select(
    ["family", "columns", "role", "inputs", "lookback (bars)", "lag (bars)", "representation"]
)
# 显示文字：`{len(financial_cols)}` 个金融特征分属 `{len(FEATURE_FAMILIES)}` 个已声明的特征族，另有 `{len(temporal_cols)}` 个特征属于 04_model_based_features 生成的 `{GARCH_FAMILY}` 族，均以 `{label_col}` 为参照进行筛查。
print(
    f"{len(financial_cols)} financial features in {len(FEATURE_FAMILIES)} declared families, "
    f"plus {len(temporal_cols)} in {GARCH_FAMILY} from 04_model_based_features, "
    f"screened against {label_col}."
)
register

# %% [markdown]
# <a id="the-artifact-gate"></a>
#
# ## 数据文件的完整性检查
#
# 在评估任何特征之前，先问一个问题：这些文件中有没有明显错误，例如非有限值、负价格，或任何股票都不可能在一周内产生的收益率？这是对文件本身的检查，与第 1 节逐个特征检查覆盖率和陈旧率有所不同。后者要判断的是，一列数据在完好的情况下是否也能使用。
#
# 这项检查中唯一需要判断的是标签的界限。股价在一周内涨到原来的三倍，或跌去三分之二，虽少见但仍可能发生。若股价一周内变动百分之几百，则是价格序列未针对公司行动进行复权，让这一变动像真实收益率一样进入了标签。因此，界限应高于合理的市场波动幅度，同时低于未复权拆股所呈现的变动幅度。如果把界限定在实际观察到的最大变动处，下一次真实的大幅变动就可能触发检查；如果再提高一个数量级，又会放过原本要捕捉的数据异常。

# %%
MAX_ABS_LABEL_RETURN = 3.0

quality = validate_modeling_inputs(
    features_df=eval_panel,
    label_df=eval_panel,
    feature_cols=all_feature_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="symbol",
    max_abs_return=MAX_ABS_LABEL_RETURN,
    fail_on_critical=True,
)
# 显示文字：面板中 `{label_col}` 的最大绝对值为 `{eval_panel[label_col].abs().max():.3f}`，设定的上限为 `{MAX_ABS_LABEL_RETURN}`。
print(
    f"Largest absolute {label_col} in the panel: "
    f"{eval_panel[label_col].abs().max():.3f}, against a bound of {MAX_ABS_LABEL_RETURN}."
)
# 显示文字：严重问题：`{quality['n_critical']}`，警告：`{quality['n_warning']}`
print(f"Critical issues: {quality['n_critical']}, warnings: {quality['n_warning']}")

# %% [markdown]
# <a id="1-can-the-definition-be-trusted"></a>
#
# ## 1. 特征定义可靠吗？
#
# 无论特征是否具有预测力，它都有两项属性，只有两项都达标，才有必要衡量其预测力。**覆盖率**指有值的行所占的比例。**陈旧率**指取值与同一只股票前一交易日相同的行所占的比例，数据源停止更新时，数据中就会出现这种现象。书中 §7.3 列出了四个关于正确性的问题，这里涉及其中两个。另外两个是时点与滞后是否一致，以及掩码是否对齐，已在上面的登记表声明各特征族的滞后时处理。
#
# 这两项指标之所以重要，与期权数据本身的特点有关。只有当一只股票的期权合约在所需的到期日和 Delta 分组内有报价时，才有相应的曲面摘要。因此，指数中流动性较低的那一半股票，其隐含波动率观测值少于流动性较高的那一半。缺失的股票并非随机样本，正因如此，低覆盖率会影响评估，而不仅仅是带来不便。此外，所有由曲面生成的特征族都滞后一个交易日读取。如果一只股票的曲面没有更新，就会沿用昨天的数值；如果一列数据大多在重复旧值，从中算出的相关性衡量的就是这种沿用效应。
#
# 特征的覆盖率达到下限，且陈旧率不超过上限，才算通过。这两个阈值都已随上文的配置一同列出。图中展示了每个候选特征相对于两个阈值的位置，而不只展示未通过的特征，因为只有看到各特征与阈值的相对位置，读者才能判断阈值是否实际起到了筛选作用。
#
# **每一列都在它能覆盖的窗口内接受筛查。** 对金融特征列，这包括开发期的所有交易日。对三个 GARCH 列，则取各折验证窗口的并集，因为阶段 04 在这些窗口之外没有生成样本外拟合值，窗口外无值是设计使然，并非数据缺失。若以整个开发期面板的行数为分母，就会把分折方案限定的数据范围误报为数据质量问题，进而以不成立的理由剔除这些特征。

# %%
coverage = {}
staleness = {}

# 各列可用于评估的行。GARCH 列仅在各折的验证窗口内有值，
# 其余列覆盖整个面板。
eligible_rows = {}
for feat in all_feature_cols:
    if feat in temporal_cols:
        eligible_rows[feat] = eval_panel.filter(
            (pl.col(DATE_COL) >= TEMPORAL_WINDOW[0]) & (pl.col(DATE_COL) <= TEMPORAL_WINDOW[1])
        )
    else:
        eligible_rows[feat] = eval_panel

for feat in all_feature_cols:
    frame = eligible_rows[feat]
    denom = len(frame)
    coverage[feat] = frame[feat].drop_nulls().len() / denom

    unchanged = (
        frame.sort(JOIN_COLS)
        .select((pl.col(feat) == pl.col(feat).shift(1).over("symbol")).alias("same"))["same"]
        .sum()
    )
    staleness[feat] = float(unchanged) / max(denom - frame["symbol"].n_unique(), 1)

correctness = {
    feat: coverage[feat] >= COVERAGE_MIN and staleness[feat] <= STALENESS_MAX
    for feat in all_feature_cols
}
n_pass = sum(correctness.values())
n_fail = len(correctness) - n_pass
# 显示文字：两项均达标：`{n_pass}`。至少一项未达标：`{n_fail}`。
print(f"Cleared both bounds: {n_pass}. Failed at least one: {n_fail}.")

screened_out = pl.DataFrame(
    {
        "feature": [f for f, ok in correctness.items() if not ok],
        "family": [families[f] for f, ok in correctness.items() if not ok],
        "coverage": [round(coverage[f], 3) for f, ok in correctness.items() if not ok],
        "staleness": [round(staleness[f], 3) for f, ok in correctness.items() if not ok],
    }
).sort("coverage")
screened_out

# %%
fig = go.Figure()
for cleared, color, name in (
    (True, COLORS["blue"], "Cleared both bounds"),
    (False, COLORS["copper"], "Failed at least one"),
):
    members = [f for f in all_feature_cols if correctness[f] is cleared]
    if not members:
        continue
    _ = fig.add_trace(
        go.Scatter(
            x=[staleness[f] for f in members],
            y=[coverage[f] for f in members],
            mode="markers",
            marker={"color": color, "size": 9, "opacity": 0.85},
            text=members,
            name=name,
        )
    )
_ = fig.add_hline(
    y=COVERAGE_MIN,
    line={"color": COLORS["neutral"], "width": 1, "dash": "dash"},
    annotation_text="coverage bound",
)
_ = fig.add_vline(
    x=STALENESS_MAX,
    line={"color": COLORS["neutral"], "width": 1, "dash": "dash"},
    annotation_text="staleness bound",
)
# 显示文字：覆盖率和陈旧率各筛除了一些候选特征，没有特征两项都未达标
# 显示文字：取值与前一交易日相同的行所占比例
# 显示文字：非空值行所占比例
fig.update_layout(
    title="Coverage and staleness each rule out candidates, and no feature fails both",
    xaxis_title="Fraction of rows unchanged from the prior session",
    yaxis_title="Fraction of rows non-null",
    height=520,
    width=1000,
    legend={"orientation": "h", "y": -0.18},
)
# 显示文字：所有候选特征的散点图，纵轴为覆盖率，横轴为陈旧率，两项阈值各用一条虚线标出。大多数点密集分布在左上方：陈旧率为零或接近零，覆盖率约在 0.85 到 1 之间，均以代表通过筛查的颜色显示。未通过的特征分成两组。一组呈带状分布在覆盖率阈值线下方，覆盖率约为 0.03 至 0.60，陈旧率低于 0.16。另一组只有最右侧的一个点，覆盖率为 1，但约有 0.99 的行沿用了前一交易日的值。右下象限没有点，若有特征两项都未达标，就会落在那里。
show_plotly_with_alt(
    fig,
    "Scatter of every candidate feature, coverage on the vertical axis against staleness on the "
    "horizontal, with a dashed rule at each bound. Most points sit in a dense cluster at the top "
    "left: staleness at or near zero and coverage between about 0.85 and one, all in the colour "
    "used for features that cleared. The features that failed form two separate groups. One is a "
    "band below the coverage rule, between about 0.03 and 0.60 covered, at staleness under 0.16. "
    "The other is a single point at the far right, fully covered but with about 0.99 of its rows "
    "repeating the previous session. No point sits in the lower-right quadrant, which is where a "
    "feature failing both bounds would fall.",
)
only_staleness = sum(
    1
    for f in all_feature_cols
    if not correctness[f] and coverage[f] >= COVERAGE_MIN and staleness[f] > STALENESS_MAX
)
only_coverage = sum(
    1
    for f in all_feature_cols
    if not correctness[f] and coverage[f] < COVERAGE_MIN and staleness[f] <= STALENESS_MAX
)
# 显示文字：仅陈旧率未达标：`{only_staleness}`
print(f"Failed on staleness alone: {only_staleness}")
# 显示文字：仅覆盖率未达标：  `{only_coverage}`
print(f"Failed on coverage alone:  {only_coverage}")
# 显示文字：两项均未达标：            `{n_fail - only_staleness - only_coverage}`
print(f"Failed on both:            {n_fail - only_staleness - only_coverage}")

# %% [markdown]
# <a id="2-does-the-feature-carry-information-about-the-label"></a>
#
# ## 2. 特征是否包含与标签有关的信息？
#
# **信息系数**在每个交易日取一个值：以当日有报价的股票为横截面，计算特征值与随后一周收益率之间的 Spearman 秩相关系数。选择秩相关而非 Pearson 相关，是因为多空组合依据股票的排名操作，股票间特征值相差多少并不重要；而且，采用秩相关后，单个离群值无法决定结果。对开发窗口内的这一序列取平均，即得该特征的平均信息系数。后续各节将考察这个均值有多可靠。
#
# **显著性检验必须计入标签重叠的影响。** 相隔一个交易日的两个标签所覆盖的五天中有四天相同，因此相邻的信息系数并非独立观测，假定观测相互独立的常规均值标准误会偏小。**Newey-West** 估计量给出的标准误允许观测值在指定的滞后阶数内存在相关性。此处带宽取标签自身的预测期限，即五个交易日，恰好是两个标签不再有任何交易日重合时的间隔。该估计量按输入顺序读取序列，因此须先按日期排序，再将序列传入。
#
# 少数列描述的是整个市场，而非个别股票，因此在同一交易日对所有股票取值相同。常数列的横截面相关系数没有定义，但这并不意味着这些列有缺陷：它们仍可作为多变量模型的条件变量。这里将它们单独列出，不计算其信息系数。

# %%
evaluable_features = [f for f in all_feature_cols if correctness[f]]

# 如果一列在典型交易日的横截面上没有变异，它就是市场状态变量，
# 不能用作横截面排序的候选特征。
cs_std_df = eval_panel.group_by(DATE_COL).agg(
    [pl.col(f).std().alias(f) for f in evaluable_features]
)
date_level_features = set()
for feat in evaluable_features:
    mean_std = cs_std_df[feat].drop_nulls().mean()
    if mean_std is not None and mean_std < 1e-10:
        date_level_features.add(feat)

if date_level_features:
    # 显示文字：同一交易日内所有股票的取值相同，因此无法排序：`{sorted(date_level_features)}`
    print(f"Constant across names on a session, so not rankable: {sorted(date_level_features)}")

# %%
# 遍历交易日一次，在每个交易日对所有特征评分。
cs_features = [f for f in evaluable_features if f not in date_level_features]
cols_needed = [DATE_COL] + cs_features + [label_col]
eval_sub = eval_panel.select(cols_needed).drop_nulls(subset=[label_col])

dates_list = eval_sub[DATE_COL].unique().sort().to_list()
n_total = len(dates_list)

ic_series_data = {feat: [] for feat in cs_features}

for i, dt in enumerate(dates_list):
    cross_section = eval_sub.filter(pl.col(DATE_COL) == dt)
    n_obs = len(cross_section)
    if n_obs < MIN_CROSS_SECTION:
        continue

    label_arr = cross_section[label_col].to_numpy()
    label_valid = ~np.isnan(label_arr)

    for feat in cs_features:
        feat_arr = cross_section[feat].to_numpy()
        valid_mask = label_valid & ~np.isnan(feat_arr)
        n_valid = int(valid_mask.sum())
        if n_valid >= MIN_CROSS_SECTION:
            ic_val, _ = spearmanr(feat_arr[valid_mask], label_arr[valid_mask])
            if not np.isnan(ic_val):
                ic_series_data[feat].append((dt, float(ic_val), n_valid))

    if (i + 1) % 200 == 0:
        # 显示文字：已评估 `{i + 1}` 个交易日，共 `{n_total}` 个
        print(f"  scored {i + 1} of {n_total} sessions")

# 显示文字：已评估 `{n_total}` 个交易日，共 `{n_total}` 个
print(f"  scored {n_total} of {n_total} sessions")

# %%
MIN_SESSIONS_FOR_INFERENCE = 20

ic_results = {}
ic_timeseries = {}
for feat in cs_features:
    data = ic_series_data[feat]
    if len(data) < MIN_SESSIONS_FOR_INFERENCE:
        continue
    dates_f, ics_f, nobs_f = zip(*data, strict=False)
    ic_df = pl.DataFrame({DATE_COL: list(dates_f), "ic": list(ics_f), "n_obs": list(nobs_f)}).sort(
        DATE_COL
    )
    ic_results[feat] = compute_ic_hac_stats(ic_df, ic_col="ic", maxlags=HAC_MAXLAGS)
    ic_timeseries[feat] = ic_df

# 显示文字：`{len(ic_results)}` 个特征的平均信息系数及其显著性。
print(f"Mean information coefficient and its significance for {len(ic_results)} features.")

# %% [markdown]
# <a id="the-series-behind-the-average"></a>
#
# ### 均值背后的时间序列
#
# 均值概括了整个序列，但要判断弱关联能否使用，有两种情况只有查看序列本身才能辨别：关联是否完全来自某一段时期，以及关联是否在中途变号。左图绘出最强特征逐个交易日的信息系数，并在上面叠加一个季度的滚动均值。两种情形若有出现，都能在图中看到。
#
# 右图针对关联最强的几个特征，在同一坐标轴上展示了估计同一均值区间的三种方法。朴素区间假设每个交易日都是一次独立抽样。Newey-West 区间允许相邻交易日的观测值相关。区块自助法以连续的一段交易日为单位重抽样，而非逐日重抽样，因此既不预设方差公式，也不预设分布。标签覆盖五个交易日，相邻标签的覆盖期高度重叠。灰色色带与深蓝色误差条在宽度上的差距，正是独立性假设让区间缩窄的程度。本节要问的就是，计入重叠的影响后，区间是否仍排除零。
#
# 这里绘出的序列最后会写入 `evaluation/ic_timeseries.parquet`，保留逐个交易日的原始粒度，以下各项汇总都以此为基础。

# %%
IC_ROLLING_WINDOW = 63  # 一个季度的交易日数
BOOT_BOUNDS = ("ci_boot_lower", "ci_boot_upper")

leaders = sorted(ic_results, key=lambda name: abs(ic_results[name]["mean_ic"]), reverse=True)[:8]
# 计算区间时采用与上表相同的带宽。该函数接收一个期限参数，并将滞后阶数设为期限减一，因此传入的期限比所需的滞后阶数多一。这样，图和表就以两种方式呈现同一项校正。
ic_uncertainty = {
    feature: compute_ic_uncertainty(ic_timeseries[feature], horizon=HAC_MAXLAGS + 1, ic_col="ic")
    for feature in leaders
}
leader = leaders[0] if leaders else None
# 显示文字：平均信息系数绝对值最大的特征：`{leader}`
print(f"Largest absolute mean information coefficient: {leader}")


# %%
def interval_arms(features: list[str], lower: str, upper: str) -> dict:
    # 中文说明
    # 根据区间上下界生成非对称的 Plotly 误差条。
    """Asymmetric Plotly error bars from a pair of interval bounds."""
    return {
        "type": "data",
        "symmetric": False,
        "array": [
            ic_uncertainty[name][upper] - ic_uncertainty[name]["mean_ic"] for name in features
        ],
        "arrayminus": [
            ic_uncertainty[name]["mean_ic"] - ic_uncertainty[name][lower] for name in features
        ],
    }


# %%
if leader:
    leader_series = (
        ic_timeseries[leader]
        .sort(DATE_COL)
        .with_columns(pl.col("ic").rolling_mean(IC_ROLLING_WINDOW).alias("rolling"))
    )
    interval_features = list(reversed(leaders))
    interval_means = [ic_uncertainty[name]["mean_ic"] for name in interval_features]
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.58, 0.42],
        subplot_titles=(
            f"Session-by-session IC of {leader}, under its rolling mean",
            "Mean IC against three ways of bounding it",
        ),
        horizontal_spacing=0.18,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=leader_series[DATE_COL],
            y=leader_series["ic"],
            mode="lines",
            line={"color": COLORS["neutral"], "width": 0.6},
            opacity=0.45,
            name="Daily IC",
        ),
        row=1,
        col=1,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=leader_series[DATE_COL],
            y=leader_series["rolling"],
            mode="lines",
            line={"color": COLORS["blue"], "width": 2},
            name="Rolling mean over one quarter",
        ),
        row=1,
        col=1,
    )
    _ = fig.add_hline(
        y=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=1
    )
    _ = fig.add_trace(
        go.Scatter(
            x=interval_means,
            y=interval_features,
            mode="markers",
            marker={"color": COLORS["neutral"], "size": 1, "opacity": 0.0},
            error_x=interval_arms(interval_features, "ci_naive_lower", "ci_naive_upper")
            | {"color": GRAY_FILLS["tertiary"], "thickness": 11, "width": 0},
            name="Naive interval",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=interval_means,
            y=interval_features,
            mode="markers",
            marker={"color": COLORS["blue"], "size": 9},
            error_x=interval_arms(interval_features, "ci_hac_lower", "ci_hac_upper")
            | {"color": COLORS["blue"], "thickness": 1.5},
            name="Newey-West interval",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=[ic_uncertainty[name][bound] for name in interval_features for bound in BOOT_BOUNDS],
            y=[name for name in interval_features for _ in BOOT_BOUNDS],
            mode="markers",
            marker={"color": COLORS["copper"], "size": 8, "symbol": "line-ns-open"},
            name="Block-bootstrap bounds",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_vline(
        x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=2
    )
    # 显示文字：计入重叠的影响后，所有区间都变宽，几乎全部跨过零点
    fig.update_layout(
        title="Pricing the overlap widens every interval, and nearly all then cross zero",
        height=560,
        width=1150,
        margin={"l": 60, "r": 210},
        legend={"orientation": "h", "y": -0.2},
    )
    # 显示文字：横截面 Spearman IC
    fig.update_yaxes(title_text="Cross-sectional Spearman IC", row=1, col=1)
    # 显示文字：开发期交易日
    fig.update_xaxes(title_text="Development session", row=1, col=1)
    # 显示文字：平均 IC 及其 95% 区间
    fig.update_xaxes(title_text="Mean IC, 95% intervals", row=1, col=2)
    # 显示文字：图分左右两幅。左图的浅色曲线表示最强特征逐个交易日的信息系数，波动较大，范围约为负 0.8 至正 0.65。叠加的深色曲线表示一个季度的滚动均值，在开发窗口的大部分时间里与零相差不超过约 0.1，在 2020 年上半年一度降至约负 0.22。右图对八个特征分别用三种方式展示区间：浅色短条表示朴素区间，较长的细误差线表示 Newey-West 区间，线上的圆点标出均值，一对短刻线标出分块自助法区间的上下界。八个特征的 Newey-West 区间都比各自的朴素区间宽。八条误差线中有七条跨过零线，只有期限结构短端斜率的误差线未触及零线，但其分块自助法区间的刻线仍触及零线。
    show_plotly_with_alt(
        fig,
        "Two panels. On the left, the session-by-session information coefficient of the strongest "
        "feature as a pale noisy series spanning roughly minus 0.8 to plus 0.65, with a darker "
        "rolling quarterly mean drawn through it that stays within about 0.1 of zero for most of "
        "the development window and dips to about minus 0.22 during the first half of 2020. On "
        "the right, eight features each drawn three ways: a short pale block for the naive "
        "interval, a longer thin whisker with a dot at the mean for the Newey-West interval, and "
        "a pair of tick marks for the block-bootstrap bounds. The Newey-West whisker is wider "
        "than the naive block for every one of the eight. Seven of the eight whiskers cross the "
        "rule at zero; the near-term term-structure slope is the one that does not, and its "
        "block-bootstrap ticks reach zero even though its whisker stops short of it.",
    )

# %% [markdown]
# <a id="is-it-the-same-association-in-every-window-or-one-episode"></a>
#
# ### 关联在每个窗口都一致，还是只出现在某一段时期？
#
# 在整个开发窗口内，一个始终有效的特征与一个只在某段时间有效、随后反转的特征，可以得到相同的均值。前向滚动验证的各折可以区分这两种情况：每折的验证窗口都包含一段该折模型在拟合时从未见过的交易日，而一个含有信息的特征，其关联方向在各个窗口中应当一致。
#
# **符号一致率**是各折中平均信息系数与该特征总体估计值同号的折数占比。这里要以特征自身的方向为准：每个窗口都为负的特征，与每个窗口都为正的特征同样稳定。如果按均值*为正*的折数占比评分，所有具有反向预测能力的特征都会得零分，无论多么可靠也无法入选。`worst_fold_ic` 遵循相同规则，取各折中最不利于特征自身方向的信息系数。对负向特征，要取的是代数最大值，而非最小值。
#
# **各折的边界均来自同一处**，即阶段 04 用来确定哪些行属于样本外的生成器。这样，连接两侧的折标识含义一致，此处也只在验证窗口内衡量稳定性。前向滚动方案用早期交易日训练，因此验证窗口只覆盖开发窗口的后半段。第 2 节计算均值所涵盖的交易日比这些验证折更多，两者的结果不必完全一致。
#
# 本案例设定了两折，所以符号一致率只可能为零、二分之一或一。对两个数报告四分位数意义不大，因此图中直接展示各折的均值。配置中列出的一致率门槛实际上只有通过与否两种结果：两个窗口都与特征的总体方向一致，特征才能通过。仅用两折检验稳定性，证据很弱，下文也依此解读。

# %%
fold_windows = [(f["val_start"], f["val_end"]) for f in producer_folds]
for f in producer_folds:
    # 显示文字：第 `{f['fold']}` 折：拟合期为 `{f['train_start']}` 至 `{f['train_end']}`，验证期为 `{f['val_start']}` 至 `{f['val_end']}`
    print(
        f"fold {f['fold']}: fitted {f['train_start']} to {f['train_end']}, "
        f"validated {f['val_start']} to {f['val_end']}"
    )
if max(end for _, end in fold_windows) >= holdout_start_date:
    msg = "A validation fold ends at or after the holdout boundary"
    raise ValueError(msg)

fold_stats = {}
for feat in ic_results:
    fold_ics = []
    ts = ic_timeseries[feat]
    for fold_start, fold_end in fold_windows:
        fold_ic = ts.filter((pl.col(DATE_COL) >= fold_start) & (pl.col(DATE_COL) <= fold_end))
        if len(fold_ic) >= 5:
            fold_ics.append(float(fold_ic["ic"].mean()))

    if fold_ics:
        direction = 1.0 if (ic_results[feat]["mean_ic"] or 0.0) >= 0 else -1.0
        signed = [ic * direction for ic in fold_ics]
        fold_stats[feat] = {
            "n_folds": len(fold_ics),
            "sign_consistency": sum(1 for s in signed if s > 0) / len(fold_ics),
            "worst_fold_ic": fold_ics[int(np.argmin(signed))],
            "best_fold_ic": fold_ics[int(np.argmax(signed))],
            "median_fold_ic": float(np.median(fold_ics)),
            "fold_ics": fold_ics,
        }

n_consistent = sum(
    1 for stats in fold_stats.values() if stats["sign_consistency"] >= SIGN_CONSISTENCY_MIN
)
# 显示文字：有 `{n_consistent}` 个特征在两个验证窗口中的关联方向都与自身的总体方向一致，共有 `{len(fold_stats)}` 个特征接受了跨折评估。
print(
    f"Both validation windows agree with the feature's own direction for "
    f"{n_consistent} of the {len(fold_stats)} features scored across folds."
)

# %%
stability_features = [name for name in reversed(leaders) if name in fold_stats]
if stability_features:
    fig = go.Figure()
    _ = fig.add_trace(
        go.Scatter(
            x=[value for name in stability_features for value in fold_stats[name]["fold_ics"]],
            y=[name for name in stability_features for _ in fold_stats[name]["fold_ics"]],
            mode="markers",
            marker={"color": COLORS["neutral"], "size": 9, "opacity": 0.6},
            name="Fold mean IC",
        )
    )
    _ = fig.add_trace(
        go.Scatter(
            x=[fold_stats[name]["median_fold_ic"] for name in stability_features],
            y=stability_features,
            mode="markers",
            marker={"color": COLORS["blue"], "size": 13, "symbol": "diamond"},
            name="Median fold",
        )
    )
    _ = fig.add_trace(
        go.Scatter(
            x=[fold_stats[name]["worst_fold_ic"] for name in stability_features],
            y=stability_features,
            mode="markers",
            marker={
                "color": COLORS["negative"],
                "size": 12,
                "symbol": "x-thin",
                "line": {"width": 2, "color": COLORS["negative"]},
            },
            name="Least favorable fold",
        )
    )
    _ = fig.add_vline(x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"})
    # 显示文字：排名靠前的若干特征在两折中的 IC 符号相反
    # 显示文字：折内平均横截面 IC
    fig.update_layout(
        title="Several of the leading features reverse their IC sign between the two folds",
        xaxis_title="Mean cross-sectional IC within the fold",
        height=500,
        width=1000,
        margin={"l": 220},
        legend={"orientation": "h", "y": -0.18},
    )
    # 显示文字：八个特征各占一行，横轴表示折内平均信息系数，范围约为负 0.04 至正 0.03，零点处画有参考线。每行用普通标记标出两折各自的均值，用菱形标出两折均值的中位数，用叉号标出对该特征自身方向最不利的一折。八个特征中，有五个特征的两折均值分居零线两侧，叉号与菱形也因此分居零线两侧。这五个特征是三个动量特征、7 日隐含波动率和期限结构短端斜率。`rv_63` 和 `gk_vol_21` 的两折均值都为负，标记聚集在零线左侧。`mom_skip_recent` 的两折均值都为正。
    show_plotly_with_alt(
        fig,
        "Eight features, one row each, on an axis of mean information coefficient within a fold "
        "running from about minus 0.04 to plus 0.03 with a rule at zero. Each row carries the two "
        "fold means as plain markers, a diamond at the median fold and a cross at the fold "
        "furthest against the feature's own direction. For five of the eight - the three momentum "
        "columns, the 7-day implied volatility and the near-term term slope - the two fold means "
        "sit on opposite sides of zero, so the cross and the diamond straddle the rule. For "
        "`rv_63` and `gk_vol_21` both folds are negative and the markers bunch together left of "
        "zero. `mom_skip_recent` has both folds positive.",
    )

# %% [markdown]
# <a id="3-what-did-the-search-cost"></a>
#
# ## 3. 搜索付出了什么代价？
#
# **先明确搜索集合。** p 值回答的是“如果这个特征不含任何信息，观察到这样的结果有多意外”。要解读答案，就得知道对多少个特征提出了同一个问题：在固定的显著性水平下，只要检验的候选特征足够多，即使全都不含信息，也会仅仅因为检验次数多而有几个看似显著。因此，要在校正之前明确集合。它包括上方登记表各列中通过第 1 节筛查的所有列，涵盖已声明的特征族和条件波动率估计量。生成特征时不看标签，观察到相关性后也没有往登记表中增添任何特征。这里只针对主标签筛查，其他已声明的标签变体均未检验，因此不计入检验次数。
#
# **多重检验校正。** Benjamini-Hochberg 方法将 p 值排序，从最小的开始尽可能多地拒绝对应的原假设，同时将所拒绝的原假设中误拒比例的期望控制在预设的错误发现率以内。这比“完全没有假阳性”的保证要弱，却实用得多：它能随搜索规模调整，而在这么大的集合上，Bonferroni 式的界限会严到几乎筛不出任何特征。
#
# 下面输出三个计数，本节关注的是三者之差：若将每个交易日视为独立观测，有多少特征看似显著；计入标签重叠的影响后，还有多少显著；对整个集合同步检验进行校正后，又有多少仍然显著。
#
# **很少有特征通过，甚至无一通过，都是本案例的筛查结果，并不意味着筛查失效。** 隐含波动率预测一只股票未来的波动程度，并不指示涨跌方向。没有充分理由认为，仅凭隐含波动率水平就能对下周的股票收益率正确排序。这些特征组合起来能否发挥作用是另一个问题，本笔记本未作检验。

# %%
feature_names = list(ic_results.keys())
p_values = [ic_results[f]["p_value"] for f in feature_names]

fdr_result = benjamini_hochberg_fdr(p_values, alpha=FDR_ALPHA, return_details=True)

eval_summary = pl.DataFrame(
    {
        "feature": feature_names,
        "source": ["temporal" if f in temporal_cols else "financial" for f in feature_names],
        "ic_mean": [ic_results[f]["mean_ic"] for f in feature_names],
        "hac_se": [ic_results[f]["hac_se"] for f in feature_names],
        "hac_t": [ic_results[f]["t_stat"] for f in feature_names],
        "hac_p": p_values,
        "fdr_p": [float(p) for p in fdr_result["adjusted_p_values"]],
        "fdr_sig": [bool(r) for r in fdr_result["rejected"]],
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

# 未经校正的 p 值需要用未经校正的 t 统计量重新计算。估计器返回 Newey-West 校正后的 p 值和两种 t 统计量，因此下方比较所需的朴素检验结果要在这里算出，无法直接读取。
naive_p_values = [
    float(2 * student_t.sf(abs(ic_results[f]["naive_t_stat"]), df=ic_results[f]["n_periods"] - 1))
    for f in feature_names
]
n_searched = len(feature_names)
expected_false_positives = FDR_ALPHA * n_searched

n_significant_naive = sum(1 for p in naive_p_values if p < FDR_ALPHA)
n_significant_hac = sum(1 for p in p_values if p < FDR_ALPHA)
n_significant_fdr = int(fdr_result["n_rejected"])


def inflation(naive_count: int, adjusted_count: int) -> str:
    # 中文说明
    # 未经校正的计数是校正后计数的多少倍。
    #
    # 如果校正后没有拒绝任何原假设，该比值就无定义。把零分母换成一，会在本来不存在有限比值的地方报告一个有限值，而读者无法分辨这是替换所得还是实际测得。
    """How much the unadjusted count overstates the adjusted one.

    Undefined when the adjustment rejects nothing: substituting one for a zero
    denominator reports a finite ratio where none exists, and the reader cannot
    tell the substitution from a measurement.
    """
    if adjusted_count == 0:
        return "undefined (the adjustment rejected nothing)"
    return f"{naive_count / adjusted_count:.2f}x"


median_hac_se = float(np.median([ic_results[f]["hac_se"] for f in feature_names] or [float("nan")]))
largest_abs_ic = max((abs(ic_results[f]["mean_ic"]) for f in feature_names), default=float("nan"))

# 显示文字：搜索集合：`{n_searched}` 个特征可计算其与 `{label_col}` 的 IC。
print(f"Searched set: {n_searched} features with a computable IC on {label_col}.")
# 显示文字：在 `{FDR_ALPHA:.0%}` 的显著性水平下检验这么多特征，即使均无真实关联，预计也会得到 `{expected_false_positives:.1f}` 个看似显著的结果。
print(
    f"Testing that many at {FDR_ALPHA:.0%} would produce "
    f"{expected_false_positives:.1f} apparent discoveries with nothing behind them."
)
# 显示文字：将各交易日视为独立观测时显著的特征数：`{n_significant_naive}`
print(f"  Significant treating sessions as independent: {n_significant_naive}")
# 显示文字：经 Newey-West 校正后显著的特征数：                 `{n_significant_hac}`
print(f"  Significant after Newey-West:                 {n_significant_hac}")
# 显示文字：经 Benjamini-Hochberg 校正后显著的特征数：         `{n_significant_fdr}`
print(f"  Significant after Benjamini-Hochberg:         {n_significant_fdr}")
# 显示文字：以独立性假设计数会高估显著特征数：相对于 Newey-West 校正后计数的倍数为 `{inflation(n_significant_naive, n_significant_hac)}`，相对于 Benjamini-Hochberg 校正后计数的倍数为 `{inflation(n_significant_naive, n_significant_fdr)}`。
print(
    f"The independent count overstates the Newey-West one by "
    f"{inflation(n_significant_naive, n_significant_hac)}, and the "
    f"Benjamini-Hochberg one by {inflation(n_significant_naive, n_significant_fdr)}."
)
# 显示文字：集合中平均 IC 的最大绝对值：`{largest_abs_ic:.4f}`
print(f"\nLargest absolute mean IC in the set: {largest_abs_ic:.4f}")
# 显示文字：各特征平均 IC 的 Newey-West 标准误中位数为 `{median_hac_se:.4f}`。第二条入选路径采用的效应量下限 `{IC_THRESHOLD}` 应与这个数对照解读：该下限低于典型标准误，因此达到下限比达到显著异于零的要求更宽松。
print(
    f"Median Newey-West standard error of a mean IC: {median_hac_se:.4f}. The "
    f"effect-size floor the second promotion arm uses, {IC_THRESHOLD}, is read against "
    f"that: it sits below the typical standard error, so clearing it is a weaker "
    f"requirement than being distinguishable from zero."
)

# %% [markdown] tags=["results"]
# **两次校正后还剩下什么。** 把每个交易日视为独立观测，会让少数特征看起来显著。计入五个交易日的标签窗口相互重叠的影响后，只有一个特征仍显著。因为如果某个特征的相关性来自某一段连续的交易日，支撑这种相关性的有效独立观测数就远少于交易日数。再对整个搜索集合做错误发现率校正，最后一个特征也被排除，因此这里没有特征通过校正。
#
# 上方的区间图逐个特征展示了同样的结果，也说明了为什么要绘出三种区间。期限结构短端斜率是唯一一个 Newey-West 区间仍排除零的候选特征，但不预设方差公式或分布的区块自助法给出的区间仍触及零点。两种校正对同一均值给出不同判断，提示读者这个结果尚无定论，不能视为一项发现。
#
# 上方列出了面板内平均信息系数的最大绝对值，即便是对应的这个特征，其 Newey-West 区间也包含零。这是对股票周收益率做单变量筛查所得结果的如实解读。也正因此，第 6 节探索性路径采用的效应量下限只能理解为对效应大小的最低要求，不能视为效应存在的证据。

# %% [markdown]
# <a id="which-features-rank-highest-and-what-the-adjustment-does-to-them"></a>
#
# ### 哪些特征排名最高，校正对它们有何影响？
#
# 左图按平均信息系数的绝对值排列领先特征，并用颜色区分各特征是否通过错误发现率校正。右图针对搜索集合中的每个特征，将 Newey-West t 统计量与未经校正的 t 统计量对照绘制。点落在对角虚线上，表示该特征在各交易日提供的信息相互独立；点偏离虚线向零收缩，则表示该特征看似显著是因为相邻的五日收益率相互重叠，而非相关性本身足够强。由于特征名称很多，若用竖向条形图，即使旋转轴标签也难以辨认，因此采用水平条形图。

# %%
RANKED_FEATURES = 25
top = eval_summary.head(min(RANKED_FEATURES, len(eval_summary))).reverse()

fig = make_subplots(
    rows=1,
    cols=2,
    column_widths=[0.52, 0.48],
    subplot_titles=[
        "Mean IC of the leading features",
        "Newey-West against unadjusted t-statistics",
    ],
    horizontal_spacing=0.2,
)
for cleared, color, name in (
    (True, COLORS["blue"], "Cleared BH-FDR"),
    (False, COLORS["amber"], "Did not clear"),
):
    arm = top.filter(pl.col("fdr_sig").fill_null(False) == cleared)
    if not len(arm):
        continue
    _ = fig.add_trace(
        go.Bar(
            x=arm["ic_mean"].to_list(),
            y=arm["feature"].to_list(),
            orientation="h",
            marker_color=color,
            name=name,
        ),
        row=1,
        col=1,
    )
_ = fig.add_vline(
    x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=1
)

max_t = (
    max(
        eval_summary["naive_t"].cast(pl.Float64, strict=False).abs().max() or 1.0,
        eval_summary["hac_t"].cast(pl.Float64, strict=False).abs().max() or 1.0,
    )
    * 1.1
)
_ = fig.add_trace(
    go.Scatter(
        x=[-max_t, max_t],
        y=[-max_t, max_t],
        mode="lines",
        line={"dash": "dash", "color": COLORS["neutral"], "width": 1},
        showlegend=False,
    ),
    row=1,
    col=2,
)
for cleared, color, name in (
    (True, COLORS["blue"], "Cleared BH-FDR"),
    (False, COLORS["amber"], "Did not clear"),
):
    arm = eval_summary.filter(pl.col("fdr_sig").fill_null(False) == cleared)
    if not len(arm):
        continue
    _ = fig.add_trace(
        go.Scatter(
            x=arm["naive_t"].to_list(),
            y=arm["hac_t"].to_list(),
            mode="markers",
            marker={"color": color, "size": 8, "opacity": 0.85},
            text=arm["feature"].to_list(),
            name=name,
            showlegend=False,
        ),
        row=1,
        col=2,
    )
# 显示文字：计入五日收益率的重叠后，t 统计量向零收缩
fig.update_layout(
    title="Overlapping five-session returns pull the t-statistics toward zero",
    height=620,
    width=1150,
    margin={"l": 210},
    legend={"orientation": "h", "y": -0.14},
)
# 排名按结果分成两个绘图序列，因此必须重新指定 y 轴的排列顺序，否则类别会按绘图序列排列，图中原本要展示的排名就会被打乱。
fig.update_yaxes(categoryorder="array", categoryarray=top["feature"].to_list(), row=1, col=1)
# 显示文字：平均横截面 Spearman IC
fig.update_xaxes(title_text="Mean cross-sectional Spearman IC", row=1, col=1)
# 显示文字：未经校正的 t 值
fig.update_xaxes(title_text="Unadjusted t", row=1, col=2)
# 显示文字：Newey-West 校正后的 t 值
fig.update_yaxes(title_text="Newey-West t", row=1, col=2)
# 显示文字：图分左右两幅。左图用水平条形表示排名靠前的特征的平均信息系数，按绝对值排序，范围约为负 0.014 至正 0.011。各期限的动量特征和已实现波动率特征的平均信息系数为负，期限结构短端斜率、跳过最近一个月的动量和偏斜比率的平均信息系数为正。所有条形均使用表示未通过错误发现率校正的颜色。右图比较搜索集合中每个特征的 Newey-West t 统计量与未经校正的 t 统计量，对角虚线表示两者相等。各点大体沿对角线分布，校正后的统计量几乎都更接近零。未经校正的统计量绝对值最大时，收缩幅度也最大：未经校正的 t 值约为负 2.7 时，校正后约为负 1.6，约为正 3.5 时，校正后约为正 2.2。三十六个点中有四个在校正后反而远离零点，它们未经校正的 t 值都很小。只有一个点偏离对角线的幅度明显可见，其 t 值从接近正 0.8 升至约正 1.1。
show_plotly_with_alt(
    fig,
    "Two panels. On the left, horizontal bars of mean information coefficient for the leading "
    "features, ordered by absolute size, spanning about minus 0.014 to plus 0.011; the momentum "
    "horizons and the realized volatility columns run negative and the near-term term slope, "
    "skip-month momentum and the skew ratio run positive. Every bar is drawn in the colour the "
    "chart uses for a feature that did not clear the false-discovery adjustment. On the right, "
    "the Newey-West t-statistic against its unadjusted twin for every feature in the searched "
    "set, with a dashed diagonal for equality. The points follow the diagonal in direction and "
    "lie inside it almost everywhere, and the contraction is largest where the unadjusted "
    "statistic is largest: an unadjusted t of about minus 2.7 maps to about minus 1.6, and one "
    "of about plus 3.5 to about plus 2.2. Four of the thirty-six move the other way, every one "
    "of them with a small unadjusted t, and only one is far enough from the diagonal to see - a "
    "point near plus 0.8 that rises to about plus 1.1.",
)

# %% [markdown]
# <a id="4-is-the-relationship-the-shape-a-ranking-can-use"></a>
#
# ## 4. 这种关系的形态适合用来排序吗？
#
# 相关系数能说明排序平均而言是对的，却不能说明这种关系是否平滑。本案例的策略对股票排序并持有两端的股票，因此需要看到平均收益率从最低组到最高组逐步变化，而不能只靠一个极端组贡献全部差异、中间各组却几乎持平。这里的**单调性**是分位组的序位与其平均收益率之间的秩相关系数：各组完全按序排列时为一，组别顺序不提供信息时为零，反向排列时为负。
#
# **在每个交易日内分组，不合并整个样本分组。** 每个交易日都按特征值对当天有报价的股票排序，并等分为五组。如果改用整个开发窗口的一套分界点，那么在全市场隐含波动率都较高的某一天，当天所有股票都有可能被分到最高组。这样一来，分组收益曲线就会混淆“这只股票今天相对同类股票偏高”和“这段时期整体波动率偏高”，而与之并列的相关系数完全是在单个交易日内计算的。两个诊断指标看似相互印证，实际回答的却是不同的问题。
#
# **平均分两次计算，先后顺序很重要。** 先在一个交易日内对同组股票取平均，再对各交易日取平均。这样，有四百只股票报价的交易日与只有四十只股票报价的交易日权重完全相同。如果将组内所有股票在各交易日的观测一次性平均，分组收益就会按当天横截面恰好包含的股票数量加权。这样得到的结果既不代表逐日再平衡的投资组合所获得的收益，也不对应旁边的相关系数所衡量的关系。这里纳入交易日的条件与计算相关系数时相同，因此两项指标描述的是同一批交易日。

# %%
top_features_for_shape = eval_summary.filter(pl.col("fdr_sig").fill_null(False))[
    "feature"
].to_list()[:15]
if not top_features_for_shape:
    top_features_for_shape = eval_summary.head(10)["feature"].to_list()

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
    if profile is None or profile.periods_used < MIN_SESSIONS_FOR_INFERENCE:
        continue
    quantile_spreads[feat] = {"q_means": profile.means, "spread": profile.spread}
    monotonicity_scores[feat] = profile.monotonicity

# 显示文字：已为 `{len(quantile_spreads)}` 个特征生成分位组收益曲线。
print(f"Quantile profile built for {len(quantile_spreads)} features.")

# %%
if quantile_spreads:
    n_show = min(6, len(quantile_spreads))
    feats_to_show = list(quantile_spreads.keys())[:n_show]
    n_rows_fig = (n_show + 2) // 3
    fig = make_subplots(
        rows=n_rows_fig,
        cols=3,
        subplot_titles=feats_to_show,
        vertical_spacing=0.22,
    )
    for idx, feat in enumerate(feats_to_show):
        r, c = divmod(idx, 3)
        q_means = quantile_spreads[feat]["q_means"]
        _ = fig.add_trace(
            go.Bar(
                x=[f"Q{i + 1}" for i in range(len(q_means))],
                y=q_means,
                marker_color=COLORS["blue"],
                showlegend=False,
                text=[f"{m:.4f}" for m in q_means],
                textposition="outside",
            ),
            row=r + 1,
            col=c + 1,
        )
    # 显示文字：动量特征的分组收益递减，期限结构斜率的分组收益递增，其余特征在 Q1 之后基本持平
    fig.update_layout(
        title="Momentum descends, the term slope ascends, the rest are flat past Q1",
        height=270 * n_rows_fig + 90,
        width=980,
    )
    # 显示文字：平均远期收益率
    fig.update_yaxes(title_text="Mean forward return", col=1)
    # 显示文字：六幅小条形图各对应一个特征，展示在各交易日内划分的五个分位组的平均远期收益率。三个动量特征的分组收益从 Q1 到 Q5 总体下降，其中 `mom_5d` 的下降最为连贯，从约 0.0035 降至 0.0010；两个 21 日动量特征在 Q4 略有回升，随后在 Q5 降至约 0.0012。`term_slope_near_atm` 的走势相反，从 Q1 的约 0.0017 升至 Q5 的约 0.0031。`rv_63` 和 `gk_vol_21` 均在 Q1 取得最高的组均值，分别约为 0.0026 和 0.0025；其余四组之间的差距都在约 0.0003 以内，没有明显次序。
    show_plotly_with_alt(
        fig,
        "Six small bar charts, one per feature, each showing the mean forward return of five "
        "quantile groups formed within each session. The three momentum panels descend from Q1 "
        "to Q5, `mom_5d` most cleanly from about 0.0035 to 0.0010 and the two 21-day panels with "
        "a small rise at Q4 before dropping to about 0.0012 at Q5. `term_slope_near_atm` runs the "
        "other way, rising from about 0.0017 at Q1 to about 0.0031 at Q5. `rv_63` and `gk_vol_21` "
        "have their highest group at Q1, about 0.0026 and 0.0025, and the remaining four groups "
        "sit within about 0.0003 of each other with no order among them.",
    )
    # 显示文字：最高组与最低组的收益率之差，以及五个分位组收益率的单调程度：
    print("Top group minus bottom group, and how ordered the five groups are:")
    for feat in feats_to_show:
        # 显示文字：`{feat:28s}` 收益率差=`{quantile_spreads[feat]['spread']:+.5f}`  单调性=`{monotonicity_scores[feat]:+.2f}`
        print(
            f"  {feat:28s} spread={quantile_spreads[feat]['spread']:+.5f}"
            f"  monotonicity={monotonicity_scores[feat]:+.2f}"
        )

# %% [markdown]
# <a id="5-which-candidates-are-the-same-evidence-twice"></a>
#
# ## 5. 哪些候选特征重复提供了同一份证据？
#
# 从同一个期权曲面和同一条价格序列构造出几十个特征，并不等于有了几十份独立证据。如果两列的秩相关性足够高，它们就是两个名称下的同一种排序。把两列都算进去，会夸大搜索的实际广度；将两列同时输入线性模型，模型也无法区分两者各自的贡献。本节找出这样的特征对，将它们归组，再从每组挑选一个成员代表其余成员。成为组代表并不意味着该特征就能入选，它仍须在下文的筛查中接受单独判定。这里也不会从模型训练所用的矩阵中移除任何列。
#
# **有一个特征族因其构造方式而与其他特征族冗余，读图前值得先弄清是哪一个。** 登记表中列出了八个排名特征列，每列都表示某个原始水平值在决策日当天的横截面百分位排名。在同一天内，百分位排名是原始值的单调变换，因此两者在任何交易日对股票给出的排序都相同，秩相关系数恰好为一。由于向模型输入原始水平值与输入百分位排名会使模型表现不同，两列都保留在矩阵中。但只考察排序的筛查无法区分它们，也不应把它们算作两份独立证据。
#
# **先在每个交易日内计算相关系数，再对各日取平均**，做法与上文的信息系数和分位组收益曲线一致。若把所有股票在所有交易日的观测合在一起排序，只求一个总体相关系数，回答的就是另一个问题：如果两个特征在某个波动剧烈的月份都上升，那么不管它们在任意一天对股票的排序是否相同，在合并样本中都会表现出同向变动，而本次筛查看的是当天的排序。
#
# 计算相关系数之前，先对每列按当日有报价的股票做横截面排名，因此衡量的是两种排序有多一致，而非两个水平值有多同步。如果一对特征覆盖的股票不同（覆盖率刚达到下限也能通过筛查），就先在每列各自有值的股票中排名，再用两列都有值的股票计算相关系数。
#
# 计算时只抽取部分开发期交易日，这已足以给特征对排序，也能将计算量控制在读者可以自行复算的范围内。

# %%
sample_step = max(1, n_dates // 200)
sample_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]

session_matrices = []
for dt in sample_dates:
    cross_section = eval_panel.filter(pl.col(DATE_COL) == dt).select(cs_features)
    if cross_section.height < MIN_CROSS_SECTION:
        continue
    ranked = cross_section.with_columns(pl.col(c).rank().alias(c) for c in cs_features)
    masked = np.ma.masked_invalid(ranked.to_numpy().astype(float))
    session_matrices.append(np.ma.corrcoef(masked, rowvar=False).filled(np.nan))

corr_matrix = np.nanmean(np.stack(session_matrices), axis=0)

high_corr_pairs = []
for i in range(len(cs_features)):
    for j in range(i + 1, len(cs_features)):
        rho = corr_matrix[i, j]
        if np.isfinite(rho) and abs(rho) > REDUNDANCY_CUT:
            high_corr_pairs.append((cs_features[i], cs_features[j], float(rho)))

# 显示文字：实际用于求平均的抽样交易日有 `{len(session_matrices)}` 个，共抽取 `{len(sample_dates)}` 个交易日。
print(f"Averaged over {len(session_matrices)} sampled sessions of {len(sample_dates)}.")
# 显示文字：交易日内秩相关系数的均值满足 |均值| 大于 `{REDUNDANCY_CUT}` 的特征对数：`{len(high_corr_pairs)}`
print(
    f"Pairs whose mean within-session |rank correlation| exceeds {REDUNDANCY_CUT}: "
    f"{len(high_corr_pairs)}"
)

# %% [markdown]
# <a id="one-feature-stands-for-each-group"></a>
#
# ### 每组由一个特征代表
#
# 冗余具有传递性：如果 A 与 B 重复，B 与 C 重复，那么即使 A 与 C 之间的相关性没有直接超过阈值，三者也归为一组。因此，先把彼此相连的特征对合并成组，再按第 8 章的去重准则从每组选择一个成员：优先选择各折信息系数中位数的绝对值最大的特征，如有并列，再选折间离散程度最小的特征。顺序很重要：先看效应大小，因为一个始终不含信息的特征，即便很稳定，也不值得优先于一个含有一些信息但稳定性稍差的特征保留。
#
# 没有各折统计量的特征无法按这一准则比较，因此保留在组内，排在末位。

# %%
fdr_sig_set = set(eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list())
group_of = {feature: feature for feature in evaluable_features}


def group_root(feature: str) -> str:
    # 中文说明
    # 特征当前所在连通组的标签。
    """The label of the connected group a feature currently sits in."""
    while group_of[feature] != feature:
        group_of[feature] = group_of[group_of[feature]]
        feature = group_of[feature]
    return feature


def selection_key(feature: str) -> tuple[float, float]:
    # 中文说明
    # 组内排序：先按各折 IC 中位数的绝对值从大到小排序，并列时优先选择折间离散程度最小的特征。
    """Rank within a group: largest median fold IC first, then tightest spread."""
    stats = fold_stats.get(feature)
    if not stats:
        return (-1.0, 0.0)
    return (abs(stats["median_fold_ic"]), -float(np.std(stats["fold_ics"], ddof=0)))


for left, right, _ in high_corr_pairs:
    left_root, right_root = group_root(left), group_root(right)
    if left_root != right_root:
        group_of[left_root] = right_root

groups = {}
for feature in evaluable_features:
    groups.setdefault(group_root(feature), []).append(feature)

represented_by = {}
for members in groups.values():
    chosen = max(members, key=selection_key)
    for member in members:
        represented_by[member] = chosen

redundant_groups = {name: members for name, members in groups.items() if len(members) > 1}
# 显示文字：筛查后的 `{len(evaluable_features)}` 个特征可归为 `{len(groups)}` 种不同的排序，其中 `{len(redundant_groups)}` 种对应多个特征。
print(
    f"The {len(evaluable_features)} screened features reduce to {len(groups)} distinct "
    f"orderings, of which {len(redundant_groups)} hold more than one feature."
)

representative_rows = []
for members in redundant_groups.values():
    chosen = represented_by[members[0]]
    stats = fold_stats.get(chosen, {})
    representative_rows.append(
        {
            "stands for": chosen,
            "members": len(members),
            "median fold IC": round(stats.get("median_fold_ic", float("nan")), 4),
            "spread across folds": round(float(np.std(stats.get("fold_ics", [0.0]), ddof=0)), 4),
            "dropped for it": ", ".join(sorted(m for m in members if m != chosen)),
        }
    )

representatives = (
    pl.DataFrame(representative_rows).sort("members", descending=True)
    if representative_rows
    else pl.DataFrame(schema={"stands for": pl.String, "members": pl.Int64})
)
representatives

# %% [markdown]
# <a id="the-strongest-redundant-pairs"></a>
#
# ### 冗余程度最高的特征对
#
# 这里按相关强度列出特征对，而不展示完整矩阵。要回答的问题是，哪两个候选特征重复提供了同一份证据。特征这么多，只有读者还能看清刻度标签时，热力图才能回答这个问题。每根条形都标出两个特征的名称及其各自所属的特征族，并用星号标明其中哪个特征是所在组的代表。这样便能区分同族特征对与跨族特征对，而逐个特征族筛选恰恰会漏掉后者。

# %%
RANKED_PAIRS = 20
if high_corr_pairs:
    ranked = sorted(high_corr_pairs, key=lambda pair: abs(pair[2]), reverse=True)[:RANKED_PAIRS]

    def pair_member(name: str) -> str:
        # 中文说明
        # 标出成员名称及其所属特征族，若为组代表则加星号。
        """Name a member with its family, starred when it stands for its group."""
        star = "*" if represented_by.get(name) == name else ""
        return f"{name}{star} ({families.get(name, 'unassigned')})"

    pair_labels = [f"{pair_member(left)}  <->  {pair_member(right)}" for left, right, _ in ranked]
    pair_values = [value for _, _, value in ranked]
    cross_family = sum(families.get(left) != families.get(right) for left, right, _ in ranked)
    fig = go.Figure(
        go.Bar(
            x=list(reversed(pair_values)),
            y=list(reversed(pair_labels)),
            orientation="h",
            marker_color=[
                COLORS["blue"] if value > 0 else COLORS["copper"] for value in reversed(pair_values)
            ],
            text=[f"{value:+.2f}" for value in reversed(pair_values)],
            textposition="inside",
        )
    )
    # 显示文字：在每个交易日内，各排名列与其来源列给出的排序相同
    # 显示文字：交易日内 Spearman 秩相关系数的均值；* 表示该组的代表特征
    fig.update_layout(
        title="Within a session, each ranked column carries its source column's ordering",
        xaxis_title=(
            "Mean within-session Spearman rank correlation; "
            "* marks the feature standing for its group"
        ),
        height=640,
        width=1150,
        margin={"l": 480},
        showlegend=False,
    )
    # 显示文字：二十根水平条形各代表一对冗余特征，横轴为交易日内秩相关系数的均值，范围从零到一。每根条形都标注两个特征及其各自所属的特征族，星号标明所在组的代表。相关性最强的八对都恰好为 +1.00，每一对都由一个水平值列及据此计算的横截面排名列组成。再往下，相关系数缓慢降至 0.96、0.95 和 0.94，对应不同期限的隐含波动率之间的配对，以及 63 个交易日收益率与其风险调整值的配对。最后四对的相关系数为 0.86 或 0.84，都涉及 7 日隐含波动率。所有条形均为正值。
    show_plotly_with_alt(
        fig,
        "Twenty horizontal bars, one per redundant pair, on an axis of mean within-session rank "
        "correlation running from zero to one. Each is labelled with both members and the family "
        "each belongs to, and an asterisk marks the member standing for its group. The eight "
        "strongest all sit at exactly plus 1.00 and every one of them pairs a level column with "
        "the cross-sectional rank taken from it. Below them the correlations fall slowly through "
        "0.96, 0.95 and 0.94 - implied volatility maturities against each other, and the "
        "63-session return against its risk-adjusted twin - and the last four sit at 0.86 and "
        "0.84, all involving the 7-day implied volatility. Every bar is positive.",
    )
    # 显示文字：相关性最强的 `{len(ranked)}` 对特征中，有 `{cross_family}` 对横跨两个特征族
    print(f"Of the {len(ranked)} strongest pairs, {cross_family} span two families")

# %% [markdown]
# <a id="how-the-families-compare"></a>
#
# ### 各特征族的表现如何？
#
# 登记表按构造候选特征所用的数据及其旨在捕捉的信息分组，接下来自然要问，是否有哪个特征族优于其他特征族。对每个特征先求平均信息系数的绝对值，再在族内取平均，所得结果用条形表示。每根条形上都标有参与计算的特征数，因为只对一个特征求得的均值不足以说明整个特征族的表现。

# %%
family_rows = []
for fam in sorted(set(families.values())):
    ics = [
        ic_results[f]["mean_ic"]
        for f in ic_results
        if families.get(f) == fam and ic_results[f]["mean_ic"] is not None
    ]
    if not ics:
        continue
    family_rows.append(
        {
            "family": fam,
            "n": len(ics),
            "avg_abs_ic": float(np.mean([abs(ic) for ic in ics])),
            "n_fdr_sig": sum(1 for f in ic_results if families.get(f) == fam and f in fdr_sig_set),
        }
    )
if family_rows:
    fam_df = pl.DataFrame(family_rows).sort("avg_abs_ic")
    fig = go.Figure(
        go.Bar(
            x=fam_df["avg_abs_ic"].to_list(),
            y=fam_df["family"].to_list(),
            orientation="h",
            marker_color=COLORS["blue"],
            text=[f"{n} feature{'s' if n != 1 else ''}" for n in fam_df["n"].to_list()],
            textposition="outside",
            cliponaxis=False,
        )
    )
    # 显示文字：三个特征族并列居首，其余特征族依次下降，最低约为最高的六分之一
    # 显示文字：各特征平均信息系数绝对值的族内均值
    fig.update_layout(
        title="Three families tie at the top and the rest fall away by a factor of six",
        xaxis_title="Mean absolute information coefficient within the family",
        height=420,
        width=1050,
        margin={"l": 230, "r": 180},
        showlegend=False,
    )
    # 显示文字：图中有九个横条，每个横条代表一个特征族，表示该族各特征的平均信息系数取绝对值后的均值，并标出参与计算的特征数。已实现波动率、隐含波动率水平和股票动量位居前三，均值都在 0.0089 附近，彼此相差不超过约 0.0002，分别基于五个、四个和七个特征。偏斜与期限结构特征族、横截面排名特征族紧随其后，均值分别约为 0.0060 和 0.0052。隐含波动率动态和条件波动率的均值分别约为 0.0037 和 0.0034，各基于三个特征。波动率曲面质量和方差风险溢价的均值最低，分别约为 0.0019 和 0.0014，各自都只有一个特征。
    show_plotly_with_alt(
        fig,
        "Nine horizontal bars, one per feature family, of mean absolute information coefficient "
        "within the family, each labelled with how many features stand behind the average. "
        "Realized volatility, implied volatility level and equity momentum are the top three and "
        "are within about 0.0002 of each other near 0.0089, on five, four and seven features. "
        "Skew and term structure and the cross-sectional ranks follow at about 0.0060 and 0.0052. "
        "Implied volatility dynamics and conditional volatility sit near 0.0037 and 0.0034, both "
        "on three features. Surface quality and the variance risk premium are lowest at about "
        "0.0019 and 0.0014, and each rests on a single feature.",
    )

# %% [markdown]
# <a id="6-one-decision-per-feature"></a>
#
# ## 6. 为每个特征作出一项判定
#
# 这里采用本书表 7.2 的规则。每个特征都会得到三个标签之一，旁边列出判定依据，供读者复核，无须照单全收。
#
# | 判定 | 标准 | 路径 |
# |----------|----------|-----|
# | **PROCEED** | 通过错误发现率校正 | 确认 |
# | **PROCEED** | 两折的平均信息系数均与该特征的总体平均信息系数同号，且总体平均信息系数的绝对值达到效应量下限 | 探索 |
# | **STOP** | 未达到第 1 节的覆盖率或陈旧率要求 | - |
# | **REVISE** | 其余所有情况，包括同一交易日对所有股票取值相同的列 | - |
#
# **有两条入选路径，解读后续结果时要始终区分两者。** 第一条是确认路径：对事先声明的整个搜索范围进行校正后，该特征仍然显著。第二条是本书 §7.4 所说的探索路径：它依据各折方向的一致性和效应量决定是否入选，不要求统计显著，以免用较短的历史数据筛选后一个候选也留不下。经这条路径入选的特征尚未得到任何确认。满足任一条件即可入选，因此入选数可以超过通过校正的特征数。判定记录表的 `note` 列注明了入选路径，解读入选结果时忽略这一列，就会把两种不同的结论混为一谈。
#
# `monotonicity` 作为证据写入判定记录表，判定规则不使用这一项。

# %%
triage = {}
for feat in all_feature_cols:
    if not correctness[feat]:
        triage[feat] = ("STOP", "correctness_fail")
        continue

    if feat in date_level_features:
        triage[feat] = ("REVISE", "date_level_feature")
        continue

    if feat not in ic_results:
        triage[feat] = ("REVISE", "insufficient_data")
        continue

    is_fdr_sig = feat in fdr_sig_set
    sign_con = fold_stats.get(feat, {}).get("sign_consistency", 0)
    abs_ic = abs(ic_results[feat]["mean_ic"])

    if is_fdr_sig:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif sign_con >= SIGN_CONSISTENCY_MIN and abs_ic >= IC_THRESHOLD:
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
        row["fdr_p"] = float(match["fdr_p"][0])
        row["fdr_sig"] = bool(match["fdr_sig"][0])
    ledger_rows.append(row)

triage_ledger = pl.DataFrame(ledger_rows).sort(["decision", "feature"])
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")
# 显示文字：特征判定记录表已写入 `{display_path(EVAL_DIR / 'triage_ledger.parquet')}`
print(f"Triage ledger written to {display_path(EVAL_DIR / 'triage_ledger.parquet')}")

ic_ts_all = pl.concat(
    [ts.with_columns(pl.lit(feat).alias("feature")) for feat, ts in ic_timeseries.items()]
)
ic_ts_all.write_parquet(EVAL_DIR / "ic_timeseries.parquet")
# 显示文字：逐交易日信息系数已写入 `{display_path(EVAL_DIR / 'ic_timeseries.parquet')}`（`{len(ic_ts_all):,}` 行）
print(
    f"Per-session information coefficients written to "
    f"{display_path(EVAL_DIR / 'ic_timeseries.parquet')} ({len(ic_ts_all):,} rows)"
)

# %%
proceed_features = sorted(f for f, (d, _) in triage.items() if d == "PROCEED")
revise_features = [f for f, (d, _) in triage.items() if d == "REVISE"]
stop_features = [f for f, (d, _) in triage.items() if d == "STOP"]

# 显示文字：PROCEED `{len(proceed_features)}` 个，REVISE `{len(revise_features)}` 个，STOP `{len(stop_features)}` 个，共 `{len(all_feature_cols)}` 个候选特征。
print(
    f"PROCEED {len(proceed_features)}, REVISE {len(revise_features)}, "
    f"STOP {len(stop_features)}, out of {len(all_feature_cols)} candidates."
)
triage_ledger.group_by(["decision", "note"]).len().sort("len", descending=True)

# %% [markdown]
# <a id="what-the-search-kept-stage-by-stage"></a>
#
# ### 搜索在各阶段保留了哪些特征
#
# 图中展示了搜索范围、通过各阶段的特征数，以及两条入选路径各自选出了多少特征。采用图形而非打印数值，是为了让读者比较相邻横条之间的降幅。将两条路径分开显示，也能看出这条满足任一条件即可入选的规则在实践中如何起作用。

# %%
arm_counts = {
    note: len([f for f, (d, n) in triage.items() if d == "PROCEED" and n == note])
    for note in ("fdr_significant", "stable_and_above_threshold")
}
funnel_stages = [
    ("Candidates in the register", len(all_feature_cols), COLORS["blue"]),
    ("Cleared coverage and staleness", n_pass, COLORS["blue"]),
    ("Rankable, so scored across sessions", n_searched, COLORS["blue"]),
    ("Cleared the false-discovery adjustment", n_significant_fdr, COLORS["blue"]),
    ("Promoted on the confirmation arm", arm_counts["fdr_significant"], COLORS["copper"]),
    (
        "Promoted on the exploration arm",
        arm_counts["stable_and_above_threshold"],
        COLORS["copper"],
    ),
]
fig = go.Figure(
    go.Bar(
        x=[count for _, count, _ in funnel_stages],
        y=[stage for stage, _, _ in funnel_stages],
        orientation="h",
        marker_color=[color for _, _, color in funnel_stages],
        text=[str(count) for _, count, _ in funnel_stages],
        textposition="outside",
    )
)
# 显示文字：所有入选特征均来自探索路径，无一通过错误发现率校正
# 显示文字：特征数
fig.update_layout(
    title="Every promotion here comes from the exploration arm, not the adjustment",
    xaxis_title="Features",
    height=460,
    width=1000,
    margin={"l": 260, "r": 80},
    showlegend=False,
)
fig.update_yaxes(autorange="reversed")
# 显示文字：六个横条从上到下构成漏斗图，每个横条都标有特征数。登记表中有 48 个候选特征，其中 36 个通过覆盖率和陈旧率筛选。这 36 个特征都可以对股票排序，因此都接受了逐交易日评估。没有特征通过错误发现率校正，所以表示通过校正的横条和下方表示确认路径的横条计数都为零，看不到条形。最后一个横条用第二种颜色表示探索路径，计数为 13。本笔记本中所有入选特征都计入最后这个横条。
show_plotly_with_alt(
    fig,
    "Six horizontal bars reading down as a funnel, each labelled with its count. The register "
    "carries 48 candidates; 36 clear coverage and staleness; the same 36 are rankable and are "
    "scored across sessions; none clears the false-discovery adjustment, so that bar and the "
    "confirmation-arm bar below it are both zero and have no visible length. The last bar, in "
    "the second colour, is the exploration arm at 13. Every promotion in the notebook is in that "
    "final bar.",
)
# 显示文字：入选特征及其各自的入选路径：
print("Promoted features, with the arm that promoted each:")
for f in proceed_features:
    # 显示文字：`{f:28s}` 信息系数=`{ic_results[f]['mean_ic']:+.4f}`  Newey-West t 统计量=`{ic_results[f]['t_stat']:+.2f}`  [`{families[f]}`, `{triage[f][1]}`]
    print(
        f"  {f:28s} IC={ic_results[f]['mean_ic']:+.4f}"
        f"  Newey-West t={ic_results[f]['t_stat']:+.2f}"
        f"  [{families[f]}, {triage[f][1]}]"
    )

# %% [markdown] tags=["results"]
# **本次筛选作出了哪些判定，依据是什么。** 上述计数汇总了本笔记本的全部输出：每个特征都有一项判定，`note` 列记录了作出判定的路径。在这个面板上，确认路径没有选出任何特征。这反映了问题本身的性质，并非筛选有误：隐含波动率预测的是一只股票的波动幅度，不能指明涨跌方向，因此事先没有充分理由认为单凭隐含波动率水平就能对下周的股票收益率排序。探索路径为第 11 章的多变量模型保留了一组各折方向一致、效应量不可忽略的候选特征，判定记录表列明了哪些特征经此入选。
#
# **PROCEED 意为“尚未排除”。** 这里所有入选特征都来自探索路径。在只有两折时，这条路径对方向的要求仅仅是两个窗口方向一致，即使抛硬币随机决定方向，也有一半机会满足这一条件。它仅用于筛查关联是否只来自某一段时期，与此无关的问题都未检验。解读入选名单时忽略 `note` 列，就会把两种截然不同的结论混为一谈。
#
# 本笔记本不对整个案例研究下结论。单变量筛选是必要条件，但并不充分。这些特征中是否有可用于交易的特征，要由后续几个阶段之后的回测来判定。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# <a id="the-method"></a>
#
# ### 方法
#
# 1. **先留出测试期，同时考虑标签覆盖到哪一天。** 当标签使用未来数据时，仅剔除日期落在留出集内的交易日还不够：开发期最后几次决策的结果要到留出期内才能确定，因此这些决策也要剔除。这段间隔的长度等于标签的预测期限，按数据所用交易日历中的交易日计数。
# 2. **先检查特征定义，再检验关联。** 无论特征是否具有预测力，都可以衡量它的覆盖率和陈旧率。如果一列在大多数交易日都重复上一交易日的值，测出的相关性可能完全来自旧值的沿用。
# 3. **先说明搜索范围，再报告 p 值。** 只有知道总共做了多少次检验，才能解读显著性结论。检验次数由上游特征生成规则预先确定，不能根据哪些特征看起来有希望再作决定。
# 4. **计入窗口重叠的影响。** 使用远期收益率标签时，相邻观测的收益率窗口有大半交易日重合，忽略这一点会低估标准误。用三种方法为同一均值估计区间，并将结果并排绘出，读者就能直接看出校正幅度。
# 5. **即使结果很弱，也应如实报告。** 如果一种筛选总能找到信号，它就起不到筛选作用。单变量结果无法判断这些特征组合起来能否发挥作用，应把它列为待解问题，不预设答案。
#
# <a id="what-this-screen-does-not-establish"></a>
#
# ### 本次筛选尚不能得出哪些结论
#
# - 各折的稳定性仅在验证窗口内衡量。由于前推验证方案将早期交易日用于训练，验证窗口只覆盖开发期的后半段。第 2 节的均值涵盖的交易日比各折验证窗口更多，因此不应期待两者完全吻合。
# - 三个条件波动率列仅在这些验证窗口内有值，因此筛选也仅限于这些窗口，而非整个面板。它们的覆盖率无法与金融特征列的覆盖率直接比较，而校正所针对的整组特征也并非全都基于同一时间跨度。
# - 探索路径采用两折检验，只要求两个验证窗口的平均信息系数均与该特征的总体平均信息系数同号。这是符号一致性一列所能提供的最弱证据。
# - 本次筛选只针对主标签。本案例还提供十个交易日的远期收益率、经风险调整的五个交易日收益率，以及两个方向标签。这些标签均未在此评估，因此也没有衡量关联随预测期限延长而衰减的情况。
# - 单变量筛选是必要条件，但并不充分。这里没有断言任何特征可用于交易。
#
# **下一步**：`06_linear.py` 在完整特征矩阵上拟合正则化线性模型，包括岭回归、lasso 回归和弹性网络回归，并生成供第 16 章回测使用的前推预测。这一步首次检验单独表现较弱的候选特征能否组合成有用的信号，不会再次应用这里记录的判定。
