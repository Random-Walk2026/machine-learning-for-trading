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
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="feature-evaluation-nasdaq-100-microstructure"></a>
#
# # 特征评估：纳斯达克100指数成分股的市场微观结构
#
# 这里以 `setup.yaml::labels.primary` 声明的未来中间价收益率为标签，逐一评估本案例构建的每个候选特征，并记录每个特征的筛选结论及其依据。逐一评估也限定了这项分析能回答的问题：它能说明哪些候选特征单独来看包含与标签有关的信息，却不能决定应该用哪些特征组合来训练模型。
#
# **书中参考章节**：§7.3（特征与标签的单变量评估）和 §7.4（搜索范围记录与多重检验）。关于搜索控制，另可参阅 §8.6。
#
# **学习目标**：
# - 从日内面板中剔除所有要到后续预留的最终测试窗口内才能确定未来收益率的 K 线，确保本页的诊断均不使用预留时段的数据
# - 衡量每个候选特征给出的资产排名与最终按未来收益率得到的排名有多一致，以及在考虑同时检验的候选特征数量后，这种关联还有多少证据支持
# - 判断一个特征是否因过于频繁地缺值或重复上一根 K 线的取值，而不值得检验
# - 观察从排名靠后的资产到排名靠前的资产，未来收益率是否逐级上升，并找出重复提供同一证据的特征对
# - 将每个候选特征的 PROCEED、REVISE 或 STOP 决策及其依据写入文件，供后续笔记本复核
#
# **读取内容**：
# - `features/financial.parquet`、`features/model_based.parquet`（候选特征集）
# - `labels/<primary>.parquet` 及已声明的其他未来收益率标签，用于比较不同预测期限的表现
# - `config/setup.yaml`（留出集边界、标签期限、折数）
#
# **写入内容**：
# - `evaluation/triage_ledger.parquet` - 每个特征一行，记录筛选决策
# - `evaluation/ic_timeseries.parquet` - 长格式 IC 时间序列，下文的 IC 时序图绘制的就是这组数据
#
# **交叉引用**：
# - **上游**：[`03_financial_features`](03_financial_features.ipynb)、
#   [`04_model_based_features`](04_model_based_features.ipynb)、
#   [`02_labels`](02_labels.ipynb)
# - **下游**：`20_strategy_synthesis/02_feature_evaluation.py` 读取各案例的特征筛选记录并汇总成表。这两个输出文件都只有这一个下游读取方，也没有笔记本依据这些决策缩小特征集。因此，这里记录的 STOP 表达的是对某个特征的判断，并不会替读者将其过滤掉。

# %%
# 中文说明
# 特征评估 - 纳斯达克100指数成分股的市场微观结构
#
# 以已声明的未来收益率标签为依据，对金融特征集和基于模型的特征集进行单变量筛选。为每个特征给出筛选决策。
"""Feature Evaluation - NASDAQ-100 Microstructure

Univariate screening of the financial and model-based feature sets against the
declared forward return labels. Produces per-feature triage decisions.
"""

import re
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, compute_ic_uncertainty
from plotly.subplots import make_subplots
from scipy.stats import t as student_t

from case_studies.utils.feature_engineering import quantile_profile
from utils.cv_splits import generate_cv_splits
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import get_case_study_dir
from utils.style import COLORS, GRAY_FILLS, show_plotly_with_alt


def _normalize_symbol_column(df: pl.DataFrame) -> pl.DataFrame:
    if "symbol" in df.columns:
        return df
    msg = f"Expected symbol-like column in frame, found columns={df.columns}"
    raise KeyError(msg)


# %% [markdown]
# 想更快地处理一遍面板数据，可以调整一个参数。`MAX_SYMBOLS` 指定只保留报价最频繁的多少只股票；正式运行时取零，表示保留整个股票池。下文的每项横截面统计量都基于相应时间戳上出现的股票计算，因此缩小股票池会缩小每个横截面，统计结果也会随之改变。

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %%
CASE_STUDY_ID = "nasdaq100_microstructure"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_WRITE_DIR = EVAL_DIR.resolve(strict=False) if EVAL_DIR.is_symlink() else EVAL_DIR
EVAL_WRITE_DIR.mkdir(parents=True, exist_ok=True)

JOIN_COLS = ["timestamp", "symbol"]
DATE_COL = "timestamp"


# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 第一组常量描述本案例的设置，从 `config/setup.yaml` 读取，包括以哪种未来收益率为主标签、预测期限多长、预留测试期何时开始，以及流程使用多少个前推验证折。直接读取这些设置，可以让笔记本随配置变更而同步更新。
#
# 随后列出第二组常量，它们是筛选过程自身的设置。


# %%
def horizon_minutes(spec: str) -> int:
    # 中文说明
    # `setup.yaml` 中时长对应的分钟数，例如 `15min`。
    """Minutes in a `setup.yaml` duration such as `15min`."""
    match = re.fullmatch(r"(\d+)min", str(spec).strip())
    if match is None:
        msg = f"Label buffer {spec!r} is not expressed in minutes"
        raise ValueError(msg)
    return int(match.group(1))


with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)
cv_config = setup["evaluation"]

# 面板按一分钟间隔排列，因此以分钟计的时长就等于 K 线根数。
#
# 这里的预测期限与剔除期长度不同，两者都要用到。由于入场价取自决策后的下一根 K 线，标签还要读取标称期限结束后再过一根 K 线的报价。因此，`labels.horizons` 指明收益率衡量的是哪段时间，`labels.buffer` 则指明为此需要预留多长时间。若按剔除期对 IC 采样，相邻观测的间隔就不对应任何标签的期限；若只按预测期限剔除，最后一根用于定价的 K 线就会落入留出窗口。
PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_HORIZON = horizon_minutes(setup["labels"]["horizons"][PRIMARY_LABEL])
LABEL_PURGE = horizon_minutes(setup["labels"]["buffer"])
# 本案例提供的连续型未来收益率标签，主标签排在首位。这里排除分类标签，因为针对二元标签计算的秩 IC 回答的是另一个问题，不应纳入不同预测期限的比较。
LABEL_HORIZONS = {
    name: horizon_minutes(spec)
    for name, spec in [
        (PRIMARY_LABEL, setup["labels"]["horizons"][PRIMARY_LABEL]),
        *sorted(setup["labels"]["horizons"].items()),
    ]
    if name.startswith("fwd_ret")
}
HOLDOUT_START = datetime.fromisoformat(str(cv_config["holdout_start"]))
N_FOLDS = int(cv_config["n_splits"])

# 每个标签期限取一个 IC 观测值：在一分钟网格上，若预测期限为 15 根 K 线，逐分钟计算的相邻横截面 IC 所用的 15 根 K 线中会有 14 根重叠。
IC_SAMPLE_STEP = LABEL_HORIZON
# Newey-West 带宽覆盖纽约证券交易所一个完整常规交易时段内的 IC 观测值
# （交易日历在 `setup.yaml::evaluation.calendar` 中声明）。带宽由采样步长计算得出，
# 无需手动指定，因此调整采样步长时，带宽也会随之更新。
SESSION_MINUTES = 390
HAC_MAXLAGS = SESSION_MINUTES // IC_SAMPLE_STEP


# %% [markdown]
# <a id="what-the-screens-own-settings-decide"></a>
#
# ### 筛选参数决定什么
#
# 这些参数均独立于案例配置。它们体现了对哪些特征值得纳入模型的判断，读者处理自己的数据时应酌情调整。
#
# `COVERAGE_MIN` 是特征必须有值的 K 线最低占比。低于这一比例时，许多横截面都会缺少过多股票，此时秩相关开始反映恰好有值的那些股票的情况，难以代表整个股票池。
#
# `STALENESS_MAX` 是特征重复上一根 K 线取值的最高允许占比。若超过半数 K 线的取值都与上一根相同，该特征在大部分时间里就没有给出新的排序。
#
# `FDR_ALPHA` 有两个用途：在校正后，它限定所拒绝的原假设中允许的假发现比例；在校正前，它是判断单个 p 值是否显著的水平。
#
# `SIGN_CONSISTENCY_MIN` 是方向必须一致的折所占的最低比例。按上文声明的折数，这一比例只可能是零、二分之一或一。因此，阈值设在二分之一与一之间的任何位置，要求都一样：两折方向都一致才算通过，否则就不通过。
#
# `MONOTONICITY_MIN` 将“分位数组的收益率逐级上升”量化为一个门槛，衡量指标是五分位组的序号与组内平均收益率之间的秩相关系数。
#
# `REDUNDANCY_CUT` 规定两个特征对股票池的排序要相似到什么程度，才将它们视为同一份证据。
#
# `IC_THRESHOLD` 是文末筛选规则中探索分支的效应量门槛。一个包含一百只股票的十五分钟横截面覆盖面广，噪声也大，这里可用信号的平均 IC 仅为千分之几。门槛设在这一量级，依据的是判断，并非检验推导出的结果。有多少候选特征越过门槛，不预先假定，而是在汇总筛选结果时报告。
#
# `MIN_PERIODS_DEFAULT` 是值得计算秩相关系数的最小横截面规模。`setup.yaml::universe` 声明的股票池约有一百只股票，因此十只股票是个很低的门槛，只有股票最少的时间戳才会受影响。如果 `MAX_SYMBOLS` 将面板中的股票数缩减到这个门槛以下，门槛也随之降至股票池的实际规模。

# %%
COVERAGE_MIN = 0.70
STALENESS_MAX = 0.50
FDR_ALPHA = 0.05
SIGN_CONSISTENCY_MIN = 0.60
MONOTONICITY_MIN = 0.80
REDUNDANCY_CUT = 0.70
IC_THRESHOLD = 0.003
MIN_PERIODS_DEFAULT = 10

# %% [markdown]
# <a id="0-the-panel-and-holding-the-test-period-back"></a>
#
# ## 0. 构建面板并预留测试期
#
# 加载金融特征、基于模型的特征和主标签，按 `(timestamp, symbol)` 连接。
#
# **预留哪些数据。** `setup.yaml::evaluation.holdout_start` 标记预留期的起点。本案例将在后面几个笔记本之后，使用这段数据做一次最终测试。本页的所有计算都只使用此前的数据。划分的依据是*何时可以确定标签*，而非何时观测到特征：一根 K 线的未来收益率要在 `LABEL_PURGE` 分钟后才能确定，其中包括预测期限，以及为入场定价所需的一根 K 线。因此，只有当收益率的确定时间严格早于边界时，这根 K 线才会保留在面板中。边界前的最后 `LABEL_PURGE` 分钟也要剔除，因为计算这段时间的未来收益率会用到预留期内的价格变动。
#
# 过滤条件下推至惰性扫描阶段，因此预留行根本不会被物化。下文的覆盖率筛选、分位数组收益率分析和冗余相关性计算都接触不到这些行。

# %% [markdown]
# 先划分前推验证折，因为其余步骤都限定在这些折定义的窗口内。`generate_cv_splits` 从 `setup.yaml` 读取折数和窗口长度，并根据标签数据框自身的时间戳推导边界。`04_model_based_features` 使用相同的参数调用同一函数来划分各折，所以下文连接两侧的同一折编号指向同一窗口。

# %%
features_path = CASE_DIR / "features" / "financial.parquet"
temporal_path = CASE_DIR / "features" / "model_based.parquet"
label_path = CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet"

splits = generate_cv_splits(
    pl.scan_parquet(label_path).select(DATE_COL).unique().sort(DATE_COL).collect(),
    case_study_id=CASE_STUDY_ID,
    label_buffer=setup["labels"]["buffer"],
)

financial_cols = [
    c for c in pl.read_parquet_schema(features_path) if c not in ("timestamp", "symbol")
]
temporal_cols = [
    c for c in pl.read_parquet_schema(temporal_path) if c not in ("timestamp", "symbol", "fold")
]
all_feature_cols = financial_cols + temporal_cols

# %% [markdown]
# 三次扫描都在收集数据之前进行过滤：如果读者指定缩小股票池，先只保留该股票池中的股票，然后只保留在预留期开始前就已确定未来收益率的 K 线。

# %%
symbol_filter = None
if MAX_SYMBOLS > 0:
    # `top_entities` 是缩减面板实体维度的统一规则。这里调用它而不另行排序，才能保证缩小股票池后，05 读取的正是 04 写入的股票池。这个面板中有些股票的行数相同，因为在整个窗口都有报价的股票都位于同一个补齐的分钟网格上。按行数降序排列时，行数相同的股票会沿用分组操作返回的顺序，而这个顺序在不同次运行间并不稳定。统一规则在行数相同时按股票代码排序。
    top_syms = top_entities(pl.scan_parquet(features_path), MAX_SYMBOLS)
    symbol_filter = pl.col("symbol").is_in(pl.Series("symbol", top_syms).implode())

features = pl.scan_parquet(features_path)
temporal = pl.scan_parquet(temporal_path)
label_df = pl.scan_parquet(label_path)

if symbol_filter is not None:
    features = features.filter(symbol_filter)
    temporal = temporal.filter(symbol_filter)
    label_df = label_df.filter(symbol_filter)

label_endpoint = pl.col(DATE_COL) + pl.duration(minutes=LABEL_PURGE)
before_holdout = label_endpoint < HOLDOUT_START
features = _normalize_symbol_column(features.filter(before_holdout).collect())
temporal = _normalize_symbol_column(temporal.filter(before_holdout).collect())
label_df = _normalize_symbol_column(label_df.filter(before_holdout).collect())

# %% [markdown]
# **限定到验证窗口。** `model_based.parquet` 中每个 `(timestamp, symbol)` 对应一行，没有折编号列，因为生成这些特征的估计器在每根 K 线上都会重新拟合，而非每折只拟合一次。`04_model_based_features` 的 A 节解释了原因，E 节据此写出文件。因此无需处理折这一维度，也不会有同一根 K 线出现两个取值的风险。
#
# 接下来仍需限定时间范围。本笔记本依据实际结果筛选特征，如果在训练时段内筛选，得到的只是特征对当初用来挑选它的那段历史数据的拟合程度。因此，面板只保留各前推验证窗口的并集。`generate_cv_splits` 返回的折不包括覆盖留出集的重新训练折，所以除了上文已应用的 `before_holdout` 过滤条件外，这次截取也将留出集排除在外。
#
# 下面的断言检查文件的键是否符合本笔记本的预期。按构造，每根 K 线只有一个值；如果有折编号列，就意味着一根 K 线可能对应两个重新拟合得到的值。因此，这里若出现重复键，就说明写入端发生了变化，而本单元格没有同步更新。

# %%
assert "fold" not in temporal.columns, (
    "model_based.parquet carries a fold column; this notebook reads the fold-free artifact "
    "04_model_based_features writes and would double-count every bar"
)
_ts_dtype = temporal.schema[DATE_COL]
IN_VALIDATION = pl.any_horizontal(
    [
        (pl.col(DATE_COL) >= pl.lit(s["val_start"]).cast(_ts_dtype))
        & (pl.col(DATE_COL) <= pl.lit(s["val_end"]).cast(_ts_dtype))
        for s in splits
    ]
)
temporal = temporal.filter(IN_VALIDATION)
assert temporal.select(JOIN_COLS).is_duplicated().sum() == 0, (
    "model_based.parquet is not one row per (timestamp, symbol)"
)

label_col = [c for c in label_df.columns if c not in ("timestamp", "symbol")][0]

# %% [markdown]
# 三个数据框按 `(timestamp, symbol)` 连接成面板，供下文所有诊断使用。两条断言验证本笔记本后续步骤所依赖的两个条件：任何一行的标签都不涉及预留期，且同一股票的同一根 K 线不会出现两次。这两项都直接在组装好的面板上检查，不能只从过滤条件推断，因为重复键不会触发异常，却会悄然使某个决策时点在每个横截面中的权重加倍。

# %%
eval_panel = features.join(temporal, on=JOIN_COLS, how="left")
eval_panel = eval_panel.join(label_df, on=JOIN_COLS, how="inner")
del features, temporal, label_df

assert eval_panel.select(label_endpoint.max()).item() < HOLDOUT_START
assert eval_panel.select(pl.struct(JOIN_COLS).n_unique()).item() == len(eval_panel)

# %% [markdown]
# **所有候选特征都在同一批 K 线上接受筛选。** `03_financial_features` 生成的特征在每根 K 线上都有定义。上文则已将基于模型的特征限定在验证窗口的并集内，以免在模型的训练时段进行筛选。如果在预留期之前的整个时段内评估，凡是验证窗口未覆盖的地方，第二组特征看起来都会缺失，下文的覆盖率筛选就会把刻意限定的范围误判为特征缺陷。这里将上文使用的同一过滤条件 `IN_VALIDATION` 应用于连接后的面板，使两组特征最终对应相同的数据行，这样两组的秩相关系数才具有可比性。

# %%
n_before_windows = len(eval_panel)
eval_panel = eval_panel.filter(IN_VALIDATION)
# 显示文字：限定到验证窗口的并集后：`{n_before_windows:,}` -> `{len(eval_panel):,}` 行
print(
    f"Narrowed to the union of the validation windows: {n_before_windows:,} -> "
    f"{len(eval_panel):,} rows"
)

n_rows = len(eval_panel)
n_symbols = eval_panel["symbol"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()
MIN_PERIODS = min(MIN_PERIODS_DEFAULT, n_symbols)
# 显示文字：面板：`{n_rows:,}` 行，`{n_symbols}` 只股票，`{n_dates:,}` 个时间戳
print(f"Panel: {n_rows:,} rows, {n_symbols} symbols, {n_dates:,} timestamps")
# 显示文字：时间范围从 `{eval_panel[DATE_COL].min()}` 到 `{eval_panel[DATE_COL].max()}`，所有标签均在 `{HOLDOUT_START.date()}` 之前确定
print(
    f"Spanning {eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()},"
    f" with every label settled before {HOLDOUT_START.date()}"
)
# 显示文字：特征：`{len(financial_cols)}` 个金融特征 + `{len(temporal_cols)}` 个基于模型的特征 = 共 `{len(all_feature_cols)}` 个特征
print(
    f"Features: {len(financial_cols)} financial + {len(temporal_cols)} model-based"
    f" = {len(all_feature_cols)} total"
)
print(f"Label: {label_col}")

# %% [markdown]
# <a id="what-is-in-the-candidate-set"></a>
#
# ### 候选特征集包含什么
#
# 八十多列只是一个数量，读者无法单凭它判断筛选结果。候选特征集按**特征族**组织，每个特征族由检验同一市场假设的一组列构成。
#
# 由价格和报价构建的特征，其所属特征族记录在 `setup.yaml::features.families` 中。每个特征族占一行，记录匹配其列名的模式、该族的作用、回看多长时间，以及延迟多少根 K 线发布。直接读取这份声明中的分组，就不必再手写一张对照表，特征族也只有一套定义。这也使每个特征与其横截面 z 分数版本归入同一族：声明规定每个族都采用这两种尺度，因此 `rel_spread_15m` 和 `rel_spread_15m_xs` 是对同一假设的两种度量，而非两个不同的假设。
#
# 基于模型的特征在这份声明中没有对应行，因为它们按生成它们的估计器分组，而非按市场变量分组。这些特征根据列名归类，并且要优先归类。其中几个特征基于已实现波动率构建，其列名也会被价格和报价特征的模式匹配到。如果不优先归类，就会把谱估计器归入其输入变量所属的波动率族。
#
# 声明中的模式用通配符匹配列名，其中 `*` 代表任意后缀。因此，一个模式就能同时匹配原值列和以该列命名的横截面 z 分数列。

# %%
DECLARED_FAMILIES = [
    (family["name"], re.compile("^(?:" + family["pattern"].replace("*", ".*") + ")$"))
    for family in setup["features"]["families"]
]
DECLARED_ROLE = {family["name"]: family["role"] for family in setup["features"]["families"]}
DECLARED_LAG = {family["name"]: family["lag"] for family in setup["features"]["families"]}


def declared_family(feat: str) -> str | None:
    # 中文说明
    # `setup.yaml` 中模式与该列匹配的特征族（如果存在）。
    """The `setup.yaml` family whose pattern claims this column, if any."""
    base = feat[: -len("_xs")] if feat.endswith("_xs") else feat
    for name, pattern in DECLARED_FAMILIES:
        if pattern.match(feat) or pattern.match(base):
            return name
    return None


def model_based_family(feat: str) -> str:
    # 中文说明
    # 根据 `04_model_based_features` 写出的列名确定的估计器族。
    """Estimator family, from the column names `04_model_based_features` writes."""
    lowered = feat.lower()
    if "har" in lowered:
        return "temporal_har"
    if any(k in lowered for k in ("spectral", "fft", "freq", "period", "entropy")):
        return "temporal_fft"
    if "sig" in lowered:
        return "temporal_signature"
    return "temporal_other"


families = {}
for feat in all_feature_cols:
    if feat in temporal_cols:
        families[feat] = model_based_family(feat)
    else:
        families[feat] = declared_family(feat) or "other"

unclaimed = sorted(f for f, fam in families.items() if fam == "other")
if unclaimed:
    # 显示文字：未匹配任何已声明特征族的特征：`{unclaimed}`
    print(f"Features matched by no declared family: {unclaimed}")

# %% [markdown]
# 下表按领域含义对候选特征分组，列出每个特征族贡献多少列，其中多少列是横截面 z 分数而非原值，该族有何用途，以及延迟多少根 K 线发布。阅读本页时，首先要看的是发布滞后这一列。某个族若滞后一根 K 线，意味着本根 K 线对应的值要到下一根才能获知，这样下文计算相关性时才不会用到未来信息。基于模型的各组在这一列留空，因为声明中没有相应的行可供读取滞后值。

# %%
family_rows = [
    {
        "family": fam,
        "columns": sum(1 for f, g in families.items() if g == fam),
        "of which z-scores": sum(1 for f, g in families.items() if g == fam and f.endswith("_xs")),
        "role": DECLARED_ROLE.get(fam, "model output"),
        "published late (bars)": DECLARED_LAG.get(fam),
    }
    for fam in sorted(set(families.values()))
]
display(pl.DataFrame(family_rows).sort("columns", descending=True))

# %% [markdown]
# <a id="artifact-quality-gate"></a>
#
# ## 数据产物质量检查
#
# 在判断任何特征能预测什么之前，先检查面板中是否存在无论相关性如何都会让预测失去意义的缺陷：无穷值、大到只能由构建错误造成的值、整列都没有任何值，以及超出该标的在预测期限内可能变动幅度的未来收益率。标签上界对应十五分钟内价格翻倍；任何纳斯达克100指数成分股在达到这一涨幅之前，交易所都会先将其停牌。
#
# 这项检查在组装好的面板上运行，因此同时覆盖基于模型的特征列和金融特征列，使用的也正是下文各项筛选所用的数据行。发现严重问题时会直接抛出异常，而不只是打印消息，因为这说明上游数据产物有缺陷，不应由本笔记本设法绕过。
#
# 这与随后对各特征进行的覆盖率和陈旧率筛选回答的是不同问题：这里检查数值本身是否有效，后者检查特征是否足够经常有值、取值是否足够经常变化，从而能够用来排序。

# %%
_ = validate_modeling_inputs(
    features_df=eval_panel,
    label_df=eval_panel,
    feature_cols=all_feature_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="symbol",
    max_abs_return=1.0,
    fail_on_critical=True,
)

# %% [markdown]
# <a id="1-correctness-screens"></a>
#
# ## 1. 正确性筛选
#
# 对每个特征都问两个问题，以判断它是否具备排序的条件。**覆盖率**是特征有值的 K 线占比。如果面板中有三分之一的 K 线缺少该特征值，那么计算该特征的横截面统计量时，用到的就只是各时点恰好有值的那些股票。**陈旧率**是特征取值与上一根 K 线相同的 K 线占比。在日内数据中，这是订单簿仍在变化而报价已停止更新的迹象。
#
# 本书 §7.3 针对候选特征集提出四个有关正确性的问题，这里处理其中两个。另外两个问题是：每个特征的时间戳和滞后设置是否确保只使用 K 线收盘时已经可得的信息，以及是否通过掩码将特征限定在与标签相同的合格行上。这两项在构建特征时就已对照上表的发布滞后进行核查。
#
# **通过条件**：特征的覆盖率达到 `COVERAGE_MIN`，且陈旧率不高于 `STALENESS_MAX`。较高的陈旧率需要谨慎解读。筛选只统计取值重复的次数，无法判断重复的原因。因此，每个交易时段前半小时均为真的标志变量，以及表示频谱中主导频率的索引，都会和冻结的报价一样，因数值重复而被记为陈旧。只要陈旧率超过上限，特征就会被移出候选集，因此按设计本来就会重复取值的特征也可能被剔除。

# %%
coverage = {}
for feat in all_feature_cols:
    n_valid = eval_panel[feat].drop_nulls().len()
    coverage[feat] = n_valid / n_rows if n_rows > 0 else 0.0

# 移位操作使每只股票少了一次可比对的机会，因此要调整分母。
sorted_panel = eval_panel.sort(JOIN_COLS)
stale_exprs = [
    (pl.col(f) == pl.col(f).shift(1).over("symbol")).alias(f"_stale_{f}") for f in all_feature_cols
]
stale_df = sorted_panel.select(stale_exprs)
staleness = {
    f: float(stale_df[f"_stale_{f}"].sum()) / max(n_rows - n_symbols, 1) for f in all_feature_cols
}
del stale_df, sorted_panel

# %% [markdown]
# 筛选时会记录特征具体未通过哪项检查，而不仅仅是标记未通过，因此原因也会写入最后的筛选记录。

# %%
correctness = {}
failure_reason = {}
for feat in all_feature_cols:
    cov_ok = coverage[feat] >= COVERAGE_MIN
    stale_ok = staleness[feat] <= STALENESS_MAX
    correctness[feat] = cov_ok and stale_ok
    if not cov_ok:
        failure_reason[feat] = "coverage_below_minimum"
    elif not stale_ok:
        failure_reason[feat] = "repeats_too_often"

n_pass = sum(correctness.values())
n_fail = len(correctness) - n_pass
# 显示文字：通过条件：覆盖率 >= `{COVERAGE_MIN:.0%}`，陈旧率 <= `{STALENESS_MAX:.0%}`
print(f"Gate: coverage >= {COVERAGE_MIN:.0%}, staleness <= {STALENESS_MAX:.0%}")
# 显示文字：正确性筛选：`{n_pass}` 个通过，`{n_fail}` 个未通过
print(f"Correctness gate: {n_pass} PASS, {n_fail} FAIL")

if n_fail > 0:
    display(
        pl.DataFrame(
            {
                "feature": list(failure_reason),
                "coverage": [coverage[f] for f in failure_reason],
                "staleness": [staleness[f] for f in failure_reason],
                "reason": list(failure_reason.values()),
            }
        )
    )

# %% [markdown]
# <a id="2-univariate-association"></a>
#
# ## 2. 单变量关联
#
# **信息系数**（IC）是*在同一时间戳有报价的资产之间*计算的特征与未来收益率的秩相关系数。它衡量按特征排名最高的股票随后是否也取得最高的收益率，无法说明整个市场是否上涨。在每个采样时间戳计算一个这样的相关系数，得到一个序列，再对该序列取平均。
#
# 如果没有标准误，序列均值的参考价值有限，而通常的标准误假设每次观测都提供全新的信息。连续的日内 IC 并不满足这个假设：相邻横截面预测的未来收益率所覆盖的时段相互重叠。Newey-West 标准误放宽了这一假设，允许每次观测与此前 `HAC_MAXLAGS` 次观测相关，这里相当于一个交易时段内的观测数。将序列传入估计器前先按时间排序，因为按任意行序计算的滞后结构没有意义。
#
# **采样。** 面板以一分钟为间隔，标签则向前看十五分钟。因此，相隔一分钟的两个横截面所预测的十五分钟中有十四分钟重叠，相应的 IC 也近乎相同。每个标签期限只保留一个时间戳，留下的观测所覆盖的时段就几乎不再重叠。正是由于这种重叠，这里成为整个流程中唯一没有在每个决策时点都计算 IC 的环节。
#
# **这种采样不会对齐到开盘时刻。** `gather_every` 在排序并去重的时间戳列表中按固定步长取样，每次开盘时不会重新起算。因此，在相邻交易时段中，保留的时间戳相对于开盘的位置会有所不同。观测在日内仍均匀分布，但不与每个交易日的固定时刻对齐。

# %%
evaluable_features = [f for f in all_feature_cols if correctness[f]]

all_timestamps = eval_panel[DATE_COL].unique().sort()
sample_ts = all_timestamps.gather_every(IC_SAMPLE_STEP)
eval_sampled = eval_panel.join(sample_ts.to_frame(), on=DATE_COL, how="semi")
# 显示文字：正在评估 `{len(evaluable_features)}` 个特征，使用 `{len(sample_ts):,}` 个采样时间戳（`{len(eval_sampled):,}` 行）
print(
    f"Evaluating {len(evaluable_features)} features on {len(sample_ts):,}"
    f" sampled timestamps ({len(eval_sampled):,} rows)"
)

# %% [markdown]
# 有些候选特征在同一时间戳对所有股票都取相同的值：例如，一根 K 线距开盘已过多久只取决于时间，与资产无关。这些特征仍可作为模型的条件变量，但当所有取值都相同时，横截面相关系数没有定义。因此，这里将这类特征识别出来并排除在排名之外，不让它们带着缺失结果参与排名。

# %%
cs_std_df = eval_sampled.group_by(DATE_COL).agg(
    [pl.col(f).std().alias(f) for f in evaluable_features]
)
date_level_features = set()
for feat in evaluable_features:
    mean_std = cs_std_df[feat].drop_nulls().mean()
    if mean_std is not None and mean_std < 1e-10:
        date_level_features.add(feat)

if date_level_features:
    # 显示文字：横截面内取值相同，因此未参与排名：`{sorted(date_level_features)}`
    print(f"Identical across the cross-section, so not ranked: {sorted(date_level_features)}")

# %% [markdown]
# 所有相关系数一次遍历即可算出：将采样后的面板按时间戳分组，在每组内为每个特征计算一个秩相关系数，即可一次得到涵盖所有特征和时间戳的完整表格。先剔除报价股票数少于 `MIN_PERIODS` 的时间戳，因为只用少数资产计算的秩相关系数主要反映噪声。

# %%
cs_features = [f for f in evaluable_features if f not in date_level_features]

ts_counts = eval_sampled.group_by(DATE_COL).len().filter(pl.col("len") >= MIN_PERIODS)
eval_sub = eval_sampled.join(ts_counts.select(DATE_COL), on=DATE_COL, how="semi")

ic_wide = (
    eval_sub.group_by(DATE_COL)
    .agg(
        [pl.corr(f, label_col, method="spearman").alias(f) for f in cs_features]
        + [pl.len().alias("n_obs")]
    )
    .sort(DATE_COL)
)

# 显示文字：IC 已计算：`{len(cs_features)}` 个特征，覆盖 `{len(ic_wide):,}` 个时间戳
print(f"IC computed: {len(cs_features)} features across {len(ic_wide):,} timestamps")

# %% [markdown]
# 将宽表按特征拆分，每个特征得到一个序列，再将各序列分别传入 Newey-West 估计器。
#
# 如果某个特征在一个横截面内对所有股票恰好取值相同，就无法计算秩相关系数。Polars 将这种结果记为 `NaN`，而非缺失值。`NaN` 并非 IC 的有效观测值，而且会传播：若予以保留，由该序列计算的均值、滚动窗口统计量和区间也都会变成 `NaN`。按 `is_finite` 过滤即可同时剔除这种值和真正的空值。过滤后可用观测少于二十个的特征不参与排名。

# %%
ic_results = {}
ic_timeseries = {}
for feat in cs_features:
    ic_df = ic_wide.select([DATE_COL, pl.col(feat).alias("ic"), "n_obs"]).filter(
        pl.col("ic").is_finite()
    )
    if len(ic_df) < 20:
        continue
    hac_stats = compute_ic_hac_stats(ic_df, ic_col="ic", maxlags=HAC_MAXLAGS)
    ic_results[feat] = hac_stats
    ic_timeseries[feat] = ic_df

# 显示文字：`{len(ic_results)}` 个参与横截面排序的特征的 Newey-West 统计量
print(f"Newey-West statistics for {len(ic_results)} features ranked across the cross-section")
# 显示文字：未参与排名，因横截面内取值相同：`{len(date_level_features)}`
print(f"Not ranked, identical across the cross-section: {len(date_level_features)}")

# %% [markdown]
# <a id="the-ic-series-itself"></a>
#
# ### 观察 IC 序列本身
#
# 平均 IC 用一个数概括整个序列，而影响特征是否可用的两种情形，只有观察序列本身才能看到：关联完全来自某一个时段，或者关联在中途改变了符号。左图绘出排名第一的特征在各时间戳上的 IC，并叠加其滚动均值。
#
# 右图针对排名靠前的特征，在同一坐标轴上展示三种方法给出的均值区间。**朴素**区间假设各次观测相互独立。**Newey-West** 区间允许每次观测与此前一个交易时段内的观测相关。**分块自助法**通过对序列的连续片段重采样来确定区间边界，既不预设方差公式，也不预设分布形状。三者不一致时，朴素区间最为乐观。
#
# 此处绘制的序列就是笔记本末尾写入 `evaluation/ic_timeseries.parquet` 的序列。这幅图最先使用这些值，想按其他时间粒度查看的读者可以从文件中取得同一组数据。

# %%
# 一个交易周的 IC 观测值，每个标签预测期取一个观测值。
IC_ROLLING_WINDOW = 5 * SESSION_MINUTES // IC_SAMPLE_STEP
BOOT_BOUNDS = ("ci_boot_lower", "ci_boot_upper")

leaders = sorted(ic_results, key=lambda name: abs(ic_results[name]["mean_ic"]), reverse=True)[:8]
# `compute_ic_uncertainty` 将滞后阶数设为 `horizon - 1`，将自助法的区块长度设为
# `horizon`，两者均以输入序列的观测个数计。因此，传入比
# `HAC_MAXLAGS` 大一的值，所得区间就与上表采用相同的带宽。
ic_uncertainty = {
    feature: compute_ic_uncertainty(ic_timeseries[feature], horizon=HAC_MAXLAGS + 1, ic_col="ic")
    for feature in leaders
}
leader = leaders[0] if leaders else None
# 显示文字：平均 IC 绝对值最大的特征：`{leader}`
print(f"Leading feature by absolute mean IC: {leader}")


# %%
def interval_arms(features: list[str], lower: str, upper: str) -> dict:
    # 中文说明
    # 根据区间上下界生成非对称的 Plotly 误差线。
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
    leader_series = ic_timeseries[leader].with_columns(
        pl.col("ic").rolling_mean(IC_ROLLING_WINDOW).alias("rolling")
    )
    interval_features = list(reversed(leaders))
    interval_means = [ic_uncertainty[name]["mean_ic"] for name in interval_features]
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.58, 0.42],
        subplot_titles=(
            "Intraday IC of the leading feature, under its rolling mean",
            "Mean IC against three ways of bounding it",
        ),
        horizontal_spacing=0.18,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=leader_series[DATE_COL],
            y=leader_series["ic"],
            mode="lines",
            line={"color": COLORS["neutral"], "width": 0.4},
            opacity=0.35,
            name="Cross-sectional IC",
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
            name="Rolling mean over one trading week",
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
    # 显示文字：IC 序列在零线上下波动，因此平均 IC 较小
    fig.update_layout(
        title="The mean IC is small because the series it averages swings across zero",
        height=560,
        width=1150,
        margin={"l": 60, "r": 210},
        legend={"orientation": "h", "y": -0.2},
    )
    # 显示文字：横截面 Spearman IC
    fig.update_yaxes(title_text="Cross-sectional Spearman IC", row=1, col=1)
    # 显示文字：开发期
    fig.update_xaxes(title_text="Development period", row=1, col=1)
    # 显示文字：平均 IC 及其 95% 区间
    fig.update_xaxes(title_text="Mean IC, 95% intervals", row=1, col=2)
    # 显示文字：左图展示领先特征的横截面信息系数在开发期内的变化，以及围绕它的区块自助法区间边界。右图展示各特征的平均 IC 及其 95% 区间。
    show_plotly_with_alt(
        fig,
        "Two panels: the leading feature's cross-sectional information coefficient plotted through the development period with block-bootstrap bounds around it, and beside it the mean IC of each feature with its 95% interval.",
    )

# %% [markdown]
# <a id="fold-level-stability"></a>
#
# ### 各折之间的稳定性
#
# 只看全期平均值，无法判断相关性是贯穿全期，还是只出现在某一时段。按前向滚动验证的折划分 IC 序列，再分别计算各折的均值，就能区分这两种情况。如果一个特征在两折中的平均 IC 方向相反，即使合并序列的 t 统计量很大，这个特征也不可靠。
#
# 按 `setup.yaml::evaluation.n_splits` 声明的 `N_FOLDS` 折计算，方向一致的折所占的比例只能是零、二分之一或一，仅凭两个数计算四分位距也没有报告价值。因此，图中直接展示各折均值，并标出中位数以及两者中的较低值。
#
# **如何给方向一致性评分，以及这种评分排除了哪些特征。** 评分统计 IC 为*正*的折，而非 IC 与特征自身方向一致的折。因此，如果各折的 IC 一致为负，该特征就得零分，无论多么稳定，都无法通过晋级规则中的稳定性分支。在本次筛选中，许多关联最强的特征都呈负相关，这实质上限制了该分支可以晋级的特征，文末也将这一点列为局限。
#
# 每一折都在其特征按样本外方式重新拟合的窗口内评分，因此衡量一致性时所用的折与划分面板时相同。

# %%
fold_boundaries = [
    (
        pl.lit(split["val_start"]).cast(_ts_dtype),
        pl.lit(split["val_end"]).cast(_ts_dtype),
    )
    for split in splits
]

fold_stats = {}
for feat in ic_results:
    fold_ics = []
    ts = ic_timeseries[feat]
    for fold_start, fold_end in fold_boundaries:
        fold_ic = ts.filter((pl.col(DATE_COL) >= fold_start) & (pl.col(DATE_COL) <= fold_end))
        if len(fold_ic) >= 5:
            fold_ics.append(float(fold_ic["ic"].mean()))

    if fold_ics:
        # 以特征自身的方向为基准衡量一致性，而非一律以“正向”为基准。
        # 使用这一指标的晋级分支考察平均关联的绝对值，因此也接受股票排序与收益率排序相反的特征。
        # 如果只统计正向的折，那么无论这种反向关系多么稳定，特征都会得零分，
        # 永远无法通过这一分支。最弱折也按同一原则确定，
        # 即 IC 最偏向特征自身方向反面的那一折。
        # 对于反向特征，这就是 IC 代数值最大的那一折。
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

n_consistent = sum(1 for s in fold_stats.values() if s["sign_consistency"] >= SIGN_CONSISTENCY_MIN)
# 显示文字：折间稳定性：`{n_consistent}`/`{len(fold_stats)}` 个特征保持同一方向的折占比 >= `{SIGN_CONSISTENCY_MIN:.0%}`
print(
    f"Fold stability: {n_consistent}/{len(fold_stats)} features holding one direction in"
    f" >= {SIGN_CONSISTENCY_MIN:.0%} of folds"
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
            name="Lowest fold",
        )
    )
    _ = fig.add_vline(x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"})
    # 显示文字：合并后的平均 IC 掩盖了同一特征在两折中的表现差异
    # 显示文字：折内平均横截面 IC
    fig.update_layout(
        title="The pooled mean IC hides how differently the two folds see a feature",
        xaxis_title="Mean cross-sectional IC within the fold",
        height=480,
        width=1000,
        margin={"l": 210},
        legend={"orientation": "h", "y": -0.18},
    )
    # 显示文字：对比每个特征各折平均信息系数的中位数与最弱折的平均信息系数，显示两折对同一特征的评价相差多少。
    show_plotly_with_alt(
        fig,
        "Each feature's mean information coefficient in its median fold against the same measure in its weakest fold, showing how far apart the two folds place the same feature.",
    )

# %% [markdown]
# <a id="3-search-accounting-and-multiple-testing"></a>
#
# ## 3. 搜索范围与多重检验
#
# **搜索的特征集合。** 只有结合产生 p 值的整组检验，才能解释这个 p 值，因此要在校正之前声明集合。它是两组特征的并集。一组是 `03_financial_features` 根据 `setup.yaml::features.windows` 登记的窗口生成的金融特征，每个特征族都按声明采用原始水平和横截面 z 分数两种表示。另一组是 `04_model_based_features` 用其各类估计器生成的模型特征。生成过程不参考标签：集合中没有哪个特征是在看过 IC 后才选入的，无论本笔记本得到什么结果，集合都相同。这里只针对主标签进行筛选，其他已声明的预测期用于下文的敏感性检查，不单独进行检验。
#
# **校正方法。** 对所有能计算横截面 IC 的特征，在 `FDR_ALPHA` 水平上应用 Benjamini-Hochberg 校正。如果对每个候选特征都按同一名义水平进行检验，假阳性的期望个数就会随候选特征数成比例增长。按 `FDR_ALPHA` 的水平和这里的特征数量，即使所有特征都没有信息，也预计会有好几个被判为显著。Benjamini-Hochberg 方法控制的是被拒绝的原假设中错误发现比例的期望值。下方在三项计数旁列出未经校正时的预期假阳性个数，便于看出校正的影响有多大。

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

# %% [markdown]
# 下面按三种方式统计“显著”的特征数，三者必须分别计算。`compute_ic_hac_stats` 返回的是 Newey-West p 值和未经校正的 t 统计量，因此这里用该 t 统计量重新计算未经校正的 p 值。如果把返回的 p 值当作未经校正的值，就会变成同一个量与自身比较。

# %%
naive_p_values = [
    float(2 * student_t.sf(abs(ic_results[f]["naive_t_stat"]), df=ic_results[f]["n_periods"] - 1))
    for f in feature_names
]
n_searched = len(feature_names)
expected_false_positives = FDR_ALPHA * n_searched

n_significant_naive = sum(1 for p in naive_p_values if p < FDR_ALPHA)
n_significant_hac = sum(1 for p in p_values if p < FDR_ALPHA)
n_significant_fdr = int(fdr_result["n_rejected"])


def per_surviving_feature(unadjusted_count: int, adjusted_count: int) -> str:
    # 中文说明
    # 校正后每保留一次拒绝原假设的判定，对应校正前多少次拒绝判定。
    #
    # 如果校正后没有拒绝任何原假设，该比值就没有定义。把分母的零替换为一，会在比值不存在时给出一个有限值，读者也无法分辨它是替换的结果还是实际测得的结果。
    """Unadjusted rejections per rejection the adjusted rule keeps.

    Undefined when the adjusted rule rejects nothing: substituting one for a zero
    denominator reports a finite ratio where none exists, and the reader cannot
    tell the substitution from a measurement.
    """
    if adjusted_count == 0:
        return "undefined (the adjusted rule rejected nothing)"
    return f"{unadjusted_count / adjusted_count:.2f} per surviving feature"


strongest = eval_summary.row(0, named=True) if len(eval_summary) else None

# %% tags=["results"]
# 显示文字：在 `{len(all_feature_cols)}` 个候选特征中，`{n_pass}` 个通过了正确性筛选，`{n_searched}` 个可以计算与 `{label_col}` 的横截面 IC。
print(
    f"Of {len(all_feature_cols)} candidate features, {n_pass} cleared the correctness screen"
    f" and {n_searched} produced a cross-sectional IC against {label_col}."
)
# 显示文字：即使所有特征都没有信号，未经校正的规则预计也会将其中 `{expected_false_positives:.1f}` 个判为显著。
print(
    f"The unadjusted rule would be expected to call {expected_false_positives:.1f} of them"
    f" significant with nothing there at all."
)
# 显示文字：未经校正时判为显著的特征数： `{n_significant_naive}`
print(f"  Called significant, unadjusted: {n_significant_naive}")
# 显示文字：经 Newey-West 校正后判为显著的特征数： `{n_significant_hac}`
print(f"  Called significant, Newey-West: {n_significant_hac}")
# 显示文字：经 BH-FDR 校正后判为显著的特征数：     `{n_significant_fdr}`
print(f"  Called significant, BH-FDR:     {n_significant_fdr}")
# 显示文字：未经校正与经 Newey-West 校正的原假设拒绝数之比： `{per_surviving_feature(n_significant_naive, n_significant_hac)}`
print(
    "  Unadjusted rejections against Newey-West: "
    f"{per_surviving_feature(n_significant_naive, n_significant_hac)}"
)
# 显示文字：未经校正与经 BH-FDR 校正的原假设拒绝数之比：     `{per_surviving_feature(n_significant_naive, n_significant_fdr)}`
print(
    "  Unadjusted rejections against BH-FDR:     "
    f"{per_surviving_feature(n_significant_naive, n_significant_fdr)}"
)
if strongest is not None:
    # 显示文字：集合中关联最强的特征是 `{strongest['feature']}`，平均 IC 为 `{strongest['ic_mean']:+.4f}`（Newey-West t 值为 `{strongest['hac_t']:+.2f}`，未经校正的 t 值为 `{strongest['naive_t']:+.2f}`）。
    print(
        f"Largest association in the set: {strongest['feature']} at a mean IC of"
        f" {strongest['ic_mean']:+.4f} (Newey-West t {strongest['hac_t']:+.2f},"
        f" unadjusted t {strongest['naive_t']:+.2f})."
    )

# %% [markdown]
# <a id="ranking-with-the-inference-adjustment-visible"></a>
#
# ### 特征排名与统计推断校正的影响
#
# 左图按平均 IC 的绝对值对领先特征排名，并用条形颜色标示特征是否通过错误发现率校正，便于区分单个特征的显著性与针对整个集合校正后的判定。右图对搜索集合中的每个特征绘出其 Newey-West t 统计量与未经校正的 t 统计量。如果某个点偏离对角线向零靠拢，说明该特征表面上的显著性来自其 IC 序列相邻观测值之间的相关性，而非特征与标签之间的关联强度。
#
# 读图时要看各点有多贴近对角线。按标签预测期采样已经消除了大部分原本需要 Newey-West 校正来处理的重叠，因此这里的滞后校正影响很小，上面列出的两项计数也很接近。使候选集合缩小的主要是错误发现率校正，而非滞后校正。
#
# 图中使用横向条形。特征名称这么多，如果采用垂直条形，即使旋转轴标签也难以辨认。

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
            legendgroup=name,
        ),
        row=1,
        col=1,
    )
_ = fig.add_vline(
    x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=1
)

max_t = (
    max(
        float(eval_summary["naive_t"].abs().max() or 1.0),
        float(eval_summary["hac_t"].abs().max() or 1.0),
    )
    * 1.1
)
_ = fig.add_trace(
    go.Scatter(
        x=[-max_t, max_t],
        y=[-max_t, max_t],
        mode="lines",
        line={"dash": "dash", "color": COLORS["neutral"], "width": 1},
        name="No adjustment",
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
            marker={"color": color, "size": 7, "opacity": 0.8},
            text=arm["feature"].to_list(),
            name=name,
            legendgroup=name,
            showlegend=False,
        ),
        row=1,
        col=2,
    )

# 显示文字：滞后校正几乎不改变 t 统计量，真正筛掉特征的是 FDR 阈值
fig.update_layout(
    title="The lag correction barely moves the t-statistics; the FDR cut does the work",
    height=620,
    width=1150,
    margin={"l": 210},
    legend={"orientation": "h", "y": -0.14},
)
# 两组图形序列按筛选结果分别绘制排名，因此必须重新指定 y 轴顺序，否则各类别会按图形序列的顺序排列，图中就看不出原本要展示的排名。
fig.update_yaxes(categoryorder="array", categoryarray=top["feature"].to_list(), row=1, col=1)
# 显示文字：平均横截面 Spearman IC
fig.update_xaxes(title_text="Mean cross-sectional Spearman IC", row=1, col=1)
# 显示文字：未经校正的 t 值
fig.update_xaxes(title_text="Unadjusted t", row=1, col=2)
# 显示文字：Newey-West t 值
fig.update_yaxes(title_text="Newey-West t", row=1, col=2)
# 显示文字：左图展示各特征的平均横截面信息系数。右图对比各特征未经校正的 t 统计量与 Newey-West t 统计量，各点都靠近对角线。
show_plotly_with_alt(
    fig,
    "Two panels: each feature's mean cross-sectional information coefficient, and its unadjusted t-statistic against its Newey-West t-statistic, with the points sitting close to the diagonal.",
)

# %% [markdown]
# <a id="the-same-features-against-the-other-declared-horizons"></a>
#
# ### 同一组特征在其他已声明预测期的表现
#
# 上面的筛选只使用一个标签。本案例在 `setup.yaml::labels` 中声明了三个连续型前瞻收益率标签。信号在多长的预测期内仍然有效，决定了依据该信号建立的头寸可以持有多久。如果关联只存在于最短预测期，就不足以支持持仓至最长预测期。
#
# 右图将各特征的平均 IC 除以各自 IC 序列的标准差，这样，关联较弱却稳定的特征就不会被关联较强但波动也较大的特征掩盖。
#
# 使用每个预测期的数据前，都要按各自的截止时间截取，因为预测期越长，前瞻收益率确定得越晚。对同一根 K 线，15 分钟标签可能在预留期开始前就已确定，60 分钟标签却可能要到预留期内才能确定。
#
# **注意。** 采样步长等于一个主标签预测期，因此对于更长的预测期，IC 序列的相邻观测仍有重叠。这样一来，较长预测期内实际独立的观测数少于表面计数，右图的比值比左图的均值更容易受到影响。解读时应关注不同预测期之间的排序，而非任一指标的绝对水平。

# %%
horizon_rows = []
for variant_label, variant_minutes in LABEL_HORIZONS.items():
    variant_seal = (pl.col(DATE_COL) + pl.duration(minutes=variant_minutes)) < HOLDOUT_START
    variant = (
        pl.scan_parquet(CASE_DIR / "labels" / f"{variant_label}.parquet")
        .filter(variant_seal)
        .select([*JOIN_COLS, variant_label])
        .collect()
    )
    frame = eval_sampled.select([*JOIN_COLS, *leaders]).join(variant, on=JOIN_COLS, how="inner")
    horizon_ic_wide = (
        frame.group_by(DATE_COL)
        .agg([pl.corr(f, variant_label, method="spearman").alias(f) for f in leaders])
        .sort(DATE_COL)
    )
    for feature in leaders:
        series = horizon_ic_wide.filter(pl.col(feature).is_finite())[feature]
        # 预测期越长，截止时间就要从预留期边界向前推得越远，剩余数据中可能没有任何时间戳能算出该特征的横截面相关系数。这种情况下，预测期曲线上不绘制该点，也不留空点。
        if series.is_empty():
            continue
        mean_ic = float(series.mean())
        dispersion = float(series.std()) if len(series) > 1 else float("nan")
        horizon_rows.append(
            {
                "feature": feature,
                "horizon": variant_minutes,
                "ic_mean": mean_ic,
                "icir": mean_ic / dispersion if dispersion else float("nan"),
            }
        )
    del variant, frame, horizon_ic_wide

horizon_ic = pl.DataFrame(
    horizon_rows,
    schema={
        "feature": pl.String,
        "horizon": pl.Int64,
        "ic_mean": pl.Float64,
        "icir": pl.Float64,
    },
)
# 显示文字：已为 `{len(horizon_rows)}` 个特征与预测期组合计算预测期曲线
print(f"Horizon profile computed for {len(horizon_rows)} feature-horizon pairs")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Mean IC by forward horizon",
        "IC information ratio by forward horizon",
    ),
    horizontal_spacing=0.12,
)
shown_direction = set()
for feature in leaders:
    profile = horizon_ic.filter(pl.col("feature") == feature).sort("horizon")
    at_primary = profile.filter(pl.col("horizon") == LABEL_HORIZON)["ic_mean"]
    if not len(at_primary):
        continue
    positive = float(at_primary[0]) > 0
    group = "Positive at the primary horizon" if positive else "Negative at the primary horizon"
    style = {
        "color": COLORS["blue"] if positive else COLORS["copper"],
        "width": 2.5 if feature == leader else 1.2,
    }
    for column, column_index in (("ic_mean", 1), ("icir", 2)):
        first = column_index == 1 and group not in shown_direction
        _ = fig.add_trace(
            go.Scatter(
                x=profile["horizon"],
                y=profile[column],
                mode="lines+markers",
                line=style,
                opacity=0.85,
                name=group,
                legendgroup=group,
                showlegend=first,
                hovertext=feature,
            ),
            row=1,
            col=column_index,
        )
    shown_direction.add(group)
_ = fig.add_hline(y=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"})
# 显示文字：不同特征的关联最强时所对应的预测期不尽相同
fig.update_layout(
    title="The horizon a feature is strongest at is not the same for every feature",
    height=500,
    width=1120,
    legend={"orientation": "h", "y": -0.24},
)
for column_index in (1, 2):
    # 显示文字：预测期（分钟）
    fig.update_xaxes(
        title_text="Forward horizon (minutes)",
        tickmode="array",
        tickvals=sorted(LABEL_HORIZONS.values()),
        row=1,
        col=column_index,
    )
# 显示文字：平均横截面 IC
fig.update_yaxes(title_text="Mean cross-sectional IC", row=1, col=1)
# 显示文字：平均 IC / IC 序列的标准差
fig.update_yaxes(title_text="Mean IC / standard deviation of the IC series", row=1, col=2)
# 显示文字：两图均涵盖五分钟、十五分钟和六十分钟预测期。左图展示各特征的平均横截面信息系数，右图展示该均值除以各自 IC 序列标准差所得的比值。
show_plotly_with_alt(
    fig,
    "Two panels across forward horizons of five, fifteen and sixty minutes: the mean cross-sectional information coefficient of each feature, and that mean divided by the standard deviation of its IC series.",
)

# %% [markdown]
# <a id="4-shape-diagnostics"></a>
#
# ## 4. 形态诊断
#
# 秩相关可以说明排序平均而言是否正确，却不能说明这种关系能否用于交易。按特征值将股票分成五个等大的组，再计算各组的平均前瞻收益率，就能看出相关性背后的形态。做多排名最高的股票、做空排名最低的股票，所依赖的是平均收益率从最低组到最高组逐组上升。如果相关系数同样大，中间各组却很平坦，只有两端的组取值极端，通常是少数异常值在起作用。下面的**单调性得分**是组序号与组内平均收益率之间的秩相关系数，因此正一表示每升一组收益率都上升，负一表示每升一组收益率都下降。
#
# **每分钟内分别划分各组，求均值也遵循先分钟内、后分钟间的顺序。**
# 一只股票所在的组表示它在同一分钟有报价的股票中的相对位置，这正是策略选择股票时面对的问题。计算一组的平均收益率时，先对该分钟内组中的股票取平均，再对各分钟取平均，因此无论某分钟有多少只股票报价，该分钟都只计一次。如果用全样本划定分组边界，其他所有分钟的分布都会参与确定当前分钟的边界，于是分组就混合了股票相对于同类的位置和市场相对于其他时点的位置。如果对所有股票在各分钟的观测一次性取平均，最繁忙的分钟就会决定曲线形态。这两种做法都不会报错，却都会使形态诊断与旁边的相关系数回答不同的问题，因为该相关系数已经是先逐分钟计算、再跨分钟取平均的统计量。
#
# 从图中可以看出这样处理的一个结果：特征原值与其横截面 z 分数在每分钟内给出的股票排名完全相同，因此算出的相关系数每一位都相同，现在两者的分组收益率曲线也完全一致。

# %%
N_QUANTILES = 5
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
        min_cross_section=MIN_PERIODS,
    )
    if profile is None:
        continue
    quantile_spreads[feat] = {"q_means": profile.means, "spread": profile.spread}
    monotonicity_scores[feat] = profile.monotonicity

n_monotone = sum(1 for s in monotonicity_scores.values() if abs(s) >= MONOTONICITY_MIN)
# 显示文字：分位数组收益率曲线：在 `{len(monotonicity_scores)}` 个特征中，有 `{n_monotone}` 个特征的曲线呈现足够一致的上升或下降趋势，满足 |单调性得分| >= `{MONOTONICITY_MIN}`。
print(
    f"Quantile profiles: {n_monotone} of {len(monotonicity_scores)} features climb or fall"
    f" steadily enough to reach |monotonicity| >= {MONOTONICITY_MIN}"
)
for feat, score in list(monotonicity_scores.items())[:6]:
    print(f"  {feat:<26} {score:+.2f}")

# %%
QUANTILE_SHADES = [
    COLORS["negative"],
    COLORS["copper"],
    COLORS["neutral"],
    COLORS["amber"],
    COLORS["positive"],
]
if quantile_spreads:
    n_show = min(6, len(quantile_spreads))
    feats_to_show = list(quantile_spreads.keys())[:n_show]
    ncols = min(3, n_show)
    nrows = (n_show + ncols - 1) // ncols
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=feats_to_show,
        vertical_spacing=0.26,
    )
    for idx, feat in enumerate(feats_to_show):
        r, c = divmod(idx, ncols)
        q_means = quantile_spreads[feat]["q_means"]
        _ = fig.add_trace(
            go.Bar(
                x=[f"Q{i + 1}" for i in range(len(q_means))],
                y=q_means,
                marker_color=QUANTILE_SHADES[: len(q_means)],
                showlegend=False,
            ),
            row=r + 1,
            col=c + 1,
        )
    # 显示文字：特征原值与其横截面 z 分数呈现相同的分组收益率形态
    fig.update_layout(
        title="A feature and its cross-sectional twin draw the same profile",
        height=290 * nrows + 110,
        width=1150,
    )
    # 显示文字：平均前瞻收益率
    fig.update_yaxes(title_text="Mean forward return", col=1)
    # 显示文字：每个特征用一幅条形图展示其各分位数组的平均前瞻收益率，特征原值与其横截面 z 分数的图并排展示。
    show_plotly_with_alt(
        fig,
        "One panel per feature, each a bar chart of the mean forward return in every quantile bin of that feature, drawn for a feature and its cross-sectional z-score side by side.",
    )

# %% [markdown]
# <a id="5-redundancy-and-feature-families"></a>
#
# ## 5. 冗余与特征族
#
# 两个候选特征如果对股票池给出相同的排序，就等于把同一份证据计了两次。这有两方面的影响。同时使用两者拟合模型，会让它们分摊原本属于一个特征的权重。筛选时将两者分别计数，则会高估支持某个假设的独立证据有多少。本节找出这样的特征对，再按族归纳整个候选集合，以便判断一个特征族表现出的强度究竟来自一项测量还是多项测量。
#
# 前面首次展示候选集合时已经为特征划分了族，本节直接沿用。

# %% [markdown]
# 计算两两相关性时，只抽取部分时间戳，不使用整个面板。如果两个特征对股票池的排序相似，那么在任何足够大的 K 线样本上也会如此。因此，在整个时段内分散抽取约两百个时间戳就足以判断，成本仅为遍历全量数据的一小部分。

# %%
sample_corr_step = max(1, n_dates // 200)
corr_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_corr_step]
corr_data = eval_panel.filter(pl.col(DATE_COL).is_in(corr_dates)).select(evaluable_features)
corr_matrix = corr_data.to_pandas().corr(method="spearman")

# 统计高度相关的特征对
high_corr_pairs = []
for i in range(len(corr_matrix)):
    for j in range(i + 1, len(corr_matrix)):
        if abs(corr_matrix.iloc[i, j]) > REDUNDANCY_CUT:
            high_corr_pairs.append(
                (corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j])
            )

# 显示文字：冗余阈值：|秩相关系数| > `{REDUNDANCY_CUT}`
print(f"Redundancy cut: |rank correlation| > {REDUNDANCY_CUT}")
# 显示文字：超过阈值的特征对数：`{len(high_corr_pairs)}`
print(f"Feature pairs above the cut: {len(high_corr_pairs)}")

# %% [markdown]
# <a id="association-by-family"></a>
#
# ### 按特征族分析关联性
#
# 同一套分组用两幅图呈现，因为它们回答不同的问题。左图在每个族内对各特征平均 IC 的绝对值取平均，反映该族参与排名的特征通常有多强。右图统计各族参与排名的特征数，并标出其中有多少通过了错误发现率校正，反映这种强度在族内有多普遍。一个族中有一个强特征和十一个弱特征，另一个族中有十二个中等强度的特征，两者的平均值可能相近。只有第二幅图能将它们区分开来，随后还可以从下方的冗余图判断多个特征是否真的提供了多份证据。
#
# 两幅图都只涵盖算出了 IC 的特征，并未包括所有候选特征。被正确性筛选剔除的特征，或在横截面上取值完全相同的特征，都没有可供取平均或校正的关联性结果。各族的全部列数见笔记本开头附近的候选集合表。

# %%
family_ic = {}
fdr_sig_features = eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list()

for feat in ic_results:
    fam = families.get(feat, "other")
    family_ic.setdefault(fam, []).append(
        {
            "feature": feat,
            "ic": ic_results[feat]["mean_ic"],
            "fdr_sig": feat in fdr_sig_features,
        }
    )

family_summary = {}
for fam, feats in sorted(family_ic.items()):
    ics = [f["ic"] for f in feats if f["ic"] is not None]
    n_sig = sum(1 for f in feats if f["fdr_sig"])
    family_summary[fam] = {
        "n_features": len(feats),
        "avg_abs_ic": float(np.mean([abs(ic) for ic in ics])) if ics else 0.0,
        "avg_ic": float(np.mean(ics)) if ics else 0.0,
        "n_fdr_sig": n_sig,
    }

# %%
if family_summary:
    fam_order = sorted(family_summary, key=lambda fam: family_summary[fam]["avg_abs_ic"])
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.5, 0.5],
        subplot_titles=(
            "Mean absolute IC of the family's ranked features",
            "Ranked features per family, and how many cleared BH-FDR",
        ),
        horizontal_spacing=0.22,
    )
    _ = fig.add_trace(
        go.Bar(
            x=[family_summary[fam]["avg_abs_ic"] for fam in fam_order],
            y=fam_order,
            orientation="h",
            marker_color=COLORS["neutral"],
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    _ = fig.add_trace(
        go.Bar(
            x=[family_summary[fam]["n_fdr_sig"] for fam in fam_order],
            y=fam_order,
            orientation="h",
            marker_color=COLORS["blue"],
            name="Cleared BH-FDR",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_trace(
        go.Bar(
            x=[
                family_summary[fam]["n_features"] - family_summary[fam]["n_fdr_sig"]
                for fam in fam_order
            ],
            y=fam_order,
            orientation="h",
            marker_color=COLORS["amber"],
            name="Did not clear",
        ),
        row=1,
        col=2,
    )
    # 显示文字：按关联强度和按关联广度得到的特征族排名不同
    fig.update_layout(
        title="Strength per family and breadth per family are different rankings",
        barmode="stack",
        height=460,
        width=1120,
        margin={"l": 160},
        legend={"orientation": "h", "y": -0.18},
    )
    # 显示文字：族内 |IC| 的平均值
    fig.update_xaxes(title_text="Mean |IC| across the family", row=1, col=1)
    # 显示文字：可计算 IC 的特征数
    fig.update_xaxes(title_text="Features with a computable IC", row=1, col=2)
    # 显示文字：两幅条形图均按特征族展示。左图为族内信息系数绝对值的均值，右图为族内可计算 IC 的特征数，并区分是否通过筛选。
    show_plotly_with_alt(
        fig,
        "Two panels of bars by feature family: the mean absolute information coefficient across the family, and the number of features in it with a computable IC, split by whether they cleared the screen.",
    )

# %% [markdown]
# <a id="the-strongest-redundant-pairs"></a>
#
# ### 冗余程度最高的特征对
#
# 这里按相关性列出特征对的排名，而不展示完整矩阵。特征如此之多，未加掩码的热力图大部分是空白，刻度标签也小得看不清。本节关注的是具体的配对：哪两个候选特征重复提供了同一份证据？每个条形都标出两个特征的名称及各自所属的族，可以看出它们是来自同一族还是横跨两个族。跨族配对最值得关注，因为每族保留一个代表特征的选法无法察觉这种冗余。
#
# 图下方分别统计这两种配对，还单列第三种：特征原值与其自身横截面 z 分数的配对。这类冗余源于特征的构造方式，与数据本身的表现无关。

# %%
RANKED_PAIRS = 20
if high_corr_pairs:
    ranked = sorted(high_corr_pairs, key=lambda pair: abs(pair[2]), reverse=True)[:RANKED_PAIRS]
    pair_labels = [
        f"{left} ({families.get(left, 'other')})  ↔  {right} ({families.get(right, 'other')})"
        for left, right, _ in ranked
    ]
    pair_values = [float(value) for _, _, value in ranked]
    cross_family = sum(
        families.get(left, "other") != families.get(right, "other") for left, right, _ in ranked
    )
    # 将特征原值与其自身的横截面 z 分数配对，相当于重复使用同一项测量。特征族声明已经说明，两者是用两种尺度衡量同一个假设。
    same_twin = sum(left == f"{right}_xs" or right == f"{left}_xs" for left, right, _ in ranked)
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
    # 显示文字：冗余主要集中在特征族内部，跨族冗余较少
    # 显示文字：在开发期抽样 K 线上计算的 Spearman 秩相关系数
    fig.update_layout(
        title="Redundancy concentrates inside the feature families, not across them",
        xaxis_title="Spearman rank correlation across the sampled development bars",
        height=720,
        width=1150,
        margin={"l": 520},
        showlegend=False,
    )
    # 显示文字：水平条形图展示在开发期抽样 K 线上 Spearman 秩相关系数绝对值最大的二十个特征对，每对对应一个条形，绝对值最大的排在最上方。每个条形都标出两个特征的名称、各自所属的族及相关系数，蓝色表示正相关，铜色表示负相关。
    show_plotly_with_alt(
        fig,
        "A horizontal bar chart of the twenty feature pairs whose Spearman rank correlation "
        "across the sampled development bars is largest in size, one bar per pair, ordered "
        "with the largest at the top. Each bar is labelled with both feature names and the "
        "family each belongs to, is annotated with its correlation, and is blue where that "
        "correlation is positive and copper where it is negative.",
    )
    # 显示文字：在相关性最强的 `{len(ranked)}` 个特征对中，有 `{cross_family}` 对横跨两个特征族
    print(f"Of the {len(ranked)} strongest pairs, {cross_family} span two families")
    # 显示文字：在相关性最强的 `{len(ranked)}` 个特征对中，有 `{same_twin}` 对由特征原值与其自身的 z 分数组成
    print(f"Of the {len(ranked)} strongest pairs, {same_twin} are a level against its own z-score")

# %% [markdown]
# <a id="6-triage-and-handoff"></a>
#
# ## 6. 分类决策与交接
#
# 采用本书表 7.2 的规则，所有阈值均取自配置单元格。
#
# | 决策 | 标准 |
# |----------|----------|
# | **PROCEED** | 通过 BH-FDR 校正，**或**两折的方向一致性至少达到 `SIGN_CONSISTENCY_MIN` 且平均 IC 的绝对值至少达到 `IC_THRESHOLD` |
# | **STOP** | 未通过正确性筛选：覆盖率低于 `COVERAGE_MIN`，或重复率高于 `STALENESS_MAX` |
# | **REVISE** | 其余所有情况均保留到后续阶段，在同时使用全部特征拟合模型时再作判断 |
#
# 晋级规则采用**逻辑或**：特征满足任一分支即可判为 PROCEED，因此晋级数可能多于通过校正的特征数。具体触发了哪个分支，记录在台账的 `note` 列中，后续读者可以直接核查决策依据，无须推测。
#
# 两个分支提供的证据性质不同，§7.4 要求明确说明这种区别。第一个是**确认**分支：根据受检特征数量校正显著性水平，再据此拒绝原假设。第二个是**探索**分支：考察关联是否强到值得保留，以及它在两折中的方向是否一致。这是对效应量的判断，并非统计检验。经第二个分支晋级的特征尚未得到确认，最终能否保留，要看它在下游模型中的表现。
#
# `monotonicity` 作为证据写入台账，上述规则**不**读取它。因此，在比较晋级特征数与通过 BH-FDR 校正的特征数时，不应指望形态诊断能解释两者的差异。

# %%
triage = {}
for feat in all_feature_cols:
    if not correctness[feat]:
        triage[feat] = ("STOP", failure_reason[feat])
        continue

    if feat not in ic_results:
        triage[feat] = ("REVISE", "insufficient_data")
        continue

    is_fdr_sig = feat in fdr_sig_features
    sign_con = fold_stats.get(feat, {}).get("sign_consistency", 0)
    abs_ic = abs(ic_results[feat]["mean_ic"])

    if is_fdr_sig:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif sign_con >= SIGN_CONSISTENCY_MIN and abs_ic >= IC_THRESHOLD:
        triage[feat] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feat] = ("REVISE", "not_significant_standalone")

# %% [markdown]
# 台账中每个候选特征占一行，记录其决策及得出该决策所用的全部数值，因此可以根据文件重新推导决策。与台账一同写出的还有长格式的 IC 序列，其中保留了本页每个平均 IC 所依据的逐时间戳观测值。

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
        row["fdr_p"] = float(match["fdr_p"][0])
        row["fdr_sig"] = bool(match["fdr_sig"][0])
    ledger_rows.append(row)

triage_ledger = pl.DataFrame(ledger_rows)
triage_ledger.write_parquet(EVAL_WRITE_DIR / "triage_ledger.parquet")

ic_ts_frames = [
    ts.with_columns(pl.lit(feat).alias("feature")) for feat, ts in ic_timeseries.items()
]
if ic_ts_frames:
    pl.concat(ic_ts_frames).write_parquet(EVAL_WRITE_DIR / "ic_timeseries.parquet")

# 显示文字：已写入 triage_ledger.parquet（`{len(triage_ledger)}` 行）和 ic_timeseries.parquet
print(f"Wrote triage_ledger.parquet ({len(triage_ledger)} rows) and ic_timeseries.parquet")

# %% [markdown]
# <a id="the-funnel"></a>
#
# ### 筛选漏斗
#
# 图中展示搜索了哪些特征、每个阶段留下多少，以及晋级规则的两个分支各贡献了多少。这里用图形展示而非打印数字，是为了让读者从相邻条形的长度差判断每一步筛掉了多少特征。将两个分支分开显示，也能看出这条写作逻辑或的规则在实际结果中是否体现了两条晋级路径。

# %%
arm_counts = {
    note: len([f for f, (d, n) in triage.items() if d == "PROCEED" and n == note])
    for note in ("fdr_significant", "stable_and_above_threshold")
}
funnel_stages = [
    ("Candidates generated upstream", len(all_feature_cols), COLORS["neutral"]),
    ("Cleared the correctness screen", n_pass, COLORS["slate"]),
    ("Computable cross-sectional IC", n_searched, COLORS["copper"]),
    ("Cleared BH-FDR", n_significant_fdr, COLORS["amber"]),
    ("Promoted on the adjustment arm", arm_counts["fdr_significant"], COLORS["blue"]),
    (
        "Promoted on the stability arm",
        arm_counts["stable_and_above_threshold"],
        COLORS["blue_light"],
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
# 显示文字：候选特征通过正确性筛选后，在校正环节止步
# 显示文字：特征数
fig.update_layout(
    title="Candidates clear the correctness screen and then stop at the adjustment",
    xaxis_title="Features",
    height=460,
    width=1000,
    margin={"l": 260, "r": 80},
    showlegend=False,
)
fig.update_yaxes(autorange="reversed")
# 显示文字：条形图统计筛选各阶段剩余的候选特征数，从完整集合开始，依次经过正确性检查、信息系数计算和多重检验校正。
show_plotly_with_alt(
    fig,
    "A bar chart counting the candidate features surviving each stage of the screen, from the full set through the correctness gate and the information coefficient to the multiple-testing adjustment.",
)

# %% tags=["results"]
decisions = dict(triage_ledger.group_by("decision").len().iter_rows())
# 探索分支只考察确认分支未选中的特征。上面的决策采用 if/elif 结构，因此同时满足两个分支条件的特征记在确认分支名下。如果对所有特征统计达到阈值的数量，就会将探索分支的晋级结果与一个它从未从中选取特征的集合比较，并把差异归因于折间一致性，而其中一部分差异其实来自确认分支优先选择。
eligible = [f for f in ic_results if f not in fdr_sig_features]
above_threshold = sum(1 for f in eligible if abs(ic_results[f]["mean_ic"]) >= IC_THRESHOLD)
# 显示文字：`{decisions.get('PROCEED', 0)}` 个特征记为 PROCEED，`{decisions.get('REVISE', 0)}` 个记为 REVISE，`{decisions.get('STOP', 0)}` 个记为 STOP。
print(
    f"{decisions.get('PROCEED', 0)} features are recorded PROCEED,"
    f" {decisions.get('REVISE', 0)} REVISE and {decisions.get('STOP', 0)} STOP."
)
# 显示文字：晋级特征中，`{arm_counts['fdr_significant']}` 个通过确认分支晋级，`{arm_counts['stable_and_above_threshold']}` 个通过探索分支晋级。
print(
    f"Of the promotions, {arm_counts['fdr_significant']} came through the confirmation arm"
    f" and {arm_counts['stable_and_above_threshold']} through the exploration arm."
)
# 显示文字：探索分支从确认分支未选中的 `{len(eligible)}` 个特征中进行选择。其中有 `{above_threshold}` 个达到 `{IC_THRESHOLD}` 的效应量阈值，因此在这组特征中，区分晋级者与其余特征的是折间方向一致性，而非效应量阈值。
print(
    f"The exploration arm chooses among the {len(eligible)} features the confirmation arm"
    f" did not take. Its effect-size bar of {IC_THRESHOLD} is cleared by {above_threshold}"
    " of them, so what separates its promotions from the rest of that group is fold"
    " agreement rather than the bar."
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# <a id="what-the-screen-does"></a>
#
# ### 筛选做了什么
#
# 1. **先剔除预留测试期，再计算任何指标**，剔除的依据是标签值何时确定，而非何时观测到该根 K 线。这样，覆盖率筛选、IC、各分位组的平均收益率以及用于判断冗余的相关系数都只反映开发期的情况。仅用一句话说明这一点还不够，必须用过滤条件落实，再用断言核验。
# 2. **在每个时间戳上计算一次资产间的横截面秩相关系数**。每隔一个标签预测期抽取一个观测值，避免相邻观测预测同一段收益率。然后对这些相关系数取平均，并采用 Newey-West 方法校正标准误，滞后范围覆盖一个交易时段。
# 3. **在报告 p 值之前，先说明搜索了哪些特征。** 只有结合校正所针对的整组检验，才能解释校正结果。这组检验由特征生成规则预先确定，与本次筛选的结果无关。
# 4. 在考察特征能预测什么之前，**先检查它是否有值、取值是否随时间变化**。
#
# <a id="triage-logic"></a>
#
# ### 筛选决策规则
#
# - **PROCEED**：确认或探索两条路径中，任一条提供了特征含有预测信息的证据。将该特征纳入模型训练。
# - **REVISE**：单独看，该特征的预测能力不足以让它直接入选，但仍值得保留，因为同时使用所有特征拟合模型，可能发现逐一筛选时看不到的用途。
# - **STOP**：未通过基本质量检查。
#
# <a id="known-limitations-of-this-screen"></a>
#
# ### 本筛选方法的已知局限
#
# - 衡量各折方向是否一致时，统计的是 IC 为正的折数，而非 IC 与该特征整体 IC 同号的折数。因此，IC 始终为负的特征无论多么稳定，都无法通过探索路径入选。
# - 重复值筛选只统计取值重复的次数，无法判断重复的原因。因此，交易时段标志或离散索引会和停止更新的报价一样，因取值重复而未通过筛选。
# - 分位组按合并后的样本划分，并非在每个时间戳内分别划分，因此形态诊断与 IC 回答的问题略有不同。
# - 最小横截面样本数按每个时间戳的行数判定，而非按特征与标签均非空的配对数判定。因此，对于稀疏特征，即使某个横截面的有效样本很少，该横截面仍可能获得完整权重。
# - 逐一筛选特征是必要的，但仅靠这一步还不够。这里的结果并不表明信号可用于交易，这要由多变量拟合和回测来判断。
#
# **下一步**：`20_strategy_synthesis/02_feature_evaluation.py` 读取每个案例研究的 `evaluation/triage_ledger.parquet`，并将九个案例的筛选结果并列展示。上方的 IC 时序图使用的就是 `evaluation/ic_timeseries.parquet` 中的数据。
