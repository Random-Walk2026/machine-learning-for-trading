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
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="fx-pairs-feature-evaluation"></a>
#
# # 外汇货币对：特征评估
#
# 前两个特征构建阶段为 20 个货币对构建了一张候选特征矩阵。
# 在把任何一列输入模型之前，本笔记本先回答一个必须弄清的问题：单看这一列，能否看出货币对接下来的价格走向？
#
# 在各个前向滚动验证窗口内，逐列检验特征与下一交易日收益率的关系。前向滚动验证的每一折都包含一个训练窗口，紧接着是一段训练时未见过的交易日。这里只读取后面的验证时段，因此评估任何一列时，都不会用到拟合该列估计值时使用过的交易日。样本的最后两年，即从 2024 年起，是留出集。下文加载的文件覆盖留出期，但本笔记本计算所有统计量所用的面板都截止于留出期之前，并额外留出一段间隔，以免读到任何在留出期内才能确定的标签。本笔记本不在这些交易日上做任何度量，直到最终策略成形，才用它们评估一次。
#
# **学习目标**
#
# - 在进行统计推断前，先检查一列有值的频率和数值变化的频率是否足以让它传递信息。
# - 衡量某列当天对 20 个货币对的排序与它们按次日收益率所得的排序有多一致，并为这种每日一致程度的均值估计区间，允许相邻两天的一致程度存在相关性。
# - 根据同时检验的列数进行校正，以免把六十多个 p 值中少数几个较小的值误当成发现。
# - 区分能对货币对进行相对排序的列和描述整个市场的列。后者无法区分各货币对的名次，需要换一种方法检验。
#
# **书中参考**：第 7 章第 7.3 节（单变量特征与标签评估）和第 7.4 节（搜索范围的记录与多重检验）
#
# **前置要求**：`03_financial_features.py` 和 `04_model_based_features.py`
#
# **输出**
#
# - `evaluation/ic_timeseries.parquet`：按折记录每一列在每个交易日的排序一致性得分。得分算出后立即写入，再从文件读回，因此下文的图表和本笔记本中的所有均值都来自已存储的数据。
# - `evaluation/triage_ledger.parquet`：记录每一列的判定及其依据。`20_strategy_synthesis/02_feature_evaluation.py` 从每个案例研究中读取这份文件，比较全部九个案例的判定结果。

# %%
# 中文说明
# 逐列检验每个外汇特征与其所要预测的未来收益率之间的关系。
"""Test each FX feature column on its own against the forward return it is built for."""

import warnings
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, compute_ic_uncertainty
from plotly.subplots import make_subplots
from scipy.stats import spearmanr

from case_studies.utils.feature_engineering import quantile_profile
from utils.artifact_specs import resolve_label_buffer
from utils.cv_splits import generate_cv_splits, load_evaluation_config, select_folds
from utils.data_quality import validate_modeling_inputs
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt

warnings.filterwarnings("ignore", category=FutureWarning)

# %% tags=["parameters"]
# 生产环境默认值。Papermill 可减少货币对数或折数，以进行冒烟测试。
MAX_SYMBOLS = 0
MAX_FOLDS = 0

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 下文的所有标签、窗口和边界均从 `config/setup.yaml` 读取，标签和特征构建阶段也从同一文件获取各自的参数。这里不重复录入文件中的设置，因此更改配置后，这里也会随之更新，避免两处设置悄然出现分歧。
#
# 有四个数值来自人为判断，而非实际测量。它们在此统一设定一次，以免后续比较各自使用就地写入的常量。下面的代码单元会打印这四项设置及其取值，各自的作用如下：
#
# - **覆盖率下限。** 从一列首次有值的交易日起算，该列至少应有多大比例的观测有值。低于下限意味着大部分样本都缺少该列所衡量的信息，算出的任何均值都只代表由该列自身的可用性筛选出来的那些日子。
# - **数值不变率上限。** 对同一货币对，数值不变率指该列连续观测中与前一次取值相同的比例，上限是可容许的最高比例。如果一列大部分时间都在重复昨天的数值，就无法区分今天与昨天，无论原因是标的几乎没有变动，还是数据源已停止更新。
# - **效应量下限。** 最后的探索性筛选要求平均排序一致程度超过这一下限。它比外汇排序策略为赚回所付点差而需要达到的水平低一个数量级，因此超过它只表示跨过最低门槛，并不等于通过检验。
# - **方向一致率。** 同一探索性筛选还要求，一列在各折中表现出相同方向的比例至少达到这一水平。

# %%
CASE_STUDY_ID = "fx_pairs"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
evaluation_config = load_evaluation_config(CASE_STUDY_ID)

JOIN_COLS = ["timestamp", "symbol"]
DATE_COL = "timestamp"
LABEL_COL = setup["labels"]["primary"]
LABEL_BUFFERS = {LABEL_COL: setup["labels"]["buffer"], **setup["labels"]["variant_buffers"]}
LABEL_HORIZONS = {name: int(buffer.rstrip("Dd")) for name, buffer in LABEL_BUFFERS.items()}
LABEL_HORIZON = LABEL_HORIZONS[LABEL_COL]
HOLDOUT_START = date.fromisoformat(str(evaluation_config["holdout_start"]))
REDUNDANCY_CUT = float(setup["features"]["redundancy_cut"])

N_QUANTILES = 5  # 考察关系形状时将货币对划分的组数
MIN_FOLD_DAYS = 5  # 报告一折的均值所需的最少交易日数
MIN_SESSIONS = 20  # 计算一列的均值所需的最少已评分交易日数
MARKET_LEVEL_SHARE = 0.90  # 判定一列描述市场状态时，各货币对取值相同的交易日占比阈值
N_LEADERS = 8  # 纳入时间序列图、分折图和期限图的列数
N_SHAPE_PANELS = 6  # 绘制的分组收益图数量；每一列的得分都会记录
COVERAGE_FLOOR = 0.70
STALENESS_CEILING = 0.50
IC_THRESHOLD = 0.005
STABILITY_THRESHOLD = 0.60

# 显示文字：主标签：`{LABEL_COL}`，即决策后 `{LABEL_HORIZON}` 个交易日的收益率。该期限决定 Newey-West 带宽以及留出集前预留的间隔长度。
print(
    f"Primary label: {LABEL_COL}, the return over the {LABEL_HORIZON} session(s) "
    f"following the decision. It sets the Newey-West bandwidth and the width of the gap "
    f"held open in front of the holdout."
)
for name, horizon in sorted(LABEL_HORIZONS.items(), key=lambda item: item[1]):
    role = "primary" if name == LABEL_COL else "compared against it at the end of part 4"
    # 显示文字：`{name}`：未来 `{horizon}` 个交易日，`{role}`
    print(f"  {name}: {horizon} session(s) forward, {role}")
# 显示文字：留出集：`{HOLDOUT_START}` 至 `{evaluation_config['holdout_end']}`，此处不读取。评估使用留出期之前的交易日。
print(
    f"Holdout: {HOLDOUT_START} to {evaluation_config['holdout_end']}, not read here. "
    f"Evaluation runs on the sessions before it."
)
# 显示文字：若两列排序的 Spearman 相关系数绝对值超过 `{REDUNDANCY_CUT:.2f}`，则将它们计为一份证据，不重复计数（config/setup.yaml，features.redundancy_cut）。
print(
    f"Two columns whose rankings agree above {REDUNDANCY_CUT:.2f} in absolute Spearman "
    f"correlation are treated as one piece of evidence, not two "
    f"(config/setup.yaml, features.redundancy_cut)."
)
# 显示文字：覆盖率下限 `{COVERAGE_FLOOR:.0%}`：一列有值的比例低于该值时，不予检验。
print(
    f"Coverage floor {COVERAGE_FLOOR:.0%}: a column filled in less often than this is not tested."
)
# 显示文字：数值不变率上限 `{STALENESS_CEILING:.0%}`：一列重复前一次取值的比例高于该值时，不予检验。
print(
    f"Staleness ceiling {STALENESS_CEILING:.0%}: a column repeating its previous value "
    f"more often than this is not tested."
)
# 显示文字：效应量下限 `{IC_THRESHOLD}`：只有每日排序一致程度的均值超过该值，探索性筛选才会让该列进入下一阶段。
print(
    f"Effect-size floor {IC_THRESHOLD}: the exploration route promotes only above this "
    f"average agreement per session."
)
# 显示文字：方向一致率 `{STABILITY_THRESHOLD:.0%}`：还要求在全部 `{evaluation_config['n_splits']}` 折中，方向一致的折数占比至少达到该值。
print(
    f"Direction agreement {STABILITY_THRESHOLD:.0%}: and only when at least this share "
    f"of the {evaluation_config['n_splits']} folds point the same way."
)

# %% [markdown]
# <a id="1-build-the-panel-every-statistic-runs-on"></a>
#
# ## 1. 构建计算所有统计量所用的面板
#
# 按货币对和交易日连接三个文件：由价格衍生的特征列、由模型衍生的特征列，以及用于检验这些列的标签。
#
# 模型衍生特征文件中，每个货币对在每个交易日占一行，没有折编号列。估计器按照 `setup.yaml` 指定的时间表重新拟合。`04_model_based_features` 第 2 节解释了为什么拟合得到的特征不以交叉验证折为界。因此，无论后来哪个窗口选中某个交易日，同一货币对在这一天的特征都只有一个取值，无须在多个拟合版本之间选择。
#
# 接下来还要限定评估范围。本笔记本根据实际结果筛选特征列。如果筛选使用的交易日也参与了该列估计值的拟合，得到的只是它对历史的拟合程度，无法说明它能否预测未来。因此，面板只保留各前向滚动验证窗口的并集。
#
# 随后**为每行标上折编号**，生成 `fold` 列，而不是从文件直接读取。因为后文要考察一列在不同窗口间是否稳定，必须知道每行属于哪个窗口。该列现在只记录窗口归属。在旧版数据文件中，同一列还标识生成该行数据的那次拟合，现在不再承担这一作用。

# %%
financial = pl.read_parquet(CASE_DIR / "features" / "financial.parquet")
model_based = pl.read_parquet(CASE_DIR / "features" / "model_based.parquet")
labels = pl.read_parquet(CASE_DIR / "labels" / f"{LABEL_COL}.parquet")

missing_temporal = set(JOIN_COLS).difference(model_based.columns)
if missing_temporal:
    raise ValueError(f"Model-based artifact lacks its key columns: {sorted(missing_temporal)}")
if "fold" in model_based.columns:
    raise ValueError(
        "model_based.parquet carries a fold column; this notebook reads the fold-free "
        "artifact 04_model_based_features writes and would double-count every session"
    )
if model_based.select(pl.struct(JOIN_COLS).is_duplicated().sum()).item():
    raise ValueError("model_based.parquet is not one row per (timestamp, symbol)")

# %% [markdown]
# <a id="derive-the-fold-boundaries-and-close-the-gap-in-front-of-the-holdout"></a>
#
# ### 推导各折边界，在留出集前留足间隔
#
# `generate_cv_splits` 读取标签的交易日历以及 `setup.yaml` 中指定的前向滚动窗口。`04_model_based_features` 也通过相同的调用确定筛选所用的窗口，因此两份笔记本从同一日历中划出了相同的八个窗口。
#
# `outcome_horizon` 参数确保留出集前有足够的间隔。在开发期的最后一个交易日取一个期限为一个交易日的标签，其收益率要到留出期的首个交易日才能确定，因此用这次决策计算统计量，就已经用到了留出集的价格。该参数会剔除标签在留出期开始当天或之后才能确定的所有验证交易日。计数依据是交易日在货币对自身交易序列中的位置，而非日历天数，因此周末或休市不会造成边界偏移。

# %%
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, LABEL_COL, setup)
UNIQUE_DATES = labels.select(DATE_COL).unique().sort(DATE_COL)


def fold_windows(outcome_horizon: str) -> list[dict]:
    # 中文说明
    # 生成前向滚动验证折，在留出集前预留一个标签期限的间隔。
    """Walk-forward folds, with the gap in front of the holdout set by one horizon."""
    splits = generate_cv_splits(
        UNIQUE_DATES,
        case_study_id=CASE_STUDY_ID,
        label_buffer=LABEL_BUFFER,
        outcome_horizon=outcome_horizon,
    )
    return select_folds(splits, range(MAX_FOLDS)) if MAX_FOLDS > 0 else splits


def validation_rows(splits: list[dict]) -> pl.DataFrame:
    # 中文说明
    # 取出各前向滚动验证窗口内的交易日，并标上窗口编号。
    #
    # 各窗口互不重叠，每个交易日最多属于一个窗口，因此编号没有歧义。若某个窗口没有选中任何行，就抛出异常，而不直接略过该窗口：数据文件应覆盖每个验证交易日，若缺口未被发现，统计结果的形式虽不变，实际参与计算的观测却会减少。
    """The sessions inside each walk-forward validation window, stamped with its id.

    The windows do not overlap, so a session belongs to at most one of them and the stamp
    is unambiguous. A window that selects no row raises rather than being dropped: the
    artifact is supposed to cover every validation session, and a silent gap here would
    thin a statistic without changing its shape.
    """
    frames = []
    for split in splits:
        fold = int(split["fold"])
        val_start = pd.Timestamp(split["val_start"]).date()
        val_end = pd.Timestamp(split["val_end"]).date()
        rows = model_based.filter(
            pl.col(DATE_COL).is_between(val_start, val_end, closed="both")
        ).with_columns(pl.lit(fold, dtype=pl.Int64).alias("fold"))
        if not len(rows):
            raise ValueError(
                f"Window {fold} validates over {val_start}..{val_end} and the model-based "
                f"artifact, which spans {model_based[DATE_COL].min()}.."
                f"{model_based[DATE_COL].max()}, carries no row in it"
            )
        frames.append(rows)
    if not frames:
        raise ValueError("No walk-forward window was configured")
    return pl.concat(frames).sort([DATE_COL, "symbol"])


# %%
splits = fold_windows(LABEL_BUFFER)
validation_temporal = validation_rows(splits)
duplicate_keys = validation_temporal.group_by(JOIN_COLS).len().filter(pl.col("len") > 1)
if len(duplicate_keys):
    raise ValueError("The validation windows overlap on timestamp and symbol")

for fold in sorted(validation_temporal["fold"].unique().to_list()):
    window = validation_temporal.filter(pl.col("fold") == fold)
    # 显示文字：窗口 `{fold}`：验证期 `{window[DATE_COL].min()}`..`{window[DATE_COL].max()}`
    print(f"  Window {fold}: validation {window[DATE_COL].min()}..{window[DATE_COL].max()}")

# %%
eval_panel = (
    validation_temporal.join(financial, on=JOIN_COLS, how="inner")
    .join(labels, on=JOIN_COLS, how="inner")
    .sort([DATE_COL, "symbol"])
)
dropped = len(validation_temporal) - len(eval_panel)
if dropped:
    raise ValueError(
        f"{dropped:,} of {len(validation_temporal):,} validation rows have no matching "
        f"row in features/financial.parquet or labels/{LABEL_COL}.parquet, so the three "
        f"files do not cover the same pairs and sessions"
    )

if MAX_SYMBOLS > 0:
    selected_symbols = sorted(eval_panel["symbol"].unique().to_list())[:MAX_SYMBOLS]
    eval_panel = eval_panel.filter(pl.col("symbol").is_in(selected_symbols))

financial_cols = [column for column in financial.columns if column not in JOIN_COLS]
temporal_cols = [column for column in model_based.columns if column not in JOIN_COLS]
all_feature_cols = financial_cols + temporal_cols

# %% [markdown]
# <a id="check-the-panel-before-measuring-anything-on-it"></a>
#
# ### 在计算统计量前检查面板
#
# 推导各折边界时已经在留出集前预留了间隔。下面的检查验证连接文件后间隔仍然有效。检查针对的是本笔记本实际用于计算所有统计量的数据框，也只有这个数据框值得检查。如果同一货币对在同一交易日出现两次，相当于给一次观测加了双倍权重，因此组合键也必须保持唯一。
#
# 有一个数值要根据数据推导：一个交易日至少要有多少个货币对提供报价，当日的排序才值得分析。仅凭少数几个货币对算出的秩相关系数大多反映噪声，因此下限设为面板中货币对总数的四分之一，即二十个货币对中至少有五个。根据实际加载的数据推导下限，而不写死数值，这样在缩减货币对数量运行时，下限也会随之降低，避免剔除所有交易日。

# %%
assert eval_panel[DATE_COL].max() < HOLDOUT_START, "Evaluation panel reaches the holdout"
if eval_panel.select(JOIN_COLS).n_unique() != len(eval_panel):
    raise ValueError("Evaluation panel has duplicate timestamp-symbol rows")

n_rows = len(eval_panel)
n_symbols = eval_panel["symbol"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()
MIN_PERIODS = max(3, n_symbols // 4)
# 显示文字：面板：`{n_rows:,}` 行，涵盖 `{n_dates:,}` 个交易日和 `{n_symbols}` 个货币对，取自 `{eval_panel['fold'].n_unique()}` 个窗口的验证时段
print(
    f"Panel: {n_rows:,} rows over {n_dates:,} sessions and {n_symbols} pairs, "
    f"drawn from the validation stretches of {eval_panel['fold'].n_unique()} windows"
)
# 显示文字：交易日范围为 `{eval_panel[DATE_COL].min()}` 至 `{eval_panel[DATE_COL].max()}`
print(f"Sessions run {eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}")
# 显示文字：候选特征：`{len(financial_cols)}` 个价格衍生特征 + `{len(temporal_cols)}` 个模型衍生特征 = `{len(all_feature_cols)}` 个
print(
    f"Candidates: {len(financial_cols)} price-derived + {len(temporal_cols)} "
    f"model-derived = {len(all_feature_cols)}"
)
# 显示文字：只有至少 `{MIN_PERIODS}` 个货币对同时具备特征值和收益率时，才进行当日排序
print(f"A session is ranked only when at least {MIN_PERIODS} pairs have both values")

# %% [markdown]
# <a id="what-the-candidates-are"></a>
#
# ### 候选特征有哪些
#
# 仅列出六十个列名，很难看出究竟在检验什么。按每列背后的经济或建模思路分组，就能看出实际搜索范围有多集中：有几个特征族，每个族内的列都只是用四五个不同长度的回看窗口度量该族所代表的同一个概念。因此，第 6 部分要考察列间相关性，第 4 部分的多重检验校正也要覆盖全部特征，不能按族分别进行。
#
# 这里按列名分组，因为特征构建阶段根据所属的特征族为列命名。如果某个列名不匹配任何特征族，本笔记本就无法说明该列代表什么。因此，遇到这样的列名时，程序会停止运行，不会将它归入“其他”组。


# %%
def assign_feature_family(feature_name: str) -> str:
    # 中文说明
    # 将外汇特征列映射到其所依据的经济或建模思路。
    """Map an FX feature column to the economic or modeling idea it comes from."""
    family_map = [
        (["kalman_"], "trend and level"),
        (["hmm_"], "dollar regime"),
        (["arima_"], "return forecast"),
        (["rank_"], "cross-sectional rank"),
        (["zscore", "channel_pos", "mom_skip"], "mean reversion"),
        (["ret_"], "momentum"),
        (["vol_gk", "vol_cc", "vol_ratio", "avg_range"], "volatility"),
        (["sharpe_", "accel_"], "risk-adjusted momentum"),
        (["usd_factor", "usd_corr"], "dollar factor"),
        (["rsi", "bollinger", "price_to_ma"], "oscillator and trend"),
        (["max_dd"], "drawdown"),
    ]
    lowered = feature_name.lower()
    for prefixes, family in family_map:
        if any(prefix in lowered for prefix in prefixes):
            return family
    return "other"


# %%
families = {feature: assign_feature_family(feature) for feature in all_feature_cols}
unfamiliar = sorted(name for name, family in families.items() if family == "other")
if unfamiliar:
    raise ValueError(
        f"{len(unfamiliar)} columns match no feature family, so the artifact carries "
        f"names this notebook cannot describe: {unfamiliar}"
    )

family_table = (
    pl.DataFrame(
        {
            "family": list(families.values()),
            "source": [
                "model-derived" if feature in temporal_cols else "price-derived"
                for feature in families
            ],
            "feature": list(families),
        }
    )
    .group_by(["source", "family"])
    .agg(pl.len().alias("columns"), pl.col("feature").sort().str.join(", ").alias("names"))
    # 否则，列数相同的两个特征族将按分组操作碰巧输出的先后排列。该顺序在不同次运行中会变化，因此读者重新运行笔记本时，看到的表格顺序可能与这里打印的不同。
    .sort(["source", "columns", "family"], descending=[False, True, False])
)
with pl.Config(tbl_rows=family_table.height, tbl_width_chars=260, fmt_str_lengths=200):
    display(family_table)

# %% [markdown]
# <a id="2-two-screens-that-come-before-any-inference"></a>
#
# ## 2. 统计推断前的两项筛查
#
# 检验一列大多为空值或大多重复同一个数值的数据，得到的 p 值毫无意义，外观却与其他 p 值无异。这两种情形都很容易发现，因此在计算任何相关系数之前就先行处理。
#
# 第一项筛查针对整个面板，检查其中的数值是否可用，例如有无无穷值、负价格，或大到不可能是实际收益率的数值。筛查区分错误与警示。遇到错误时，笔记本停止运行。警示则指出某列的数值量级异常，但未必有错。例如，`kalman_smoothness` 是状态空间模型所估计方差的倒数，按其定义，数值没有上界，因此每次运行都会触发绝对值大小检查。

# %%
validate_modeling_inputs(
    features_df=eval_panel,
    label_df=eval_panel,
    feature_cols=all_feature_cols,
    label_col=LABEL_COL,
    join_cols=JOIN_COLS,
    asset_col="symbol",
    max_abs_return=0.5,
    fail_on_critical=True,
)

# %% [markdown]
# 第二项筛查逐列进行，衡量两个指标。
#
# **覆盖率**指一列有值的交易日所占的比例。计算从该列首次有值的交易日开始，而非从面板起点开始。这样，回看窗口较长的列就不会因为早期尚无足够历史数据可供计算而被拉低覆盖率。
#
# **数值不变率**指同一货币对的连续观测中，与前一次取值相同的比例。解读时要考虑该列的构造方式：二十个货币对的百分位排名只有二十种取值，如果排序持续稳定，某个货币对长期位居前列，连续数周排名不变也不代表数据源有问题。应在这一指标的能力范围内解读它：它能找出无法区分今天与昨天的列，却无法分辨究竟是数据源停止更新，还是数据本身变化缓慢。

# %%
coverage = {}
staleness = {}
for feature in all_feature_cols:
    non_null = eval_panel.filter(pl.col(feature).is_not_null())
    if len(non_null) == 0:
        coverage[feature] = 0.0
    else:
        first_date = non_null[DATE_COL].min()
        eligible = eval_panel.filter(pl.col(DATE_COL) >= first_date)
        coverage[feature] = len(non_null) / len(eligible)

    chronological = eval_panel.select(JOIN_COLS + [feature]).sort(["symbol", DATE_COL])
    unchanged = chronological.select(
        (pl.col(feature) == pl.col(feature).shift(1).over("symbol")).sum()
    ).item()
    comparable = chronological.select(
        pl.col(feature).shift(1).over("symbol").is_not_null().sum()
    ).item()
    staleness[feature] = float(unchanged) / max(comparable, 1)

correctness = {
    feature: coverage[feature] >= COVERAGE_FLOOR and staleness[feature] <= STALENESS_CEILING
    for feature in all_feature_cols
}
failed_features = [feature for feature, passed in correctness.items() if not passed]
# 显示文字：共有 `{len(correctness) - len(failed_features)}` 列（总计 `{len(correctness)}` 列）在至少 `{COVERAGE_FLOOR:.0%}` 的交易日有值，且重复前值的交易日占比不超过 `{STALENESS_CEILING:.0%}`
print(
    f"{len(correctness) - len(failed_features)} of {len(correctness)} columns are filled "
    f"in on at least {COVERAGE_FLOOR:.0%} of their sessions and repeat on at most "
    f"{STALENESS_CEILING:.0%} of them"
)
if failed_features:
    screened_out = pl.DataFrame(
        {
            "feature": failed_features,
            "family": [families[feature] for feature in failed_features],
            "coverage": [coverage[feature] for feature in failed_features],
            "staleness": [staleness[feature] for feature in failed_features],
        }
    ).sort("feature")
    with pl.Config(tbl_rows=screened_out.height):
        display(screened_out)

# %% [markdown]
# 排序之前还要单独划出一组特征。有些列描述的是整个市场，例如美元今天变动了多少，或模型判断市场处于何种波动状态，因此在同一交易日，所有货币对的取值都相同。这样的列无法给货币对排序，本笔记本所计算的相关系数对它也没有定义。这些列仍然有用：模型可以同时读取市场特征和排序特征，从而学到排序在市场动荡的一周会有不同的表现。这里将市场特征单独划出，以免对其进行本就不适用的检验，再将结果报告为检验失败。

# %%
date_level_features = []
for feature in all_feature_cols:
    if not correctness[feature]:
        continue
    values_per_date = eval_panel.group_by(DATE_COL).agg(
        pl.col(feature).drop_nulls().n_unique().alias("n_values")
    )
    fraction_constant = float((values_per_date["n_values"] <= 1).mean())
    if fraction_constant > MARKET_LEVEL_SHARE:
        date_level_features.append(feature)

# 显示文字：有 `{len(date_level_features)}` 列在同一交易日对整个市场只有一个取值，无法给货币对排序：
print(
    f"{len(date_level_features)} columns hold one value for the whole market on a "
    f"session and cannot rank the pairs:"
)
for feature in date_level_features:
    print(f"  {feature} ({families[feature]})")

# %% [markdown]
# <a id="3-does-the-columns-ranking-agree-with-tomorrows"></a>
#
# ## 3. 特征列的排序与次日收益率的排序一致吗？
#
# 这一阶段的核心度量是每个交易日一个数值。每天先按该列的取值对货币对排序，再按随后实际获得的收益率排序，计算两种排序之间的秩相关系数。这个相关系数就是**信息系数**，它恰好回答了多空排序策略关心的问题：关键不在于该列能否预测收益率的具体数值，而在于它能否把货币对的相对次序排对。取值为 0 表示没有排序相关性，1 表示次序完全一致，-1 表示次序完全相反。反向排序与正向排序同样有用，因为策略可以反过来交易。
#
# 每个交易日得到一个这样的数值，因此每列都会产生一个序列，用序列均值概括其表现。保存下来的是这个日度序列，后续所有计算也都以它为依据。这里不会把所有货币对在所有交易日的观测合在一起计算一个相关系数，因为那回答的是另一个问题。也不会对各折均值再取平均，因为那样会给长短不同的折赋予相同权重。
#
# 还需要为均值估计一个区间，而常规区间公式假设每天的数值与前一天无关。**Newey-West** 方法放宽了这个假设：它估计每个交易日的数值与邻近交易日的相关程度，并据此调整区间宽度。需要考虑多少个相邻交易日由标签期限决定，因为两次决策至少要相隔这么久，各自的结果才不再覆盖任何相同的交易日。


# %%
def compute_cross_sectional_ic(
    df: pl.DataFrame,
    feature: str,
    return_col: str,
    min_periods: int = 5,
) -> pl.DataFrame:
    # 中文说明
    # 每个交易日计算一个秩相关系数，按日期排列，并标明所属的折。
    """One rank correlation per session, in date order, carrying the fold it came from."""
    rows = []
    for group in df.partition_by(DATE_COL, maintain_order=True):
        valid = group.select([feature, return_col]).drop_nulls()
        if len(valid) < min_periods:
            continue
        ic, _ = spearmanr(valid[feature].to_numpy(), valid[return_col].to_numpy())
        if np.isfinite(ic):
            rows.append(
                {
                    DATE_COL: group[DATE_COL][0],
                    "fold": int(group["fold"][0]),
                    "ic": float(ic),
                    "n_obs": len(valid),
                }
            )
    return pl.DataFrame(rows).sort(DATE_COL) if rows else pl.DataFrame()


# %%
evaluable_features = [
    feature
    for feature in all_feature_cols
    if correctness[feature] and feature not in date_level_features
]
computed = []
for feature in evaluable_features:
    series = compute_cross_sectional_ic(
        eval_panel, feature=feature, return_col=LABEL_COL, min_periods=MIN_PERIODS
    )
    if len(series) >= MIN_SESSIONS:
        computed.append(series.with_columns(pl.lit(feature).alias("feature")))

IC_SERIES_SCHEMA = {
    "feature": pl.String,
    DATE_COL: pl.Date,
    "fold": pl.Int64,
    "ic": pl.Float64,
    "n_obs": pl.Int64,
}
# 先将 IC 序列写入文件，再在下文读回。这样，绘图和计算均值都使用文件中保存的数据，
# 不会用到可能与文件内容不一致的内存副本。
ic_series_frame = (
    pl.concat(computed).select(*IC_SERIES_SCHEMA).cast(IC_SERIES_SCHEMA)
    if computed
    else pl.DataFrame(schema=IC_SERIES_SCHEMA)
)
ic_series_frame.write_parquet(EVAL_DIR / "ic_timeseries.parquet")

# %% [markdown]
# 从这里开始，所有分析都读取刚写入的文件。均值、区间、分折汇总和图表都来自同一份已存储的序列，因此读者从磁盘加载的正是得出最终判定所用的数据。

# %%
stored_ic = pl.read_parquet(EVAL_DIR / "ic_timeseries.parquet")
ic_timeseries = {
    part["feature"][0]: part.drop("feature").sort(DATE_COL)
    for part in stored_ic.partition_by("feature")
}
ic_results = {
    feature: compute_ic_hac_stats(series, ic_col="ic", label_horizon=LABEL_HORIZON)
    for feature, series in ic_timeseries.items()
}

print(
    f"Wrote and read back evaluation/ic_timeseries.parquet: {len(stored_ic):,} scored "
    f"sessions over {len(ic_results)} of {len(evaluable_features)} eligible columns"
)

# %% [markdown]
# <a id="the-series-behind-the-average"></a>
#
# ### 均值背后的序列
#
# 平均 IC 概括了整个序列，却看不出两种最值得留意的模式：一种关联仅在某一时段出现，另一种关联则在不同折之间改变符号。日度序列是这一阶段的主要分析对象，因此先画出序列，再展示由它算出的标量。均值配有三种区间，因为三种方法对每日 IC 之间的依赖关系有不同的假设：朴素方法将各日视为相互独立，Newey-West 方法根据序列实际呈现的自相关性调整区间宽度，分块自助法则以连续时段为单位重采样，而非逐日重采样。

# %%
IC_ROLLING_WINDOW = 63
BOOT_BOUNDS = ("ci_boot_lower", "ci_boot_upper")

leaders = sorted(ic_results, key=lambda name: abs(ic_results[name]["mean_ic"]), reverse=True)[
    :N_LEADERS
]
ic_uncertainty = {
    feature: compute_ic_uncertainty(ic_timeseries[feature], horizon=LABEL_HORIZON, ic_col="ic")
    for feature in leaders
}
leader = leaders[0] if leaders else None
if leader:
    leader_series = ic_timeseries[leader].with_columns(
        pl.col("ic").rolling_mean(IC_ROLLING_WINDOW).alias("rolling")
    )
# 显示文字：平均 IC 绝对值最大的特征：`{leader}`
print(f"Leading feature by absolute mean IC: {leader}")

# %%
if leader:
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.6, 0.4],
        subplot_titles=(
            "Daily IC of the leading feature, under its rolling mean",
            "Mean IC against three ways of bounding it",
        ),
        horizontal_spacing=0.16,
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
            name=f"{IC_ROLLING_WINDOW}-session mean",
        ),
        row=1,
        col=1,
    )
    _ = fig.add_hline(
        y=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=1
    )

# %% [markdown]
# 另一幅子图对同一组特征在同一坐标轴上展示三种区间，背景中的灰色带表示朴素区间。调整方向并不固定：IC 正自相关会使 Newey-West 区间变宽，负自相关则使其变窄。主标签是未来一个交易日的收益率，相邻 IC 衡量的窗口互不重叠，因此几乎没有由窗口重叠带来的影响需要校正。解读时应关注区间宽度相差多少，而非差值的正负。对于期限较长的标签，窗口确实存在重叠，调整的影响也更大。后面的期限对比图将比较这些标签。


# %%
def interval_arms(features: list[str], lower: str, upper: str) -> dict:
    # 中文说明
    # 根据区间的上下界生成非对称的 Plotly 误差棒。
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
    interval_features = list(reversed(leaders))
    means = [ic_uncertainty[name]["mean_ic"] for name in interval_features]
    _ = fig.add_trace(
        go.Scatter(
            x=means,
            y=interval_features,
            mode="markers",
            marker={"color": COLORS["neutral"], "size": 1, "opacity": 0.0},
            error_x=interval_arms(interval_features, "ci_naive_lower", "ci_naive_upper")
            | {"color": COLORS["silver_muted"], "thickness": 9, "width": 0},
            name="Naive interval",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=means,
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
    # 显示文字：每日 IC 在零线上下波动，平均 IC 接近零
    fig.update_layout(
        title="A small average IC sits inside a daily series that swings across zero",
        height=560,
        width=1150,
        margin={"l": 60, "r": 200},
        legend={"orientation": "h", "y": -0.18},
    )
    # 显示文字：每日 Spearman IC
    fig.update_yaxes(title_text="Daily Spearman IC", row=1, col=1)
    # 显示文字：验证期交易日；均值按 `{IC_ROLLING_WINDOW}` 个交易日滚动计算
    fig.update_xaxes(
        title_text=f"Validation session; mean rolls over {IC_ROLLING_WINDOW} sessions",
        row=1,
        col=1,
    )
    # 显示文字：每日 Spearman IC 的均值及 95% 区间
    fig.update_xaxes(title_text="Mean daily Spearman IC, 95% intervals", row=1, col=2)
    # 显示文字：图分左右两幅。左图展示排名首位特征的每日秩相关系数随时间的变化，密集的曲线在负一到一的整个范围内波动。叠加的滚动均值线始终接近零，仅在零线两侧小幅起伏。右图展示各领先特征列的平均秩相关系数及其三种区间：朴素区间、Newey-West 区间和分块自助法区间。对每一列，三种区间的宽度都很接近，每个区间都跨过零，或有一端非常接近零。
    show_plotly_with_alt(
        fig,
        "Two panels. On the left, the daily rank correlation of the leading feature "
        "against time, a dense band swinging across the full range from minus one to "
        "one, with a rolling mean drawn over it that stays close to zero and wanders "
        "only slightly either side. On the right, the mean rank correlation of each "
        "leading column with three intervals drawn around it - naive, Newey-West and "
        "block-bootstrap. The three are close to the same width for every column, and "
        "each interval reaches across zero or ends very near it.",
    )

# %% [markdown]
# <a id="did-the-folds-agree-or-was-it-one-window"></a>
#
# ### 各折的结果一致，还是仅有一个窗口起作用？
#
# 八年的均值既可能来自持续八年的同一种微弱效应，也可能来自仅在一年出现的强效应，只有后一种情况值得怀疑。因此，在每一折各自的验证时段内重新计算同样的均值，再比较各折的结果。
#
# 汇总时，统计的是各折中方向与该列全期方向一致的比例，而非均值为正的折所占的比例。能稳定地把货币对按相反次序排列的列，与能按正确次序排列的列同样可以用于交易。如果根据均值为正的频率评分，那么即使反向排序完全稳定，也会因评分规则本身而无法进入下一阶段。

# %%
fold_stats = {}
for feature, full_stats in ic_results.items():
    fold_means = []
    for fold in sorted(ic_timeseries[feature]["fold"].unique().to_list()):
        fold_values = (
            ic_timeseries[feature].filter(pl.col("fold") == fold).sort(DATE_COL)["ic"].to_numpy()
        )
        if len(fold_values) >= MIN_FOLD_DAYS:
            fold_means.append(float(np.mean(fold_values)))
    if not fold_means:
        continue
    direction = 1 if full_stats["mean_ic"] >= 0 else -1
    sign_consistency = sum((value * direction) > 0 for value in fold_means) / len(fold_means)
    fold_stats[feature] = {
        "n_folds": len(fold_means),
        "direction": "positive" if direction > 0 else "negative",
        "sign_consistency": sign_consistency,
        "worst_fold_ic": min(fold_means),
        "best_fold_ic": max(fold_means),
        "median_fold_ic": float(np.median(fold_means)),
        "fold_ics": fold_means,
    }

# 显示文字：已为 `{len(fold_stats)}` 列生成逐折汇总
print(f"Fold-by-fold summary built for {len(fold_stats)} columns")

# %% [markdown]
# 下图每一行都展示各折的均值、这些均值的中位数，以及与该列总体方向最相悖的一折。沿着一行看，可以分辨某列的证据是反复出现，还是仅来自一个窗口。图中标出的是表现最差的一折，未必是均值最低的一折，因为对反向排序的列而言，均值最低的一折恰好表现最好。


# %%
def signed_direction(feature: str) -> int:
    # 中文说明
    # 特征的总体 IC 为正时取 +1，为负时取 -1。
    """+1 where the feature's overall IC is positive, -1 where it is negative."""
    return 1 if fold_stats[feature]["direction"] == "positive" else -1


# %%
stability_features = [name for name in reversed(leaders) if name in fold_stats]
fig = go.Figure()
_ = fig.add_trace(
    go.Scatter(
        x=[value for name in stability_features for value in fold_stats[name]["fold_ics"]],
        y=[name for name in stability_features for _ in fold_stats[name]["fold_ics"]],
        mode="markers",
        marker={"color": COLORS["neutral"], "size": 8, "opacity": 0.6},
        name="Fold mean",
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
        x=[
            min(fold_stats[name]["fold_ics"], key=lambda value: value * signed_direction(name))
            for name in stability_features
        ],
        y=stability_features,
        mode="markers",
        marker={
            "color": COLORS["negative"],
            "size": 12,
            "symbol": "x-thin",
            "line": {"width": 2, "color": COLORS["negative"]},
        },
        name="Fold furthest against the feature's own direction",
    )
)
_ = fig.add_vline(x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"})
# 显示文字：多数领先特征的 IC 在不同折中正负不一
# 显示文字：折内每日 Spearman IC 的均值
fig.update_layout(
    title="Folds disagree on the sign of most leading features",
    xaxis_title="Mean daily Spearman IC within the fold",
    height=520,
    width=1000,
    margin={"l": 200},
    legend={"orientation": "h", "y": -0.16},
)
# 显示文字：每个领先特征占一行，每个点表示一折的平均秩相关系数，菱形表示各折均值的中位数，叉号标出与特征自身方向最相悖的一折。每一行在零线两侧都有点。对大多数行，各折均值的分布跨度是中位数到零点距离的数倍。
show_plotly_with_alt(
    fig,
    "One row per leading feature, with a point for each fold's mean rank correlation, a "
    "diamond at the median fold and a cross on the fold furthest against the feature's "
    "own direction. Every row has points on both sides of the zero rule, and on most "
    "rows the spread across folds is several times the distance of the median from "
    "zero.",
)

# %% [markdown]
# <a id="4-what-was-searched-and-what-that-costs"></a>
#
# ## 4. 搜索了哪些特征，代价是什么？
#
# 假设六十多个特征列都无法预测某个标签，按常用的百分之五显著性水平逐列检验，仍会有大约三列得到显著结果，因为这正是百分之五显著性水平的含义。只有结合产生该 p 值的整组检验，才能解读它，因此要先明确检验范围，再对整个集合进行校正。
#
# 这里没有任何一列是在看到排序一致性得分后才选入的。价格衍生列依据 `setup.yaml` 中的窗口清单构建，所有回看窗口都在构建特征前确定。模型衍生列来自 `04_model_based_features` 拟合的三个估计器：对每个货币对的价格应用局部线性趋势滤波器，对美元拟合双状态市场模型，并分别预测每个货币对的收益率。每个估计器都将自身拟合产生的量作为特征。
#
# 这里采用 **Benjamini-Hochberg** 方法校正。它不要求每个 p 值都通过一个严格得多的统一门槛，而是先对 p 值排序，再找出可以认定为发现的最大集合，同时将其中错误发现的预期比例控制在同样的百分之五以内。这里分别报告校正前后达到显著水平的列数，同时给出使用朴素区间时的列数，便于读者看出每次校正对结果的影响。

# %%
searched_set = {
    "columns the feature stages generated": len(all_feature_cols),
    "of those, filled in and moving enough to test": sum(correctness.values()),
    "of those, able to rank the pairs and scored": len(ic_results),
    "label horizons the case study declares": len(LABEL_HORIZONS),
}
for description, count in searched_set.items():
    print(f"{description}: {count}")

# %%
feature_names = list(ic_results)
hac_p_values = [
    value if np.isfinite(value := ic_results[feature]["p_value"]) else 1.0
    for feature in feature_names
]
fdr_result = benjamini_hochberg_fdr(hac_p_values, alpha=0.05, return_details=True)

eval_summary = pl.DataFrame(
    {
        "feature": feature_names,
        "source": [
            "model_based" if feature in temporal_cols else "financial" for feature in feature_names
        ],
        "ic_mean": [ic_results[feature]["mean_ic"] for feature in feature_names],
        "naive_t": [ic_results[feature]["naive_t_stat"] for feature in feature_names],
        "hac_se": [ic_results[feature]["hac_se"] for feature in feature_names],
        "hac_t": [ic_results[feature]["t_stat"] for feature in feature_names],
        "hac_p": hac_p_values,
        "fdr_p": list(fdr_result["adjusted_p_values"]),
        "fdr_sig": list(fdr_result["rejected"]),
    },
    # 显式声明各列类型，这样即使缩小运行规模后没有可计算的 IC，得到的数据框仍可供下文的布尔筛选使用，不会所有列都是空值类型。
    schema={
        "feature": pl.String,
        "source": pl.String,
        "ic_mean": pl.Float64,
        "naive_t": pl.Float64,
        "hac_se": pl.Float64,
        "hac_t": pl.Float64,
        "hac_p": pl.Float64,
        "fdr_p": pl.Float64,
        "fdr_sig": pl.Boolean,
    },
).sort(pl.col("ic_mean").abs(), descending=True)

n_naive = sum(abs(ic_results[feature]["naive_t_stat"]) > 1.96 for feature in feature_names)
n_hac = sum(hac_p < 0.05 for hac_p in hac_p_values)
n_fdr = int(fdr_result["n_rejected"])
# 显示文字：将各交易日视为相互独立时，在 5% 水平上显著的列数：`{n_naive}`
print(f"Columns clearing 5% treating each session as independent: {n_naive}")
# 显示文字：用 Newey-West 调整区间宽度后，在 5% 水平上显著的列数：`{n_hac}`
print(f"Columns clearing 5% once Newey-West rescales the interval: {n_hac}")
# 显示文字：对整组检验进行 Benjamini-Hochberg 校正后，在 5% 水平上显著的列数：`{n_fdr}`
print(f"Columns clearing 5% after Benjamini-Hochberg over the set: {n_fdr}")

leading_row = eval_summary.row(0, named=True) if len(eval_summary) else None
if leading_row:
    # 显示文字：平均排序一致程度的绝对值最大的是 `{leading_row['feature']}`，日均值为 `{leading_row['ic_mean']:+.4f}`，Newey-West t 统计量为 `{leading_row['hac_t']:+.2f}`
    print(
        f"Largest agreement in absolute terms: {leading_row['feature']}, "
        f"mean {leading_row['ic_mean']:+.4f} per session, "
        f"Newey-West t {leading_row['hac_t']:+.2f}"
    )

# %% [markdown] tags=["results"]
# 特征构建阶段生成了 63 列，其中 59 列的覆盖率和数值变化频率足以进行检验，54 列能够对货币对排序，因此在 8 折中对这 54 列进行了评分。用 Newey-West 调整区间宽度后，其中一列达到百分之五的显著性水平；对整组检验进行 Benjamini-Hochberg 校正后，没有一列仍然显著。accel_63_126 的平均排序一致程度绝对值最大，日均值为 -0.0178，Newey-West t 统计量为 -1.85。该列对货币对的排序与收益率排序呈微弱的负相关，且与零无显著差异。

# %%
top_n = min(20, len(eval_summary))
top = eval_summary.head(top_n).sort("ic_mean")

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Ranked mean IC, split by the false-discovery decision",
        "Newey-West leaves most t-statistics near naive estimates",
    ),
    horizontal_spacing=0.18,
)
for cleared, color, name in (
    (True, COLORS["blue"], "Cleared BH-FDR"),
    (False, COLORS["amber"], "Did not clear"),
):
    arm = top.filter(pl.col("fdr_sig") == cleared)
    _ = fig.add_trace(
        go.Bar(
            x=arm["ic_mean"],
            y=arm["feature"],
            orientation="h",
            marker_color=color,
            text=[f"{value:+.3f}" for value in arm["ic_mean"]],
            textposition="inside",
            name=name,
        ),
        row=1,
        col=1,
    )

# %% [markdown]
# 另一幅子图比较朴素方法与 Newey-West 方法的推断结果。点越接近对角线，说明序列相关性校正带来的变化越小；偏离对角线的点则显示在哪些特征上，这项校正会对显著性筛选产生较大影响。

# %%
fig.add_trace(
    go.Scatter(
        x=eval_summary["naive_t"],
        y=eval_summary["hac_t"],
        mode="markers",
        marker={"color": COLORS["blue"], "size": 7, "opacity": 0.75},
        text=eval_summary["feature"],
        showlegend=False,
    ),
    row=1,
    col=2,
)
finite_t = [
    abs(float(value))
    for column in ("naive_t", "hac_t")
    for value in eval_summary[column]
    if np.isfinite(value)
]
if finite_t:
    t_limit = max(finite_t) * 1.05
    fig.add_trace(
        go.Scatter(
            x=[-t_limit, t_limit],
            y=[-t_limit, t_limit],
            mode="lines",
            line={"color": COLORS["neutral"], "dash": "dash"},
            showlegend=False,
        ),
        row=1,
        col=2,
    )
# 显示文字：控制错误发现率后，没有候选特征列达到显著水平
fig.update_layout(
    title="No candidate column clears the false-discovery adjustment",
    height=620,
    width=1100,
    margin={"l": 180},
    barmode="relative",
    legend={"orientation": "h", "y": -0.16},
)
# 显示文字：每日 Spearman IC 的均值
fig.update_xaxes(title_text="Mean daily Spearman IC", row=1, col=1)
# 显示文字：朴素 t 统计量
fig.update_xaxes(title_text="Naive t-statistic", row=1, col=2)
# 显示文字：Newey-West t 统计量
fig.update_yaxes(title_text="Newey-West t-statistic", row=1, col=2)
# 显示文字：图分左右两部分。左图用水平条表示各候选列的平均秩相关系数，从上到下由最大正值经零排到最小负值。每个条形都标有数值，颜色均为图例中表示未通过错误发现率校正的颜色。右图以朴素 t 统计量为横轴、Newey-West t 统计量为纵轴。各点沿对角线分布，说明校正窗口重叠对 t 统计量的影响很小。
show_plotly_with_alt(
    fig,
    "Two panels. On the left, horizontal bars of mean rank correlation for the candidate "
    "columns, ranked from the most positive at the top through zero to the most negative "
    "at the bottom, each labelled with its value and all drawn in the single colour the "
    "legend gives to columns that did not clear the false-discovery adjustment. On the "
    "right, the Newey-West t-statistic against the naive one, with the points lying "
    "along the diagonal, so correcting for overlap moves the t-statistics very little.",
)

# %% [markdown]
# <a id="the-same-columns-against-the-longer-labels"></a>
#
# ### 用更长期限的标签评估同一组特征列
#
# 上面的评估都以次日收益率为标签。本案例还设定了未来一周和未来一个月的收益率。一个特征列能持续提供多久的信息，决定了据此建立的头寸可以持有多久。如果一列的排序只与次日收益率排序一致，那么它支持的是每日调仓的策略，而每日调仓也意味着每天都要付出买卖价差。
#
# 每个标签都按自身期限在留出集之前留出间隔，因此一个月标签的评估期比一天标签略短。除了平均值，第二幅图还给出各折均值的平均值与折间标准差之比，以区分在多折中反复出现的弱相关与仅来自单个窗口的较强相关。


# %%
def build_horizon_panel(label_name: str) -> pl.DataFrame:
    # 中文说明
    # 将验证行与一个预先设定的标签连接，并在验证期末尾按该标签的期限留出间隔。
    """Join the validation rows to one declared label, with that label's own end gap."""
    label_frame = pl.read_parquet(CASE_DIR / "labels" / f"{label_name}.parquet")
    panel = (
        validation_rows(fold_windows(LABEL_BUFFERS[label_name]))
        .join(financial, on=JOIN_COLS, how="inner")
        .join(label_frame, on=JOIN_COLS, how="inner")
        .sort([DATE_COL, "symbol"])
    )
    if MAX_SYMBOLS > 0:
        panel = panel.filter(pl.col("symbol").is_in(selected_symbols))
    return panel


# %%
horizon_rows = []
for label_name, horizon in sorted(LABEL_HORIZONS.items(), key=lambda item: item[1]):
    panel = build_horizon_panel(label_name)
    assert panel[DATE_COL].max() < HOLDOUT_START, f"{label_name} panel reaches the holdout"
    for feature in leaders:
        series = compute_cross_sectional_ic(
            panel, feature=feature, return_col=label_name, min_periods=MIN_PERIODS
        )
        if len(series) < 20:
            continue
        fold_means = [
            float(part["ic"].mean())
            for part in series.partition_by("fold")
            if len(part) >= MIN_FOLD_DAYS
        ]
        dispersion = float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else np.nan
        horizon_rows.append(
            {
                "feature": feature,
                "horizon": horizon,
                "ic_mean": float(series["ic"].mean()),
                "icir": float(np.mean(fold_means)) / dispersion if dispersion else np.nan,
            }
        )

horizon_ic = pl.DataFrame(horizon_rows)
# 显示文字：已计算 `{len(horizon_rows)}` 个特征与预测期限组合的期限分析结果
print(f"Horizon profile computed for {len(horizon_rows)} feature-horizon pairs")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Mean IC by forward horizon",
        "Fold-level information ratio by forward horizon",
    ),
    horizontal_spacing=0.12,
)
shown_direction = set()
for feature in leaders if horizon_rows else []:
    profile = horizon_ic.filter(pl.col("feature") == feature).sort("horizon")
    if not len(profile):
        continue
    positive = float(profile["ic_mean"][0]) > 0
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
# 显示文字：排名靠前的特征列与较长期限收益率排序的相关程度高于与次日收益率排序的相关程度
fig.update_layout(
    title="The leading columns agree more with the longer horizons than the next day",
    height=520,
    width=1100,
    legend={"orientation": "h", "y": -0.22},
)
horizon_ticks = sorted(LABEL_HORIZONS.values())
for column_index in (1, 2):
    # 显示文字：预测期限（交易日）
    fig.update_xaxes(
        title_text="Forward horizon (sessions)",
        tickmode="array",
        tickvals=horizon_ticks,
        row=1,
        col=column_index,
    )
# 显示文字：平均 Spearman IC
fig.update_yaxes(title_text="Mean Spearman IC", row=1, col=1)
# 显示文字：各折 IC 均值的平均值 / 各折 IC 均值的标准差
fig.update_yaxes(title_text="Mean fold IC / dispersion across folds", row=1, col=2)
# 显示文字：两幅图均以预测期限为横轴，取值为一个、五个和二十一个交易日。每条线代表一个排名靠前的特征列，颜色表示该列在主预测期限上的 IC 符号。左图展示平均秩相关系数。在一个交易日的期限上，各条线紧聚于零附近，随后呈扇形散开：正值组上升，负值组中的部分线进一步下降，因此期限越长，与标签的秩相关程度越高。右图展示同一组特征列按折计算的信息比率。各条线随期限的变化平缓得多，且始终位于起点所在的零线一侧。
show_plotly_with_alt(
    fig,
    "Two panels against forward horizon, at one, five and twenty-one sessions, with one "
    "line per leading column coloured by the sign it takes at the primary horizon. On "
    "the left, mean rank correlation: the lines fan out from a tight cluster near zero "
    "at one session, the positive group rising and part of the negative group falling "
    "further, so agreement with the label is larger at the longer horizons. On the "
    "right, the same columns as a fold-level information ratio, where the lines are much "
    "flatter across horizons and stay on the side of zero they started.",
)

# %% [markdown]
# <a id="5-is-the-relationship-the-shape-a-ranking-strategy-needs"></a>
#
# ## 5. 这种关系的形态符合排序策略的需要吗？
#
# 秩相关系数只是一个数，无法呈现背后的关系形态。某列与次日收益率排序相关，可能是因为排在最前面的几个货币对表现良好，其余都是噪声，也可能是因为这种关系在排序中段发生反转。仅看平均值，两种情形可能并无区别。做多最高组、做空最低组的策略需要看到平均收益率逐组上升，仅仅两端有差异还不够。
#
# 因此，每个交易日都按该列的值对货币对排序，分成五组，再分别计算当天各组货币对随后取得的平均收益率。然后对各交易日的组均值再取平均，每个交易日只计一次。这对应于逐日调仓的投资组合所获得的收益，也与上面计算秩相关时同样以交易日为单位，因此两项指标可以直接比较。
#
# 分组边界在**每个交易日内**单独确定，只使用当天的二十个值。人们很容易想到用整个样本一次性划定边界，这种做法值得指出，因为它出了问题也没有明显迹象：用全样本划分时，其他所有交易日的特征值都会影响分组边界。因此，在市场平静的一周里，所有货币对都会落入低值组，分组结果反映的就成了市场何时波动较大，而无法说明哪些货币对排名最高。
#
# 将交易日纳入分组分析与纳入秩相关计算有两个相同的条件：当天必须有足够多的货币对同时具备该列的值和收益率，排序才有意义；该列也必须有足够多这样的交易日可供计算平均值。如果两项分析使用不同的样本，同一列的得分与分组形态就会反映不同周的情况。
#
# 组号与组内平均收益率之间的秩相关系数，概括了分组形态有多接近单调的阶梯。每个已评分列都计算这一指标，并将它与该列的判定一同记入评估记录表。下图展示平均秩相关系数绝对值最大的几列。分类规则不使用这项得分，因为非阶梯形态提示应换一种方式对该列建模，并不足以成为剔除它的理由。

# %%
monotonicity_scores = {}
quantile_spreads = {}
for feature in eval_summary["feature"].to_list():
    profile = quantile_profile(
        eval_panel,
        feature,
        LABEL_COL,
        date_col=DATE_COL,
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_PERIODS,
    )
    if profile is None or profile.periods_used < MIN_SESSIONS:
        continue
    quantile_spreads[feature] = profile.means
    monotonicity_scores[feature] = profile.monotonicity

features_to_show = list(quantile_spreads)[:N_SHAPE_PANELS]
# 显示文字：已有 `{len(quantile_spreads)}` 列完成分组收益分析，已评分列共 `{len(eval_summary)}` 列。下图展示平均秩相关系数绝对值最大的 `{len(features_to_show)}` 列：
print(
    f"Bucket profile built for {len(quantile_spreads)} of the {len(eval_summary)} scored "
    f"columns; the {len(features_to_show)} with the largest average agreement are drawn:"
)
if features_to_show:
    shape_table = pl.DataFrame(
        {
            "feature": features_to_show,
            "family": [families[name] for name in features_to_show],
            "staircase_score": [monotonicity_scores[name] for name in features_to_show],
        }
    ).sort("feature")
    with pl.Config(tbl_rows=shape_table.height):
        display(shape_table)

# %%
if quantile_spreads:
    figure_rows = (len(features_to_show) + 2) // 3
    fig = make_subplots(rows=figure_rows, cols=3, subplot_titles=features_to_show)
    quantile_colors = [
        COLORS["negative"],
        COLORS["copper"],
        COLORS["neutral"],
        COLORS["amber"],
        COLORS["positive"],
    ]
    for index, feature in enumerate(features_to_show):
        row, column = divmod(index, 3)
        fig.add_trace(
            go.Bar(
                x=[f"Q{quantile + 1}" for quantile in range(N_QUANTILES)],
                y=quantile_spreads[feature],
                marker_color=quantile_colors,
                showlegend=False,
            ),
            row=row + 1,
            col=column + 1,
        )
    # 显示文字：逐日分组既能呈现单调形态，也能呈现非单调形态
    fig.update_layout(
        title="Bucketing within the session shows monotone and non-monotone shapes alike",
        height=280 * figure_rows,
        width=1000,
    )
    # 各图共用同一纵轴范围，以免调整刻度后把微弱的分组效应放大得像强效应。
    span = max(abs(value) for feature in features_to_show for value in quantile_spreads[feature])
    fig.update_yaxes(range=[-1.1 * span, 1.1 * span], tickformat=".0e")
    for row in range(1, figure_rows + 1):
        # 显示文字：平均次日收益率
        fig.update_yaxes(title_text="Mean next-day return", row=row, col=1)
    # 显示文字：小图按网格排列，每幅图对应一个排名靠前的特征列，展示按该列取值从低到高逐日划分的五组货币对各自的平均次日收益率。所有小图共用同一纵轴范围。有些列的平均收益率逐组单调上升或下降，有些则在中间转向，或在中间某组达到极值。可见，相近的平均相关系数可以来自截然不同的分组形态。
    show_plotly_with_alt(
        fig,
        "A small-multiple grid, one panel per leading column, each showing the mean "
        "next-day return of the five within-session buckets from the lowest to the "
        "highest value of that column. All panels share one vertical range. Some rise "
        "or fall monotonically across the buckets, and others turn in the middle or put "
        "their extreme in an interior bucket, so a similar mean correlation is produced "
        "by quite different shapes.",
    )

# %% [markdown]
# <a id="6-how-much-of-this-is-the-same-evidence-counted-twice"></a>
#
# ## 6. 有多少证据被重复计算了？
#
# 开头的特征族表显示，有几种思路分别用了四个或五个回看窗口来衡量。由此产生的两列对货币对的排序可能极为接近，模型同时使用两者也得不到额外信息，而第 4 部分的多重检验校正已经把它们当作两个不同的问题，为两次检验付出了代价。
#
# 这里计算每两列之间的秩相关系数，只抽取部分验证交易日，这对如此粗略的排序已经足够。将相关程度超过阈值的列对按顺序列出。面对五十多个列名，这种列表仍然易读，完整的相关矩阵就很难阅读了。
#
# 把这些列对连接起来，按连接的传递关系分组：如果 A 与 B 的排序高度相关，B 与 C 也高度相关，那么即使没有直接比较过 A 与 C，三者也算作同一份证据。每组选择一列作为代表，先选各折平均秩相关系数的中位数绝对值最大的列，若并列则选折间表现最稳定的列。成为代表并不会让该列自动进入下一阶段，它仍须在下文接受单独判定。如果代表列未能入选，整组也就没有贡献。
#
# 阅读分组表时，要留意是否有一个组囊括了矩阵中的大多数列。在单一阈值下按传递关系连接会产生链式效应：一列与相邻列的相关程度刚过阈值，相邻列与下一列也刚过阈值，如此下去，最初的列就可能与几乎毫无共同之处的列分在同一组。`weakest_link` 列反映这种现象到了什么程度，它给出维系组内连接的最小相关系数绝对值。如果这个值紧贴阈值，而组内又包含大多数列，就说明分组是链式连接的结果，不能据此认定这些列可以互换。因此，这里只报告分组结果，不据此剔除任何列。


# %%
sample_step = max(1, n_dates // 200)
sample_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]
correlation_data = eval_panel.filter(pl.col(DATE_COL).is_in(sample_dates)).select(
    evaluable_features
)
correlation_matrix = correlation_data.to_pandas().corr(method="spearman")

high_correlation_pairs = []
for left_index in range(len(correlation_matrix)):
    for right_index in range(left_index + 1, len(correlation_matrix)):
        correlation = float(correlation_matrix.iloc[left_index, right_index])
        if np.isfinite(correlation) and abs(correlation) > REDUNDANCY_CUT:
            high_correlation_pairs.append(
                {
                    "left": str(correlation_matrix.columns[left_index]),
                    "right": str(correlation_matrix.columns[right_index]),
                    "correlation": correlation,
                }
            )

high_correlation_pairs.sort(key=lambda row: abs(row["correlation"]), reverse=True)
# 显示文字：有 `{len(high_correlation_pairs)}` 对列的秩相关系数绝对值超过 `{REDUNDANCY_CUT:.2f}`，共比较了 `{len(evaluable_features) * (len(evaluable_features) - 1) // 2}` 对列
print(
    f"{len(high_correlation_pairs)} column pairs agree above "
    f"{REDUNDANCY_CUT:.2f} in absolute rank correlation, out of "
    f"{len(evaluable_features) * (len(evaluable_features) - 1) // 2} pairs compared"
)

# %% [markdown]
# <a id="which-column-stands-for-its-group"></a>
#
# ### 哪一列代表所在组？
#
# 先将上面的列对合并成组，再从每组中选出一列。没有各折汇总结果的列，在计算各折指标之前就已被筛出，因此无法按这一标准比较。这类列排在组内最后，仍保留在组中。


# %%
def cluster_key(feature: str) -> tuple[float, float]:
    # 中文说明
    # 组内排序先看各折平均秩相关系数的中位数绝对值，越大越靠前；若并列，则折间表现越稳定越靠前。
    """Rank within a group: largest median fold agreement, then steadiest across folds."""
    stats = fold_stats.get(feature)
    if not stats:
        return (-1.0, 0.0)
    return (abs(stats["median_fold_ic"]), -float(np.std(stats["fold_ics"], ddof=0)))


# %%
component_of: dict[str, str] = {feature: feature for feature in evaluable_features}


def root(feature: str) -> str:
    # 中文说明
    # 沿连接关系逐级查找，返回该列当前所属组的标识。
    """Label of the group a column currently sits in, following the links transitively."""
    while component_of[feature] != feature:
        component_of[feature] = component_of[component_of[feature]]
        feature = component_of[feature]
    return feature


for pair in high_correlation_pairs:
    left_root, right_root = root(pair["left"]), root(pair["right"])
    if left_root != right_root:
        component_of[left_root] = right_root

clusters: dict[str, list[str]] = {}
for feature in evaluable_features:
    clusters.setdefault(root(feature), []).append(feature)

representative = {}
for members in clusters.values():
    chosen = max(members, key=cluster_key)
    for member in members:
        representative[member] = chosen

redundant_clusters = {name: members for name, members in clusters.items() if len(members) > 1}
# 显示文字：`{len(evaluable_features)}` 个已评分列合并为 `{len(clusters)}` 组，其中 `{len(redundant_clusters)}` 组包含多个列
print(
    f"{len(evaluable_features)} scored columns collapse to {len(clusters)} groups, of "
    f"which {len(redundant_clusters)} hold more than one column"
)
group_rows = [
    {
        "stands_for": representative[members[0]],
        "columns_in_group": len(members),
        "median_fold_ic": fold_stats[representative[members[0]]]["median_fold_ic"],
        "fold_spread": float(np.std(fold_stats[representative[members[0]]]["fold_ics"], ddof=0)),
        "weakest_link": min(
            (
                abs(pair["correlation"])
                for pair in high_correlation_pairs
                if representative[pair["left"]] == representative[members[0]]
            ),
            default=float("nan"),
        ),
    }
    for members in redundant_clusters.values()
    if representative[members[0]] in fold_stats
]
if group_rows:
    group_table = pl.DataFrame(group_rows).sort("columns_in_group", descending=True)
    with pl.Config(tbl_rows=group_table.height):
        display(group_table)


# %%
def pair_label(pair: dict) -> str:
    # 中文说明
    # 列出两个成员的名称，并标出其中作为组代表的成员。
    """Name both members, marking whichever of them stands for their group."""
    return " / ".join(
        f"{member}*" if representative[member] == member else member
        for member in (pair["left"], pair["right"])
    )


# %%
if high_correlation_pairs:
    correlation_plot = pl.DataFrame(
        [
            {"pair": pair_label(pair), "correlation": pair["correlation"]}
            for pair in high_correlation_pairs[:20]
        ]
    ).sort("correlation")
    fig = go.Figure(
        go.Bar(
            x=correlation_plot["correlation"],
            y=correlation_plot["pair"],
            orientation="h",
            marker_color=[
                COLORS["blue"] if value > 0 else COLORS["copper"]
                for value in correlation_plot["correlation"]
            ],
            text=[f"{value:+.2f}" for value in correlation_plot["correlation"]],
            textposition="inside",
        )
    )
    # 显示文字：许多构造出的特征包含几乎相同的排序信息
    # 显示文字：在抽样验证交易日上计算的秩相关系数，* 表示所在组的代表列
    fig.update_layout(
        title="Many engineered features carry nearly identical rank information",
        xaxis_title=(
            "Rank correlation on sampled validation sessions; "
            "* marks the column standing for its group"
        ),
        height=650,
        width=1000,
        margin={"l": 320},
    )
    # 显示文字：水平条表示相关程度最高的特征列对的秩相关系数绝对值。每行列出两个列名，并用星号标出其中作为组代表的列。每个条形都超过 0.95，最长的达到 1.00，表明每对特征列给出的横截面排序几乎完全相同。
    show_plotly_with_alt(
        fig,
        "Horizontal bars of absolute rank correlation for the most correlated pairs of "
        "feature columns, each row labelling the two columns and marking with an "
        "asterisk the one standing for its group. Every bar reaches past 0.95 and the "
        "longest reach 1.00, so these pairs order the cross-section almost "
        "identically.",
    )

# %% [markdown]
# <a id="7-one-decision-per-column"></a>
#
# ## 7. 逐列作出判定
#
# 本阶段交付的并非入围名单，而是依照本书的三种类别对每一列作出的判定，并附上相应证据。
#
# - `PROCEED`：值得进入多变量分析。这一步不作模型选择，也不说明训练出的模型最终是否使用该列。
# - `REVISE`：本次检验没有发现可用的信息，但其检验范围有限。描述整体市场而非单个货币对的列，以及只有与另一列结合才显现效果的列，都归入此类，因为逐列计算秩相关无法识别这两种作用。
# - `STOP`：该列未通过第 2 部分的筛查。对它做任何度量都没有意义，因此没有计算指标。
#
# 有两条路径可以得到 `PROCEED` 判定，评估记录表会注明每一列走的是哪一条。第一条是确认路径：在预先声明的搜索范围内对错误发现率进行校正后，该列仍然显著。第二条是本书第 7.4 节所说的探索，而非确认：如果该列在多数折中的相关方向一致，且效应大小超过下限，就让它进入下一阶段。设置这条路径，是因为在仅含二十个货币对的横截面上，几乎没有特征能通过多重检验校正，下一阶段可能无从建模。经探索路径入选的列尚未得到确认，读者可通过记录表中的 `note` 列区分这两条路径。

# %%
fdr_significant = set(eval_summary.filter(pl.col("fdr_sig"))["feature"].to_list())
triage = {}
for feature in all_feature_cols:
    if not correctness[feature]:
        triage[feature] = ("STOP", "correctness_fail")
    elif feature in date_level_features:
        triage[feature] = ("REVISE", "date_level_conditioner")
    elif feature not in ic_results:
        triage[feature] = ("REVISE", "insufficient_validation_data")
    elif feature in fdr_significant:
        triage[feature] = ("PROCEED", "fdr_significant")
    elif (
        fold_stats.get(feature, {}).get("sign_consistency", 0) >= STABILITY_THRESHOLD
        and abs(ic_results[feature]["mean_ic"]) >= IC_THRESHOLD
    ):
        triage[feature] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feature] = ("REVISE", "weak_standalone_association")

# %% [markdown]
# <a id="write-the-ledger"></a>
#
# ### 写入评估记录表
#
# 评估记录表不仅保存判定，还保留作出判定所依据的各项指标：平均秩相关系数及其 Newey-West t 统计量、校正后的 p 值、该列的总体相关方向及有多少折与其同向、形态得分，以及第 2 部分的两项筛查指标。读者若不认同这套规则，可以直接根据同一文件另行推导规则，无须重新运行任何步骤。

# %%
ledger_rows = []
for feature in all_feature_cols:
    decision, note = triage[feature]
    summary_match = eval_summary.filter(pl.col("feature") == feature)
    ledger_rows.append(
        {
            "feature": feature,
            "family": families[feature],
            "source": "model_based" if feature in temporal_cols else "financial",
            "ic_mean": ic_results.get(feature, {}).get("mean_ic"),
            "hac_t": ic_results.get(feature, {}).get("t_stat"),
            "hac_p": ic_results.get(feature, {}).get("p_value"),
            "fdr_p": summary_match["fdr_p"][0] if len(summary_match) else None,
            "fdr_sig": bool(summary_match["fdr_sig"][0]) if len(summary_match) else False,
            "fold_direction": fold_stats.get(feature, {}).get("direction"),
            "sign_consistency": fold_stats.get(feature, {}).get("sign_consistency"),
            "worst_fold_ic": fold_stats.get(feature, {}).get("worst_fold_ic"),
            "monotonicity": monotonicity_scores.get(feature),
            "coverage": coverage[feature],
            "staleness": staleness[feature],
            "decision": decision,
            "note": note,
        }
    )

triage_ledger = pl.DataFrame(ledger_rows).sort(["decision", "feature"])
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")

print(f"Wrote evaluation/triage_ledger.parquet: one row for each of {len(triage_ledger)} columns")
decision_table = (
    triage_ledger.group_by(["decision", "note"])
    .agg(pl.len().alias("columns"))
    .sort(["decision", "note"])
)
with pl.Config(tbl_rows=decision_table.height):
    display(decision_table)

# %% [markdown] tags=["results"]
# 评估记录表对 63 列作出了 27 个 PROCEED、32 个 REVISE 和 4 个 STOP 判定。这 27 列全部通过探索路径入选，因此本案例没有任何一列凭借已确认的关联进入下一阶段。下一阶段的起点是一组候选特征，而非已经证实的发现。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 逐列检验可以回答一个特征单独使用时是否含有关于标签的信息。它无法回答用多个特征建立的模型能否用于交易。这两个问题的答案往往并不一致，因此本书的每个案例都单独考察第二个问题。
#
# 读者可将这套步骤应用于自己的数据，沿用其执行顺序，并理解每一步为何安排在这个位置。
#
# 1. 在计算任何指标之前，先按标签自身的期限在留出集前留出间隔，确保本应在最终评估时首次使用的价格不会被任何诊断提前读到。
# 2. 先剔除大部分值缺失或大部分时间取值不变的列。识别这些列的成本很低，而它们产生的 p 值在形式上与其他列毫无区别。
# 3. 在每个决策时点分别计算秩相关系数，再对所得序列取平均。用能考虑相邻交易日相关性的估计方法为均值构造区间，避免假设各交易日彼此独立。
# 4. 在采信均值前，先看各折的结果是否一致。以该列自身的总体方向为基准衡量一致性，使反向排序不会仅因方向相反而被淘汰。
# 5. 先声明搜索范围，再解读其中的 p 值，并对声明范围内的全部检验统一进行校正。
# 6. 逐列记录判定及其依据。如果只列入围名单，就会丢掉判定理由，而这些理由正是下一阶段需要的信息。
#
# 解读结果时有三点限制。秩相关只能衡量始终沿同一方向变化的关系，因此，如果一列只有通过与另一列交互才起作用，或只有超过某个阈值才起作用，这里就看不出其效果，所以将它归入 `REVISE` 而非 `STOP`。探索路径依据效应的稳定性和大小决定是否入选，不要求统计显著性，因此经此路径得到 `PROCEED` 判定的列仍是候选特征，尚不能视为已证实的发现。此外，货币对只有二十个，每日秩相关系数仅由二十个观测值估计，因此每日序列本身噪声就很大，需要用整段时期的数据求平均才有解释价值。这也正是此处必须逐折查看结果的原因。
#
# **下一步**：`06_linear.py` 拟合首批同时使用多个特征列的模型。它使用同一份特征矩阵，并不按这里记录的判定选择输入：评估记录表说明逐列检验发现了什么，并不限制模型可以使用哪些特征。
