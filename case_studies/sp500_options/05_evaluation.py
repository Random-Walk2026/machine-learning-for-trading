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
# <a id="sp-500-options-feature-evaluation"></a>
#
# # 标普 500 期权：特征评估
#
# 本案例在距到期约一个月时卖出*跨式组合*，即同一标的、相同行权价和到期日的平值看涨与看跌期权各一份，然后持有到期。`03_financial_features` 和 `04_model_based_features` 共同构造了候选特征面板，记录拟开仓当日对各标的已经可知的量。这里逐个候选提问：在策略会交易的日子里，按这个量给当日可交易的标的排序，顺序是否与各标的跨式组合随后实现的收益排序一致？
#
# 逐个考察只是筛选，不能决定是否交易。若某个量只有与其他量组合才有信息，这里看不出来；策略在支付期权交易成本后能否赚钱，这里也不回答。前一个问题交给后续建模笔记本，后一个交给第 16 至 18 章。
#
# **读取内容**：`features/financial.parquet`、`features/model_based.parquet`，以及 `labels/` 中的标签文件。
#
# **写入内容**：`evaluation/triage_ledger.parquet` 每个候选一行，记下本次收集的证据及相应处理决定，供第 20 章的跨案例笔记本读取；另写 `evaluation/ic_timeseries.parquet`，保存第 2 节绘制的逐日排序一致性序列。建模笔记本不读取这两份结果，而是使用完整特征面板。
#
# **学习目标**
#
# - 测量每日某个量给可交易资产排出的名次与后续收益名次有多一致，再对一段时期取平均。
# - 考虑连续交易日开立的仓位在时间上重叠，结果相互依赖，据此扩大平均值的不确定性区间。
# - 对所有候选同时提出相同问题时，提高单项结果需跨过的显著性门槛。
# - 检查关联在两个测量时期是否都成立，或仅由其中一个时期产生。
# - 给每个候选记录所获处理决定及证据，交付后续章节读取。
#
# **书中对应内容**：第 7 章 §7.3（单变量特征与标签评估）和 §7.4（搜索核算与多重检验）；有关搜索控制还可参阅第 8 章 §8.6（组合特征与控制搜索）。
#
# **前置笔记本**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb)。

# %%
# 中文说明
# 标普 500 期权的特征评估。
#
# 统一检验第 8 章的金融特征及第 9 章的时间序列特征与前瞻收益标签的关系，生成用于诊断的特征筛选台账。
"""Feature Evaluation - S&P 500 Options.

Consolidated evaluation of Ch8 financial features and Ch9 temporal features
against forward return labels. Produces a diagnostic triage ledger.
"""

from datetime import date, datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, compute_ic_uncertainty
from plotly.subplots import make_subplots

from case_studies.utils.feature_engineering import (
    assign_families,
    families_from_config,
    quantile_profile,
)
from utils import style
from utils.artifact_specs import resolve_label_buffer_unit
from utils.cv_splits import generate_cv_splits, load_evaluation_config
from utils.data_quality import top_entities
from utils.paths import get_case_study_dir
from utils.style import (  # 导入 COLORS 时会注册 ml4t 的 Plotly 模板。
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
# 正式运行的默认配置，测试时由 Papermill 覆盖。
# 零表示纳入所有标的。
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="the-one-month-holding-period-read-from-the-configuration"></a>
#
# ### 从配置读取一个月的持有期
#
# 距到期约一个月时卖出跨式并持有至到期，今天开仓与明天开仓的两笔交易在存续期内几乎全程重叠。本笔记本有三处必须对应一个完整持有期：平滑每日排序一致性序列的窗口、不确定性计算要容许的滞后数，以及第二种测量的预测期限。三者均根据 `config/setup.yaml` 中声明的同一个数推导，改变持有期时便会同步变化。

# %%
CASE_STUDY_ID = "sp500_options"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

JOIN_COLS = ["timestamp", "symbol"]
DATE_COL = "timestamp"

_setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
HOLD_SESSIONS = int(_setup["features"]["hold_sessions"])
IC_ROLLING_WINDOW = HOLD_SESSIONS

# %% [markdown]
# <a id="the-five-thresholds-this-notebook-screens-on"></a>
#
# ### 本笔记本使用的五项筛选阈值
#
# 阈值都不是根据本批数据估计的。它们体现哪些证据足以传给建模章节的判断，集中在这里声明，读者可以改动其中一项后重跑。
#
# | 设置 | 决定什么 |
# |---|---|
# | `COVERAGE_MIN` | 候选在面板中有值的行占比必须达到此门槛，否则剔除。低于门槛时，测出的关系只来自一个尚未刻画其特征的标的与日期子集。 |
# | `STALENESS_MAX` | 若候选沿用前一日数值的行占比超过门槛，则剔除。很少变化的量无论与标签多相关，都难以在相邻交易之间重新排列各标的。 |
# | `FDR_ALPHA` | 同时检验所有候选后，允许在被称为显著的候选中错误发现所占的比例。 |
# | `SIGN_CONSISTENCY_MIN` | 通过第二条晋级路径，要求候选在至少这一比例的验证时期内指向相同方向。 |
# | `IC_THRESHOLD` | 候选除方向一致外，还须达到的排序一致性幅度。该门槛按筛选能够分辨的尺度设定，并非策略获利所要求的数值；在当前长度、仅有两个时期的面板上，更小的一致性难与零区分。 |
#
# `REDUNDANCY_CUT` 不是筛选门槛，不会据此删去任何特征。它是第 5 节判定一对候选是否重复表达同一份证据的界限。

# %%
COVERAGE_MIN = 0.70
STALENESS_MAX = 0.50
FDR_ALPHA = 0.05
SIGN_CONSISTENCY_MIN = 0.60
IC_THRESHOLD = 0.01
REDUNDANCY_CUT = 0.70

# financial.parquet 中为仓位定价所需的列。它们是策略的输入，不作为候选信号。
META_COLS = {
    "timestamp",
    "symbol",
    "instrument_id",
    "underlying_price",
    "instr_mid",
    "instr_bid",
    "instr_ask",
}

# %% [markdown]
# <a id="0-the-panel-and-the-period-it-may-be-measured-over"></a>
#
# ## 0. 面板以及准许测量的时期
#
# 两个候选是模型输出，并非对价格直接作算术变换。`04_model_based_features` 对每个标的的历史拟合 GARCH 和随机波动率模型，并写出两者估计的波动率。若拟合区间包括正在评分的日期，模型就已经看过答案，因此该笔记本采用**定期重新拟合**：经过预热后，用截至该时点的全部可用数据拟合，仅用于随后的一个月，不向前回填，之后再拟合。训练日和验证日的每个数值，都由其拟合资料截止于所描述日期之前的参数生成；文件粒度是每标的每日一行，无须再为不同折复制。
#
# 本节保留落在任一折**验证期**内的日期。每个验证期与该折训练区间之间有足够长的间隔，使训练标签至验证开始时均已揭晓。这里选择的是日期，估计器只有一个。
#
# 样本最后一年是**留出期**，事先封存，数章后才在研究过程中从未参与选择的价格上评估。`config/setup.yaml` 声明起点。本节所有相关、分位轮廓与筛选都不能读取留出数据。由于留出前卖出的跨式组合也可能到留出开始后才到期并揭晓结果，界限须施加在平仓日，而非开仓日。


# %% [markdown]
# <a id="putting-fold-boundaries-and-panel-dates-on-the-same-schema"></a>
#
# ### 统一折边界与面板日期的格式
#
# 划分库以时间戳报告边界，面板按日记录；先统一格式，保证下方比较使用同一日期类型。


# %%
def _as_date(value: date | datetime) -> date:
    # 中文说明
    # 将 pandas 及 Python 的边界值规范化为日期。
    """Normalize pandas and Python boundary values to dates."""
    return value.date() if hasattr(value, "date") else value


# %% [markdown]
# 行只按日期和标的确定。以往还要带折，因为 `04_model_based_features` 逐折各拟合一个估计器，折用于标明数值来自哪一个。现在使用定期重新拟合，每个日期与标的只有一个值，哪一折读取都相同。键缺失或重复会使它含混，因此在任何值进入面板之前就检查。


# %%
def _validate_temporal_keys(temporal: pl.DataFrame) -> None:
    # 中文说明
    # 拒绝缺失或含混的时间键，以及意外重新出现的折编号列。
    """Reject incomplete or ambiguous temporal keys, and a fold column that came back."""
    required = {"timestamp", "symbol"}
    missing = required.difference(temporal.columns)
    if missing:
        raise ValueError(f"Temporal artifact is missing required columns: {sorted(missing)}")

    if "fold" in temporal.columns:
        raise ValueError(
            "Temporal artifact carries a `fold` column. It is written on a refit schedule, so "
            "a date and symbol have one value; a fold column means it was produced by the "
            "per-fold design, under which a training row's parameters had read its own future."
        )

    null_keys = temporal.select(
        pl.any_horizontal([pl.col(key).is_null() for key in sorted(required)]).sum()
    ).item()
    if null_keys:
        raise ValueError(f"Temporal artifact has {null_keys} rows with null alignment keys")

    duplicate_keys = (
        temporal.group_by(["timestamp", "symbol"]).len().filter(pl.col("len") > 1).height
    )
    if duplicate_keys:
        raise ValueError(f"Temporal artifact has {duplicate_keys} duplicate date-symbol keys")


# %% [markdown]
# 保留落在任一折验证期内的行。现在无需排除用错的估计器：`04_model_based_features` 的每个日期和标的都只有一个值，其参数均根据截止于该日期之前的交易日拟合，所以对读取它的每个验证折都是样本外值。
#
# 旧版本曾需排除一次基于留出开始前全部数据拟合的结果。那个估计器已经见过每个验证日，所以在这些日期上的估计都属样本内。现在的重新拟合日程没有这一次全时期拟合。
#
# 仍须检查一项并非由结构自动保证的条件：若某一折自己的验证期内没有记录，可能说明产物是用不同的折配置构建的。


# %%
def build_validation_temporal_panel(
    temporal: pl.DataFrame,
    cv_folds: list[dict],
) -> pl.DataFrame:
    # 中文说明
    # 为每一验证行准确选出样本外时间序列估计值。
    """Select exactly the out-of-sample temporal estimate for each validation row."""
    _validate_temporal_keys(temporal)

    windows = []
    for split in cv_folds:
        fold_id = int(split["fold"])
        train_end = _as_date(split["train_end"])
        val_start = _as_date(split["val_start"])
        val_end = _as_date(split["val_end"])
        if train_end >= val_start:
            raise ValueError(f"Fold {fold_id} training ends inside its validation window")

        if temporal.filter(
            pl.col("timestamp").is_between(val_start, val_end, closed="both")
        ).is_empty():
            raise ValueError(
                f"Temporal artifact has no validation rows for fold {fold_id} "
                f"({val_start} through {val_end})"
            )
        windows.append((val_start, val_end))

    # 取并集。两折的验证窗口可能重叠，按折输出的旧产物曾使同一日期与标的在重叠期出现两行，每折一行，所以过去要检查重复分配的键。如今只有一个数值，重叠日期只评分一次。
    return temporal.filter(
        pl.any_horizontal(
            [pl.col("timestamp").is_between(start, end, closed="both") for start, end in windows]
        )
    )


# %% [markdown]
# 多数案例在开仓后固定天数平仓，故“结果可知日”等于交易日加常数。本例持有至到期，每天选择挂牌合约中最接近一个月期限的跨式组合，因此间隔可能比一个月略短或略长。标签文件以 `dte_calendar` 保存每行间隔，将其加到交易日即得该笔结果的揭晓日。留出边界限制的是这一天。


# %%
def keep_outcomes_resolved_before_holdout(
    labels: pl.DataFrame, holdout_start: date
) -> pl.DataFrame:
    # 中文说明
    # 仅保留期权到期日严格早于留出期起点的标签。
    """Keep only labels whose option expires strictly before the holdout begins."""
    if "dte_calendar" not in labels.columns:
        raise ValueError("Primary label artifact is missing dte_calendar")
    if labels["dte_calendar"].null_count():
        raise ValueError("Primary label artifact has null expiry horizons")
    return labels.with_columns(
        (pl.col(DATE_COL) + pl.duration(days=pl.col("dte_calendar"))).alias("_label_end")
    ).filter(pl.col("_label_end") < holdout_start)


# %% [markdown]
# 本笔记本读取的其他标签在入场后固定个交易日平仓，而非等到期。其终点须沿面板自身的交易日日历计数。例如十个交易日约为两个自然周，若误用日历日，就会把退出日期标早，错误纳入其实在留出期内才结算的仓位。


# %%
def latest_exit_session(
    signal_dates: pl.Series, horizon_sessions: int, session_grid: pl.Series
) -> date:
    # 中文说明
    # 对于在 *signal_dates* 之一开仓的仓位，确定其平仓的最后一个交易日。
    """The last session on which a position opened on one of *signal_dates* is closed."""
    exits = pl.DataFrame({DATE_COL: signal_dates.unique().sort()}).join(
        pl.DataFrame({DATE_COL: session_grid}).with_columns(
            session_grid.shift(-horizon_sessions - 1).alias("_exit")
        ),
        on=DATE_COL,
        how="left",
    )
    if exits["_exit"].null_count():
        raise ValueError(
            f"A signal date has no exit session {horizon_sessions} sessions ahead of it"
        )
    return exits["_exit"].max()


# %% [markdown]
# <a id="the-two-label-definitions-this-notebook-uses"></a>
#
# ### 本笔记本采用的两种标签定义
#
# `setup.yaml` 将卖出跨式并持有到期的收益指定为案例实际交易的标签。第 6 节另外衡量相同仓位每日对冲方向风险并在十个交易日后平仓的收益，以观察排序一致性中有多少可能来自波动率、而非仅来自方向。第二个标签由本笔记本选择，配置并未指定选哪一个，所以要对照 `setup.yaml` 实际声明的标签集合核验名称，不能见到同名文件就径直采用。

# %%
features = pl.read_parquet(CASE_DIR / "features" / "financial.parquet")
temporal = pl.read_parquet(CASE_DIR / "features" / "model_based.parquet")

_primary_name = _setup["labels"]["primary"]
_secondary_name = "fwd_ret_dh_10d"
_declared_variants = set(_setup["labels"]["variant_buffers"])
if _secondary_name not in _declared_variants:
    raise ValueError(
        f"Secondary label {_secondary_name!r} is not among the labels setup.yaml declares: "
        f"{sorted(_declared_variants)}"
    )
primary_label_df = pl.read_parquet(CASE_DIR / "labels" / f"{_primary_name}.parquet")
secondary_label_df = pl.read_parquet(CASE_DIR / "labels" / f"{_secondary_name}.parquet")

primary_label_col = [
    c for c in primary_label_df.columns if c not in META_COLS and c != "instrument_id"
][0]
secondary_label_col = [
    c for c in secondary_label_df.columns if c not in META_COLS and c != "instrument_id"
][0]

# 显示文字：主标签：`{primary_label_col}`
print(f"Primary label: {primary_label_col}")
# 显示文字：辅助标签：`{secondary_label_col}`
print(f"Secondary label: {secondary_label_col}")

# %% [markdown]
# <a id="folds-and-the-boundary-the-outcomes-are-held-behind"></a>
#
# ### 验证折以及限制结果可知日期的边界
#
# 调用共享划分生成器一次，传入与 `04_model_based_features` 相同的标签间隔，便得到各验证折边界。此处评分时期与时间序列估计器处于样本外的时期相同。随后仅保留留出开始前已揭晓的标签。下文的排序一致性、显著性调整、形状轮廓和处理决策都从这个数据框派生，因此统一在此处守住边界即可。

# %%
cv_folds = generate_cv_splits(
    features.select(DATE_COL),
    case_study_id=CASE_STUDY_ID,
    label_buffer=str(_setup["labels"]["buffer"]),
    # `ret_to_expiry` 在到期日才确定，故缓冲单位是日历日，由 `setup.yaml` 声明。划分器默认按交易日计；若调用方没有传入已声明单位，推导的边界会与模型拟合时不同。本笔记本的评估必须沿用原来的折。
    buffer_unit=resolve_label_buffer_unit(CASE_STUDY_ID, str(_setup["labels"]["primary"]), _setup),
)
evaluation_config = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = pl.Series([str(evaluation_config["holdout_start"])]).str.to_date().item()
temporal = build_validation_temporal_panel(temporal, cv_folds)
primary_selection_df = keep_outcomes_resolved_before_holdout(primary_label_df, HOLDOUT_START)

# %% [markdown]
# <a id="joining-features-model-outputs-and-labels-into-one-frame"></a>
#
# ### 将特征、模型输出与标签连接成一个面板
#
# 连接明确要求两侧一对一。键重复会当场抛错，避免某个标的在后续统计中的贡献被无声放大。内连接还会排除没有对应模型输出的特征记录，把范围限定在验证期内。
#
# 即使某行在验证期内，模型特征仍可能为空。`04_model_based_features` 按日程重新拟合，标的必须先积累足够的预热历史，才有拟合波动率。本面板只在该标的存在接近目标到期日的跨式报价时才有记录，所以许多标的历史很短，很晚才达到条件，甚至从未达到。过去逐折拟合时这一列从不缺失，因为每折都会用整个训练窗口拟合，再倒回去输出历史估计；当时的完整覆盖实际上是泄漏的迹象。
#
# 这些行要剔除，并明确统计剔除数量。否则第 03 阶段的特征会在模型特征无法评分的行上接受评分，无法实现本节在相同行上比较两类特征的目的。

# %%
financial_cols = [c for c in features.columns if c not in META_COLS]
temporal_cols = [c for c in temporal.columns if c not in JOIN_COLS]

eval_panel = features.join(temporal, on=JOIN_COLS, how="inner", validate="1:1")
eval_panel = eval_panel.join(
    primary_selection_df.select(JOIN_COLS + [primary_label_col, "_label_end"]),
    on=JOIN_COLS,
    how="inner",
    validate="1:1",
)

_before_burnin_drop = eval_panel.height
eval_panel = eval_panel.filter(~pl.any_horizontal([pl.col(col).is_null() for col in temporal_cols]))
_dropped = _before_burnin_drop - eval_panel.height
# 显示文字：因模型特征无值而剔除 `{_dropped:,}` 行，原有 `{_before_burnin_drop:,}` 行（`{_dropped / _before_burnin_drop:.1%}`）
print(
    f"Rows dropped for carrying no model-based value: {_dropped:,} of "
    f"{_before_burnin_drop:,} ({_dropped / _before_burnin_drop:.1%})"
)
if eval_panel.is_empty():
    raise ValueError(
        "No validation row carries a model-based value. Either the burn-in in "
        "`setup.yaml::model_based` exceeds every segment's history, or "
        "`04_model_based_features` did not write the columns this section screens."
    )

# 直接在面板上断言留出边界满足条件：每个跨式组合的到期日须早于留出期开始。
if eval_panel.filter(pl.col("_label_end") >= HOLDOUT_START).height:
    raise ValueError("A straddle held past the holdout boundary reached the evaluation panel")
eval_panel = eval_panel.drop("_label_end")

all_feature_cols = financial_cols + temporal_cols

if MAX_SYMBOLS > 0:
    # 用 `top_entities` 取代本地缩减实现。规则都是选择观测最多的标的，但原来只按行数排序，行数相同时取决于数据框行序，不同运行及调用者间都可能变化。两个阶段在相同面板上缩减到同一规模时必须选出同一标的池，否则只在一边被选中的标的在另一边会缺特征，运行表面正常却会答错问题。
    eval_panel = eval_panel.filter(
        pl.col("symbol").is_in(top_entities(eval_panel, MAX_SYMBOLS, entity_col="symbol"))
    )

n_rows = len(eval_panel)
n_symbols = eval_panel["symbol"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()

# %% [markdown]
# <a id="how-many-names-have-to-be-quoted-before-a-days-ranking-means-anything"></a>
#
# ### 当天至少要有多少标的报价，排序才有意义？
#
# 下文计算同一天所有可用标的按候选特征排序与按后续收益排序这两组名次之间的相关系数。如果当天只有少数标的，相关系数只能取少数几个值，这些值都不足以说明问题。因此，标的数低于下限的日期不计入平均。完整标的池的下限为三十个。实际使用的下限取三十与已加载标的数中的较小者，这样缩小标的池运行时，下限也随之降低。例如，冒烟测试只加载五个标的，若仍要求三十个，所有日期都会被剔除，便无从测量。

# %%
MIN_CROSS_SECTION = min(30, n_symbols)

# 显示文字：评估面板：`{n_rows:,}` 行，`{n_symbols}` 个标的，`{n_dates}` 个交易日，`{eval_panel[DATE_COL].min()}` 至 `{eval_panel[DATE_COL].max()}`
print(
    f"Evaluation panel: {n_rows:,} rows, {n_symbols} names, {n_dates} trading days, "
    f"{eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}"
)
# 显示文字：留出期自 `{HOLDOUT_START}` 开始，此处不读取
print(f"Holdout begins {HOLDOUT_START} and is not read here")
# 显示文字：只有当日至少 `{MIN_CROSS_SECTION}` 个标的有报价，才纳入测量
print(f"A day enters the measurement with at least {MIN_CROSS_SECTION} names quoted")

# %% [markdown]
# <a id="what-is-in-the-candidate-set"></a>
#
# ### 候选集中包含什么
#
# `config/setup.yaml` 将 `03_financial_features` 写出的特征按族分组，并记录每类入选的理由。此处直接读取声明，避免在两处重复命名后出现矛盾。`04_model_based_features` 拟合的两种波动率模型不在这份声明中，因为声明只涵盖算术计算特征，所以在它们进入筛选的此处单独列明。
#
# 下方表格是后续分析的基础：列出每族有多少候选、各自在面板多少比例的行上有值。各族的覆盖差异源于构造：从期权报价直接读取的量，只要该行有报价就存在；需以本标的一年历史标准化的量，则必须等一年数据积累后才有值。

# %%
TEMPORAL_FAMILIES = {"garch_": "garch_volatility", "sv_": "stochastic_volatility"}

families = assign_families(financial_cols, families_from_config(_setup))
for column in temporal_cols:
    families[column] = next(
        family for prefix, family in TEMPORAL_FAMILIES.items() if column.startswith(prefix)
    )

family_register = (
    pl.DataFrame(
        {
            "feature": all_feature_cols,
            "family": [families[f] for f in all_feature_cols],
            "observed": [eval_panel[f].drop_nulls().len() / n_rows for f in all_feature_cols],
        }
    )
    .group_by("family")
    .agg(
        pl.len().alias("candidates"),
        pl.col("observed").min().round(3).alias("least observed"),
        pl.col("observed").max().round(3).alias("most observed"),
        pl.col("feature").sort().str.join(", ").alias("columns"),
    )
    # 候选数量相同的族若没有平局规则，只能按分组操作碰巧输出的顺序排列，而该顺序会随运行变化，读者重跑时就不能复现此表。
    .sort(["candidates", "family"], descending=[True, False])
)
with pl.Config(fmt_str_lengths=400, tbl_width_chars=220):
    display(family_register)

# %% [markdown]
# <a id="candidates-that-barely-move-within-a-folds-validation-period"></a>
#
# ### 在单折验证期内几乎不动的候选
#
# 按月重新拟合的估计量也可能在一折验证期内几乎不变，却在标的之间明显不同，例如拟合得到的长期波动率水平。这不同于数据源停止更新，也不妨碍它在标的之间排序，因此此处先识别，下方陈旧性筛选对其区别处理。

# %%
fold_constant_features = set()
for feat in temporal_cols:
    unique_per_sym = eval_panel.group_by("symbol").agg(
        pl.col(feat).drop_nulls().n_unique().alias("n_unique")
    )["n_unique"]
    if unique_per_sym.mean() <= 3:
        fold_constant_features.add(feat)

# 显示文字：对大多数标的而言在折内保持不变的特征：`{sorted(fold_constant_features) or 'none'}`
print(f"Constant within a fold for most names: {sorted(fold_constant_features) or 'none'}")

# %% [markdown]
# <a id="1-can-the-candidate-be-read-at-all"></a>
#
# ## 1. 候选特征能否有效读取？
#
# 在问预测能力以前，先排除两类问题。
#
# 第一是**覆盖率**，即面板中有值的行所占比例。一个特征缺失三分之一时，仍可在剩余记录上测量，但得到的只是碰巧有数据的标的和日期上的关联，该子集未必代表策略实际交易的标的池。
#
# 第二是**陈旧性**，即与同一标的前一日取值完全一致的行所占比例。几乎从不更新的量无论与标签多相关，都难以在相邻交易间重排标的，不能有效驱动每周重新排名的策略。特征矩阵中的两个质量标记是最清晰的例子：保留它们用于检查模型是否依赖数据质量差异，但它们在几乎所有行上都取相同值。

# %%
coverage = {}
staleness = {}

for feat in all_feature_cols:
    coverage[feat] = eval_panel[feat].drop_nulls().len() / n_rows

    df_sorted = eval_panel.select(JOIN_COLS + [feat]).sort(JOIN_COLS)
    unchanged = df_sorted.with_columns(
        (pl.col(feat) == pl.col(feat).shift(1).over("symbol")).alias("_same")
    )["_same"].sum()
    staleness[feat] = float(unchanged) / max(n_rows - n_symbols, 1)

readable = {
    feat: coverage[feat] >= COVERAGE_MIN and staleness[feat] <= STALENESS_MAX
    for feat in all_feature_cols
}

n_pass = sum(readable.values())
# 显示文字：在 `{len(readable)}` 个候选中，`{n_pass}` 个同时通过两项筛选
print(f"{n_pass} of {len(readable)} candidates clear both screens")

# %% [markdown]
# 下表列出未通过者及决定结果的两项测量。将两列与 `COVERAGE_MIN` 和 `STALENESS_MAX` 对照；只要一项越过不合格一侧就足以剔除。

# %%
screen_failures = pl.DataFrame(
    {
        "feature": [f for f, ok in readable.items() if not ok],
        "family": [families[f] for f, ok in readable.items() if not ok],
        "coverage": [round(coverage[f], 3) for f, ok in readable.items() if not ok],
        "staleness": [round(staleness[f], 3) for f, ok in readable.items() if not ok],
    }
)
display(screen_failures)

# %% [markdown]
# <a id="2-does-the-candidate-rank-the-names-the-way-the-outcomes-did"></a>
#
# ## 2. 按候选给标的排序，是否与收益排序一致？
#
# 每个交易日，先按候选特征给可用标的排名，再按同一批标的的跨式组合随后赚到的收益排名，求两组名次的相关系数，即**信息系数**（IC）。使用名次，是因为策略根据顺序行事，卖出排在前端的跨式组合；同时，单笔跨式收益可能比典型结果大许多倍，若按原值计算相关，少数日期就可能左右整个结果。
#
# 每天得到一个数。对验证期内各日重复便形成序列，本笔记本后续筛选依据是序列均值。
#
# 均值能提供多少信息，取决于各观测包含多少独立信息。本例中周一卖出的跨式与周二卖出的跨式，几乎共享随后一个月的整段价格路径，连续日期的相关系数会共同变化。若视作独立抽样，均值的估计精度会被严重高估。这里使用**异方差与自相关一致**（HAC）标准误，估计相邻观测共同变动的程度，并相应拓宽误差棒。计算时必须指定依赖能延续多远；本例为一个持有期。
#
# 有两类候选无法定义 IC，会单独处理，不计为零。一类在同一天对所有标的取值相同，不能排序，但仍可在模型中用作条件变量；另一类太过稀疏，无法在足够多的日期覆盖足够多的标的。

# %%
evaluable_features = [f for f in all_feature_cols if readable[f]]

cs_std_df = eval_panel.group_by(DATE_COL).agg(
    [pl.col(f).std().alias(f) for f in evaluable_features]
)
date_level_features = set()
for feat in evaluable_features:
    mean_std = cs_std_df[feat].drop_nulls().mean()
    if mean_std is not None and mean_std < 1e-10:
        date_level_features.add(feat)

cs_features = [f for f in evaluable_features if f not in date_level_features]
# 显示文字：同一日期对所有标的取值相同，无法排名：`{sorted(date_level_features) or 'none'}`
print(f"Same for every name on a date, so unrankable: {sorted(date_level_features) or 'none'}")
# 显示文字：进入每日测量的候选数：`{len(cs_features)}`
print(f"{len(cs_features)} candidates go to the daily measurement")


# %% [markdown]
# 对每个候选分别在它实际具有的特征–结果配对上应用截面下限。某日可能有几百个标的报价，但对于一个稀疏特征，特征与结果同时存在的可能只有少数。若不限制，这几笔算出的相关系数在均值中就会与基于数百个配对的系数等权。


# %%
def daily_rank_ic(panel: pl.DataFrame, label_col: str, feature_cols: list[str]) -> pl.DataFrame:
    # 中文说明
    # 对每一特征的每个交易日，仅基于其自身非空配对计算一项秩相关。
    """One rank correlation per trading day per feature, over its own non-null pairs."""
    pairs = {
        f: (pl.col(f).is_not_null() & pl.col(label_col).is_not_null()).sum() for f in feature_cols
    }
    return (
        panel.group_by(DATE_COL)
        .agg(
            [
                pl.when(pairs[f] >= MIN_CROSS_SECTION)
                .then(pl.corr(f, label_col, method="spearman"))
                .alias(f)
                for f in feature_cols
            ]
            + [pl.len().alias("n_obs")]
        )
        .sort(DATE_COL)
    )


ic_wide = daily_rank_ic(eval_panel, primary_label_col, cs_features)
# 显示文字：在 `{len(ic_wide):,}` 个交易日上测量 `{len(cs_features)}` 个候选
print(f"{len(cs_features)} candidates measured across {len(ic_wide):,} trading days")

# %% [markdown]
# 以持有期而非直接给滞后数的方式传入带宽，使理由清晰可见：程序库取一个持有期与自身样本量规则所给带宽中的较大者。序列不足二十个交易日的候选不评分；在重叠这么严重的面板上，更短的均值给不出有用的误差棒。

# %%
MIN_IC_DAYS = 20

ic_results = {}
ic_timeseries = {}
for feat in cs_features:
    ic_df = (
        ic_wide.select([DATE_COL, pl.col(feat).alias("ic"), "n_obs"])
        .drop_nulls(subset=["ic"])
        .filter(pl.col("ic").is_finite())
    )
    if len(ic_df) < MIN_IC_DAYS:
        continue
    ic_results[feat] = compute_ic_hac_stats(ic_df, ic_col="ic", label_horizon=HOLD_SESSIONS)
    ic_timeseries[feat] = ic_df

# 显示文字：拥有可测量逐日序列的候选数：`{len(ic_results)}`
print(f"{len(ic_results)} candidates have a measurable daily series")

# %% [markdown]
# <a id="the-series-the-averages-come-from"></a>
#
# ### 均值背后的逐日序列
#
# 以上数值都来自每日序列的平均，而均值看不出两种重要情况：关联可能只出现在某一段时期，也可能在时期内部反转。两者都会改变均值的解读。逐日序列才是原始分析对象，第 7 节将它写入 `evaluation/ic_timeseries.parquet`。
#
# 左图显示均值最高候选的逐日序列，并叠加按一个持有期平滑的曲线、零线及分隔两个验证期的竖点线。
#
# 右图为各个领先候选画出三种误差棒。第一种假设每日测量独立，展示忽略重叠时读者将得到的普通基准。第二种是上述 HAC 区间。第三种按不少于一个持有期的连续区块重采样，在重采样序列中直接保留重叠结构，而不对其另行建模，用于核查 HAC 区间是否起到预期作用。

# %%
leading_features = sorted(ic_results, key=lambda f: abs(ic_results[f]["mean_ic"]), reverse=True)[
    :10
]

uncertainty = {
    feat: compute_ic_uncertainty(ic_timeseries[feat], horizon=HOLD_SESSIONS, ic_col="ic")
    for feat in leading_features
}

# %% [markdown]
# 只有使用相同滞后数计算，区间与所报告的显著性才可比。两个调用都从持有期推导滞后数，因而按设计应相等。仍需显式断言，因为将来任一调用若变化，这种一致性都可能悄悄消失。

# %%
mismatched_lags = {
    feat: (u["hac_lag"], ic_results[feat]["effective_lags"])
    for feat, u in uncertainty.items()
    if u["hac_lag"] != ic_results[feat]["effective_lags"]
}
if mismatched_lags:
    raise ValueError(f"Interval and t-statistic bandwidths disagree: {mismatched_lags}")

# %%
series_feature = leading_features[0]
series = (
    ic_timeseries[series_feature]
    .sort(DATE_COL)
    .with_columns(
        pl.col("ic").rolling_mean(IC_ROLLING_WINDOW, min_samples=IC_ROLLING_WINDOW).alias("ic_roll")
    )
)

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=[
        f"Daily rank IC of {series_feature}, and its {IC_ROLLING_WINDOW}-session mean",
        "Three ways of putting an error bar on one average",
    ],
    horizontal_spacing=0.14,
    column_widths=[0.55, 0.45],
)
fig.add_trace(
    go.Scatter(
        x=series[DATE_COL].to_list(),
        y=series["ic"].to_list(),
        mode="lines",
        line=dict(color=COLORS["silver_muted"], width=1),
        name="Daily IC",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=series[DATE_COL].to_list(),
        y=series["ic_roll"].to_list(),
        mode="lines",
        line=dict(color=COLORS["amber"], width=2.5),
        name="Rolling mean",
    ),
    row=1,
    col=1,
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1), row=1, col=1)
series_start, series_end = series[DATE_COL].min(), series[DATE_COL].max()
for split in cv_folds:
    boundary = _as_date(split["val_start"])
    if series_start < boundary < series_end:
        fig.add_vline(
            x=str(boundary),
            line=dict(color=COLORS["neutral"], width=1, dash="dot"),
            row=1,
            col=1,
        )

# %% [markdown]
# 右图仍按平均排序一致性排列相同候选，各画三种区间。若同一候选的三个区间在同一行重叠，最宽的会遮掉其余两个，因此在纵向错开。区间之间的差别正是这幅图的重点。

# %%
interval_order = list(reversed(leading_features))
BAND_OFFSET = 0.24
for rank, (band, color, label) in enumerate(
    [
        ("naive", COLORS["silver_muted"], "Naive 95%"),
        ("hac", COLORS["copper"], "HAC 95%"),
        ("boot", COLORS["blue"], "Block bootstrap 95%"),
    ]
):
    lower = [uncertainty[f][f"ci_{band}_lower"] for f in interval_order]
    upper = [uncertainty[f][f"ci_{band}_upper"] for f in interval_order]
    means = [uncertainty[f]["mean_ic"] for f in interval_order]
    fig.add_trace(
        go.Scatter(
            x=means,
            y=[i + (rank - 1) * BAND_OFFSET for i in range(len(interval_order))],
            mode="markers",
            marker=dict(color=color, size=6),
            error_x=dict(
                type="data",
                symmetric=False,
                array=[u - m for u, m in zip(upper, means, strict=True)],
                arrayminus=[m - lo for m, lo in zip(means, lower, strict=True)],
                color=color,
                thickness=1.4,
                width=3,
            ),
            text=interval_order,
            name=label,
        ),
        row=1,
        col=2,
    )
fig.add_vline(x=0, line=dict(color=COLORS["neutral"], width=1), row=1, col=2)

fig.update_layout(
    template="ml4t",
    height=560,
    width=1150,
    title={
        "text": (
            "Daily rank agreement, and how precisely its average is known"
            "<br><sup>Rank IC against the hold-to-expiry short-straddle return, over the "
            "validation periods only; the dotted rule marks where one validation period "
            "ends and the next begins</sup>"
        )
    },
    margin=dict(l=60, r=30, t=110, b=60),
    legend=dict(orientation="h", y=-0.16, x=0),
)
# 显示文字：验证日期
fig.update_xaxes(title_text="Validation date", row=1, col=1)
# 显示文字：平均日度秩 IC
fig.update_xaxes(title_text="Average daily rank IC", row=1, col=2)
# 显示文字：日度秩 IC
fig.update_yaxes(title_text="Daily rank IC", row=1, col=1)
fig.update_yaxes(
    title_text="Candidate",
    tickmode="array",
    tickvals=list(range(len(interval_order))),
    ticktext=interval_order,
    tickfont=dict(size=9),
    row=1,
    col=2,
)
# 显示文字：两幅面板。左图为验证期内 ret_21d 相对卖出跨式持有到期收益的日度秩 IC。灰色逐日序列噪声很大，其上叠加 21 个交易日的滚动平均，在约 -0.15 至 +0.18 间波动，多次穿过零；竖点线标示两个验证期的分界。右图显示十个候选各自的平均日度秩 IC，并配三种误差棒：朴素区间、HAC 区间和分块自助法区间。ret_21d、ret_10d 的正均值最大，约为 0.035、0.033；instr_delta 负值幅度最大，约为 -0.018。每个候选都是朴素区间最窄。
show_plotly_with_alt(
    fig,
    "Two panels. On the left, the daily rank IC of ret_21d against the hold-to-expiry "
    "short-straddle return across the validation periods, drawn as a noisy grey daily series "
    "with a 21-session rolling mean over it; the rolling mean oscillates between about -0.15 "
    "and +0.18, crossing zero repeatedly, and a dotted vertical rule marks where one "
    "validation period ends and the next begins. On the right, the average daily rank IC for "
    "each of ten candidates, each with three error bars from a naive, a HAC and a block "
    "bootstrap interval. ret_21d and ret_10d have the largest positive averages at about 0.035 "
    "and 0.033, instr_delta the largest negative at about -0.018, and for every candidate the "
    "naive interval is the narrowest of the three.",
)

# %% [markdown]
# <a id="did-it-hold-over-both-periods-or-over-one"></a>
#
# ### 两个时期都成立，还是仅有其中之一？
#
# 全期均值可能只靠其中一段支撑。将同一日度序列按验证期分开，各自求平均，是成本最低的检查，也是第 7 章要求做的检查。本案例有两个验证期，因此每个候选只有两个均值，足以看出符号改变，却不足以报告跨时期的四分位分布。图中直接画出两期数值。
#
# 方向一致性指候选在多少比例的验证期中与全窗口指向相同。若低值对应较高的跨式收益，反向排序也可使用；排名可沿其有用的方向解读。重要的是跨期是否保持方向。它是第 7 节两条晋级路径之一，下图显示其背后的分期均值。
#
# 台账中的最弱和最强时期也遵循相同规则：最弱是与候选自身方向相背离最多的时期。因此，对反向特征而言，最弱对应代数上的最大值。

# %%
fold_stats = {}
for feat in ic_results:
    fold_ics = {}
    ts = ic_timeseries[feat]
    for split in cv_folds:
        fold_start = _as_date(split["val_start"])
        fold_end = _as_date(split["val_end"])
        fold_ic = ts.filter(pl.col(DATE_COL).is_between(fold_start, fold_end, closed="both"))
        if len(fold_ic) >= 5:
            fold_ics[int(split["fold"])] = float(fold_ic["ic"].mean())

    if fold_ics:
        values = list(fold_ics.values())
        direction = 1.0 if (ic_results[feat]["mean_ic"] or 0.0) >= 0 else -1.0
        signed = [ic * direction for ic in values]
        fold_stats[feat] = {
            "n_folds": len(fold_ics),
            "fold_ics": fold_ics,
            "sign_consistency": sum(1 for s in signed if s > 0) / len(values),
            "worst_fold_ic": values[int(np.argmin(signed))],
            "best_fold_ic": values[int(np.argmax(signed))],
            "median_fold_ic": float(np.median(values)),
        }

n_consistent = sum(1 for s in fold_stats.values() if s["sign_consistency"] >= SIGN_CONSISTENCY_MIN)
# 显示文字：`{len(fold_stats)}` 个候选中，有 `{n_consistent}` 个在至少 `{SIGN_CONSISTENCY_MIN:.0%}` 的验证期内保持同一方向
print(
    f"{n_consistent} of {len(fold_stats)} candidates hold one direction in at least "
    f"{SIGN_CONSISTENCY_MIN:.0%} of the validation periods"
)

# %% [markdown]
# 对全期平均一致性最高的候选，每个验证期画一根柱。若两根柱方向相同，说明该候选两期保持相同方向；方向相反则表明全期均值跨越了一次符号改变。这正是均值会掩盖、而本图要揭示的情况。
#
# 划分生成器按从近到远编号，图例因而同时给出各时期的日期。

# %%
fold_plot_features = [f for f in leading_features if f in fold_stats]

fold_windows = {
    int(split["fold"]): (_as_date(split["val_start"]), _as_date(split["val_end"]))
    for split in cv_folds
}

fig = go.Figure()
plot_fold_ids = sorted({fid for f in fold_plot_features for fid in fold_stats[f]["fold_ics"]})
for position, fold_id in enumerate(plot_fold_ids):
    val_start, val_end = fold_windows[fold_id]
    fig.add_trace(
        go.Bar(
            x=[fold_stats[f]["fold_ics"].get(fold_id) for f in fold_plot_features],
            y=fold_plot_features,
            orientation="h",
            marker_color=[COLORS["blue"], COLORS["amber"]][position % 2],
            name=f"Fold {fold_id}: {val_start:%b %Y} - {val_end:%b %Y}",
        )
    )
fig.add_vline(x=0, line=dict(color=COLORS["neutral"], width=1))
fig.update_layout(
    template="ml4t",
    height=520,
    width=900,
    barmode="group",
    title={
        "text": (
            "Some of the leading candidates change direction between periods"
            "<br><sup>Average daily rank IC inside each validation period, for the candidates "
            "with the largest average over the two periods combined</sup>"
        )
    },
    margin=dict(l=140, r=30, t=110, b=60),
    legend=dict(orientation="h", y=-0.12, x=0),
)
# 显示文字：期内平均日度秩 IC
fig.update_xaxes(title_text="Average daily rank IC within the period")
fig.update_yaxes(title_text="Candidate", autorange="reversed")
# 显示文字：分组水平柱状图显示两个验证期合并后平均表现最高的十个候选。每个候选两根柱，分别为各期平均日度秩 IC。七个在两期同侧：ret_21d、ret_10d、ret_5d、instr_ret_5d 及两列 iv_rv_ratio 均为正，instr_delta 为负。其余三个改变方向：iv_mom_10d、vrp_mom_10d 与 vrp_mom_5d 在折 0 为负、折 1 为正，iv_mom_10d 从约 -0.032 摆到约 +0.005。三个变号者均是动量项；ret_5d 虽未变号，也从约 0.036 降至约 0.011。
show_plotly_with_alt(
    fig,
    "Grouped horizontal bar chart of the average daily rank IC inside each validation period, "
    "two bars per candidate, for the ten candidates with the largest average over the two "
    "periods combined. Seven keep their side in both periods: ret_21d, ret_10d, ret_5d, "
    "instr_ret_5d and the two iv_rv_ratio columns positive, instr_delta negative. Three do not - "
    "iv_mom_10d, vrp_mom_10d and vrp_mom_5d are each negative in fold 0 and positive in fold 1, "
    "iv_mom_10d swinging from about -0.032 to about +0.005. So the three that change direction "
    "between the periods are all momentum terms, and ret_5d, while it keeps its sign, falls from "
    "about 0.036 to about 0.011.",
)

# %% [markdown]
# <a id="3-what-the-search-cost"></a>
#
# ## 3. 搜索带来的代价
#
# 一个 p 值只对应一次检验。做五十次检验，以二十分之一为显著性阈值，即使所有候选都没有真实效应，平均也会有两三项达到显著水平。因此，要解读一项结果，就得知道为了得到它共做了多少次检验。这也正是为什么在查看任何 p 值之前，都要先说明检验集合包含哪些项目。
#
# **本节的搜索集合**包括通过第 1 节两项筛选、且有足够截面观测可供测量的全部候选。每个候选只针对一个标签进行检验，即本案例实际交易的跨式空头持有到期收益。第 4 节还考察两个较短的持有期限，第 6 节考察一个对冲变体。候选能否晋级只看主标签，因此这些额外测量不会扩大检验集合。所有做过的检验都已计入，候选集也早在开始测量前就由 `03_financial_features` 和 `04_model_based_features` 确定。
#
# **Benjamini–Hochberg 方法**对多重检验作出校正。它将 p 值从小到大排列，找出不超过其对应名次阈值的最大 p 值，将该项及排在它之前的各项都判为显著。该方法控制的是*错误发现率*，即在判为显著的候选中，实际没有效应的候选所占比例的期望值至多为 `FDR_ALPHA`。这一保证比要求一个假阳性也不能有更宽松，也更实用。在这种规模的面板上，后一种要求会让所有候选都无法通过。
#
# 下方列出三个逐层收紧的计数，分别为通过普通阈值的候选数、考虑持仓期重叠后仍通过的候选数，以及对整个检验族校正后仍通过的候选数。将第一项分别除以后两项，可以看出忽略相应校正会把表面上的发现数放大多少倍。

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

# %%
n_significant_naive = sum(
    1 for feature in feature_names if abs(ic_results[feature]["naive_t_stat"]) > 1.96
)
n_significant_hac = sum(1 for p_value in p_values if p_value < FDR_ALPHA)
n_significant_fdr = int(fdr_result["n_rejected"])

inflation_hac = n_significant_naive / max(n_significant_hac, 1)
inflation_fdr = n_significant_naive / n_significant_fdr if n_significant_fdr else float("inf")

# 显示文字：已检验候选数：`{len(feature_names)}`
print(f"Candidates tested: {len(feature_names)}")
# 显示文字：通过普通双侧门槛 |t| > 1.96：`{n_significant_naive}`
print(f"  clearing a plain two-sided threshold at |t| > 1.96: {n_significant_naive}")
# 显示文字：计入重叠后仍通过：`{n_significant_hac}`
print(f"  still clearing it once the overlap is allowed for:  {n_significant_hac}")
# 显示文字：在 `{FDR_ALPHA}` 水平通过整个检验族校正：`{n_significant_fdr}`
print(f"  clearing the family-wide adjustment at {FDR_ALPHA}:        {n_significant_fdr}")
# 显示文字：仅考虑重叠，发现数即缩减至原来的 1/`{inflation_hac:.2f}`
print(f"Allowing for the overlap alone removes a factor of {inflation_hac:.2f}")
if np.isfinite(inflation_fdr):
    # 显示文字：同时采用两种校正后，发现数为原来的 1/`{inflation_fdr:.2f}`
    print(f"Allowing for both removes a factor of {inflation_fdr:.2f}")
else:
    # 显示文字：经整个检验族校正后没有候选留下，第二个缩减倍数无定义
    print("The family-wide adjustment leaves nothing, so the second factor is undefined")

# %% [markdown] tags=["results"]
# **筛选结果。** 51 个候选中有 49 个进入日度测量。排除的两项是求解器质量标记，在面板所有行上值都相同。49 个中，13 个越过普通门槛；考虑连续持有到期仓位之间的重叠后，仍通过的只剩 3 个；再按整个检验族校正，没有一个通过。单计重叠已让通过数缩小 4.33 倍，随后多重检验校正淘汰了其余各项。全体中平均日度排序一致性最大值为 0.0349，对应标的的 21 个交易日收益，其调整后 p 值为 0.263。

# %% [markdown]
# 左图按平均排序一致性的大小排列候选，用水平柱便于阅读名称。若该候选单独考虑时能通过校正重叠后的门槛，就用颜色突出。颜色并不代表整个检验族的决定，后者见右图及第 7 节。

# %%
top_n = min(15, len(eval_summary))
top = eval_summary.head(top_n).sort("ic_mean")

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=[
        "Largest average agreements, by candidate",
        "How far the overlap correction moves each one",
    ],
    horizontal_spacing=0.16,
)

for is_sig, label, color in [
    (False, "Not individually significant", COLORS["silver_muted"]),
    (True, "Individually significant, overlap allowed for", COLORS["blue"]),
]:
    subset = top.filter((pl.col("hac_p") < FDR_ALPHA) == is_sig)
    fig.add_trace(
        go.Bar(
            x=subset["ic_mean"].to_list(),
            y=subset["feature"].to_list(),
            orientation="h",
            marker_color=color,
            name=label,
        ),
        row=1,
        col=1,
    )

# %% [markdown]
# 右图把各候选的普通 t 统计量与考虑重叠后的 t 统计量相对照。上半区中位于对角线下方、下半区中位于对角线上方的点，都表示修正后向零收缩。点离对角线多远，显示原先有多少显著性源自把重叠仓位当作独立观测。

# %%
for is_sig, label, color in [
    (False, "Not individually significant", COLORS["silver_muted"]),
    (True, "Individually significant, overlap allowed for", COLORS["blue"]),
]:
    subset = eval_summary.filter((pl.col("hac_p") < FDR_ALPHA) == is_sig)
    fig.add_trace(
        go.Scatter(
            x=subset["naive_t"].to_list(),
            y=subset["hac_t"].to_list(),
            mode="markers",
            marker=dict(color=color, size=8),
            text=subset["feature"].to_list(),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

# %%
max_t = (
    max(
        float(eval_summary["naive_t"].abs().max() or 1.0),
        float(eval_summary["hac_t"].abs().max() or 1.0),
    )
    * 1.1
)
fig.add_trace(
    go.Scatter(
        x=[-max_t, max_t],
        y=[-max_t, max_t],
        mode="lines",
        line=dict(dash="dash", color=COLORS["neutral"]),
        showlegend=False,
    ),
    row=1,
    col=2,
)

fig.update_layout(
    template="ml4t",
    height=540,
    width=1100,
    title={
        "text": (
            "Allowing for the overlap pulls the strongest evidence towards zero"
            "<br><sup>Average daily rank IC against the hold-to-expiry short-straddle return, "
            "and the t-statistic on that average before and after the correction</sup>"
        )
    },
    margin=dict(l=110, r=30, t=110, b=60),
    legend=dict(orientation="h", y=-0.16, x=0),
)
# 显示文字：平均日度秩 IC
fig.update_xaxes(title_text="Average daily rank IC", zeroline=True, row=1, col=1)
# 显示文字：未考虑重叠的 t 统计量
fig.update_xaxes(title_text="t-statistic, overlap ignored", row=1, col=2)
fig.update_yaxes(title_text="Candidate", row=1, col=1)
# 显示文字：考虑重叠后的 t 统计量
fig.update_yaxes(title_text="t-statistic, overlap allowed for", row=1, col=2)
# 显示文字：两幅面板。左侧水平柱图按平均日度秩 IC 大小排列候选，仅 ret_21d、ret_10d 和 instr_delta 在考虑重叠后仍单独显著，以深色标出，另十二项用浅色。右侧散点图逐个对比不计和计入重叠的 t 统计量，对角虚线标示两者相等。所有点都向对角线的内侧移动，各 t 值都向零收缩。原先幅度最大的三项变化也最大：正侧 ret_21d 从 6.0 降到 2.4，ret_10d 从 5.7 降到 2.7；负侧 instr_delta 从 -4.6 收缩到 -2.4。
show_plotly_with_alt(
    fig,
    "Two panels. On the left, a horizontal bar chart of the average daily rank IC by "
    "candidate, ordered by size, with only ret_21d, ret_10d and instr_delta shaded as "
    "individually significant once the overlap is allowed for and the other twelve left pale. "
    "On the right, a scatter of the t-statistic with the overlap ignored against the "
    "t-statistic with it allowed for, one point per candidate, with a dashed diagonal marking "
    "where the two would agree. Every point sits inside the diagonal, so each t-statistic "
    "shrinks towards zero; the three largest move the most, ret_21d from 6.0 to 2.4 and ret_10d "
    "from 5.7 to 2.7 on the positive side, instr_delta from -4.6 to -2.4 on the negative.",
)

# %% [markdown]
# 本节重点是两幅图能支持的结论之间那一步距离。考虑重叠后，个别候选仍能单独脱颖而出；但同时检验全部候选之后，它们能否越过由多重搜索设定的门槛，是另一个问题。第 7 节的晋级规则根据后一个答案行动。

# %% [markdown]
# <a id="how-far-ahead-does-the-agreement-reach"></a>
#
# ### 排序一致性能够延伸到多远？
#
# 以上都针对约持有一个月的收益。若某个量的预测关系集中在前几日，到第十个交易日已消失，就不适用于当前交易节奏；若一个月后仍有关系，则可能通过减少交易频率节约成本。单一期限看不出这些差别，因此对 `02_labels` 另外写出的两种较短期未对冲结果，即未来五个、十个交易日的收益，重复相同测量。
#
# 两者只供诊断。第 7 节不根据这些数值作决定，因此它们不扩大上文多重检验校正的范围。图中将实际交易标签放在 `setup.yaml` 声明的持有期处，这是一个月到期合约的平均位置；各标的的实际预测期限会相差几个交易日。
#
# 右图用各项均值除以各自日度序列的标准差。这个比值说明相对于其自身的波动，均值有多大，有助于分辨较长期限是否真的更稳定，抑或只是序列更平滑。通常会跨验证期计算这一比值，但这里只含两个时期，做不到。

# %%
HORIZON_LABELS = {
    "fwd_ret_5d": int(_setup["labels"]["variant_buffers"]["fwd_ret_5d"].rstrip("D")),
    "fwd_ret_10d": int(_setup["labels"]["variant_buffers"]["fwd_ret_10d"].rstrip("D")),
    _primary_name: HOLD_SESSIONS,
}
session_grid = features[DATE_COL].unique().sort()

horizon_ic = {}
for label_name, horizon in sorted(HORIZON_LABELS.items(), key=lambda item: item[1]):
    if label_name == _primary_name:
        horizon_panel, horizon_col = eval_panel, primary_label_col
    else:
        horizon_labels = pl.read_parquet(CASE_DIR / "labels" / f"{label_name}.parquet")
        horizon_col = [
            c for c in horizon_labels.columns if c not in META_COLS and c != "instrument_id"
        ][0]
        horizon_panel = eval_panel.join(
            horizon_labels.select(JOIN_COLS + [horizon_col]), on=JOIN_COLS, how="inner"
        )
        exit_max = latest_exit_session(horizon_panel[DATE_COL], horizon, session_grid)
        if exit_max >= HOLDOUT_START:
            raise ValueError(f"A {label_name} position closing {exit_max} reaches the holdout")

    wide = daily_rank_ic(horizon_panel, horizon_col, leading_features)
    horizon_ic[horizon] = {
        feat: (
            float(wide[feat].mean()),
            float(wide[feat].mean() / wide[feat].std()) if wide[feat].std() else float("nan"),
        )
        for feat in leading_features
    }

# %%
horizons = sorted(horizon_ic)
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=[
        "Average agreement by horizon",
        "The same, against its own daily variation",
    ],
    horizontal_spacing=0.12,
)
# 均值最大的三个候选有独立名称及颜色，其余统一用灰色，避免图例中挤入十种难以辨认的颜色。
EMPHASIS_COLORS = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]

for panel, index in [(1, 0), (2, 1)]:
    for rank, feat in enumerate(leading_features):
        emphasised = rank < len(EMPHASIS_COLORS)
        fig.add_trace(
            go.Scatter(
                x=horizons,
                y=[horizon_ic[h][feat][index] for h in horizons],
                mode="lines+markers" if emphasised else "lines",
                line=dict(
                    color=EMPHASIS_COLORS[rank] if emphasised else COLORS["recede"],
                    width=2.5 if emphasised else 1.0,
                ),
                marker=dict(size=6),
                opacity=1.0 if emphasised else 0.45,
                name=feat if emphasised else "Other leading candidates",
                legendgroup=feat if emphasised else "other",
                showlegend=panel == 1 and (emphasised or rank == len(EMPHASIS_COLORS)),
                hovertext=feat,
            ),
            row=1,
            col=panel,
        )
    fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1), row=1, col=panel)

fig.update_layout(
    template="ml4t",
    height=520,
    width=1120,
    title={
        "text": (
            "Agreement holds out to the horizon the strategy actually trades"
            "<br><sup>Leading candidates measured against the five- and ten-session unhedged "
            "returns and against the hold-to-expiry return, which averages one month; the "
            "three largest are named</sup>"
        )
    },
    margin=dict(l=70, r=30, t=120, b=60),
    legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=9)),
)
# 显示文字：持有交易日数
fig.update_xaxes(title_text="Sessions held", tickvals=horizons)
# 显示文字：平均日度秩 IC
fig.update_yaxes(title_text="Average daily rank IC", row=1, col=1)
# 显示文字：均值除以日度标准差
fig.update_yaxes(title_text="Average divided by daily standard deviation", row=1, col=2)
# 显示文字：两面板共享横轴，分别取持有 5、10 和 21 个交易日。左图是平均日度秩 IC，右图为均值除以该序列的日度标准差。ret_21d、ret_10d 与 ret_5d 用具名彩色曲线，其余领先候选为浅灰线。三条彩线均在 10 日处下探，到 21 日升至最高，ret_21d 在左图约 0.035、右图约 0.28。灰线多数在零以下，也没有相同形态；这三个具名候选的排序一致性确实延伸到策略实际交易期限。
show_plotly_with_alt(
    fig,
    "Two panels sharing a horizontal axis of sessions held, at 5, 10 and 21. On the left the "
    "average daily rank IC and on the right the same average divided by its daily standard "
    "deviation. ret_21d, ret_10d and ret_5d are drawn as named coloured lines and the other "
    "leading candidates as pale grey lines. All three named lines dip at 10 sessions and rise "
    "to their highest value at 21, ret_21d reaching about 0.035 on the left and about 0.28 on "
    "the right. The grey lines mostly sit below zero and do not share that shape, so agreement "
    "holds out to the horizon the strategy actually trades for the named three.",
)

# %% [markdown]
# <a id="4-is-the-relationship-one-a-ranking-strategy-can-use"></a>
#
# ## 4. 这种关系适合用来排名交易吗？
#
# 少数极端值也可能产生相关，即使分布中部毫无规律。本策略真正依赖的是排序，会卖出排名一端的跨式组合。因此应问：候选值升高时，结果是否*持续地*改善？这样的关系才值得按排序操作，也能被线性模型表示。
#
# 在每个交易日内部，按候选值将标的排序，分成五个等大组。策略在同日可交易标的之间作选择，所以应日内分组；若在整块样本上统一划分，某天的分布会影响另一天的分界，时间上的变动便会混进原本要和纯截面指标相互对照的诊断。
#
# 先计算各日各组内的平均结果，再跨日期平均这些日值，并评估最终五个均值有多接近一路上升或下降。第二步各日等权，因为策略每天交易固定数量的标的，而非固定比例的横截面。若直接一次性平均组中所有标的日记录，覆盖最广的几天将决定图形。纳入日期所须满足的条件也与前面计算相关时相同。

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
        primary_label_col,
        date_col=DATE_COL,
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_CROSS_SECTION,
    )
    if profile is None:
        continue
    quantile_spreads[feat] = {"q_means": profile.means, "spread": profile.spread}
    monotonicity_scores[feat] = profile.monotonicity

MONOTONE_MIN = 0.8  # 五组均值需要多接近连续上升或下降的走势

n_monotone = sum(1 for s in monotonicity_scores.values() if abs(s) >= MONOTONE_MIN)
# 显示文字：`{len(monotonicity_scores)}` 个已评分候选中，`{n_monotone}` 个达到 `{MONOTONE_MIN}`
print(f"{n_monotone} of {len(monotonicity_scores)} scored candidates reach {MONOTONE_MIN}")

# %% [markdown]
# 每个候选一个面板，共享纵轴尺度，避免把平缓轮廓通过重新缩放画得格外陡峭。图中绘制所有实际接受此诊断的候选，以便读者与上方数量核对。从最低组到最高组，柱色逐渐加深，只表示次序，不说明哪一端更好。
#
# 标签始终从期权卖方视角书写。`02_labels` 的定义为“所收权利金减平仓成本，再除以所收权利金”。正值代表卖出跨式盈利，组均值越高表现越好。此处几乎所有组的平均值都为负，原因出在样本：两个验证期包括 2020 年初的波动行情。

# %%
if quantile_spreads:
    feats_to_show = list(quantile_spreads.keys())
    n_show = len(feats_to_show)
    n_cols = min(5, n_show)
    n_rows_fig = (n_show + n_cols - 1) // n_cols
    quintile_shades = [
        COLORS["silver_muted"],
        COLORS["recede"],
        COLORS["neutral"],
        COLORS["slate"],
        COLORS["blue"],
    ]
    # 各面板共用纵轴尺度，避免将平坦轮廓重新缩放成陡峭形态。纵轴始终包括零；若柱子相对任意其他基准画出，长度便失去清楚含义。
    q_low = min(0.0, min(min(q["q_means"]) for q in quantile_spreads.values()))
    q_high = max(0.0, max(max(q["q_means"]) for q in quantile_spreads.values()))
    q_pad = 0.08 * (q_high - q_low or 1.0)

    fig = make_subplots(
        rows=n_rows_fig,
        cols=n_cols,
        subplot_titles=feats_to_show,
        shared_yaxes=True,
        vertical_spacing=0.16,
    )
    for idx, feat in enumerate(feats_to_show):
        r, c = divmod(idx, n_cols)
        q_means = quantile_spreads[feat]["q_means"]
        fig.add_trace(
            go.Bar(
                x=[f"Q{i + 1}" for i in range(len(q_means))],
                y=q_means,
                marker_color=quintile_shades[: len(q_means)],
                showlegend=False,
            ),
            row=r + 1,
            col=c + 1,
        )
    fig.update_layout(
        template="ml4t",
        height=300 * n_rows_fig,
        width=1150,
        title={
            "text": (
                "Few of the leading candidates order the outcome steadily"
                "<br><sup>Average hold-to-expiry short-straddle return by within-day candidate "
                "quintile, lowest fifth on the left; shared vertical scale</sup>"
            )
        },
        margin=dict(t=130, b=70),
    )
    fig.update_yaxes(range=[q_low - q_pad, q_high + q_pad])
    # 显示文字：交易日内的五分位组
    fig.update_xaxes(title_text="Quintile within the trading day", row=n_rows_fig, col=1)
    for row in range(1, n_rows_fig + 1):
        # 显示文字：卖方平均收益
        fig.update_yaxes(title_text="Average return to the seller", row=row, col=1)
    # 显示文字：小型柱状图矩阵，每个领先候选一图，横轴从左侧 Q1 到右侧 Q5，显示当日各候选五分位组的平均卖出跨式到期收益。纵轴共用，所有柱均为负。只有 ret_10d 全程没有反转，从 Q1 的约 -0.098 升到 Q5 的约 -0.016。ret_21d 形态相近，但头两组都约为 -0.095，彼此持平。instr_delta 总体方向相反，Q1 亏得最少、Q5 亏得最多，但并非单调。其他七项都在中间出现反转：ret_5d、instr_ret_5d、iv_rv_ratio 及 iv_rv_ratio_pctl 在 Q2 最负，iv_mom_10d 在 Q3 最负，vrp_mom_10d 和 vrp_mom_5d 在 Q4 最负。它们的五分位排序没有贯彻到整个截面。
    show_plotly_with_alt(
        fig,
        "Grid of small bar charts, one per leading candidate, each showing the average "
        "hold-to-expiry short-straddle return by within-day candidate quintile from Q1 on the "
        "left to Q5 on the right, on a shared vertical scale where every bar is negative. Only "
        "ret_10d orders the outcome without a reversal, rising from about -0.098 at Q1 to about "
        "-0.016 at Q5; ret_21d has the same shape but its first two bars are level, at about "
        "-0.095. instr_delta runs the other way, least negative at Q1 and most negative at Q5, "
        "but not steadily. The other seven reverse somewhere in the interior: ret_5d, "
        "instr_ret_5d, iv_rv_ratio and iv_rv_ratio_pctl are most negative at Q2, iv_mom_10d at "
        "Q3, and vrp_mom_10d and vrp_mom_5d at Q4, so their quintile ordering does not carry "
        "through.",
    )

# %% [markdown]
# <a id="5-which-candidates-are-the-same-evidence-twice"></a>
#
# ## 5. 哪些候选重复表达了同一份证据？
#
# 此前的每项测量都单独考察一个候选，仿佛只有它一个。实际上，许多候选并不相互独立。有几个候选以不同的回看期衡量同一隐含波动率。一个量的百分位只是该量的另一种表示，秩相关完全无法区分二者。两个候选若近乎相同，两次晋级就只代表一份证据。把晋级数当作发现数，会夸大筛选所得。
#
# 本节衡量这种重复的程度，保留所有候选。要决定冗余组中保留哪一项，需要同时考察整套特征。建模章节用正则化处理这个问题，单变量筛选本身无法作出这个决定。

# %% [markdown]
# 相关性使用覆盖整个时期、等间隔抽取的部分交易日计算。它仅用于描述特征集合，没有后续估计依赖其具体数值，因此不必纳入每个交易日。

# %%
corr_features = [f for f in evaluable_features if f in ic_results]
sample_step = max(1, n_dates // 200)
sample_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]
corr_data = (
    eval_panel.filter(pl.col(DATE_COL).is_in(sample_dates)).select(corr_features).to_pandas()
)
corr_matrix = corr_data.corr(method="spearman")

high_corr_pairs = [
    (corr_matrix.columns[i], corr_matrix.columns[j], round(corr_matrix.iloc[i, j], 3))
    for i in range(len(corr_matrix.columns))
    for j in range(i + 1, len(corr_matrix.columns))
    if abs(corr_matrix.iloc[i, j]) > REDUNDANCY_CUT
]

# 显示文字：有 `{len(high_corr_pairs)}` 对候选的相关系数绝对值超过 `{REDUNDANCY_CUT}`
print(f"{len(high_corr_pairs)} candidate pairs correlate above {REDUNDANCY_CUT} in absolute value")
display(
    pl.DataFrame(
        sorted(high_corr_pairs, key=lambda x: -abs(x[2]))[:10],
        schema=["candidate", "paired with", "rank correlation"],
        orient="row",
    )
)

# %% [markdown]
# 下图只含领先候选，因为五十项的完整矩阵标签难以辨认且大部分区域信息量有限。又因相关矩阵对称，保留一个三角即可。行按本笔记本一贯采用的次序，即平均一致性最高者在前。因此成片颜色表示一组近乎重复、同时排名也接近的候选。

# %%
_div = style.ml4t_diverging()
ml4t_corr_scale = [[0.0, _div[0]], [0.5, _div[1]], [1.0, _div[2]]]
corr_plot_features = eval_summary.head(min(25, len(eval_summary)))["feature"].to_list()
corr_plot = corr_matrix.loc[corr_plot_features, corr_plot_features]
corr_display = corr_plot.mask(np.triu(np.ones(corr_plot.shape, dtype=bool)))
fig = go.Figure(
    data=go.Heatmap(
        z=corr_display.values,
        x=corr_plot.columns.tolist(),
        y=corr_plot.columns.tolist(),
        colorscale=ml4t_corr_scale,
        zmid=0,
        zmin=-1,
        zmax=1,
        colorbar=dict(title="Spearman correlation"),
    )
)
fig.update_layout(
    title={
        "text": (
            "Several pairs here are one quantity written two ways"
            "<br><sup>Rank correlation between the leading candidates, on a sample of trading "
            "days; ordered by average agreement, strongest first</sup>"
        )
    },
    template="ml4t",
    height=800,
    width=950,
    margin=dict(l=150, r=50, t=110, b=150),
)
fig.update_xaxes(tickfont=dict(size=9))
fig.update_yaxes(tickfont=dict(size=9))
# 显示文字：下三角热图显示在抽样交易日上 25 个候选之间的 Spearman 秩相关，按平均排序一致性从强到弱排列，色带由红至绿，对应 -1 至 +1。300 个非对角单元中，四分之三在正负两侧幅度都小于 0.3，颜色较淡。绿色标出几乎是同一量的不同写法：instr_dte 与 dte_normalized 恰为 1.00；rv_10d、rv_21d 与 sv_vol 分别为 0.94、0.92；instr_rel_spread 与 spread_pctl、sv_vrp 与 vrp_10d 均为 0.86；iv_rv_ratio 与 iv_rv_ratio_pctl 为 0.78。最深的红色出现在实现波动率与方差风险溢价项之间：rv_5d 与 vrp_5d、rv_21d 与 iv_rv_ratio 均为 -0.63，sv_vrp 与 sv_vol 为 -0.58，说明这些量彼此反向变动，并非相互独立。
show_plotly_with_alt(
    fig,
    "Lower-triangular heatmap of the Spearman rank correlation between 25 candidates on a "
    "sample of trading days, ordered by average agreement with the strongest first, on a "
    "red-to-green scale from -1 to +1. Three quarters of the 300 off-diagonal cells are paler "
    "than 0.3 either way. The green ones mark pairs that are close to one quantity written "
    "twice: instr_dte with dte_normalized at exactly 1.00, rv_10d and rv_21d with sv_vol at "
    "0.94 and 0.92, instr_rel_spread with spread_pctl and sv_vrp with vrp_10d both at 0.86, and "
    "iv_rv_ratio with iv_rv_ratio_pctl at 0.78. The strongest red cells set realized volatility "
    "against the variance-risk-premium terms - rv_5d with vrp_5d and rv_21d with iv_rv_ratio "
    "both at -0.63, sv_vrp with sv_vol at -0.58 - so those pairs move opposite each other "
    "rather than independently.",
)

# %% [markdown]
# <a id="the-same-evidence-grouped-by-family"></a>
#
# ### 按特征族归纳同一批证据
#
# 按照 `config/setup.yaml` 声明的族汇总候选，可以看出哪些研究思路有发现，而不只是哪些列有发现。每族的平均绝对排序一致性是粗略摘要，不能用来决策：一个强项、五个弱项的均值可能等于六项平庸候选的均值。但读者要决定沿哪个方向继续构建特征时，族层面的信息更有意义。

# %%
family_ic = {}
fdr_sig_set = set(eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list())

for feat in ic_results:
    fam = families.get(feat, "other")
    family_ic.setdefault(fam, []).append(
        {"feature": feat, "ic": ic_results[feat]["mean_ic"], "fdr_sig": feat in fdr_sig_set}
    )

family_summary = {}
for fam, feats in sorted(family_ic.items()):
    ics = [f["ic"] for f in feats if f["ic"] is not None]
    family_summary[fam] = {
        "measured": len(feats),
        "mean |agreement|": round(float(np.mean([abs(ic) for ic in ics])), 4) if ics else 0.0,
        "mean agreement": round(float(np.mean(ics)), 4) if ics else 0.0,
        "family-wide discoveries": sum(1 for f in feats if f["fdr_sig"]),
    }

fam_df = pl.DataFrame(
    [{"family": fam, **stats} for fam, stats in family_summary.items()],
    schema={
        "family": pl.String,
        "measured": pl.Int64,
        "mean |agreement|": pl.Float64,
        "mean agreement": pl.Float64,
        "family-wide discoveries": pl.Int64,
    },
).sort("mean |agreement|", descending=True)
display(fam_df)

# %% [markdown]
# <a id="6-how-much-of-it-is-about-volatility-rather-than-direction"></a>
#
# ## 6. 有多少是波动率关系，又有多少来自方向？
#
# 无论标的向哪个方向大幅运动，卖出跨式都会亏钱。因此收益既与未来波动程度有关，也与标的实际向哪里走有关。一个按未来价格方向给标的排序的候选，在第 2 节可能看起来与一个按未来波动率排序的候选完全一样。
#
# 第二个标签帮助区分两者。它基于相同仓位，每日调整股票头寸，抵消期权对标的价格变化的敏感度，从而对冲方向敞口，使剩余结果更接近纯波动率收益。不过，这个对冲变体在十个交易日后平仓，并非持有到期。对冲方式和期限同时改变，所以这是敏感性检查，不能作严格归因：候选在两幅图间的差别，无法单独归于其中某一项。

# %% [markdown]
# 把评估数据框与第二个标签连接，不围绕它重新构造样本，从而沿用第 2 节测量的相同记录。

# %%
dh_eval = eval_panel.join(
    secondary_label_df.select(JOIN_COLS + [secondary_label_col]),
    on=JOIN_COLS,
    how="inner",
)

# %% [markdown]
# 原留出边界针对跨式到期日，而第二种仓位的平仓日不同。当前面板内所有到期日都晚于十个交易日，所以第二种仓位恰好总是更早关闭。这个性质来自本批数据，代码未先验保证，必须在此检查。否则只要出现更短到期合约，就可能仅在本节留下泄漏缺口，而上方各节均不报错。

# %%
SECONDARY_HORIZON_SESSIONS = int(_setup["labels"]["variant_buffers"][_secondary_name].rstrip("D"))
dh_endpoint_max = latest_exit_session(dh_eval[DATE_COL], SECONDARY_HORIZON_SESSIONS, session_grid)
if dh_endpoint_max >= HOLDOUT_START:
    raise ValueError(f"A delta-hedged position closing {dh_endpoint_max} reaches the holdout")

# %% [markdown]
# 日度测量方法与第 2 节相同，仅更换标签，仍对每项候选单独应用截面覆盖下限。

# %%
dh_ic_wide = daily_rank_ic(dh_eval, secondary_label_col, cs_features)

dh_ic_results = {}
for feat in cs_features:
    ic_df = (
        dh_ic_wide.select([DATE_COL, pl.col(feat).alias("ic")])
        .drop_nulls(subset=["ic"])
        .filter(pl.col("ic").is_finite())
    )
    if len(ic_df) < MIN_IC_DAYS:
        continue
    dh_ic_results[feat] = float(ic_df["ic"].mean())

# %% [markdown]
# 对具备两种测量的每个候选都绘一点。点在对角线上说明对两种结果定义的一致性相同；点落在纵轴则表示对冲结果有信息，但对实际交易标签没有信息。标记三个标的收益期限及期权本身的方向敏感度，因为区分方向与波动率对这些候选尤其重要。

# %%
dh_rows = []
for feat in cs_features:
    if feat in ic_results and feat in dh_ic_results:
        dh_rows.append(
            {
                "feature": feat,
                "ic_unhedged": round(ic_results[feat]["mean_ic"], 4),
                "ic_hedged": round(dh_ic_results[feat], 4),
            }
        )

if dh_rows:
    dh_df = pl.DataFrame(dh_rows).sort(pl.col("ic_unhedged").abs(), descending=True)
    highlighted = ["ret_5d", "ret_10d", "ret_21d", "instr_delta"]
    background = dh_df.filter(~pl.col("feature").is_in(highlighted))
    foreground = dh_df.filter(pl.col("feature").is_in(highlighted))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=background["ic_unhedged"].to_list(),
            y=background["ic_hedged"].to_list(),
            mode="markers",
            marker=dict(color=COLORS["silver_muted"], size=7),
            text=background["feature"].to_list(),
            name="Other candidates",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=foreground["ic_unhedged"].to_list(),
            y=foreground["ic_hedged"].to_list(),
            mode="markers+text",
            marker=dict(color=COLORS["blue"], size=9),
            text=foreground["feature"].to_list(),
            textposition="top center",
            name="Underlying return and option delta",
        )
    )

# %% [markdown]
# 两轴共用同一对称尺度，点与对角线的距离才可直接理解为差异，避免坐标范围不同制造错觉。

# %%
if dh_rows:
    label_limit = float(max(dh_df["ic_unhedged"].abs().max(), dh_df["ic_hedged"].abs().max()) * 1.1)
    fig.add_trace(
        go.Scatter(
            x=[-label_limit, label_limit],
            y=[-label_limit, label_limit],
            mode="lines",
            line=dict(color=COLORS["neutral"], dash="dash"),
            showlegend=False,
        )
    )
    # 显示文字：平均秩 IC：未对冲、持有到期
    # 显示文字：平均秩 IC：十个交易日、delta 对冲
    fig.update_layout(
        title={
            "text": (
                "The underlying's own return keeps its direction; the option's does not"
                "<br><sup>Average daily rank IC against each outcome definition; hedge "
                "treatment and horizon both differ, so the gap is not a hedge effect</sup>"
            )
        },
        template="ml4t",
        width=850,
        height=600,
        xaxis_title="Average rank IC: hold-to-expiry, unhedged",
        yaxis_title="Average rank IC: ten sessions, delta-hedged",
        xaxis_range=[-label_limit, label_limit],
        yaxis_range=[-label_limit, label_limit],
        margin=dict(l=90, r=30, t=110, b=80),
    )
    # 显示文字：散点图以未对冲持有到期结果的平均秩 IC 为横轴，以十个交易日 delta 对冲结果的平均秩 IC 为纵轴，每个候选一点，虚对角线标记两者相等。三个具名标的收益候选都在正值区且靠近对角线，其中 ret_21d 最高，未对冲为 0.035、对冲为 0.038，说明方向在两种标签下均保持。instr_delta 位于左上象限，未对冲约 -0.018、对冲约 +0.017，符号改变。若干未标名点远在对角线上方，其中方差风险溢价及 iv_rv_ratio 相关列未对冲接近 0.01，对冲后达到 0.04 至 0.05。两轴的对冲和持有期均有差别，差距不能单独归于对冲。
    show_plotly_with_alt(
        fig,
        "Scatter of the average rank IC against the ten-session delta-hedged outcome on the "
        "vertical axis versus the hold-to-expiry unhedged outcome on the horizontal, one point "
        "per candidate, with a dashed diagonal marking where the two would agree. The three "
        "underlying-return candidates are labelled and sit close to the diagonal on the "
        "positive side, ret_21d the highest of them at 0.035 unhedged and 0.038 hedged, so "
        "their direction survives both outcome definitions. instr_delta is labelled in the "
        "upper-left quadrant at about -0.018 unhedged and +0.017 hedged, changing sign between "
        "them. Several unlabelled points sit far above the diagonal - the variance-risk-premium "
        "and iv_rv_ratio columns reach 0.04 to 0.05 hedged on an unhedged reading near 0.01. "
        "Hedge treatment and horizon both differ between the axes, so the gap is not a hedge "
        "effect on its own.",
    )

# %% [markdown]
# <a id="7-the-decision-each-candidate-earned"></a>
#
# ## 7. 各候选的筛选决定
#
# 每个候选都归入第 7 章定义的三类决定之一。下表中的阈值均为笔记本开头配置的常量。
#
# | 决定 | 判定条件 |
# |---|---|
# | **PROCEED（继续）** | 满足以下任一路径即可。第一，经过整个检验族的多重检验校正后，在 `FDR_ALPHA` 水平上仍获保留。第二，排序一致性为正的验证期占比至少为 `SIGN_CONSISTENCY_MIN`，且平均排序一致性的绝对值达到 `IC_THRESHOLD`。 |
# | **STOP（停止）** | 未通过第 1 节的一项筛选：有观测值的行占比低于 `COVERAGE_MIN`，或重复前值的行占比高于 `STALENESS_MAX`。 |
# | **REVISE（修订）** | 其余候选均进入建模章节，但尚无单独考察该候选所得的结果为其提供支持。 |
#
# 通往 PROCEED 的两条路径支持的结论不同，台账的 `note` 列记录了各候选走的是哪条路径。第一条来自已考虑多重性的检验。第二条是**探索**路径：用两个验证期衡量五十个候选，对整个检验族进行校正后，往往一个也留不下来，而一张空清单对后续建模没有帮助。通过探索路径晋级，说明候选值得进一步研究，尚未得到证实。
#
# 第二条路径中的*为正*应按字面理解。它要求各期方向一致，**并且**方向向上。因此，即使某个候选能可靠地将标的反向排序，即候选值越低，跨式组合收益越高，它也无法经由这条路径晋级。这类候选以 REVISE 进入建模章节。第 2 节的分期图展示了规则未据以晋级的证据。

# %%
triage = {}
for feat in all_feature_cols:
    if not readable[feat]:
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

    if feat in fold_constant_features:
        if is_fdr_sig:
            triage[feat] = ("PROCEED", "fdr_significant_fold_constant")
        else:
            triage[feat] = ("REVISE", "fold_constant")
    elif is_fdr_sig:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif sign_con >= SIGN_CONSISTENCY_MIN and abs_ic >= IC_THRESHOLD:
        triage[feat] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feat] = ("REVISE", "not_significant_standalone")

# %% [markdown]
# <a id="the-ledger"></a>
#
# ### 筛选台账
#
# 每个候选一行，记录决定及其所依据的每项测量，让读者可以从文件重新推导，而无需直接相信结论。第 20 章笔记本读取全部九个案例的同类文件，将它们汇成一张表。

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
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")
print("Wrote evaluation/triage_ledger.parquet")
display(triage_ledger.group_by("decision").len().sort("decision"))

# %% [markdown]
# 每个均值背后的日度序列也一并写出，形成按候选和日期索引的长表。它保存台账摘要统计所压缩的原始证据，也是第 2 节首幅图的数据来源。

# %%
ic_ts_frames = [
    ts.with_columns(pl.lit(feat).alias("feature")) for feat, ts in ic_timeseries.items()
]

if ic_ts_frames:
    ic_ts_all = pl.concat(ic_ts_frames)
    ic_ts_all.write_parquet(EVAL_DIR / "ic_timeseries.parquet")
    print(f"Wrote evaluation/ic_timeseries.parquet ({len(ic_ts_all):,} rows)")

# %% [markdown]
# 达到 PROCEED 的候选，连同各自的证据和晋级路径。

# %%
proceed_features = sorted(f for f, (d, _) in triage.items() if d == "PROCEED")
revise_features = [f for f, (d, _) in triage.items() if d == "REVISE"]
stop_features = [f for f, (d, _) in triage.items() if d == "STOP"]

display(
    triage_ledger.filter(pl.col("decision") == "PROCEED")
    .select(
        "feature",
        "family",
        pl.col("ic_mean").round(4),
        pl.col("hac_t").round(2),
        pl.col("fdr_p").round(3),
        "sign_consistency",
        "note",
    )
    .sort(pl.col("ic_mean").abs(), descending=True)
)

# %% [markdown] tags=["results"]
# **筛选归类。** 在 51 个候选中，台账记录 7 个 PROCEED、42 个 REVISE、2 个 STOP。两个 STOP 都是质量标记，失败原因是陈旧性：它们每行都有值，但所有行的值都相同，无法据此排序。由于没有任何候选通过整个检验族的调整，全部 7 次晋级都走探索路径，分别是三个期限的标的收益、跨式组合自身的 5 个交易日收益，以及三个方差风险溢价相关量。它们均在两个验证期为正，且达到 `IC_THRESHOLD`。
#
# 七项中的 `iv_rv_ratio` 及其当日百分位的平均排序一致性精确到四位小数仍相同，因为给一个量的百分位排序等同于给原量排序。因此晋级的是七列，独立证据不足七份。`instr_delta` 展示晋级规则触及不到的情况：其平均一致性按幅度列第四，是单独通过考虑重叠后门槛的三个候选之一，两期却都为负，因此仍以 REVISE 进入建模章节。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **按当日可交易资产排序。** 对在周五已报价标的中选择的策略，有用的是能正确排列这些标的的量。如果一次混合全部标的及日期算相关，还会混入市场随时间的变化。本笔记本的测量先在单一交易日内完成，再跨日平均。
#
# 2. **报告显著性前先说明持有期。** 连续日期开立的仓位重叠，每日测量不独立，普通误差棒会过窄。由配置的持有期推导修正范围，而非手填滞后数，持有期改变时这层联系仍清晰可见。
#
# 3. **查看 p 值以前先说明搜索范围。** 检验了多少候选、针对哪个标签，决定了显著性主张如何解读。凡仅用于诊断、不参与决策的测量都要明说，否则搜索范围就会在不知不觉中扩大。
#
# 4. **晋级数量不能直接当作发现数量。** 单变量筛选会将一个量及其单调变换各晋级一次，秩相关甚至无法区分它们，背后却可能只有一份证据。第 5 节展示这种重复。该保留冗余组中的哪一项，需要像建模章节那样同时考虑完整特征集。
#
# 5. **无人晋级未必是筛选失败，凭稳定性晋级也不代表得到证实。** 记录每项候选走哪条路径，便可避免把两类结果混为一个数字。
#
# **已知局限。** 全篇仅作单变量筛选，无法识别仅在与其他量结合时才有信息的候选，也不能对多变量模型作出结论。这里只测量与某一结果的关联；支付期权交易成本之后还剩多少，由第 16 至 18 章衡量。两个验证期足以揭示方向改变，却不足以刻画关系究竟多稳定。第二条晋级路径的阈值体现哪些信号值得后续关注的判断，并非从数据中推断出的结论。
#
# **下一步**：[`06_linear`](06_linear.ipynb) 用完整特征面板拟合带惩罚的线性模型，不读取这份台账；此处的晋级只是建议的阅读顺序。第 20 章笔记本（[`02_feature_evaluation`](../../20_strategy_synthesis/02_feature_evaluation.ipynb)）会同时读取九个案例的台账，构造跨案例比较表。
