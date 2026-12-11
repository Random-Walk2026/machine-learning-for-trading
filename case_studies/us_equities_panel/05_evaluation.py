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
# <a id="us-equities-panel-feature-evaluation"></a>
#
# # 美国股票面板：特征评估
#
# [`03_financial_features`](03_financial_features.ipynb) 与 [`04_model_based_features`](04_model_based_features.ipynb) 构造的每个特征都是一个候选，可能有助于按下一交易日的收益给股票排序。本笔记本逐一衡量各特征的排序能力，考虑在一次尝试这么多特征的情况下有多少关联可能源于偶然，并给每个特征记录一项取舍决定。
#
# 读取两份特征文件、主标签文件及 `config/setup.yaml` 中的向前滚动设计。向 `evaluation/` 写入两个文件：一是逐特征登记表，列明决定及证据，[`20_strategy_synthesis/02_feature_evaluation`](../../20_strategy_synthesis/02_feature_evaluation.ipynb) 读取它以建立跨案例比较；二是计算登记表所依据的日度相关系数序列。
#
# 一次评估一个特征只是单变量筛查。两个单独排名能力都弱的特征合用可能很强，一个单独排名良好的特征在模型已有另一特征时也可能毫无增益。因此本阶段提供可复核的逐候选证据记录，供 [`06_linear`](06_linear.ipynb) 及后续模型笔记本综合衡量。
#
# **学习目标**
#
# - 每个交易日在有报价的股票横截面上计算特征与下一交易日收益的相关系数，再取每日相关的平均值，以衡量该特征的排序能力。
# - 为平均相关系数计算区间，并允许相邻的日度相关系数彼此依赖。
# - 根据同时检验的特征数量，算出已发现的关联中有多少可能仅凭偶然产生，并说明这里“检验了多少个”的含义。
# - 在各向前滚动评估期分别给每个特征评分，从而区分只在某一阶段有效的关联与可重复的关联。
# - 阅读按特征五分位组计算的平均收益，判断采用排序的策略能否利用这种关系。
# - 找出反复提供同一份证据的特征，并从各组各保留一个。
#
# **书中对应内容**：第 7 章第 7.3 节（特征与标签的单变量评估）以及
# 第 7.4 节（搜索次数核算与多重检验）。
#
# **前置条件**：已运行 [`02_labels`](02_labels.ipynb)、
# [`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb)。

# %%
# 中文说明
# 美国股票面板的特征评估。
#
# 对第 8 章的金融特征及第 9 章的模型特征，针对主要前瞻收益标签进行单变量筛查，控制多重检验，考察各折稳定性与冗余，最后对每个特征作出分类处置决定。
"""Feature Evaluation - US Equities Panel.

Univariate screening of the Chapter 8 financial features and the Chapter 9 model-based
features against the primary forward-return label, with multiplicity control, fold
stability and redundancy, ending in a per-feature triage decision.
"""

import gc
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import (
    compute_ic_hac_stats,
    compute_ic_uncertainty,
    cross_sectional_ic_series,
)
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from case_studies.utils.cv_window import modeling_fold_boundaries
from case_studies.utils.feature_engineering import quantile_profile
from utils.artifact_specs import load_setup_config, resolve_label_buffer, resolve_label_horizon
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
MAX_SYMBOLS = 0
SEED = 42

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 六项设置决定本笔记本的运行方式。六项都从 `config/setup.yaml` 读取，无需在这里重填，以免此处评估与后续训练的设置出现分歧。
#
# **主标签**是所有特征用来评分的前瞻收益，**期限**说明该收益覆盖未来多少个交易日。期限还决定另两件事。其一，评估应在**留出期**之前预留多长的空档；留出期是特意留到最后只测量一次的较晚时段。评估窗口最后一个交易日的决策，其结果必须在留出期开始前已知，否则筛查就会读到本不允许看的交易日。其二，期限决定 C 节标准误的带宽，因为跨多个交易日的收益与下一观测重叠，导致相邻的日度相关系数相互依赖。
#
# **向前滚动设计**包括折数、每折训练多久以及之后评分多久。它同时决定此处给特征评分的交易日和后续验证模型的交易日。A 节从标签文件解析设计，[`04_model_based_features`](04_model_based_features.ipynb) 和建模阶段也采用相同来源，故第 *k* 折在各处都指同一窗口。
#
# **最小横截面规模**由案例策略实际建仓所需的股票数决定。`setup.yaml` 扫描多空组合，每侧最多五十只股票。如果某天报价股票少于一百只，就无法执行这样的排名策略，该日的相关系数也不能作为关于此策略的证据。

# %%
CASE_STUDY_ID = "us_equities_panel"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

DATE_COL = "timestamp"
ENTITY_COL = "symbol"
JOIN_COLS = [DATE_COL, ENTITY_COL]

SETUP = load_setup_config(CASE_STUDY_ID)
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
assert LABEL_BUFFER, f"no label buffer configured for {PRIMARY_LABEL}"
LABEL_HORIZON = int(resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP).rstrip("Dd"))
HOLDOUT_START = date.fromisoformat(str(SETUP["evaluation"]["holdout_start"]))
N_SPLITS = SETUP["evaluation"]["n_splits"]
TOP_K_PER_SIDE = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])
MIN_CROSS_SECTION = 2 * TOP_K_PER_SIDE

set_global_seeds(SEED)

# 显示文字：标签　`{PRIMARY_LABEL}`，未来 `{LABEL_HORIZON}` 个交易日的收益
print(f"Label            {PRIMARY_LABEL}, the return over the next {LABEL_HORIZON} session")
# 显示文字：留出期　从 `{HOLDOUT_START}` 开始；以下所有计算均在此前截止
print(f"Holdout          opens {HOLDOUT_START}; everything below stops before it")
# 显示文字：向前滚动　`{N_SPLITS}` 折，每折训练 `{SETUP['evaluation']['train_size']}`
print(f"Walk-forward     {N_SPLITS} folds of {SETUP['evaluation']['train_size']} training")
# 显示文字：每折评分期 `{SETUP['evaluation']['val_size']}`
print(f"                 scored over {SETUP['evaluation']['val_size']} each")
# 显示文字：横截面　至少有 `{MIN_CROSS_SECTION}` 只股票报价，对应组合两侧合计的需求，
print(f"Cross-section    at least {MIN_CROSS_SECTION} names quoted, which is both sides of a")
# 显示文字：即持有 `{TOP_K_PER_SIDE}` 个多头和 `{TOP_K_PER_SIDE}` 个空头
print(f"                 book holding {TOP_K_PER_SIDE} long and {TOP_K_PER_SIDE} short")

# %% [markdown]
# <a id="a-panel-and-the-holdout-seal"></a>
#
# ## A. 面板与留出期隔离
#
# <a id="the-sessions-the-folds-are-cut-from"></a>
#
# ### 从哪些交易日切出验证折
#
# 每个向前滚动折先设训练窗口，再设较晚的评分窗口，用于评估已训练的模型。各折依次向前推进，使最后一折尽可能靠近标签所允许的留出期边界。边界按交易日清单中的位置切分，因此采用哪份清单决定了各边界的实际日期。
#
# 通过 `modeling_fold_boundaries` 从标签文件取得交易日。[`04_model_based_features`](04_model_based_features.ipynb) 用同一调用解析自己的验证折，连接另一侧的 `load_modeling_dataset` 亦然。因此三处的第 *k* 折按构造就是同一窗口，无需靠人为约定保持一致。

# %%
temporal_scan = pl.scan_parquet(CASE_DIR / "features" / "model_based.parquet")
temporal_names = temporal_scan.collect_schema().names()
temporal_cols = [c for c in temporal_names if c not in JOIN_COLS]
assert "fold" not in temporal_names, (
    "model_based.parquet carries a fold column, which this stage has no key to read it by: "
    "a stock-session is expected to carry one value"
)
sessions = temporal_scan.select(DATE_COL).unique().sort(DATE_COL).collect()[DATE_COL].to_list()
# 显示文字：`{len(sessions):,}` 个交易日，从 `{sessions[0]}` 至 `{sessions[-1]}`
print(f"{len(sessions):,} trading sessions, {sessions[0]} to {sessions[-1]}")

splits = modeling_fold_boundaries(CASE_STUDY_ID, PRIMARY_LABEL)
for split in splits:
    # 显示文字：第 `{split['fold']:>2}` 折：评分期从 `{split['val_start']}` 至 `{split['val_end']}`
    print(f"  Fold {split['fold']:>2}: scored over {split['val_start']} to {split['val_end']}")

# %% [markdown]
# <a id="one-value-per-session-and-symbol"></a>
#
# ### 每个交易日每只股票各有一个值
#
# 每项模型特征对一个交易日和股票只有一个值，因为背后估计的边界由重新拟合的日程决定，而不由折决定。生成该值的参数只用严格早于该日的交易日拟合，与之后由哪一折选中此行无关。因此不需要按折筛选或换入其他值，直接按原文件读取，并断言两列构成的键唯一。若存在重复，会悄悄使下面每项统计所依赖的记录成倍增加。
#
# 限制在各评分窗口的并集内，仍有固定后续分析时段的作用。第 8 章的特征覆盖每个交易日，若要其相关系数与模型特征可比，两组特征就必须使用相同日期。不属于任何一折评分期的交易日在此排除，单元会打印其数量，而不会任由数据连接来决定。

# %%
val_windows = {int(s["fold"]): (s["val_start"], s["val_end"]) for s in splits}
in_a_scoring_window = pl.any_horizontal(
    [pl.col(DATE_COL).is_between(start, end) for start, end in val_windows.values()]
)
temporal = temporal_scan.filter(in_a_scoring_window).collect()
assert temporal.select(JOIN_COLS).is_duplicated().sum() == 0, (
    "the model-based artifact repeats a session and symbol; a downstream join would multiply rows"
)

covered = temporal[DATE_COL].unique().sort().to_list()
EVAL_START, EVAL_END = covered[0], covered[-1]
uncovered = sum(1 for d in sessions if EVAL_START <= d <= EVAL_END and d not in set(covered))
# 显示文字：评估窗口从 `{EVAL_START}` 至 `{EVAL_END}`，共 `{len(temporal):,}` 行
print(f"Evaluation window {EVAL_START} to {EVAL_END}, {len(temporal):,} rows")
# 显示文字：共对 `{len(covered):,}` 个交易日评分；窗口内另有 `{uncovered}` 个交易日不属于任何一折的评分期
print(f"{len(covered):,} sessions scored, {uncovered} inside the window scored by no fold")

# %% [markdown]
# <a id="where-each-model-based-column-starts"></a>
#
# ### 各模型特征列从何时开始有值
#
# 拟合产生的列在用于估计的窗口之后才有值，因此面板最初几年为空可能正常；但若整个评分窗口均无值，则是缺陷。两者在下游很难区分：序列加载器会把空特征变成零，而归一化后的零就代表特征均值。为此，在这里打印评分窗口内的覆盖情况。

# %%
display(
    pl.DataFrame(
        [
            {
                "feature": c,
                "first value": temporal.filter(pl.col(c).is_not_null())[DATE_COL].min(),
                "coverage over the scored window": temporal[c].drop_nulls().len() / temporal.height,
            }
            for c in temporal_cols
        ]
    )
)

# %% [markdown]
# <a id="the-panel"></a>
#
# ### 面板
#
# 按交易日与股票代码，把第 8 章特征和标签连接到该表。两次均为内连接：只有金融特征、模型特征与实际标签都存在的行才参加评估。

# %%
financial_scan = pl.scan_parquet(CASE_DIR / "features" / "financial.parquet")
financial_cols = [c for c in financial_scan.collect_schema().names() if c not in JOIN_COLS]
label_scan = pl.scan_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
label_col = next(c for c in label_scan.collect_schema().names() if c not in JOIN_COLS)

in_window = pl.col(DATE_COL).is_between(EVAL_START, EVAL_END)
eval_panel = (
    financial_scan.filter(in_window)
    .join(temporal.lazy(), on=JOIN_COLS, how="inner")
    .join(label_scan.filter(in_window), on=JOIN_COLS, how="inner")
    .sort(JOIN_COLS)
    .collect()
)
del temporal
gc.collect()

if MAX_SYMBOLS > 0:
    # 使用 `top_entities`，不自行按行数排序。此前行数相同的情况会被任意打破平局，导致缩小规模时此处选的五只股票与各个加载器用 `apply_max_symbols` 选的五只不同。仅被一侧选中的股票，在另一侧会得到空特征。
    keep = top_entities(eval_panel, MAX_SYMBOLS, ENTITY_COL)
    eval_panel = eval_panel.filter(pl.col(ENTITY_COL).is_in(pl.Series(ENTITY_COL, keep).implode()))
    MIN_CROSS_SECTION = min(MIN_CROSS_SECTION, MAX_SYMBOLS)
    # 显示文字：缩小规模运行：`{MAX_SYMBOLS}` 只股票，横截面下限 `{MIN_CROSS_SECTION}`
    print(f"Reduced run: {MAX_SYMBOLS} symbols, cross-section floor {MIN_CROSS_SECTION}")

all_feature_cols = financial_cols + temporal_cols
n_sessions = eval_panel[DATE_COL].n_unique()
# 显示文字：面板：`{len(eval_panel):,}` 行，`{eval_panel[ENTITY_COL].n_unique():,}` 只股票
print(f"Panel: {len(eval_panel):,} rows, {eval_panel[ENTITY_COL].n_unique():,} symbols")
# 显示文字：`{n_sessions:,}` 个交易日，`{len(all_feature_cols)}` 项候选特征
print(f"       {n_sessions:,} sessions, {len(all_feature_cols)} candidate features")

# %% [markdown]
# <a id="the-seal"></a>
#
# ### 留出期隔离检查
#
# 留出期位于历史的较晚部分。在研究流程选定唯一配置之前，任何步骤都不应读取这段数据。如果按伸入留出期的数据给特征排名，筛查就提前消耗了留出集。
#
# 条件检查的是标签的实现终点。即使决策发生在面板最后一个交易日，用于评分的收益也要等完整预测期限过去后才确定，因此必须在边界之前的是后面那个交易日。按面板自身的交易日清单计数，无论遇到周末还是市场假日都能正确检查。

# %%
last_decision = eval_panel[DATE_COL].max()
label_endpoint = sessions[sessions.index(last_decision) + LABEL_HORIZON]
assert label_endpoint < HOLDOUT_START, (
    f"the last decision session {last_decision} is scored by a return resolving "
    f"{label_endpoint}, on or after the holdout opening {HOLDOUT_START}"
)
# 显示文字：最后决策日 `{last_decision}`，相应收益于 `{label_endpoint}` 确定
print(f"Last decision {last_decision}, its return resolves {label_endpoint}")
# 显示文字：留出期始于 `{HOLDOUT_START}`，以下流程不读取该日及以后的交易日
print(f"Holdout opens {HOLDOUT_START}; nothing below reads a session on or after it")

# %% [markdown]
# <a id="what-the-panel-holds"></a>
#
# ### 面板包含什么
#
# 下面的每项统计都在同一天报价的股票横截面上计算，因此它们都取决于当日股票数。该数目并不恒定：股票池经过价格和换手筛选，上市股票数与通过筛选的股票数都会随市场变化。用一千只股票算出的相关系数与用两千五百只算出的精度不同，图中会体现这一点。

# %%
per_session = eval_panel.group_by(DATE_COL).len().sort(DATE_COL)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.fill_between(
    per_session[DATE_COL].to_list(),
    per_session["len"].to_list(),
    color=COLORS["blue"],
    alpha=0.85,
    linewidth=0,
)
ax.axhline(MIN_CROSS_SECTION, color=COLORS["copper"], linewidth=1.0, linestyle="--")
# 显示文字：有报价的股票数
ax.set_ylabel("Names quoted")
ax.set_ylim(0, None)
# 显示文字：评估窗口内的横截面规模增至最初的两倍以上
# 显示文字：每个交易日合格股票数；虚线为采用当日相关系数所要求的最低股票数
add_message_title(
    ax,
    "The cross-section more than doubles over the evaluation window",
    subtitle=(
        "Eligible names per session; dashed line is the floor below which a session's "
        "correlation is not used"
    ),
)
# 显示文字：填充面积图展示评估期各交易日的合格股票数。起初约一千只，期间经历下滑和恢复，到期末超过起初的两倍。靠近底部的水平虚线标明最小横截面要求，没有任何交易日低于它。
show_with_alt(
    fig,
    "Filled area chart of the number of eligible stocks per trading session across the "
    "evaluation window. The count starts near one thousand, dips and recovers over the "
    "period, and ends more than twice as high. A dashed horizontal line near the bottom "
    "marks the minimum cross-section, which no session falls below.",
)

# %% [markdown]
# <a id="the-candidates-by-construction"></a>
#
# ### 按构造方式查看候选特征
#
# 在任何测量前，还应看清候选有哪些。按计算来源分组，基本沿用 `03_financial_features` 的分类，并扩展到模型特征。后者通常以变换方式命名，而非以输入命名。分组有两方面作用：G 节据此解读冗余，也能解释为何候选数量会高估独立思路的数量。同一种收益指标在几个期限上的取值是好几列，却只代表一个构造思路。


# %%
def assign_feature_family(feature_name: str) -> str:
    # 中文说明
    # 返回特征所属的构造方式。
    #
    # 前三条分类规则针对模型特征，否则它们会因输入名称中的子串而被错分。例如 `ffd_log_volume` 是分数阶差分序列，不应归为流动性指标。其余规则沿用 `03_financial_features` 的分类，让特征在两本笔记本中属于同一族。混合与交互特征优先于其组成部分匹配，因此动量排名的组合仍归入组合类。
    """Return the construction a feature comes from.

    The first three rules are for the model-based features, which would otherwise be filed
    by a substring of their input: `ffd_log_volume` is a fractionally differenced series,
    not a liquidity measure. The rest is the classification `03_financial_features` uses, so
    a feature carries the same family in both notebooks. Blends and interactions are matched
    before their ingredients, so a composite of momentum ranks is a composite.
    """
    family_map = [
        (["wass_"], "regime"),
        (["ffd_"], "fractional_difference"),
        (["garch"], "conditional_volatility"),
        (["composite", "quality_", "spread", "_x_liq", "_x_size"], "composite"),
        (["mom_", "ret_", "skip_recent", "cumret"], "momentum"),
        (["rev_", "reversal", "str_"], "reversal"),
        (["vol_", "rv_", "realized", "natr", "range_", "mdd_"], "volatility"),
        (["sharpe_", "risk_adj"], "sharpe"),
        (["rsi", "macd", "adx", "cci", "stoch", "bb_", "aroon"], "technical"),
        (["sma_", "ema_", "kama_", "dist_from_52w", "trend"], "trend"),
        (["liq", "turnover", "volume", "amihud"], "liquidity"),
        (["size", "mktcap"], "size"),
    ]
    for prefixes, family in family_map:
        if any(p in feature_name.lower() for p in prefixes):
            return family
    return "other"


families = {f: assign_feature_family(f) for f in all_feature_cols}
unfamilied = sorted(f for f, fam in families.items() if fam == "other")
assert not unfamilied, f"features matching no family rule: {unfamilied}"

inventory = (
    pl.DataFrame({"feature": all_feature_cols})
    .with_columns(
        pl.col("feature").replace_strict(families).alias("family"),
        pl.col("feature")
        .replace_strict(
            {f: ("model_based" if f in temporal_cols else "financial") for f in families}
        )
        .alias("built_by"),
    )
    .group_by("family", "built_by")
    .len()
    # 数量相同时按族名称打破平局，否则同等规模的两个族在不同运行中可能交换位置，导致已提交的表格无法复现。
    .sort(["len", "family"], descending=[True, False])
)
display(inventory)

# %% [markdown]
# <a id="b-correctness-screens"></a>
#
# ## B. 正确性筛查
#
# 在测量任何关联之前，先分别回答两个问题。
#
# 第一，产物是否完整可靠？检查无限值、大到不可能属于真实价格变化的收益，以及整列为空的特征。这关乎上游笔记本写出了什么，如果没有通过，就应返回上游排查。
#
# 第二，在实际决策时能否信任每个具体特征？这里有两项威胁。**覆盖率**指特征有值的行数占面板行数的比例；如果某特征只覆盖三分之一的面板，它的评分样本就与其他特征不同，而且是由其自身可用性筛出来的。**陈旧率**指特征值与同一股票前一交易日保持完全相同的行占比。很少变化的特征难以给横截面重新排名；当数据源定期发布时，它也可能只是在重复最近一次发布，没有带来新信息。
#
# 同类检查还有两项：特征时间戳是否确实对应信息可用时刻，以及特征掩码是否与标签掩码对齐。两者已在构造特征的 `03_financial_features` 和 `04_model_based_features` 中处理。

# %%
MAX_ABS_RETURN = 1.0
COVERAGE_FLOOR = 0.70
STALENESS_CEILING = 0.50

gate = validate_modeling_inputs(
    features_df=eval_panel,
    label_df=eval_panel,
    feature_cols=all_feature_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col=ENTITY_COL,
    max_abs_return=MAX_ABS_RETURN,
    fail_on_critical=True,
)

# %% [markdown]
# 本检查运行在 A 节形成的面板上，纳入计数的所有交易日均早于留出期。一日总收益超过百分之百虽少见，却可能真实发生，例如小市值股票遇收购意向或公布试验结果。因此这里只报告超过该门槛的行数，不直接判为数据损坏。

# %%
n_rows = len(eval_panel)
n_symbols = eval_panel[ENTITY_COL].n_unique()
coverage = {f: eval_panel[f].drop_nulls().len() / n_rows for f in all_feature_cols}

repeats = eval_panel.select(
    [(pl.col(f) == pl.col(f).shift(1).over(ENTITY_COL)).sum().alias(f) for f in all_feature_cols]
)
staleness = {f: float(repeats[f][0]) / max(n_rows - n_symbols, 1) for f in all_feature_cols}

correctness = {
    f: coverage[f] >= COVERAGE_FLOOR and staleness[f] <= STALENESS_CEILING for f in all_feature_cols
}
evaluable_features = [f for f in all_feature_cols if correctness[f]]
# 显示文字：`{len(all_feature_cols)}` 个特征中有 `{len(evaluable_features)}` 个通过两项筛查
print(f"{len(evaluable_features)} of {len(all_feature_cols)} features clear both screens")

# %%
stopped = [f for f in all_feature_cols if not correctness[f]]
display(
    pl.DataFrame(
        {
            "feature": stopped,
            "coverage": [coverage[f] for f in stopped],
            "staleness": [staleness[f] for f in stopped],
        },
        schema={"feature": pl.String, "coverage": pl.Float64, "staleness": pl.Float64},
    )
)

# %% [markdown]
# <a id="features-with-no-cross-sectional-variation"></a>
#
# ### 没有横截面变异的特征
#
# 要计算同一天各股票的秩相关，特征值必须在股票间有差异。部分模型特征描述的是整体市场，如根据整个横截面计算的状态距离、市场层面的条件波动率。同一交易日的所有股票因而具有相同取值，相关系数没有定义。
#
# 这些特征本身仍然有效。它们可以作为条件变量，让模型判断另一特征*何时*有效。但它们不能用横截面相关系数评分，因此单独列出，并在登记表中记录原因。

# %%
cs_std = eval_panel.group_by(DATE_COL).agg([pl.col(f).std().alias(f) for f in evaluable_features])
date_level_features = {
    f for f in evaluable_features if (cs_std[f].drop_nulls().mean() or 0.0) < 1e-10
}
cs_features = [f for f in evaluable_features if f not in date_level_features]
# 显示文字：市场层面特征（无横截面变异）：`{sorted(date_level_features)}`
print(f"Market-level (no cross-sectional variation): {sorted(date_level_features)}")
# 显示文字：`{len(cs_features)}` 个特征进入相关系数计算
print(f"{len(cs_features)} features go forward to the correlation")

# %% [markdown]
# <a id="c-univariate-association"></a>
#
# ## C. 单变量关联
#
# **信息系数**是同一个交易日有报价的股票横截面上，特征值与随后的收益之间的秩相关系数。每天计算一次得到一列时间序列，之后取平均值。由于计算时固定了交易日，它回答的是“今天哪只股票更好”，这正是每日给横截面排名的策略所问的问题。
#
# 采用秩相关是因为策略只使用排名：买入最靠前的股票，卖空最靠后的股票。重要的是特征把股票排成什么顺序，而不是特征数值的形态。
#
# 这样的平均值通常很小。对任一股票或交易日，关联大部分是噪声，而这里求的是跨股票和交易日的平均。它仍可能有交易价值，是因为覆盖面广：可以同时在许多股票上建立相互独立的押注。理解均值时要考虑这一点，下一节的区间则对其不确定性加以量化。

# %%
label_frame = eval_panel.select([*JOIN_COLS, label_col])
ic_series = {}
for i, feat in enumerate(cs_features, start=1):
    series = (
        cross_sectional_ic_series(
            eval_panel.select([*JOIN_COLS, feat]),
            label_frame,
            pred_col=feat,
            ret_col=label_col,
            date_col=DATE_COL,
            entity_col=ENTITY_COL,
            min_obs=MIN_CROSS_SECTION,
        )
        .drop_nulls("ic")
        .sort(DATE_COL)
    )
    if len(series) >= N_SPLITS:
        ic_series[feat] = series
    if i % 20 == 0:
        # 显示文字：`{i}` / `{len(cs_features)}` 项特征
        print(f"  {i}/{len(cs_features)} features")
# 显示文字：共 `{len(ic_series)}` 个特征的 IC 序列，最长覆盖 `{n_sessions:,}` 个交易日
print(f"IC series for {len(ic_series)} features over up to {n_sessions:,} sessions")

# %% [markdown]
# <a id="the-interval-around-the-average"></a>
#
# ### 平均值的不确定性区间
#
# 相邻的日度相关系数并非独立抽样。由重叠窗口构成的特征变化缓慢，一个特征今天排序良好，明天继续排序良好的可能性会偏高；假定独立所算出的标准误就会偏小。Newey-West 估计会按照序列实际呈现的自相关程度扩大标准误，带宽根据标签期限设定：跨 `h` 个交易日的收益会与之后的 `h - 1` 个观测重叠，所以带宽至少应覆盖这段长度。
#
# 应先把序列排序，再交给估计器。它按给定顺序读入数值；把带宽应用到顺序错乱的记录上没有意义。

# %%
ic_stats = {
    feat: compute_ic_hac_stats(series, ic_col="ic", label_horizon=LABEL_HORIZON)
    for feat, series in ic_series.items()
}
by_abs_ic = sorted(ic_stats, key=lambda f: abs(ic_stats[f]["mean_ic"]), reverse=True)
# 显示文字：Newey-West 带宽：`{ic_stats[by_abs_ic[0]]['effective_lags']}` 个交易日
print(f"Newey-West bandwidth: {ic_stats[by_abs_ic[0]]['effective_lags']} sessions")

# %% [markdown]
# <a id="the-daily-series-kept"></a>
#
# ### 保留日度序列
#
# 登记表保存上面计算的平均值，但要辨别均值来自持续的小优势，还是仅来自一个好年份，就必须查看原始序列。先将序列写出，再重新读入绘制下图；这也是确认文件内容符合预期的低成本检查。

# %%
pl.concat(
    [series.with_columns(pl.lit(feat).alias("feature")) for feat, series in ic_series.items()]
).write_parquet(EVAL_DIR / "ic_timeseries.parquet")
ic_ts = pl.read_parquet(EVAL_DIR / "ic_timeseries.parquet")
print(f"Wrote evaluation/ic_timeseries.parquet: {len(ic_ts):,} rows read back")

# %% [markdown]
# 图中分别追踪四种领先构造方式中最强的一个特征，而非取总体均值最高的四个。后四者在本面板都是同一波动率排名的不同写法，作图会把同一条线重复四次。
#
# 上方面板按一个交易年平滑各序列，与每折长度一致。原始日度相关在一周内就可能横跨其大半取值范围，直接绘线难以阅读。重点看曲线长期位于零的同一侧，还是穿过零线。若平均值只靠一个阶段撑起，就会先见到峰值、之后长时间平坦；反复有效的特征则会在窗口内保持水平。
#
# 下方面板在同一个均值上绘制三种区间。朴素区间假设交易日独立，Newey-West 区间允许序列相关，区块自助法则整段重抽连续交易日，不需假定序列相关的具体形式。三者不一致时，最应怀疑的是朴素区间。

# %%
ROLLING_SESSIONS = 252
leaders: list[str] = []
for feat in by_abs_ic:
    if families[feat] not in {families[f] for f in leaders}:
        leaders.append(feat)
    if len(leaders) == 4:
        break
leader_series = {f: ic_ts.filter(pl.col("feature") == f).sort(DATE_COL) for f in leaders}
uncertainty = {
    f: compute_ic_uncertainty(s, horizon=LABEL_HORIZON, ic_col="ic", seed=SEED)
    for f, s in leader_series.items()
}
# 显示文字：各构造类别的领先特征：
print("Leading feature of each construction: " + ", ".join(leaders))

# %%
fig, (ax_series, ax_ci) = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], layout="constrained")
for feat, color in zip(leaders, ("blue", "copper", "amber", "neutral"), strict=False):
    s = leader_series[feat]
    ax_series.plot(
        s[DATE_COL].to_list(),
        s["ic"].rolling_mean(ROLLING_SESSIONS).to_list(),
        color=COLORS[color],
        linewidth=1.3,
        label=feat,
    )
zero_line(ax_series)
# 显示文字：秩相关系数
ax_series.set_ylabel("Rank correlation")
ax_series.margins(y=0.30)
ax_series.legend(fontsize=8, frameon=False, ncol=len(leaders), loc="lower center")

for row, feat in enumerate(leaders):
    u = uncertainty[feat]
    for offset, lo, hi, color in (
        (0.24, u["ci_naive_lower"], u["ci_naive_upper"], "recede"),
        (0.0, u["ci_hac_lower"], u["ci_hac_upper"], "blue"),
        (-0.24, u["ci_boot_lower"], u["ci_boot_upper"], "copper"),
    ):
        ax_ci.plot([lo, hi], [row + offset] * 2, color=COLORS[color], linewidth=3)
    ax_ci.plot(u["mean_ic"], row, marker="o", markersize=5, color=COLORS["blue"], zorder=3)
zero_line(ax_ci, axis="x")
ax_ci.set_yticks(range(len(leaders)), leaders, fontsize=8)
ax_ci.invert_yaxis()
# 显示文字：平均秩相关系数及其朴素、Newey-West 与自助法区间
ax_ci.set_xlabel("Mean rank correlation, with naive, Newey-West and bootstrap intervals")

# 显示文字：单日预测优势表现为缓慢漂移，而非单次事件
# 显示文字：与下一交易日收益的秩相关，`{ROLLING_SESSIONS}` 个交易日均值
add_message_title(
    ax_series,
    "A one-session edge is a slow drift, not an episode",
    subtitle=f"Rank correlation with the next session's return, {ROLLING_SESSIONS}-session mean",
)
# 显示文字：三种区间均未跨零，对均值位置的判断也一致
# 显示文字：同一平均值的朴素、Newey-West 和区块自助法区间
add_message_title(
    ax_ci,
    "All three intervals stay clear of zero, and agree on where it is",
    subtitle="Naive, Newey-West and block-bootstrap intervals on the same average",
)
# 显示文字：上下两幅图。上图绘制四类构造中领先特征的日度秩相关，经一年平滑后与零线比较。曲线在窄带中缓慢变动，只偶尔穿过零线。下图对相同四个特征用点表示平均相关系数，并横向绘制朴素、Newey-West 和区块自助法三种区间，其宽度相近，对于每个特征都在零的同一侧。
show_with_alt(
    fig,
    "Two stacked panels. The upper panel plots year-smoothed daily rank correlations for "
    "the leading feature of each of four constructions, with a zero reference line; the "
    "curves drift within a narrow band and cross zero only occasionally. The lower panel "
    "shows, for the same four features, the average correlation as a point with three "
    "horizontal intervals around it - naive, Newey-West and block bootstrap - all of "
    "similar width and all on the same side of zero.",
)

# %% [markdown]
# <a id="d-fold-stability"></a>
#
# ## D. 跨折稳定性
#
# 十六年的同一平均值，既可能来自贯穿全期的关联，也可能只在三年中有效。这两种情况应当采取不同处理。逐折分别评分可以区分它们。
#
# 汇总包括各折中位数、四分位数之间的跨度、最高和最低折，以及每折与特征自身方向一致的频率。最后一项必须以特征本身的符号为基准：稳定地反向排列股票，与稳定地正向排列同样有用，因为策略可以倒过来排序。若只统计正值折数，就会把完全稳定的反向预测指标评为零。同理，值得关注的是与特征原有方向最背离的折；对负向特征而言，那是取值最高的一折。
#
# 只有特征在某一折确有足够覆盖时，该折才能参与这项统计，覆盖率须达到 B 节对整个面板所用的同一门槛。一个只在某折十分之一期内存在的特征也能算出折均值，但若让它与完整覆盖的折拥有相同投票权，稳定性得分就会部分变成覆盖得分。
#
# H 节对方向一致性的门槛是每五折中有三折同向，取自第 7 章的分类处置表。它足够严格，可以挡住在半数时期反向的特征；又没有严到让一个表现不佳的市场状态否决在其他时期持续有效的特征。

# %%
SIGN_CONSISTENCY_FLOOR = 0.60
sessions_per_fold = {
    fold: eval_panel.filter(pl.col(DATE_COL).is_between(start, end))[DATE_COL].n_unique()
    for fold, (start, end) in val_windows.items()
}

fold_stats = {}
for feat, series in ic_series.items():
    fold_ics = []
    for fold, (start, end) in val_windows.items():
        window = series.filter(pl.col(DATE_COL).is_between(start, end))
        if window.height >= max(1, COVERAGE_FLOOR * sessions_per_fold[fold]):
            fold_ics.append(float(window["ic"].mean()))
    if not fold_ics:
        continue
    median_ic = float(np.median(fold_ics))
    direction = 1.0 if median_ic >= 0 else -1.0
    # 最差折、最佳折和符号一致性均相对于特征本身的方向来判断。
    fold_stats[feat] = {
        "n_folds": len(fold_ics),
        "fold_ics": fold_ics,
        "median_fold_ic": median_ic,
        "fold_iqr": float(np.subtract(*np.percentile(fold_ics, [75, 25]))),
        "worst_fold_ic": min(fold_ics, key=lambda ic: ic * direction),
        "best_fold_ic": max(fold_ics, key=lambda ic: ic * direction),
        "sign_consistency": sum(1 for ic in fold_ics if ic * direction > 0) / len(fold_ics),
    }
n_stable = sum(1 for s in fold_stats.values() if s["sign_consistency"] >= SIGN_CONSISTENCY_FLOOR)
# 显示文字：对 `{len(fold_stats)}` 个特征逐折评分；其中 `{n_stable}` 个保持了自身方向，
print(f"{len(fold_stats)} features scored fold by fold; {n_stable} hold their own direction")
# 显示文字：同向折占其受评折的比例至少为 `{SIGN_CONSISTENCY_FLOOR:.0%}`
print(f"in at least {SIGN_CONSISTENCY_FLOOR:.0%} of the folds they were scored on")

# %% [markdown]
# 对于折中位数幅度最大的特征，图中每行表示一个特征，每个点表示一折。横向跨度小，说明各期表现相似；某一点远离其余点，则说明均值可能主要由单折拉动。短线标记中位数，空心圆标出与特征自身方向最背离的一折；对负向特征而言，它是取值最高的一折。

# %%
ranked = sorted(fold_stats, key=lambda f: abs(fold_stats[f]["median_fold_ic"]), reverse=True)[:18]
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
for row, feat in enumerate(ranked):
    s = fold_stats[feat]
    ax.scatter(
        s["fold_ics"], [row] * s["n_folds"], s=14, color=COLORS["recede"], zorder=2, linewidths=0
    )
    ax.plot([s["median_fold_ic"]] * 2, [row - 0.3, row + 0.3], color=COLORS["blue"], linewidth=2)
    ax.scatter(
        s["worst_fold_ic"],
        row,
        s=34,
        facecolors="none",
        edgecolors=COLORS["copper"],
        linewidths=1.1,
        zorder=3,
    )
zero_line(ax, axis="x")
ax.set_yticks(range(len(ranked)), ranked, fontsize=8)
ax.invert_yaxis()
# 显示文字：每折平均秩相关系数
ax.set_xlabel("Fold mean rank correlation")
# 显示文字：多数特征的关联强度随折改变，部分特征还会改变方向
# 显示文字：每个点代表一个向前滚动折；短线为中位数，圆圈表示与特征方向最不一致的一折
add_message_title(
    ax,
    "Most features change size across folds, and several change direction",
    subtitle="One dot per walk-forward fold; bar is the median, circle the fold most against it",
)
# 显示文字：条带散点图中，每行代表一个特征，每个点表示该特征在一个向前滚动折中的平均秩相关系数。各行按跨折中位数的绝对值排序。竖短线标出每个特征的跨折中位数，空心圆标出与该特征方向最背离的一折。对正向特征，空心圆标记折均值最低的点；对负向特征，则标记折均值最高的点。大多数行中，各点的横向跨度达到该行中位数绝对值的数倍，许多行在零参考线两侧都有点。
show_with_alt(
    fig,
    "Strip plot with one row per feature and one dot per walk-forward fold, showing each "
    "fold's mean rank correlation. Rows are ordered by the absolute median. A vertical bar "
    "marks each feature's median and an open circle marks the fold running furthest against "
    "its direction. Most rows spread "
    "across a range several times the width of their median, and many straddle the zero "
    "reference line.",
)

# %% [markdown]
# <a id="e-shape"></a>
#
# ## E. 收益形态
#
# 秩相关能说明排序包含信息，却不能说明收益沿排名如何分布。做多排名最高的五分之一、做空排名最低的五分之一，要求收益的两端也落在排名的两端。如果某个特征的中间五分位组收益最高，这个特征确实含有信息，但这套策略赚不到中间组收益最高所体现的回报。
#
# 五分位组在**每个交易日内部**按当天有报价的股票划分，理由与按横截面计算相关系数相同。决定一只股票落入哪一组的分界，由当天与它一起参与排名的股票确定。因此，位于最高五分位组只表示“今天排得靠前”。
#
# 各组内取平均时，先从每只股票的收益率中减去该交易日的截面平均收益率。每个特征的每个五分位组都包含市场漂移带来的收益。若直接绘制原始收益率，图上五根柱子几乎一样高，反而掩盖了多空组合实际赚取的组间收益差。
#
# 平均分两次计算，先对一个交易日内同一五分位组的股票取平均，再对各交易日取平均。无论当天有多少只股票有报价，每个交易日都只计一次。这正好对应策略的收益，因为它每个交易日都调仓，各组内等权持有股票。这样得到的收益形态也可与前面的相关系数相比较，后者同样是逐日计算、再跨日平均。
#
# 单调性得分是五分位组编号与各组平均收益率之间的秩相关系数。若平均收益率逐组上升，得分为 1；若逐组下降，得分为 −1；若收益形态在中间转向，得分接近零。
#
# 单调性得分与同一特征的信息系数可能异号，这正是本节考察收益形态的原因。信息系数按收益排名计算，反映一只股票有多常跑赢当日横截面中的其他股票。五分位收益形态直接按收益率计算，因此还取决于输赢的幅度。一个特征选出的股票可能输的时候略多，但赢时的收益幅度大得多，于是秩相关为负，五分位组的平均收益率却随组别上升。按该特征排序的多空组合实际赚取的是收益形态所显示的两端组间收益差。

# %%
N_QUANTILES = 5
profiles = {}
for feat in by_abs_ic:
    profile = quantile_profile(
        eval_panel,
        feat,
        label_col,
        date_col=DATE_COL,
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_CROSS_SECTION,
        demean_within_date=True,
    )
    if profile is None:
        continue
    profiles[feat] = {
        "means": profile.means,
        "spread": profile.spread,
        "monotonicity": profile.monotonicity,
    }
monotonicity_scores = {f: p["monotonicity"] for f, p in profiles.items()}
disagree = [
    f
    for f in profiles
    if np.sign(profiles[f]["monotonicity"]) != np.sign(ic_stats[f]["mean_ic"])
    and profiles[f]["monotonicity"] != 0
]
# 显示文字：共 `{len(profiles)}` 个特征的五分位收益形态；各交易日单独分组
print(f"Quintile profile for {len(profiles)} features, assigned within each session")
# 显示文字：其中 `{len(disagree)}` 个特征的斜率与自身相关系数异号，排在最前的是
print(f"{len(disagree)} of them slope against the sign of their own correlation, led by")
print(", ".join(disagree[:4]))

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_2x2"], sharex=True, sharey=True)
for ax, feat in zip(axes.ravel(), leaders, strict=False):
    means = profiles[feat]["means"]
    ax.bar(
        range(1, len(means) + 1),
        [m * 1e4 for m in means],
        color=[COLORS["copper"] if m < 0 else COLORS["blue"] for m in means],
        width=0.7,
    )
    zero_line(ax)
    ax.annotate(
        feat,
        xy=(0.03, 0.88),
        xycoords="axes fraction",
        fontsize=8,
        color=COLORS["neutral"],
    )
    ax.set_xticks(range(1, len(means) + 1))
for ax in axes[-1]:
    # 显示文字：特征五分位组，由低到高
    ax.set_xlabel("Feature quintile, lowest to highest")
for ax in axes[:, 0]:
    # 显示文字：超额收益（基点）
    ax.set_ylabel("Excess return (bp)")
# 显示文字：排名关联最强的特征，平均收益却向相反方向变动
# 显示文字：按当日特征划分五分位组，比较各组的下一交易日收益相对于当日全部参评股票下一交易日平均收益的差额
add_message_title(
    axes[0, 0],
    "The strongest ranking feature moves the mean return the other way",
    subtitle="Next-session return against the session average, by within-session quintile",
)
# 显示文字：四幅柱状小图，每幅对应一个特征，显示五个组的下一交易日平均收益相对该日横截面均值的差异，单位为基点。各交易日内部划分五分位，柱体按相对于零线的正负着色。其中三幅图稳定地跨越几个基点；秩相关绝对值最大的特征所对应的面板则更为平坦，而且尽管其相关为负，收益形态却向上。
show_with_alt(
    fig,
    "Four small bar charts, one per feature, each showing the average next-session return "
    "relative to the session's own average, in basis points, for stocks in each of five "
    "quintiles of that feature. Quintiles are assigned within each session and bars are "
    "coloured by sign against a zero reference line. Three panels slope steadily across a "
    "few basis points; the panel for the feature with the largest rank correlation is much "
    "flatter and rises where that correlation is negative.",
)

# %% [markdown]
# <a id="f-search-accounting-and-multiple-testing"></a>
#
# ## F. 搜索次数核算与多重检验
#
# 上述每项关联都是搜索过后找到的。特征足够多时，有些仅凭偶然就会与标签相关；逐个查看 p 值没有考虑也曾尝试的其他特征。因此宣布任何特征显著前，必须先声明尝试数量。应计入所有能够算出相关系数的特征，而不只是筛选后留下的特征。
#
# 此处搜索的范围较窄，需要说清楚：一个标签、一个期限、一种相关系数算法，没有扫描阈值或窗口。唯一的多重性来自同时尝试多个特征。
#
# Benjamini–Hochberg 方法控制**错误发现率**，即被宣称为显著的特征中实际非显著者的预期比例。它不同于控制“出现任意一个假阳性”的概率，且是有意采用的较弱保证：在这个阶段，错过真实有效特征的代价，高于多放一个候选进入还会再筛选它的模型。

# %%
FDR_ALPHA = 0.05
searched = list(ic_stats)
p_values = [ic_stats[f]["p_value"] for f in searched]
fdr = benjamini_hochberg_fdr(p_values, alpha=FDR_ALPHA, return_details=True)
fdr_significant = {f for f, r in zip(searched, fdr["rejected"], strict=True) if r}
fdr_by_feature = dict(zip(searched, (float(p) for p in fdr["adjusted_p_values"]), strict=True))

eval_summary = pl.DataFrame(
    {
        "feature": searched,
        "source": ["model_based" if f in temporal_cols else "financial" for f in searched],
        "ic_mean": [ic_stats[f]["mean_ic"] for f in searched],
        "hac_se": [ic_stats[f]["hac_se"] for f in searched],
        "hac_t": [ic_stats[f]["t_stat"] for f in searched],
        "hac_p": p_values,
        "fdr_p": list(fdr["adjusted_p_values"]),
        "fdr_sig": list(fdr["rejected"]),
        "naive_t": [ic_stats[f]["naive_t_stat"] for f in searched],
    }
).sort(pl.col("ic_mean").abs(), descending=True)

n_naive = sum(1 for p in p_values if p < FDR_ALPHA)
# 显示文字：搜索集合：`{len(searched)}` 个特征，一个标签，一个期限
print(f"Searched set: {len(searched)} features, one label, one horizon")
# 显示文字：逐项单独检验时显著：`{n_naive}`
print(f"  significant one at a time: {n_naive}")
# 显示文字：错误发现率校正后仍显著：`{int(fdr['n_rejected'])}`
print(f"  significant after the false-discovery correction: {int(fdr['n_rejected'])}")

# %% [markdown]
# 上图按关联幅度给特征排序，并用阴影标出经校正仍被判为发现的特征。因名称较长，采用水平条形图，并按绝对值排序：负相关和正相关一样可用，因为策略可以沿任一方向排序。
#
# 下图为 C 节提供诊断，比较每个特征考虑序列相关前后的 t 统计量。落在对角线上的点表示该特征的日度相关系数近乎独立，所以增大带宽几乎没有代价。若点被拉向横轴，则表示表面显著性源于持续性，并非来自更多独立证据。

# %%
SHOWN_FEATURES = 20
top = eval_summary.head(SHOWN_FEATURES)
fig, (ax_bar, ax_t) = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["dual_v"],
    gridspec_kw={"height_ratios": [2, 1]},
    layout="constrained",
)
ax_bar.barh(
    range(len(top)),
    top["ic_mean"].to_list(),
    color=[COLORS["blue"] if s else COLORS["recede"] for s in top["fdr_sig"].to_list()],
    height=0.75,
)
ax_bar.set_yticks(range(len(top)), top["feature"].to_list(), fontsize=7)
ax_bar.invert_yaxis()
zero_line(ax_bar, axis="x")
# 显示文字：平均秩相关系数
ax_bar.set_xlabel("Mean rank correlation")

ax_t.scatter(
    eval_summary["naive_t"].to_list(),
    eval_summary["hac_t"].to_list(),
    s=18,
    color=[COLORS["blue"] if s else COLORS["recede"] for s in eval_summary["fdr_sig"].to_list()],
    linewidths=0,
)
limit = 1.1 * max(
    eval_summary["naive_t"].abs().max() or 1.0, eval_summary["hac_t"].abs().max() or 1.0
)
ax_t.plot([-limit, limit], [-limit, limit], color=COLORS["neutral"], linewidth=0.8, linestyle="--")
# 显示文字：假定交易日独立的 t 统计量
ax_t.set_xlabel("t-statistic assuming independent sessions")
# 显示文字：允许存在序列相关
ax_t.set_ylabel("Allowing for\nserial correlation")

# 显示文字：关联幅度最大的特征全部通过校正
# 显示文字：与下一交易日收益的平均秩相关，按关联幅度从大到小排列
add_message_title(
    ax_bar,
    "The largest associations all survive the correction",
    subtitle="Mean rank correlation with the next session's return, largest first",
)
# 显示文字：单交易日标签几乎没有留下可由更宽带宽消除的额外影响
# 显示文字：每个点代表一个特征，虚线表示两种计算一致的位置
add_message_title(
    ax_t,
    "A one-session label leaves almost nothing for the wider bandwidth to remove",
    subtitle="Each point one feature; the dashed line is where the two agree",
)
# 显示文字：上下两幅图。上图为水平条形图，列出平均秩相关幅度最大的二十个正向或负向特征，以阴影表示通过错误发现率校正；图中所有条形都有阴影。下图的每个点按交易日独立假设计算的 t 统计量与允许序列相关时的 t 统计量定位，图中有对角虚线，点落在对角线上。
show_with_alt(
    fig,
    "Two stacked panels. The upper panel is a horizontal bar chart of the twenty "
    "features with the largest average rank correlation, positive and negative, shaded "
    "where the feature survives the false-discovery correction; every bar shown is shaded. "
    "The lower panel is a scatter of each feature's t-statistic computed assuming "
    "independent sessions against the same statistic allowing for serial correlation, with "
    "a dashed diagonal; the points sit on the diagonal.",
)

# %%
print(f"Candidates                        {len(all_feature_cols)}")
# 显示文字：通过覆盖率与陈旧率筛查　`{len(evaluable_features)}`
print(f"Clear coverage and staleness      {len(evaluable_features)}")
# 显示文字：其中仅在市场层面变化　`{len(date_level_features)}`
print(f"  of those, market-level only     {len(date_level_features)}")
# 显示文字：具有横截面 IC　`{len(ic_stats)}`
print(f"Have a cross-sectional IC         {len(ic_stats)}")
# 显示文字：逐项检验时显著　`{n_naive}`
print(f"Significant one at a time         {n_naive}")
# 显示文字：校正后显著　`{int(fdr['n_rejected'])}`
print(f"Significant after the correction  {int(fdr['n_rejected'])}")
# 显示文字：最大关联　`{eval_summary['feature'][0]}`，取值 `{eval_summary['ic_mean'][0]:+.4f}`
print(
    f"Largest association               {eval_summary['feature'][0]} "
    f"at {eval_summary['ic_mean'][0]:+.4f}"
)
# 显示文字：横截面规模　`{per_session['len'].min():,}` 至 `{per_session['len'].max():,}` 只股票
print(
    f"Cross-section                     {per_session['len'].min():,} to "
    f"{per_session['len'].max():,} names"
)

# %% [markdown] tags=["results"]
# 71 个候选特征中，70 个通过覆盖率和陈旧率筛查。其中五个只随时间变化，无法计算横截面相关，剩余 65 个参加检验。逐项检验时有 48 个显著；对同一组 65 次检验控制错误发现率后，留下 46 个。面板中关联幅度最大的是 vol_zscore，相关系数为 −0.0173，计算时各期横截面涵盖 1,024 至 2,692 只股票。

# %% [markdown]
# <a id="g-redundancy-and-families"></a>
#
# ## G. 冗余与特征族
#
# 候选名单很长，并不意味着独立证据同样多。基于相同价格的二十一个交易日收益与四十二个交易日收益会联动；某个特征与其横截面排名在排序上更是完全一致。把每项都算成独立发现，会高估面板所包含的信息，也会加重 F 节多重检验校正的负担，因为交给它的检验次数是按这些列分别计数的。
#
# 值得先衡量最极端的情形，因为秩相关本身看不出差别。两个特征若在每个交易日以相同顺序排列股票，例如收益与其排名，或波动率与其 z 分数，那么它们的信息系数不只是接近，而是精确到最后一位都一样。

# %%
identical = (
    pl.DataFrame({"feature": list(ic_stats), "ic_mean": [s["mean_ic"] for s in ic_stats.values()]})
    .group_by("ic_mean")
    .agg(pl.col("feature").sort())
    .filter(pl.col("feature").list.len() > 1)
    .sort("ic_mean")
)
# 显示文字：有 `{len(identical)}` 组特征的平均相关系数完全相同：
print(f"{len(identical)} groups of features share a mean correlation exactly:")
for row in identical.iter_rows(named=True):
    print(f"  {row['ic_mean']:+.6f}  {' = '.join(row['feature'])}")

# %% [markdown]
# 一般情形则要实际测量。下面的**相关性聚类**按特征联动程度分组，每组留一个成员代表其余成员：先选折相关系数中位数幅度最大的，若相同，优先各折分歧较小者。两项统计都来自 D 节，选择会写进登记表，读者可查明哪个成员保留、哪个被其替代。成为代表本身不等于通过筛选，仍需按 H 节的规则独立评估。
#
# 特征间相关在抽样的交易日上测量。用七百万行和几十万行计算两个特征的秩相关，差异往往只在小数点后第四位；而真正值得处理的是接近完全相关的特征对。

# %%
REDUNDANCY_CUT = 0.70
SAMPLE_TARGET = 200
step = max(1, n_sessions // SAMPLE_TARGET)
sampled = eval_panel[DATE_COL].unique().sort()[::step]
corr = (
    eval_panel.filter(pl.col(DATE_COL).is_in(sampled.implode()))
    .select(evaluable_features)
    .to_pandas()
    .corr(method="spearman")
)
pairs = [
    (a, b, float(corr.loc[a, b]))
    for i, a in enumerate(corr.columns)
    for b in corr.columns[i + 1 :]
    if abs(corr.loc[a, b]) > REDUNDANCY_CUT
]
pairs.sort(key=lambda p: -abs(p[2]))
# 显示文字：有 `{len(pairs)}` 对特征的相关强度超过 `{REDUNDANCY_CUT:.2f}`
print(f"{len(pairs)} feature pairs correlate above {REDUNDANCY_CUT:.2f}")
# 显示文字：基于抽样的 `{len(sampled)}` 个交易日测量
print(f"measured on {len(sampled)} sampled sessions")

# %% [markdown]
# 聚类将这些特征对组成群组。两个特征相关系数的绝对值接近一时就算接近，因此采用 `1 - |correlation|` 作为距离。切割聚类树时使用与特征对计数相同的阈值，使群组划分与配对计数回答同一个问题。

# %%
distance = 1.0 - corr.abs().to_numpy()
np.fill_diagonal(distance, 0.0)
labels = hierarchy.fcluster(
    hierarchy.linkage(squareform(distance, checks=False), method="average"),
    t=1.0 - REDUNDANCY_CUT,
    criterion="distance",
)
clusters: dict[int, list[str]] = {}
for feat, cluster_id in zip(corr.columns, labels, strict=True):
    clusters.setdefault(int(cluster_id), []).append(feat)


def fold_standing(feature: str) -> tuple[float, float]:
    # 中文说明
    # 为簇成员排序：优先各折相关系数中位数幅度最大者，其次取最稳定者。
    """Rank a cluster's members: strongest median fold correlation, then steadiest."""
    stats = fold_stats.get(feature)
    if stats is None:
        return (0.0, 0.0)
    return (abs(stats["median_fold_ic"]), -stats["fold_iqr"])


representative_of = {
    member: max(members, key=fold_standing) for members in clusters.values() for member in members
}
redundant = {f for members in clusters.values() for f in members if len(members) > 1}
n_multi = sum(1 for members in clusters.values() if len(members) > 1)
# 显示文字：共 `{len(clusters)}` 个簇，其中 `{n_multi}` 个含多个特征
print(f"{len(clusters)} clusters, {n_multi} of them holding more than one feature")
# 显示文字：有 `{len(redundant)}` 个特征与其他特征同簇；每簇保留一个代表
print(f"{len(redundant)} features share a cluster; one of each is kept to stand for it")

# %% [markdown]
# 图中只画相关性最强的特征对。六十多行、六十多列的完整矩阵会留下大量无用空间，刻度名称也小到看不清；而本节真正关心的是哪些具体特征对重复。每行列出两项特征的名字，并在其后给出所属簇保留的代表。代表常常并非这两者中的任何一个，因为一个簇通常还包含其他成员。

# %%
SHOWN_PAIRS = 20
shown_pairs = pairs[:SHOWN_PAIRS]
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.barh(
    range(len(shown_pairs)),
    [r for _, _, r in shown_pairs],
    color=[COLORS["blue"] if r > 0 else COLORS["copper"] for _, _, r in shown_pairs],
    height=0.75,
)
ax.set_yticks(
    range(len(shown_pairs)),
    [f"{a} + {b}" for a, b, _ in shown_pairs],
    fontsize=7,
)
# 将保留的代表写在每行图形空闲的另一半。若把它也写入二十个纵轴标签，纵轴宽度会被耗尽；在渲染页中，约束布局甚至会报告坐标轴尺寸塌缩为零。
for i, (a, _, r) in enumerate(shown_pairs):
    ax.annotate(
        f"keeps {representative_of[a]}",
        xy=(-0.03 if r > 0 else 0.03, i),
        ha="right" if r > 0 else "left",
        va="center",
        fontsize=6.5,
        color=COLORS["neutral"],
    )
ax.invert_yaxis()
zero_line(ax, axis="x")
# 显示文字：两个特征的秩相关系数
ax.set_xlabel("Rank correlation between the two features")
# 显示文字：冗余是同一信号换了写法，不能视作两个信号相互印证
# 显示文字：相关性最强的特征对及其所属簇保留的代表
add_message_title(
    ax,
    "Redundancy is one signal rewritten, not two signals agreeing",
    subtitle="Strongest correlated feature pairs, with the feature their cluster keeps",
)
# 显示文字：水平条形图显示相关性最强的二十对特征，以相关符号着色。每行列出特征对的两个成员，以及保留为簇代表的特征。几乎所有条形的绝对值都超过十分之九，其中包括收益与其自身排名或风险调整形式的配对，也有不同移动平均线之间的配对。
show_with_alt(
    fig,
    "Horizontal bar chart of the twenty most strongly correlated feature pairs, coloured "
    "by the sign of the correlation. Each row names both members of the pair and the "
    "feature kept to represent their cluster. Almost every bar reaches beyond plus or "
    "minus nine tenths, and the pairs are returns against their own ranks or risk-adjusted "
    "forms, and moving averages against each other.",
)

# %% [markdown]
# <a id="h-triage-and-handoff"></a>
#
# ## H. 分类处置与移交
#
# 给每个特征作出三类决定之一，并在应用前先写明规则。
#
# 候选有两条晋级路径。第一条是 F 节控制多重检验后的统计结果：关联足够大，校正后仍被判为发现。第二条是**探索性**路径，这个名称很重要。对于关联幅度普通但各折方向稳定的特征，也允许晋级，因为跨折稳定性提供了单个 t 统计量不能反映的证据，而且本阶段筛查应向建模环节提供一份候选菜单。经此路径晋级不等于得到确认，登记表会记下触发的路径，方便读者区分。
#
# 探索路径主要是为本案例以外的情况设计：如果横截面较窄，校正可能严格到清空整个菜单。其门槛从面板读出，而不是任意选定，取所有可计算关联的候选特征的关联幅度中位数。因此通过该路径的特征至少有典型候选的关联强度，并在大多数折保持方向。该路径是否实际选中任何特征由数据决定，可以从下方的漏斗图读取。

# %%
evaluated_ics = [abs(s["mean_ic"]) for s in ic_stats.values()]
IC_EXPLORATION_FLOOR = float(np.median(evaluated_ics)) if evaluated_ics else 0.0
# 显示文字：探索性路径：|相关系数| 至少为 `{IC_EXPLORATION_FLOOR:.4f}`
print(f"Exploration route: |correlation| at least {IC_EXPLORATION_FLOOR:.4f}")
# 显示文字：且至少在 `{SIGN_CONSISTENCY_FLOOR:.0%}` 比例的折中方向一致
print(f"and direction held in {SIGN_CONSISTENCY_FLOOR:.0%} of folds")

# %%
triage = {}
for feat in all_feature_cols:
    if not correctness[feat]:
        triage[feat] = ("STOP", "correctness_fail")
    elif feat in date_level_features:
        triage[feat] = ("REVISE", "no_cross_sectional_variation")
    elif feat not in ic_stats:
        triage[feat] = ("REVISE", "insufficient_sessions")
    elif feat in fdr_significant:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif (
        fold_stats.get(feat, {}).get("sign_consistency", 0.0) >= SIGN_CONSISTENCY_FLOOR
        and abs(ic_stats[feat]["mean_ic"]) >= IC_EXPLORATION_FLOOR
    ):
        triage[feat] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feat] = ("REVISE", "not_significant_standalone")

# %% [markdown]
# <a id="the-ledger"></a>
#
# ### 特征登记表
#
# 每个候选各占一行，记录决定和背后的证据：关联及其校正 p 值、各折汇总、已计算时的收益形态得分、两项筛查值、特征族与聚类代表。策略综合笔记本会读取全部九个案例的这份文件，构建跨案例比较，所以这里少一列，下游也会少一列。

# %%
ledger = pl.DataFrame(
    [
        {
            "feature": feat,
            "family": families[feat],
            "source": "model_based" if feat in temporal_cols else "financial",
            "ic_mean": ic_stats.get(feat, {}).get("mean_ic"),
            "hac_t": ic_stats.get(feat, {}).get("t_stat"),
            "hac_p": ic_stats.get(feat, {}).get("p_value"),
            "fdr_p": fdr_by_feature.get(feat),
            "fdr_sig": feat in fdr_significant,
            "sign_consistency": fold_stats.get(feat, {}).get("sign_consistency"),
            "median_fold_ic": fold_stats.get(feat, {}).get("median_fold_ic"),
            "worst_fold_ic": fold_stats.get(feat, {}).get("worst_fold_ic"),
            "best_fold_ic": fold_stats.get(feat, {}).get("best_fold_ic"),
            "monotonicity": monotonicity_scores.get(feat),
            "coverage": coverage[feat],
            "staleness": staleness[feat],
            "cluster_representative": representative_of.get(feat),
            "decision": triage[feat][0],
            "note": triage[feat][1],
        }
        for feat in all_feature_cols
    ]
)
ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")
print(f"Wrote evaluation/triage_ledger.parquet: {len(ledger)} rows")
display(ledger.head(6))

# %% [markdown]
# 漏斗图适合汇总各阶段的数量：构建了多少候选、有多少能够评分、多少通过校正，以及加入探索性路径后最终保留多少。第四根与第五根条形的差额，正是探索性路径在校正结果之外新增的候选数。

# %%
stage_counts = [
    ("Candidates built", len(all_feature_cols)),
    ("Clear the screens", len(evaluable_features)),
    ("Have a correlation", len(ic_stats)),
    ("Confirmed by the correction", len(fdr_significant)),
    ("Carried forward", sum(1 for d, _ in triage.values() if d == "PROCEED")),
]
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.barh(
    range(len(stage_counts)),
    [n for _, n in stage_counts],
    color=[COLORS["recede"]] * (len(stage_counts) - 1) + [COLORS["blue"]],
    height=0.7,
)
for row, (_, n) in enumerate(stage_counts):
    ax.annotate(
        f"{n}", (n, row), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9
    )
ax.set_yticks(range(len(stage_counts)), [name for name, _ in stage_counts], fontsize=9)
ax.invert_yaxis()
# 显示文字：特征数
ax.set_xlabel("Features")
# 显示文字：候选的主要淘汰点是多重检验校正
# 显示文字：每个筛查步骤后仍保留的候选数量
add_message_title(
    ax,
    "The multiplicity correction is where candidates fall, not the screens",
    subtitle="Candidates surviving each step of the screen",
)
# 显示文字：水平条形图展示五个筛查步骤，从已构建候选到最终晋级特征，各条末端标注计数。前三根条形长度近似，数量下降发生在多重检验校正。最后一根与前一根完全等长，因为探索性路径没有在此额外选中特征。
show_with_alt(
    fig,
    "Horizontal bar chart of five steps of the screen, from candidates built down to "
    "features carried forward, with the count annotated at the end of each bar. The first "
    "three bars are nearly the same length; the drop happens at the multiplicity "
    "correction, and the last bar matches it exactly because the exploration route "
    "promotes nothing here.",
)

# %%
promoted = ledger.filter(pl.col("decision") == "PROCEED")
print(ledger.group_by("decision").len().sort("decision"))
print(promoted.group_by("note").len().sort("note"))
# 显示文字：入选特征涵盖 `{len(set(families.values()))}` 个特征族中的 `{promoted['family'].n_unique()}` 个；
print(f"Promoted features span {promoted['family'].n_unique()} of {len(set(families.values()))}")
# 显示文字：筛查后的特征中共有 `{len(pairs)}` 对相关强度超过 `{REDUNDANCY_CUT:.2f}`
print(f"families; {len(pairs)} screened pairs correlate above {REDUNDANCY_CUT:.2f}")

# %% [markdown] tags=["results"]
# 此次筛查有 46 个特征晋级、24 个标记为需修订、1 个因覆盖率与陈旧率筛查而止步。全部 46 个都来自错误发现率校正，探索性路径没有额外选中任何特征；其门槛取可得关联值的候选中位数，在此面板为 0.0066。晋级特征涵盖 11 个特征族中的 9 个；筛查的候选中有 248 对相关强度超过 0.70，可见晋级数量明显多于背后不同思路的数量。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **逐个筛查特征，到此为止。** 本阶段说明哪些候选含有与标签有关的信息，以及证据的可靠程度；它不决定应使用哪一组训练。相互重复的两个特征都可能通过，模型仍需在它们之间取舍。
#
# 2. **隔离检查针对标签的终点。** 即使让面板停在留出期边界，最后几次决策的收益仍可能要进入留出期后才能确定。必须按面板实际使用的交易日历计算期限，边界才能在节假日前后同样有效。
#
# 3. **广度提高精度，却不增加关联的大小。** 横截面够宽、历史够长，可以给很小的平均相关系数得到一个很窄的区间。数值本身并不会因此变大；只报告显著性而不报告效应幅度，容易让人混淆二者。
#
# 4. **针对序列相关修正区间，针对搜索范围修正 p 值。** 两种修正处理不同问题：前者因为相邻的每日相关系数不独立，后者因为同时尝试了多个特征。做其中之一不等于做了另一项。单交易日标签的前一种调整可能几乎没有影响，后一种却仍会淘汰候选。
#
# 5. **以特征自身方向衡量各折稳定性。** 只数正值折，会给始终稳定的反向预测指标打零分。依赖这一计数的规则无论如何都无法选中它，哪怕它非常可靠。
#
# 6. **在同一决策时点内分组，并减去该日自身的横截面均值。** 混合不同时期再划分分位组，会让别的时期的分布决定本期的分界。使用原始收益会让所有五分位组都含市场漂移，掩盖多空组合实际赚取的组间差异。
#
# 7. **候选的数量不等于独立检验的数量。** 一个特征与其当日横截面排名会产生精确到最后一位都相同的信息系数，但多重检验校正却按两项检验接收它们。理解校正后的 p 值时，还须结合冗余一节所测的重复程度。
#
# **已知局限。** 十六个一年期折足以较细地衡量稳定性，却难以细分市场状态：只在扩张期而不在收缩期有效的特征，看起来可能只是各折分散，无法直接辨出两个状态。冗余聚类基于抽样交易日上特征水平的相关，找到的是构造方式重复，未必等于信息重复。探索性路径的门槛随面板而变，切换股票池后即使运行同一本笔记本也会选出不同特征。筛查只考察一个标签期限，因此只在更长持有期有关联的特征会完全落在其视野之外。
#
# **下一步**：[`06_linear`](06_linear.ipynb) 在这组特征上拟合首批模型，
# [`20_strategy_synthesis/02_feature_evaluation`](../../20_strategy_synthesis/02_feature_evaluation.ipynb) 则汇总读取九个案例在此生成的登记表。
