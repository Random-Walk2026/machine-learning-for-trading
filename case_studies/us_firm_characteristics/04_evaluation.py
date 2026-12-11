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
# <a id="us-firm-characteristics-feature-evaluation"></a>
#
# # 美国公司特征：特征评估
#
# 上一个笔记本构建的面板提供了五十多项基于会计数据和价格的特征，作为预测下月收益的候选因子。其中多数没有预测力，少数有预测力。把它们放在一起检验，必然会有一部分特征仅凭偶然就显得很有说服力。本笔记本逐项衡量候选特征与标签的关联，记录关联的强度和稳定性，根据搜索过的候选数进行校正，并为每项候选特征写入一项决定。
#
# 本笔记本不对策略作决定。即使一项特征能很好地为公司排序，将它与其他特征组合并计入交易成本后，策略仍可能无法获利。后续的建模和回测笔记本将检验这一点。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 衡量单项特征按下月收益为公司排序的能力。对同一个月交易的公司分别按特征值和下月收益排名，计算两组排名的相关系数，再对样本各月的相关系数取平均。
# - 先扩大该均值的误差范围，以考虑各月之间的依赖关系，再根据同时检验的特征数进一步扩大误差范围，并说明每次校正分别防范什么问题。
# - 在各训练与验证时期分别考察同一关联，区分在整个样本期持续有效的特征和仅在其中一段时间有效的特征。
# - 当两项特征提供相同的证据时，根据各自关联的强度和稳定性决定保留哪一项。
# - 将每项特征的决定写入后续笔记本可读取的文件，不在此处对策略作决定。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应内容、前置条件与产物
#
# 第 7 章第 7.3 节介绍如何对照标签评估单项特征，第 7.4 节说明搜索许多特征会如何影响所得 p 值。从一组近乎相同的特征中选取一个代表时，还可参阅第 8.6 节。
#
# 本笔记本读取 `features/financial.parquet`，其中包含 [`03_financial_features`](03_financial_features.ipynb) 写入的 57 项特征；读取 `labels/fwd_ret_1m.parquet`，其中包含 [`02_labels`](02_labels.ipynb) 写入的月收益；还读取 `config/setup.yaml`，其中声明了标签、训练与验证时期，以及留出期的起始日期。
#
# 本笔记本写入 `evaluation/triage_ledger.parquet`，每项特征一行，记录决定及其依据。第 20 章的 `20_strategy_synthesis/02_feature_evaluation` 会读取九个案例各自的这份文件，进行跨案例比较。本笔记本还写入 `evaluation/ic_timeseries.parquet`，保存下文各项汇总所依据的逐月相关系数序列，供以后读取，无需重新计算。两个输出文件旁各有一份小型 JSON 记录，其中包含该文件的内容摘要、行数及其两个来源文件的内容摘要。

# %%
# 中文说明
# 美国公司特征：特征评估。
"""US Firm Characteristics: Feature Evaluation."""

import textwrap
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import (
    compute_ic_hac_stats,
    compute_ic_uncertainty,
    cross_sectional_ic_series,
)
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from case_studies.utils.artifact_digest import read_digest, value_digest, write_artifact
from case_studies.utils.feature_engineering import assign_families, families_from_config
from utils.artifact_specs import load_setup_config, resolve_label_buffer, resolve_label_horizon
from utils.cv_splits import generate_cv_splits, load_evaluation_config
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import display_path, get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
MAX_SYMBOLS = 0  # 0 表示使用整个股票池；正数表示保留相应数量的公司

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 下文由九项设置决定，它们都是研究者针对自己的数据要作的判断。这里集中绑定并打印每项的含义，避免在后文重复键入同一阈值。
#
# 标签、向前滚动窗口与留出期起点由 `config/setup.yaml` 指定，该文件也供建模笔记本读取，因此这里评分的时期与后续训练和验证的时期一致。

# %%
CASE_STUDY_ID = "us_firm_characteristics"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

DATE_COL = "timestamp"
ENTITY_COL = "symbol"
JOIN_COLS = [DATE_COL, ENTITY_COL]
FEATURES_PATH = CASE_DIR / "features" / "financial.parquet"

SETUP = load_setup_config(CASE_STUDY_ID)
EVAL_CONFIG = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = date.fromisoformat(str(EVAL_CONFIG["holdout_start"])[:10])
N_SPLITS = int(EVAL_CONFIG["n_splits"])

MIN_COVERAGE = 0.70  # 若某特征在超过 30% 的公司–月份中缺失，则不予评分
MIN_CROSS_SECTION = 30  # 每月至少需有多少家公司同时具备两个值，否则跳过该月
MIN_IC_MONTHS = 20  # 特征至少需要多少个月的观测，才报告平均值
MIN_FOLD_MONTHS = 5  # 每个时期至少需要多少个月，否则该时期不报告平均值
FDR_ALPHA = 0.05  # 按显著性保留的特征中允许的假发现比例
IC_THRESHOLD = 0.01  # 第二条晋级途径要求的关联强度
MIN_SIGN_CONSISTENCY = 0.60  # 该途径同时要求有多大比例的时期方向相符
REDUNDANCY_CUT = 0.70  # 两项特征的相关性超过此值时，视为提供同一份证据
N_QUANTILES = 5  # 按月对公司分几组，以诊断关联形状

# %% [markdown]
# 声明的标签是单月收益，相邻两个观测的收益窗口互不重叠。下面 Newey–West 校正接收这一跨度，让程序依据 `setup.yaml` 确定所需宽度。`labels.horizons` 衡量的是不同概念：结果在自身时间戳之后多久才揭晓；本面板上该值是零。

# %%
LABEL_NAME = SETUP["labels"]["primary"]
LABEL_PATH = CASE_DIR / "labels" / f"{LABEL_NAME}.parquet"
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, LABEL_NAME, SETUP)
OUTCOME_HORIZON = resolve_label_horizon(CASE_STUDY_ID, LABEL_NAME, SETUP)
LABEL_SPAN_MONTHS = int(str(LABEL_BUFFER).rstrip("Mm"))

# %%
print(
    "Settings\n"
    f"  label                 {LABEL_NAME}, the return over one month\n"
    f"  development period    every month-end before {HOLDOUT_START}\n"
    f"  held-back period      {HOLDOUT_START} to {EVAL_CONFIG['holdout_end']}, unread here\n"
    f"  periods scored        {N_SPLITS} walk-forward training-and-validation splits\n"
    f"  coverage floor        {MIN_COVERAGE:.0%} of firm-months carrying a value\n"
    f"  cross-section floor   {MIN_CROSS_SECTION} firms in a month, or the month is skipped\n"
    f"  months floor          {MIN_IC_MONTHS} scored months, or the characteristic is not\n"
    f"  false-discovery rate  {FDR_ALPHA:.0%} of the promotions made on significance\n"
    f"  association floor     {IC_THRESHOLD} for the second promotion route\n"
    f"  agreement floor       {MIN_SIGN_CONSISTENCY:.0%} of periods, for that same route\n"
    f"  redundancy cut        correlation of {REDUNDANCY_CUT} between two characteristics\n"
    f"  quantile groups       {N_QUANTILES} per month"
)

# %% [markdown]
# <a id="a-panel-and-the-holdout-seal-which-rows-may-be-looked-at"></a>
#
# ## A. 面板与留出期封存：哪些行可以查看
#
# 特征和标签分别存放在两个文件中，每个文件里每个公司–月份各占一行。两个文件按公司和月末日期连接，要求两侧的每一行都恰好匹配一次。只要任一侧的某个公司–月份出现两次，连接就会复制面板中的行，使随后据此计算的各项计数和相关系数都被高估。〔译注：重复匹配会增加行数，并使重复观测获得更大的权重，但相关系数并不一定升高。〕
#
# 每个文件旁都保存着该文件的内容摘要。本笔记本根据刚读入的文件重新计算并核对摘要，由此确认读到的是前面阶段写入的面板版本，而非残留的旧副本。

# %%
features = pl.read_parquet(FEATURES_PATH)
label_df = pl.read_parquet(LABEL_PATH)

features_record = read_digest(FEATURES_PATH)
label_record = read_digest(LABEL_PATH)
assert value_digest(features) == features_record["digest"], "financial.parquet moved"
assert value_digest(label_df) == label_record["digest"], f"{LABEL_NAME}.parquet moved"

CANDIDATES = [c for c in features.columns if c not in JOIN_COLS]
full_panel = features.join(label_df, on=JOIN_COLS, how="inner", validate="1:1")
assert len(full_panel) == len(features) == len(label_df)

# %% [markdown]
# <a id="the-held-back-period"></a>
#
# ### 留出期
#
# 留出期是样本末尾的一段时间，研究过程中的任何环节都不得查看这段数据，以便最后在未参与任何选择的数据上进行一次测量。下文的所有计数、相关系数和决定都仅使用留出期之前的月份，并通过程序断言验证这一点。
#
# 必须早于留出期边界的是标签成为*已知*的日期。作决策的日期通常与它不同，原文称这里两者是同一天。本版数据将一个月末观测到的特征与随后一个月实现的收益配对，并用实现收益的月份标记该行。[`02_labels`](02_labels.ipynb) 根据数据验证了这一配对关系。因此，标为 2015 年 12 月的行报告的是已在 2015 年 12 月实现的收益；删去日期在边界当日及之后的所有行，即可封存留出期。〔译注：按这里说明的配对方式，与标签实现月份一致的是行日期。若依据上月末的特征作决策，决策时点仍早于该收益实现的时点。〕

# %%
eval_panel = full_panel.filter(pl.col(DATE_COL) < HOLDOUT_START)
assert eval_panel[DATE_COL].max() < HOLDOUT_START

if MAX_SYMBOLS > 0:
    # `top_entities` 统一规定如何沿实体维度缩减面板。复用此函数的关键是其第二排序键：月度公司面板里行数很容易相同，若依赖数据框原顺序打破并列，后续模型笔记本缩减同一面板时可能选到不同股票。
    kept = top_entities(eval_panel, MAX_SYMBOLS, ENTITY_COL)
    eval_panel = eval_panel.filter(pl.col(ENTITY_COL).is_in(pl.Series(ENTITY_COL, kept).implode()))
    MIN_CROSS_SECTION = min(MIN_CROSS_SECTION, MAX_SYMBOLS)

n_rows = len(eval_panel)
n_months = eval_panel[DATE_COL].n_unique()
n_firms = eval_panel[ENTITY_COL].n_unique()

# %% [markdown]
# <a id="the-periods-each-characteristic-is-scored-over"></a>
#
# ### 为每项特征评分的时期
#
# D 节将在向前滚动方案的各验证窗口中分别报告关联，因此须与后续模型使用相同窗口。这里直接用 `utils/modeling.py` 为后续模型调用的同一生成方法，根据 `config/setup.yaml` 与标签文件自身的日期范围生成，避免窗口因其他笔记本的执行先后而变化。
#
# 向前滚动方案从留出期边界向历史回推，形成彼此重叠的训练窗口，各自后接用于评分的验证窗口。训练与验证间留一个月空档，宽度声明为 `labels.buffer`。上节已说明各行收益在自身时间戳已经实现，所以这里没有未完成的训练标签，保留间隔属于审慎选择。生成器的另一参数 `labels.horizons` 在结果晚于时间戳才实现时会缩短最后一个验证窗口；同一原因使该值为零，所以末窗一直延伸到边界。

# %%
splits = generate_cv_splits(
    label_df.select(DATE_COL),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    outcome_horizon=OUTCOME_HORIZON,
    date_col=DATE_COL,
)
FOLDS = [
    {"fold": int(s["fold"]), "val_start": s["val_start"].date(), "val_end": s["val_end"].date()}
    for s in splits
]
assert len(FOLDS) == N_SPLITS
assert max(f["val_end"] for f in FOLDS) < HOLDOUT_START

# 显示文字：开发面板：`{n_rows:,}` 行，`{n_firms:,}` 家公司，`{n_months}` 个月末，范围为 `{eval_panel[DATE_COL].min()}` 至 `{eval_panel[DATE_COL].max()}`。封存：`{len(full_panel) - n_rows:,}` 行，日期为 `{HOLDOUT_START}` 或以后。验证窗口：从 `{min((f['val_start'] for f in FOLDS))}` 至 `{max((f['val_end'] for f in FOLDS))}`，共 `{len(FOLDS)}` 个，与训练隔开 `{LABEL_BUFFER}`。
print(
    f"Development panel: {n_rows:,} rows, {n_firms:,} firms, {n_months} month-ends "
    f"from {eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}\n"
    f"Held back: {len(full_panel) - n_rows:,} rows dated {HOLDOUT_START} or later\n"
    f"Validation windows: {min(f['val_start'] for f in FOLDS)} to "
    f"{max(f['val_end'] for f in FOLDS)}, "
    f"{len(FOLDS)} of them, buffered from training by {LABEL_BUFFER}"
)

# %% [markdown]
# <a id="b-correctness-screens-what-is-in-the-panel-and-what-can-be-trusted"></a>
#
# ## B. 正确性筛查：面板里有什么，哪些数据值得信任
#
# 测量前先问：候选集合到底包含什么，其中哪些成员有足够完整、定义清楚的数据值得测量？
#
# 分组由 `config/setup.yaml::features.families` 声明，也是 `03_financial_features` 构建矩阵所用的同一登记清单，直接读取可避免两份名单日后分歧。发布的特征分六组：价值、质量、投资、动量、风险，以及容纳杠杆、换手和成本结构等指标的其他组。其余组存放先前笔记本构造的列，按使用年度会计数据、月度价格或两者兼用区分。分组有两层意义：组内成员相互相关；成员多的组也有更多机会偶然出现显著结果。

# %%
REGISTER = families_from_config(SETUP)
FAMILIES = assign_families(CANDIDATES, REGISTER, strict=True)
pl.Config.set_tbl_rows(len(REGISTER))  # 下表每组一行，全部显示

# %% [markdown]
# 覆盖率指特征在公司–月份中具有数值的比例。低于下限的特征记录决定但不予测量：在稀疏且分布不均的子样本中计算的相关均值，更可能反映哪些公司披露了该字段。
#
# 本节有意不按数值连续多月相同来筛查陈旧性。因为特征随其底层报表披露频率发布，年度会计比率连续十一个月相同完全合理。第 7.3 节所列的另一检查是时点，该问题已由 [`02_labels`](02_labels.ipynb) 确定每行究竟对应哪个月的收益。

# %%
coverage = {feature: eval_panel[feature].drop_nulls().len() / n_rows for feature in CANDIDATES}
screened = [feature for feature in CANDIDATES if coverage[feature] >= MIN_COVERAGE]

panel_profile = (
    pl.DataFrame(
        {
            "family": [FAMILIES[f] for f in CANDIDATES],
            "feature": CANDIDATES,
            "coverage": [coverage[f] for f in CANDIDATES],
            "released": [not f.startswith(("composite_", "interaction_")) for f in CANDIDATES],
        }
    )
    .group_by("family")
    .agg(
        pl.len().alias("characteristics"),
        pl.col("released").sum().alias("released"),
        pl.col("coverage").min().alias("min_coverage"),
        pl.col("coverage").median().alias("median_coverage"),
    )
    # `group_by` 不保证输出顺序。若只按一个键排序，并列组会随分组结果的偶然顺序变化，导致多次运行表格顺序不同。加上族名可打破剩余并列。
    .sort(["characteristics", "family"], descending=[True, False])
)
panel_profile

# %% [markdown]
# 读表时先将各组最低覆盖率与下限比较：若全组均达标，该组没有成员在测量前被剔除；后续对 p 值施加的搜索校正覆盖整个候选集。再比较原始发布列数与总数，差额为上一本构造的特征数。G 节因此检查综合指标是否提供了组成项之外的新信息。
#
# 面板内公司会进出，逐月有报价的公司数也会随样本变化，下方打印的范围展示了这一点。因此下文先每月计算一个相关系数再求平均，直接合并所有行会让公司较多的月份得到更高权重。

# %%
month_sizes = eval_panel.group_by(DATE_COL).len().sort(DATE_COL)
# 显示文字：每月有报价的公司数：最少 `{month_sizes['len'].min():,}`，最多 `{month_sizes['len'].max():,}`，典型值 `{month_sizes['len'].median():,.0f}`。首月 `{month_sizes[DATE_COL][0]}`：`{month_sizes['len'][0]:,}` 家；末月 `{month_sizes[DATE_COL][-1]}`：`{month_sizes['len'][-1]:,}` 家。达到覆盖率下限的特征为 `{len(screened)}` 项，共 `{len(CANDIDATES)}` 项。
print(
    f"Firms quoting each month: {month_sizes['len'].min():,} at the thinnest, "
    f"{month_sizes['len'].max():,} at the widest, {month_sizes['len'].median():,.0f} typical\n"
    f"  first month {month_sizes[DATE_COL][0]}: {month_sizes['len'][0]:,} firms\n"
    f"  last month  {month_sizes[DATE_COL][-1]}: {month_sizes['len'][-1]:,} firms\n"
    f"Coverage floor cleared by {len(screened)} of {len(CANDIDATES)} characteristics"
)

# %% [markdown]
# 最后在连接后的整张面板上排查模型无法使用的数值，包括无穷大和不可能的月收益。上限高于实际发布数据的最大月收益，因为小公司确实可能一个月涨数倍；检查旨在捕捉单位出错或除以近零分母，不是排除厚尾。

# %%
MAX_ABS_RETURN = 20.0  # 单月收益 2,000%；超过该界限视为数据缺陷

quality_report = validate_modeling_inputs(
    features_df=eval_panel,
    label_df=eval_panel,
    feature_cols=CANDIDATES,
    label_col=LABEL_NAME,
    join_cols=JOIN_COLS,
    asset_col=ENTITY_COL,
    max_abs_return=MAX_ABS_RETURN,
    fail_on_critical=True,
)
assert quality_report["n_critical"] == 0

# %% [markdown]
# <a id="c-univariate-association-does-a-characteristic-carry-information"></a>
#
# ## C. 单变量关联：一项特征是否携带信息
#
# 每月计算一个数：将当月交易的公司按特征和其后实际收益分别排名，再计算两组排名的秩相关。这个数就是**信息系数**，回答排名策略关心的问题：特征排在前面的公司后来表现是否更好，而不关心收益相差多少。使用排名可避免宽横截面中少量巨大月收益凭其幅度主导结果。
#
# 逐月相关系数组成序列，最终报告其样本平均值。若同时有特征和收益的公司数低于门槛，跳过该月，因为少数配对上的相关大多是噪声。若某月各公司特征取值相同、没有横截面变动，则相关无定义，同样跳过。

# %%
label_frame = eval_panel.select([DATE_COL, ENTITY_COL, LABEL_NAME])

ic_series: dict[str, pl.DataFrame] = {}
for feature in screened:
    series = (
        cross_sectional_ic_series(
            eval_panel.select([DATE_COL, ENTITY_COL, feature]),
            label_frame,
            pred_col=feature,
            ret_col=LABEL_NAME,
            date_col=DATE_COL,
            entity_col=ENTITY_COL,
            min_obs=MIN_CROSS_SECTION,
        )
        .filter(pl.col("ic").is_not_null() & pl.col("ic").is_finite())
        .sort(DATE_COL)
    )
    if series.height >= MIN_IC_MONTHS:
        ic_series[feature] = series

# 显示文字：已为 `{len(ic_series)}` 项特征评分，共 `{len(CANDIDATES)}` 项，最长覆盖 `{max((s.height for s in ic_series.values()))}` 个月
print(
    f"Scored {len(ic_series)} of {len(CANDIDATES)} characteristics over "
    f"{max(s.height for s in ic_series.values())} months at most"
)

# %% [markdown]
# 不能用假设各月独立的普通标准误检验均值是否为零，因为让某特征在一个月生效的因素可能在下个月仍存在。**Newey–West** 标准误会依据相邻月共同变动的程度调整误差范围。方法需要设定考虑多少个相邻月，这里传入标签跨度作为带宽下限：跨 h 期的标签使相邻观测重叠 h−1 期，至少要容许如此多的滞后。本标签只跨一个月、没有重叠，下限为零，因此带宽由库根据序列长度的经验规则设定。

# %%
ic_stats = {
    feature: compute_ic_hac_stats(series, ic_col="ic", label_horizon=LABEL_SPAN_MONTHS)
    for feature, series in ic_series.items()
}
HAC_LAGS = next(iter(ic_stats.values()))["effective_lags"]

summary = pl.DataFrame(
    {
        "feature": list(ic_stats),
        "family": [FAMILIES[f] for f in ic_stats],
        "ic_mean": [ic_stats[f]["mean_ic"] for f in ic_stats],
        "hac_se": [ic_stats[f]["hac_se"] for f in ic_stats],
        "hac_t": [ic_stats[f]["t_stat"] for f in ic_stats],
        "hac_p": [ic_stats[f]["p_value"] for f in ic_stats],
        "naive_t": [ic_stats[f]["naive_t_stat"] for f in ic_stats],
        "n_months": [ic_stats[f]["n_periods"] for f in ic_stats],
    }
).sort(pl.col("ic_mean").abs(), descending=True)

# 显示文字：Newey–West 带宽：滞后 `{HAC_LAGS}` 期，由序列长度确定；无重叠的单月标签自身不要求额外滞后。绝对值最大的平均相关为 `{summary['ic_mean'][0]:+.4f}`（`{summary['feature'][0]}`）。
print(
    f"Newey-West bandwidth: {HAC_LAGS} lags, set by the length of the series; "
    "a non-overlapping one-month label requires none\n"
    f"Largest average correlation in absolute value: {summary['ic_mean'][0]:+.4f} "
    f"({summary['feature'][0]})"
)


# %% [markdown]
# <a id="the-series-behind-the-average"></a>
#
# ### 平均值背后的序列
#
# 后续分析都将月度序列压缩成某个汇总数值。只有先看原序列，才能辨别均值是否完全来自某个短时期而其余时间平淡，或关联是否在样本中途反向。因此先绘出序列。
#
# 选择关联最强的三个组，并各绘其最强特征。如果只选总体前三，可能会将近乎同一项风险特征画三次。每个均值旁绘制两个区间：Newey–West 区间用于下文检验；自助法区间重抽一整段段连续月份再求均值，不预设月间相依的公式。二者接近时，说明公式假设对结果影响不大。


# %%
def leading_per_family(ranked: pl.DataFrame, n: int) -> list[str]:
    # 中文说明
    # 在首位成员最强的 n 个组中，各取该组的最强特征。
    """The strongest characteristic in each of the n groups with the strongest leader."""
    leaders = ranked.group_by("family", maintain_order=True).first().head(n)
    return leaders["feature"].to_list()


# %%
SERIES_FEATURES = leading_per_family(summary, 3)
ROLLING_MONTHS = 12

fig, axes = plt.subplots(len(SERIES_FEATURES), 1, figsize=FIGSIZE["grid_3x2"], sharex=True)
for ax, feature in zip(axes, SERIES_FEATURES, strict=True):
    series = ic_series[feature]
    stats = ic_stats[feature]
    bootstrap = compute_ic_uncertainty(series, horizon=LABEL_SPAN_MONTHS, ic_col="ic")
    half_width = 1.96 * stats["hac_se"]
    months = series[DATE_COL].to_list()
    ax.plot(months, series["ic"].to_list(), color=COLORS["recede"], linewidth=0.5)
    # 显示文字：`{ROLLING_MONTHS}` 个月平均值
    ax.plot(
        months,
        series["ic"].rolling_mean(ROLLING_MONTHS, min_samples=ROLLING_MONTHS).to_list(),
        color=COLORS["blue"],
        linewidth=1.2,
        label=f"{ROLLING_MONTHS}-month average",
    )
    ax.axhline(stats["mean_ic"], color=COLORS["amber"], linewidth=1.0, label="average")
    # 显示文字：Newey–West 区间
    ax.axhspan(
        stats["mean_ic"] - half_width,
        stats["mean_ic"] + half_width,
        color=COLORS["amber"],
        alpha=0.3,
        lw=0,
        label="Newey-West interval",
    )
    # 显示文字：自助法区间
    ax.axhspan(
        bootstrap["ci_boot_lower"],
        bootstrap["ci_boot_upper"],
        facecolor="none",
        edgecolor=COLORS["copper"],
        hatch="///",
        lw=0.6,
        label="bootstrap interval",
    )
    zero_line(ax)
    ax.set_ylabel(feature, fontsize=8)
axes[0].legend(frameon=False, fontsize=6, ncols=2, loc="upper left")
# 显示文字：进行排名的月份
axes[-1].set_xlabel("Month the ranking is taken on")
# 显示文字：滚动均值反复穿过零，全样本均值则没有
# 显示文字：与下月收益的月度秩相关
add_message_title(
    axes[0],
    "Rolling averages cross zero; the full-sample one does not",
    subtitle="Monthly rank correlation with next month's return",
)
# 显示文字：三幅上下排列的时序面板，每个特征一幅。每幅展示噪声较大的逐月秩相关、反复穿零的平滑十二个月均值，以及水平的全样本均值和两个均未触零的窄区间。
show_with_alt(
    fig,
    "Three stacked time-series panels, one per characteristic. Each shows a noisy monthly "
    "rank correlation, a smoother twelve-month average that crosses zero repeatedly, and a "
    "flat full-sample average with two narrow intervals around it that do not reach zero.",
)

# %% [markdown]
# 与逐月波动相比，平均值周围的区间几乎窄得看不见，这正是图的重点。单月相关很难单独构成证据，但三百个月求平均可以显著区别于零。具有微弱而持续优势的特征，其滚动均值可能多次穿零；不可靠的特征也可能如此。D 节进一步区分。

# %% [markdown]
# <a id="how-the-characteristics-compare"></a>
#
# ### 各特征如何比较
#
# 平均值的绝对量看起来较小，这对月度横截面很正常。每月在几千家公司间持续实现百分之几的秩相关，已意味着相当的排序能力。阅读每根柱时要结合其区间，因为相邻两根柱是否真能区别，也取决于估计精度。

# %%
TOP_RANKED = 20
ranked = summary.head(TOP_RANKED).sort("ic_mean")

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.barh(
    ranked["feature"].to_list(),
    ranked["ic_mean"].to_list(),
    xerr=[1.96 * se for se in ranked["hac_se"].to_list()],
    color=COLORS["blue"],
    error_kw={"ecolor": COLORS["amber"], "elinewidth": 1.2, "capsize": 2},
)
zero_line(ax, at=0, axis="x")
# 显示文字：与下月收益的月度秩相关均值
ax.set_xlabel("Average monthly rank correlation with next month's return")
ax.set_ylabel("Characteristic")
# 显示文字：绝对关联最强的是方向为负的风险指标
# 显示文字：按绝对值领先的 `{TOP_RANKED}` 项；误差线为 95% Newey–West 区间
add_message_title(
    ax,
    "The largest associations are negative risk measures",
    subtitle=f"Leading {TOP_RANKED} by size; bars are 95% Newey-West intervals",
)
# 显示文字：横向柱图展示二十项特征的平均月度秩相关与误差线。四项风险特征向零左边延伸至约 -0.06，其余向右至约 +0.05；没有一根误差线触零。
show_with_alt(
    fig,
    "Horizontal bars of average monthly rank correlation for twenty characteristics, with "
    "error bars. Four risk characteristics extend left of zero to about -0.06 and the rest "
    "extend right to about +0.05; no error bar reaches zero.",
)

# %% [markdown]
# <a id="d-fold-stability-the-same-association-throughout-or-one-episode"></a>
#
# ## D. 折间稳定性：关联一贯存在，还是只出现过一次？
#
# 整个开发期的平均值会掩盖关联发生的时点。每年都略有作用的特征，与二十年无效后只在十八个月里格外强的特征，可能均值相同；前者才值得交易。
#
# 因此将月度序列按向前滚动的验证窗口切开，在各窗口内分别平均，并报告三项汇总：各窗口中的中位值、中间一半窗口的分布宽度，以及关联最负的窗口。一致率取各窗口中方向与该特征总体方向相同的比例，因此持续为负和持续为正的特征都能得高分。

# %%
fold_stats: dict[str, dict] = {}
for feature, series in ic_series.items():
    fold_ics = []
    for fold in FOLDS:
        window = series.filter(pl.col(DATE_COL).is_between(fold["val_start"], fold["val_end"]))
        if window.height >= MIN_FOLD_MONTHS:
            fold_ics.append(float(window["ic"].mean()))
    if not fold_ics:
        continue
    overall_positive = ic_stats[feature]["mean_ic"] > 0
    fold_stats[feature] = {
        "fold_ics": fold_ics,
        "n_folds": len(fold_ics),
        "sign_consistency": sum((ic > 0) == overall_positive for ic in fold_ics) / len(fold_ics),
        "median_fold_ic": float(np.median(fold_ics)),
        "fold_iqr": float(np.percentile(fold_ics, 75) - np.percentile(fold_ics, 25)),
        "worst_fold_ic": min(fold_ics),
        "best_fold_ic": max(fold_ics),
    }

# 显示文字：`{len(fold_stats)}` 项特征在 `{len(FOLDS)}` 个窗口中的均值；`{sum((1 for s in fold_stats.values() if s['sign_consistency'] == 1.0))}` 项在所有窗口均同向
print(
    f"Per-window averages for {len(fold_stats)} characteristics over {len(FOLDS)} windows; "
    f"{sum(1 for s in fold_stats.values() if s['sign_consistency'] == 1.0)} point the same "
    "way in every window"
)

# %%
STABILITY_FEATURES = summary.head(15)["feature"].to_list()

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
for row, feature in enumerate(reversed(STABILITY_FEATURES)):
    stats = fold_stats[feature]
    ax.scatter(
        stats["fold_ics"],
        [row] * stats["n_folds"],
        s=14,
        color=COLORS["recede"],
        zorder=2,
    )
    ax.scatter([stats["median_fold_ic"]], [row], marker="|", s=260, color=COLORS["blue"], zorder=3)
    ax.scatter(
        [stats["worst_fold_ic"]],
        [row],
        marker="o",
        s=26,
        facecolor="none",
        edgecolor=COLORS["copper"],
        zorder=4,
    )
ax.set_yticks(range(len(STABILITY_FEATURES)))
ax.set_yticklabels(list(reversed(STABILITY_FEATURES)))
zero_line(ax, at=0, axis="x")
# 显示文字：单个验证窗口内的平均秩相关
ax.set_xlabel("Average rank correlation inside one validation window")
ax.set_ylabel("Characteristic")
# 显示文字：平均关联绝对值最大的特征，在不同窗口中也最稳定
# 显示文字：每点一个窗口；竖线表示中位值，圆环表示最负的窗口
add_message_title(
    ax,
    "The largest averages are also the steadiest across windows",
    subtitle="One dot per window; bar is the middle, ring the most negative",
)
# 显示文字：条带图每项特征一行。平均关联最强的四行，其点全部在零的同一侧；其余多数行在零的两侧都有点。竖线标出居中窗口，空心圆标出最负窗口。
show_with_alt(
    fig,
    "A strip plot with one row per characteristic. The four rows with the largest averages "
    "keep every dot on one side of zero; most of the remaining rows have dots on both sides. "
    "A vertical bar marks the middle window and an open ring the most negative.",
)

# %% [markdown]
# <a id="e-shape-is-the-relationship-one-a-ranking-can-use"></a>
#
# ## E. 形状：这种关系能否用于排序
#
# 相关系数只说明排名在平均意义上指向正确方向，不能说明整个取值范围内关系都稳定。若中间组公司表现最好、两端都差，秩相关可能接近零，但特征仍高度有信息，只需能表达这种形状的模型。
#
# 因此**在每个月内**分别按特征将股票等分为五组，计算各组平均收益。这样与相关系数回答的是同一个问题：公司的组别反映它相对当月同时交易公司的位置，不受其他年代的分布影响。
#
# 每组绘两种结果：平均收益相当于等权持有全组公司所得，中位公司反映典型成员的处境。在宽横截面中，少数特别大的正收益能移动均值却很难移动中位值，两者可能指向相反方向。

# %%
GROUP_INDEX = (
    ((pl.col("_x").rank("average").over(DATE_COL) - 1) * N_QUANTILES / pl.len().over(DATE_COL))
    .floor()
    .clip(0, N_QUANTILES - 1)
)

quantile_profiles: dict[str, dict] = {}
monotonicity: dict[str, float] = {}
for feature in ic_stats:
    valid = eval_panel.select([DATE_COL, pl.col(feature).alias("_x"), LABEL_NAME]).drop_nulls()
    profile = (
        valid.with_columns(GROUP_INDEX.cast(pl.Int8).alias("group"))
        .group_by(DATE_COL, "group")
        .agg(
            pl.col(LABEL_NAME).mean().alias("mean"),
            pl.col(LABEL_NAME).median().alias("middle"),
        )
        .group_by("group")
        .agg(pl.col("mean").mean(), pl.col("middle").mean())
        .sort("group")
    )
    if profile.height != N_QUANTILES:
        continue
    means = profile["mean"].to_list()
    quantile_profiles[feature] = {"means": means, "middles": profile["middle"].to_list()}
    monotonicity[feature] = float(spearmanr(range(N_QUANTILES), means)[0])

# 显示文字：已为 `{len(quantile_profiles)}` 项特征构建分组收益曲线
print(f"Group profile built for {len(quantile_profiles)} characteristics")


# %%
def wrap_name(name: str, width: int = 17) -> str:
    # 中文说明
    # 在特征名的下划线处换行，使面板标签放得下。
    """Break a characteristic's name at its underscores so a panel label fits."""
    parts = textwrap.wrap(name.replace("_", "_ "), width, break_long_words=False)
    return "\n".join(parts).replace("_ ", "_")


# %%
shown = [f for f in leading_per_family(summary, 6) if f in quantile_profiles]
extremes = [v for f in shown for k in ("means", "middles") for v in quantile_profiles[f][k]]
y_limit = max(abs(min(extremes)), abs(max(extremes))) * 1.2
groups = [f"Q{i + 1}" for i in range(N_QUANTILES)]

fig, axes = plt.subplots(2, 3, figsize=FIGSIZE["grid_2x3"], sharey=True, sharex=True)
for ax in axes.flat[len(shown) :]:
    ax.set_visible(False)
for ax, feature in zip(axes.flat, shown, strict=False):
    ax.bar(groups, quantile_profiles[feature]["means"], color=COLORS["blue"], label="average")
    # 显示文字：中位公司
    ax.plot(
        groups,
        quantile_profiles[feature]["middles"],
        color=COLORS["amber"],
        marker="o",
        markersize=3,
        linewidth=1.2,
        label="middle firm",
    )
    zero_line(ax)
    ax.set_ylim(-y_limit, y_limit)
    ax.set_title(wrap_name(feature), fontsize=7)
axes.flat[0].legend(frameon=False, fontsize=6, loc="lower left")
# 显示文字：随后一个月的收益
fig.supylabel("Return over the following month", fontsize=9)
# 显示文字：公司当月所在组，由低至高
fig.supxlabel("Group the firm falls in that month, lowest to highest", fontsize=9)
# 显示文字：两者方向不同时，排名跟随中位公司
fig.suptitle(
    "Where the two disagree, the ranking follows the middle firm",
    color=COLORS["blue"],
    fontweight="semibold",
    x=0.01,
    ha="left",
)
# 显示文字：六幅面板各对应一项特征，用五根柱表示五组的平均收益，折线表示各组中位公司。四幅图中两者一同上升，其余两幅中的方向相反。
show_with_alt(
    fig,
    "Six panels, one per characteristic, each with five bars for the average return of each "
    "group and a line for the middle firm. The two rise together in four panels; in the other "
    "two the bars and the line slope in opposite directions.",
)

# %% [markdown]
# 两种序列斜向相反时，这项分歧比单看任一序列更有信息：极端组中少数公司的收益足以主导该组均值，而典型公司并未受益。若均值向上而中位公司向下，回报集中在最高组的少数股票，其持有和定仓方式应与能推高整组的特征区别对待。
#
# 在出现分歧的两幅图中，C 节的秩相关方向都与中位公司一致。秩统计量关心多少家公司按正确顺序排列，极端观测延伸得多远不会增加其权重。
#
# 台账中记录的形状分数是组号与各组平均收益的秩相关：完全递增为 +1，完全递减为 -1。它描述形状，H 节的决策规则不读取该分数。

# %% [markdown]
# <a id="f-search-accounting-what-was-searched-and-what-that-costs"></a>
#
# ## F. 搜索次数统计：搜索了什么，代价是什么
#
# p 值回答的是“仅凭噪声，多常会产生这么强的关联”。解读它时，必须同时说明一共考察了多少个关联。按常用显著性水平检验整个候选集，再报告达到门槛的特征，每次都会得到几项纯由噪声造成的显著结果。〔译注：这里的“每次都会”是原文的表述。多重检验会增加出现假阳性的机会，但不保证每次都出现。〕
#
# 这里的搜索范围是针对一个标签检验整个候选集。标签本身不构成一次搜索：案例声明的另两个标签分别是同一月收益的缩尾版和二分类版，收益期限和定义都相同。候选集也并非来自本笔记本的网格搜索。原始特征随数据发布，十一项构造特征则在任何特征得到评分之前，就已由上一个笔记本中的规则确定。
#
# **Benjamini-Hochberg** 程序控制宣告显著的结果中假发现所占的比例，而非出现至少一次假发现的概率。这符合此处的筛查目的：输出的是一份供进一步考察的清单，留下少数假线索的代价低于丢弃真实线索。

# %%
fdr = benjamini_hochberg_fdr(summary["hac_p"].to_list(), alpha=FDR_ALPHA, return_details=True)
summary = summary.with_columns(
    fdr_p=pl.Series(list(fdr["adjusted_p_values"])),
    fdr_sig=pl.Series(list(fdr["rejected"])),
)

n_naive = int((summary["naive_t"].abs() > 1.96).sum())
n_hac = int((summary["hac_p"] < FDR_ALPHA).sum())
n_fdr = int(fdr["n_rejected"])

# 显示文字：搜索范围：针对 1 个标签测试 `{len(CANDIDATES)}` 项特征，实际评分 `{len(summary)}` 项；假设月份独立时显著 `{n_naive}` 项，Newey–West 下显著 `{n_hac}` 项，Benjamini–Hochberg 校正后显著 `{n_fdr}` 项。
print(
    f"Searched set: {len(CANDIDATES)} characteristics against 1 label, "
    f"{len(summary)} of them scored\n"
    f"  significant, independent months assumed  {n_naive}\n"
    f"  significant, Newey-West                  {n_hac}\n"
    f"  significant after Benjamini-Hochberg     {n_fdr}"
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
colors = [
    COLORS["blue"] if significant else COLORS["recede"]
    for significant in summary["fdr_sig"].to_list()
]
ax.scatter(summary["naive_t"].to_list(), summary["hac_t"].to_list(), c=colors, s=24, alpha=0.85)
limit = max(summary["naive_t"].abs().max(), summary["hac_t"].abs().max()) * 1.1
ax.plot([-limit, limit], [-limit, limit], linestyle="--", color=COLORS["neutral"], linewidth=1)
ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
# 显示文字：假设月份独立的 t 统计量
ax.set_xlabel("t-statistic assuming the months are independent")
# 显示文字：允许月间相依的 t 统计量
ax.set_ylabel("t-statistic allowing for dependence between months")
# 显示文字：单月标签使相依性校正的影响很小
# 显示文字：深色点通过 `{FDR_ALPHA:.0%}` 水平的 Benjamini–Hochberg 检验
add_message_title(
    ax,
    "A one-month label leaves the correction almost nothing to do",
    subtitle=f"Dark points clear Benjamini-Hochberg at {FDR_ALPHA:.0%}",
)
# 显示文字：散点图将各已评分特征的 Newey–West t 统计量与朴素 t 统计量比较。点沿对角线分布，从约 -9 至 +12；浅色点未通过假发现控制，最靠近原点。
show_with_alt(
    fig,
    "A scatter of Newey-West against naive t-statistics for every scored characteristic. "
    "Points sit on the diagonal from about -9 to +12, and the light points that fail "
    "false-discovery control are the ones nearest the origin.",
)

# %% [markdown] tags=["results"]
# 在开发期 312 个交易月末，用一个标签筛查了 57 项特征，逐月横截面为 2,032 至 2,826 家公司。绝对值最大的关联来自剩余方差指标 Resid_Var，为 -0.0613：公司的特质风险越高，下月表现越差。允许月间相依影响甚小：假设月份独立时有 41 项达到常用显著性门槛，按序列长度选取滞后 5 期作 Newey–West 校正后有 39 项。标签本身无重叠，不额外要求滞后。再按 57 次检验校正搜索，又剔除一项，剩 38 项。

# %% [markdown]
# <a id="g-redundancy-and-families-the-same-evidence-twice"></a>
#
# ## G. 冗余与分组：同一证据出现两次
#
# 两个几乎完全相同地为公司排序的特征可能都显著，却只代表一份证据。选取部分月份，计算每对候选之间的秩相关，既足以估计相关，又比使用每个月便宜；将高于冗余阈值的配对列出。

# %%
sample_step = max(1, n_months // 200)
sample_months = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]
corr_matrix = (
    eval_panel.filter(pl.col(DATE_COL).is_in(sample_months))
    .select(screened)
    .to_pandas()
    .corr(method="spearman")
)

pairs = [
    (corr_matrix.columns[i], corr_matrix.columns[j], float(corr_matrix.iloc[i, j]))
    for i in range(len(corr_matrix))
    for j in range(i + 1, len(corr_matrix))
    if abs(corr_matrix.iloc[i, j]) > REDUNDANCY_CUT
]

# %% [markdown]
# 列出配对还不能决定保留哪项特征。冗余会成组出现，例如三项风险指标可能彼此都近乎相同。因此，先按特征之间的距离聚类，距离取一减去相关系数的绝对值，再按同一阈值切分。第 8.6 节的做法是每簇保留一个成员：对每个成员在各验证窗口的关联值取中位数，保留该中位数绝对值最大的成员；若有并列，则选关联在窗口之间变动最小的成员。这两项统计量均已在 D 节算出，因此直接按已有列排序就能作出选择。
#
# 簇代表供手工构建较小特征集的读者参考。选取代表不会从模型的训练面板中删除任何特征，代表本身也仍须按下文的规则单独接受评判。

# %%
distance = np.nan_to_num(1.0 - corr_matrix.abs().to_numpy(), nan=1.0)
distance = (distance + distance.T) / 2.0
np.fill_diagonal(distance, 0.0)
cluster_ids = fcluster(
    linkage(squareform(distance, checks=False), method="single"),
    t=1.0 - REDUNDANCY_CUT,
    criterion="distance",
)
clusters: dict[int, list[str]] = {}
for feature, cluster_id in zip(screened, cluster_ids, strict=True):
    clusters.setdefault(int(cluster_id), []).append(feature)


def cluster_representative(members: list[str]) -> str:
    # 中文说明
    # 选取各验证窗口关联值的中位数绝对值最大的成员；若有并列，取窗口间关联变动最小者。
    """The member with the strongest middle-window association and the least variation."""
    scored = [m for m in members if m in fold_stats]
    if not scored:
        return members[0]
    return max(
        scored,
        key=lambda m: (abs(fold_stats[m]["median_fold_ic"]), -fold_stats[m]["fold_iqr"]),
    )


REPRESENTATIVES = {
    cluster_representative(members): members for members in clusters.values() if len(members) > 1
}
grouped_features = sum(len(m) for m in REPRESENTATIVES.values())
# 显示文字：相关性超过 `{REDUNDANCY_CUT}` 的配对：`{len(pairs)}`；两个及以上成员的簇：`{len(REPRESENTATIVES)}` 个，覆盖 `{grouped_features}` 项特征；独立特征：`{len(screened) - grouped_features}` 项。
print(
    f"Pairs correlated above {REDUNDANCY_CUT}: {len(pairs)}\n"
    f"Clusters of two or more: {len(REPRESENTATIVES)}, covering {grouped_features} "
    f"characteristics; {len(screened) - grouped_features} stand alone"
)

# %%
TOP_PAIRS = 15
strongest = sorted(pairs, key=lambda pair: abs(pair[2]), reverse=True)[:TOP_PAIRS]


def kept(feature: str) -> str:
    return f"{feature}*" if feature in REPRESENTATIVES else feature


pair_labels = [f"{kept(left)} / {kept(right)}" for left, right, _ in strongest]
pair_values = [value for _, _, value in strongest]
order = np.argsort(pair_values)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.barh(
    [pair_labels[i] for i in order],
    [pair_values[i] for i in order],
    color=[COLORS["blue"] if pair_values[i] >= 0 else COLORS["copper"] for i in order],
)
zero_line(ax, at=0, axis="x")
ax.set_xlim(-1, 1)
# 显示文字：两项特征间的秩相关
ax.set_xlabel("Rank correlation between the two characteristics")
ax.set_ylabel("Pair")
# 显示文字：最相关的配对已接近重复
# 显示文字：按绝对值领先的 `{TOP_PAIRS}` 对；* 表示保留的成员
add_message_title(
    ax,
    "The strongest pairs are near-duplicates, not merely related",
    subtitle=f"Leading {TOP_PAIRS} pairs by size; * marks the member kept",
)
# 显示文字：横向柱图列出最相关的十五对特征，相关系数均在 0.8 至 1.0。星号标明保留为簇代表的成员。
show_with_alt(
    fig,
    "Horizontal bars for the fifteen most correlated pairs of characteristics, all between "
    "0.8 and 1.0, with an asterisk on the member kept as its cluster's representative.",
)

# %% [markdown]
# 图中任一配对的两项按构造属于同簇，因此最多一项带星号。若两者都无星号，表示该簇中有第三项胜过它们：每个簇只选一次。
#
# 同样的分组也支持较粗略的观察。逐组平均各特征的关联绝对值，可以了解排序能力主要来自哪些类别。这是描述性统计：组内成员因构造方式本就互相关联，组均值不是独立测量；有些构造组仅含一两列，其均值也只代表这极少的列。

# %%
family_strength = (
    summary.group_by("family")
    .agg(
        pl.col("ic_mean").abs().mean().alias("mean_abs_ic"),
        pl.len().alias("characteristics"),
    )
    .sort("mean_abs_ic")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.barh(
    family_strength["family"].to_list(),
    family_strength["mean_abs_ic"].to_list(),
    color=COLORS["blue"],
)
# 显示文字：月度秩相关绝对值的均值
ax.set_xlabel("Average size of the monthly rank correlation")
ax.set_ylabel("Group")
# 显示文字：平均关联最强与最弱的组均为构造特征组
# 显示文字：按组内成员取平均，不作为整组的显著性检验
add_message_title(
    ax,
    "The strongest and the weakest group are both constructions",
    subtitle="Average across the group's members; not a test of the group",
)
# 显示文字：横向柱图显示各声明组内特征的平均绝对秩相关。最上和最下的柱均为构造特征组，原始发布的特征组分布在中间。
show_with_alt(
    fig,
    "Horizontal bars of the average absolute rank correlation for each declared group. The "
    "top and bottom bars are both groups of constructed columns, with the released groups "
    "spread between them.",
)

# %% [markdown]
# <a id="h-triage-and-handoff-what-decision-each-characteristic-gets"></a>
#
# ## H. 分流与交接：各项特征得到什么决定
#
# 每个候选获得三种决定之一，并记录判定原因。
#
# | 决定 | 条件 | 途径 |
# |---|---|---|
# | PROCEED | 在 `FDR_ALPHA` 水平通过 Benjamini–Hochberg 校正 | 确认 |
# | PROCEED | 至少 `MIN_SIGN_CONSISTENCY` 的窗口方向一致，且关联强度至少为 `IC_THRESHOLD` | 探索 |
# | STOP | 覆盖率低于 `MIN_COVERAGE` | - |
# | REVISE | 其他情况 | - |
#
# 两个 PROCEED 条件满足任一个即可，因此晋级数可超过显著项数；台账记录每项特征具体由哪条途径晋级。
#
# 第二条途径根据效应强度与稳定性筛选，不是显著性检验，也不校正显著性检验。其目的是让控制假发现后仍有值得进一步查看的线索。第 7.4 节称其为探索性筛选；由此晋级没有得到正式确认。阈值属于经验判断。上面配置中打印的 `IC_THRESHOLD`，大致为这个股票池的月度多空组合在再平衡往返成本吞掉首尾组收益差以前所需的关联强度。下文将指出它在实际分布中的位置，以便判断它是否真正构成约束。
#
# REVISE 并非否决。单独使用看似无效的特征，可能在与其他特征联合使用时仍有价值。第 11 章才会研究这个问题。

# %%
significant = set(summary.filter(pl.col("fdr_sig"))["feature"].to_list())

decisions: dict[str, tuple[str, str]] = {}
for feature in CANDIDATES:
    if coverage[feature] < MIN_COVERAGE:
        decisions[feature] = ("STOP", "coverage_below_floor")
    elif feature not in ic_stats:
        decisions[feature] = ("REVISE", "too_few_scored_months")
    elif feature in significant:
        decisions[feature] = ("PROCEED", "false_discovery_controlled")
    elif (
        fold_stats.get(feature, {}).get("sign_consistency", 0.0) >= MIN_SIGN_CONSISTENCY
        and abs(ic_stats[feature]["mean_ic"]) >= IC_THRESHOLD
    ):
        decisions[feature] = ("PROCEED", "steady_and_above_threshold")
    else:
        decisions[feature] = ("REVISE", "not_significant_alone")

ledger = pl.DataFrame(
    [
        {
            "feature": feature,
            "family": FAMILIES[feature],
            "source": "financial",
            "coverage": coverage[feature],
            "ic_mean": ic_stats.get(feature, {}).get("mean_ic"),
            "hac_t": ic_stats.get(feature, {}).get("t_stat"),
            "hac_p": ic_stats.get(feature, {}).get("p_value"),
            "sign_consistency": fold_stats.get(feature, {}).get("sign_consistency"),
            "median_fold_ic": fold_stats.get(feature, {}).get("median_fold_ic"),
            "fold_iqr": fold_stats.get(feature, {}).get("fold_iqr"),
            "worst_fold_ic": fold_stats.get(feature, {}).get("worst_fold_ic"),
            "best_fold_ic": fold_stats.get(feature, {}).get("best_fold_ic"),
            "monotonicity": monotonicity.get(feature),
            "cluster_representative": feature in REPRESENTATIVES,
            "decision": decisions[feature][0],
            "note": decisions[feature][1],
        }
        for feature in CANDIDATES
    ]
).join(summary.select("feature", "fdr_p", "fdr_sig"), on="feature", how="left")

ledger_record = write_artifact(
    ledger,
    EVAL_DIR / "triage_ledger.parquet",
    keys=["feature"],
    written_by="04_evaluation",
    inputs={"financial": features_record["digest"], LABEL_NAME: label_record["digest"]},
)
# 显示文字：`{display_path(EVAL_DIR / 'triage_ledger.parquet')}`：`{ledger_record['n_rows']}` 行，摘要 `{ledger_record['digest']}`
print(
    f"{display_path(EVAL_DIR / 'triage_ledger.parquet')}: "
    f"{ledger_record['n_rows']} rows, digest {ledger_record['digest']}"
)

# %%
ic_frame = pl.concat(
    series.with_columns(pl.lit(feature).alias("feature")) for feature, series in ic_series.items()
)
ic_record = write_artifact(
    ic_frame,
    EVAL_DIR / "ic_timeseries.parquet",
    keys=["feature", DATE_COL],
    written_by="04_evaluation",
    inputs={"financial": features_record["digest"], LABEL_NAME: label_record["digest"]},
)
# 显示文字：`{display_path(EVAL_DIR / 'ic_timeseries.parquet')}`：`{ic_record['n_rows']:,}` 行，摘要 `{ic_record['digest']}`
print(
    f"{display_path(EVAL_DIR / 'ic_timeseries.parquet')}: "
    f"{ic_record['n_rows']:,} rows, digest {ic_record['digest']}"
)

# %% [markdown]
# 筛选漏斗显示搜索所付出的代价。所有覆盖率达标的候选均评分，确认途径保留校正 57 次检验后仍显著者，探索途径再加入跨窗口方向一致、关联强度足以支持月度再平衡的项目。两条路径分列，以区分已确认的特征与仅因稳定性而值得继续研究的特征。

# %%
promoted = [f for f, (decision, _) in decisions.items() if decision == "PROCEED"]
confirmed = [f for f, (_, note) in decisions.items() if note == "false_discovery_controlled"]
explored = [f for f, (_, note) in decisions.items() if note == "steady_and_above_threshold"]

funnel = [
    ("candidates", len(CANDIDATES), COLORS["recede"]),
    ("cleared coverage", len(screened), COLORS["recede"]),
    ("scored", len(ic_stats), COLORS["recede"]),
    ("confirmation route", len(confirmed), COLORS["blue"]),
    ("both routes", len(promoted), COLORS["amber"]),
]

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh([step for step, _, _ in funnel], [n for _, n, _ in funnel], color=[c for _, _, c in funnel])
for row, (_, count, _) in enumerate(funnel):
    ax.annotate(
        str(count),
        xy=(count, row),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
    )
ax.invert_yaxis()
ax.set_xlabel("Characteristics")
# 显示文字：覆盖率筛查没有剔除特征，真正产生筛选效果的是多重检验校正
# 显示文字：各步骤后剩余候选数；最后一根柱加入探索途径的晋级项
add_message_title(
    ax,
    "Coverage removes nothing; the search correction does the work",
    subtitle="Candidates left after each step; the last bar adds exploration",
)
# 显示文字：水平漏斗图包含五根柱，从 57 个候选、57 个已评分，缩减至确认途径晋级的 38 个，合并两个途径后为 40 个。
show_with_alt(
    fig,
    "A horizontal funnel of five bars falling from 57 candidates through 57 scored to 38 "
    "promoted on the confirmation route and 40 on both routes together.",
)

# %%
observed = summary["ic_mean"].abs().to_list()
# 显示文字：PROCEED `{len(promoted)}`，REVISE `{sum((1 for (d, _) in decisions.values() if d == 'REVISE'))}`，STOP `{sum((1 for (d, _) in decisions.values() if d == 'STOP'))}`；确认途径 `{len(confirmed)}`，探索途径 `{len(explored)}`；阈值 `{IC_THRESHOLD}` 位于所观察的 `{len(observed)}` 项关联的 `{sum((v < IC_THRESHOLD for v in observed)) / len(observed):.0%}` 分位位置。
print(
    f"PROCEED {len(promoted)}, "
    f"REVISE {sum(1 for d, _ in decisions.values() if d == 'REVISE')}, "
    f"STOP {sum(1 for d, _ in decisions.values() if d == 'STOP')}\n"
    f"  confirmation route {len(confirmed)}, exploration route {len(explored)}\n"
    f"  the {IC_THRESHOLD} threshold sits at the "
    f"{sum(v < IC_THRESHOLD for v in observed) / len(observed):.0%} point of the "
    f"{len(observed)} associations actually observed"
)

# %% [markdown] tags=["results"]
# 57 项特征中有 40 项晋级，其中 38 项来自确认途径，2 项来自探索途径；其余 17 项留待多特征模型重新考察。所有覆盖率均达标，没有特征被叫停。探索阈值 0.01 位于实际关联分布的 35% 位置，对名单底部约三分之一确实构成约束，但只有两项市场 beta 指标仅靠该途径晋级。名单的冗余更显著：7 个簇覆盖 57 项中的 32 项。若手工缩减，可从 25 项独立特征加每簇一个代表着手。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **在这样宽的横截面中，达到显著性相对容易。** 三百个月中每月给数千家公司排名，均值的估计足够精确，很小的关联也能通过传统门槛。区分候选的关键在于关联是否强到可交易、稳到可信，因此效应大小与跨窗口方向一致性都进入决策规则。
#
# 2. **每个 p 值都应附上搜索规模。** 校正依赖查看了多少项特征，读者需要这个计数才能核查。事后新增候选会改变表中每个校正后的 p 值，因此候选在上一本笔记本中就已固定。
#
# 3. **每期先求一个相关，再跨期平均。** 合并全部行将按每期实体数量加权，使结果同时受面板形状与信号影响。同理，分组边界也在各月内单独确定。
#
# 4. **近似重复特征会夸大晋级名单表面上的信息量。** 多重校正将每个检验单独计算，这是控制假发现的审慎做法，却不说明剩余多少独立发现。若三个方差指标给出的排序相同，就可能三次显著。按相关性聚类并指定代表才能看清重复程度。上文所有计数都针对原候选，聚类仅供读者解读。
#
# **评估的边界。** 每个特征单独测量，因此无法说明仅在另一项特征条件下生效的关联，也不知道联合模型能提取什么。测量的是排序，不含成本、头寸与容量约束。测量只使用开发期，反映的是历史上曾存在的关系，不能证明在从未读取的留出期仍然成立。
#
# **下一步：** [`05_linear`](05_linear.ipynb) 将在完整的
# 公司特征面板上拟合正则化线性模型，首次联合使用这些特征。
