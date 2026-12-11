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
# <a id="feature-evaluation---crypto-perpetuals-funding"></a>
#
# # 特征评估 - 加密货币永续合约资金费
#
# 永续期货合约没有到期日，因此合约价格不会在到期结算时收敛到现货价格，而是靠多空双方定期支付的一笔现金向现货价格靠拢。这笔款项称为**资金费**。币安每八小时结算一次资金费。前两个笔记本构建的特征描述了资金费的高低、合约交易价格偏离现货指数的程度，以及两者过去的波动程度。在用特征训练模型之前，首先应该问一个问题，也是本笔记本要回答的问题：单独看每个特征，它能否提供有关合约未来八小时收益率的信息？
#
# 我们采用单变量筛查。先对每个特征单独评分，再根据考察过的特征数量进行校正，最后为每个特征生成一条记录。这里有意将筛查与特征选择分开：本笔记本不会从后续建模笔记本的训练数据中删除任何一列。
#
# **读取** `features/financial.parquet`（笔记本 03）、`features/model_based.parquet`（笔记本 04）和 `labels/fwd_ret_8h.parquet`（笔记本 02）。
# **写入** `evaluation/triage_ledger.parquet`，每个特征占一行，记录其证据与判定结果；同时写入 `evaluation/ic_timeseries.parquet`，保存台账所汇总的得分序列。
#
# **学习目标**：
# - 构建前向滚动评估可用的数据框，确保每个特征的评分都避开生成该特征的模型的训练期，也不涉及为最终测试预留的时段。
# - 衡量一个特征在某一时点对永续合约排序的能力，在每个时点重复这一过程，再将结果汇总为一个均值，并给出如实反映不确定性的误差棒。
# - 换一个角度，按验证年份分别审视同一组证据，区分持续有效的特征和只在一年有效的特征。
# - 考虑到一共考察了四十个得分，对这四十个得分的显著性进行校正，并说明校正的代价。
# - 以第 20 章策略综合分析可以读取的格式，记录每个特征的判定结果及其依据。
#
# **书中对应章节**：第 7 章第 7.3 节（特征与标签的单变量评估）和第 7.4 节（搜索规模核算与多重检验）。
#
# **前置笔记本**：[`02_labels`](02_labels.ipynb)、
# [`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb)。

# %%
# 中文说明
# 在统一规定的验证折上评估加密货币的金融特征和时序特征。
"""Evaluate crypto financial and temporal features on canonical validation folds."""

from datetime import timedelta

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats
from scipy.stats import norm, spearmanr

from case_studies.utils.feature_engineering import (
    assign_families,
    families_from_config,
    quantile_profile,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from utils.cv_splits import load_evaluation_config
from utils.modeling import load_modeling_dataset
from utils.paths import get_case_study_dir
from utils.style import COLORS, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# 本案例已经确定的设置都从 `config/setup.yaml` 读取，无需在此重新输入。这样，本笔记本筛查时使用的标签、留出集边界和冗余阈值就与前后笔记本一致。
#
# 以下四项设置由本笔记本确定，各有其用途：
#
# - **最小横截面规模：10 份永续合约。** 秩相关系数根据同一时点有报价的合约计算。合约池共有十九份合约，仅用其中少数几份计算的秩相关主要反映噪声。因此，若某个结算时点同时具备该特征值和未来收益率的合约不足十份，就跳过该时点的评分，以免计入不可靠的得分。第 2 节将展示这种情况出现的频率。
# - **最少得分数：20 个结算时点。** 一个特征必须积累足够长的得分序列供计算均值，才能在台账中获得一条记录。
# - **HAC 带宽：一个资金费结算日。** 第 4 节在使用该设置时说明。
# - **平均得分的探索阈值。** 下方将它与其他已确定的设置一并打印，第 8 节在使用时说明。

# %%
CASE_STUDY_ID = "crypto_perps_funding"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

with open(CASE_DIR / "config" / "setup.yaml") as _f:
    setup_config = yaml.safe_load(_f)
PRIMARY_LABEL = setup_config["labels"]["primary"]
BAR_HOURS = setup_config["features"]["bar_hours"]
REDUNDANCY_CUT = setup_config["features"]["redundancy_cut"]
FAMILY_REGISTER = families_from_config(setup_config)

JOIN_COLS = ["timestamp", "symbol"]
MIN_CROSS_SECTION = min(10, MAX_SYMBOLS) if MAX_SYMBOLS else 10
MIN_IC_PERIODS = 20
HAC_MAXLAGS = 24 // BAR_HOURS
IC_THRESHOLD = 0.005
N_QUANTILES = 5

# 显示文字：针对标签 `{PRIMARY_LABEL}`，在 `{BAR_HOURS}` 小时结算 K 线上筛查特征
print(f"screening label {PRIMARY_LABEL} on {BAR_HOURS}-hour settlement bars")
# 显示文字：最小横截面规模 `{MIN_CROSS_SECTION}`，最少得分数 `{MIN_IC_PERIODS}`
print(f"minimum cross-section {MIN_CROSS_SECTION}, minimum score count {MIN_IC_PERIODS}")
# 显示文字：HAC 带宽为 `{HAC_MAXLAGS}` 个结算间隔，探索阈值为 `{IC_THRESHOLD}`
print(f"HAC bandwidth {HAC_MAXLAGS} settlements, exploration threshold {IC_THRESHOLD}")
# 显示文字：冗余阈值为 `{REDUNDANCY_CUT}`，每个结算时点分 `{N_QUANTILES}` 组
print(f"redundancy threshold {REDUNDANCY_CUT} and {N_QUANTILES} groups per settlement")

# %% [markdown]
# <a id="1-the-frame-this-notebook-is-allowed-to-score-on"></a>
#
# ## 1. 本笔记本可用于评分的数据框
#
# 本案例采用**前向滚动交叉验证**训练模型：将历史数据划分为若干折，每折都用一段时间的数据训练，再用紧随其后的时段测试，然后沿时间向前滚动，重复这一过程。各折并不覆盖到历史数据的末尾。最后一段历史数据作为**留出集**，留待后续几个笔记本完成策略后，仅评估一次。
#
# 由此得到两项约束，共同决定哪些行可以参与评分。
#
# 首先，笔记本 04 生成的五个特征本身就是模型输出：波动率模型和市场状态模型按前向滚动计划重新拟合，每次估计参数后都用它们向前推算。因此，无论之后由哪一折测试，某个结算时点的这五列都各有一个确定的值，计算时所用的参数均严格在该时点之前估计。每行数据按其所属的验证窗口选入，恰好出现一次。
#
# 其次，在 `t` 时刻对特征评分时，用作对照的是截至 `t` 之后八小时实现的收益率。如果读取结束时点落入留出集的收益率，就等于把留出集提前用在了诊断上。`load_modeling_dataset` 通过 `generate_cv_splits` 生成各折，使最后一个验证区间在留出集开始前提前一个标签预测期结束；下方的检查将验证这一点。

# %%
mds = load_modeling_dataset(CASE_STUDY_ID, PRIMARY_LABEL, max_symbols=MAX_SYMBOLS)
financial = pl.read_parquet(CASE_DIR / "features" / "financial.parquet")
financial_cols = [name for name in financial.columns if name not in JOIN_COLS]
temporal_cols = mds.temporal_feature_names

assert set(mds.feature_names) == set(financial_cols) | set(temporal_cols)
# 在每个结算时点，各个模型特征列都只有一个确定的值，因此加载器只需将它们与面板连接一次，也没有可供替换的分折数据框。如果此处的值不是 None，就说明输出文件仍含有标识折的列，下方每个值都会取决于读取它的是哪一折。
assert mds.temporal_by_fold is None, (
    "the loader found a fold-keyed model-based artifact, so notebook 04 still writes a fold column"
)

base_frame = mds.dataset.select([*JOIN_COLS, *financial_cols, *temporal_cols, mds.label_col])

validation_frames = []
for split in mds.splits:
    frame = base_frame.filter(
        pl.col("timestamp").is_between(split["val_start"], split["val_end"], closed="both")
    ).with_columns(pl.lit(split["fold"]).alias("cv_fold"))
    validation_frames.append(frame)

eval_panel = pl.concat(validation_frames).sort(["timestamp", "symbol"])
# `generate_cv_splits` 将验证窗口首尾相接地排列，因此拼接这些窗口不会重复计入同一结算时点。这里显式检查这一点：一旦有重复，下方每个相关系数的计算都会给某个结算时点双倍权重。
assert eval_panel.select(JOIN_COLS).is_duplicated().sum() == 0
assert eval_panel.columns == [*JOIN_COLS, *financial_cols, *temporal_cols, mds.label_col, "cv_fold"]

holdout_start = (
    pl.Series([load_evaluation_config(CASE_STUDY_ID)["holdout_start"]])
    .str.to_datetime()
    .dt.replace_time_zone("UTC")[0]
)
assert eval_panel["timestamp"].max() + timedelta(hours=BAR_HOURS) < holdout_start

# 显示文字：`{len(financial_cols)}` 个特征来自笔记本 03，`{len(temporal_cols)}` 个来自笔记本 04
print(f"{len(financial_cols)} features from notebook 03, {len(temporal_cols)} from notebook 04")
# 显示文字：`{len(eval_panel):,}` 行，`{eval_panel['symbol'].n_unique()}` 份永续合约
print(f"{len(eval_panel):,} rows, {eval_panel['symbol'].n_unique()} perpetuals")
# 显示文字：共 `{eval_panel['timestamp'].n_unique():,}` 个结算时点，分布在 `{len(mds.splits)}` 个验证折中
print(f"{eval_panel['timestamp'].n_unique():,} settlements over {len(mds.splits)} validation folds")
for split in mds.splits:
    # 显示文字：第 `{split['fold']}` 折：`{split['val_start']:%Y-%m-%d}` 至 `{split['val_end']:%Y-%m-%d}`
    print(f"  fold {split['fold']}: {split['val_start']:%Y-%m-%d} to {split['val_end']:%Y-%m-%d}")
# 显示文字：最后一个参与评分的结算时点为 `{eval_panel['timestamp'].max():%Y-%m-%d %H:%M}`，留出集始于 `{holdout_start:%Y-%m-%d %H:%M}`
print(
    f"last settlement scored {eval_panel['timestamp'].max():%Y-%m-%d %H:%M}, "
    f"holdout opens {holdout_start:%Y-%m-%d %H:%M}"
)

# %% [markdown]
# <a id="2-what-is-actually-in-the-panel"></a>
#
# ## 2. 面板中实际有哪些合约
#
# 下文所有数值都取决于每个结算时点有多少份合约同时有报价，因此要先看清这一点。这是一个**非平衡面板**：永续合约自交易所上市之日起才纳入面板，此前没有历史数据。十九份合约中，有三份是在两年的验证期内上市的。

# %%
universe = (
    eval_panel.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("first settlement"),
        pl.col("timestamp").max().alias("last settlement"),
        pl.len().alias("settlements"),
    )
    .with_columns(
        (pl.col("settlements") / eval_panel["timestamp"].n_unique()).alias("share of window")
    )
    .sort("first settlement", "symbol")
)
display(universe)

# %% [markdown]
# 上市日期只是原因之一。笔记本 03 只有在三十九个特征全部齐备时才输出一行。因此，只要某个窗口尚未积累足够的数据，合约就会暂时退出面板，而最长的窗口跨越九十个结算时点。由此对本笔记本产生的影响在时间上并不均匀：有两段较长的时期横截面收窄，剩余合约不足十份，下文计算所有得分时都完全跳过了这些结算时点。

# %%
cross_section = (
    eval_panel.group_by("timestamp", "cv_fold").agg(pl.len().alias("perpetuals")).sort("timestamp")
)
thin = cross_section.filter(pl.col("perpetuals") < MIN_CROSS_SECTION)

fig, ax = plt.subplots(figsize=(10, 4), layout="tight")
ax.fill_between(
    cross_section["timestamp"].to_list(),
    cross_section["perpetuals"].to_list(),
    color=COLORS["slate"],
    alpha=0.55,
    linewidth=0,
)
# 显示文字：最小横截面规模（`{MIN_CROSS_SECTION}`）
ax.axhline(
    MIN_CROSS_SECTION,
    color=COLORS["amber"],
    linewidth=1.4,
    label=f"minimum cross-section ({MIN_CROSS_SECTION})",
)
# 显示文字：结算时点（UTC）
# 显示文字：特征齐备的永续合约数
ax.set(xlabel="Settlement (UTC)", ylabel="Perpetuals with a complete feature row", ylim=(0, None))
ax.legend(frameon=False, fontsize=7, loc="lower right")
# 显示文字：有两个时段的横截面规模低于本笔记本用于排序的下限
# 显示文字：两个验证折中每个结算时点有报价的合约数
add_message_title(
    ax,
    "The cross-section thins twice below the minimum this notebook ranks on",
    subtitle="Contracts quoted at each settlement of the two validation folds",
)
fig.tight_layout()
# 显示文字：填充区域表示两个验证折中每个结算时点有报价的合约数，水平线标出最小横截面规模。有两个时段低于这条线，各持续约一个月。
show_with_alt(
    fig,
    "Filled area of contracts quoted per settlement across both validation folds, with a "
    "horizontal line at the minimum cross-section. Two runs of about a month fall below it.",
)

# 显示文字：有 `{thin.height}` 个结算时点（共 `{cross_section.height}` 个）的合约数少于 `{MIN_CROSS_SECTION}`
print(f"{thin.height} of {cross_section.height} settlements carry fewer than {MIN_CROSS_SECTION}")
# 显示文字：最小横截面规模：`{cross_section['perpetuals'].min()}` 份永续合约
print(f"smallest cross-section: {cross_section['perpetuals'].min()} perpetuals")

# %% [markdown]
# <a id="3-can-each-feature-be-trusted-and-can-it-be-ranked"></a>
#
# ## 3. 每个特征是否可靠，能否用于排序？
#
# 这是两个不同的问题，本笔记本分别考察。
#
# **这一列是否可用？** 覆盖率是该特征有值的行数占总行数的比例。如果某列的覆盖率低于百分之九十，或者从头到尾只有一个取值，就判为不合格，并中止运行。停滞率指在同一合约的相邻记录中，当前行的值与上一行相同的比例。这里只报告停滞率，不将它作为硬性条件：费率档位和拟合得到的波动率参数本来就会持续一段时间，值重复是正常的，并非数据源未更新。
#
# **这一列能否给合约排序？** 下文使用的得分是对同一结算时点有报价的合约计算的*横截面*相关系数。如果在该时点所有合约的列值都相同，这一列就无法区分先后，无论它含有多少信息，都无法为它计算这样的相关系数。我们在此提前识别这些列，以免到后续计算失败时才发现，同时仍将它们保留在训练数据框中。

# %%
quality_rows = []
ordered = eval_panel.sort(["symbol", "timestamp"])
for feature in mds.feature_names:
    unchanged = ordered.select(
        (pl.col(feature) == pl.col(feature).shift(1).over("symbol")).sum()
    ).item()
    varying_dates = (
        eval_panel.group_by("timestamp")
        .agg(pl.col(feature).drop_nulls().n_unique().alias("n_unique"))
        .filter(pl.col("n_unique") >= 2)
        .height
    )
    quality_rows.append(
        {
            "feature": feature,
            "source": "temporal" if feature in temporal_cols else "financial",
            "coverage": 1 - eval_panel[feature].null_count() / len(eval_panel),
            "staleness": unchanged / max(len(eval_panel) - eval_panel["symbol"].n_unique(), 1),
            "overall_unique": eval_panel[feature].drop_nulls().n_unique(),
            "varying_date_fraction": varying_dates / eval_panel["timestamp"].n_unique(),
        }
    )

quality = pl.DataFrame(quality_rows).with_columns(
    ((pl.col("coverage") >= 0.90) & (pl.col("overall_unique") >= 2)).alias("quality_pass"),
    (pl.col("varying_date_fraction") > 0).alias("cross_sectionally_identifiable"),
)
assert quality.filter(~pl.col("quality_pass")).is_empty()
display(
    quality.group_by("source").agg(
        pl.len().alias("features"),
        pl.col("coverage").min().alias("minimum coverage"),
        pl.col("staleness").max().alias("maximum staleness"),
        pl.col("cross_sectionally_identifiable").sum().alias("rankable"),
    )
)

# %% [markdown]
# 不能用于排序的列反映的是整个市场的状态：按定义，一天中的结算时段和整个合约池的资金费离散程度在每个结算时点都各自只有一个值；笔记本 04 中的两个市场状态概率也是针对整个市场拟合的，并非按合约分别拟合。这些变量会影响对信号的解读，因此仍保留在训练数据框中，只是没有可报告的横截面得分。

# %%
not_rankable = quality.filter(~pl.col("cross_sectionally_identifiable"))["feature"].to_list()
# 显示文字：无法用于合约间排序的特征：`{', '.join(not_rankable)}`
print(f"cannot be ranked across contracts: {', '.join(not_rankable)}")

# %% [markdown]
# <a id="4-the-score-how-well-does-a-feature-rank-the-next-eight-hours"></a>
#
# ## 4. 评分：特征对合约未来八小时收益率的排序有多准？
#
# 在每个结算时点，先按特征值对合约排序，再按合约随后实现的收益率排序，然后计算两种排序的 Spearman 秩相关系数。这就是**信息系数**。我们有意把它定义为单个结算时点内的度量：它考察的是特征能否在*当下*选出表现更好的合约，而非特征是否随时间与市场同步变动。在每个结算时点重复计算即可得到一个序列，其均值就是该特征的总体得分。
#
# 对序列取均值只完成了一半。均值本身有标准误，而标准误的常规公式假设各结算时点相互独立。这里有两点需要权衡，它们对这一假设的影响方向相反。由于 `fwd_ret_8h` 恰好跨越一个结算间隔，相邻标签没有重叠，因此不会出现多日标签人为造成的持续性。但资金费每天结算三次，且多个特征均基于这一周期构建，因此可以预期，在一个资金费结算日的时间尺度上存在相关性。所以下文采用 **Newey-West** 标准误，将带宽设为一个资金费结算日，根据序列中实际存在的相关性加宽或收窄误差棒。

# %%
rankable = quality.filter(pl.col("cross_sectionally_identifiable"))["feature"].to_list()
partitions = eval_panel.partition_by("timestamp", as_dict=True, maintain_order=True)
ic_results = {}
ic_timeseries = {}

for feature in rankable:
    observations = []
    for key, group in partitions.items():
        values = group.select(feature, mds.label_col, "cv_fold").drop_nulls()
        if len(values) < MIN_CROSS_SECTION or values[feature].n_unique() < 2:
            continue
        ic, _ = spearmanr(values[feature].to_numpy(), values[mds.label_col].to_numpy())
        if np.isfinite(ic):
            timestamp = key[0] if isinstance(key, tuple) else key
            observations.append(
                {
                    "timestamp": timestamp,
                    "cv_fold": values["cv_fold"][0],
                    "ic": ic,
                    "n_obs": len(values),
                }
            )
    if len(observations) >= MIN_IC_PERIODS:
        series = pl.DataFrame(observations).sort("timestamp")
        ic_results[feature] = compute_ic_hac_stats(series["ic"].to_numpy(), maxlags=HAC_MAXLAGS)
        ic_timeseries[feature] = series

scored_lengths = [series.height for series in ic_timeseries.values()]
# 显示文字：有 `{len(ic_results)}` 个特征获得得分，共 `{len(mds.feature_names)}` 个特征
print(f"{len(ic_results)} of {len(mds.feature_names)} features carry a score")
# 显示文字：`{len(mds.feature_names) - len(rankable)}` 个特征无法用于合约间排序
print(f"  {len(mds.feature_names) - len(rankable)} cannot be ranked across contracts")
# 显示文字：`{len(rankable) - len(ic_results)}` 个特征可用于排序，但获得得分的结算时点太少
print(f"  {len(rankable) - len(ic_results)} were rankable but had too few scored settlements")
# 显示文字：每个特征参与评分的结算时点数：`{min(scored_lengths):,}` 至 `{max(scored_lengths):,}`，总计 `{eval_panel['timestamp'].n_unique():,}` 个时点
print(
    f"scored settlements per feature: {min(scored_lengths):,} to {max(scored_lengths):,} "
    f"of {eval_panel['timestamp'].n_unique():,}"
)

# %% [markdown]
# <a id="is-the-score-the-same-in-both-validation-years"></a>
#
# ### 两个验证年份的得分是否一致？
#
# 上文的均值合并了两折的数据。一个特征只在一年有效，另一年就失效，其均值也可能与一直有效的特征相同。只有分折查看，才能区分这两种情况。只有两折，谈不上概括分布，因此这里仅报告各折的平均得分与该特征总体得分的符号是否一致：两折都一致、仅一折一致，或两折都不一致。以特征*自身*的方向为参照，而非只看得分是否大于零，这一点很重要：能可靠地给合约反向排序的特征与能正向排序的特征同样稳定，只要允许模型反向交易，它也同样可用。

# %%
fold_stats = {}
for feature, series in ic_timeseries.items():
    per_fold = series.group_by("cv_fold").agg(pl.col("ic").mean()).sort("cv_fold")
    fold_ics = per_fold["ic"].to_list()
    overall_sign = np.sign(ic_results[feature]["mean_ic"])
    fold_stats[feature] = {
        "sign_consistency": float(np.mean([np.sign(value) == overall_sign for value in fold_ics])),
    }

stable_count = sum(stats["sign_consistency"] == 1.0 for stats in fold_stats.values())
# 显示文字：两个验证折中得分同号的特征数：`{stable_count}`，共 `{len(fold_stats)}` 个
print(f"same score sign in both validation folds: {stable_count} of {len(fold_stats)}")

# %% [markdown]
# <a id="the-score-series-before-it-is-reduced"></a>
#
# ### 汇总前的得分序列
#
# 后文的各项数值都是对上文得分序列的标量汇总，因此先画出序列本身。有两种模式只有在原序列中才能看出，后续汇总看不出来：一是得分只出现在某一段时期，此前和此后均为零；二是得分在两个验证年份之间变号。色带表示均值周围的 Newey-West 区间，它与下文的显著性检验由同一次函数调用得出，因此采用相同的带宽。
#
# 序列在哪里中断，图中的线就在哪里断开，具体是第 2 节指出的两个时段以及两折的交界处。若将断点连起来，就会让人误以为那些实际跳过的结算时点也参与了评分。

# %%
LEADING_FOR_SERIES = 3
ROLLING_BARS = 90  # 按每天结算三次计算，共三十天
eval_summary_ordering = sorted(ic_results, key=lambda name: -abs(ic_results[name]["mean_ic"]))
series_features = eval_summary_ordering[:LEADING_FOR_SERIES]


def contiguous_segments(series: pl.DataFrame) -> list[pl.DataFrame]:
    # 中文说明
    # 凡是跳过了至少一个结算时点，就在该处拆分得分序列。
    """Split a score series wherever it skips at least one settlement."""
    marked = series.sort("timestamp").with_columns(
        (pl.col("timestamp").diff() > timedelta(hours=BAR_HOURS))
        .fill_null(False)
        .cum_sum()
        .alias("_segment")
    )
    return [part.drop("_segment") for part in marked.partition_by("_segment", maintain_order=True)]


fig, axes = plt.subplots(
    len(series_features), 1, figsize=(10, 7), sharex=True, sharey=True, layout="tight"
)
for ax, feature in zip(axes, series_features, strict=True):
    stats = ic_results[feature]
    half_width = 1.96 * stats["hac_se"]
    for index, segment in enumerate(contiguous_segments(ic_timeseries[feature])):
        stamps = segment["timestamp"].to_list()
        ax.plot(stamps, segment["ic"].to_list(), color=COLORS["slate"], linewidth=0.4, alpha=0.5)
        # 显示文字：`{ROLLING_BARS}` 个结算时点的滚动均值
        ax.plot(
            stamps,
            segment["ic"].rolling_mean(ROLLING_BARS, min_samples=ROLLING_BARS).to_list(),
            color=COLORS["blue"],
            linewidth=1.3,
            label=f"{ROLLING_BARS}-settlement mean" if index == 0 else "_nolegend_",
        )
    ax.axhline(stats["mean_ic"], color=COLORS["amber"], linewidth=1.0, label="average")
    ax.axhspan(
        stats["mean_ic"] - half_width,
        stats["mean_ic"] + half_width,
        color=COLORS["amber"],
        alpha=0.25,
        lw=0,
    )
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.7, linestyle="--")
    ax.set_ylabel(feature, fontsize=7)
axes[0].legend(frameon=False, fontsize=6, ncols=2, loc="upper left")
# 显示文字：结算时点（UTC）
axes[-1].set_xlabel("Settlement (UTC)")
# 显示文字：单个结算时点的得分波幅远大于这些得分的均值幅度
# 显示文字：平均得分绝对值最大的三个特征；琥珀色带表示 Newey-West 区间
add_message_title(
    axes[0],
    "The score at one settlement swings far wider than the average it makes",
    subtitle="The three features with the largest average; amber band is the Newey-West interval",
)
fig.tight_layout()
# 显示文字：三个上下排列的子图各对应一个特征。灰线表示各结算时点的得分，蓝线表示滚动均值，琥珀色窄带围绕接近零的总体均值。
show_with_alt(
    fig,
    "Three stacked panels, one per feature, each showing the per-settlement score in grey, a "
    "rolling mean in blue, and a narrow amber band around the average near zero.",
)

# %% [markdown]
# <a id="fold-by-fold"></a>
#
# ### 逐折比较
#
# 将同一组证据分成两折来看。对每个特征，每个验证年份用一个点表示，合并均值用菱形标出。这样，如果两年的平均得分分处零点两侧，就能直接看出来，不会被一个均值掩盖。

# %%
FOLD_FEATURES_SHOWN = 12
fold_features = [name for name in eval_summary_ordering if name in fold_stats][:FOLD_FEATURES_SHOWN]
fig, ax = plt.subplots(figsize=(10, 6), layout="tight")
for row, feature in enumerate(reversed(fold_features)):
    per_fold = (
        ic_timeseries[feature].group_by("cv_fold").agg(pl.col("ic").mean()).sort("cv_fold")["ic"]
    ).to_list()
    # 显示文字：验证年份
    ax.scatter(
        per_fold,
        [row] * len(per_fold),
        color=COLORS["slate"],
        s=34,
        zorder=3,
        label="validation year" if row == 0 else "_nolegend_",
    )
    # 显示文字：合并均值
    ax.scatter(
        [ic_results[feature]["mean_ic"]],
        [row],
        color=COLORS["amber"],
        marker="D",
        s=44,
        zorder=4,
        label="pooled average" if row == 0 else "_nolegend_",
    )
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
ax.set_yticks(range(len(fold_features)))
ax.set_yticklabels(list(reversed(fold_features)), fontsize=7)
# 显示文字：单个验证年份内的平均得分
ax.set_xlabel("Average score within a validation year")
ax.legend(frameon=False, fontsize=7, loc="lower left")
# 显示文字：最强特征的得分在两个验证年份保持同号
# 显示文字：平均得分绝对值最大的 `{FOLD_FEATURES_SHOWN}` 个特征，每年用一个点表示
add_message_title(
    ax,
    "The strongest features keep their sign in both validation years",
    subtitle=f"The {FOLD_FEATURES_SHOWN} features with the largest average, one point per year",
)
fig.tight_layout()
# 显示文字：水平条带图展示最强的十二个特征各年的平均得分，菱形标出每个特征的合并均值。所有点都位于零点左侧。
show_with_alt(
    fig,
    "Horizontal strip plot of per-year average scores for the twelve strongest features, with a "
    "diamond marking each feature's pooled average. All points sit left of zero.",
)

# %% [markdown]
# <a id="5-paying-for-the-search"></a>
#
# ## 5. 搜索的代价
#
# 一共对四十个特征评分，因此即使仅凭偶然，其中最弱的特征也可能有约两个通过百分之五水平的显著性检验。**Benjamini-Hochberg** 程序控制的正是这个问题：它不再只问无关联时每个特征单独出现这种结果的可能性有多小，而是控制所有判为显著的结果中假阳性所占的比例，并根据同组检验的总数对每项检验进行校正。这里搜索的集合就是针对主标签考察的这四十个特征，这也是本次考察的全部范围。
#
# 下文的朴素检验计数和 Newey-West 检验计数分别根据各自的 t 统计量得出，都没有借用另一种检验的 p 值。

# %%
feature_names = list(ic_results)
hac_p_values = [ic_results[name]["p_value"] for name in feature_names]
naive_p_values = [2 * norm.sf(abs(ic_results[name]["naive_t_stat"])) for name in feature_names]
fdr_result = benjamini_hochberg_fdr(hac_p_values, alpha=0.05, return_details=True)

eval_summary = pl.DataFrame(
    {
        "feature": feature_names,
        "source": ["temporal" if name in temporal_cols else "financial" for name in feature_names],
        "mean_ic": [ic_results[name]["mean_ic"] for name in feature_names],
        "hac_t": [ic_results[name]["t_stat"] for name in feature_names],
        "hac_p": hac_p_values,
        "naive_t": [ic_results[name]["naive_t_stat"] for name in feature_names],
        "naive_p": naive_p_values,
        "fdr_p": list(fdr_result["adjusted_p_values"]),
        "fdr_sig": list(fdr_result["rejected"]),
    }
).sort(pl.col("mean_ic").abs(), descending=True)

n_naive = sum(value < 0.05 for value in naive_p_values)
n_hac = sum(value < 0.05 for value in hac_p_values)
n_fdr = int(fdr_result["n_rejected"])
leading = eval_summary.row(0, named=True)
# 显示文字：在 5% 水平上显著的特征数：朴素检验 `{n_naive}`，Newey-West 检验 `{n_hac}`，BH 校正后 `{n_fdr}`
print(f"significant at 5%: naive {n_naive}, Newey-West {n_hac}, after BH correction {n_fdr}")
# 显示文字：绝对值最大的平均得分为 `{leading['mean_ic']:.3f}`，对应特征 `{leading['feature']}`
print(f"largest average score: {leading['mean_ic']:.3f} on {leading['feature']}")

# %% [markdown]
# <a id="sign-first-then-magnitude"></a>
#
# ### 先看符号，再看大小
#
# 下图按得分绝对值排序，因此很容易忽略所有得分都同号。最强的特征无一例外都得**负分**：溢价高、支付的资金费高或波动最剧烈的合约，随后八小时的收益率反而*更低*。这与交易拥挤所预示的方向一致，因为高溢价正是多头为持有已经很受追捧的头寸而付出的代价。这也意味着，使用这些特征的模型必须能够依据信号卖出相应合约；如果只按得分的绝对值给特征排序，就会完全掩盖这一点。

# %%
top_ic = eval_summary.head(20).sort("mean_ic")
fig, ax = plt.subplots(figsize=(10, 7), layout="tight")
bar_colors = [COLORS["blue"] if value else COLORS["amber"] for value in top_ic["fdr_sig"]]
ax.barh(top_ic["feature"].to_list(), top_ic["mean_ic"].to_list(), color=bar_colors)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
# 显示文字：各验证折合并后的平均得分
ax.set(xlabel="Average score across the validation folds", ylabel="Feature")
handles = [
    plt.Rectangle((0, 0), 1, 1, color=COLORS["blue"]),
    plt.Rectangle((0, 0), 1, 1, color=COLORS["amber"]),
]
ax.legend(
    handles,
    ["clears the correction", "does not clear it"],
    frameon=False,
    fontsize=7,
    loc="upper left",
)
# 显示文字：最强的二十个特征全部得负分
add_message_title(ax, "Every one of the twenty strongest features scores negative")
fig.tight_layout()
# 显示文字：水平条形表示绝对值最大的二十个平均得分，全部从零点向左延伸，颜色区分特征在多重检验校正后是否仍然显著。
show_with_alt(
    fig,
    "Horizontal bars of the twenty largest average scores, all extending left of zero, coloured "
    "by whether the feature clears the multiple-testing correction.",
)

# %% [markdown]
# <a id="what-the-correction-for-dependence-costs-or-pays"></a>
#
# ### 校正序列相关性会削弱还是增强显著性？
#
# 以两种 t 统计量为横纵坐标作图，可以看出采用 Newey-West 标准误对每个特征有何影响。对角线上的点不受影响。在这个象限中，对角线下方的点表示相应特征经校正后显著性反而*增强*了：得分序列在资金费结算周期上呈负相关，因此将各结算时点视为相互独立，低估了均值的精度，而非高估。校正带来的变化很小，这符合标签互不重叠时的预期。

# %%
limit = 1.1 * max(eval_summary["naive_t"].abs().max(), eval_summary["hac_t"].abs().max())
fig, ax = plt.subplots(figsize=(7, 7), layout="tight")
ax.scatter(
    eval_summary["naive_t"].to_list(),
    eval_summary["hac_t"].to_list(),
    color=[COLORS["blue"] if value else COLORS["amber"] for value in eval_summary["fdr_sig"]],
    alpha=0.8,
)
ax.plot([-limit, limit], [-limit, limit], color=COLORS["neutral"], linestyle="--")
# 显示文字：假设各结算时点相互独立时的 t 统计量
# 显示文字：经序列相关性校正的 t 统计量
ax.set(
    xlabel="t-statistic treating settlements as independent",
    ylabel="t-statistic corrected for dependence",
    xlim=(-limit, limit),
    ylim=(-limit, limit),
)
ax.set_aspect("equal", adjustable="box")
# 显示文字：校正资金费结算周期上的相关性后，最强特征的显著性进一步增强
add_message_title(ax, "Correcting for funding-cycle dependence strengthens the strongest")
fig.tight_layout()
# 显示文字：以校正前后的 t 统计量为横纵坐标的散点图，对角线为参考线。负值中绝对值最大的点略低于对角线。
show_with_alt(
    fig,
    "Scatter of corrected against uncorrected t-statistics with a diagonal reference line. The "
    "largest negative points sit slightly below the diagonal.",
)

# %% [markdown] tags=["results"]
# **44** 个特征中有 **40** 个获得得分。其余四个特征在同一结算时点对整个横截面都取相同的值，无法用于排序。两个验证年份共有 **2,189** 个结算时点，其中 **186** 个时点的合约数不足十份，因此每个特征的得分最多依据 **2,003** 个时点计算。40 个特征中，有 **30** 个在 Benjamini-Hochberg 校正后仍然显著，有 **34** 个在两个验证年份的得分保持同号。绝对值最大的平均得分为 **-0.041**，对应特征为 `price_vol_7d`。

# %% [markdown]
# <a id="6-is-the-relationship-shaped-like-a-ranking"></a>
#
# ## 6. 收益率是否随特征排名有序变化？
#
# 无论效应集中在两端，还是均匀分布在中间各档，得到的秩相关系数都可能相同。但对于做多一端、做空另一端的策略，效应分布在哪里至关重要。因此，在每个结算时点，我们按特征值将合约均分为五组，再对每组的收益率在所有结算时点上取均值。
#
# 分组边界完全由该结算时点有报价的合约决定，因此这项诊断与相应的得分回答同一个问题：就眼下能看到的合约而言，最高组的表现是否胜过最低组？
#
# 有两类结算时点不参与计算。要让分组收益图和得分具有一致的含义，两者排除的时点也必须一致。第一类是横截面规模低于下限的时点，处理方式与第 4 节完全相同。这样，分组收益图与得分使用的就是同一组结算时点，而不只是两组大致重合的时点。第二类是特征的不同取值数少于组数的时点，根本无法分成五组。像费率档位这样只有两个取值的特征，在每个结算时点都会遇到这种情况：取值相同的合约排名也相同，所以会归入同一组，原本的五组最终只剩两组。这类特征既没有分组收益图，也没有 `monotonicity` 值。
#
# 每组收益率要取两次均值：先在一个结算时点对组内合约取均值，再对各结算时点取均值。因此，有十九份合约报价的时点只计一次，有十份合约报价的时点也计一次。这正是每次结算都再平衡的投资组合所获得的收益率，也是相应得分本来就采用的计算单位，因此两者对样本的加权方式一致。若直接对所有合约在各结算时点的观测值一次取均值，分组收益图就会由合约最多的时点主导，而图上却看不出这样做的痕迹：五个条形照样会出现，也照样会有一个 `monotonicity` 值。
#
# 图中同时绘出每组的均值和中位数。均值代表持有组内所有合约的投资组合所获得的收益率，中位数代表典型合约最终实现的收益率。加密货币的八小时收益率具有厚尾，因此两者显示的方向可能相反。遇到这种情况，秩相关得分与中位数的方向一致，因为两者都不考虑极端值究竟有多极端，而均值捕捉到的恰恰是这一点。写入台账的 `monotonicity` 列根据各组均值计算，与其他八个案例的做法一致。
#
# 本图按得分选取特征，遇到与已绘特征的得分序列完全相同的特征就跳过。有四个溢价特征在每个结算时点对合约给出的排序都相同，因此全部画出就等于把同一张图重复四遍。第 7 节将再讨论这一点。

# %%
FEATURES_SHAPED = 6


shape_features: list[str] = []
quantile_profiles = {}
monotonicity = {}
too_coarse: list[str] = []
for candidate in eval_summary.filter(pl.col("fdr_sig"))["feature"].to_list():
    if any(
        ic_timeseries[candidate].height == ic_timeseries[chosen].height
        and np.allclose(ic_timeseries[candidate]["ic"], ic_timeseries[chosen]["ic"])
        for chosen in shape_features
    ):
        continue
    profile = quantile_profile(
        eval_panel,
        candidate,
        mds.label_col,
        date_col="timestamp",
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_CROSS_SECTION,
    )
    if profile is None:
        too_coarse.append(candidate)
        continue
    shape_features.append(candidate)
    quantile_profiles[candidate] = {
        "mean": profile.means,
        "median": profile.medians,
        "settlements": (profile.periods_used, profile.periods_available),
    }
    monotonicity[candidate] = profile.monotonicity
    if len(shape_features) == FEATURES_SHAPED:
        break

# 显示文字：已为 `{len(shape_features)}` 个得分序列各不相同的特征绘制分组收益图
print(f"profiles built for {len(shape_features)} features with distinct score series")
for feature in shape_features:
    used, available = quantile_profiles[feature]["settlements"]
    # 显示文字：`{feature}`：在 `{available:,}` 个结算时点中，有 `{used:,}` 个时点的合约按该特征分成了 `{N_QUANTILES}` 组
    print(f"  {feature}: {used:,} of {available:,} settlements split {N_QUANTILES} ways")
if too_coarse:
    # 显示文字：以下特征在所有结算时点的不同取值都太少，无法分组：`{', '.join(too_coarse)}`
    print(f"too few distinct values to split at any settlement: {', '.join(too_coarse)}")

# %%
fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, layout="tight")
for ax, feature in zip(axes.flat, shape_features, strict=False):
    profile = quantile_profiles[feature]
    bins = range(1, len(profile["mean"]) + 1)
    # 显示文字：组内均值
    ax.bar(bins, profile["mean"], color=COLORS["blue"], label="group average")
    # 显示文字：组内中位数
    ax.plot(
        bins,
        profile["median"],
        color=COLORS["amber"],
        marker="o",
        markersize=3,
        label="group median",
    )
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.7)
    ax.set_title(feature, fontsize=9)
    # 显示文字：未来八小时收益率
    ax.set_ylabel("Forward eight-hour return")
for ax in axes[-1]:
    # 显示文字：分组（同一结算时点内按特征值从低到高排列）
    ax.set_xlabel("Group, lowest to highest within a settlement")
axes.flat[0].legend(frameon=False, fontsize=7)
for ax in axes.flat[len(shape_features) :]:
    ax.set_visible(False)
# 显示文字：当均值与中位数的方向不一致时，得分方向与中位数一致
fig.suptitle(
    "Where the average and the median disagree, the score follows the median",
    x=0.06,
    ha="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
fig.tight_layout(rect=(0, 0, 1, 0.95))
# 显示文字：六个子图各对应一个特征。每幅图中，五个条形表示五组各自的平均收益率，琥珀色折线表示这五组各自的收益率中位数。
show_with_alt(
    fig,
    "Six small panels, one per feature, each with five bars for the group average return and an "
    "amber line for the group median across the same five groups.",
)

# %% [markdown]
# <a id="7-which-features-are-the-same-evidence-twice"></a>
#
# ## 7. 哪些特征重复提供了同一份证据？
#
# 四十个得分并不代表四十份独立证据。在相互重叠的窗口上用同一输入构建的特征往往同步变动，线性模型即使同时获得两个这样的特征，也无法区分它们各自的贡献。下文在约两百个结算时点的样本上计算两两秩相关系数。这个样本足以给特征对排序，计算开销也足够低，可以遍历所有特征对。判定一对特征冗余所用的相关系数阈值，与笔记本 03 切分冗余树所用的阈值相同，直接从配置中读取，无需重新输入。
#
# 每个特征还归属于一个**特征族**，即在同一假设下从同一输入构建的一组特征。特征族登记表保存在 `config/setup.yaml` 中，笔记本 03 依据该表为特征归类，本笔记本沿用同一份表，不再重新定义。笔记本 04 生成的两个特征族在此另外加入，因为它们是模型的输出，并非直接从价格和资金费记录构建而来。

# %%
families = dict(assign_families(financial_cols, FAMILY_REGISTER))
families.update(
    {name: "temporal_volatility" for name in temporal_cols if name.startswith("garch_")}
)
families.update({name: "temporal_regime" for name in temporal_cols if name.startswith("hmm_")})
assert set(families) == set(mds.feature_names)
display(
    pl.DataFrame({"feature": list(families), "family": list(families.values())})
    .group_by("family")
    .agg(pl.len().alias("features"))
    .sort("family")
)

# %%
sample_dates = (
    eval_panel["timestamp"]
    .unique()
    .sort()
    .gather_every(max(1, eval_panel["timestamp"].n_unique() // 200))
)
# 这里使用 `implode`，是因为 Polars 已弃用将 `is_in` 直接用于相同数据类型的 Series 的写法。这种写法有歧义，无法区分“这个值是否属于那些值”与逐元素比较。
# 将 Series 聚合为列表就明确了这里要做的是成员判断。已验证选中的行相同。
correlation_sample = eval_panel.filter(pl.col("timestamp").is_in(sample_dates.implode()))
high_corr_pairs = []
for left_idx, left in enumerate(rankable):
    for right in rankable[left_idx + 1 :]:
        pair = correlation_sample.select(left, right).drop_nulls()
        if len(pair) < MIN_IC_PERIODS:
            continue
        correlation = float(spearmanr(pair[left].to_numpy(), pair[right].to_numpy()).statistic)
        if np.isfinite(correlation) and abs(correlation) > REDUNDANCY_CUT:
            high_corr_pairs.append((left, right, correlation))

high_corr_pairs.sort(key=lambda item: abs(item[2]), reverse=True)
# 显示文字：`{len(high_corr_pairs)}` 对特征的相关系数绝对值超过 `{REDUNDANCY_CUT:.2f}`
print(f"{len(high_corr_pairs)} pairs correlate above {REDUNDANCY_CUT:.2f} in absolute value")
# 显示文字：基于抽取的 `{len(sample_dates)}` 个结算时点计算
print(f"measured on {len(sample_dates)} sampled settlements")

# %%
pair_plot = high_corr_pairs[:20][::-1]
pair_labels = [f"{left} / {right}" for left, right, _ in pair_plot]
pair_values = [value for _, _, value in pair_plot]
fig, ax = plt.subplots(figsize=(11, 8), layout="tight")
ax.barh(
    pair_labels,
    pair_values,
    color=[COLORS["blue"] if value >= 0 else COLORS["amber"] for value in pair_values],
)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
ax.axvline(REDUNDANCY_CUT, color=COLORS["amber"], linewidth=1.0, linestyle="--")
ax.axvline(-REDUNDANCY_CUT, color=COLORS["amber"], linewidth=1.0, linestyle="--")
# 显示文字：在抽样结算时点上计算的秩相关系数
# 显示文字：特征对
ax.set(xlabel="Rank correlation over sampled settlements", ylabel="Feature pair", xlim=(-1, 1))
# 显示文字：相关性最强的特征对几乎完全重复
# 显示文字：虚线标出本案例设定的冗余阈值
add_message_title(
    ax,
    "The strongest pairs are near-duplicates, not merely related",
    subtitle="Dashed lines mark the redundancy threshold the case study declares",
)
fig.tight_layout()
# 显示文字：横向条形图展示了相关性最强的二十对特征。其相关系数均为正且接近一，虚线标出了预设的冗余阈值。
show_with_alt(
    fig,
    "Horizontal bars of the twenty most strongly correlated feature pairs, all positive and "
    "close to one, with dashed lines at the declared redundancy threshold.",
)

# %% [markdown]
# 汇总各结算时点后计算两两相关系数，会低估最典型情形下的冗余程度。四个溢价特征——溢价水平、其横截面排名、其相对横截面中位数的偏差和其横截面 z 分数——在*同一结算时点内*都是同一个量的严格递增函数。因此，在每个结算时点，这四个特征给出的合约排序相同，得分也相同，合起来只提供一条证据。只是因为映射关系随结算时点而异，汇总后的相关系数才小于一。第 5 节核算搜索规模时将它们计为四个特征，这种处理偏保守，方向是恰当的。

# %%
identical_groups: dict[str, list[str]] = {}
for feature in eval_summary_ordering:
    for representative, members in identical_groups.items():
        if ic_timeseries[feature].height == ic_timeseries[representative].height and np.allclose(
            ic_timeseries[feature]["ic"], ic_timeseries[representative]["ic"]
        ):
            members.append(feature)
            break
    else:
        identical_groups[feature] = [feature]
display(
    pl.DataFrame(
        [
            {"features carrying one ordering": ", ".join(members), "count": len(members)}
            for members in identical_groups.values()
            if len(members) > 1
        ]
    )
)

# %% [markdown]
# <a id="8-the-ledger"></a>
#
# ## 8. 特征评估台账
#
# 每个特征的判定及其依据都写入 `evaluation/triage_ledger.parquet`。第 20 章一次性读取九个案例研究各自的这份文件，并据此进行比较。
#
# 规则设有两条可得到 `PROCEED` 判定的路径，各自回答不同的问题。第一条是**确认**路径：按搜索规模校正后，特征得分仍然显著，因此该得分不太可能仅仅是考察了四十个特征后偶然出现的结果。第二条是**探索**路径：特征得分在两个验证年份中符号一致，且平均得分的绝对值达到本笔记本开头打印的探索阈值。这个阈值依据经验判断设定，并非统计推断的结果。横截面较小时，几乎没有特征能通过校正后的显著性检验。设置这个阈值，是为了让下一阶段仍有特征可供建模。阈值比这里最强得分的绝对值低一个数量级，又比那些与零难以区分的得分的绝对值高一个数量级。通过探索路径晋级的特征尚未得到确认。台账的 `note` 列记录了判定所依据的路径，读者可以据此区分两种情形。
#
# `REVISE` 不代表否决。它表示单独考察这个特征时，没有证据表明它具有预测作用。对于条件变量，这是预期的结果，因为它的作用是改变另一个特征的解读方式。
#
# 本书规则定义的第三种结果 `STOP` 适用于数据列不可信的特征。本台账中没有这种结果，因为第 3 节的完整性检查一旦发现这样的列，就会抛出异常，阻止其进入这一步。
#
# 这三种判定都不会筛除特征。建模笔记本使用全部四十四个特征进行训练。如果在这一步选择特征，就会用同一批验证年份先选择特征、再给模型评分，验证结果也就失去了意义。


# %%
def assign_triage(feature: str, quality_row: dict, result: dict | None) -> tuple[str, str]:
    # 中文说明
    # 应用本书的特征分级规则，同时保持模型输入约定不变。
    """Apply the book's triage rule without changing the model input contract."""
    if not quality_row["quality_pass"]:
        return "STOP", "quality_failure"
    if result is None:
        return "REVISE", "conditioning_not_cross_sectional"
    is_fdr = bool(fdr_lookup[feature]["fdr_sig"])
    stable = fold_stats[feature]["sign_consistency"] == 1.0
    above_threshold = abs(result["mean_ic"]) >= IC_THRESHOLD
    if is_fdr:
        return "PROCEED", "fdr_significant"
    if stable and above_threshold:
        return "PROCEED", "stable_above_threshold"
    return "REVISE", "weak_univariate"


# %%
fdr_lookup = {row["feature"]: row for row in eval_summary.to_dicts()}
ledger_rows = []
for feature in mds.feature_names:
    quality_row = quality.filter(pl.col("feature") == feature).row(0, named=True)
    result = ic_results.get(feature)
    decision, note = assign_triage(feature, quality_row, result)
    ledger_rows.append(
        {
            "feature": feature,
            "family": families[feature],
            "source": quality_row["source"],
            "mean_ic": None if result is None else result["mean_ic"],
            "hac_t": None if result is None else result["t_stat"],
            "fdr_p": None if result is None else fdr_lookup[feature]["fdr_p"],
            "sign_consistency": None if result is None else fold_stats[feature]["sign_consistency"],
            "monotonicity": monotonicity.get(feature),
            "coverage": quality_row["coverage"],
            "staleness": quality_row["staleness"],
            "decision": decision,
            "note": note,
        }
    )

triage_ledger = pl.DataFrame(ledger_rows)
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")
display(triage_ledger.group_by("decision", "note").len().sort("decision", "note"))

# %%
ic_ts_all = pl.concat(
    [
        series.with_columns(pl.lit(feature).alias("feature"))
        for feature, series in ic_timeseries.items()
    ]
)
ic_ts_all.write_parquet(EVAL_DIR / "ic_timeseries.parquet")
# 显示文字：特征评估台账：`{len(triage_ledger)}` 个特征
print(f"triage ledger: {len(triage_ledger)} features")
# 显示文字：得分序列：`{len(ic_ts_all):,}` 个特征与结算时点的组合
print(f"score series: {len(ic_ts_all):,} feature-settlements")

# %% [markdown] tags=["results"]
# 台账将 **32** 个特征记为 `PROCEED`，将 **12** 个记为 `REVISE`。32 个晋级特征中，**30** 个在按搜索规模校正后仍然显著，另外 **2** 个通过探索路径晋级。12 个特征中，有 **4** 个描述整个市场，在横截面上没有得分。**45** 对特征的相关系数绝对值超过 **0.70**，而 **4** 个溢价特征给出的合约排序完全相同。因此，这四十四列所提供的不同证据远少于四十四条。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **按策略使用特征的方式给特征评分。** 策略在每个结算时点对合约进行相对排序，因此评分时先计算该时点合约之间的横截面秩相关系数，再对各结算时点的结果取平均。以此为基础的各项诊断，包括分组收益分析和冗余检查，也遵循同一思路。这样，三者回答的是同一个问题，而非碰巧得出一致答案的三个问题。
# 2. **按交叉验证的各折构建评估数据集，而非按日历划分。** 如果特征本身是逐折拟合得到的，那么一行数据只有在用它做测试的那一折中才属于样本外数据。在所有折中都使用某一折生成的特征列，会在不知不觉中用模型自己的训练数据给它评分。
# 3. **误差条是估计结果的一部分。** 计算得分序列的均值很容易。真正的问题是，各结算时点是否足够独立，可以按独立观测来估计均值的误差。要回答这个问题，必须考察序列中实际存在的依赖关系，不能直接假定各时点相互独立。
# 4. **按搜索规模进行校正，并说明搜索规模。** 如果不说明考察过多少个候选特征，就无法解读显著性结论。如果几个看似不同的特征产生相同的排序，那么得到评分的特征数便不等于实际搜索过的不同排序数。
# 5. **特征筛查不等于特征选择。** 台账用于记录评估结果。将筛查与选择分开，是为了避免先依据验证结果筛选训练矩阵的列，再用同一批验证年份评估模型。
#
# **已知局限**
#
# - 单变量筛查无法发现交互作用。某个特征若仅在一种市场状态下有效，或只有与另一个特征结合时才有效，在这里的得分会接近零，但它仍可能有用。第 11 章和第 12 章将作出最终判断。
# - 两折足以区分“两次都有效”和“仅一次有效”，却不足以刻画分布。对两个数计算四分位距没有实际意义。
# - 只有在至少十份合约同时有报价的结算时点才计算得分，因此有两段各约一个月的时期被排除在外。这两段时期发生的情况都没有反映在这里的任何数字中。
# - 本笔记本没有证明任何特征可以用于实际交易。对于这里观察到的得分水平，只有在考虑交易成本、头寸规模和换手后仍能获利，信号才有交易价值。这些问题将在回测笔记本中讨论。
#
# **下一步**：[`06_linear`](06_linear.ipynb) 使用包含全部四十四列的数据集拟合第一批模型。
