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
# <a id="etfs-model-based-features"></a>
#
# # ETF：基于模型的特征
#
# `03_financial_features` 的特征由历史日线直接算出：无论谁计算，21 日收益都是对相同二十二个价格应用同一公式。本篇不同。每个特征都是统计模型的输出，模型参数本身也从日线估计，因此模型训练使用了哪段历史，就成为决定特征知道什么的一部分。本篇拟合三类模型并写出推断结果。
#
# - 对美国股票宽基市场拟合**隐马尔可夫模型**，推断每个交易日是平静还是承压。
# - 对十只参考 ETF 的价格序列进行**分数阶差分**，滤去足够的趋势以获得统计平稳性，同时保留部分长期记忆。
# - 为每只 ETF 拟合 **GARCH(1,1)** 波动率模型，根据截至当时的走势推断各日波动率。
#
# 每个模型都按**重新拟合日程**估计：先积累一段预热数据，使用截至当时的全部观测拟合，应用于之后的交易日直至下次拟合，再重复到历史末端。并非每个交叉验证折拟合一次。这样，每只 ETF 每日只有一个值，无论后续笔记本用哪个折读取它都一样。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本篇后，你将能够：
#
# - 解释即使特征公式只向后看，已拟合模型生成的特征仍可能泄露未来，并指出两条泄漏途径。
# - 按日程重新估计模型，确保每个输出值背后的参数只用早于该值的观测拟合。
# - 说明预热的代价：历史开头尚无拟合可用，因而没有输出，并如实报告这些日期。
# - 让隐马尔可夫模型沿序列向前递推，使某个交易日的状态仅依赖当日及之前的数据。
# - 使用分数阶差分变换价格序列，并以统计检验判断结果是否足够平稳，可用作模型输入。
# - 在留出边界冻结参数，使留出期内的值由该期内数据及完全在期前估计的系数共同计算。
# - 验证删除较晚观测不会改变更早的特征值；以上设计均服务于这一性质。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 9 章介绍分数阶差分、波动率模型及市场状态特征。本阶段须满足第 9 章提出的要求：估计值只能使用决策时可得的信息生成，按照前滚协议重新估计，并与所产生的特征共同进行版本管理。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - [`02_labels`](02_labels.ipynb) 写出远期收益文件。本篇最后读取主标签，测量新特征能否对收益排序。
# - [`03_financial_features`](03_financial_features.ipynb) 写出直接用公式计算的特征。第 11 章会把两张表连接起来，这两本笔记本互不读取对方输出。

# %%
# 中文说明
# ETF：由前滚隐马尔可夫模型、分数阶差分与 GARCH 构建基于模型的特征。
"""ETFs: model-based features from a walk-forward HMM, fractional differencing and GARCH."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import yaml
from arch import arch_model
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr, robust_ic
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.engineer.features.fdiff import ffdiff
from statsmodels.tsa.stattools import adfuller

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.artifact_quality import (
    MissingExpectation,
    explain_column_gaps,
    label_universe,
    quality_report,
    render_column_gaps,
    render_quality_report,
)
from case_studies.utils.cv_window import (
    configured_labels,
    modeling_fold_boundaries,
)
from case_studies.utils.temporal import (
    filtered_state_probs,
    fit_hmm_restarts,
    garch11_conditional_volatility,
    refit_boundaries,
    sort_states_by_variance,
    walk_forward_feature,
    write_model_based,
)
from data import load_etfs
from utils.cv_splits import generate_cv_splits, load_evaluation_config
from utils.modeling import resolve_label_buffer, resolve_label_horizon
from utils.paths import REPO_ROOT, display_path, get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
# 正式运行的默认值。精简的持续集成运行通过 Papermill 覆盖这些设置。
CASE_STUDY_ID = "etfs"
SEED = 42
MAX_SYMBOLS = 0
# 估计日程在 `config/setup.yaml` 定义，因为估计窗口属于特征定义的一部分。此处的零表示“使用配置声明的数值”，正式运行采用这个约定。精简运行可覆盖这里的设置，无需改案例配置，下方单元会打印最终实际使用的值。
HMM_RESTARTS = 0
HMM_BURNIN = 0
HMM_REFIT_EVERY = 0
GARCH_BURNIN = 0
GARCH_REFIT_EVERY = 0

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 下方决定估计窗口、边界或期限的设置均从本案例的 `setup.yaml` 读取，修改配置就会相应改变本篇的计算。

# %%
set_global_seeds(SEED)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
LABELS_DIR = CASE_DIR / "labels"
FEATURES_DIR = CASE_DIR / "features"

PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
LABEL_HORIZON = resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
LABEL_HORIZON_DAYS = int(str(LABEL_HORIZON).rstrip("Dd"))

# HMM 同时读取收益和已实现波动率序列。它采用本案例所声明的最短波动率窗口，使状态模型及阶段 03 的波动率特征描述相同长度的市场历史。
VOL_WINDOW = min(SETUP["features"]["windows"]["volatility"])

# 策略持有过的最大篮子。若有报价的标的数不足该数量，计算的秩相关不能衡量策略有能力交易的排序，因此末尾评估会去掉这些交易日。
MIN_CROSS_SECTION = max(SETUP["backtest"]["sweep"]["top_k_grid"][PRIMARY_LABEL])

# 对系数序列的序列依赖修正使用直到标签期限的滞后项，因此序列至少要有该期限数倍的长度，修正才有意义。
MIN_IC_SESSIONS = 3 * LABEL_HORIZON_DAYS

_SCHEDULE = SETUP["model_based"]
STATE_COUNT = int(_SCHEDULE["hmm"]["n_states"])
N_RESTARTS = int(HMM_RESTARTS or _SCHEDULE["hmm"]["n_restarts"])
HMM_BURNIN_SESSIONS = int(HMM_BURNIN or _SCHEDULE["hmm"]["burnin"])
HMM_REFIT_SESSIONS = int(HMM_REFIT_EVERY or _SCHEDULE["hmm"]["refit_every"])
GARCH_BURNIN_SESSIONS = int(GARCH_BURNIN or _SCHEDULE["garch"]["burnin"])
GARCH_REFIT_SESSIONS = int(GARCH_REFIT_EVERY or _SCHEDULE["garch"]["refit_every"])

EVAL_CONFIG = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = str(EVAL_CONFIG["holdout_start"])
HOLDOUT_END = str(EVAL_CONFIG["holdout_end"])

# 显示文字：目标：`{PRIMARY_LABEL}`，收益在记录日之后 `{LABEL_HORIZON_DAYS}` 个交易日才完全实现。
print(
    f"Target: {PRIMARY_LABEL}, a return realized {LABEL_HORIZON_DAYS} trading sessions after the "
    "session it is attached to."
)
# 显示文字：状态模型读取 `{VOL_WINDOW}` 日已实现波动率，这是本案例声明的最短波动率窗口。
print(
    f"Regime model reads {VOL_WINDOW}-session realized volatility, the shortest volatility "
    "window this case study declares."
)
# 显示文字：`{HOLDOUT_START}` 之前的交易日可用于开发。`{HOLDOUT_START}` 至 `{HOLDOUT_END}` 为留出期，这段数据只在本案例最后一本笔记本中读取一次。
print(
    f"Sessions before {HOLDOUT_START} are available for development; {HOLDOUT_START} to "
    f"{HOLDOUT_END} is the holdout and is read once, in the final notebook of the case study."
)
# 显示文字：一个验证日至少要有 `{MIN_CROSS_SECTION}` 只 ETF 报价才能评分，即策略持有的最大篮子规模；这样的日期至少要有 `{MIN_IC_SESSIONS}` 个，才会对其系数进行序列依赖修正。
print(
    f"A validation session needs at least {MIN_CROSS_SECTION} ETFs quoting to be scored - the "
    f"largest basket the strategy holds - and at least {MIN_IC_SESSIONS} such sessions before "
    "the coefficient across them is corrected for serial dependence."
)
# 显示文字：状态模型：先在市场序列上预热 `{HMM_BURNIN_SESSIONS}` 个交易日，此后每 `{HMM_REFIT_SESSIONS}` 个交易日重新拟合，每次用 `{N_RESTARTS}` 个起始点。
print(
    f"Regime model: {HMM_BURNIN_SESSIONS} sessions of burn-in, then refitted every "
    f"{HMM_REFIT_SESSIONS} from {N_RESTARTS} starting points, on the market series."
)
# 显示文字：波动率模型：每只 ETF 先预热 `{GARCH_BURNIN_SESSIONS}` 个交易日，随后每 `{GARCH_REFIT_SESSIONS}` 个交易日重新拟合。
print(
    f"Volatility model: {GARCH_BURNIN_SESSIONS} sessions of burn-in per ETF, then refitted "
    f"every {GARCH_REFIT_SESSIONS}."
)

# %% [markdown]
# <a id="a-why-a-fitted-feature-is-different"></a>
#
# ## A. 为什么已拟合模型生成的特征有所不同
#
# 通常的金融特征是历史日线的函数。例如周二计算 21 日收益，与当时就在那个周二计算会得到同一数字，因为运算只回看历史。
#
# 模型特征则是*从日线估计的参数*的函数，未来信息因此还可以通过另一条途径进入看似只向后看的数值。要同时满足两个条件：
#
# **参数必须取自待生成数值之前的历史。** 如果在整个历史上只拟合一次波动率模型，系数会看过样本里的每次崩盘。把它应用于 2008 年，得到的 2008 年波动率也部分含有对 2020 年的记忆。公式并未向前看，偷看未来的是系数。
#
# 本篇曾错误地以为，在交叉验证折内拟合就足够了。折模型用整段训练窗口估计参数，然后**从同一窗口的起点**向前递推；这样早期训练行的参数包含后来数年的数据，而验证行的参数只使用其过去。下游模型实际在一种版本的特征列上训练，却在另一种版本上评分。程序不会报错：同一折内各行彼此一致，产物中也根本没有记录估计窗口。
#
# 解决办法是设定**重新拟合日程**。先预热，在截至该时点的全部历史上拟合，用这组参数为随后的交易日输出特征；到下个重估日，再用截至*新时点*的数据拟合，依此推进。任何位置的观测都不会参与拟合描述其自身的参数。这样做有两项代价，下文会如实展示：预热期完全没有输出，且随着序列推进参数会变化，第 D 节将衡量变化幅度。
#
# **推断本身也必须限于过去。** 这一点更易忽略，因为即使参数估计正确，推断仍可能泄漏。参数固定后，多数此类模型有两种处理方式。*滤波*在每个交易日只根据当日及过去给出判断。*平滑*则根据完整序列判断，因此看到 2020 年后，会修订对 2008 年的回答。二者都是合理的统计量，平滑事后描述通常更准确，但身处 2008 年时只有滤波结果可得，因此只能使用当时可得的滤波值作特征。
#
# 两类泄漏都可归结为同一项可检验性质，第 E 节会实际测试：**删除某个交易日之后的观测，不应改变该日的特征值。**

# %% [markdown]
# <a id="the-data-these-models-run-on"></a>
#
# ### 这些模型使用哪些数据
#
# 拟合前先看面板。标的池有一百只交易所交易基金，覆盖多元化投资者可通过 ETF 获得敞口的资产类别。下载配置将它们分为九类，下表列出各类及磁盘上实际拥有的历史。
#
# 其中两个性质会影响后文。面板**不平衡**：多只基金在样本开始后才成立，因此有报价的基金数随时间增加。每只基金还要用自己的历史完成波动率模型预热，所以上市较晚的基金头两年没有条件波动率。各类别的**规模也不相等**：超过一半标的是各种股票基金，因而全体的截面排名主要反映股票。

# %%
prices = load_etfs()

_universe_cfg = yaml.safe_load(
    (REPO_ROOT / "data" / "etfs" / "market" / "config.yaml").read_text()
)["etfs"]["tickers"]
category_of = {sym: name for name, block in _universe_cfg.items() for sym in block["symbols"]}

universe = (
    prices.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("first_session"),
        pl.col("timestamp").max().alias("last_session"),
        pl.len().alias("sessions"),
    )
    .with_columns(category=pl.col("symbol").replace_strict(category_of, default="uncategorised"))
)
assert not universe.filter(pl.col("category") == "uncategorised").height, (
    "an ETF in the price panel is missing from the universe configuration"
)

display(
    universe.group_by("category")
    .agg(
        pl.len().alias("ETFs"),
        pl.col("first_session").min().alias("earliest start"),
        pl.col("first_session").max().alias("latest start"),
        pl.col("sessions").min().alias("shortest history"),
    )
    .sort("ETFs", descending=True)
)

sessions_per_date = prices.group_by("timestamp").agg(pl.len().alias("n_quoting")).sort("timestamp")
# 显示文字：`{universe.height}` 只 ETF，`{prices.height:,}` 行，`{prices['timestamp'].n_unique():,}` 个交易日，自 `{prices['timestamp'].min()}` 至 `{prices['timestamp'].max()}`。
print(
    f"{universe.height} ETFs, {prices.height:,} rows, "
    f"{prices['timestamp'].n_unique():,} sessions from {prices['timestamp'].min()} to "
    f"{prices['timestamp'].max()}."
)
# 显示文字：首个交易日有报价的基金数：`{sessions_per_date['n_quoting'][0]}`；最后一个交易日：`{sessions_per_date['n_quoting'][-1]}`。
print(
    f"Quoting on the first session: {sessions_per_date['n_quoting'][0]}. "
    f"On the last: {sessions_per_date['n_quoting'][-1]}."
)
# 显示文字：整个面板中，历史少于 `{GARCH_BURNIN_SESSIONS}` 个交易日、因而始终没有条件波动率值的 ETF 数量为 `{universe.filter(pl.col('sessions') <= GARCH_BURNIN_SESSIONS).height}`。〔译注：原文正文说“少于”，统计表达式实际按“小于或等于”计数。历史长度恰好等于预热期的基金也计入其中，因为完成预热后已没有可输出特征值的交易日。〕
print(
    f"ETFs with fewer than {GARCH_BURNIN_SESSIONS} sessions in the whole panel, which can "
    "therefore carry no conditional volatility at all: "
    f"{universe.filter(pl.col('sessions') <= GARCH_BURNIN_SESSIONS).height}."
)

# %% [markdown]
# <a id="b-what-the-schedule-has-to-respect"></a>
#
# ## B. 重估日程须遵守哪些边界
#
# 重新拟合日程取代折来限定每次估计，现在只需遵守两个边界。
#
# 首先是**留出期**。即使递推公式符合因果时序，只要用留出期交易日重新估计系数，就已经在留出期拟合了参数。因此各条前滚路径到达留出边界后都停止重估，继续使用留出期开始前的最后一组估计。留出期仍须有特征值，才能在最后一本笔记本中评分；这些特征由留出期内的收益配合期前参数计算。下方 `freeze_after` 就是为此而设。
#
# 其次是**预热期**。历史最早的交易日用于产生首次估计，本身没有特征值。全市场状态模型只在面板开头支付一次这个成本；逐 ETF 波动率模型则由每只基金使用自己的历史支付。例如 2018 年上市的基金要到 2020 年才有条件波动率。列出各折之后的单元衡量第一项成本，写出结果时再衡量第二项。
#
# 此处仍然解析各折，是为了确定最终评估可读取的日期，以及计算预热对各折的成本。折已不再决定某行使用哪组参数。

# %%
labels = pl.read_parquet(LABELS_DIR / f"{PRIMARY_LABEL}.parquet")

cv_splits = generate_cv_splits(
    labels,
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    outcome_horizon=LABEL_HORIZON,
    date_col="timestamp",
)

session_index = prices.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()


def sessions_between(start, end) -> int:
    # 中文说明
    # 左闭右开区间 [start, end) 中的交易日数。
    """Number of trading sessions in the half-open interval [start, end)."""
    lo, hi = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    return sum(1 for d in session_index if lo <= d < hi)


for f in cv_splits:
    assert pd.Timestamp(f["train_start"]) < pd.Timestamp(f["train_end"]), f"fold {f['fold']}"
    assert pd.Timestamp(f["train_end"]) <= pd.Timestamp(f["val_start"]), f"fold {f['fold']}"
    assert pd.Timestamp(f["val_start"]) < pd.Timestamp(f["val_end"]), f"fold {f['fold']}"
    resolves = sessions_between(f["val_end"], HOLDOUT_START)
    assert resolves >= LABEL_HORIZON_DAYS, (
        f"fold {f['fold']} validation ends {resolves} sessions before the holdout, fewer than "
        f"the {LABEL_HORIZON_DAYS} the label needs to resolve"
    )

purges = {sessions_between(f["train_end"], f["val_start"]) for f in cv_splits}
# 显示文字：`{len(cv_splits)}` 折。训练与验证之间的净化间隔：`{sorted(purges)}`
print(f"{len(cv_splits)} folds. Purge gap between training and validation: {sorted(purges)}")
# 显示文字：所有已配置标签所需的最早训练日：`{min((pd.Timestamp(f['train_start']).date() for f in cv_splits))}`。
print(
    f"Earliest training session any configured label asks for: "
    f"{min(pd.Timestamp(f['train_start']).date() for f in cv_splits)}."
)
# 显示文字：最后一个验证日为 `{max((f['val_end'] for f in cv_splits))}`，其收益在留出期开启前 `{min((sessions_between(f['val_end'], HOLDOUT_START) for f in cv_splits))}` 个交易日实现。
print(
    f"Last validation session {max(f['val_end'] for f in cv_splits)}, and its return resolves "
    f"{min(sessions_between(f['val_end'], HOLDOUT_START) for f in cv_splits)} sessions before "
    f"the holdout opens."
)

# %% [markdown]
# <a id="what-the-burn-in-costs-the-earliest-folds"></a>
#
# ### 预热给最早几折带来多少成本
#
# 市场状态特征和差分价格特征各自沿单条时间序列计算，因此每条序列只在价格历史的开头预热一次。预热期相对于各折的位置由窗口安排决定。十年训练窗口每次向历史方向回推一年，最早一折从面板的第二个交易日开始，此前的历史不足以容纳完整的预热期。
#
# 由此产生两种情况，其中只有一种是缺陷。**验证**日若缺少特征值，评估时就会在没有提示的情况下用该特征的均值填补缺值，并据此评分。因此必须确保验证日不会缺值。实际安排留有很大余量，最早的验证窗口在样本开始约七年后才开启。**训练**日缺值则是预热本身的体现，表现为最早几折的训练窗口左端可用行数减少。这就是预热的成本，下面逐折列出实际数量。
#
# 上述两项判断都不适用于波动率模型，因为每只 ETF 都要用自己的历史数据预热。如果基金在某折的窗口内才上市，就不可能提前完成预热。第 E 节对照实际写出的表格报告这项成本。

# %%
market_sessions = (
    prices.filter(pl.col("symbol") == "SPY").select("timestamp").unique().sort("timestamp")
)
_burnin_ends = market_sessions["timestamp"][
    min(HMM_BURNIN_SESSIONS + VOL_WINDOW, market_sessions.height - 1)
]
_label_splits = [
    (label, split)
    for label in configured_labels(CASE_STUDY_ID)
    for split in (modeling_fold_boundaries(CASE_STUDY_ID, label) or [])
]
_earliest_val = min(pd.Timestamp(split["val_start"]).date() for _, split in _label_splits)
assert _burnin_ends < _earliest_val, (
    f"the regime model's burn-in runs to {_burnin_ends}, into the validation window opening "
    f"{_earliest_val}, where a missing feature would be scored as the feature's mean"
)
# 显示文字：状态预热在 `{_burnin_ends}` 结束，比所有已配置标签最早的验证评分日 `{_earliest_val}` 早 `{sessions_between(_burnin_ends, _earliest_val):,}` 个交易日。
print(
    f"Regime burn-in ends {_burnin_ends}, "
    f"{sessions_between(_burnin_ends, _earliest_val):,} sessions before the earliest validation "
    f"session {_earliest_val} any configured label is scored on."
)
display(
    pl.DataFrame(
        [
            {
                "fold": f["fold"],
                "train_start": pd.Timestamp(f["train_start"]).date(),
                "training sessions": sessions_between(f["train_start"], f["train_end"]),
                "inside the burn-in": sessions_between(f["train_start"], _burnin_ends),
            }
            for f in cv_splits
        ]
    )
)

# %% [markdown]
# 各折供参照：后续笔记本将按这些窗口选择记录，本篇最终评估也只能读取其验证窗口。

# %%
display(
    pl.DataFrame(
        [
            {
                "fold": str(f["fold"]),
                "train_start": str(pd.Timestamp(f["train_start"]).date()),
                "train_end": str(pd.Timestamp(f["train_end"]).date()),
                "val_start": str(pd.Timestamp(f["val_start"]).date()),
                "val_end": str(pd.Timestamp(f["val_end"]).date()),
            }
            for f in cv_splits
        ]
    )
)

# %% [markdown]
# <a id="c-one-section-per-model"></a>
#
# ## C. 分模型说明
#
# 下面三节依次拟合三个模型，均按相同顺序回答三个问题：它推断什么，参数按什么日程估计，以及如何防止推断向前看。

# %% [markdown]
# <a id="c1-regime-states-from-a-hidden-markov-model"></a>
#
# ### C.1 用隐马尔可夫模型推断市场状态
#
# **隐马尔可夫模型**假设序列由少量不可直接观察的状态生成，每日状态只依赖前一日状态，每种状态按自身分布生成观测。拟合就是估计各状态的分布及状态间的转移概率，应用时则逐日判断各状态的可能性。
#
# 本例使用两种状态，每日观测由当日对数收益和近期已实现波动率组成。状态数是建模选择，并未从数据估计。我们预先要求将市场分为平静和承压两种状态，再询问每个交易日哪种更可能。
#
# 只在宽基市场上拟合这一模型。这里的状态描述整个市场，若给一百只 ETF 分别拟合，就会得到对同一事物的一百个含噪估计；而不同 ETF 的“承压”还必须定义一致才可在截面间比较。因此同日所有 ETF 继承相同的状态概率，只有与跨资产变化的其他特征交互时，它才能帮助排序模型。

# %%
market = (
    prices.filter(pl.col("symbol") == "SPY")
    .sort("timestamp")
    .with_columns(
        log_ret=(pl.col("close").log().diff() * 100),
        realized_vol=(
            pl.col("close").log().diff().rolling_std(window_size=VOL_WINDOW) * 100 * np.sqrt(252)
        ),
    )
    .drop_nulls()
)
MARKET_COLS = ["log_ret", "realized_vol"]
MARKET_X = market.select(MARKET_COLS).to_numpy()

# 不得重新估计参数的索引边界，由留出期前的观测数给出。因此最后一次拟合只使用第 0 至 HMM_FREEZE_AFTER-1 行，全部在留出期以前。
HMM_FREEZE_AFTER = int(
    market.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).cast(pl.Date)).height
)

# 显示文字：市场代理：SPY，从 `{market['timestamp'].min()}` 至 `{market['timestamp'].max()}` 共 `{market.height:,}` 个交易日。
print(
    f"Market proxy: SPY, {market.height:,} sessions from {market['timestamp'].min()} to "
    f"{market['timestamp'].max()}."
)
# 显示文字：其中 `{HMM_FREEZE_AFTER:,}` 个交易日早于留出期，最后一次重估用这些数据，其余 `{market.height - HMM_FREEZE_AFTER:,}` 日用冻结参数进行滤波。
print(
    f"{HMM_FREEZE_AFTER:,} of them precede the holdout, so the last re-estimation is on those "
    f"and the remaining {market.height - HMM_FREEZE_AFTER:,} are filtered through frozen "
    "parameters."
)

# %% [markdown]
# <a id="fitting-the-model-and-keeping-the-states-comparable"></a>
#
# ### 拟合模型，并保持不同时段状态的含义一致
#
# 这个模型面临四个实际问题。前三个由各案例共享的 `case_studies/utils/temporal.py` 辅助函数处理，第四个通过前滚日程解决。
#
# 第一，拟合是局部搜索。算法从初值开始逐步改善，直到无法再改善，终点取决于起点，较差初值会给出较差的数据描述。`fit_hmm_kmeans_init` 通过 k-means 对观测聚类来初始化状态分布，起点由数据引导；`fit_hmm_restarts` 从多个起点重复拟合，选择似然最高的结果。循环原本写在本篇，`crypto_perps_funding` 与 `fx_pairs` 又各有自己的实现，现在移入共享模块，本篇只声明需要多少个起点。实测证明重启值得：在面板的第一个重估块，十次重启得到十个不同的对数似然，跨度为 2.31 奈特，因此 k-means 初始聚类并未使所有种子到达同一结果。
#
# 第二，拟合返回的状态标签顺序任意。算法没有规定哪个是状态零，所以同一个市场状态这次可能被编号为零、下次为一，使按编号命名的特征在不同区间有不同意义。`sort_states_by_variance` 按各状态内观测的分散程度固定排序，使零始终为平静、一始终为承压。排序在拟合该模型的块内完成，这是能够一致执行这项变换的位置。
#
# 第三，设定随机种子仍不足以保证结果完全可复现。k-means 和后续期望最大化运算都会并行对观测求和。浮点加法不满足结合律，总和会因线程间的工作分配而异。在此数据上，参数末几位变化，输出概率因此会有约 $10^{-11}$ 的差别。所有打印表格都看不出，却足以改变文件内容摘要，使同一代码运行两次也无法证明产物完全相同。`fit_hmm_kmeans_init` 在拟合期间将线程池限制为一个线程，从而复现完全一致的结果，不受机器上其他任务影响。
#
# 第四，是第 A 节提出的问题。`walk_forward_feature` 按声明日程重估，将截至当前输出块末端的序列前缀交给拟合模型；`filtered_state_probs` 沿该前缀向前递推，因此某日的状态概率只以当日及更早观测为条件。库自带的便捷方法返回的却是以全窗口为条件的平滑概率，包含当时尚未出现的交易日。`predict` 同样会返回最可能的整条状态*序列*，从而利用后续数据确定较早状态。这两种结果都不能作为交易特征。

# %%
STRESS_THRESHOLD = 0.5  # 两状态情形下，每个交易日最多只有一种状态的后验概率超过二分之一。
hmm_fits: list[dict] = []


def fit_regime_model(X_train: np.ndarray):
    # 中文说明
    # 在当前块的训练前缀上拟合状态模型，保留 N 次重启中的最佳结果。
    """Fit the regime model on one block's training prefix, keeping the best of N restarts."""
    best = fit_hmm_restarts(
        X_train,
        n_states=STATE_COUNT,
        random_state=0,
        n_restarts=N_RESTARTS,
    ).model
    order = sort_states_by_variance(best)
    calm, stress = int(order[0]), int(order[1])
    hmm_fits.append(
        {
            "fit_end": int(len(X_train)),
            "mean_ret_stress": float(best.means_[stress, 0]),
            "mean_vol_stress": float(best.means_[stress, 1]),
            "mean_vol_calm": float(best.means_[calm, 1]),
            "persist_stress": float(best.transmat_[stress, stress]),
            "persist_calm": float(best.transmat_[calm, calm]),
        }
    )
    return best


def apply_regime_model(model, X_prefix: np.ndarray) -> np.ndarray:
    # 中文说明
    # 对序列前缀逐行计算承压状态的滤波概率，每个输入行对应一个输出。
    """Filtered probability of the stressed state over a prefix, one row per input row."""
    order = sort_states_by_variance(model)
    return filtered_state_probs(model, X_prefix)[:, order[1]]


# %% [markdown]
# 前滚过程输出状态概率。其他两个状态特征要在完整输出序列上另行计算，因为二者都依赖延续的历史：转移幅度是相对前一日的变化，持续时间是当前主导状态已维持多久。若每个块单独推导，每逢重估边界都将重新计数，恰好重现以折分别计算时每到折边界就重置的问题。两项计算也都只需此前的交易日。


# %%
def regime_derived(prob_stress: np.ndarray) -> dict[str, np.ndarray]:
    # 中文说明
    # 在一条完整序列上计算转移幅度及主导状态连续时长的对数。
    """The transition size and the log run length of the prevailing state, over one series."""
    valid = ~np.isnan(prob_stress)
    # 下列两项统计都读取上一个已有输出的交易日，因此序列中途一旦断档，就可能跨过缺口错误地延续状态。前滚过程正常情况下只有预热前缀没有值，只有拟合未收敛时才可能中间缺值；所以此处是对这一异常情形的防护。
    if valid.any() and not valid[np.argmax(valid) :].all():
        raise ValueError(
            "the regime probability has a gap after its burn-in, so a block did not converge; "
            "the running statistics below would read across it"
        )
    transition = np.full(len(prob_stress), np.nan)
    duration = np.full(len(prob_stress), np.nan)
    p = prob_stress[valid]
    if p.size:
        transition[valid] = np.abs(np.diff(p, prepend=p[0]))
        in_stress = (p >= STRESS_THRESHOLD).astype(int)
        run = np.empty(len(in_stress))
        counter = 0
        for i in range(len(in_stress)):
            counter = 1 if i == 0 or in_stress[i] != in_stress[i - 1] else counter + 1
            run[i] = counter
        duration[valid] = np.log1p(run)
    return {"regime_transition": transition, "regime_log_duration": duration}


# %%
regime_prob = walk_forward_feature(
    MARKET_X,
    timestamps=market["timestamp"],
    burnin=HMM_BURNIN_SESSIONS,
    refit_every=HMM_REFIT_SESSIONS,
    fit=fit_regime_model,
    apply=apply_regime_model,
    n_features=1,
    freeze_after=HMM_FREEZE_AFTER,
    on_fit_error="skip",
)[:, 0]

REGIME_COLS = ["regime_prob_stress", "regime_transition", "regime_log_duration"]
# `walk_forward_feature` 用 `nan` 标记没有输出的交易日，而 polars 将它视为浮点值而非空值。若保持原状，整个预热期都可能被误算作已有数据：`is_not_null` 会通过，覆盖表会报告整列齐全，检查整列为空的写入保护也不会触发。因此在这里转换成产物原生表示缺失的空值。
hmm_features = pl.DataFrame(
    {
        "timestamp": market["timestamp"],
        "regime_prob_stress": regime_prob,
        **regime_derived(regime_prob),
    }
).with_columns([pl.col(c).fill_nan(None) for c in REGIME_COLS])
hmm_fit_df = (
    pl.DataFrame(hmm_fits)
    .with_columns(
        fit_end_session=pl.Series([market["timestamp"][r["fit_end"] - 1] for r in hmm_fits])
    )
    .sort("fit_end")
)
_n_blocks = len(refit_boundaries(len(MARKET_X), HMM_BURNIN_SESSIONS, HMM_REFIT_SESSIONS))
# 显示文字：状态模型：在 `{_n_blocks}` 个区块上作 `{hmm_fit_df.height}` 次估计，`{len(regime_prob):,}` 个交易日中有 `{int((~np.isnan(regime_prob)).sum()):,}` 个产生数值。
print(
    f"Regime model: {hmm_fit_df.height} estimations over {_n_blocks} blocks, "
    f"{int((~np.isnan(regime_prob)).sum()):,} of {len(regime_prob):,} sessions carrying a value."
)
# 显示文字：首个值在 `{hmm_features.filter(pl.col('regime_prob_stress').is_not_null())['timestamp'][0]}`，最后一次重估在 `{hmm_fit_df['fit_end_session'][-1]}`。
print(
    f"First value {hmm_features.filter(pl.col('regime_prob_stress').is_not_null())['timestamp'][0]}"
    f", last re-estimation on {hmm_fit_df['fit_end_session'][-1]}."
)

# %% [markdown]
# 用断言检验两条性质。任何一组参数都不能使用留出期内的观测估计，这是参数冻结的要求；每个输出值所属块的拟合窗口都必须在首个输出日期前结束，这是重估日程的要求。

# %%
assert hmm_fit_df["fit_end"].max() <= HMM_FREEZE_AFTER, (
    f"a regime model was estimated from {hmm_fit_df['fit_end'].max()} sessions, past the "
    f"{HMM_FREEZE_AFTER} that precede the holdout"
)
for fit_end, emit_end in refit_boundaries(len(MARKET_X), HMM_BURNIN_SESSIONS, HMM_REFIT_SESSIONS):
    last_fitted = market["timestamp"][fit_end - 1]
    first_emitted = market["timestamp"][fit_end]
    assert last_fitted < first_emitted, (
        f"a block fitted through {last_fitted} emits from {first_emitted}"
    )
    assert emit_end <= len(MARKET_X)
assert np.isnan(regime_prob[:HMM_BURNIN_SESSIONS]).all(), (
    "the burn-in prefix carries a value, so something was emitted before anything was fitted"
)
# 显示文字：所有状态估计均在其第一个输出交易日前完成，`{HMM_BURNIN_SESSIONS:,}` 个预热交易日不产生特征值。
print(
    f"Every regime estimate ended before the first session it speaks for, and the "
    f"{HMM_BURNIN_SESSIONS:,} burn-in sessions carry no value."
)

# %% [markdown]
# <a id="what-the-model-inferred-on-validation-sessions"></a>
#
# ### 模型在验证日期推断了什么
#
# 阴影表示各折验证日期的承压状态滤波概率，与写入特征的数值一致，仅将范围限制到末尾评估允许读取的日期。所有着色区段的参数均在对应区段之前估计。
#
# 图中不绘制留出期。与其他交易日一样，其特征会计算并保存；但提前查看正是封存留出期要防止的行为，末尾评估也因此排除它。
#
# 阴影表示承压状态概率超过二分之一的区间。这个门槛只为方便读图，实际写出的特征是概率本身，下游没有步骤用这一阈值将概率离散化。


# %%
def in_validation_windows(column: str = "timestamp") -> pl.Expr:
    # 中文说明
    # 若交易日属于任一交叉验证折的验证窗口，返回真。
    """True on a session inside any cross-validation fold's validation window."""
    predicate = pl.lit(False)
    for f in cv_splits:
        predicate = predicate | (
            (pl.col(column) >= pl.lit(f["val_start"]).cast(pl.Date))
            & (pl.col(column) <= pl.lit(f["val_end"]).cast(pl.Date))
        )
    return predicate


val_regimes = (
    hmm_features.filter(in_validation_windows())
    .drop_nulls(subset=["regime_prob_stress"])
    .sort("timestamp")
)

market_cum = market.with_columns(cum_ret=(pl.col("close") / pl.col("close").first() - 1) * 100)
market_val = market_cum.join(val_regimes.select("timestamp"), on="timestamp", how="semi").sort(
    "timestamp"
)
# 显示文字：图中验证交易日：`{len(val_regimes):,}` 个（`{val_regimes['timestamp'].min()}` 至 `{val_regimes['timestamp'].max()}`）
print(
    f"Validation sessions drawn: {len(val_regimes):,} "
    f"({val_regimes['timestamp'].min()} to {val_regimes['timestamp'].max()})"
)

fig_regime, ax = plt.subplots(figsize=(12, 5))
ax.plot(
    market_val["timestamp"].to_numpy(),
    market_val["cum_ret"].to_numpy(),
    linewidth=0.9,
    color=COLORS["blue"],
)

_dates = val_regimes["timestamp"].to_numpy()
_stress = (val_regimes["regime_prob_stress"] > STRESS_THRESHOLD).to_numpy()
_in_run, _start = False, None
for _i in range(len(_stress)):
    if _stress[_i] and not _in_run:
        _start, _in_run = _dates[_i], True
    elif not _stress[_i] and _in_run:
        ax.axvspan(_start, _dates[_i], alpha=0.15, color=COLORS["negative"], linewidth=0)
        _in_run = False
if _in_run:
    ax.axvspan(_start, _dates[-1], alpha=0.15, color=COLORS["negative"], linewidth=0)

for f in cv_splits:
    ax.axvline(pd.Timestamp(f["val_start"]), color=COLORS["neutral"], linestyle=":", linewidth=0.7)

# 显示文字：日期
ax.set_xlabel("Date")
# 曲线是在验证日期读取的全历史累计收益，因此基准点是价格序列的起点。
# 显示文字：SPY 自 `{market_cum['timestamp'].min()}` 以来的累计收益率（%）
ax.set_ylabel(f"SPY cumulative return since {market_cum['timestamp'].min()} (%)")
# 显示文字：从样本外数据推断的承压日期集中于市场抛售阶段
ax.set_title(
    "Stressed sessions are inferred out of sample, and cluster in the selloffs",
    loc="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
sns.despine()
# 显示文字：深色折线为 SPY 在 2016 至 2024 年间显著上升的累计收益，粉色竖带标记状态模型判为承压的交易日。竖带与多次回撤重合：2016 年初、2018 年初及 2018 年末、2020 年 2 月暴跌以及 2022 年的大部分时间；其间的平稳上涨阶段基本不见竖带。
show_with_alt(
    fig_regime,
    "SPY cumulative return from 2016 to 2024 as a dark line rising steeply, with vertical pink "
    "bands marking the sessions the regime model calls stressed. The bands sit on the drawdowns "
    "- early 2016, early 2018, late 2018, the February 2020 crash and most of 2022 - and are "
    "absent from the steady climbs between.",
)

# %% [markdown]
# <a id="c2-fractional-differencing"></a>
#
# ### C.2 分数阶差分
#
# 价格序列通常不平稳：均值漂移，使一个区段拟合的模型描述的分布可能不同于下个区段。常规做法是取收益，即对对数价格做一次差分，使其趋于平稳，却会丢弃全部价格水平信息，失去对过往价格所处位置的记忆。
#
# **分数阶差分**介于两者之间。取零与一之间的阶数 $d$，对所有过去值作加权和，越久远的值权重越低。在 $d = 0$ 时没有去掉任何内容，序列仍为对数价格；到 $d = 1$ 时为对数收益。居中时可去掉足够趋势以获得稳定性，同时保留部分记忆。
#
# 这里预先固定阶数。若逐序列检验哪些 $d$ 能通过平稳性检验，再按结果选择，变换就依赖被应用的数据，重新引入第 A 节所说的参数估计泄漏。固定阶数后，滤波完全按既定公式，无需按日程重新拟合，每条历史序列只需变换一次。作为固定权重的因果滤波器，它在某日的值，无论输入到当日截止，还是续有十年历史，都应相同。利率敏感的债券和信用基金因对数价格趋势较强而采用较高阶数；是否足够由下方测试判断。
#
# 只变换十只参考 ETF，而非全部百只。它们像市场状态特征一样由整个面板共用，每只 ETF 都得到这十列。选取它们为覆盖标的池中的各资产类别，使模型能观察到广义市场、小盘股、国际市场、利率、信用、商品和房地产序列。

# %%
REFERENCE_ETFS = {
    "SPY": (0.4, "US large-cap equities"),
    "QQQ": (0.4, "US technology equities"),
    "IWM": (0.4, "US small-cap equities"),
    "EFA": (0.4, "International developed equities"),
    "EEM": (0.4, "Emerging-market equities"),
    "TLT": (0.5, "Long-dated Treasuries"),
    "GLD": (0.4, "Gold"),
    "VNQ": (0.4, "US real estate"),
    "HYG": (0.5, "High-yield credit"),
    "LQD": (0.5, "Investment-grade credit"),
}

display(
    pl.DataFrame(
        [
            {"symbol": s, "differencing order d": d, "asset class": what}
            for s, (d, what) in REFERENCE_ETFS.items()
        ]
    )
)

# %%
ffd_features = None
for symbol, (d, _) in REFERENCE_ETFS.items():
    etf = prices.filter(pl.col("symbol") == symbol).sort("timestamp").select(["timestamp", "close"])
    if etf.height == 0:
        # 显示文字：`{symbol}`：价格面板中不存在，未输出差分序列
        print(f"  {symbol}: not in the price panel, no differenced series emitted")
        continue
    series = pl.DataFrame(
        {"timestamp": etf["timestamp"], f"ffd_{symbol.lower()}": ffdiff(etf["close"].log(), d=d)}
    )
    ffd_features = (
        series
        if ffd_features is None
        else ffd_features.join(series, on="timestamp", how="full", coalesce=True)
    )

ffd_features = ffd_features.sort("timestamp")
ffd_cols = [c for c in ffd_features.columns if c.startswith("ffd_")]
# 显示文字：分数阶差分序列：`{len(ffd_cols)}` 条，覆盖 `{ffd_features.height:,}` 个交易日，每条都只在自己的完整历史上计算一次。
print(
    f"Fractionally differenced series: {len(ffd_cols)} over {ffd_features.height:,} sessions, "
    "each computed once over its own whole history."
)
display(
    pl.DataFrame(
        [
            {
                "series": col,
                "first value": ffd_features.filter(pl.col(col).is_not_null())["timestamp"].min(),
                "sessions with a value": int(ffd_features[col].drop_nulls().len()),
            }
            for col in ffd_cols
        ]
    )
)

# %% [markdown]
# <a id="did-the-chosen-orders-reach-stationarity"></a>
#
# ### 选定阶数能否使序列平稳？
#
# 这些阶数能否留下可用的序列可以检验。增广 Dickey–Fuller 检验考察序列是否存在单位根，也就是会不会不断漂移而不回归，小 p 值是不支持单位根的证据。应当与变换前的对数价格比较；原始对数价格预计很难拒绝单位根。
#
# 检验只用开发期历史。即便变换不需要拟合，借留出期决定变换是否有效，也违背封存留出期的目的。

# %%
adf_rows = []
for symbol, (d, _) in REFERENCE_ETFS.items():
    raw = (
        prices.filter(
            (pl.col("symbol") == symbol)
            & (pl.col("timestamp") < pl.lit(HOLDOUT_START).cast(pl.Date))
        )
        .sort("timestamp")["close"]
        .log()
        .to_numpy()
    )
    if not len(raw):
        continue
    differenced = (
        ffd_features.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).cast(pl.Date))[
            f"ffd_{symbol.lower()}"
        ]
        .drop_nulls()
        .to_numpy()
    )
    adf_rows.append(
        {
            "symbol": symbol,
            "d": d,
            "log price p-value": float(adfuller(raw, autolag="AIC")[1]),
            "differenced p-value": float(adfuller(differenced, autolag="AIC")[1]),
        }
    )

adf_table = pl.DataFrame(adf_rows)
display(adf_table)
# 显示文字：在 5% 水平上对数价格被判为平稳的序列：`{adf_table.height}` 条中有 `{int((adf_table['log price p-value'] < 0.05).sum())}` 条；差分之后为 `{int((adf_table['differenced p-value'] < 0.05).sum())}` 条。
print(
    f"Series whose log price is judged stationary at 5%: "
    f"{int((adf_table['log price p-value'] < 0.05).sum())} of {adf_table.height}. "
    f"After differencing: {int((adf_table['differenced p-value'] < 0.05).sum())}."
)

# %% [markdown]
# <a id="c3-conditional-volatility-from-a-garch11-model"></a>
#
# ### C.3 用 GARCH(1,1) 建模条件波动率
#
# **GARCH(1,1)** 允许收益方差变化：每个交易日的方差由长期水平、上一日未预期变动的平方及上一日方差加权形成。需要估计的两个权重之和衡量波动率持续性，越接近一，冲击从预测中衰减所需的时间越长。
#
# 这里对每只 ETF 单独拟合，因为同日不同资产的波动率本来就不同。这样输出表就有一列真正随截面变化的特征，可以为资产排序模型提供信息。
#
# 先拟合再向前滤波保证各值符合时序，而定期重估使这一点在历史的每个位置都成立。先用截至块起点前的收益估计系数，将其冻结，在该块向前递推方差；下一块再用截至*自身*起点前的所有数据估计。留出边界之后停止重估，沿用期前最后一组系数。
#
# 各 ETF 用自身历史支付预热成本，新近上市者头两年没有条件波动率；若整段历史还短于预热期，则全程没有数值。下方列明这些基金，因其缺失会改变该列实际覆盖的标的范围。

# %%
all_symbols = sorted(prices["symbol"].unique().to_list())
if MAX_SYMBOLS > 0:
    all_symbols = all_symbols[:MAX_SYMBOLS]

GARCH_KW = dict(mean="Constant", vol="GARCH", p=1, q=1, dist="Normal")


def garch_walk(
    payload: tuple[str, np.ndarray, np.ndarray, int],
) -> tuple[str, np.ndarray, list[dict]]:
    # 中文说明
    # 每只 ETF 使用独立的前滚 GARCH：定期重估、向前滤波，并在留出边界冻结参数。
    #
    # 返回每个有报价交易日的年化条件波动率，在预热期间返回 ``nan``；此外每次估计各留一条记录，以供第 D 节测量重估引起的变化。
    """One walk-forward GARCH per ETF: refit on schedule, filter forward, freeze at the holdout.

    Returns the annualized conditional volatility for every session the ETF quotes on, ``nan``
    over its burn-in, and one record per estimation so section D can measure what refitting
    moved.
    """
    symbol, returns, sessions, freeze_after = payload
    fits: list[dict] = []

    def fit(X_train: np.ndarray) -> dict[str, float]:
        result = arch_model(X_train[:, 0], **GARCH_KW).fit(disp="off", show_warning=False)
        coefficients = {
            "mu": float(result.params.get("mu", np.nan)),
            "omega": float(result.params.get("omega", np.nan)),
            "alpha": float(result.params.get("alpha[1]", np.nan)),
            "beta": float(result.params.get("beta[1]", np.nan)),
            # 用于初始化递推的数值由 `arch` 仅根据*估计窗口*内的残差计算。必须在此处仅能接触训练行的位置生成：交给 `apply` 的数组会延伸到输出块的末端，若在后者内部生成初值就会读取输出块自身的数据。
            "backcast": float(result.model.volatility.backcast(np.asarray(result.resid))),
        }
        fits.append({"symbol": symbol, "fit_end": int(len(X_train)), **coefficients})
        return coefficients

    def apply(coefficients: dict[str, float], X_prefix: np.ndarray) -> np.ndarray:
        # 此处使用 `garch11_conditional_volatility`。拟合结果对象自身的 `conditional_volatility` 所用的 `arch` 会根据传入样本生成残差、回推初值及方差边界。这里传入的数据延伸到输出块末端，因此若用这种方法，较晚收益到达后就可能改变先前的输出。共享辅助函数改从仅包含训练行的 `fit` 获取上述全部内容。
        #
        # 递推使用百分数收益；输出时还原为小数并年化。
        sigma = garch11_conditional_volatility(X_prefix[:, 0], **coefficients)
        return sigma * np.sqrt(252) / 100

    values = walk_forward_feature(
        returns.reshape(-1, 1),
        timestamps=sessions,
        burnin=GARCH_BURNIN_SESSIONS,
        refit_every=GARCH_REFIT_SESSIONS,
        fit=fit,
        apply=apply,
        n_features=1,
        freeze_after=freeze_after,
        # 若仅有一个块不收敛，使该块留空并继续前滚。直接抛出异常会因一段收益窗口而丢弃这只 ETF 的整条序列。
        on_fit_error="skip",
    )
    return symbol, values[:, 0], fits


# %% [markdown]
# 各 ETF 的前滚彼此独立，因此分配到不同进程。同一只基金内则依次处理各块，因为每次重估读取此前全部数据；每次 `arch_model` 拟合使用单线程，在其他层面并行并无额外收益。显式选择 fork 上下文，因为 Python 3.14 默认使用 forkserver，它会重新导入父模块，无法访问笔记本内核中定义的函数。

# %%
returns_panel = (
    prices.filter(pl.col("symbol").is_in(all_symbols))
    .sort(["symbol", "timestamp"])
    .with_columns(ret=(pl.col("close").pct_change() * 100).over("symbol"))
    .drop_nulls(subset=["ret"])
)

symbol_sessions = {
    symbol: group["timestamp"].to_list()
    for (symbol,), group in returns_panel.group_by(["symbol"], maintain_order=True)
}

payloads, too_short = [], []
for symbol in all_symbols:
    series = returns_panel.filter(pl.col("symbol") == symbol)
    if series.height <= GARCH_BURNIN_SESSIONS:
        too_short.append((symbol, series.height))
        continue
    freeze_after = int(
        series.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).cast(pl.Date)).height
    )
    payloads.append(
        (symbol, series["ret"].to_numpy(), series["timestamp"].to_numpy(), freeze_after)
    )

if too_short:
    listed = ", ".join(f"{sym} ({n})" for sym, n in too_short)
    # 显示文字：因收益历史不足 `{GARCH_BURNIN_SESSIONS}` 个交易日而没有条件波动率：`{listed}`
    print(
        f"  no conditional volatility, under {GARCH_BURNIN_SESSIONS} sessions of returns: {listed}"
    )

workers = max(1, min(len(payloads), (os.cpu_count() or 2) - 1))
# 显示文字：使用 `{workers}` 个进程拟合 `{len(payloads)}` 只 ETF
print(f"  fitting {len(payloads)} ETFs across {workers} processes", flush=True)
with ProcessPoolExecutor(
    max_workers=workers, mp_context=multiprocessing.get_context("fork")
) as pool:
    walked = list(pool.map(garch_walk, payloads))

garch_features = (
    pl.concat(
        [
            returns_panel.filter(pl.col("symbol") == symbol)
            .select(["timestamp", "symbol"])
            .with_columns(garch_cond_vol=pl.Series(values))
            for symbol, values, _ in walked
        ]
    )
    # 与上方状态列相同，出于相同原因把 `nan` 转为空值。
    .with_columns(pl.col("garch_cond_vol").fill_nan(None))
    .drop_nulls(subset=["garch_cond_vol"])
)
garch_fit_df = pl.DataFrame([record for _, _, fits in walked for record in fits])
GARCH_COLS = ["garch_cond_vol"]

_blocks = sum(
    len(refit_boundaries(len(r), GARCH_BURNIN_SESSIONS, GARCH_REFIT_SESSIONS))
    for _, r, _, _ in payloads
)
# 显示文字：条件波动率：`{garch_features['symbol'].n_unique()}` 只 ETF 共有 `{garch_features.height:,}` 个值，来自 `{_blocks:,}` 个块上的 `{garch_fit_df.height:,}` 次估计。
print(
    f"Conditional volatility: {garch_features.height:,} values across "
    f"{garch_features['symbol'].n_unique()} ETFs, from {garch_fit_df.height:,} estimations over "
    f"{_blocks:,} blocks."
)

# %% [markdown]
# 对各 ETF 核验同样的两项性质：无估计使用留出期内的交易日，每只 ETF 的首个输出都在它自身完成预热之后。

# %%
_freeze_by_symbol = {symbol: freeze for symbol, _, _, freeze in payloads}
_first_value = garch_features.group_by("symbol").agg(pl.col("timestamp").min().alias("first_value"))
_burnin_session = pl.DataFrame(
    [
        {"symbol": symbol, "burnin_ends": symbol_sessions[symbol][GARCH_BURNIN_SESSIONS - 1]}
        for symbol, _, _, _ in payloads
    ]
)
for symbol, group in garch_fit_df.group_by("symbol"):
    assert int(group["fit_end"].max()) <= _freeze_by_symbol[symbol[0]], (
        f"{symbol[0]}: a volatility model was estimated from {group['fit_end'].max()} sessions, "
        f"past the {_freeze_by_symbol[symbol[0]]} that precede the holdout"
    )
_coverage = _first_value.join(_burnin_session, on="symbol", how="inner")
assert (_coverage["first_value"] > _coverage["burnin_ends"]).all(), (
    "an ETF emitted a conditional volatility on or before the last session of its own burn-in"
)
# 显示文字：所有波动率估计均在留出期前结束，每只 ETF 的首个值均在其自身 `{GARCH_BURNIN_SESSIONS}` 个交易日的预热结束后出现。
print(
    f"Every volatility estimate ended before the holdout, and every ETF's first value falls "
    f"after its own {GARCH_BURNIN_SESSIONS}-session burn-in."
)

# %% [markdown]
# <a id="the-property-tested-rather-than-described"></a>
#
# ### 用截断检验验证时序性质
#
# 第 A 节的要求归结为一点：删除某个交易日之后的观测，该日的特征值应保持不变。这里选取一只 ETF，截短其收益序列，再对缩短后的序列运行前滚计算。截断点特意选在块**内部**。截断点的位置至关重要。如果在重估边界截断，每个保留下来的块收到的序列前缀都与原先完全相同，无论块内怎样递推，两次前滚的结果都会一致。只有在块内截断，才能检验同一块后续数据的到来是否会改变先前已输出的值。`arch` 的结果对象通不过这项检验，因此这里使用共享辅助函数执行递推。
#
# 共享前滚程序已有一项单元测试，在合成序列上执行同样的检验（`tests/test_temporal.py`）。这里用真实收益再检验一次，以确认本笔记本采用的具体配置也满足这项性质。

# %%
_check_symbol, _check_returns, _check_sessions, _check_freeze = payloads[0]
_boundaries = refit_boundaries(len(_check_returns), GARCH_BURNIN_SESSIONS, GARCH_REFIT_SESSIONS)
# 取开发历史中部，再偏离重估边界，使截断点落在块内。
_midpoint = GARCH_BURNIN_SESSIONS + (_check_freeze - GARCH_BURNIN_SESSIONS) // 2
_cut = max(fit_end for fit_end, _ in _boundaries if fit_end <= _midpoint) + (
    GARCH_REFIT_SESSIONS // 2
)
assert _cut not in {fit_end for fit_end, _ in _boundaries}, "the cut landed on a refit boundary"
_full = next(values for symbol, values, _ in walked if symbol == _check_symbol)
_, _short, _ = garch_walk(
    (_check_symbol, _check_returns[:_cut], _check_sessions[:_cut], _check_freeze)
)
np.testing.assert_allclose(_short, _full[:_cut], rtol=1e-12, equal_nan=True)
# 显示文字：`{_check_symbol}`：删除 `{_cut:,}` 之后的 `{len(_check_returns) - _cut:,}` 个交易日，之前 `{int((~np.isnan(_short)).sum()):,}` 个输出值均未改变。
print(
    f"{_check_symbol}: deleting the {len(_check_returns) - _cut:,} sessions after "
    f"{_cut:,} moved none of the {int((~np.isnan(_short)).sum()):,} values before it."
)

# %% [markdown]
# <a id="figure-f1-the-schedule-that-was-run"></a>
#
# ### 图 F1：实际执行的重估日程
#
# 两条前滚路径已经执行完毕，因此绘制的是实际行为。两种模型的浅色段表示尚无输出的预热期，深色段表示所覆盖的每个实体都已有输出。状态模型一行的刻线表示每次成功收敛的估计所用数据的截止日。波动率逐 ETF 拟合，不同基金各自预热，因此在最早与最晚首个输出之间还有第三段，表示部分 ETF 已有输出、其他仍在预热。
#
# 虚线为留出边界，右侧没有任何重估刻线，说明整段留出期都使用期前最后一次估计。下方细琥珀色线段是后续笔记本筛选行时使用的分折验证窗口。跨越所有折的一条深色长带说明，折已不再决定各行使用哪组参数。

# %%
fig_folds, ax = plt.subplots(figsize=(12, 0.42 * len(cv_splits) + 3.4))

_holdout = pd.Timestamp(HOLDOUT_START)
_panel_start = pd.Timestamp(prices["timestamp"].min())
_panel_end = pd.Timestamp(prices["timestamp"].max())
_regime_start = pd.Timestamp(
    hmm_features.filter(pl.col("regime_prob_stress").is_not_null())["timestamp"].min()
)
# 每行由从左至右的（起点、终点、颜色）区段构成。因此逐 ETF 的一行可区分“均未输出”“部分已输出”“全部已输出”，不会将中间段错误并入预热。
_vol_first = pd.Timestamp(_first_value["first_value"].min())
_vol_last = pd.Timestamp(_first_value["first_value"].max())
_rows = [
    (
        "Regime model",
        [
            (_panel_start, _regime_start, COLORS["silver_muted"]),
            (_regime_start, _panel_end, COLORS["blue"]),
        ],
        [pd.Timestamp(d) for d in hmm_fit_df["fit_end_session"].to_list()],
    ),
    (
        "Volatility model, per ETF",
        [
            (_panel_start, _vol_first, COLORS["silver_muted"]),
            (_vol_first, _vol_last, COLORS["recede"]),
            (_vol_last, _panel_end, COLORS["blue"]),
        ],
        [],
    ),
]
for i, (name, segments, ticks) in enumerate(_rows):
    y = -1.6 - 1.1 * i
    for seg_start, seg_end, color in segments:
        ax.barh(y, seg_end - seg_start, left=seg_start, height=0.6, color=color)
    for tick in ticks:
        ax.plot([tick, tick], [y - 0.3, y + 0.3], color=COLORS["amber"], linewidth=0.6)
    ax.text(_panel_start, y + 0.55, name, fontsize=8, color=COLORS["blue"], va="bottom")

for f in cv_splits:
    ax.barh(
        f["fold"],
        pd.Timestamp(f["val_end"]) - pd.Timestamp(f["val_start"]),
        left=pd.Timestamp(f["val_start"]),
        height=0.5,
        color=COLORS["amber"],
    )

ax.axvline(_holdout, color=COLORS["negative"], linestyle="--", linewidth=1.0)
ax.axvspan(_holdout, pd.Timestamp(HOLDOUT_END), color=COLORS["neutral"], alpha=0.10, linewidth=0)
ax.set_yticks([f["fold"] for f in cv_splits])
ax.set_yticklabels([f"Fold {f['fold']}" for f in cv_splits])
ax.invert_yaxis()
# 显示文字：日期
ax.set_xlabel("Date")
handles = [
    plt.Rectangle((0, 0), 1, 1, color=COLORS["silver_muted"]),
    plt.Rectangle((0, 0), 1, 1, color=COLORS["recede"]),
    plt.Rectangle((0, 0), 1, 1, color=COLORS["blue"]),
    plt.Rectangle((0, 0), 1, 1, color=COLORS["amber"]),
]
ax.legend(
    handles,
    [
        "Burn-in, no value emitted",
        "Some ETFs emitting, the rest still in burn-in",
        "Emitting, re-estimated at each tick",
        "Fold validation window",
    ],
    frameon=False,
    fontsize=8,
    loc="upper left",
    bbox_to_anchor=(0.0, -0.12),
    ncol=2,
)
assert max(pd.Timestamp(d) for d in hmm_fit_df["fit_end_session"].to_list()) < _holdout, (
    "a regime estimate is dated inside the holdout, so the figure would draw a tick there"
)
_span = _panel_end - _panel_start
ax.set_xlim(_panel_start - _span * 0.02, pd.Timestamp(HOLDOUT_END) + _span * 0.02)
# 显示文字：每项特征只存一列，模型读取的版本不由折决定
ax.set_title(
    "One column of values, and no fold decides which version a model reads",
    loc="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
sns.despine(left=True)
# 显示文字：时间轴从 2006 至 2026 年。上方两条是两个拟合模型，各以浅色、无值的预热区段开始，随后为深色长段。市场状态行上的等间隔琥珀色刻线标出各次重估用至哪个交易日，留出边界右方没有刻线。下方八条较短的琥珀色线段每次向前回推一年，标出后续笔记本筛选记录使用的验证窗口。虚线和一列阴影共同标示留出期。
show_with_alt(
    fig_folds,
    "A date axis from 2006 to 2026. Two bars at the top are the two fitted models: each begins "
    "with a pale burn-in segment carrying no values, then a long dark segment. The regime row is "
    "crossed by regularly spaced amber ticks marking the sessions it was re-estimated through, "
    "and none of them falls right of the holdout. Below, eight short amber bars step back one "
    "year at a time, marking the fold validation windows a later notebook selects rows by. A "
    "dashed line and a shaded column mark the holdout.",
)

# %% [markdown]
# <a id="d-what-refitting-moves"></a>
#
# ## D. 重新拟合改变了什么
#
# 日程在历史中多次重新拟合两个模型，使用不断扩展的窗口。相邻估计的差异取决于最新一批交易日带来了什么。参数改变得多还是少，关系到重估频率：若几乎没有变化，较慢日程也许不会损失多少；若显著波动，则依赖这些参数的特征都需要留意。
#
# 本图将两种模型各自的持续性画在参数估计所用数据的最后一个交易日上。二者并非同种量，不能互相比较，所以分别绘图。

# %%
display(
    hmm_fit_df.select(
        "fit_end_session",
        pl.col("fit_end").alias("sessions_fitted_on"),
        "mean_ret_stress",
        "mean_vol_stress",
        "mean_vol_calm",
        "persist_stress",
        "persist_calm",
    ).tail(10)
)

garch_param_summary = (
    garch_fit_df.with_columns(
        fit_end_session=pl.Series(
            [
                symbol_sessions[row["symbol"]][row["fit_end"] - 1]
                for row in garch_fit_df.iter_rows(named=True)
            ]
        ),
        persistence=pl.col("alpha") + pl.col("beta"),
    )
    .group_by("fit_end_session")
    .agg(
        pl.col("alpha").median().alias("alpha_median"),
        pl.col("beta").median().alias("beta_median"),
        pl.col("persistence").median().alias("persistence_median"),
        pl.len().alias("n_fits"),
    )
    .sort("fit_end_session")
)
display(garch_param_summary.tail(10))

# %%
fig_stab, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 4))

# 显示文字：P(保持原状态 | 承压)
ax_l.plot(
    hmm_fit_df["fit_end_session"].to_numpy(),
    hmm_fit_df["persist_stress"].to_numpy(),
    color=COLORS["copper"],
    label="P(stay | stressed)",
)
# 显示文字：P(保持原状态 | 平静)
ax_l.plot(
    hmm_fit_df["fit_end_session"].to_numpy(),
    hmm_fit_df["persist_calm"].to_numpy(),
    color=COLORS["blue"],
    label="P(stay | calm)",
)
# 显示文字：参数估计所用数据的最后交易日
ax_l.set_xlabel("Session the parameters were estimated through")
# 显示文字：保持在该状态的概率
ax_l.set_ylabel("Probability of staying in the state")
ax_l.legend(frameon=False, fontsize=8)
# 显示文字：市场状态持续性
ax_l.set_title("Regime state persistence", loc="left", fontsize=10)

ax_r.plot(
    garch_param_summary["fit_end_session"].to_numpy(),
    garch_param_summary["persistence_median"].to_numpy(),
    color=COLORS["copper"],
)
ax_r.axhline(1.0, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
# 显示文字：高于此线，冲击将不再衰减
ax_r.annotate(
    "shocks never decay above this line",
    xy=(0.02, 1.0),
    xycoords=("axes fraction", "data"),
    va="bottom",
    fontsize=8,
    color=COLORS["neutral"],
)
ax_r.set_xlabel("Session the parameters were estimated through")
# 显示文字：alpha + beta（各 ETF 的中位数）
ax_r.set_ylabel("alpha + beta (median across ETFs)")
# 显示文字：GARCH 波动持续性
ax_r.set_title("GARCH volatility persistence", loc="left", fontsize=10)

# 两幅图的持续性都在概率尺度上，因此共用坐标范围。若分别自动缩放，平坦线和实际变化的曲线都可能显得同样剧烈。
_lo = min(
    float(hmm_fit_df["persist_stress"].min()),
    float(hmm_fit_df["persist_calm"].min()),
    float(garch_param_summary["persistence_median"].min()),
)
for _ax in (ax_l, ax_r):
    _ax.set_ylim(_lo - 0.01, 1.005)

# 显示文字：两类持续性均按固定日程重估，不由折边界触发
fig_stab.suptitle(
    "Both persistences are re-estimated on a schedule, not at a fold edge",
    x=0.01,
    ha="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
sns.despine()
# 显示文字：两个面板的横轴都是各次估计所用数据的截止交易日。左图是平静与承压两种状态的自转移概率，在六十多次重估中均接近一且缓慢变化。右图是各 ETF 的 GARCH 持续性中位数，也接近一，在样本中的高波动区段变化较快，始终位于数值为一的虚线以下；超过虚线意味着波动冲击不再衰减。
show_with_alt(
    fig_stab,
    "Two panels against the session each estimate was made through. On the left the probability "
    "of staying in each regime state, both close to one and drifting slowly over the sixty-odd "
    "re-estimations. On the right the median GARCH persistence across ETFs, also close to one, "
    "moving more sharply around the volatile stretches of the sample and staying below the "
    "dashed line at one, above which shocks would never decay.",
)

# %% [markdown]
# 两种持续性都接近一，但含义不同。市场状态的自转移概率 $p$ 描述状态持续多久，期望持续时间为 $1/(1-p)$ 个交易日。GARCH 系数之和则决定方差冲击如何衰减，经过 $k$ 个交易日后剩余比例为 $(\alpha+\beta)^k$，衰减到一半所需的交易日数为 $\ln(1/2)/\ln(\alpha+\beta)$。把两者分别换算成天数，更容易理解为市场状态和冲击持续时间；下方将天数与参数范围一并打印。
#
# 重估频率取决于另一个量。一个状态持续多久、一次冲击多久衰减，是模型对市场的描述；即便市场状态变化快，描述该过程的参数也可能长期稳定。选择重估频率要看的是相邻两次估计之间参数本身变动多大，下方范围正用于衡量这一点。


# %%
def _range(series: pl.Series) -> float:
    return float(series.max() - series.min())


hmm_spread = max(_range(hmm_fit_df["persist_stress"]), _range(hmm_fit_df["persist_calm"]))
garch_spread = _range(garch_param_summary["persistence_median"])
# 显示文字：各次估计中变化幅度最大的状态持续性范围：`{hmm_spread:.4f}`
print(f"Widest regime persistence range across estimates: {hmm_spread:.4f}")
# 显示文字：各次估计中 GARCH 持续性中位数的范围：`{garch_spread:.4f}`
print(f"GARCH median persistence range across estimates:  {garch_spread:.4f}")

_p_stress = hmm_fit_df["persist_stress"]
_p_calm = hmm_fit_df["persist_calm"]
_p_garch = garch_param_summary["persistence_median"]
# 显示文字：承压状态的期望持续期：持续性最高的估计为 `{1 / (1 - _p_stress.max()):.0f}` 个交易日，最低为 `{1 / (1 - _p_stress.min()):.0f}` 个交易日。
print(
    f"Expected run in the stressed state: {1 / (1 - _p_stress.max()):.0f} sessions at the most "
    f"persistent estimate, {1 / (1 - _p_stress.min()):.0f} at the least."
)
# 显示文字：平静状态的期望持续期：持续性最高的估计为 `{1 / (1 - _p_calm.max()):.0f}` 个交易日，最低为 `{1 / (1 - _p_calm.min()):.0f}` 个交易日。
print(
    f"Expected run in the calm state: {1 / (1 - _p_calm.max()):.0f} sessions at the most "
    f"persistent estimate, {1 / (1 - _p_calm.min()):.0f} at the least."
)
# 显示文字：GARCH 方差冲击半衰期：持续性最高的估计为 `{np.log(0.5) / np.log(_p_garch.max()):.0f}` 个交易日，最低为 `{np.log(0.5) / np.log(_p_garch.min()):.0f}` 个交易日。
print(
    f"GARCH variance-shock half-life: {np.log(0.5) / np.log(_p_garch.max()):.0f} sessions at the "
    f"most persistent estimate, {np.log(0.5) / np.log(_p_garch.min()):.0f} at the least."
)

# %% [markdown] tags=["results"]
# 上面两张表提供判断重估频率的实测基础。状态模型自转移概率在各次重估间的范围列于图下，GARCH 持续性中位数同样如此。两者始终低于一，所以本样本内的方差冲击都将衰减。若用市场语言描述，相同的拟合结果还给出两类市场状态的期望持续天数以及方差冲击的半衰期，见前述数值。
#
# 这些范围仍无法证明更慢的重估日程是否安全，因为这需要测量那个较慢日程会产生的估计，而本篇只计算了配置所规定的日程。

# %% [markdown]
# <a id="e-combine-and-emit"></a>
#
# ## E. 合并并输出
#
# 市场状态特征和差分价格特征在每个交易日各有一个值，由所有 ETF 共享。条件波动率则是每只 ETF 在每个交易日各有一个值。这些特征合并到同一面板，交易日和标的代码共同构成完整的键。每次估计所用的数据范围都由重估日程确定，因此后续笔记本无论在哪一折读取，同一交易日的特征值都相同，无需用折标签区分版本。第 11 章仅按这个组合键连接此表。
#
# 面板在留出期的最后一个交易日截断。前滚计算读取每只 ETF 的完整历史。原先以折为键的方案无需另行指定输出终点，因为各折窗口已经规定了范围：最后一折止于留出期边界，边界之后没有输出。重估日程本身没有这样的终点，所以按日程生成的产物会一直延伸到下载的价格数据末尾。若日后下载的数据覆盖得更远，产物就会在没有提示的情况下超出本案例规定的窗口。因此，这里显式指定截断位置。目前价格面板与留出期在同一个交易日结束，这次过滤没有删去任何行。下方的断言会核验这一事实。
#
# 写入前还要做三项检查。首先，组合键必须唯一，以免下游连接时成倍增加行数。其次，窗口内价格面板中的每个交易日与标的组合都必须出现在输出中，确保连接过程没有丢行。最后，输出列集合必须与第 11 章预期读取的列集合完全一致。

# %%
skeleton = (
    prices.filter(pl.col("timestamp") <= pl.lit(HOLDOUT_END).cast(pl.Date))
    .select(["timestamp", "symbol"])
    .unique()
)
date_level = hmm_features.join(ffd_features, on="timestamp", how="full", coalesce=True)
model_based = (
    skeleton.join(date_level, on="timestamp", how="left")
    .join(garch_features, on=["timestamp", "symbol"], how="left")
    .sort(["timestamp", "symbol"])
)
KEY_COLS = ["timestamp", "symbol"]
FEATURE_COLS = [c for c in model_based.columns if c not in KEY_COLS]

# %%
assert model_based.select(KEY_COLS).is_duplicated().sum() == 0, (
    "the panel key repeats; a downstream join would multiply rows"
)
assert model_based.height == skeleton.height, (
    f"emitted {model_based.height:,} rows against {skeleton.height:,} session-symbol pairs in "
    "the price panel"
)
assert "fold" not in model_based.columns, (
    "a fold column reached the panel; the schedule is what bounds an estimate here"
)
assert model_based["timestamp"].max() <= pd.Timestamp(HOLDOUT_END).date(), (
    f"the panel reaches {model_based['timestamp'].max()}, past the holdout's last session "
    f"{HOLDOUT_END}, which no stage of this case study reads"
)
EXPECTED_COLUMNS = [
    "timestamp",
    "symbol",
    "regime_prob_stress",
    "regime_transition",
    "regime_log_duration",
    *[f"ffd_{s.lower()}" for s in REFERENCE_ETFS],
    "garch_cond_vol",
]
assert sorted(model_based.columns) == sorted(EXPECTED_COLUMNS), (
    f"column set changed: {sorted(set(model_based.columns) ^ set(EXPECTED_COLUMNS))}"
)
# 显示文字：`{model_based.height:,}` 行，`{len(FEATURE_COLS)}` 项特征，`{model_based['symbol'].n_unique()}` 只 ETF，每个交易日与标的组合一行。
print(
    f"{model_based.height:,} rows, {len(FEATURE_COLS)} features, "
    f"{model_based['symbol'].n_unique()} ETFs, one row per session-symbol."
)
# 显示文字：面板自 `{model_based['timestamp'].min()}` 至 `{model_based['timestamp'].max()}`；价格历史结束于 `{prices['timestamp'].max()}`，留出期结束于 `{HOLDOUT_END}`，因此有 `{prices.filter(pl.col('timestamp') > pl.lit(HOLDOUT_END).cast(pl.Date)).height:,}` 行因越过边界而被截去。
print(
    f"Panel runs {model_based['timestamp'].min()} to {model_based['timestamp'].max()}; the price "
    f"history ends {prices['timestamp'].max()} and the holdout {HOLDOUT_END}, so "
    f"{prices.filter(pl.col('timestamp') > pl.lit(HOLDOUT_END).cast(pl.Date)).height:,} rows were "
    "cut for falling past it."
)

# %% [markdown]
# <a id="what-the-burn-in-costs"></a>
#
# ### 预热的成本
#
# 模型特征要在估计窗口结束后才有定义，所以应如实报告前端缺口。`sequence_dataset` 会将空特征转为 `0.0`，归一化之后对应特征均值；这样，缺值行会被当作一次平均水平的观测输入拟合，且不会报错。将这些覆盖边界同时写入配套的摘要文件，可供后续步骤直接核对，无需手工重测。
#
# 覆盖率旁的分布汇总只用开发历史。均值与离散度会影响对特征的预期，留出期仍然封存时，不应把这部分数据纳入描述。

# %%
_dev = model_based.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START).cast(pl.Date))
display(
    pl.DataFrame(
        [
            {
                "feature": col,
                "first value": model_based.filter(pl.col(col).is_not_null())["timestamp"].min(),
                "rows with a value": model_based[col].drop_nulls().len(),
                "coverage": model_based[col].drop_nulls().len() / model_based.height,
                "mean (development)": _dev[col].drop_nulls().mean(),
                "std (development)": _dev[col].drop_nulls().std(),
            }
            for col in FEATURE_COLS
        ]
    )
)
_covered = model_based.filter(in_validation_windows())
# 显示文字：各折的验证日期覆盖情况，即模型实际会读取的范围：
print(
    "Coverage over the sessions the folds validate on, which is what a model actually reads: "
    + ", ".join(
        f"{col} {_covered[col].drop_nulls().len() / _covered.height:.1%}" for col in FEATURE_COLS
    )
)

# %% [markdown]
# 表格与配套摘要文件一起写出。摘要是依据数值计算的短字符串：两个表若持有相同数值，摘要相同；数值一旦改变，摘要便会变化。文件还记录输入摘要，因此可形成溯源链，下游能查出特征值是否改变，以及变化是否来自上游输入。构建特征表的唯一输入是价格面板。由于计算不再由折约束，这一步无需读取标签。

# %%
record = write_model_based(
    model_based,
    FEATURES_DIR / "model_based.parquet",
    keys=KEY_COLS,
    feature_columns=FEATURE_COLS,
    time_column="timestamp",
    fold_column=None,
    written_by=f"case_studies/{CASE_STUDY_ID}/04_model_based_features.py",
    inputs={"load_etfs": value_digest(prices)},
    metadata={
        "hmm": {
            "burnin": HMM_BURNIN_SESSIONS,
            "refit_every": HMM_REFIT_SESSIONS,
            "n_states": STATE_COUNT,
            "n_restarts": N_RESTARTS,
            "n_estimations": hmm_fit_df.height,
        },
        "garch": {
            "burnin": GARCH_BURNIN_SESSIONS,
            "refit_every": GARCH_REFIT_SESSIONS,
            "n_estimations": garch_fit_df.height,
            "n_symbols": int(garch_features["symbol"].n_unique()),
        },
        "freeze_after": HOLDOUT_START,
    },
)
print(f"Wrote {display_path(FEATURES_DIR / 'model_based.parquet')}")
# 显示文字：摘要 `{record['digest']}`，`{record['n_rows']:,}` 行
print(f"  digest {record['digest']}, {record['n_rows']:,} rows")

# %% [markdown]
# <a id="f-incremental-evaluation"></a>
#
# ## F. 增量评估
#
# 最后的问题是这些特征能否排列未来收益的截面。**信息系数**衡量某特征与随后实现收益之间的秩相关，先在同一交易日参与评分的资产间计算，再跨日取平均。它在这里用作初筛，不据此删除特征；与阶段 03 的公式特征的比较见 [`05_evaluation`](05_evaluation.ipynb)。
#
# 仅在折的验证日期评分。训练期评分衡量的是模型对自身拟合样本的描述程度；而提前读取留出期也违背封存的目的，因此同样排除。

# %%
val_features = model_based.filter(in_validation_windows())

scored = val_features.join(labels, on=["timestamp", "symbol"], how="inner").drop_nulls(
    subset=[PRIMARY_LABEL]
)
# 内连接可能丢掉任一侧的记录，应说明丢了多少及原因。
# 显示文字：`{val_features.height:,}` 行验证记录，其中 `{scored.height:,}` 行具有已实现的 `{PRIMARY_LABEL}`；其余 `{val_features.height - scored.height:,}` 行没有，原因是远期窗口超过价格历史末端，或 ETF 当时尚无报价。
print(
    f"{val_features.height:,} validation rows, of which {scored.height:,} carry a resolved "
    f"{PRIMARY_LABEL}; {val_features.height - scored.height:,} do not, being the sessions whose "
    "forward window runs past the end of the price history or whose ETF was not yet quoting."
)
# 显示文字：`{scored['timestamp'].n_unique():,}` 个交易日中有 `{scored['symbol'].n_unique()}` 只 ETF 参与评分。
print(
    f"{scored['symbol'].n_unique()} ETFs scored across {scored['timestamp'].n_unique():,} sessions."
)

# %% [markdown]
# 同一个交易日，各 ETF 的条件波动率不同，因此它的信息系数确实是截面秩相关系数。市场状态特征和差分价格特征则由所有 ETF 共享，每只 ETF 在同一天的取值完全相同，因此按这一构造，它们的截面相关系数为零。〔译注：原文称“为零”。严格来说，当天所有资产的特征秩都相同，秩的截面方差为零，因而秩相关系数未定义。这类特征无法区分当天各资产的排名。〕因此，这里改为沿时间轴计算这些特征与面板平均远期收益的相关系数。它衡量的是市场择时能力，条件波动率的截面系数衡量的是市场内部的资产排序能力，两类数值不能直接比较。
#
# 两类估计都需要使用考虑观测重叠的标准误。相邻交易日的远期收益窗口大部分重合，若把这些观测视为相互独立，就会大幅夸大统计证据的强度。对于逐日计算的截面系数序列，使用异方差与自相关一致估计量校正标准误，滞后阶数设为标签的预测期限。对于时间序列相关系数，使用平稳自助法，按块重采样以保留块内观测的依赖关系。
#
# 自助法使用 NumPy 的全局随机数流抽取区块，因此在进入循环前设定随机种子。否则，即使相关系数完全相同，每次运行得到的 p 值也会略有波动，多重比较校正后保留的特征数量也会随之变化。

# %%
DATE_LEVEL_COLS = [c for c in FEATURE_COLS if c not in GARCH_COLS]
feature_stats = {}

for feat in GARCH_COLS:
    rankable = scored.filter(pl.col(feat).is_not_null())
    ic_series = cross_sectional_ic_series(
        rankable,
        rankable,
        pred_col=feat,
        ret_col=PRIMARY_LABEL,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=MIN_CROSS_SECTION,
    )
    # 低于标的数下限的交易日仍会返回一行空系数。检查时应计算非空系数数目，若只数行，截面过窄、完全无法排序的全空序列也会误入下方校正。
    ic_series = ic_series.filter(pl.col("ic").is_not_null() & pl.col("ic").is_finite())
    # 显示文字：`{feat}`：有 `{ic_series.height:,}` 个交易日具备截面相关系数
    print(f"{feat}: {ic_series.height:,} sessions carry a cross-sectional coefficient")
    if ic_series.height < MIN_IC_SESSIONS:
        # 显示文字：不足 `{MIN_IC_SESSIONS}` 个，无法可靠修正序列依赖
        print(f"  fewer than {MIN_IC_SESSIONS}; not enough to correct for serial dependence")
        continue
    stats = compute_ic_hac_stats(ic_series, ic_col="ic", label_horizon=LABEL_HORIZON_DAYS)
    feature_stats[feat] = {
        "ic": stats["mean_ic"],
        "t_stat": stats["t_stat"],
        "p_value": stats["p_value"],
        "se": stats["hac_se"],
    }

# %%
panel_return = (
    scored.group_by("timestamp")
    .agg(pl.col(PRIMARY_LABEL).mean().alias("panel_ret"))
    .sort("timestamp")
)
# 目前按构造每个交易日只有一行：不再有同一日分属不同折的多份值。因此去重只是防护检查。
date_series = (
    val_features.select(["timestamp", *DATE_LEVEL_COLS])
    .unique(subset=["timestamp"], keep="first")
    .sort("timestamp")
    .join(panel_return, on="timestamp", how="inner")
    .drop_nulls()
)

np.random.seed(SEED)
for feat in DATE_LEVEL_COLS:
    x = date_series[feat].to_numpy()
    y = date_series["panel_ret"].to_numpy()
    keep = ~(np.isnan(x) | np.isnan(y))
    if keep.sum() < MIN_IC_SESSIONS:
        continue
    result = robust_ic(x[keep], y[keep], return_details=True)
    feature_stats[feat] = {
        "ic": result["ic"],
        "t_stat": result.get("t_stat", 0.0),
        "p_value": result.get("p_value"),
        "se": result.get("bootstrap_std", result.get("bootstrap_se", 0.0)),
    }

# %% [markdown]
# 上述特征都针对同一标签、同一批交易日初筛，逐个查看 p 值迟早会偶然遇到显著结果。Benjamini–Hochberg 程序对整组检验一起调整，控制所保留特征中预期假发现的比例，而非发生任意一次假阳性的概率。

# %%
evaluation = pl.DataFrame(
    [
        {
            "feature": feat,
            "kind": "cross-sectional" if feat in GARCH_COLS else "time-series",
            "ic": s["ic"],
            "t_stat": s["t_stat"],
            "p_value": s["p_value"],
            "se": s["se"],
        }
        for feat, s in feature_stats.items()
    ]
).sort("ic", descending=True)

_p = evaluation["p_value"].to_list()
if evaluation.height and all(v is not None for v in _p):
    _fdr = benjamini_hochberg_fdr(_p, alpha=0.05, return_details=True)
    evaluation = evaluation.with_columns(retained=pl.Series(_fdr["rejected"].tolist()))
else:
    evaluation = evaluation.with_columns(retained=pl.lit(False, dtype=pl.Boolean))
n_retained = int(evaluation.filter(pl.col("retained")).height)

display(evaluation)
# 显示文字：在 5% 水平通过 Benjamini–Hochberg 校正：`{evaluation.height}` 项中有 `{n_retained}` 项
print(f"Retained by Benjamini-Hochberg at 5%: {n_retained} of {evaluation.height}")

# %% [markdown]
# 条形图不绘置信区间。两类系数采用不同方法估计，统一绘制误差线容易暗示不可成立的比较。标准误列于上表，`kind` 列区分所用方法。

# %%
ordered = evaluation.sort("ic")
bar_fill = [
    (COLORS["blue"] if row["ic"] >= 0 else COLORS["copper"])
    if row["retained"]
    else COLORS["silver_muted"]
    for row in ordered.to_dicts()
]
bar_edge = [
    (COLORS["blue"] if row["ic"] >= 0 else COLORS["copper"])
    if row["retained"]
    else COLORS["neutral"]
    for row in ordered.to_dicts()
]

fig_ic, ax = plt.subplots(figsize=(9, max(3.0, 0.4 * ordered.height)))
ax.barh(
    ordered["feature"].to_list(),
    ordered["ic"].to_numpy(),
    color=bar_fill,
    edgecolor=bar_edge,
    linewidth=0.9,
)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
# 显示文字：验证日期的信息系数
# 实心表示在 5% 水平通过 Benjamini–Hochberg 校正，空心表示未通过
ax.set_xlabel(
    "Information coefficient on validation sessions\n"
    "Filled = retained by Benjamini-Hochberg at 5%; hollow = not retained"
)
# 显示文字：是否保留还取决于标准误，不能只看系数大小
ax.set_title(
    "Retention follows the standard error, not the size of the coefficient",
    loc="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
sns.despine()
# 显示文字：十四根水平条表示验证日期的信息系数，从最大正值到最大负值自上而下排列。实心条通过 5% 的 Benjamini–Hochberg 校正，空心条则未通过。是否保留并不随排序单调改变：同等长度的条中也有空心条位于实心条上方。
show_with_alt(
    fig_ic,
    "Fourteen horizontal bars of information coefficient on validation sessions, sorted from "
    "the largest positive at the top to the largest negative at the bottom. Filled bars are "
    "retained by Benjamini-Hochberg at 5 percent and hollow ones are not, and the two do not "
    "follow the ordering: hollow bars sit above filled ones of the same size.",
)

# %% [markdown] tags=["results"]
# 初筛使用上文统计的验证行，图旁表格列出所得系数、与各估计方法相适应的标准误，以及是否在 5% 水平通过 Benjamini–Hochberg 校正。系数幅度并非决定性因素：截面系数每天基于约一百只 ETF 估计，标准误远小于用单条时间序列估计的日期级系数，因此实心和空心并不会与排序一致。
#
# 初筛逐个衡量特征，此处不删除任何一项。它们在阶段 03 的公式特征之上能增加什么价值，由 [`05_evaluation`](05_evaluation.ipynb) 衡量。

# %% [markdown]
# <a id="g-what-the-artifact-holds-and-what-it-owes"></a>
#
# ## G. 产物实际包含什么，应覆盖什么
#
# 检查刚写出的文件要回答三个问题。第一，每列有多少空值、零值，主体与尾部相距多远，有无常量列？超过阈值要求给出解释，单凭阈值本身不能定论。
#
# 第二，标签所声明的每个键是否都有对应行？阶段 03 也用相同参照核查，所以能将两者缺口并列比较。
#
# 第三，也是上述两项无法回答的核心问题：**模型尚无足够估计窗口时，拟合得到的特征就没有定义。** 重估日程仍会为 ETF 的每个交易日写一行，只是让对应特征*值*在预热窗口内为空。因此即使某列在八分之一的面板上都没有值，按键统计的覆盖率也仍可能显示完整，下游读取的却是列。每个特征族都要由日程推导并声明允许缺失的前缀；出现在声明前缀以外的空值必须由本阶段解释。

# %%
report = quality_report(
    model_based,
    name="model-based features",
    key_columns=KEY_COLS,
    expected=label_universe(CASE_DIR, keys=KEY_COLS),
    keys=KEY_COLS,
    entity="symbol",
    session="timestamp",
)
render_quality_report(report)

# %% [markdown]
# <a id="where-each-columns-missing-values-sit"></a>
#
# ### 各列的缺失值位于何处
#
# 每种族的合理缺失按自身机制界定：状态模型须加总自身预热期及其所读波动率窗口；波动率模型要求每只基金分别预热；参考序列则在所跟踪基金尚未存在的全部交易日上都应缺失。

# %%
_sessions = label_universe(CASE_DIR, keys=KEY_COLS).select("timestamp").unique().sort("timestamp")


def _sessions_before(first_value: object) -> int:
    # 中文说明
    # 面板中严格早于某市场级序列首个有效值的交易日数。
    """Panel sessions strictly before a market-wide series has its first value."""
    return int(_sessions.filter(pl.col("timestamp") < first_value).height)


COLUMN_EXPECTATIONS: dict[str, dict[str, MissingExpectation]] = {}
for _col in REGIME_COLS:
    COLUMN_EXPECTATIONS[_col] = {
        "leading": (
            HMM_BURNIN_SESSIONS + VOL_WINDOW,
            f"{HMM_BURNIN_SESSIONS} sessions of regime burn-in on top of the "
            f"{VOL_WINDOW}-session realized volatility the model reads",
        )
    }
for _col in GARCH_COLS:
    COLUMN_EXPECTATIONS[_col] = {
        "leading": (
            GARCH_BURNIN_SESSIONS + 1,
            f"{GARCH_BURNIN_SESSIONS} sessions of volatility burn-in per ETF, plus the session "
            "whose return opens the series",
        )
    }
for _col in ffd_cols:
    _first = ffd_features.filter(pl.col(_col).is_not_null())["timestamp"].min()
    COLUMN_EXPECTATIONS[_col] = {
        "leading": (
            _sessions_before(_first),
            f"the reference series has no observation before {str(_first)[:10]}",
        )
    }

gaps = explain_column_gaps(
    model_based,
    columns=FEATURE_COLS,
    entity="symbol",
    session="timestamp",
    expected=COLUMN_EXPECTATIONS,
)
render_column_gaps(gaps)

# %%
_residual = gaps["residual"].height
# 显示文字：`{model_based.height:,}` 个键，`{len(FEATURE_COLS)}` 个列；有 `{_residual:,}` 个空值位于所有声明均未覆盖的位置
print(
    f"{len(FEATURE_COLS)} columns over {model_based.height:,} keys; "
    f"{_residual:,} null value(s) sit where no declaration puts them"
)

# %% [markdown]
# **核验结论。** 此产物中的每个空值都落在某模型明确声明的前缀内，未解释的空值为零。
#
# 三列状态特征来自一条向全体 ETF 广播的市场级序列，因此 85 只基金都缺同样的 777 个交易日，等于状态模型预热的 756 日加上其读取的 21 日已实现波动率窗口。条件波动率按基金拟合，100 只基金每只都恰好缺 505 日，即各自的 504 日预热加产生首个收益所需的首日。基金上市晚只会推迟其日历上的预热日期，不会使预热更长。各分数阶差分参考序列也是市场级序列，从相应参考 ETF 上市时开始。缺口最大的是 HYG 的 318 日，原因在于样本开头该基金尚不存在。没有任何一列在序列中间出现空值；若有，窗口长度无法解释，才需要修复。
#
# 另有两个数值需要说明。标签标的池未声明的 500 个键对应 100 只基金和样本末尾的五个交易日，即 2025-12-24 至 2025-12-31。远期收益需要五天未来数据，样本已经结束，因此末端可能有特征而无标签，这是合理的；建模阶段会按标签连接。`regime_transition` 的尾部比率被标记，则符合特征的设计：几乎所有交易日离开当前状态的概率都接近零，只在少数真正转变状态的日期急升，天然呈右侧长尾，并非尺度错误。与它共享同一市场状态的另外两列 `regime_prob_stress` 和 `regime_log_duration` 均在阈值内。
#
# 本阶段通过核验。
#
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **按重估日程拟合。** 若在每折完整训练窗口估参，却从该窗口开头开始递推，早期训练行就会使用以随后数年数据估计的参数。先预热、拟合、输出至下个重估点，再用截至新时点的全部历史重估，可避免任何位置出现这一问题。
# - **由重估日程界定估计范围。** 当每行使用哪组参数不再由折决定，产物也不需要折列：每只资产每个交易日一个值，无论哪个折读取都相同。采用不同折边界的两个标签，也不会为同日特征给出彼此矛盾的值。
# - **到留出边界冻结参数，继续生成特征。** 最后一本笔记本仍需对留出期评分。用期内收益配合期前最后估计的系数生成特征，使期内数据影响当前数值，却不参与任何参数的估计。
# - **使用滤波推断。** 给定参数后，模型通常有多种方式处理序列；事后更准确的方法一般会读取全序列。应查找仅对过去数据取条件的方法，若库的便捷默认值使用未来观测，用作特征就会产生前视偏差。
# - **可事先固定的选择尽量固定。** 差分阶数预先指定，使变换不需根据全样本估参，从根本上消除一条泄漏途径。对预设选择也应实际检验，本例用平稳性检验展示结果。
# - **直接检验性质。** 删掉某个交易日之后的观测，不应使其当日值变化。C.3 截断并重新递推一条序列验证这一点，因为笔记本即使在正文里宣称符合因果时序，也可能在无报错地运行时发生泄漏。
# - **报告预热。** 模型特征往往起步较晚，缺值会在后续若干阶段被悄然替换成特征均值。因此将各列的首个有效日期同时写入结果表和摘要配套文件。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - **状态特征在同一日对每只 ETF 都相同。** 只有与跨资产变化的量交互，它才能帮助资产排序。它自身没有截面信息，因此此处将它与面板平均收益作时间序列比较。
# - **估计窗口不断扩展。** 每次重估都读取此前完整历史，因此结构突变一旦发生就不会从估计中自然移出。执行器也支持滚动窗口。两种哪一种适合这个市场，是本篇未回答的实证问题。
# - **新上市的 ETF 头两年没有条件波动率。** 每只基金必须用自身历史完成预热，不能提前支付成本，所以此特征的覆盖范围会随样本推进而扩大，见第 E 节的表。
# - **留出期使用的参数会比其他日期更旧。** 在留出期前，每项特征的系数最多来自一个重估间隔以前；留出期则始终沿用期前最后一次估计，参数随窗口推进逐渐变旧。这是封存数据不参与估参的代价。
# - **十条参考序列代表面板中的各资产类别。** 它们是为覆盖标的范围而选的，并非从数据中推导；换一组十条序列，模型就会读到不同特征。
# - **评估为单变量初筛。** 每个特征单独衡量，因此不能说明它在其他模型特征或阶段 03 的公式特征之上还能增加什么，这由 [`05_evaluation`](05_evaluation.ipynb) 评估。
