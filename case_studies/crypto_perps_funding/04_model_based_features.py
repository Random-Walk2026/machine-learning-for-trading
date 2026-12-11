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
# <a id="crypto-perpetuals-features-that-are-themselves-model-output"></a>
#
# # 加密货币永续合约：用模型输出作特征
#
# 到目前为止，本案例中的特征都是对历史 K 线做算术运算得出的。资金费率的滚动 z 分数、溢价的百分位数、已实现波动率，各自都有一个公式，拿到一列数字就能手算。本笔记本构建另一类特征：用每个交叉验证折内的历史数据**拟合统计模型**，再将模型对后续 K 线给出的估计作为特征输出。
#
# 这里选用两个模型，因为它们能回答上述算术运算无法回答的问题：
#
# - 为每个永续合约分别拟合一个 **GJR-GARCH(1,1)** 波动率模型。它估计收益率冲击如何影响次日的方差，并单独估计下行冲击会带来多少*额外*影响。滚动标准差会把这种不对称性平均掉。模型为每根 K 线输出向前一步的条件波动率预测。
# - 用全市场实际结算的资金费率横截面拟合一个**双状态高斯隐马尔可夫模型**。它估计两种资金费率状态及其相互转换的概率，输出每次结算时市场处于压力状态的概率。
#
# **资金费用**是本笔记本的核心。永续合约没有到期日，因此交易所要求多空一方每八小时按一个很小的费率向另一方付款，使合约价格贴近现货价格。这个费率就是当期结算的资金费率，状态模型读取的正是它在各合约间的横截面。
#
# **读取**：`features/financial.parquet` 是 [`03_financial_features`](03_financial_features.ipynb) 生成的特征矩阵，状态模型用其中的资金费率列拟合；`labels/fwd_ret_8h.parquet` 来自 [`02_labels`](02_labels.ipynb)，仅用于最后的评估；此外还读取永续合约的原始 8 小时 K 线。
#
# **写入**：`features/model_based.parquet`，每个品种在每个结算时点占一行，另附一个摘要文件。从 [`06_linear`](06_linear.ipynb) 开始，每个拟合模型的笔记本都调用 `utils.modeling.load_modeling_dataset` 读取该文件，组装训练数据表。文件没有折编号列：每个结算时点只有一个值，由严格早于该时点估计的参数生成，之后哪一折选中这一行都不会改变它。
#
# **读完后你将能够**
#
# 1. 解释为什么用估计参数构建的特征可能引入前视偏差，而只用历史价格构建的特征不会，以及估计窗口在其中起什么作用。
# 2. 按贯穿整个历史区间的重拟合计划拟合波动率模型和状态模型，并分别向前递推，使每个结算时点的特征值都不使用根据此后结算数据估计的参数。
# 3. 从只见过历史数据的前向递推中读出状态概率，并解释它与同一模型看完整个序列后给出的概率有何不同。
# 4. 把拟合参数当作时间序列而非常数来解读，据此判断按当前频率重新拟合是否有用。
# 5. 衡量这些特征的横截面排序能力是否优于已有的价格和资金费率特征，并按筛查的特征数量校正显著性检验，避免把每项检验都当成唯一的一次检验来解读。
#
# **本书参考章节**：第 9 章，第 9.3 节（波动率模型）和第 9.5 节（市场状态模型）。
#
# **前置条件**：[`02_labels`](02_labels.ipynb) 写入前瞻收益率文件；[`03_financial_features`](03_financial_features.ipynb) 写入特征矩阵。前推验证的方案从 `config/setup.yaml` 读取。

# %%
# 中文说明
# 加密货币永续合约资金费率：从拟合的 GJR-GARCH 模型和资金费率状态 HMM 提取特征。
"""Crypto perps funding: model-based features from a GJR-GARCH fit and a funding-regime HMM."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from arch import arch_model
from hmmlearn.hmm import GaussianHMM
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.research.holdout import build_holdout_cv
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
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
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_crypto_perps
from utils.artifact_specs import (
    load_setup_config,
    resolve_label_buffer,
    resolve_label_horizon,
)
from utils.cv_splits import (
    generate_cv_splits,
    load_evaluation_config,
    normalize_label_buffer,
)
from utils.modeling import load_modeling_dataset
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "crypto_perps_funding"
SEED = 42
MAX_SYMBOLS = 0  # 取 0 时保留配置中的全部品种
_SETUP = load_setup_config(CASE_STUDY_ID)
PRIMARY_LABEL = _SETUP["labels"]["primary"]
MIN_TRAIN_BARS = _SETUP["model_based"]["min_train_bars"]
HMM_N_RESTARTS = _SETUP["model_based"]["hmm"]["n_restarts"]
HMM_TOL = _SETUP["model_based"]["hmm"]["tol"]
GARCH_REFIT_EVERY = _SETUP["model_based"]["garch"]["refit_every"]
HMM_REFIT_EVERY = _SETUP["model_based"]["hmm"]["refit_every"]

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 两个模型的拟合设置都在 `config/setup.yaml` 中声明，再在这里赋给变量，因此每个数值只需指定一次。下面的单元格在打印每个数值时也说明它控制什么，因为单看变量的值，读者无从知道为什么这样取值。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"
FEATURES_DIR = CASE_DIR / "features"

BAR_HOURS = _SETUP["features"]["bar_hours"]
_MODEL_BASED = _SETUP["model_based"]
VOL_ZSCORE_WINDOW = _MODEL_BASED["garch"]["vol_zscore_window"]
VOL_ZSCORE_CLIP = _MODEL_BASED["garch"]["zscore_clip"]
HMM_N_STATES = _MODEL_BASED["hmm"]["n_states"]
MIN_CROSS_SECTION = _MODEL_BASED["incremental_ic"]["min_cross_section"]
MIN_DECISION_TIMES = _MODEL_BASED["incremental_ic"]["min_decision_times"]

LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, _SETUP)
LABEL_HORIZON = resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, _SETUP)
assert LABEL_BUFFER, f"No label buffer configured for {PRIMARY_LABEL}"
# 下面的 Newey-West 滞后阶数按决策时点数计算，而非按小时计算，因此在这里将配置的期限一次性换算为结算 K 线数。换算使用 `normalize_label_buffer`，因为配置字符串是 "8H"，而 pandas 已弃用 "H"，直接对原值调用 `pd.Timedelta` 会在页面上输出 FutureWarning。登记训练运行时，参与哈希计算的是配置字符串本身，因此保留声明的原值。这个辅助函数能识别单位，并非简单地调用 `.lower()`："21D" 仍是 "21D"。
LABEL_BUFFER_DELTA = pd.Timedelta(normalize_label_buffer(LABEL_BUFFER))
LABEL_HORIZON_BARS = round(LABEL_BUFFER_DELTA / pd.Timedelta(hours=BAR_HOURS))

set_global_seeds(SEED)

# %%
_days = VOL_ZSCORE_WINDOW * BAR_HOURS / 24
# 显示文字：永续合约的资金费用每 `{BAR_HOURS}` 小时结算一次，因此每根 K 线对应一次结算。
print(f"Perpetual funding settles every {BAR_HOURS} hours, so a bar is one settlement.")
# 显示文字：每个序列在产生首个特征值之前都要经历 `{MIN_TRAIN_BARS:,}` 个结算期（`{MIN_TRAIN_BARS * BAR_HOURS / 24:.0f}` 天）的预热；上市太晚、无法完成预热的永续合约没有任何波动率特征。
print(
    f"Each series pays a burn-in of {MIN_TRAIN_BARS:,} settlements "
    f"({MIN_TRAIN_BARS * BAR_HOURS / 24:.0f} days) before its first value; a perpetual "
    "listed too late to pay it carries no volatility feature at all."
)
# 显示文字：此后，波动率模型每隔 `{GARCH_REFIT_EVERY}` 个结算期重新估计参数，状态模型每隔 `{HMM_REFIT_EVERY}` 个结算期重新估计参数，每次都使用截至当时的全部数据，进入留出集时即冻结参数。
print(
    f"Parameters are then re-estimated every {GARCH_REFIT_EVERY} settlements for the "
    f"volatility model and every {HMM_REFIT_EVERY} for the regime model, each time on "
    "everything up to that point, and frozen once the holdout opens."
)
# 显示文字：状态模型有 `{HMM_N_STATES}` 个状态。由于拟合算法只能找到局部最优解，每次重新拟合都从 `{HMM_N_RESTARTS}` 个起点分别出发，保留训练集上似然值最高的结果。
print(
    f"The regime model has {HMM_N_STATES} states and is refitted from "
    f"{HMM_N_RESTARTS} starting points at every refit, keeping the highest training "
    "likelihood, because the fitting algorithm only finds a local optimum."
)
# 显示文字：波动率 z 分数将当前预测值与同一序列此前 `{VOL_ZSCORE_WINDOW}` 个结算期（`{_days:.0f}` 天）的预测值比较，并将取值限制在 +/-`{VOL_ZSCORE_CLIP:g}` 以内，以免一次连环强平决定整个尺度。
print(
    f"The volatility z-score compares a forecast against its own trailing "
    f"{VOL_ZSCORE_WINDOW} settlements ({_days:.0f} days) and is bounded at "
    f"+/-{VOL_ZSCORE_CLIP:g} so one liquidation cascade cannot set the scale."
)
# 显示文字：最后的评估仅纳入至少有 `{MIN_CROSS_SECTION}` 个品种报价的结算时点，并仅在某个特征至少还剩 `{MIN_DECISION_TIMES}` 个这样的时点时报告其结果。
print(
    f"The evaluation at the end reads a settlement only where at least "
    f"{MIN_CROSS_SECTION} symbols quote at it, and reports a feature only where at "
    f"least {MIN_DECISION_TIMES} such settlements remain."
)
# 显示文字：要预测的标签是 `{PRIMARY_LABEL}`，其结果在决策后的第 `{LABEL_HORIZON_BARS}` 个结算时点确定（缓冲期为 `{LABEL_BUFFER}`）。
print(
    f"The label being predicted is {PRIMARY_LABEL}, which resolves "
    f"{LABEL_HORIZON_BARS} settlement(s) after the decision (buffer {LABEL_BUFFER})."
)

# %% [markdown]
# <a id="a-why-a-fitted-feature-is-different"></a>
#
# ## A. 拟合得到的特征有何不同
#
# 像 `premium_vol_24h` 这样的特征是历史 K 线的函数。只要给它截至某个结算时点的 K 线，无论文件中还有什么，每次返回的数值都一样。要让它用到未来信息，唯一的办法就是给它输入决策之后的 K 线。
#
# GARCH 拟合得到的条件波动率则不同。它是*参数*的函数，而这些参数是**根据一段 K 线数据估计出来的**。因此，估计窗口也是特征信息集的一部分，却不会显现在输出中：两份条件波动率文件的形状和列名可以完全一致，数值看起来也同样合理，但其中一份的每一行都可能包含整个样本的信息，另一份却只包含过去的信息。单看数值无法区分两者。
#
# 因此，上一阶段只有一条引入前视偏差的途径，这一阶段却有两条。
#
# **估计窗口可能延伸到决策时点之后。** 如果用 2020-2023 年的数据一次性拟合波动率模型，再为 2021 年的某根 K 线生成特征，那么该特征就已经包含了 2022 年波动率的变化信息。消除这种偏差的做法是在每一折内只用该折的训练 K 线拟合，然后固定参数，向前递推。验证窗口一开始，就不再重新估计任何参数。
#
# **即使拟合没有使用未来数据，推断本身也可能用到决策之后的信息。** 这是状态空间模型特有的问题，很容易忽略。隐马尔可夫模型有两种方式报告在 $t$ 时刻处于某个状态的概率。*滤波*概率 $P(z_t \mid x_{1:t})$ 以截至 $t$（含该时刻）的观测为条件。*平滑*概率 $P(z_t \mid x_{1:T})$ 则以整个序列为条件，包括 $t$ 之后的所有观测。库默认返回平滑概率，因为在回顾历史时，它是更好的估计。但它不能用作特征：随着后续结算数据到来，过去某个结算时点的数值会不断改变，任何实时系统都不可能在当时算出这个值。本笔记本输出滤波概率，具体做法见 C.2 节。
#
# 这两种隐患都不会触发报错。即使存在其中之一，笔记本依然能顺利运行，画出合理的图形，并报告一个看似可信的信息系数。事实上，系数还会略好一些，这恰恰是问题所在。因此，本笔记本通过实际执行断言来核验拟合窗口，而不只是用文字声称窗口无误。

# %% [markdown]
# <a id="b-the-fold-contract"></a>
#
# ## B. 各折的划分约定
#
# 在拟合任何模型之前，先确定前推验证方案：用哪段历史数据训练模型，随后在哪段数据上向前递推，以及留出集从何时开始。先定好边界，下面每次拟合时就能用断言核验，不必事后才检查。
#
# **前推验证**将历史数据划分成沿时间向前推进的多个折，每折先是训练窗口，随后是验证窗口，因此评估模型所用的 K 线始终晚于训练所用的 K 线。两者之间设有**隔离期**：间隔必须足够长，使最后一次训练决策的结果在验证窗口开始前就已确定。没有这个间隔，最后一根训练 K 线的标签就会在验证期内才实现，模型也就提前看到了部分即将用于评估它的数据。这里的标签是未来 8 小时的收益率，因此隔离期至少要有一个结算期。
#
# 边界由 `generate_cv_splits` 生成，下游的 `load_modeling_dataset` 也调用同一函数，传入的标签缓冲期和结果期限与这里相同。因此，数据生成端和使用端的边界从设计上就一致，无须依赖巧合。随后用断言逐折核验两点：隔离期覆盖标签缓冲期，且验证决策中最晚确定的结果也在留出集开始之前确定。

# %%
labels = pl.read_parquet(LABELS_DIR / f"{PRIMARY_LABEL}.parquet")
label_col = PRIMARY_LABEL

active_folds = [
    {
        "fold": split["fold"],
        "train_start": split["train_start"],
        "train_end": split["train_end"],
        "test_start": split["val_start"],
        "test_end": split["val_end"],
    }
    for split in generate_cv_splits(
        labels,
        case_study_id=CASE_STUDY_ID,
        label_buffer=LABEL_BUFFER,
        outcome_horizon=LABEL_HORIZON,
        date_col="timestamp",
    )
]
VALIDATION_FOLDS = list(active_folds)
VALIDATION_FOLD_IDS = {fold["fold"] for fold in VALIDATION_FOLDS}
_evaluation = load_evaluation_config(CASE_STUDY_ID)
holdout_start = pd.Timestamp(_evaluation["holdout_start"], tz="UTC")
holdout_end = pd.Timestamp(_evaluation["holdout_end"], tz="UTC")

# 显示文字：前推验证折数：`{len(VALIDATION_FOLDS)}`
print(f"Walk-forward folds: {len(VALIDATION_FOLDS)}")
for f in VALIDATION_FOLDS:
    embargo = f["test_start"] - f["train_end"]
    label_endpoint = f["test_end"] + LABEL_BUFFER_DELTA
    assert embargo >= LABEL_BUFFER_DELTA
    assert label_endpoint < holdout_start
    # 显示文字：折 `{f['fold']}`：拟合区间 [`{f['train_start']}` 至 `{f['train_end']}`]，向前递推区间 [`{f['test_start']}` 至 `{f['test_end']}`]，隔离期=`{embargo}`，最后一个结果于 `{label_endpoint}` 确定
    print(
        f"  Fold {f['fold']}: fitted on [{f['train_start']} to {f['train_end']}], "
        f"run forward over [{f['test_start']} to {f['test_end']}], embargo={embargo}, "
        f"last outcome resolves {label_endpoint}"
    )

# %% [markdown]
# <a id="the-holdout-fold-which-is-a-fold-like-the-others"></a>
#
# ### 留出折与其他折遵循相同的约定
#
# 验证折由 `generate_cv_splits` 划定。这里再追加一折。之所以在这里追加，而不留到下游推导，是因为**为留出集拟合模型需要特征，仅定义数据划分并不能生成特征**。`utils.modeling.append_holdout_fold_if_needed` 只向建模数据集添加划分边界，不生成任何数据行。因此，如果写出特征文件时漏掉了这一折，后续阶段再对该文件调用这个函数，就会发现无论在哪一折，留出窗口内都没有数据。这是该缺陷在加密货币案例中表现出来的一半。
#
# 这里不再单独推导留出折的边界。下游用 `build_holdout_cv` 重建留出集的拟合方案，所以直接向它获取边界。另写一套构造逻辑，就要多维护一处同步，而用于防止泄漏的这道检查此前已经实现过不止一次。
#
# 关键边界是 `train_end`。它比留出集的起始时点早一个标签缓冲期，按面板自身时间网格上的结算次数倒数。这样，最后一个训练标签的结果窗口会在进入留出集之前结束，而不会落在留出集内。缓冲期取本案例声明的**最宽**值，即 `fwd_ret_24h` 的 24H，相当于三个结算期。因为所有标签共用同一折，只有取最宽的缓冲期才能保证每个标签都不泄漏。
#
# 笔记本的其他部分无需改变。两个模型都是无监督模型，只读取价格和资金费率，从不读取标签，这里也没有在边界处截断任何一个输入序列。此前，留出窗口之所以没有数据行，唯一原因就是折列表未包含它。

# %%
_derived_holdout_cv = build_holdout_cv(
    {
        "label": PRIMARY_LABEL,
        "computation": {
            "cv": {
                "folds": [
                    {
                        "fold": f["fold"],
                        "train_start": str(f["train_start"]),
                        "train_end": str(f["train_end"]),
                        "val_start": str(f["test_start"]),
                        "val_end": str(f["test_end"]),
                    }
                    for f in VALIDATION_FOLDS
                ]
            }
        },
    },
    case_study=CASE_STUDY_ID,
    timeline=labels["timestamp"].unique().sort().to_list(),
    label=PRIMARY_LABEL,
)
_derived = _derived_holdout_cv["folds"][0]


def _utc(value) -> pd.Timestamp:
    # 中文说明
    # 返回 UTC 时间戳，无论传入的 ``value`` 带时区、不带时区，还是字符串。
    #
    # `build_holdout_cv` 返回各边界时沿用传入时间线的表示形式，因此输出是否带时区取决于数据本身，而非推导过程。本笔记本原先用 `tz_convert` 读取其中两个边界，用能设置时区的构造函数读取另两个边界。前者要求输入带时区，遇到不带时区的输入会报错 "Cannot convert tz-naive Timestamp"。生产数据的时间戳都带时区，因此这个差异一直没有显现；不带时区的时间线会先遇到使用 `tz_convert` 的那两个边界，导致笔记本运行失败。现在四个边界统一使用同一条规则，与下文判断哪些行符合条件时已采用的规则一致。
    """A UTC timestamp, whether ``value`` arrives aware, naive, or as a string.

    `build_holdout_cv` reports each boundary in whatever form the timeline it was handed
    carries, so the awareness of its output is a property of the data rather than of the
    derivation. This notebook read two boundaries with `tz_convert`, which requires an aware
    input and raises "Cannot convert tz-naive Timestamp" on a naive one, and the other two with
    a localizing constructor. Production timestamps are aware, so the difference never showed
    there; a tz-naive timeline reaches the `tz_convert` pair first and fails the notebook. One
    rule for all four, and it is the rule the eligibility rows further down already apply.
    """
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


holdout_fold = {
    "fold": int(_derived["fold"]),
    "train_start": _utc(_derived["train_start"]),
    "train_end": _utc(_derived["train_end"]),
    "test_start": _utc(_derived["val_start"]),
    "test_end": _utc(_derived["val_end"]),
}
HOLDOUT_FOLD_ID = holdout_fold["fold"]
assert HOLDOUT_FOLD_ID not in VALIDATION_FOLD_IDS, (
    "the holdout fold takes an id a validation fold already owns, so every consumer joining by "
    "fold id would read holdout-dated rows as validation data"
)
assert holdout_fold["train_end"] < holdout_start, (
    "the holdout fold trains through the boundary, so the last training label resolves inside "
    "the window it is meant to be judged against"
)
assert (holdout_fold["test_start"], holdout_fold["test_end"].date()) == (
    holdout_start,
    holdout_end.date(),
), "the derived holdout interval is not the one setup.yaml declares"
# 显示文字：留出折 `{HOLDOUT_FOLD_ID}`：拟合区间 [`{holdout_fold['train_start']}` 至 `{holdout_fold['train_end']}`]，向前递推区间 [`{holdout_fold['test_start']}` 至 `{holdout_fold['test_end']}`]；两者相隔 `{_derived_holdout_cv['request']['label_buffer_steps']}` 个结算期，在此时间网格上即为 `{_derived_holdout_cv['request']['label_buffer']}`，也是 `{_derived_holdout_cv['request']['label_buffer_label']}` 声明的最宽缓冲期
print(
    f"Holdout fold {HOLDOUT_FOLD_ID}: fitted on [{holdout_fold['train_start']} to "
    f"{holdout_fold['train_end']}], run forward over [{holdout_fold['test_start']} to "
    f"{holdout_fold['test_end']}]; the gap is "
    f"{_derived_holdout_cv['request']['label_buffer_steps']} settlements, which is "
    f"{_derived_holdout_cv['request']['label_buffer']} on this grid and the widest buffer "
    f"{_derived_holdout_cv['request']['label_buffer_label']} declares"
)
active_folds = [*VALIDATION_FOLDS, holdout_fold]
FOLDS_BY_DATE = sorted(active_folds, key=lambda item: item["test_start"])

# %% [markdown]
# 留出集中的数据一律不参与拟合，但向前递推会覆盖整个留出集；这一约束与验证折同样严格。这里的两个模型都是无监督模型，只读取价格和资金费率，从不读取标签。因此，只要估计窗口在留出集之前结束，拟合好的模型就能在整个留出集上向前递推，而不会看到任何不该看到的信息。留出折的估计窗口在留出集开始前三个结算期结束。
#
# 本笔记本以前只处理到开发阶段的各折，文中也说明了这一点。现在可以看到这样做的代价：输出文件在留出集的所有日期上都没有基于模型的特征。因此，为留出集重新训练时，要么关联到折 0 的特征，而其拟合窗口早在数年前就已结束，要么什么也找不到，两种错误都不会触发异常。
#
# 图中展示了每次估计的范围由什么限定。自本次改写后，限定范围的是重拟合计划，而非各折。顶部条带表示资金费率的历史区间：先是不产生特征值的预热期，然后是按既定频率重新估计参数的区间，最后是留出集，其间固定使用进入留出集前的最后一次参数估计。下方画出各折的窗口供参考。它们仍决定建模笔记本用哪些行训练和验证，但已不再决定这些行中的特征值。折编号按时间从近到远排列，因为 `generate_cv_splits` 从最近的开发数据开始向过去编号，所以折 1 的验证年份早于折 0。

# %%
# 两个模型都沿决策时间线的网格向前递推。各序列预热结束的确切时点相差几个结算期，因为较晚上市的永续合约也要从自己的上市时点开始预热。因此，图中标出的是公共网格上的预热期，而非某个序列的第一根有效 K 线。
_bars = labels["timestamp"].unique().sort()
_burnin_end = _bars[min(MIN_TRAIN_BARS, len(_bars) - 1)]

fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
_top = len(FOLDS_BY_DATE)
for start_ts, end_ts, color, name in (
    (_bars[0], _burnin_end, COLORS["recede"], f"burn-in, {MIN_TRAIN_BARS} settlements, no value"),
    (_burnin_end, holdout_start, COLORS["blue"], "re-estimated on the schedule"),
    (holdout_start, holdout_end, COLORS["amber"], "last estimate held fixed"),
):
    ax.barh(_top, end_ts - start_ts, left=start_ts, height=0.5, color=color, label=name)
for row, fold in enumerate(FOLDS_BY_DATE):
    # 显示文字：各折的验证窗口
    ax.barh(
        row,
        fold["test_end"] - fold["test_start"],
        left=fold["test_start"],
        height=0.4,
        color=COLORS["blue_light"],
        label="fold validation window" if not row else "",
    )
ax.axvline(holdout_start, color=COLORS["negative"], linewidth=1.2)
ax.set_xlim(_bars[0] - pd.Timedelta(days=30), holdout_end)
ax.set_yticks(
    [*range(len(FOLDS_BY_DATE)), _top],
    [*[f"Fold {f['fold']}" for f in FOLDS_BY_DATE], "Estimation"],
)
ax.set_ylim(-0.6, _top + 0.6)
# 显示文字：决策时间戳（UTC）
ax.set(xlabel="Decision timestamp (UTC)")
ax.legend(frameon=False, fontsize=7, loc="upper left", ncols=2)
# 显示文字：重拟合计划限定每次估计的范围，各折只负责选择数据行
# 显示文字：预热期、重新拟合期和参数冻结期，附各折窗口供参考
add_message_title(
    ax,
    "A schedule bounds every estimate; the folds only select rows",
    subtitle="Burn-in, refitting and frozen stretches, with the fold windows for reference",
)
fig.tight_layout()
# 显示文字：顶部条带横跨整段资金费率历史，分为三段：灰色起始段是没有特征值的预热期，深色段是重新估计参数的时期，琥珀色段从留出集边界开始，其间固定使用最后一次估计的参数。下方每折各有一条横条标出验证窗口，这些窗口均未延伸至留出集。
show_with_alt(
    fig,
    "A top bar spanning the funding history in three parts - a grey burn-in prefix carrying "
    "no value, a dark stretch over which parameters are re-estimated, and an amber stretch "
    "from the holdout boundary over which the last estimate is held fixed - above one bar per "
    "fold marking its validation window, none of which reaches the holdout.",
)

# %% [markdown]
# <a id="the-panel-the-models-are-fitted-on"></a>
#
# ### 用于拟合模型的面板数据
#
# 品种范围由 `config/setup.yaml` 声明的永续合约构成，面板是**非平衡面板**：每份合约从交易所上市当日才进入面板，此前的数据不作回填。这一点在这里比在上一个笔记本中更重要，因为上市后只需积累几根 K 线，滚动窗口就可能开始返回数值，而拟合模型必须先有足够长的历史数据，才有可能识别参数。
#
# 模型读取的是金融特征矩阵与标签连接而成的数据表，最后的评估也使用这张表评分。波动率模型另外加载原始 8 小时 K 线，并以每根 K 线的收盘时刻而非开盘时刻作为时间戳，因此每个结算时点的特征只使用当时已收盘的 K 线。
#
# 有一处数据衔接细节值得在这里就处理好。两个模型都通过 pandas 运行，返回的数据行带有微秒精度的时间戳，而从磁盘读取的所有数据表都使用毫秒精度的时间戳，两者却要按时间戳连接。因此，下面先读取一次面板自身的时间精度，在生成各模型的输出时就将时间戳转换到这一精度，无须等到某次连接失败才处理。

# %%
financial = pl.read_parquet(FEATURES_DIR / "financial.parquet")
financial_feature_cols = [c for c in financial.columns if c not in ("timestamp", "symbol")]
# 读取后立即计算哈希，先于下方的任何筛选，从而让本笔记本写出的文件记录它实际使用的源数据。
FINANCIAL_DIGEST = value_digest(financial)

training_frame = financial.join(labels, on=["timestamp", "symbol"], how="inner").select(
    ["timestamp", "symbol", *financial_feature_cols, label_col]
)
if MAX_SYMBOLS > 0:
    # 按行数从多到少排序，行数相同时明确按品种代码排序：在此面板中行数相同很常见，若按数据表原有顺序打破平局，多次运行的结果并不稳定。
    keep = (
        training_frame.group_by("symbol")
        .len()
        .sort(["len", "symbol"], descending=[True, False])
        .head(MAX_SYMBOLS)["symbol"]
        .to_list()
    )
    training_frame = training_frame.filter(pl.col("symbol").is_in(keep))
symbols = sorted(training_frame["symbol"].unique().to_list())
financial = financial.filter(pl.col("symbol").is_in(symbols))
training_frame = training_frame.sort(["timestamp", "symbol"])

prices = (
    load_crypto_perps(frequency=f"{BAR_HOURS}h")
    .filter(pl.col("symbol").is_in(symbols))
    .with_columns((pl.col("timestamp") + pl.duration(hours=BAR_HOURS)).alias("timestamp"))
    .sort(["symbol", "timestamp"])
)
n_symbols = len(symbols)
_missing = {"timestamp", "symbol", "close"} - set(prices.columns)
assert not _missing, f"the perpetual loader no longer returns {_missing}"
TIMESTAMP_DTYPE = financial.schema["timestamp"]

# 显示文字：特征矩阵：`{len(financial):,}` 行 x `{len(financial_feature_cols)}` 个特征
print(f"Feature matrix: {len(financial):,} rows x {len(financial_feature_cols)} features")
# 显示文字：与 `{PRIMARY_LABEL}` 连接后：`{len(training_frame):,}` 行，`{n_symbols}` 个品种
print(f"Joined to {PRIMARY_LABEL}: {len(training_frame):,} rows, {n_symbols} symbols")
# 显示文字：可用永续合约 K 线：`{prices['timestamp'].min()}` 至 `{prices['timestamp'].max()}`
print(f"Perpetual bars available: {prices['timestamp'].min()} to {prices['timestamp'].max()}")

# %% [markdown]
# 图中将每个品种可用的历史数据与两个训练窗口并列对照。读图时要看横条从哪里开始：如果永续合约在训练窗口内或窗口结束后才上市，那么在该折中就没有足够的历史数据用于拟合，波动率模型也就不会为它生成特征。正是这些缺口使输出文件覆盖的品种少于配置中的品种。下文会逐折打印实际品种数，无需等到下游才发现这一点。

# %%
coverage = (
    prices.group_by("symbol")
    .agg(pl.col("timestamp").min().alias("first"), pl.col("timestamp").max().alias("last"))
    .sort("first", descending=True)
)
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], layout="tight")
_VALIDATION_BY_DATE = [f for f in FOLDS_BY_DATE if f["fold"] in VALIDATION_FOLD_IDS]
for fold, color in zip(_VALIDATION_BY_DATE, (COLORS["recede"], COLORS["amber"]), strict=False):
    # 显示文字：折 `{fold['fold']}` 的估计窗口
    ax.axvspan(
        fold["train_start"],
        fold["train_end"],
        color=color,
        alpha=0.25,
        linewidth=0,
        label=f"fold {fold['fold']} estimation window",
    )
ax.barh(
    coverage["symbol"].to_list(),
    (coverage["last"] - coverage["first"]).to_list(),
    left=coverage["first"].to_list(),
    height=0.55,
    color=COLORS["blue"],
)
# 显示文字：决策时间戳（UTC）
ax.set(xlabel="Decision timestamp (UTC)")
ax.tick_params(axis="y", labelsize=6)
ax.legend(frameon=False, fontsize=7, loc="lower left")
# 显示文字：最新一批合约上市过晚，两个验证折都无法为其拟合模型
# 显示文字：各永续合约可用的 8 小时 K 线与两个估计窗口的对照
add_message_title(
    ax,
    "The newest listings arrive too late to be fitted in either validation fold",
    subtitle="Available 8-hour bars per perpetual, against the two estimation windows",
)
fig.tight_layout()
# 显示文字：横条按上市日期排列，表示各永续合约可用的 8 小时 K 线所覆盖的区间。背景中的两块阴影标出两个折的估计窗口；最近上市的三份合约，其 K 线都始于较晚的窗口之内或之后。
show_with_alt(
    fig,
    "Horizontal bars showing each perpetual's span of available 8-hour bars, sorted by "
    "listing date, with the two shaded fold estimation windows behind them; the three "
    "most recent listings begin inside or after the later window.",
)

# %% [markdown]
# <a id="c-the-two-fitted-models"></a>
#
# ## C. 两个需要拟合的模型
#
# 两个模型的处理方式相同。这套流程体现了本阶段的全部约束，值得在这里统一说明。
#
# 对基于模型的特征而言，某个结算时点之后的信息可能通过**两条**途径进入该时点的特征值。第一条是*条件信息集*，即计算 $t$ 时刻的值用到了哪些观测。第二条是*参数*，即估计 $\theta$ 用到了哪些观测。要使特征具有因果性，两者都不能使用 $t$ 之后的数据。很容易堵住第一条泄漏途径，却漏掉第二条。
#
# 改写前，本笔记本恰好就犯了这个错误。每个模型在每一折中都用该折的整个训练窗口拟合一次，然后从同一窗口的**起点**开始向前递推。前向递推确实只沿一个方向进行，因此条件信息集没有泄漏，笔记本中检查这一点的断言也都通过了。但是，对于位于某折训练窗口中间的结算时点，描述它的参数在估计时用到了最晚可至其后两年的结算数据。验证期的结算时点则在两条途径上都没有泄漏。结果，模型用同一特征列的一个版本训练，却用另一个版本评分。整个过程没有报错，因为每一折内部的数据行都自洽，输出文件也没有记录估计窗口。
#
# 新做法是采用**重拟合计划**，`cme_futures` 一直用这种方式生成 ARIMA 特征。先用 `MIN_TRAIN_BARS` 个结算期预热，再拟合模型并持续输出特征，直到下一个重拟合时点。届时用截至该时点的全部历史数据重新估计，如此继续，直至历史区间结束。每个结算时点的特征值所用的参数，都只根据严格早于该时点的结算数据估计，无论该时点后来用于训练、用于验证，还是完全没有用到。
#
# 这带来三项改进：
#
# - **估计范围不再受折边界限定**，因此输出文件不含 `fold` 列。每个 `(symbol, timestamp)` 只有一个值，无论哪一折选中这一行，取值都一样。文件大小相应缩小到原来的折数分之一，标签变体在读取时，也不会再遇到其所需窗口未被主标签的折划分覆盖的问题。
# - **预热期清晰可见。** 每个序列的前 `MIN_TRAIN_BARS` 个结算时点都没有特征值，因为当时这个特征确实还不存在。旧方案借用了未来数据，才在这些位置生成了数值。
# - **这一性质可以检验。** 删除历史数据的最后一年，重新向前递推，保留下来的每个值都应保持不变。按折冻结参数的拟合方式通不过这项检验。
#
# 留出集是整个递推过程中唯一停止重新估计参数的区间。无论递推看起来多么符合因果顺序，只要用留出集的结算数据重新拟合系数，就已经用留出集估计了参数。因此，整个留出集都沿用进入留出集前的最后一次估计。下方驱动代码中的 `freeze_after` 就是为此设置的。
#
# <a id="c1-conditional-volatility-per-perpetual"></a>
#
# ### C.1 各永续合约的条件波动率
#
# 在 **GARCH** 模型中，今天的方差取决于昨天的方差和昨天收益率的平方。这解释了为什么平静的一周之后往往又是平静的一天，而剧烈波动的一周之后往往又是剧烈波动的一天。**GJR-GARCH** 增加了一项：当收益率为负时，其平方项的权重更大。这里之所以要拟合模型，就是为了捕捉这种不对称性，因为滚动标准差对同等幅度的下跌和上涨赋予相同的权重。在加密货币永续合约中，两者的差别很大，因为下跌会触发杠杆多头头寸强平，而被迫卖出又会进一步推动价格变动。
#
# 方差递推公式写作
#
# $$h_t = \omega + \alpha \varepsilon_{t-1}^2 + \gamma \varepsilon_{t-1}^2
#   \mathbb{1}[\varepsilon_{t-1} < 0] + \beta h_{t-1}$$
#
# 其中，$\varepsilon_t$ 是收益率，$\alpha$ 表示普通冲击对方差的影响程度，$\gamma$ 表示下行冲击的额外影响程度，$\beta$ 表示昨天的方差有多少延续到今天。新息服从 Student-t 分布，而非正态分布，因为加密货币 8 小时收益率中的极端观测远比正态分布所预期的多；若采用正态分布拟合，模型会调高每根 K 线共用的 $\omega$ 来弥补这一差异。


# %%
def between(data, start: pd.Timestamp, end: pd.Timestamp):
    # 中文说明
    # 以时间为索引的序列或数据框中落在指定闭区间内的部分。
    """The part of a time-indexed series or frame inside a closed interval."""
    return data.loc[(data.index >= start) & (data.index <= end)]


def fit_gjr_garch(returns: pd.Series) -> dict | None:
    # 中文说明
    # 用单个合约的训练期收益率拟合新息服从 Student-t 分布的 GJR-GARCH(1,1) 模型。
    """Fit GJR-GARCH(1,1) with Student-t innovations on one symbol's training returns."""
    if len(returns) < 100 or returns.std() < 1e-10:
        return None
    try:
        model = arch_model(returns * 100, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="StudentsT")
        result = model.fit(disp="off", show_warning=False)
    except Exception:
        return None
    # 递推初值和截断上下界就在这里根据训练残差确定，并与系数一同传递。`arch` 会根据传入的样本推导这两者，而下方滤波器接收的样本一直延伸到当前输出区块的末尾，因此若在滤波时推导，就会读到该区块自己的结算数据。`variance_bounds` 为每个观测值给出一对上下界。取训练窗口中最低的下界和最高的上界，作为整个前推过程的固定边界。
    residuals = np.asarray(result.resid, dtype=float)
    bounds = result.model.volatility.variance_bounds(residuals)
    return {
        "params": result.params,
        "gamma": result.params.get("gamma[1]", 0),
        "backcast": float(result.model.volatility.backcast(residuals)),
        "bounds": (float(np.min(bounds[:, 0])), float(np.max(bounds[:, 1]))),
        "coefficients": {
            name: float(result.params.get(f"{name}[1]", float("nan")))
            for name in ("alpha", "gamma", "beta")
        },
    }


# %% [markdown]
# 拟合和滤波分两次调用，关键就在于将它们分开。`fit` 搜索最能解释训练期收益率的参数，`fix` 则接受给定参数，只用它们运行方差递推。把训练期和验证期的收益率一起传给 `fix`，就能得到该折每根 K 线的条件方差，而递推所用的参数仍然只来自训练窗口。
#
# 在库返回的结果上还要多算一步。值得弄清楚这一步，因为用这种方式构造的波动率特征都会遇到同样的一期错位。库在第 $t$ 根 K 线上给出的条件方差是**这根 K 线本身**的方差：它根据 $t-1$ 时的冲击计算，代表预测者在 $t-1$ 时对眼下刚收盘的这根 K 线所能作出的预测。在 $t$ 时作决策，已经能看到刚实现的收益率，因此在 $t$ 时输出那个方差，就丢掉了最近一次观测，而波动率模型恰恰赋予这次观测最大的权重。将递推向前推进一步，即 $h_{t+1} = \omega + (\alpha + \gamma \mathbb{1}[\varepsilon_t < 0])
# \varepsilon_t^2 + \beta h_t$，得到的才是 $t$ 时的决策实际面临的下一根 K 线的方差，而且等式右侧每一项在 $t$ 时都已知。


# %%
def frozen_garch_path(fitted: dict, returns_prefix: np.ndarray) -> np.ndarray:
    # 中文说明
    # 为序列前缀中的每根 K 线给出一步超前波动率预测和拟合得到的不对称系数。
    #
    # ``returns_prefix`` 是该合约从第一根 K 线到当前输出区块末尾的收益率序列，因此递推从序列起点开始，恰好推进至调用方指定的位置。整个过程中参数保持固定，只有代入递推的收益率随时间变化。
    """One-step-ahead volatility and the fitted asymmetry, for every bar of a prefix.

    ``returns_prefix`` is the symbol's return series from its first bar up to the end of the
    block being emitted, so the recursion starts where the series does and reaches exactly as
    far as the caller asked. The parameters are held fixed throughout; only the returns
    flowing through them change.
    """
    params = fitted["params"]
    omega, alpha, gamma, beta = (
        float(params[name]) for name in ("omega", "alpha[1]", "gamma[1]", "beta[1]")
    )
    shock = np.asarray(returns_prefix, dtype=float) * 100
    # 这里使用 `garch11_conditional_volatility`，而非 `arch_model(...).fix(params)`。两者运行相同的递推，但 `arch` 会根据传入的数组重新计算残差、用于初始化 h_0 的回推估计值以及方差上下界。这里的数组一直延伸到当前输出区块的末尾，因此这三项在影响某个时点的特征值时，都用到了该时点之后的结算数据。在 arch==8.0.0 上实测，将样本从 1,500 个观测值扩展到 2,000 个，两次计算共有的 1,500 个观测值对应的结果最多变化 0.19%。变化虽小，却恰好通过这套前推流程要封堵的途径引入了未来信息。初值和上下界均来自 `fit`，仅用训练期的结算数据计算。
    variance = (
        garch11_conditional_volatility(
            shock,
            mu=0.0,
            omega=omega,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            backcast=fitted["backcast"],
            bounds=fitted["bounds"],
        )
        ** 2
    )
    forecast = omega + (alpha + gamma * (shock < 0)) * shock**2 + beta * variance
    return np.column_stack(
        [np.sqrt(forecast) / 100, np.full(len(returns_prefix), float(fitted["gamma"]))]
    )


# %% [markdown]
# 下方的特征提取过程逐个处理合约：截取训练期收益率，拟合模型，固定参数运行递推，并同时返回特征行和拟合实际使用的时间区间。循环后的断言读取的就是这个区间。仅在文字中声称拟合没有超出训练窗口并不能说明问题，检查时必须根据实际执行的拟合重新确定窗口。


# %%
def extract_symbol_garch(
    close: pd.Series, symbol: str
) -> tuple[pl.DataFrame, dict | None, list[dict]]:
    # 中文说明
    # 沿单个合约的完整收益率历史向前递推，按计划重新拟合。
    #
    # 返回输出的数据行，以及前推过程实际使用了哪些数据的记录。记录中保存的是最后一个估计窗口，因为现在整个过程不再共用单个窗口。各次估计的数据来源由重拟合计划确定，循环后的断言依据 ``refit_boundaries`` 核对记录，而非依据某一折。
    """Walk one symbol's whole return history, refitting on the schedule.

    Returns the emitted rows and a record of what the walk consumed. The record carries the
    LAST estimation window rather than a single one, because there is no single one any more:
    the schedule is the provenance, and the assertion after the loop checks it against
    ``refit_boundaries`` rather than against a fold.
    """
    # 仅当上一根 K 线与当前 K 线恰好相隔一个 K 线周期时，才保留该期收益率。2022 年的两次服务中断期间，交易所未发布部分合约的 K 线。跨越一次中断的价格变化累积了数日的行情，方差递推却会把它当作单个结算周期的冲击。
    one_bar_back = close.index.to_series().diff() == pd.Timedelta(hours=BAR_HOURS)
    returns = close.pct_change()[one_bar_back.to_numpy()].dropna()
    if len(returns) <= MIN_TRAIN_BARS:
        return pl.DataFrame(schema=GARCH_SCHEMA), None, []
    freeze_after = int((returns.index < holdout_start).sum())
    fits: list[dict] = []

    def fit(train: np.ndarray) -> dict:
        fitted = fit_gjr_garch(pd.Series(train[:, 0]))
        if fitted is None:
            raise RuntimeError("GJR-GARCH did not fit")
        fits.append(
            {
                "symbol": symbol,
                "fit_end": returns.index[len(train) - 1],
                "n_fit": len(train),
                **fitted["coefficients"],
            }
        )
        return fitted

    values = walk_forward_feature(
        returns.to_numpy().reshape(-1, 1),
        timestamps=returns.index.to_numpy(),
        burnin=MIN_TRAIN_BARS,
        refit_every=GARCH_REFIT_EVERY,
        freeze_after=freeze_after,
        fit=fit,
        apply=lambda fitted, prefix: frozen_garch_path(fitted, prefix[:, 0]),
        n_features=2,
        on_fit_error="skip",
    )
    if not fits:
        return pl.DataFrame(schema=GARCH_SCHEMA), None, []
    frame = pl.DataFrame(
        {
            "timestamp": [
                pd.Timestamp(ts, tz="UTC") if ts.tzinfo is None else ts for ts in returns.index
            ],
            "symbol": [symbol] * len(returns),
            "garch_cond_vol": values[:, 0],
            "garch_asymmetry": values[:, 1],
        },
        schema=GARCH_SCHEMA,
        # `walk_forward_feature` 用 NaN 标记预热期及所有跳过的区块，polars 会把 NaN 保留为浮点值，而非空值。如果不做这项转换，下方的空值删除操作就会保留所有预热期行，`first_valid` 就会报告序列起点而非预热期终点，输出文件中这一列在前 500 个结算时点都没有可用值，空值计数却会显示为零。
        nan_to_null=True,
    ).drop_nulls(subset=["garch_cond_vol"])
    provenance = {
        "symbol": symbol,
        "n_bars": len(returns),
        "n_refits": len(fits),
        "first_valid": frame["timestamp"].min(),
        "last_fit_ends": fits[-1]["fit_end"],
    }
    return frame, provenance, fits


# %% [markdown]
# 这个循环只负责调度。各合约彼此独立，分别沿各自的完整历史向前递推一次。打印出的数量是历史数据足以完成预热的永续合约数。

# %%
close_by_symbol = {
    symbol: prices.filter(pl.col("symbol") == symbol)
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")["close"]
    for symbol in symbols
}

GARCH_SCHEMA = {
    "timestamp": TIMESTAMP_DTYPE,
    "symbol": pl.String,
    "garch_cond_vol": pl.Float64,
    "garch_asymmetry": pl.Float64,
}

garch_frames = []
garch_provenance = []
garch_coefficients: list[dict] = []
for symbol in symbols:
    frame, provenance, fits = extract_symbol_garch(close_by_symbol[symbol], symbol)
    if provenance is None:
        continue
    garch_frames.append(frame)
    garch_provenance.append(provenance)
    garch_coefficients.extend(fits)
garch_df = pl.concat(garch_frames) if garch_frames else pl.DataFrame(schema=GARCH_SCHEMA)
# 显示文字：波动率模型：`{len(garch_provenance)}`/`{n_symbols}` 个永续合约完成了 `{MIN_TRAIN_BARS}` 个结算周期的预热，共重新拟合 `{sum((record['n_refits'] for record in garch_provenance)):,}` 次，输出 `{garch_df.height:,}` 行
print(
    f"Volatility model: {len(garch_provenance)}/{n_symbols} perpetuals cleared the "
    f"{MIN_TRAIN_BARS}-settlement burn-in, "
    f"{sum(record['n_refits'] for record in garch_provenance):,} refits in total, "
    f"{garch_df.height:,} rows"
)

# %% [markdown]
# 下面根据每次前推实际使用的数据，重新核验有无信息泄漏，而不只靠文字声明。必须同时满足两个条件，分别对应本节开头提到的两条信息渠道。
#
# **每个特征值都必须出现在其参数估计完成之后。** 这是整个重拟合计划应满足的条件，单看某一次拟合无法判断。因此要对照计划检查：第一个有值的结算时点必须紧接预热期，重拟合次数也必须与 `refit_boundaries` 为该长度的序列给出的次数一致。
#
# **所有参数的估计都不使用留出集。** 对每个合约而言，最后一个估计窗口都在留出期开始前结束。

# %%
garch_windows = pl.DataFrame(garch_provenance)
for record in garch_provenance:
    scheduled = refit_boundaries(record["n_bars"], MIN_TRAIN_BARS, GARCH_REFIT_EVERY)
    frozen = [pair for pair in scheduled if pair[0] <= record["n_bars"]]
    assert record["n_refits"] <= len(frozen), (
        f"{record['symbol']}: {record['n_refits']} refits against a schedule of {len(frozen)}"
    )
    assert record["last_fit_ends"] < holdout_start, (
        f"{record['symbol']}: an estimation window reaches {record['last_fit_ends']}, "
        f"at or past the holdout boundary {holdout_start}"
    )
# 显示文字：共完成 `{len(garch_windows)}` 次波动率前推、`{garch_windows['n_refits'].sum():,}` 次重拟合，所有拟合均未使用 `{holdout_start}` 当时或之后的结算数据。所有合约中最早出现特征值的时间为 `{garch_windows['first_valid'].min()}`，对应的是该合约自身预热期的结束，而非某一折的开始。
print(
    f"{len(garch_windows)} volatility walks, "
    f"{garch_windows['n_refits'].sum():,} refits, none of them estimated on a settlement at or "
    f"after {holdout_start}. The earliest value any symbol carries is "
    f"{garch_windows['first_valid'].min()}, which is its own burn-in ending rather than a "
    "fold opening."
)

# %% [markdown]
# 接下来生成一个衍生列。条件波动率表示波动水平，而不同永续合约的典型波动率可相差三倍，难以直接比较。因此，用各合约自身的回溯窗口计算 z 分数，可以判断*这个*合约当前的波动相对于自身近期的常态是否剧烈。计算按 `symbol` 分组，使用每个永续合约如今各自拥有的一条连续条件波动率序列。旧设计必须按 `(fold, symbol)` 分组计算，回溯窗口每遇到一个折边界就重新开始。现在这些边界已经消失，窗口无需重启。z 分数自身也有预热期，即模型预热结束后的 `VOL_ZSCORE_WINDOW` 个结算周期，这段时间保留空值，不作填补。

# %%
if garch_df.is_empty():
    raise RuntimeError("No volatility features produced")
garch_df = garch_df.sort(["symbol", "timestamp"]).with_columns(
    (
        (
            pl.col("garch_cond_vol")
            - pl.col("garch_cond_vol").rolling_mean(window_size=VOL_ZSCORE_WINDOW).over("symbol")
        )
        / pl.col("garch_cond_vol")
        .rolling_std(window_size=VOL_ZSCORE_WINDOW)
        .over("symbol")
        .clip(lower_bound=1e-10)
    )
    .clip(-VOL_ZSCORE_CLIP, VOL_ZSCORE_CLIP)
    .alias("garch_vol_zscore")
)
# 显示文字：波动率特征：`{len(garch_df):,}` 行
print(f"Volatility features: {len(garch_df):,} rows")

# %% [markdown]
# <a id="c2-funding-regimes-market-wide"></a>
#
# ### C.2 全市场的资金费率状态
#
# 第二个模型关注整个市场，而非单个合约。永续合约的资金费用是多空双方定期向对方支付的款项，使合约价格贴近现货价格。当整个合约池的资金费用都大额流向同一方，而各合约的费率又相差很大时，市场所处的状态便与平静的一周不同。**隐马尔可夫模型**为这种情形给出了形式化描述：它假定存在一个不可直接观测的状态，只在少数几个取值之间切换，切换概率由数据估计；同时假定观测值来自某个分布，而这个分布取决于当前状态。
#
# 这里每个结算时点的观测值有两个维度：当时有报价的永续合约实际结算资金费率的横截面均值和横截面标准差，两者均以基点计。均值表明市场资金费用的支付方向，离散度表明各合约的费率相差多大。本笔记本拟合两个状态，并将拟合离散度较大的状态称为承压状态。命名必须依据拟合结果的特征，不能碰巧取决于标签，因为算法返回状态的顺序是任意的，同一市场状态在一折中可能是状态 0，在下一折中却可能是状态 1。

# %%
agg_series = (
    financial.select("timestamp", "symbol", "funding_rate")
    .with_columns((pl.col("funding_rate") * 10_000).alias("funding_bps"))
    .group_by("timestamp")
    .agg(
        pl.col("funding_bps").mean().alias("xs_mean_funding_bps"),
        pl.col("funding_bps").std().alias("xs_std_funding_bps"),
        pl.col("funding_bps").count().alias("n_contracts"),
    )
    .filter(pl.col("n_contracts") >= 2)
    .select("timestamp", "xs_mean_funding_bps", "xs_std_funding_bps")
    .sort("timestamp")
    .drop_nulls()
)
# 显示文字：市场状态模型读取的结算时点数：`{len(agg_series):,}`
print(f"Settlements the regime model reads: {len(agg_series):,}")

# %% [markdown]
# 有两项操作必须在各处保持一致，分别由两个共享辅助函数完成。`filtered_state_probs` 运行前向递推，得到 $P(z_t \mid x_{1:t})$，而非库默认返回的平滑后验概率。`sort_states_by_variance` 按离散度排列状态，使状态 0 在每次重拟合时含义相同。与逐折拟合相比，按计划重拟合时第二个辅助函数更重要：期望最大化算法为状态分配的标签是任意的，如果没有固定顺序，这一特征在整个历史区间内就可能变换数百次含义，而不只是两次。这两个函数放在 `case_studies/utils/temporal.py` 中，一是因为只有各笔记本都以相同方式排列状态，不同估计得到的市场状态特征才具有可比性；二是因为前向递推要调用建模库的一个私有方法，对该方法的引用应集中在一处。
#
# 第三个辅助函数 `fit_hmm_restarts` 负责搜索。期望最大化算法只能达到局部最优，因此本笔记本一直在每次重拟合时从十个起点分别拟合，并保留训练似然最高的结果。这个循环原先写在这里，现在移入了共享模块，因为 `etfs` 和 `fx_pairs` 也各自写了相同的循环，同一选择规则有三份副本，就有三处可能逐渐产生偏差。
#
# 底层的变化在于每次重新启动时如何选取起点。现在使用 k-means 对训练窗口中的数据进行划分，以此初始化拟合，取代了建模库自带的方案。这样，起点由数据决定，而非由随机种子决定。多次重启仍然保留：用同一估计器在 `etfs` 的面板上实测，十次重启得到十个不同的对数似然值，因此即使起点更好，搜索也并非多余。
#
# 拟合还被限定为使用单个计算线程，这项限制也设在共享辅助函数内，而非此处。k-means 需要跨线程汇总各线程的部分和，而浮点加法不满足结合律，因此初始均值会随计算任务的划分方式而变，期望最大化算法又会将这种差异传递到转移矩阵中。在该辅助函数上实测，五种线程数产生了五个对数似然值和五个转移矩阵。因此有三个输出文件的哈希值在不同运行间发生变化，本笔记本阶段 04 的输出就是其中之一。随机种子只能固定随机抽样，无法固定线程调度；再将线程池固定为单线程，就能把两者都固定下来。
#
# 收敛阈值在 `config/setup.yaml` 中显式声明，没有交由库自行决定。本笔记本使用 `1e-4` 进行拟合，比 hmmlearn 的默认阈值严格一百倍，`fx_pairs` 也采用这一阈值。`etfs` 和 `cme_futures` 则使用默认值。阈值的影响用同一估计器在 `etfs` 面板上做了实测：在十二个重拟合区块中，两个阈值得到的状态概率平均相差约 `1e-3`，差异最大的一行相差 `0.229`，而以二分之一为分类阈值时，**输出的 756 个状态判定没有一个发生变化**。零次翻转说的是分类结果，并不表示两列数值完全相同。这个概率既用于阈值分类，也作为连续特征使用，因此即使分类没有变化，细微的数值差异依然存在。显式声明阈值，是因为有两个案例有意选用了更严格的值，并非因为较宽松的值已被证明有误。


# %% [markdown]
# 下方的特征提取过程先用该折训练期的结算数据拟合模型，再把训练期和验证期的结算数据接起来运行前向递推。接起来计算并不是为了省事：滤波器需要先处理训练期的观测值，才能得到验证窗口开启时的状态分布。由于递推只回看历史，每个验证结算时点的状态概率都不依赖其后的任何数据。


# %%
def extract_hmm_walk(agg_pd: pd.DataFrame) -> tuple[pl.DataFrame, list[dict]]:
    # 中文说明
    # 沿资金费率横截面统计量的时间序列向前递推，按计划重新拟合马尔可夫链。
    #
    # 每次重拟合生成一行诊断记录，而非每折一行。每到一个区块边界，就使用截至那时的全部数据重新估计马尔可夫链。因此，诊断表展示了模型对市场状态的描述如何随时间漂移，而逐折制表只能以折为单位观察这种变化。
    """Walk the cross-sectional funding series, refitting the chain on the schedule.

    One diagnostics row per refit rather than per fold. The chain is re-estimated on
    everything up to each block boundary, so what the diagnostics table shows is how the
    regime description drifts across the history - which is the question a per-fold table
    could only answer at fold resolution.
    """
    observed = agg_pd[["xs_mean_funding_bps", "xs_std_funding_bps"]].dropna()
    freeze_after = int((observed.index < holdout_start).sum())
    diagnostics: list[dict] = []

    def fit(train: np.ndarray) -> tuple[GaussianHMM, np.ndarray]:
        fitted = fit_hmm_restarts(
            train,
            n_states=HMM_N_STATES,
            random_state=0,
            n_restarts=HMM_N_RESTARTS,
            tol=HMM_TOL,
        )
        model, log_likelihood = fitted.model, fitted.log_likelihood
        order = sort_states_by_variance(model)
        transition = model.transmat_[np.ix_(order, order)]
        # 若某状态在每次结算时维持不变的概率为 p，则其预期持续时间为
        # 1 / (1 - p) 个结算周期。
        durations = 1.0 / (1.0 - np.diag(transition) + 1e-10)
        diagnostics.append(
            {
                "fit_end": observed.index[len(train) - 1],
                "n_fit": len(train),
                "log_likelihood": log_likelihood,
                "calm_duration_bars": float(durations[0]),
                "stress_duration_bars": float(durations[1]),
            }
        )
        return model, order

    values = walk_forward_feature(
        observed.values,
        timestamps=observed.index.to_numpy(),
        burnin=MIN_TRAIN_BARS,
        refit_every=HMM_REFIT_EVERY,
        freeze_after=freeze_after,
        fit=fit,
        apply=lambda fitted, prefix: filtered_state_probs(fitted[0], prefix)[:, fitted[1]],
        n_features=HMM_N_STATES,
    )
    frame = pl.DataFrame(
        {
            "timestamp": [
                pd.Timestamp(ts, tz="UTC") if ts.tzinfo is None else ts for ts in observed.index
            ],
            "hmm_regime_prob_calm": values[:, 0],
            "hmm_regime_prob_stress": values[:, 1],
        },
        schema={
            "timestamp": TIMESTAMP_DTYPE,
            "hmm_regime_prob_calm": pl.Float64,
            "hmm_regime_prob_stress": pl.Float64,
        },
        # 原因与波动率数据框相同：预热期的值传入时为 NaN，而 polars 将 NaN 视为浮点值，不视为空值。
        nan_to_null=True,
    ).drop_nulls()
    return frame, diagnostics


# %%
agg_pd = agg_series.to_pandas().set_index("timestamp")
hmm_df, hmm_diagnostics = extract_hmm_walk(agg_pd)
if hmm_df.is_empty():
    raise RuntimeError("the regime model produced no settlement, so the feature does not exist")
# 显示文字：市场状态概率：共 `{hmm_df.height:,}` 个结算时点，始于 `{hmm_df['timestamp'].min()}`，重拟合 `{len(hmm_diagnostics)}` 次
print(
    f"Regime probabilities: {hmm_df.height:,} settlements from "
    f"{hmm_df['timestamp'].min()}, {len(hmm_diagnostics)} refits"
)

# %% [markdown]
# 这里执行与波动率模型相同的防泄漏检查，根据市场状态模型每次拟合实际使用的结算数据重新核验。这里只有一条序列，而非十九条，因此可以精确核对各次拟合是否符合计划，而不只是检查是否超出上限。最后一个估计窗口与留出期起点并列显示，前者必须在后者之前结束。

# %%
_hmm_sealed = pl.DataFrame(hmm_diagnostics)
_observed_bars = agg_pd[["xs_mean_funding_bps", "xs_std_funding_bps"]].dropna()
_scheduled = refit_boundaries(len(_observed_bars), MIN_TRAIN_BARS, HMM_REFIT_EVERY)
_estimated = [
    pair for pair in _scheduled if pair[0] <= (_observed_bars.index < holdout_start).sum()
]
assert len(_hmm_sealed) == len(_estimated), (
    f"{len(_hmm_sealed)} regime fits against a schedule of {len(_estimated)}"
)
assert (_hmm_sealed["n_fit"] == [pair[0] for pair in _estimated]).all(), (
    "a regime fit read a different number of settlements than its block boundary allows"
)
assert _hmm_sealed["fit_end"].max() < holdout_start, (
    "a regime fit read a settlement at or after the holdout boundary"
)
# 显示文字：市场状态模型共拟合 `{len(_hmm_sealed)}` 次，最后一次使用的数据截至 `{_hmm_sealed['fit_end'].max()}`，留出期始于 `{holdout_start}`。从留出期起点开始，每次结算都使用最后这次估计。
print(
    f"{len(_hmm_sealed)} regime fits; the last reads through {_hmm_sealed['fit_end'].max()}, "
    f"and the holdout opens {holdout_start}. Every settlement from that point on carries "
    "that estimate."
)
display(_hmm_sealed.tail(5))

# %% [markdown]
# 下图同时绘出了滤波得到的市场状态概率及其推断所依据的序列，便于对照阅读。上图展示模型观测到的横截面资金费率，下图展示模型赋予承压状态的概率，仅取验证期的结算时点，因此图中每个概率值都来自用更早的 K 线拟合的模型。阅读下图时，应留意概率如何变化，而不只是看哪些时点恰好出现高值：概率能在一天之内从一个边界跳到另一个边界，而非缓慢漂移。这表明每个新观测值都会促使滤波器大幅修正判断，也正因如此，该特征反映的是市场状态，而非趋势。

# %%
# 现在序列是连续的，因此将其绘成一条连续曲线，并在图上标出验证窗口，而不再只用验证窗口内的数据绘制曲线。
regime_view = (
    hmm_df.join(agg_series, on="timestamp", how="inner")
    .filter(pl.col("timestamp") < holdout_start)
    .sort("timestamp")
)

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, layout="tight")
_stamps = regime_view["timestamp"].to_list()
axes[0].plot(
    _stamps, regime_view["xs_mean_funding_bps"].to_list(), color=COLORS["blue"], linewidth=0.7
)
axes[1].plot(
    _stamps, regime_view["hmm_regime_prob_stress"].to_list(), color=COLORS["blue"], linewidth=0.7
)
for color, fold in zip((COLORS["amber"], COLORS["copper"]), _VALIDATION_BY_DATE, strict=False):
    for axis in axes:
        # 显示文字：折 `{fold['fold']}` 的验证窗口
        axis.axvspan(
            fold["test_start"],
            fold["test_end"],
            color=color,
            alpha=0.15,
            label=f"fold {fold['fold']} validation window" if axis is axes[1] else None,
        )
axes[0].axhline(0, color=COLORS["recede"], linewidth=0.8)
# 显示文字：永续合约平均资金费率
# （基点）
axes[0].set_ylabel("Mean funding across\nperpetuals (bps)")
axes[1].axhline(0.5, color=COLORS["recede"], linewidth=0.8, linestyle="--")
axes[1].set_ylim(-0.05, 1.3)
# 显示文字：决策时间戳（UTC）
# 显示文字：承压状态的
# 滤波概率
axes[1].set(xlabel="Decision timestamp (UTC)", ylabel="Filtered probability\nof the stressed state")
axes[1].legend(loc="upper left", ncols=2, frameon=False, fontsize=7)
_locator = mdates.AutoDateLocator(maxticks=7)
axes[1].xaxis.set_major_locator(_locator)
axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(_locator))
# 显示文字：滤波器在每次结算时更新判断，概率不会在两次结算间缓慢漂移
# 显示文字：验证期各结算时点的市场状态模型观测值与推断结果
add_message_title(
    axes[0],
    "The filter revises on each settlement rather than drifting between them",
    subtitle="What the regime model observes, and what it infers, on validation settlements",
)
fig.tight_layout()
# 显示文字：上下排列的两幅时间序列图覆盖两个验证窗口。上图显示，以基点计的横截面平均资金费率围绕零波动；下图显示，滤波得到的承压状态概率在零和一之间快速切换，而非平滑变化。
show_with_alt(
    fig,
    "Two stacked time-series panels over the two validation windows: the upper shows "
    "mean cross-sectional funding in basis points oscillating around zero, the lower "
    "shows the filtered stressed-state probability switching sharply between zero and "
    "one rather than moving smoothly.",
)

# %% [markdown]
# <a id="d-do-the-fitted-parameters-move-as-the-window-rolls"></a>
#
# ## D. 随着窗口向前推进，拟合参数会变化吗？
#
# 两个模型都在整个历史区间内按计划重新估计，只有估计值确实发生变化，这样做才值得。如果连续重拟合得到的参数完全相同，就说明这套计划没有带来收益，早期拟合一次就足够了。如果参数出现漂移，则揭示了一个更有价值、也更棘手的问题：同一个特征在样本中不同时点的含义略有不同，把整个序列合并起来建模，也就把按不同标准校准的量合在了一起。
#
# 旧的逐折设计只能以折为单位回答这个问题：每折一次，共三次估计，无法区分真正的漂移和两个相互重叠的十年窗口本身的差异。现在每隔 `GARCH_REFIT_EVERY` 个结算周期就得到一次估计，因此系数的变化轨迹本身就是一条时间序列，可以按时间序列来解读。
#
# 两个模型各用一幅图，因为两者的单位无法直接比较：递推系数无量纲，而市场状态持续时间以结算周期数计。
#
# 波动率模型绘制的是**持续性**，即 $\alpha + \beta +
# \gamma/2$，表示一次方差冲击经过一个结算周期后仍保留的比例。不对称项的权重取一半，因为它只在收益率为负的那一半结算周期中起作用。解读时应看持续性，而非单个系数，因为系数之间可以互相抵消：一个上升、另一个下降，衰减率仍可保持不变。因此，仅凭 $\alpha$ 判断稳定性，既可能把稳定误判为不稳定，也可能反过来。模型按永续合约分别拟合，因此图上绘出各合约的中位数，并用背景色带表示四分位区间。市场状态模型绘制的是每个状态的预期持续时间，以结算周期数计。
#
# 每个永续合约都从自身上市时开始前推，按自己的结算时点重新拟合，因此各合约的重拟合日期并不一致。如果在每个发生拟合的日期只取当天重拟合的合约构造横截面，比较的就是不断变化的合约子集。若某天只有一个合约重新拟合，中位数就只是这一个模型的估计值，四分位距也为零，容易让人误以为各合约的估计一致，实际却只有一个合约。为此，将每个合约最近一次的估计值向前延用到共同的时间轴上，这样每个时点的横截面就包括了截至当时已有拟合模型的所有永续合约。

# %%
GARCH_COEFFICIENTS = ["alpha", "gamma", "beta"]

coefficient_frame = pl.DataFrame(garch_coefficients).with_columns(
    (pl.col("alpha") + pl.col("beta") + pl.col("gamma") / 2).alias("persistence")
)
# 时间轴包含至少有一个永续合约重新拟合的所有日期。按时间向后匹配的 as-of 连接将每个合约最近一次的估计值延用到各个日期；尚未拟合的合约保持缺失，不作填补。
_coefficient_timeline = coefficient_frame.select(pl.col("fit_end").unique().sort())
_coefficient_aligned = pl.concat(
    [
        _coefficient_timeline.join_asof(
            part.sort("fit_end"), on="fit_end", strategy="backward"
        ).drop_nulls(subset=["persistence"])
        for (_symbol,), part in coefficient_frame.group_by(["symbol"], maintain_order=True)
    ]
)
coefficient_stability = (
    _coefficient_aligned.group_by("fit_end")
    .agg(
        [
            expression
            for name in [*GARCH_COEFFICIENTS, "persistence"]
            for expression in (
                pl.col(name).median().alias(f"{name}_median"),
                pl.col(name).quantile(0.25).alias(f"{name}_q25"),
                pl.col(name).quantile(0.75).alias(f"{name}_q75"),
            )
        ]
        + [pl.len().alias("n_symbols")]
    )
    .sort("fit_end")
)
duration_stability = pl.DataFrame(hmm_diagnostics).sort("fit_end")
display(
    coefficient_stability.select(
        "fit_end", "n_symbols", *[f"{n}_median" for n in [*GARCH_COEFFICIENTS, "persistence"]]
    ).tail(8)
)
display(duration_stability.select("fit_end", "calm_duration_bars", "stress_duration_bars").tail(8))

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
_fit_ends = coefficient_stability["fit_end"].to_list()
# 显示文字：各永续合约的四分位区间
ax.fill_between(
    _fit_ends,
    coefficient_stability["persistence_q25"].to_list(),
    coefficient_stability["persistence_q75"].to_list(),
    color=COLORS["blue"],
    alpha=0.2,
    linewidth=0,
    label="interquartile range across perpetuals",
)
# 显示文字：各永续合约的中位数
ax.plot(
    _fit_ends,
    coefficient_stability["persistence_median"].to_list(),
    color=COLORS["blue"],
    linewidth=1.0,
    label="median across perpetuals",
)
# 显示文字：永不衰减的冲击
ax.axhline(1.0, color=COLORS["negative"], lw=0.8, ls="--", label="a shock that never decays")
# 显示文字：参数自此冻结
ax.axvline(holdout_start, color=COLORS["recede"], lw=1.0, label="parameters frozen from here")
# 显示文字：方差冲击的持续性
ax.set_ylabel("Variance-shock persistence")
# 显示文字：估计所用的最后一个结算时点
ax.set_xlabel("Last settlement the estimate read")
ax.legend(frameon=False, fontsize=7, loc="lower right")
_locator = mdates.AutoDateLocator(maxticks=7)
ax.xaxis.set_major_locator(_locator)
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(_locator))
# 显示文字：观察持续性曲线相对于边界值一的位置
# 显示文字：拟合所得持续性的中位数，每隔 `{GARCH_REFIT_EVERY}` 个结算周期重新估计一次
add_message_title(
    ax,
    "Read where the persistence path sits against the boundary at one",
    subtitle=f"Median fitted persistence, re-estimated every {GARCH_REFIT_EVERY} settlements",
)
fig.tight_layout()
# 显示文字：横轴为每次估计所用的最后一个结算时点，曲线表示各永续合约方差冲击持续性的中位数，色带表示四分位区间。数值为一的虚线表示冲击永不衰减，竖线标出为留出期冻结参数的时点。
show_with_alt(
    fig,
    "Median variance-shock persistence across perpetuals against the last settlement each "
    "estimate read, with an interquartile band, a dashed line at one marking a shock that "
    "never decays, and a vertical line where the parameters are frozen for the holdout.",
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], layout="tight")
for column, name, color in (
    ("calm_duration_bars", "calm state", COLORS["blue"]),
    ("stress_duration_bars", "stressed state", COLORS["amber"]),
):
    ax.plot(
        duration_stability["fit_end"].to_list(),
        duration_stability[column].to_list(),
        color=color,
        linewidth=1.0,
        label=name,
    )
# 显示文字：参数自此冻结
ax.axvline(holdout_start, color=COLORS["recede"], lw=1.0, label="parameters frozen from here")
ax.set_ylim(bottom=0)
# 显示文字：预期持续时间
# （以 `{BAR_HOURS}`h 结算周期数计）
ax.set_ylabel(f"Expected run length\n({BAR_HOURS}h settlements)")
# 显示文字：估计所用的最后一个结算时点
ax.set_xlabel("Last settlement the estimate read")
ax.legend(frameon=False, fontsize=7)
_locator = mdates.AutoDateLocator(maxticks=7)
ax.xaxis.set_major_locator(_locator)
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(_locator))
# 显示文字：观察两种状态的持续时间是同步变化还是逐渐拉开差距
# 显示文字：各拟合状态的预期持续时间，每隔 `{HMM_REFIT_EVERY}` 个结算周期重新估计一次
add_message_title(
    ax,
    "Read whether the two run lengths move together or apart",
    subtitle=f"Expected run length of each fitted state, re-estimated every {HMM_REFIT_EVERY} "
    "settlements",
)
fig.tight_layout()
# 显示文字：横轴为每次估计所用的最后一个结算时点，曲线表示平静状态和承压状态的预期持续时间，竖线标出为留出期冻结参数的时点。
show_with_alt(
    fig,
    "Expected run length of the calm and the stressed regime against the last settlement "
    "each estimate read, with a vertical line where the parameters are frozen for the "
    "holdout.",
)

# %% [markdown]
# **如何解读这两幅图。** 按顺序看三点。
#
# 先看**持续性中位数曲线是否触及数值为一的虚线**。拟合值一旦触及这个边界，就会被限制在此，无法区分“持续性极强”和“具有单整性”。当拟合值停留在线上时，各系数也无法分别识别。这就是绘制持续性而不单独绘制 $\alpha$ 或 $\beta$ 的原因：即使衰减率不变，这两个系数中的任何一个都可能大幅变动。
#
# 再看**四分位色带是宽还是窄**。色带宽意味着不同永续合约的方差持续性差异较大，按合约分别拟合才值得。如果色带收缩到几乎没有宽度，就说明将所有合约合并拟合一次便可满足需要。
#
# 最后看**这些曲线究竟有没有变化**。如果曲线平坦，按计划重拟合就没有带来新的信息。剩下的唯一理由是，这套计划本身保证了特征的因果性。这个理由已经足够，但应当清楚这一点。如果曲线出现漂移，说明特征在样本的不同时点经过不同的校准，使用全部历史数据建模时应考虑这一点。
#
# 两幅图中的竖线都标示停止重新估计的时点。线右侧的每个结算时点都沿用线左侧最后一次估计的结果，这样既能为留出期生成特征值，又不会将留出集数据用于参数估计。

# %% [markdown]
# <a id="e-combine-and-emit"></a>
#
# ## E. 合并并输出特征
#
# 两个模型的输出结构不同。波动率模型在每个结算时点为每个永续合约输出一行；市场状态模型在每个结算时点只输出一行，因为它描述的是整个市场，而非单个合约。合并时，要将每个结算时点的市场状态概率广播到当时有报价的各个合约。
#
# **键只包含 `(timestamp, symbol)`。** 旧设计使用 `(timestamp, symbol, fold)` 作为键，因为同一结算时点在每一折都有不同的值。这是逐折冻结拟合参数的结果，也使文件大小达到其所描述面板的数倍。现在每个合约在一个结算时点只有一个值，只计算一次，后续建模笔记本将该行分配给哪一折都不会改变这个值。

# %%
hmm_broadcast = hmm_df.join(pl.DataFrame({"symbol": symbols}), how="cross").select(
    ["timestamp", "symbol", "hmm_regime_prob_calm", "hmm_regime_prob_stress"]
)
temporal = (
    garch_df.select(
        ["timestamp", "symbol", "garch_cond_vol", "garch_vol_zscore", "garch_asymmetry"]
    )
    .join(hmm_broadcast, on=["timestamp", "symbol"], how="left")
    .sort(["symbol", "timestamp"])
    .drop_nulls(subset=["garch_cond_vol", "garch_asymmetry"])
    # 前推过程遍历每个永续合约的完整收益率历史，这段历史可能延伸到留出窗口结束之后。原先以折为键的设计受各折窗口限制，无需显式声明这一界限。晚于 `holdout_end` 的结算时点不属于任何训练、验证或留出窗口，因此没有任何阶段会读取它。如果仍然输出这些行，文件中就会包含本案例并不评估的时期，下方的覆盖范围检查也将无法区分两种情况：是额外输出了这些行，还是某个估计泄漏到了它不应描述的时期。
    .filter(pl.col("timestamp") <= holdout_end)
)
temporal_feature_cols = [c for c in temporal.columns if c not in ("timestamp", "symbol")]

# %% [markdown]
# 特征文件有意保留了三类缺失值。下游笔记本会填补缺失值，因此需要明确各类值为何缺失。
#
# **初始预热期。** 每份永续合约在最初的 `MIN_TRAIN_BARS` 个结算时点都没有波动率值，资金费率序列最初的 `MIN_TRAIN_BARS` 个结算时点也都没有市场状态概率。在这些时点，历史数据还不足以估计特征，特征值确实尚不存在。旧设计在每一折的整个训练窗口上拟合模型，再回头对这段历史运行递推，因此在这些时点也生成了数值。这次重写修复的正是这一缺陷。此处只有空值才能如实反映当时的情况。
#
# **z 分数预热期。** 各合约的波动率序列开始后，`garch_vol_zscore` 在接下来的 `VOL_ZSCORE_WINDOW` 个结算时点仍为空值，因为计算滚动均值和标准差还需要积累这么长的波动率历史。
#
# **资金费率面板缺少的结算时点。** 凡是永续合约 K 线时间网格上有、资金费率面板中却没有的结算时点，市场状态概率都为空值。市场状态模型用资金费率拟合，无法判断未观测时点的状态。对于从未推断出的概率，保留缺失值可以避免让填入的数字显得像一个有把握的判断。

# %%
display(
    pl.DataFrame(
        {
            "feature": temporal_feature_cols,
            "mean": [temporal[c].mean() for c in temporal_feature_cols],
            "standard_deviation": [temporal[c].std() for c in temporal_feature_cols],
            "null_fraction": [
                temporal[c].null_count() / len(temporal) for c in temporal_feature_cols
            ],
        }
    )
)
# 显示文字：行数：`{len(temporal):,}`   合约数：`{temporal['symbol'].n_unique()}`
print(f"Rows: {len(temporal):,}   symbols: {temporal['symbol'].n_unique()}")
# 显示文字：时间范围：`{temporal['timestamp'].min()}` 至 `{temporal['timestamp'].max()}`
print(f"Period: {temporal['timestamp'].min()} to {temporal['timestamp'].max()}")

# %% [markdown]
# 写入前会执行三项检查，因为每个建模笔记本都会读取特征文件，在这里发现缺陷的成本最低。文件的列名固定为本阶段约定生成的五个名称，任何列改名或多出一列都会导致检查失败，防止问题传到下游。每个 `(timestamp, symbol)` 键只能出现一次，因为重复键会让下游每次连接都在不报错的情况下成倍增加匹配行。文件还必须覆盖留出集窗口，且窗口内的值必须由进入窗口前就已停止更新的参数生成。
#
# Parquet 文件旁还有一个**摘要附属文件**。这是一个小型 JSON 文件，记录写入数据本身的哈希值、行数、键列，以及对生成这些值的每个输入文件用相同方法计算的哈希值。哈希依据数据内容计算，不取决于文件字节，因此按不同的行序重写文件不会改变哈希值，而改动一个特征值就会使它变化。输入摘要直接根据本笔记本读入的数据表计算，并非从输入文件旁的摘要文件复制而来，因此这条摘要链记录的就是实际加载的数据。实验登记表无法完成这项核查：它记录的是特征集的*名称*，所以修正特征后，下游的每个数值都会改变，登记表里存储的内容却丝毫不变。

# %%
EXPECTED_TEMPORAL = {
    "garch_cond_vol",
    "garch_vol_zscore",
    "garch_asymmetry",
    "hmm_regime_prob_calm",
    "hmm_regime_prob_stress",
}
assert set(temporal_feature_cols) == EXPECTED_TEMPORAL, "the emitted schema is not the contract"
assert temporal.select("timestamp", "symbol").is_duplicated().sum() == 0

# 从两个方向检查留出集覆盖情况。“没有一行进入留出集”这项检查只能发现估计值泄漏到了它不该描述的时期，却发现不了相反的故障，即留出集窗口里一行数据也没有。本笔记本就曾出现这种故障：连续几个月检查都通过了，特征文件里却始终没有任何日期落在留出集内的行。去掉折标识列后，两个方向仍然都要检查。变化在于，如今决定是否越界的是参数来自哪段数据，C 节的断言会核实这一点；过去则看各行带有哪个折标识。
assert temporal["timestamp"].max() <= holdout_end, (
    "a row was emitted past the end of the holdout window"
)
_inside = temporal.filter(pl.col("timestamp") >= holdout_start)
assert _inside.height > 0, (
    "no holdout-dated row was written, and the holdout is what the final notebook scores on"
)
for column in sorted(EXPECTED_TEMPORAL):
    non_null = _inside.get_column(column).drop_nulls().len()
    assert non_null > 0, (
        f"{column} is null on every holdout-dated row, so the row is present and the feature "
        "is not - a fit that produced nothing reads exactly like one that was never asked"
    )
# 显示文字：留出集窗口：`{_inside.height:,}` 行，`{_inside['symbol'].n_unique()}` 份合约，`{_inside['timestamp'].min()}` 至 `{_inside['timestamp'].max()}`。窗口内的每个值都由窗口开始前估计的参数生成。
print(
    f"Holdout window: {_inside.height:,} rows, {_inside['symbol'].n_unique()} symbols, "
    f"{_inside['timestamp'].min()} to {_inside['timestamp'].max()}. Every value in it was "
    "produced by parameters estimated before the window opened."
)

record = write_model_based(
    temporal,
    FEATURES_DIR / "model_based.parquet",
    keys=["symbol", "timestamp"],
    feature_columns=sorted(EXPECTED_TEMPORAL),
    time_column="timestamp",
    # 没有折标识列。计算每个值所用参数的估计范围由上面声明的重新拟合计划限定，与折无关。因此，无论哪一折读取，同一合约在同一结算时点都只有一个值，仅凭键列即可唯一标识。
    fold_column=None,
    written_by=f"case_studies/{CASE_STUDY_ID}/04_model_based_features.py",
    inputs={
        "financial": FINANCIAL_DIGEST,
        "load_crypto_perps": value_digest(prices),
    },
    # 这里明确记录估计计划，无需读者自行推断。它取代了特征文件原有的 `fold_geometry` 块，回答的仍是同一个问题：计算某个值时，所用参数的估计范围受什么限制。要弄清某行为什么是空值，需要知道初始预热期有多长；要判断一个值能否在它标注的当天算出，需要知道重新拟合的间隔和参数冻结的时点。
    metadata={
        "estimation_schedule": {
            "burnin_bars": MIN_TRAIN_BARS,
            "garch_refit_every_bars": GARCH_REFIT_EVERY,
            "hmm_refit_every_bars": HMM_REFIT_EVERY,
            "expanding_window": True,
            "parameters_frozen_from": str(holdout_start),
            "garch_refits": int(sum(r["n_refits"] for r in garch_provenance)),
            "hmm_refits": len(hmm_diagnostics),
        }
    },
)
print(f"Wrote features/model_based.parquet, {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 下一个单元格通过共用的建模流程重新加载数据，从而实际检验前面的说法。每个建模笔记本都通过 `load_modeling_dataset` 加载数据。它从标签文件重新推导各折边界；在这次重写之前，如果特征文件中的折没有覆盖这些边界，它还会拒绝加载。如今特征文件里已没有折信息，它便按 `(timestamp, symbol)` 将这五列连接到面板上，这也是 `nasdaq100_microstructure` 已经采用的做法。在这里对刚写入的文件执行加载，是最早能发现不匹配的时机。

# %%
assembled = load_modeling_dataset(CASE_STUDY_ID, PRIMARY_LABEL, symbols=symbols)
assert set(assembled.temporal_feature_names) == EXPECTED_TEMPORAL, (
    f"the loader reports {sorted(assembled.temporal_feature_names)}, not the five this "
    "stage contracts to produce"
)
# 特征文件没有折标识列，因此加载器按单一特征集处理，直接将这些列连接到面板上。这样一来，`temporal_by_fold` 应为空，断言检查的正是这一点。如果这里的值不是 None，就意味着重写后仍保留了折标识列，所有下游程序又会按折替换特征值。
assert assembled.temporal_by_fold is None, (
    "the loader found a fold-keyed temporal artifact, so the fold column was not dropped"
)
assert assembled.label_col == label_col, (
    f"the loader assembled label {assembled.label_col}, not {label_col}"
)
assert len(assembled.feature_names) == len(financial_feature_cols) + len(EXPECTED_TEMPORAL), (
    f"the loader assembled {len(assembled.feature_names)} features, not the "
    f"{len(financial_feature_cols)} price and funding features plus "
    f"{len(EXPECTED_TEMPORAL)} model-based ones"
)

reassembled_frame = assembled.dataset.select(
    ["timestamp", "symbol", *financial_feature_cols, label_col]
).sort(["timestamp", "symbol"])
assert reassembled_frame.equals(training_frame), (
    "the loader assembles a different feature frame from the one this notebook read"
)
# 显示文字：训练数据组装：`{len(financial_feature_cols)}` 个价格和资金费率特征，加上 `{len(EXPECTED_TEMPORAL)}` 个基于模型的特征，按 (timestamp, symbol) 连接
print(
    f"Training assembly: {len(financial_feature_cols)} price and funding features plus "
    f"{len(EXPECTED_TEMPORAL)} model-based features, joined on (timestamp, symbol)"
)

# %% [markdown]
# <a id="f-incremental-evaluation"></a>
#
# ## F. 增量评估
#
# 这里只考察验证期的结算时点，回答一个问题：这五个特征各自对合约的横截面排序能力有多强？与上一个笔记本生成的价格和资金费率特征相比，各自处于什么位置？
#
# 必须明确这种比较能说明什么、不能说明什么，因为含糊解读是夸大特征作用最常见的方式。并列比较各特征单独计算的相关系数，可以看出它们各自的表现。但这**不能**说明在其他特征的基础上再加入某个特征能否有所增益：两个单独相关系数相同的特征，可能重复提供同一信息，也可能提供完全不同的信息，单看边际相关性无法区分。要区分这两种情况，必须分别在包含和不包含该特征时拟合模型，再比较两次结果。这与此处图中展示的任何指标都不同，目前这套流程也没有做这项比较。**这里不选取任何特征**；决定哪些特征进入下一阶段的筛选在 [`05_evaluation`](05_evaluation.ipynb) 中进行。
#
# 衡量指标是**信息系数**：在每个结算时点，对当时有报价的永续合约，计算特征值与随后 8 小时实际收益率之间的横截面秩相关系数。每个结算时点得到一个系数，再对这一系列系数求平均。先在各时点内计算相关系数再求平均，可以让每个时点权重相同，不受当时报价合约数量的影响。这样衡量的是同一时点不同合约的排序，而非不同时点之间的数值高低。

# %%
# 现在同一合约在每个结算时点只有一个值，不再每折各有一个，因此仅凭时间戳即可选出验证行。`generate_cv_splits` 将各窗口首尾相接地排列，窗口互不重叠，因此拼接后不会出现重复行。下面的断言会实际检查这一点。
validation_temporal = pl.concat(
    [
        temporal.filter(
            pl.col("timestamp").is_between(fold["test_start"], fold["test_end"], closed="both")
        )
        for fold in VALIDATION_FOLDS
    ]
)
assert validation_temporal.select("timestamp", "symbol").is_duplicated().sum() == 0, (
    "two validation windows claim the same settlement, so a row would be scored twice"
)
eval_df = validation_temporal.join(training_frame, on=["timestamp", "symbol"], how="inner").sort(
    ["timestamp", "symbol"]
)
assert eval_df["timestamp"].max() < holdout_start, "the diagnostic reads a holdout settlement"
# 显示文字：参与评分的验证行数：`{len(eval_df):,}`，标签：`{label_col}`
print(f"Validation rows scored: {len(eval_df):,}, label {label_col}")

# %% [markdown]
# 构建序列时有两个细节，决定了显著性检验是否有意义。
#
# 第一个是顺序。`compute_ic_hac_stats` 应用 Newey-West 校正，调大标准误以计入序列与其近期历史值的相关性。它不会排序，而是直接将行序视为时间顺序。Polars 的 `group_by` 按数据表生成各组的顺序返回结果，并不按键排序。因此，如果分组生成序列后就直接传入，校正所依据的时间顺序可能是任意打乱的。这里的序列由 `cross_sectional_ic_series` 生成，该函数会自行按决策时间戳排序。这样，顺序由库函数本身保证，无需依赖后续修改代码时保留某个排序步骤。
#
# 第二个是未定义的相关系数会以什么形式出现。在同一结算时点，市场层面的状态概率对所有永续合约都相同，所以各合约的秩次没有差异，相关系数的分母为零。返回结果是 `NaN`，而不是缺失值，因此筛选条件要检查数值是否有限。否则，两个市场状态概率列都会进入显著性检验，各自得到一行全为 `NaN` 的统计量。


# %%
def ic_stats(frame: pl.DataFrame, feature: str) -> dict | None:
    # 中文说明
    # 单个特征逐结算时点 IC 序列的 HAC 校正统计量。
    """HAC-corrected statistics for one feature's per-settlement IC series."""
    series = cross_sectional_ic_series(
        frame,
        frame,
        pred_col=feature,
        ret_col=label_col,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=MIN_CROSS_SECTION,
    ).filter(pl.col("ic").is_finite())
    if len(series) < MIN_DECISION_TIMES:
        return None
    return compute_ic_hac_stats(series, ic_col="ic", label_horizon=LABEL_HORIZON_BARS)


temporal_ic = {f: s for f in temporal_feature_cols if (s := ic_stats(eval_df, f)) is not None}
financial_ic = {f: s for f in financial_feature_cols if (s := ic_stats(eval_df, f)) is not None}
# 显示文字：已评估横截面排序能力：基于模型的特征 `{len(temporal_ic)}` 个（共 `{len(temporal_feature_cols)}` 个），价格和资金费率特征 `{len(financial_ic)}` 个（共 `{len(financial_feature_cols)}` 个）
print(
    f"Ranked: {len(temporal_ic)} of {len(temporal_feature_cols)} model-based features and "
    f"{len(financial_ic)} of {len(financial_feature_cols)} price and funding features"
)
for direction, pick in (("Most negative", min), ("Most positive", max)):
    if financial_ic:
        name, _ = pick(financial_ic.items(), key=lambda item: item[1]["mean_ic"])
        # 显示文字：价格和资金费率特征中平均 IC `{direction}` 的特征：`{name}`
        print(f"{direction} mean IC among the price and funding features: {name}")

# %% [markdown]
# 同时筛查整组特征时，每检验一个特征，就多一次把没有真实信号的特征误判为显著的机会，因此要对 p 值作相应校正。**Benjamini-Hochberg** 方法控制的是所有判为显著的结果中误判所占比例的期望值。当目标是决定哪些特征进入下一阶段，而非论证某个单独假设时，这正是适合控制的指标。这里只对基于模型的特征统一做校正，因为本笔记本筛查的是这些特征。价格和资金费率特征在图中仅供参照，它们会在 `05_evaluation` 中与其他所有特征一起接受检验。

# %%
temporal_summary = pl.DataFrame(
    {
        "feature": list(temporal_ic),
        "mean_ic": [temporal_ic[n]["mean_ic"] for n in temporal_ic],
        "hac_se": [temporal_ic[n]["hac_se"] for n in temporal_ic],
        "hac_tstat": [temporal_ic[n]["t_stat"] for n in temporal_ic],
        "p_value": [temporal_ic[n]["p_value"] for n in temporal_ic],
    }
).sort("mean_ic", descending=True)
_fdr = benjamini_hochberg_fdr(temporal_summary["p_value"].to_list(), alpha=0.05)
temporal_summary = temporal_summary.with_columns(pl.Series("fdr_significant", list(_fdr)))
display(temporal_summary)

# %% [markdown]
# 两组特征共用一个坐标轴，因为比较的目的就是看它们的相对位置。每个基于模型的特征用一根条形表示，其端点对应平均信息系数，误差线表示根据 HAC 校正标准误得到的区间。通过多重检验校正的特征用实心条形表示，其余用空心条形表示，以免把条形很长但不确定性很大的结果误认为确有发现。
#
# 条形上方的一排圆点让“增量”有了直观参照：上一个笔记本中的每个价格和资金费率特征各对应一个点，其信息系数都用同一批验证期结算时点计算。这排点标出现有特征已经覆盖的范围，据此可以看出某个基于模型的特征落在范围之内还是之外，不必孤立地解读它。
#
# 其中两个特征没有对应的圆点，原因与条形图中没有市场状态概率完全相同：`funding_session` 是结算时点本身的属性，`xs_funding_dispersion` 是整个横截面的统计量。因此，在同一结算时点，它们各自在整个横截面上都只有一个值，无法据此对合约排序。

# %%
plot_summary = temporal_summary.sort("mean_ic")
financial_values = [stats["mean_ic"] for stats in financial_ic.values()]
rows = list(range(len(plot_summary)))
# 参考特征的圆点在条形上方单独排成一行，纵向略微错开，使数值接近的点也能逐个数清。
REFERENCE_ROW = len(rows) + 0.55
financial_jitter = REFERENCE_ROW + np.random.default_rng(SEED).uniform(
    -0.28, 0.28, len(financial_values)
)
bar_fill = [COLORS["blue"] if flag else "none" for flag in plot_summary["fdr_significant"]]
interval = [1.96 * se for se in plot_summary["hac_se"]]

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], layout="tight")
ax.barh(
    rows,
    plot_summary["mean_ic"].to_list(),
    height=0.6,
    edgecolor=COLORS["blue"],
    linewidth=1.0,
    color=bar_fill,
)
ax.errorbar(
    plot_summary["mean_ic"].to_list(),
    rows,
    xerr=interval,
    fmt="none",
    ecolor=COLORS["neutral"],
    elinewidth=0.9,
    capsize=2,
)
ax.scatter(financial_values, financial_jitter, s=9, color=COLORS["amber"], alpha=0.75)
ax.axvline(0, color=COLORS["recede"], linewidth=0.8)
ax.axhline(len(rows) - 0.5, color=COLORS["recede"], linewidth=0.6, linestyle=":")
ax.set_yticks(
    [*rows, REFERENCE_ROW],
    [*plot_summary["feature"].to_list(), "price and funding\nfeatures, one dot each"],
    fontsize=7,
)
# 显示文字：验证期平均秩 IC
ax.set(xlabel="Mean validation rank IC")
# 显示文字：波动率水平能对合约进行横截面排序，其 z 分数则不能
# 显示文字：实心条形表示特征通过校正后的检验，误差线表示 HAC 区间
add_message_title(
    ax,
    "The volatility level ranks the cross-section, and its z-score does not",
    subtitle="Bars filled where the feature clears the correction; whiskers are HAC intervals",
)
fig.tight_layout()
# 显示文字：水平条形图展示基于模型的特征在验证期的平均秩信息系数，误差线表示 HAC 区间，只有通过错误发现率校正的特征才用实心条形表示。条形上方的一排圆点共用同一坐标轴，位置略微错开，每个点代表上一个笔记本中的一个价格或资金费率特征。条件波动率的条形延伸至点群的负值边缘。
show_with_alt(
    fig,
    "A horizontal bar chart of mean validation rank information coefficient for the "
    "model-based features, with HAC whiskers and bars filled only where the feature "
    "clears the false-discovery-rate correction, and above them a jittered row of dots "
    "on the same axis for each price and funding feature from the previous notebook. "
    "The conditional volatility bar reaches the negative edge of the dot cloud.",
)

# %% [markdown]
# 左图没有画出两个市场状态概率，原因在于所用指标，而非特征本身。在同一结算时点，市场层面的量在整个横截面上取值相同，因此计算时点内的秩相关系数时，没有可供排序的差异。这不能说明这两个特征不含信息，只能说明这种筛查方法看不到它们的信息。它们的用途是充当条件变量，让非线性模型知道，在市场承压的一周里，同样的资金费率 z 分数应有不同的解读。横截面秩相关系数不适合衡量这种作用，因此必须在模型能将它们用作条件变量时评估其价值，此处无法判断。

# %% [markdown] tags=["results"]
# **筛查能说明什么，又有哪些问题仍待回答。** 在能够评估排序能力的三个特征中，条件波动率水平的平均秩信息系数明显为负，也是唯一通过多重检验校正的特征。在同一结算时点，波动较剧烈的永续合约在随后 8 小时内的表现往往较弱。波动率自身的滚动 z 分数和拟合得到的非对称系数均未通过校正。解读非对称系数时尤其要注意，每次重拟合只为每个合约给出一个系数，因此它的信息系数考察的是，在各个结算时点，杠杆效应较强的永续合约在随后 8 小时的收益率排序中是否一贯倾向于靠前或靠后。在旧设计下，这个系数在整个样本中只变动两次，每折更新一次，可供秩相关分析捕捉的变化极少。按现在的计划，它每隔 `GARCH_REFIT_EVERY` 个结算周期就更新一次，因此下面衡量的是一个确实随时间变化的特征。
#
# 图中的一排圆点有助于避免过度解读。条件波动率的条形落在现有特征的负值边缘，并未超出这个范围。紧邻它的点是 `price_vol_14d`。上面的输出显示，它的平均 IC 在 37 个特征中最负，而它只是用回溯窗口计算的已实现波动率，计算时没有用到模型。仅凭这项指标，很难区分拟合得到的波动率与直接计算的波动率。这提示我们要问两者是否包含相同的信息，但尚未给出答案。两者都由同一组收益率构建，预期会有相关性。要判断 GJR 拟合是否提供了回溯窗口未包含的信息，需要联合考察这两个特征，分别画出各自的相关系数无法回答这个问题。这一结果指出了检验拟合特征价值的方向：须考察它为非线性模型提供的非对称性信息，以及模型如何以它为条件解读其他信号。单独计算秩相关系数无法识别这些作用，相应检验在建模笔记本中进行。这里各项信息系数的绝对值都很小，将波动率状态特征单独作为方向信号筛查时，这符合预期。

# %% [markdown]
# <a id="what-the-artifact-holds-and-what-it-owes"></a>
#
# ## 特征文件包含什么，哪些缺口需要解释
#
# 对于本阶段刚写出的文件，需要问两个问题。第一，每列有哪些值：有多少空值和零值，分布主体与尾部相距多远，有没有取值恒定的列。某项指标越过阈值时，需要用一句话说明原因，单凭越界本身不能下结论。
#
# 第二个问题仅凭空值计数无法回答，而且在这里比在阶段 03 更重要。**模型积累出估计窗口之前，拟合特征没有定义**，所以这个特征文件的行数*本来就应当*少于用于估计它的面板。但也正因为预计会有缺失，人们才容易忽略究竟缺了多少。因此，覆盖度要以标签声明的键为基准衡量。阶段 03 也使用同一基准，这样就能并列比较两阶段的缺口，区分哪些是本阶段新增的，哪些继承自上游。
#
# 本阶段可以合理缺失的是初始预热期，它位于每份永续合约历史的开头。下面允许缺失的长度取本阶段各模型声明的最长预热期，直接从计划中读取，无需手动输入，因为在需要等待最久的拟合取得完整窗口之前就输出的值，没有模型为其提供依据。其他缺失的键，无论落在某份合约自身的覆盖时段之内，还是落在其最后一个拟合值之后，要么源自阶段 03 已需解释的溢价数据覆盖缺口，要么需要本阶段解释。下面的检查会区分两者。

# %%
BURNIN_BUDGET = MIN_TRAIN_BARS
# 显示文字：初始预热期额度 `{BURNIN_BUDGET}` 个结算时点 = 尝试拟合所需的最短训练历史
print(
    f"burn-in budget {BURNIN_BUDGET} settlements = the minimum training history a fit is attempted on"
)

report = quality_report(
    temporal,
    name="model-based features",
    key_columns=["symbol", "timestamp"],
    expected=label_universe(CASE_DIR, keys=["symbol", "timestamp"]),
    keys=["symbol", "timestamp"],
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (BURNIN_BUDGET + 1, "the minimum training history a fit is attempted on")
    },
)
render_quality_report(report)

# %% [markdown]
# 声明的初始预热期只覆盖每份永续合约历史的开头，因此其余缺失都要对照阶段 03 实际提供的数据来判断。拟合需要有数据行可供估计。如果某个键对应的窗口行数达不到预热要求，本阶段无论如何都无法为该键生成特征值；如果行数足够却没有值，就要由本阶段解释。价格 K 线每次中断后的第一根 K 线就属于后一种情况：跨越缺口的价格变化不能算作单根 K 线的收益率，所以方差模型在该处没有收益率输入，这根 K 线也就没有特征值。

# %%
ENTITY_COLS = "symbol" if isinstance("symbol", list) else ["symbol"]
offered = pl.read_parquet(FEATURES_DIR / "financial.parquet", columns=["symbol", "timestamp"])
sessions = (
    label_universe(CASE_DIR, keys=["symbol", "timestamp"])
    .select("timestamp")
    .unique()
    .sort("timestamp")
    .with_row_index("i")
)
supply = offered.join(sessions, on="timestamp").select(*ENTITY_COLS, "i")
# `quality_report` 仅在有缺失键需要分类时才添加 `missing_*` 键，因此这些键不存在表示“没有缺失”，不属于错误。
classified = report.get("missing_classified")
outside = (
    classified.filter(pl.col("where") != "leading").join(sessions, on="timestamp")
    if classified is not None
    else pl.DataFrame()
)
if outside.height:
    depth = (
        outside.join(supply, on=ENTITY_COLS, suffix="_src")
        .filter(pl.col("i_src").is_between(pl.col("i") - BURNIN_BUDGET, pl.col("i") - 1))
        .group_by([*ENTITY_COLS, "i"])
        .len()
    )
    starved = outside.join(
        depth.filter(pl.col("len") >= BURNIN_BUDGET), on=[*ENTITY_COLS, "i"], how="anti"
    )
    # 显示文字：初始预热期之外：缺少 `{outside.height:,}` 个键，其中 `{starved.height:,}` 个（`{starved.height / outside.height:.2%}`）的历史窗口不足拟合所需的 `{BURNIN_BUDGET}` 行
    print(
        f"outside the burn-in: {outside.height:,} missing keys, of which {starved.height:,} "
        f"({starved.height / outside.height:.2%}) have fewer than the {BURNIN_BUDGET} rows a fit "
        "reads behind them"
    )
else:
    # 显示文字：初始预热期之外：没有缺失
    print("outside the burn-in: nothing missing")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **前视偏差有两条途径。** 拟合特征既可能通过*计算特征值所用的数据*引入未来信息，也可能通过*估计参数所用的数据*引入未来信息，封住第一条途径无助于封住第二条。本笔记本曾长期只封住第一条途径，第二条始终敞开，而当时运行的每条断言都只检查了已经没有泄漏的那条途径。
# - **使用滤波概率，避免使用平滑概率。** 任何状态空间模型都可以给出以整个序列为条件的状态概率。用它回顾历史，估计会更好，但它不能作为交易特征。应当问的是，实盘系统在决策时能够算出什么，然后输出当时能算出的值。
# - **重新拟合计划限定估计范围，折决定选取哪些行。** 逐折拟合时，验证窗口位于参数估计期之后，时间顺序正确；训练窗口却存在前视偏差，因为参数是用整个窗口拟合的，随后才从同一窗口的起点向前递推。依次预热、拟合、输出并重新拟合，才能让每一行都满足时间约束，而不只是其中一半。
# - **检验标准是删除未来数据是否会改变过去的值。** 截短序列后重新运行前推流程，保留下来的每个值都必须与原来相同。每折只拟合一次再冻结参数的做法通不过这项检查。上述主张中，唯有这一条无法靠文字表述来满足。
# - **历史不足时，保留预热期才符合实际。** 序列最初的 `MIN_TRAIN_BARS` 个结算时点没有值，因为当时这个特征尚不存在。要在那些时点给出数值，就得借用未来数据。
# - **按筛查的特征数校正显著性。** 五个特征意味着五次出现假阳性的机会。如果把每个特征的 p 值都当成只做了一次检验来解读，就很容易把噪声当成信号。
#
# **本方法的已知局限。**
#
# - 重新拟合的频率由人为选定。设定 `GARCH_REFIT_EVERY` 和 `HMM_REFIT_EVERY` 时，需要兼顾两点：重新拟合要足够频繁，以免参数严重过时，又要留出足够的间隔，使笔记本能在可行的时间内运行完毕。它们近似的是每次结算前都重新拟合的极限做法，这种近似的代价在此尚未检验。
# - 估计采用扩展窗口，因此样本后期的估计仍受数年前结算数据的影响。如果使用滚动窗口，那些数据就会移出窗口。哪一种合适，取决于是否有理由认为参数稳定。D 节的稳定性图为判断提供了依据，但没有直接给出答案。
# - 市场状态模型只读取资金费率。价格、成交量和未平仓量也含有市场状态信息。使用更丰富的观测变量，很可能区分出当前二维模型合并在一起的状态。
# - 参数从留出集边界起冻结，因此到了留出集后期，生成特征值所用的估计已经沿用了约一个留出期之久。这是完全不用留出集数据估计参数的代价，`cme_futures` 的 ARIMA 特征也付出同样的代价。
# - 留出集折的特征已经生成，其窗口边界也记录在附属文件中，但如果下游程序通过 `generate_cv_splits` 重新生成各折，而不读取 `fold_geometry`，就只能看到验证折。因此，留出集行虽然在 Parquet 文件里，对该程序却不可见。`temporal_artifact_fold_boundaries` 会先读取附属文件，所以能够访问这些行；自行构造折列表的程序则会漏掉它们。
# - 最后一步筛查分别为每个特征评分，无法说明当模型还包含其余 39 个特征时，这些特征能带来多少增益。要回答这个问题，必须比较加入和不加入特征时的结果，目前这套流程没有任何阶段做这项比较。
#
# **下一步**：[`05_evaluation`](05_evaluation.ipynb) 将筛查完整特征集，之后才会在第 11 至 15 章中拟合模型。
