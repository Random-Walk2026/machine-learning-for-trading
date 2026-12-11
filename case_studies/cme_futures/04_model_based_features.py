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
# <a id="cme-futures-features-that-are-themselves-model-output"></a>
#
# # CME 期货：以模型输出为特征
#
# 到目前为止，每个特征都是将公式应用于历史价格得到的。本笔记本构建另一类特征：先用历史价格估计统计模型，再把模型对每个交易日给出的结果作为特征。三个模型都从同一个量出发，即期货品种的**持有收益**。它是最早到期合约与次早到期合约之间的价差，也是交易者每次把头寸从前一个合约移至后一个合约时赚取或支付的差额。
#
# 1. **ARIMA** 根据持有收益的近期走势预测下一交易日的持有收益，每个品种每个交易日得到一个预测值。
# 2. **滚动傅里叶变换**衡量过去一年里某个品种的持有收益按哪些周期波动。
# 3. **双状态隐马尔可夫模型**每个交易日读取一个数值，即整个组合的平均持有收益，并据此推断组合处于两种市场状态中的哪一种。
#
# 本笔记本读取 CME 原始结算价和 [`02_labels`](02_labels.ipynb) 写入的前瞻收益率标签，输出一个文件 `features/model_based.parquet`。
#
# **读完本笔记本后，你将能够**
#
# - 解释为什么用全部数据估计模型，再把输出用作特征，会得到一个当时谁也算不出的数值，并能在自己的代码中识别这类错误。
# - 按预定计划更新模型参数，让每个交易日的特征值都来自仅用此前交易日数据估计的模型，并理解为什么仅靠划分前推时段做不到这一点。
# - 运行隐马尔可夫模型，使其对某一天的推断只使用当天及此前所有日期的数据，不使用此后的数据，并通过实验验证这一点。
# - 将所得特征写入文件，记录它们使用了哪些价格，以便后续用这些特征训练的模型能说明自己读取的是哪个版本。
#
# **书中对应章节**：第 9 章，第 9.3-9.5 节
#
# **前置步骤**：[`02_labels`](02_labels.ipynb)。它写出本笔记本读取的前瞻收益率文件，下文的训练期和评估期都按该文件中的日期划分。[`03_financial_features`](03_financial_features.ipynb) 作为并行分支使用相同的原始价格。第 11 章的模型笔记本会同时读取这两组特征。

# %%
# 中文说明
# CME 期货：时序特征工程。
"""CME Futures: Temporal Feature Engineering."""

import multiprocessing
import os
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date

# 在导入任何使用进程池的模块之前，将启动方式固定为 fork。Python 3.14 默认使用
# forkserver，这会让 ARIMA 前推计算创建的每个工作进程都重新执行本脚本。
if multiprocessing.get_start_method(allow_none=True) is None:
    multiprocessing.set_start_method("fork")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from hmmlearn.hmm import GaussianHMM
from plotly.subplots import make_subplots
from statsmodels.tsa.arima.model import ARIMA
from threadpoolctl import threadpool_limits

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.temporal import (
    arima_one_step_forecast,
    filtered_state_probs,
    fit_hmm_kmeans_init,
    refit_boundaries,
    sort_states_by_mean,
    walk_forward_feature,
    write_model_based,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_cme_futures
from data.futures.contracts import annualized_carry, expiry_ordered_curve
from utils.artifact_specs import load_setup_config, resolve_label_buffer
from utils.cv_splits import generate_cv_splits, load_evaluation_config, select_folds
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

apply_notebook_warning_policy()

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 这里有五项设置，每一项都明确了一件读者原本需要猜测的事。`MAX_PRODUCTS` 和 `MAX_FOLDS` 让冒烟测试只需运行一部分工作。这里两者均为零，表示使用全部品种和所有评估期。
#
# 这里*没有*设置估计计划。每个模型首次估计前需要积累多少历史数据、此后多久更新一次，都决定了特征的含义，不能为了缩短运行时间而随意调整。因此，下文将这些设置连同特征窗口一起从 `setup.yaml` 读取。`REFIT_EVERY_OVERRIDE` 用于临时缩减计算量：这里取零，表示“使用 `setup.yaml` 中声明的设置”；若取正值，则仅在本次运行中用该值替换两种模型各自的重拟合间隔。这样的命名是为了让读取此文件的人或程序都不会把临时设置误当成特征定义。

# %% tags=["parameters"]
CASE_STUDY_ID = "cme_futures"
SEED = 42
# 要建模的品种数。零表示全部三十个品种；若为正值，则选取相应数量的品种
# from the front of the list and is only for a fast check that the code runs.
MAX_PRODUCTS = 0
# 要确定的前推评估期数量。零表示全部评估期。模型已不再按期拟合，因此限制期数只会缩小 F 节的检验范围和覆盖率表的报告范围，拟合的计算量不变。
MAX_FOLDS = 0
# 每次傅里叶变换读取的历史交易日数为 252，即一个交易年。只有当窗口足以容纳一个以上的完整周期时，才能测出该周期，因此要辨识半年周期，窗口最短为一年。
FFT_WINDOW = 252
# 以下两个周期的强度用作特征，周期长度以交易日计：
# 63 对应一个季度，126 对应半年。农产品和能源合约的供需在这两个时间尺度上都有季节性。
FFT_TARGET_PERIODS = [63, 126]
# 按同时检验的特征数进行校正后，F 节判为显著的特征中可容许的假阳性比例。
FDR_ALPHA = 0.05
# 0 表示保留两个模型各自声明的重拟合间隔。正值会替换这两个间隔，让冒烟测试无需缩小品种范围就能限制两次前推计算的工作量：减少估计次数，保留相同的行和列。预热期始终沿用原设置，因为缩短预热期会改变哪些交易日有特征值，而下文的覆盖率断言检查的正是这一点。
REFIT_EVERY_OVERRIDE = 0

# %% [markdown]
# 另有三项设置来自 `config/setup.yaml`，该文件也为 [`03_financial_features`](03_financial_features.ipynb) 提供配置。品种范围包括三十个品种及其所属板块。另外两项是该阶段使用的窗口，分别用于平滑持有收益和计算其 z 分数，即持有收益偏离自身近期均值多少个标准差。因此，C 节构建的序列与该阶段以 `carry_zscore_63d` 为名写出的序列相同，只是数据形状不同。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
FEATURES_DIR = CASE_DIR / "features"
LABELS_DIR = CASE_DIR / "labels"
STRATEGY_ID = CASE_STUDY_ID
set_global_seeds(SEED)

SETUP = load_setup_config(CASE_STUDY_ID)
PRODUCT_GROUPS = SETUP["universe"]["product_groups"]
ALL_PRODUCTS = [p for products in PRODUCT_GROUPS.values() for p in products]
assert len(ALL_PRODUCTS) == SETUP["universe"]["n_products"], (
    f"setup.yaml declares {SETUP['universe']['n_products']} products, "
    f"product_groups lists {len(ALL_PRODUCTS)}"
)

CARRY_SMOOTHING = int(SETUP["features"]["windows"]["carry_smoothing"])
CARRY_ZSCORE_WINDOW = int(SETUP["features"]["windows"]["carry_zscore"][0])

# 从配置读取估计计划，无需手动填写。这样，`setup.yaml` 中说明各项计数用途的注释就紧挨着笔记本实际使用的数值。
MODEL_BASED = SETUP["model_based"]
ARIMA_BURNIN = int(MODEL_BASED["arima"]["burnin"])
ARIMA_REFIT_FREQ = int(MODEL_BASED["arima"]["refit_every"])
ARIMA_ORDER = tuple(int(v) for v in MODEL_BASED["arima"]["order"])
HMM_BURNIN = int(MODEL_BASED["hmm"]["burnin"])
HMM_REFIT_EVERY = int(MODEL_BASED["hmm"]["refit_every"])
HMM_N_STATES = int(MODEL_BASED["hmm"]["n_states"])
if REFIT_EVERY_OVERRIDE:
    ARIMA_REFIT_FREQ = HMM_REFIT_EVERY = REFIT_EVERY_OVERRIDE
    # 显示文字：缩减运行：两个模型的重拟合间隔均已替换为 `{REFIT_EVERY_OVERRIDE}`
    print(f"Reduced run: both refit cadences replaced with {REFIT_EVERY_OVERRIDE}")

# 有两个交易日只有一家清算机构提供了结算文件，另一家没有。`setup.yaml` 列明了日期和原因。这里剔除这两天，以免任何序列跨过半数品种缺少结算价的日期计算差分。
EXCLUDED_SESSIONS = [
    date.fromisoformat(str(d)) for d in SETUP["universe"].get("excluded_sessions", [])
]

if MAX_PRODUCTS > 0:
    ARIMA_PRODUCTS = ALL_PRODUCTS[:MAX_PRODUCTS]
else:
    ARIMA_PRODUCTS = ALL_PRODUCTS

# 显示文字：持有收益先在 `{CARRY_SMOOTHING}` 个交易日的窗口内平滑，再供后续步骤读取。
print(f"Carry is smoothed over {CARRY_SMOOTHING} sessions before anything reads it.")
# 显示文字：以平滑后序列过去 `{CARRY_ZSCORE_WINDOW}` 个交易日的数据为基准计算其 z 分数。
print(
    f"Its z-score is taken against the previous {CARRY_ZSCORE_WINDOW} sessions of that "
    f"smoothed series."
)
# 显示文字：正在为 `{len(ARIMA_PRODUCTS)}` 个品种建模，品种总数为 `{len(ALL_PRODUCTS)}`。
print(f"Modelling {len(ARIMA_PRODUCTS)} of the {len(ALL_PRODUCTS)} products in the universe.")
# 显示文字：估计计划，以各模型自身序列的交易日数计：
print("Estimation schedule, in sessions of each model's own series:")
# 显示文字：ARIMA        预热 `{ARIMA_BURNIN:>4}` 个交易日，每 `{ARIMA_REFIT_FREQ:>3}` 个交易日重新拟合
print(f"  ARIMA        burn-in {ARIMA_BURNIN:>4}, refit every {ARIMA_REFIT_FREQ:>3}")
# 显示文字：持有收益状态模型预热 `{HMM_BURNIN:>4}` 个交易日，每 `{HMM_REFIT_EVERY:>3}` 个交易日重新拟合
print(f"  carry regime burn-in {HMM_BURNIN:>4}, refit every {HMM_REFIT_EVERY:>3}")

# %% [markdown]
# <a id="the-data-these-models-read"></a>
#
# ## 这些模型读取的数据
#
# 每个品种、到期月份和交易日的组合对应一行，记录该合约的结算价。**品种**指期货合约的标的，例如玉米、黄金或标普 500 指数。每个品种同时有多个合约交易，它们仅在到期时间上有所不同。这些合约以 `position` 为索引，即 Databento 的每日成交量排名：位置 0 对应成交量最大的合约，在每份合约存续期的大部分时间里，该位置对应**近月合约**；位置 1 和 2 对应成交量排在其后的两个合约。成交量排名与到期顺序并不相同：换月前后，即将到期的合约成交量排在第二。因此，每行也记录了该合约的 `contract_month`，下文按到期顺序读取曲线。

# %%
df = load_cme_futures(products=sorted(ALL_PRODUCTS)).rename(
    {"session_date": "timestamp", "tenor": "position"}
)
df = df.filter(~pl.col("timestamp").is_in(EXCLUDED_SESSIONS))

if MAX_PRODUCTS > 0:
    df = df.filter(pl.col("product").is_in(ARIMA_PRODUCTS))

# 显示文字：已加载 `{len(df):,}` 行，涵盖 `{df['product'].n_unique()}` 个品种
print(f"Loaded {len(df):,} rows, {df['product'].n_unique()} products")
# 显示文字：日期范围：`{df['timestamp'].min()}` 至 `{df['timestamp'].max()}`
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# %% [markdown]
# 这三十个品种不能当作三十条可互换的序列。它们分属七个板块，各板块的走势各有其驱动因素。下文的模型逐个品种拟合，因此读者需要记住每个品种属于哪个板块。
#
# 每行对应一个板块，列出其中的品种、最早出现品种报价的交易日、所有品种都已有报价的交易日，以及该板块贡献了多少条近月合约的品种－交易日记录。从表中可以读出两点。
#
# 面板中的品种基本同时开始报价。除一个板块外，各板块的两个日期列都是同一个交易日。正是这个例外，使股指板块的交易日记录数少于其他任何同样含四个品种的板块。对比两列日期即可找出这个例外。
#
# 交易日记录数的其余差异来自节假日安排。各板块的休市日不完全相同，因此纵观整个面板，农业和畜牧业合约的每个品种都比金融合约少约一百个有报价的交易日。对于逐个品种拟合的模型，这一影响很小；对 C.3 节而言，影响却很大，因为该节每天都要计算所有品种的平均持有收益，必须决定如何处理当天未结算的品种。

# %%
_front = df.filter(pl.col("position") == 0)
_sector_of = {p: sector for sector, products in PRODUCT_GROUPS.items() for p in products}
universe_table = (
    _front.with_columns(
        pl.col("product").replace_strict(_sector_of, default="unclassified").alias("sector")
    )
    .group_by(["sector", "product"])
    .agg(pl.col("timestamp").min().alias("product_start"), pl.len().alias("sessions"))
    .group_by("sector")
    .agg(
        pl.col("product").sort().str.join(" ").alias("products"),
        pl.col("product").n_unique().alias("n_products"),
        pl.col("product_start").min().alias("first_product_quoting"),
        pl.col("product_start").max().alias("all_products_quoting"),
        pl.col("sessions").sum().alias("front_month_sessions"),
    )
    .sort("front_month_sessions", descending=True)
)
universe_table

# %% [markdown]
# <a id="a-why-a-feature-built-from-a-fitted-model-is-a-different-hazard"></a>
#
# ## A. 为什么用拟合模型构建特征会带来另一种风险
#
# [`03_financial_features`](03_financial_features.ipynb) 中的特征都由公式计算。3 月 3 日的 63 个交易日平均持有收益只使用截至 3 月 3 日的 63 个交易日的持有收益，因此只看公式就能判断当时能否算出这个值。
#
# 本笔记本的特征并非直接由公式算出。每个特征都是模型的输出，而模型的**参数由数据估计得出**，因此参数包含的信息也是特征所用信息的一部分。假设我们用全部历史价格一次性估计 C 节的隐马尔可夫模型，再让它判断 2016 年 3 月 3 日市场处于哪种状态。答案取决于模型估计出的两个状态均值和转移概率，而这些参数用到了文件中的每个交易日，包括 2023 年的数据。3 月 3 日的计算公式里没有任何地方提到 2023 年。这种依赖通过参数传递，在使用特征值时看不出来。
#
# 正因为这种错误不露痕迹，才需要把它说清楚。笔记本运行不报错，特征看似合理，与未来收益率的相关性却高于应有水平，因为构建特征时已经间接用到了部分未来收益信息。用这类特征训练的模型会报告同一策略在实际交易中不可能取得的业绩，直到有人试着交易，差距才会显现。
#
# 消除这一问题的规则只有一句话：**计算某个交易日的特征值时，所用的任何参数都不得用该日或此后任何交易日的数据估计。** 落实这条规则有两个环节，下文都会执行。
#
# **限定参数估计的数据范围。** 这里需要拟合的两个模型采用同一做法：**随时间向前推进，定期重新估计。** 先积累一个预热期的数据并拟合模型，用这次拟合的结果处理接下来的 `refit_every` 个交易日，再用截至那时的全部数据重新拟合。无论附近是否恰好有时段边界，任何交易日的数据都不会用于估计为该日生成特征的模型。
#
# **划分前推时段本身做不到这一点，但直到 2026-09-04，C.3 节的隐马尔可夫模型都依赖这种做法。** 每个时段用整个训练窗口估计一次，再从该窗口的*起点*向前滤波。这样做对评估交易日符合时间因果顺序，对训练交易日却不符合：八年训练窗口中最早的那些行使用了根据其后八年数据估计的参数，而每一行评估数据使用的参数都只根据此前的数据估计。因此，下游模型用这列特征的一个版本拟合，却用另一个版本评分。整个过程没有报错，因为每个时段内部的数据行彼此一致，输出文件又没有记录估计窗口。C.1 节的 ARIMA 原本就按预定计划重新拟合，C.3 节现在也这样做。每次估计的数据范围由重拟合计划决定，与时段无关，因此本笔记本写出的文件根本没有时段列。
#
# **拟合好的模型只能向前运行，不能向后运行。** 即使用训练数据估计出的模型，在*应用*时也可能用到未来信息。对于 3 月 3 日，可以向隐马尔可夫模型提出两个不同的问题：给定截至 3 月 3 日的全部信息，最可能的状态是什么？给定整条序列，最可能的状态又是什么？库函数默认回答第二个问题，等到 4 月的数据到来，它对 3 月 3 日的判断就会改变。只有第一个答案是 3 月 3 日当时就能得到的量。C 节计算第一个答案，并通过删除较晚的观测、检查该数值是否不变来展示区别。
#
# <a id="b-the-periods-and-what-they-are-for"></a>
#
# ## B. 时段及其用途
#
# 这里确定前推时段的边界，用来限定 F 节的**特征检验**范围。若在估计模型时已经使用的交易日上检验特征，衡量到的只是它对历史的拟合程度，无法判断它能否预测，因此 F 节只在评估窗口内检验。每次拟合的范围由上文的估计计划限定。
#
# 有一条边界确实约束每次拟合，即留出集的起点。越过这条边界，两个模型都不再重新估计，而是在整个留出窗口内沿用边界前最后一次估计的参数。无论预测过程看起来多么符合时间因果顺序，只要用留出集的交易日重新拟合了系数，这个参数就已经用留出集估计过了。
#
# 这些时段边界取自前瞻收益率文件，而非价格文件。两者涵盖的日期不同：前瞻收益率需要等后续窗口结束才能确定，因此标签文件的截止日期早于价格文件。下游模型笔记本按标签文件划分时段，这里使用同一数据表划分，才能使本阶段输出中的时段编号在连接两侧含义一致。

# %% [markdown]
# 这里确定三件事，下文都会用到。
#
# **本案例研究以哪种前瞻收益率为核心。** 这一选择从配置中读取，无需手动填写，因为它必须同时确定三件事：[`02_labels`](02_labels.ipynb) 写出的文件、每个训练窗口与评估窗口之间预留的间隔，以及 F 节计算相关性时使用的滞后阶数。
#
# **训练与评估之间的间隔。** 在最后一个训练交易日作出的决策，要再过 `LABEL_HORIZON_SESSIONS` 个交易日才能确定结果。如果从下一个交易日就开始评估，用于模型评分的结果窗口便会与训练标签覆盖的日期重叠。因此，两个窗口之间要留出这么长的间隔。这种做法称为**清除重叠样本**，间隔的长度由 `LABEL_BUFFER` 决定。
#
# **留出集从哪里开始。** 历史数据的最后一段被单独留出，研究过程中任何环节都不读取它，这样最终就有一段时期，可以让定型的策略像首次投入使用一样运行。留出集的第一个交易日是 `HOLDOUT_START`。
#
# F 节需要更严格的边界。它根据前瞻收益率给特征评分，而在 `t` 作出的决策，要到 `t` 之后的第 `LABEL_HORIZON_SESSIONS` 个交易日才能确定结果。要在留出集之外观察到这个结果，`t` 本身就必须比留出集的起点至少早这么多个交易日。因此，按交易所实际开市的交易日倒推，F 节可评分的最后一个决策日为 `LAST_SCORABLE_DECISION_DATE`。

# %%
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
assert LABEL_BUFFER, f"No label buffer configured for {PRIMARY_LABEL}"
LABEL_HORIZON_SESSIONS = int(re.match(r"^(\d+)", LABEL_BUFFER).group(1))

label_frame = pl.read_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
splits = generate_cv_splits(
    label_frame.select("timestamp").unique().sort("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
)
if MAX_FOLDS > 0:
    splits = select_folds(splits, range(MAX_FOLDS))


def _as_date(value) -> date:
    return pd.Timestamp(value).date()


_evaluation_config = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = _as_date(_evaluation_config["holdout_start"])
HOLDOUT_END = _as_date(_evaluation_config["holdout_end"])
_sessions = df.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
_pre_holdout = [d for d in _sessions if d < HOLDOUT_START]
LAST_SCORABLE_DECISION_DATE = _pre_holdout[-(LABEL_HORIZON_SESSIONS + 1)]

# 显示文字：预测目标为 `{PRIMARY_LABEL}`，因此训练与评估之间留出 `{LABEL_HORIZON_SESSIONS}` 个交易日。
print(
    f"Predicting {PRIMARY_LABEL}, so training and evaluation are held "
    f"{LABEL_HORIZON_SESSIONS} sessions apart."
)
# 显示文字：共 `{len(splits)}` 个前推时段，按从近到远的顺序排列：
print(f"{len(splits)} walk-forward periods, most recent first:")
for s in splits:
    # 显示文字：时段 `{s['fold']}`：训练 `{s['train_start']}` → `{s['train_end']}`，评估 `{s['val_start']}` → `{s['val_end']}`
    print(
        f"  Period {s['fold']}: train {s['train_start']} → {s['train_end']}, "
        f"evaluate {s['val_start']} → {s['val_end']}"
    )
# 显示文字：留出集始于 `{HOLDOUT_START}`。F 节不对 `{LAST_SCORABLE_DECISION_DATE}` 之后的决策评分，因此它读取的每个结果都在留出集开始前就已确定。
print(
    f"The holdout opens {HOLDOUT_START}. Section F scores no decision after "
    f"{LAST_SCORABLE_DECISION_DATE}, so every outcome it reads is settled before that."
)

# %% [markdown]
# 图中画出了五个评估窗口，以及每个窗口前的间隔。这张图说明 F 节在哪些日期检验特征。图中的时段边界已不再限定任何一次拟合。每对横条之间的空白是为清除重叠样本而留出的间隔，长度由标签期限决定，以确保训练交易日的结果窗口不会延伸到模型的评分窗口。所有横条都止于留出集阴影区之前。
#
# 各模型读取的序列构建完成后，再分别绘制估计计划：C.1 节末尾绘制 ARIMA 的计划，C.3 节末尾绘制市场状态马尔可夫链的计划。每个模型都以自身序列为时间轴，因为两者的预热期从不同日期开始。
#
# **本笔记本写出的文件有意保留了日期落在留出集内的行。** 下游的留出集评估需要这些交易日的特征值。不能延伸进留出集的是参数估计，两个模型都不会在留出集内估计参数：截至边界前的最后一个交易日，两个模型均停止重新估计，并在整个留出窗口沿用最后一组参数。E 节逐列输出各列在哪些位置有值。

# %%
fig = go.Figure()
_span_style = {
    "Training window": COLORS["blue"],
    "Evaluation window": COLORS["amber"],
}
_seen: set[str] = set()
for split in splits:
    row = f"Period {split['fold']}"
    for kind, (start, end) in (
        ("Training window", (split["train_start"], split["train_end"])),
        ("Evaluation window", (split["val_start"], split["val_end"])),
    ):
        fig.add_trace(
            go.Scatter(
                x=[pd.Timestamp(start).isoformat(), pd.Timestamp(end).isoformat()],
                y=[row, row],
                mode="lines",
                line={"width": 18, "color": _span_style[kind]},
                name=kind,
                legendgroup=kind,
                showlegend=kind not in _seen,
            )
        )
        _seen.add(kind)

fig.add_vrect(
    x0=pd.Timestamp(HOLDOUT_START).isoformat(),
    x1=pd.Timestamp(df["timestamp"].max()).isoformat(),
    fillcolor=COLORS["neutral"],
    opacity=0.10,
    line_width=0,
    layer="below",
)
fig.add_vline(
    x=pd.Timestamp(HOLDOUT_START).isoformat(), line_dash="dash", line_color=COLORS["negative"]
)
fig.update_layout(
    title=(
        "Each period trains, waits out the label horizon, then evaluates"
        "<br><sup>The gap between the bars is the purge. The dashed rule is where the "
        "holdout opens; the shaded region is held out."
        "<br>These windows bound the screen in section F, not the fits.</sup>"
    ),
    xaxis_title="Session",
    yaxis_title="",
    height=360,
    margin={"l": 90, "t": 110},
)
# 显示文字：横向时间轴约从 2012 年延伸至 2025 年，每个时段占一行，编号从 0 到 4。每行先是一段较长的深色训练窗口，中间隔着一段清晰可见的空白，随后是一段较短的琥珀色评估窗口。中间的空白用于等待标签期限结束，以清除重叠样本。各组窗口逐期向前移动。竖直虚线标出留出集的起点，线后全部区域以阴影标示，没有任何评估窗口延伸到阴影区内。
show_plotly_with_alt(
    fig,
    "Horizontal timeline with one row per period, periods 0 to 4, running from about 2012 to "
    "2025. Each row shows a long dark training window followed, after a visible gap, by a "
    "shorter amber evaluation window; the gap between them is the purge that waits out the label "
    "horizon. The windows step forward period by period. A dashed vertical rule marks where the "
    "holdout opens and a shaded band covers everything after it; no evaluation window reaches "
    "into that band.",
)

# %% [markdown]
# <a id="the-input-all-three-models-read-carry"></a>
#
# ## 三个模型共同的输入：持有收益
#
# 持有收益是近月合约价格与次近月合约价格之比的对数，再按两份合约的到期间隔折算为年率：
#
# $$c_{p,t} = \frac{12}{m^{(1)}_{p,t} - m^{(0)}_{p,t}} \, \ln \frac{F^{(0)}_{p,t}}{F^{(1)}_{p,t}}$$
#
# 其中，上标按到期先后为当日有报价的合约编号，$m$ 表示合约月份。持有近月合约的交易者必须在其到期前换入下一份合约，两者的价差就是换月时赚取或支付的差额。在**期货贴水**时，近月合约较贵，持有收益为正；在**期货升水**时，近月合约较便宜，持有收益为负。按两份合约到期相隔的月数折算，能源期货曲线相隔一个月，金融期货曲线相隔三个月，就能把每条曲线上的持有收益统一为年率。这样，同一数值在国债期货曲线和原油期货曲线上就有相同的含义。
#
# 由此得到两条衍生序列。**平滑持有收益**是 `CARRY_SMOOTHING` 个交易日内持有收益的平均值，可滤除模型原本会拟合的每日结算噪声。**持有收益 z 分数**表示平滑后的持有收益偏离其过去 `CARRY_ZSCORE_WINDOW` 个交易日的均值多少个标准差，从而可以在同一尺度上比较以美元报价的黄金和以美分报价的玉米。
#
# [`03_financial_features`](03_financial_features.ipynb) 以 `carry_zscore_63d` 为名写出同一个 z 分数，但它按合约记录，每个合约一行，而非每个品种一行。这里的模型需要每个品种一条序列，因此直接从原始价格出发，按相同定义重新计算成所需形状，两个窗口均从同一配置读取，无需重新整形该文件中的数据。正因如此，本笔记本写出的文件将原始价格记为输入，没有将其他特征文件列为输入。


# %%
def compute_carry(data: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算最早到期的两份合约之间的年化持有收益，并对其进行平滑和 z 分数标准化。
    """Annualized carry between the two earliest-expiring contracts, smoothed and z-scored."""
    # 使用原始（未复权）收盘价：计算期限结构价差必须使用合约在同一时点的实际价格，不能使用按比例复权的序列，因为其价格水平包含历次换月的影响。
    carry_df = expiry_ordered_curve(data).select(
        "product",
        "timestamp",
        annualized_carry(pl.col("f0"), pl.col("f1"), pl.col("m0"), pl.col("m1")).alias("carry_pct"),
    )
    carry_df = carry_df.drop_nulls("carry_pct")

    # 按 setup.yaml 声明的窗口计算平滑持有收益和 z 分数
    carry_df = carry_df.sort(["product", "timestamp"])
    carry_df = carry_df.with_columns(
        pl.col("carry_pct")
        .rolling_mean(window_size=CARRY_SMOOTHING)
        .over("product")
        .alias("carry_smoothed"),
    )
    carry_df = carry_df.with_columns(
        (
            (
                pl.col("carry_smoothed")
                - pl.col("carry_smoothed").rolling_mean(CARRY_ZSCORE_WINDOW).over("product")
            )
            / pl.col("carry_smoothed")
            .rolling_std(CARRY_ZSCORE_WINDOW)
            .over("product")
            .clip(lower_bound=1e-6)
        )
        .clip(lower_bound=-5.0, upper_bound=5.0)
        .alias("carry_zscore")
    )

    return carry_df.select(
        ["product", "timestamp", "carry_pct", "carry_smoothed", "carry_zscore"]
    ).drop_nulls()


carry = compute_carry(df)
# 显示文字：持有收益数据：`{len(carry):,}` 条品种－日期记录
print(f"Carry data: {len(carry):,} product-dates")

# %% [markdown]
# ---
#
# <a id="c-the-three-models"></a>
#
# ## C. 三个模型
#
# 下面每个小节都说明模型推断什么、允许用哪些数据估计参数，并以可执行的断言收尾。只要实际使用的数据超出窗口限制，检查就会让笔记本报错停止，不会仅靠注释来保证窗口有效。
#
# <a id="c1-arima-what-carry-does-next"></a>
#
# ### C.1 ARIMA：预测下一交易日的持有收益
#
# 期限结构变化缓慢，因此今天的持有收益 z 分数包含有关明天 z 分数的信息。ARIMA 是处理这类序列的标准模型：它把下一个值表示为近期观测值和近期预测误差的加权和，并估计相应权重。模型的三个阶数分别指定使用多少项：`p` 个历史观测值、`q` 个历史误差；如果序列呈漂移而不回归均值，则先做 `d` 次差分。
#
# 各阶数在 `setup.yaml` 中预先声明，无需在每次重新拟合时搜索。下方单元格给出了这一选择的实测依据。按计划重新估计的只有权重，`p`、`d` 和 `q` 保持不变，因此每个区段的预测值都有相同的含义。这里不使用季节项，因为本案例关注的季节性会在 C.2 节直接衡量。
#
# **为什么每个输出都是预测值，而非拟合值。** 一次调用便逐日遍历各品种的整段历史：每一步，模型都读取截至当前交易日的历史数据，预测下一交易日。因此，每个交易日输出的都是该日到来之前作出的预测，其所用权重每 `ARIMA_REFIT_FREQ` 步重新估计一次。输出中没有任何用当期数据就地拟合的值。只有积累了足够的历史数据才能开始估计并向前推进，因此每个品种历史开头的 `ARIMA_BURNIN` 个交易日都没有值。
#
# 由此得到两个特征：预测值本身 `arima_carry_forecast`，以及预测残差 `arima_carry_residual`，即实际 z 分数减去预测值。残差较大，说明持有收益的变动超出了其自身近期走势所能预示的范围。

# %% [markdown]
# 将历史数据充足的所有品种整理为以品种和日期为键的长表，一次传入。库将这些序列分配到多个计算核心上，并行执行前推计算。这里与 [`10_uncertainty_features`](../../09_model_based_features/10_uncertainty_features.ipynb) 使用相同的前推程序。控制该程序的两项设置，即预热期和重拟合间隔，均在 `setup.yaml` 的 `model_based.arima` 下声明。

# %%
_carry_ts_dtype = carry.schema["timestamp"]


# %% [markdown]
# 持有收益表的日期列使用 `pl.Date`，因此以 Python 日期表示的边界会转换为该列自身的数据类型。这样，包含端点的上界就能覆盖最后一个交易日。


# %%
def _date_lit(value) -> pl.Expr:
    # 中文说明
    # 将 Python 日期或时间戳转换为持有收益表中时间戳列的数据类型。
    """Cast a Python date or timestamp to the carry frame's timestamp dtype."""
    return pl.lit(pd.Timestamp(value).date()).cast(_carry_ts_dtype)


# %% [markdown] tags=["results"]
# **每个品种沿完整历史向前递推一次，无须按期分别递推。**
#
# 各期的边界不限制这个模型的估计范围。模型每隔 `ARIMA_REFIT_FREQ` 个交易日，就用截至当时的全部数据重新估计。因此，无论附近是否恰好有分期边界，预测某个交易日所用的权重都只根据更早的交易日拟合。这就是 A 节描述的重估安排。C.3 节的隐马尔可夫模型也按计划重估，因此预测值无须复制。每个品种在每个交易日只写入一个值。
#
# 按期拆分递推没有好处，反而有两项代价。交叉验证函数对所有序列使用同一个 `n_windows`，并以最短序列检验这个值是否可用。因此，每期调用一次，就意味着该期所有序列的递推长度都相同。2017-07-10 上市的 RTY 在五期中都是符合条件的最短序列。其他每个品种都会被截到与 RTY 相同的长度，预测将集中在各窗口末端。无论窗口从哪一年开始，每期的 ARIMA 预测都要到 2018 年才开始，连 2015 年开始的那一期也是如此。最后一期的模型声称使用了这项特征，但其训练行中有 99.87% 会缺少该特征。第二项代价不太显眼：原本只需一次的一年预热期，每期都要重新经历。
#
# 早期的持有收益数据并不稀疏。回溯至 2011 年，整个面板涵盖的三十个品种中，98.5% 的品种－交易日都有到期日最近的两份合约的报价。上述缺口会是函数调用方式造成的。
#
# 每个品种递推一次也**比每期分别递推更省计算量**。五期彼此重叠，最近一期从 2015 年到 2023 年，最早一期从 2011 年到 2019 年。因此，按期预测会对同一品种的同一日期最多计算五次，却只保留一个结果。在这个面板上，单次递推在留出集开始前共生成 86,513 个预测。每个品种经过一年的预热期后，每个交易日都有一个预测。
#
# <a id="the-order-is-declared-not-searched-for"></a>
#
# ### 预先指定阶数，不搜索阶数
#
# 阶数从 `setup.yaml` 读取，无须在每次重新拟合时通过逐步搜索，自动选出在当时可用的历史数据上得分最高的 `(p, d, q)`。这项选择关系到模型本身，而不只是外围代码，下面给出它的实测依据。
#
# 对于 30 个符合条件的品种，我们各取八个等间隔的重新拟合截止点，用 `statsforecast` 的逐步搜索方法 `auto_arima` 共搜索阶数 240 次。自动选择共返回 **52 种不同的阶数组合**，而且**没有一个品种在整个递推过程中始终采用同一组阶数**。最常见的 `(2,0,1)` 占搜索结果的 8.3%，其次是 `(2,1,2)`，占 6.2%。即使是最稳定的品种，也只有 8 个截止点中的 6 个选中了同一组阶数，其余品种的变化都更大。
#
# 在同一序列的扩展窗口上，阶数几乎每月都变，说明信息准则随样本波动，并未识别出稳定的结构。这也会让 `arima_carry_forecast` 在每个区段代表不同的量，使跨章比较失去基础：两个品种的预测，或同一品种在两期中的预测，都可能出自不同的模型。
#
# `(2,0,1)` 是最常被选中的阶数组合。是否差分并不取决于搜索结果：输入的持有收益已经转换为滚动 z 分数，并截断在正负五之间，因此在模型读取前就已平稳。`d=0` 由输入的构造方式决定。240 次搜索中有 144 次与此一致，其余 96 次对这个有界序列做了过度差分。


# %%
def _arima_fit(train: np.ndarray):
    # 中文说明
    # 按 `setup.yaml` 指定的阶数，在一个数据区段上估计系数。
    """Estimate the coefficients on one block, at the order `setup.yaml` declares."""
    with warnings.catch_warnings():
        # 较短的数据区段出现收敛警告是预期现象，递推过程本身设有预热期来处理这种情况。
        # 如果拟合确实失败，则会抛出异常并停止递推。
        warnings.simplefilter("ignore")
        return ARIMA(train[:, 0], order=ARIMA_ORDER).fit()


def _arima_apply(fitted, prefix: np.ndarray) -> np.ndarray:
    # 中文说明
    # 使用该区段估计的系数，对序列前缀中的各个时点做单步预测。
    """One-step forecasts across a prefix, under the coefficients that block estimated."""
    return arima_one_step_forecast(fitted, prefix).reshape(-1, 1)


def _arima_one_product(payload: tuple[str, np.ndarray, np.ndarray, int]) -> pl.DataFrame:
    # 中文说明
    # 对一个品种做前向递推。由于函数在工作进程中运行，因此定义在模块顶层，可用 pickle 序列化。
    """Walk one product. Module level and picklable, because it runs in a worker process."""
    product, values, dates, frozen_after = payload
    forecast = walk_forward_feature(
        values.reshape(-1, 1),
        timestamps=dates,
        burnin=ARIMA_BURNIN,
        refit_every=ARIMA_REFIT_FREQ,
        fit=_arima_fit,
        apply=_arima_apply,
        n_features=1,
        freeze_after=frozen_after,
    )[:, 0]
    return pl.DataFrame(
        {
            "timestamp": dates,
            "product": [product] * len(dates),
            "arima_carry_forecast": forecast,
            "arima_carry_residual": values - forecast,
        }
    )


# %% [markdown]
# 只需递推一次。如果在 `HOLDOUT_START` 处截断递推，留出集内就没有任何输出，而下游的留出集评估需要其中每个交易日都有值。按这种方式，就得关闭重新拟合，再对留出集递推一次。
#
# `freeze_after` 让一次递推就能区分这两种操作。递推遍历整个序列，包括留出集中的交易日。过了留出集前的最后一个交易日，就停止重新估计，继续应用最后一次拟合的结果。必须止于留出集之前的是*参数估计*：只要在留出集的交易日上重新拟合了系数，无论相应的预测看起来多么符合时间因果性，这个参数都是在留出集上估计的。防止这种情况靠的是冻结参数，无须截断输入。每个预测仍然只以严格早于预测日期的持有收益为条件，这正是 `arima_one_step_forecast` 具备、也是 A 节所述的性质。


# %%
def _arima_walk() -> pl.DataFrame:
    # 中文说明
    # 对每个品种沿其完整历史向前递推，生成 ARIMA 单步预测。
    """One-step walk-forward ARIMA forecasts per product, over each product's whole history."""
    full = (
        carry.filter(pl.col("product").is_in(ARIMA_PRODUCTS))
        .drop_nulls(subset=["carry_zscore"])
        .sort(["product", "timestamp"])
    )
    empty = pl.DataFrame(
        schema={
            "timestamp": pl.Date,
            "product": pl.String,
            "arima_carry_forecast": pl.Float64,
            "arima_carry_residual": pl.Float64,
        }
    )

    # 根据留出集之前的历史数据判断品种是否符合条件，因为估计只能使用这部分数据。
    # 如果一个品种的持有收益序列直到留出集内才开始，无论序列总长多少，
    # 都没有可供拟合的数据。
    development = full.filter(pl.col("timestamp") < _date_lit(HOLDOUT_START))
    lengths = development.group_by("product").len().sort("len")
    required = ARIMA_BURNIN + 30
    eligible = lengths.filter(pl.col("len") >= required)
    excluded = lengths.filter(pl.col("len") < required)
    if excluded.height:
        # 列出被排除的品种名称，不能只报数量。少一个品种就会改变这项特征的覆盖范围，
        # 而在 2026-08-23 之前，排除品种时没有任何提示。
        listed = ", ".join(f"{row[0]} ({row[1]})" for row in excluded.iter_rows())
        # 显示文字：已排除以下品种，其在留出集之前有持有收益数据的交易日不足 `{required}` 个：`{listed}`
        print(f"  excluded, under {required} carry sessions before the holdout: {listed}")
    if not eligible.height:
        # 显示文字：没有符合条件的品种
        print("  no eligible products")
        return empty

    payloads = []
    for product in sorted(eligible["product"].to_list()):
        series = full.filter(pl.col("product") == product)
        dates = series["timestamp"].to_numpy()
        values = series["carry_zscore"].to_numpy()
        # `_date_lit` 构造的是表达式，将其与 Series 比较，得到的仍是表达式，而非掩码。
        # 递推时决定何处冻结参数的是交易日计数本身。
        frozen_after = int(series.filter(pl.col("timestamp") < _date_lit(HOLDOUT_START)).height)
        payloads.append((product, values, dates, frozen_after))

    # 每个品种调用一次，分配到多个进程执行。各品种独立拟合，
    # 顺序执行了 49 分钟仍未结束，而以前运行整个笔记本只需 19 分钟。
    # 这里显式指定 fork 上下文，因为 Python
    # 3.14 默认使用 forkserver，它会重新导入父模块，无法访问
    # 笔记本内核中定义的函数。
    workers = max(1, min(len(payloads), (os.cpu_count() or 2) - 1))
    # 显示文字：正在拟合 `{len(payloads)}` 个品种，使用 `{workers}` 个进程
    print(f"  fitting {len(payloads)} products across {workers} processes", flush=True)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        frames = list(pool.map(_arima_one_product, payloads))

    walked = pl.concat(frames).sort(["product", "timestamp"])
    emitted = walked.drop_nulls(subset=["arima_carry_forecast"])
    # 显示文字：已拟合 `{len(payloads)}` 个品种，在 `{len(walked):,}` 个品种－交易日上共生成 `{len(emitted):,}` 个预测
    print(
        f"  {len(payloads)} products fitted, {len(emitted):,} forecasts across "
        f"{len(walked):,} product-sessions",
        flush=True,
    )
    return walked


arima_t0 = time.time()
arima_pl = _arima_walk()
if arima_pl.height and arima_pl["timestamp"].dtype != pl.Date:
    arima_pl = arima_pl.with_columns(pl.col("timestamp").cast(pl.Date))
arima_elapsed = time.time() - arima_t0

# %%
if arima_pl.height:
    # 显示文字：ARIMA 合计：`{len(arima_pl):,}` 行，涵盖 `{arima_pl['product'].n_unique()}` 个品种，耗时 `{arima_elapsed:.0f}` 秒
    print(
        f"\nARIMA total: {len(arima_pl):,} rows across "
        f"{arima_pl['product'].n_unique()} products in {arima_elapsed:.0f}s"
    )
else:
    # 显示文字：未生成 ARIMA 结果
    print("No ARIMA results generated")

# %% [markdown]
# **检查输出行的日期，以及每一期实际获得的特征值。**
#
# 日期检查针对的是留出集边界，与分期无关。留出集之前的行来自前向递推，留出集内的行来自参数冻结后的尾段。这些行必须存在，因为留出集评估要读取它们。本节重写正是为了修复留出集内没有输出的问题。如果检查仅仅禁止在留出集日期上出现特征值，那么什么也不输出就能完全通过检查。
#
# 这些检查都无法确定权重来自哪些数据。只检查输出数据框的断言也做不到，因为数据框中没有权重。权重的估计范围由调用方式和留出集边界共同限定：每次重新拟合读取的序列前缀，都在随后要预测的交易日之前结束；`_arima_walk` 则在输入端应用留出集边界。
#
# 接下来检查覆盖率，**每一期的两个窗口都要检查**。在 2026-08-23 之前，这里只报告评估窗口的覆盖率，而模型使用另一个窗口训练。因此，每次运行打印的数字都很正常，最早一期的训练行却有 99.87% 缺少同一项特征。只检查模型未用来拟合的窗口，无法说明拟合时的覆盖情况。`rules/notebook-standards.md` 的 C16 条款现在要求同时检查两个窗口，这一条款正是因本单元格而设。

# %%
if len(arima_pl) > 0:
    _key = arima_pl.select(pl.struct("product", "timestamp").is_duplicated().sum()).item()
    assert _key == 0, f"{_key} duplicate (product, timestamp) rows in the ARIMA frame"

    _holdout_window = arima_pl.filter(pl.col("timestamp") >= _date_lit(HOLDOUT_START))
    assert _holdout_window.height > 0, (
        "nothing was emitted inside the holdout window, so a holdout retrain would fit "
        "this column on nulls"
    )
    assert _holdout_window["arima_carry_forecast"].null_count() == 0, (
        "a holdout-dated row carries no forecast"
    )
    assert _holdout_window["timestamp"].max() <= HOLDOUT_END, (
        "a row was emitted past the end of the holdout window"
    )
    _pre = arima_pl.filter(pl.col("timestamp") < _date_lit(HOLDOUT_START))
    # 显示文字：对 `{arima_pl['product'].n_unique()}` 个品种递推一次：留出集开始前生成 `{_pre.drop_nulls('arima_carry_forecast').height:,}` 个预测，留出集起始日为 `{HOLDOUT_START}`；留出集内生成 `{_holdout_window.height:,}` 个预测，日期从 `{_holdout_window['timestamp'].min()}` 到 `{_holdout_window['timestamp'].max()}`，使用的系数均在边界之前估计。
    print(
        f"One walk over {arima_pl['product'].n_unique()} products: "
        f"{_pre.drop_nulls('arima_carry_forecast').height:,} forecasts before the holdout "
        f"opens {HOLDOUT_START}, and {_holdout_window.height:,} inside it from "
        f"{_holdout_window['timestamp'].min()} to {_holdout_window['timestamp'].max()}, on "
        f"coefficients estimated before the boundary."
    )
    # 显示文字：每一期各窗口中具有 ARIMA 特征值的品种－交易日数：
    print("Product-sessions carrying an ARIMA value, per period, in each window:")
    for split in splits:
        for window, start_date, end_date in (
            ("train", split["train_start"], split["train_end"]),
            ("valid", split["val_start"], split["val_end"]),
        ):
            _in = (pl.col("timestamp") >= _as_date(start_date)) & (
                pl.col("timestamp") <= _as_date(end_date)
            )
            quoted = carry.filter(_in).height
            covered = arima_pl.filter(_in).drop_nulls("arima_carry_forecast").height
            # 显示文字：第 `{split['fold']}` 期 `{window}`：有 ARIMA 值的记录为 `{covered:>7,}` 条，有报价的记录共 `{quoted:>7,}` 条（`{100 * covered / max(quoted, 1):5.1f}`%）
            print(
                f"  period {split['fold']} {window}: {covered:>7,} of {quoted:>7,} quoted "
                f"({100 * covered / max(quoted, 1):5.1f}%)"
            )

# %% [markdown]
# **图中按递推实际读取的序列，标出了实际执行的估计安排。** 灰色区段是各品种首次预测前的预热期。蓝色区段内，每隔 `ARIMA_REFIT_FREQ` 个交易日重新选择阶数和权重。分界线之后的琥珀色区段是留出集，全程沿用边界之前的最后一次估计结果。各品种的上市日期不同，预热期也在不同的交易日结束，因此各行并不对齐。与 B 节的评估窗口对照时，应看最短序列所在的那一行。

# %%
if arima_pl.height:
    _arima_schedule = (
        carry.filter(pl.col("product").is_in(arima_pl["product"].unique().to_list()))
        .filter(pl.col("timestamp") < _date_lit(HOLDOUT_START))
        .drop_nulls(subset=["carry_zscore"])
        .group_by("product")
        .agg(
            pl.len().alias("pre_holdout_sessions"),
            pl.col("timestamp").min().alias("first_session"),
        )
        .with_columns(
            (pl.col("pre_holdout_sessions") - ARIMA_BURNIN).alias("forecasts"),
            (
                (pl.col("pre_holdout_sessions") - ARIMA_BURNIN + ARIMA_REFIT_FREQ - 1)
                // ARIMA_REFIT_FREQ
            ).alias("estimates"),
        )
        .sort("pre_holdout_sessions")
    )
    # 显示文字：ARIMA 预热期为 `{ARIMA_BURNIN}` 个交易日，每隔 `{ARIMA_REFIT_FREQ}` 个交易日重新拟合：共估计 `{_arima_schedule['estimates'].sum():,}` 次，生成 `{_arima_schedule['forecasts'].sum():,}` 个预测，每个品种估计 `{_arima_schedule['estimates'].min()}` 至 `{_arima_schedule['estimates'].max()}` 次。
    print(
        f"ARIMA burn-in {ARIMA_BURNIN}, refit every {ARIMA_REFIT_FREQ}: "
        f"{_arima_schedule['estimates'].sum():,} estimates over "
        f"{_arima_schedule['forecasts'].sum():,} forecasts, "
        f"{_arima_schedule['estimates'].min()} to {_arima_schedule['estimates'].max()} "
        f"per product."
    )
    _arima_schedule.head(5)

# %% [markdown]
# ---
#
# <a id="c2-a-rolling-fourier-transform-which-cycles-carry-is-running-at"></a>
#
# ### C.2 滚动傅里叶变换：持有收益按哪些周期波动
#
# 农作物每年在同一时节收获，供暖需求每到冬季便达到高峰，因此持有玉米或天然气头寸的成本逐月有别。持有收益也随之呈现周期性。傅里叶变换可以找出这些周期：它把一段序列表示为不同波长的波之和，并给出每个波对序列波动的贡献。这一贡献通常称为该波长对应的**功率**。
#
# 对过去 `FFT_WINDOW` 个交易日的数据进行变换，每个品种在每个交易日可得到五个数值：
#
# - `fft_dominant_period` - 功率最大的波的周期，以交易日计。
#   接近 252 表示该品种按年波动，接近 21 则表示按月波动，很可能根本没有季节性。
# - `fft_energy_63d` 和 `fft_energy_126d` - `FFT_TARGET_PERIODS` 指定的两个周期，即季度和半年周期，各自占总功率的比例。
# - `fft_spectral_entropy` - 功率在不同波长上的分散程度。熵低说明一个周期占主导，序列接近周期性波动；熵高说明功率分散，没有突出的周期，这正是噪声的表现。
# - `fft_spectral_energy` - 总功率，衡量序列在窗口内的总体波动幅度，为理解上述三个占比提供参照。


# %% [markdown]
# 先看单个窗口的变换。首先减去该窗口自身的均值，因为变换会把序列中的常数分量，也就是波长无穷大的波，列为最大的分量。这只说明持有收益平均而言为负，并不代表存在周期。出于同样的原因，所有汇总指标都剔除这一分量。


# %%
def _fft_window_features(segment: np.ndarray, target_periods: list[int]) -> dict[str, float]:
    centered = segment - segment.mean()
    fft_vals = np.fft.rfft(centered)
    power = np.abs(fft_vals) ** 2
    freqs = np.fft.rfftfreq(len(segment))
    total_power = np.sum(power[1:])

    output = {
        "total_power": float(total_power),
        "dominant_period": float("nan"),
        "spectral_entropy": float("nan"),
    }
    for period in target_periods:
        output[f"energy_{period}d"] = float("nan")

    if len(power) <= 1 or total_power <= 0:
        return output

    dom_idx = np.argmax(power[1:]) + 1
    if freqs[dom_idx] > 0:
        output["dominant_period"] = float(1.0 / freqs[dom_idx])

    p_norm = power[1:] / total_power
    p_norm = p_norm[p_norm > 0]
    output["spectral_entropy"] = float(-np.sum(p_norm * np.log(p_norm)))

    for period in target_periods:
        target_freq = 1.0 / period
        freq_idx = np.argmin(np.abs(freqs - target_freq))
        low_idx = max(1, freq_idx - 1)
        high_idx = min(len(power), freq_idx + 2)
        output[f"energy_{period}d"] = float(np.sum(power[low_idx:high_idx]) / total_power)
    return output


# %% [markdown]
# 窗口每次向前滑动一个交易日，每个结果都写在窗口结束*之后*的第一个索引处，因此 `t` 处的值绝不会读取 `t` 处的观测值。


# %%
def rolling_fft_features(
    signal: np.ndarray,
    window: int = 252,
    target_periods: list[int] | None = None,
) -> dict[str, np.ndarray]:
    if target_periods is None:
        target_periods = [63, 126]

    n = len(signal)
    spectral_energy = np.full(n, np.nan)
    dominant_period = np.full(n, np.nan)
    spectral_entropy = np.full(n, np.nan)
    freq_energies = {p: np.full(n, np.nan) for p in target_periods}

    for t in range(window, n):
        window_stats = _fft_window_features(signal[t - window : t], target_periods)
        spectral_energy[t] = window_stats["total_power"]
        dominant_period[t] = window_stats["dominant_period"]
        spectral_entropy[t] = window_stats["spectral_entropy"]
        for period in target_periods:
            freq_energies[period][t] = window_stats[f"energy_{period}d"]

    result = {
        "fft_spectral_energy": spectral_energy,
        "fft_dominant_period": dominant_period,
        "fft_spectral_entropy": spectral_entropy,
    }
    for period, energy in freq_energies.items():
        result[f"fft_energy_{period}d"] = energy
    return result


# %% [markdown]
# 每次处理一个品种，遍历其完整历史。这个变换是 C 节的例外：它不估计任何参数。ARIMA 要拟合权重，C.3 节的模型要拟合状态均值和转移概率，两者都需要按计划重新拟合。对一个窗口做变换只是对窗口内的数值执行固定运算，完全没有待估参数。因此，和滚动平均一样，可以安全地沿完整历史计算一次。窗口只回看历史，所以任何交易日的值都不会读取更晚的观测。

# %%
fft_results = []

for product in ARIMA_PRODUCTS:
    prod_carry = (
        carry.filter(pl.col("product") == product)
        .sort("timestamp")
        .drop_nulls(subset=["carry_pct"])
    )
    if len(prod_carry) < FFT_WINDOW + 50:
        continue

    signal = prod_carry["carry_pct"].to_numpy()
    dates = prod_carry["timestamp"].to_list()

    fft_out = rolling_fft_features(signal, window=FFT_WINDOW, target_periods=FFT_TARGET_PERIODS)

    prod_df = pl.DataFrame({"timestamp": dates, "product": product, **fft_out})
    fft_results.append(prod_df)
    valid_count = prod_df.drop_nulls(subset=["fft_spectral_energy"]).height
    # 显示文字：`{product}`：`{valid_count}` 个有效 FFT 观测值
    print(f"  {product}: {valid_count} valid FFT observations")

# %% [markdown]
# 每个品种在每个交易日对应一个值，这就是整个数据框。在 2026-09-04 之前，这些值还要按期各复制一份，因为期号是下游模型连接数据所用键的一部分，每项特征都必须带上它。这里没有估计参数，各份副本完全相同；复制只是为了满足当时的键要求，如今键中已不再包含期号。

# %%
if fft_results:
    fft_pl = pl.concat(fft_results)
    fft_base = fft_pl
    # 显示文字：已计算 `{len(fft_pl):,}` 个不同品种－交易日的频谱特征
    print(f"\nSpectral features computed on {len(fft_pl):,} distinct product-sessions")
else:
    fft_pl = pl.DataFrame(
        schema={
            "timestamp": pl.Date,
            "product": pl.String,
            "fft_spectral_energy": pl.Float64,
            "fft_dominant_period": pl.Float64,
            "fft_spectral_entropy": pl.Float64,
            "fft_energy_63d": pl.Float64,
            "fft_energy_126d": pl.Float64,
        }
    )
    fft_base = fft_pl
    # 显示文字：未生成 FFT 结果
    print("No FFT results generated")

# %% [markdown]
# **检查窗口是否只回看历史。** 这个变换没有待估参数，唯一可能读到未来数据的途径就是窗口本身，切片索引偏一位就足以造成问题。要验证这一点，应该重新计算，光重读代码还不够：删除日期 `t` 之后的所有观测，对剩余序列做变换，`t` 处的值必须与原来完全相同。

# %%
if fft_results:
    probe_product = fft_base["product"][0]
    probe_signal = (
        carry.filter(pl.col("product") == probe_product)
        .sort("timestamp")
        .drop_nulls(subset=["carry_pct"])["carry_pct"]
        .to_numpy()
    )
    probe_t = FFT_WINDOW + 100
    full_pass = rolling_fft_features(
        probe_signal, window=FFT_WINDOW, target_periods=FFT_TARGET_PERIODS
    )
    truncated = rolling_fft_features(
        probe_signal[: probe_t + 1], window=FFT_WINDOW, target_periods=FFT_TARGET_PERIODS
    )
    for key in full_pass:
        assert np.isclose(full_pass[key][probe_t], truncated[key][probe_t], equal_nan=True), key
    # 显示文字：重新计算的结果一致：对于 `{probe_product}` 在交易日 `{probe_t}` 的观测，删除其后的 `{len(probe_signal) - probe_t - 1}` 个观测值，得到的每个频谱特征值都与原来相同。
    print(
        f"Recomputation agrees: for {probe_product} at session {probe_t}, deleting the "
        f"{len(probe_signal) - probe_t - 1} observations that come after it leaves every "
        f"one of its spectral values unchanged."
    )

# %% [markdown]
# ---
#
# <a id="c3-a-hidden-markov-model-which-of-two-states-the-book-is-in"></a>
#
# ### C.3 隐马尔可夫模型：整个组合处于两种状态中的哪一种
#
# 前两个模型每次考察一个品种。这个模型考察整个组合：每个交易日只输入一个数，即三十个品种的平均持有收益。
#
# **隐马尔可夫模型**假设序列由这样一个系统生成：系统只有少数几种状态，任何时刻都处于其中一种；每种状态生成的观测值各有其均值和离散程度；系统以固定概率在状态间切换。之所以称为隐状态，是因为能直接观察到的只有状态产生的数值，状态本身始终不可见。拟合模型就是仅凭观测值估计这些均值、离散程度和转移概率。
#
# 这里使用两种状态，对应期限结构的两种形态。在一种状态下，近月合约的结算价高于次近月合约，多头头寸向后者展期时赚取价差。这是**期货贴水**，持有收益为正。在另一种状态下，次近月合约更贵，同样的展期操作需要支付价差。这是**期货升水**，持有收益为负。
#
# 模型输出两项特征：`hmm_carry_regime_prob` 表示组合处于较高持有收益状态的概率，`hmm_regime_duration` 表示当前概率较高的状态已连续维持了多少个交易日。
#
# **有两件事都必须做对，而且两者各有要求。** 首先，要按计划重新估计参数，每次估计只能读取早于其适用交易日的数据。其次，要*向前*运行模型来求状态概率：某个交易日的结果只使用当天及此前所有交易日的数据，不使用更晚的数据。库自带的 `predict_proba` 回答的是另一个问题，它以整个序列为条件，因此几个月后的数据到来时，它对某个交易日给出的答案也会改变。这样的量在当时并不存在，不能用作特征。下面用断言检查这两点。
#
# 本案例与其他拟合隐马尔可夫模型的案例共用 `case_studies/utils/temporal.py` 中的三部分实现：以 k-means 划分结果初始化 EM 的拟合过程、下文的排序规则和前向递推。其中，前向递推用到了 `hmmlearn` 的私有接口，因此只需实现一次、编写一份文档，不宜复制到每个需要它的笔记本中。

# %% [markdown]
# **对同一组数值拟合两次。** 参数估计在单线程上运行。随机种子固定了抽样结果，却不能固定算术运算的先后顺序。k-means 并行累加距离，而浮点加法不满足结合律，因此多线程拟合得到的初始均值在最低几位可能不同，EM 又会将这种差异传递给转移概率。固定为单线程后，运行本笔记本两次会得到相同的特征值，这正是 E 节写入的内容指纹所反映的。

# %% [markdown]
# **为两种状态赋予稳定的标识。** EM 按收敛时的顺序返回状态。如果没有排序规则，同一种拟合状态在一次估计中可能是状态 0，下次却是状态 1，以其中一种状态命名的特征便会在同一序列的不同时段具有不同含义。排序依据必须与特征名称所指的量一致：`hmm_carry_regime_prob` 是处于*较高持有收益*状态的概率，因此要按各状态估计出的平均持有收益排序，较低者在前。D 节绘出这两个均值随历次估计的变化，可以据此检查排序。

# %% [markdown]
# <a id="building-the-one-number-per-session-the-model-reads"></a>
#
# #### 构造模型在每个交易日读取的单一数值
#
# 计算整个品种池的平均持有收益，听起来简单，做起来却不然。相邻交易日参与计算的品种必须相同，否则即使持有收益没变，参与的品种一变，平均值也会变。这家交易所的各板块遵循不同的节假日安排：金属市场休市的交易日，谷物仍可能照常结算。如果只对当天恰好结算的品种取平均，均值就会因与期限结构无关的原因而跳变。
#
# 因此，如果某个品种当天没有结算，就沿用最近一次结算时的持有收益，最多沿用 `HOLD_LAST_SETTLE_SESSIONS` 个交易日。旧值只向后续日期延用，绝不回填更早的日期。如果缺席时间更长，或品种尚未开始交易，就将其排除在当天的均值计算之外，不用陈旧的数值代替。
#
# 沿用上次结算值只能弥补一部分缺口。下面的单元格衡量它究竟能弥补多少：一共出现过多少次缺席，其中有多少次像节假日休市所预期的那样只持续一个交易日，最长一次持续多久，以及沿用两个交易日能填补全部缺失品种－交易日的多大比例。未能填补的缺口会使参与计算的品种变少，下方会打印每个交易日参与计算的品种数。
#
# `HOLD_LAST_SETTLE_SESSIONS` 取决于这项测量，因此只用留出集之前的交易日来测量。只要是查看留出集后才选定的常数，就是在留出集上估计的参数，无论后续代码如何使用它。出于同样的原因，模型读取的观测序列也止于同一边界。

# %%
HOLD_LAST_SETTLE_SESSIONS = 2  # 最近一次结算值可沿用的交易日数

pre_holdout_carry = carry.filter(pl.col("timestamp") < _date_lit(HOLDOUT_START))
_carry_sessions = (
    pre_holdout_carry.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
)
_session_index = {d: i for i, d in enumerate(_carry_sessions)}
_absence_runs = []
for (_product,), _product_rows in pre_holdout_carry.group_by("product"):
    _seen = np.sort(np.array([_session_index[d] for d in _product_rows["timestamp"].to_list()]))
    _gaps = np.diff(_seen) - 1
    _absence_runs.extend(int(g) for g in _gaps[_gaps > 0])
_absence_runs = np.array(_absence_runs)
_missing_cells = int(_absence_runs.sum())
_held_cells = int(np.minimum(_absence_runs, HOLD_LAST_SETTLE_SESSIONS).sum())

# 显示文字：各品种的历史序列中途共出现 `{len(_absence_runs):,}` 次缺失，涉及 `{_missing_cells:,}` 个品种－交易日，品种－交易日总数为 `{len(_carry_sessions) * pre_holdout_carry['product'].n_unique():,}`。
print(
    f"A product goes missing mid-history {len(_absence_runs):,} times, over "
    f"{_missing_cells:,} product-sessions of "
    f"{len(_carry_sessions) * pre_holdout_carry['product'].n_unique():,}."
)
# 显示文字：缺失一个交易日：`{(_absence_runs == 1).sum():,}` 次   两个交易日：`{(_absence_runs == 2).sum():,}` 次   更长：`{(_absence_runs > 2).sum():,}` 次   最长：`{_absence_runs.max()}` 个交易日
print(
    f"  gone for one session: {(_absence_runs == 1).sum():,}   "
    f"two: {(_absence_runs == 2).sum():,}   "
    f"longer: {(_absence_runs > 2).sum():,}   longest: {_absence_runs.max()} sessions"
)
# 显示文字：将上次结算值沿用 `{HOLD_LAST_SETTLE_SESSIONS}` 个交易日，可填补 `{_held_cells:,}` 个品种－交易日，缺失的品种－交易日共 `{_missing_cells:,}` 个（填补比例为 `{100 * _held_cells / _missing_cells:.0f}`%）。
print(
    f"Holding the last settlement for {HOLD_LAST_SETTLE_SESSIONS} sessions covers "
    f"{_held_cells:,} of the {_missing_cells:,} missing product-sessions "
    f"({100 * _held_cells / _missing_cells:.0f}%)."
)

# %% [markdown]
# 计算均值时，先列出每个交易日的全部品种，将上次结算值向后续日期延用，
# 再对当天有值的品种取平均。

# %%
_basket_grid = (
    pre_holdout_carry.select("timestamp")
    .unique()
    .join(pre_holdout_carry.select("product").unique(), how="cross")
)
held_carry = (
    _basket_grid.join(pre_holdout_carry, on=["product", "timestamp"], how="left")
    .sort(["product", "timestamp"])
    .with_columns(pl.col("carry_pct").forward_fill(limit=HOLD_LAST_SETTLE_SESSIONS).over("product"))
)


def _portfolio_series(source: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在完整的品种网格上沿用上次结算值，每个交易日得到一个持有收益观测值。
    """One carry observation per session, from a complete product grid with the hold applied."""
    grid = source.select("timestamp").unique().join(source.select("product").unique(), how="cross")
    held = (
        grid.join(source, on=["product", "timestamp"], how="left")
        .sort(["product", "timestamp"])
        .with_columns(
            pl.col("carry_pct").forward_fill(limit=HOLD_LAST_SETTLE_SESSIONS).over("product")
        )
    )
    return (
        held.group_by("timestamp")
        .agg(
            pl.col("carry_pct").mean().alias("portfolio_carry"),
            pl.col("carry_pct").is_not_null().sum().alias("products_in_basket"),
        )
        .sort("timestamp")
        .drop_nulls()
    )


portfolio_carry = _portfolio_series(pre_holdout_carry)

# 这是同一序列的未截断版本。递推读取这个版本，因为留出集的每个交易日都需要一个值。
# 必须止于留出集之前的是参数估计。这个限制由 `freeze_after` 实施，无须截断输入：
# 过了留出集前的最后一个交易日，递推就停止重新估计，继续应用最后一次拟合的结果。
# `HOLD_LAST_SETTLE_SESSIONS` 仍然根据上面截断后的序列确定，
# 因为查看留出集后才选定的常数，就是在留出集上估计的参数。
portfolio_carry_full = _portfolio_series(carry)
assert portfolio_carry_full.filter(pl.col("timestamp") < _date_lit(HOLDOUT_START)).equals(
    portfolio_carry
), (
    "the uncut portfolio series disagrees with the cut one before the holdout opens, so the "
    "holdout period would be filtered over a different history than it was estimated on"
)

# 显示文字：模型共读取 `{len(portfolio_carry):,}` 个交易日的数据，每个交易日一个观测值。
print(f"The model reads one observation on each of {len(portfolio_carry):,} sessions.")
# 显示文字：各交易日参与均值计算的品种数：最少 `{portfolio_carry['products_in_basket'].min()}` 个，最多 `{portfolio_carry['products_in_basket'].max()}` 个，中位数为 `{portfolio_carry['products_in_basket'].median():.0f}` 个，品种总数为 `{len(ALL_PRODUCTS)}` 个。
print(
    f"Products behind each of those averages: "
    f"{portfolio_carry['products_in_basket'].min()} at the thinnest, "
    f"{portfolio_carry['products_in_basket'].max()} at the fullest, "
    f"median {portfolio_carry['products_in_basket'].median():.0f} of {len(ALL_PRODUCTS)}."
)

# %% [markdown]
# 从窗口的第一个交易日起向前计数，计算当前状态已连续维持了多少个交易日：


# %%
def _regime_duration(test_states: np.ndarray) -> np.ndarray:
    duration = np.zeros(len(test_states))
    duration[0] = 1
    for t in range(1, len(test_states)):
        if test_states[t] == test_states[t - 1]:
            duration[t] = duration[t - 1] + 1
        else:
            duration[t] = 1
    return duration


# %% [markdown]
# **按 `setup.yaml` 指定的安排，沿完整序列递推一次。** 最初的 `HMM_BURNIN` 个交易日用于首次估计，这些日期没有特征值。此后，每隔 `HMM_REFIT_EVERY` 个交易日，用截至当时的全部数据重新估计马尔可夫链。每次估计为本次与下次估计之间的交易日生成特征值。描述某个交易日的马尔可夫链，估计时绝不会使用该交易日的数据。
#
# 每次都对整个序列前缀运行滤波，不在区段边界重新开始。滤波概率逐步汇总了截至当时的全部观测。如果重新开始，区段首个交易日的汇总就会失去此前的历史信息。使用当前参数从序列起点运行，只保留本区段的行，得到的就是读者在当时用按计划更新的马尔可夫链可以算出的值。
#
# `freeze_after` 是留出集前最后一个交易日的索引。过了这个位置，递推就停止重新估计，继续应用最后一次估计的结果。因此，留出集中的交易日有特征值，却不参与任何参数的估计。C.1 节的 ARIMA 递推也区分这两件事。两个模型都通过共用的递推程序实现，无须在各节再递推一次。
#
# **这取代了每期拟合一次的做法。** 原来的做法是先用某期的整个训练窗口估计马尔可夫链，再从同一窗口的*起点*向前滤波。因此，八年训练窗口中最早的行使用了根据其后八年数据估计的参数，而每一行评估数据使用的参数都只根据该行之前的数据估计。A 节解释了为什么这没有触发异常。


# %%
def hmm_fit(train: np.ndarray) -> tuple[GaussianHMM, np.ndarray]:
    # 中文说明
    # 在一个窗口上估计马尔可夫链，并按拟合所得的平均持有收益对状态排序。
    #
    # `order` 按升序排列，因此 `order[1]` 是持有收益较高的状态，
    # `hmm_carry_regime_prob` 正是以这个状态命名的。EM 按收敛时的顺序返回状态。
    # 如果没有这条排序规则，同一种拟合状态在一次估计中可能是状态 0，
    # 下次却是状态 1，于是这一列在不同时段就会具有不同的含义。
    """Estimate the chain on one window, and order its states by fitted mean carry.

    `order` is ascending, so `order[1]` is the higher-carry state - the one
    `hmm_carry_regime_prob` is named for. EM returns the states in whatever order it
    converged to, so without this rule the same fitted state comes back as state 0 for one
    estimate and state 1 for the next, and the column would mean different things along
    its own length.
    """
    # 使用单线程，使两次运行得到相同的参数，原因见上文。
    with threadpool_limits(limits=1):
        model = fit_hmm_kmeans_init(train, n_states=HMM_N_STATES, random_state=SEED)
    return model, sort_states_by_mean(model)


def hmm_apply(fitted: tuple[GaussianHMM, np.ndarray], prefix: np.ndarray) -> np.ndarray:
    # 中文说明
    # 通过前向递推，求出序列前缀中每一行的 P(较高持有收益状态)。
    """P(higher-carry state) at every row of a prefix, by forward recursion."""
    model, order = fitted
    with threadpool_limits(limits=1):
        return filtered_state_probs(model, prefix)[:, order[1]].reshape(-1, 1)


# %% [markdown]
# 随机种子固定，各数据块不再单独抽取种子。采用 `SEED + fold_idx`，每个时期用一个种子，
# 会使各次拟合成为独立抽样。这里没有可供索引的时期，若让种子随数据块索引变化，
# 相邻两次估计就可能因为数据以外的原因而出现差异。

# %%
hmm_series = portfolio_carry_full.sort("timestamp")
hmm_dates = hmm_series["timestamp"].to_list()
hmm_obs = hmm_series["portfolio_carry"].to_numpy().reshape(-1, 1)
HMM_FROZEN_AFTER = sum(d < HOLDOUT_START for d in hmm_dates)
# 显示文字：从 `{hmm_dates[0]}` 到 `{hmm_dates[-1]}`，这条马尔可夫链在 `{len(hmm_dates):,}` 个交易日中每天读取一个观测值。参数在留出集开始前的最后一个交易日 `{hmm_dates[HMM_FROZEN_AFTER - 1]}` 之后冻结。
print(
    f"The chain reads one observation on each of {len(hmm_dates):,} sessions, "
    f"{hmm_dates[0]} to {hmm_dates[-1]}; parameters frozen after "
    f"{hmm_dates[HMM_FROZEN_AFTER - 1]}, the last before the holdout."
)

# %%
hmm_estimates = []


def _hmm_recording_fit(train: np.ndarray) -> tuple[GaussianHMM, np.ndarray]:
    # 中文说明
    # 用一个数据块估计参数，并记录结果，供 D 节使用。
    """Estimate one block and record what came out of it, for section D."""
    model, order = hmm_fit(train)
    low, high = int(order[0]), int(order[1])
    transmat = model.transmat_[np.ix_(order, order)]
    hmm_estimates.append(
        {
            "fit_end": int(len(train)),
            "fit_through": hmm_dates[len(train) - 1],
            "mean_carry_low": float(model.means_[low][0]),
            "mean_carry_high": float(model.means_[high][0]),
            "persist_low": float(transmat[0, 0]),
            "persist_high": float(transmat[1, 1]),
            "n_train": int(len(train)),
        }
    )
    return model, order


hmm_probs = walk_forward_feature(
    hmm_obs,
    timestamps=hmm_series["timestamp"],
    burnin=HMM_BURNIN,
    refit_every=HMM_REFIT_EVERY,
    fit=_hmm_recording_fit,
    apply=hmm_apply,
    n_features=1,
    freeze_after=HMM_FROZEN_AFTER,
)
# 显示文字：市场状态马尔可夫链共估计了 `{len(hmm_estimates)}` 次。
print(f"Regime chain estimated {len(hmm_estimates)} times.")

# %% [markdown]
# `hmm_regime_duration` 表示概率较高的状态已连续维持了多少个交易日。
# 这里在逐步前推结束后，根据输出的概率列计数。这只涉及对该列的运算，无须估计参数。
# 沿整条输出序列计数，跨越一次重新拟合而持续不变的状态就算作一段，不会拆成两段。
# 预热期内尚无状态可判定，因此从首次有状态值的交易日开始计数。

# %%
_valued = ~np.isnan(hmm_probs[:, 0])
hmm_pl = (
    pl.DataFrame(
        {
            "timestamp": [d for d, keep in zip(hmm_dates, _valued, strict=True) if keep],
            "hmm_carry_regime_prob": hmm_probs[_valued, 0],
        }
    )
    .with_columns(
        pl.Series(
            "hmm_regime_duration",
            _regime_duration((hmm_probs[_valued, 0] >= 0.5).astype(int)),
        )
    )
    .sort("timestamp")
)
# 显示文字：市场状态特征覆盖 `{len(hmm_pl):,}` 个交易日，从 `{hmm_pl['timestamp'].min()}` 到 `{hmm_pl['timestamp'].max()}`
print(
    f"\nRegime features on {len(hmm_pl):,} sessions, {hmm_pl['timestamp'].min()} to "
    f"{hmm_pl['timestamp'].max()}"
)

# %% [markdown]
# **检验三项论断。** C.3 节提出了三项论断，下面的单元格用代码逐项检验，只要有一项不成立，笔记本就会停止运行。
#
# 第一，每个输出值所用的参数都来自一个估计块，该块最迟在输出位置处结束。`refit_boundaries` 返回的 `(fit_end, emit_end)` 数对与逐步前推时使用的完全相同，因此检查的是估计时间表，而非数值本身。这条断言检验的是参数估计环节，而非递推环节。
#
# 第二，没有一次估计读取留出集内的交易日。每次估计的记录都包含其所用数据的最后日期，这些日期必须全部早于留出集起点。
#
# 第三项论断如果不检验，就无法从结果中看出来，因为把前向计算的概率和利用整条序列算出的概率放在列中，两者看起来同样合理。`predict_proba` 以整条序列为条件，因此后续观测到来时，它对先前某个交易日给出的结果会改变，而前向递推的结果不会改变。仅凭输出数值本身，无法判断用的是哪种方法。
#
# **看似直观的检验在这里并不奏效，有必要说明为什么不能直接采用它。** 删除序列尾部再重新前推，几乎检验不出什么。`walk_forward_feature` 向每个数据块传入序列前缀 `X[:emit_end]`，只保留 `values[fit_end:emit_end]`，而块边界完全由预热期和重新拟合的间隔决定。因此，凡是窗口在截断点之前结束的数据块，两次运行收到的前缀都逐字节相同，无论 `apply` 做什么，结果都必然一致。只有截断点所在的数据块能提供检验证据。如果这段数据恰好使两种结果吻合，即使前推过程读取了全部未来数据，也能通过检验。在这条序列上用 `predict_proba` 替换前向递推后实测，块中部截断时的差异仅为 4.3e-12，对整条序列做截断检验时的差异仅为 5.9e-13。两种情况都会通过检验。
#
# **因此，这里反过来检验。** 第二次运行前推过程时，用平滑概率替代前向概率，并要求两次输出的列**有明显差异**。这样才能验证列中装的是哪种结果。如果两种结果在这条序列上无法区分，就无从证明文件里保存的是哪一种，下面的断言会指出这一点，而不会让检验悄然通过。如果有人在 `hmm_apply` 中用 `predict_proba` 替换 `filtered_state_probs`，两列之差就会降到零，笔记本也会在这个单元格停止运行。恰恰是这一替换逃过了截断检验。
#
# 第二次前推约需两秒，它验证的正是本节讨论的性质。
#
# 这里也明确报告预热期的影响。最早一期从面板的第一个交易日开始训练，因此预热期占用的是该期的训练窗口。单元格会报告占用了多少个交易日，并确认预热期没有延伸到任何评估窗口。

# %%
_covered = np.zeros(len(hmm_dates), dtype=bool)
for fit_end, emit_end in refit_boundaries(len(hmm_dates), HMM_BURNIN, HMM_REFIT_EVERY):
    _covered[fit_end:emit_end] = True
assert not (_valued & ~_covered).any(), (
    "a regime probability was emitted at an index no estimation block speaks for"
)
assert not _valued[:HMM_BURNIN].any(), (
    "a regime probability was emitted inside the burn-in, before any estimate existed"
)
assert all(e["fit_through"] < HOLDOUT_START for e in hmm_estimates), (
    "an estimate read a holdout session, so `freeze_after` did not bind"
)
assert hmm_pl["timestamp"].max() >= HOLDOUT_START, (
    "the walk emitted nothing inside the holdout, which is the vintage a holdout evaluation reads"
)

_oldest_split = min(splits, key=lambda item: _as_date(item["train_start"]))
_first_regime = hmm_pl["timestamp"].min()
_train_sessions = sum(
    _as_date(_oldest_split["train_start"]) <= d <= _as_date(_oldest_split["train_end"])
    for d in hmm_dates
)
_burnt = sum(_as_date(_oldest_split["train_start"]) <= d < _first_regime for d in hmm_dates)
_earliest_eval = min(_as_date(item["val_start"]) for item in splits)
assert _first_regime < _earliest_eval, (
    "the burn-in reaches into an evaluation window, so section F would screen sessions "
    "this feature never valued"
)
# 显示文字：每个市场状态概率的输出位置都在相应估计块的末端或其后。共 `{len(hmm_estimates)}` 次估计，最后一次使用的数据截至 `{hmm_estimates[-1]['fit_through']}`，早于留出集起始日 `{HOLDOUT_START}`。
print(
    f"Every regime probability sits at or after the end of the block that estimated it, "
    f"and the last of the {len(hmm_estimates)} estimates reads through "
    f"{hmm_estimates[-1]['fit_through']}, before the holdout opens {HOLDOUT_START}."
)
# 显示文字：预热期：首个数值的日期为 `{_first_regime}`，因此最早一期 `{_oldest_split['fold']}` 的训练窗口因预热损失了 `{_burnt}` 个交易日，窗口共有 `{_train_sessions:,}` 个交易日（损失占比为 `{_burnt / max(_train_sessions, 1):.0%}`）。所有评估窗口均未损失交易日，其中最早的窗口始于 `{_earliest_eval}`。
print(
    f"Burn-in: the first value is dated {_first_regime}, so the oldest period "
    f"{_oldest_split['fold']} loses {_burnt} of the {_train_sessions:,} sessions in its "
    f"training window ({_burnt / max(_train_sessions, 1):.0%}) and none in any evaluation "
    f"window, the earliest of which opens {_earliest_eval}."
)


# %%
def _smoothed_apply(fitted: tuple[GaussianHMM, np.ndarray], prefix: np.ndarray) -> np.ndarray:
    # 中文说明
    # 库函数根据整条序列计算的结果，仅用于比较，不写入文件。
    """The library's whole-series answer, for comparison only. Never written to the file."""
    model, order = fitted
    with threadpool_limits(limits=1):
        return model.predict_proba(prefix)[:, order[1]].reshape(-1, 1)


hmm_smoothed = walk_forward_feature(
    hmm_obs,
    timestamps=hmm_series["timestamp"],
    burnin=HMM_BURNIN,
    refit_every=HMM_REFIT_EVERY,
    fit=hmm_fit,
    apply=_smoothed_apply,
    n_features=1,
    freeze_after=HMM_FROZEN_AFTER,
)
_both = _valued & ~np.isnan(hmm_smoothed[:, 0])
_gap = np.abs(hmm_probs[_both, 0] - hmm_smoothed[_both, 0])
# 取概率取值范围的十分之一。这个阈值远高于仍可将两种结果视为同一列的差异水平，
# 也远低于这条序列实际呈现的差异 0.74，因此它规定的是证据必须达到的下限，
# 并非根据实测值拟定的阈值。
MIN_FORWARD_SMOOTHED_SEPARATION = 0.1
assert _gap.max() > MIN_FORWARD_SMOOTHED_SEPARATION, (
    f"the forward and smoothed answers differ by at most {_gap.max():.2e} on this series, so "
    "nothing here can establish which of them the emitted column is - either the recursion "
    "was replaced by the library's whole-series call, or this series no longer separates the "
    "two and the column's causality needs evidence this notebook cannot supply"
)
# 显示文字：输出列是前向递推的结果，这一点在该序列上可以验证：整条序列算出的结果与它最大相差 `{_gap.max():.4f}`（平均相差 `{_gap.mean():.5f}`），在有输出的 `{int(_both.sum()):,}` 个交易日中，有 `{int((_gap > 0.001).sum()):,}` 个交易日存在差异。
print(
    f"The emitted column is the forward answer, and on this series that is a checkable "
    f"claim: the whole-series answer differs from it by up to {_gap.max():.4f} "
    f"(mean {_gap.mean():.5f}), on {int((_gap > 1e-3).sum()):,} of {int(_both.sum()):,} "
    f"emitted sessions."
)

# %% [markdown]
# **这两种状态各代表什么。** 它们对应整个投资组合的期限结构呈现的两种形态。在持有收益较高的状态下，近月合约的结算价高于次月合约，即期货贴水，多头头寸向后展期可赚取价差。在持有收益较低的状态下，次月合约更贵，即期货升水，同样的展期操作需要支付价差。`hmm_regime_duration` 记录当前状态已持续多久，下游的头寸规模规则读取它，正是为了获取这一信息。

# %% [markdown]
# <a id="what-the-model-actually-inferred-on-evaluation-sessions"></a>
#
# #### 模型在评估窗口的交易日中实际推断出了什么
#
# 市场状态特征只有在所报告的状态持续足够久、可以据此作出判断时，才对下游有用。每隔几个交易日就翻转的状态，只是冠以市场状态之名的噪声。
#
# 下表逐期列出评估窗口内状态切换的次数，以及同一状态持续时长的最短值、中位数和最长值。`pct_in_long_runs` 列给出落在长时段内的交易日占比，这些时段至少持续 `HELD_RUN_SESSIONS` 个交易日，即一个交易月。同时列出最短和最长时长，是因为平均值不足以概括这个分布。即使一个窗口内几乎所有交易日都集中在两三个长时段中，也仍会出现少数仅持续一两个交易日的短暂翻转，而对各段时长取平均会掩盖它们。

# %%
if len(hmm_pl) > 0:
    # 状态连续维持的交易日数达到或超过这一数值，就视为持续时间足以作为判断依据：
    # 一个交易月。
    HELD_RUN_SESSIONS = 21

    def _run_lengths(states: np.ndarray) -> list[int]:
        if len(states) == 0:
            return []
        edges = np.flatnonzero(np.diff(states) != 0) + 1
        return np.diff([0, *edges.tolist(), len(states)]).tolist()

    run_rows = []
    for sp in splits:
        window = hmm_pl.filter(
            (pl.col("timestamp") >= _as_date(sp["val_start"]))
            & (pl.col("timestamp") <= _as_date(sp["val_end"]))
        ).sort("timestamp")
        states = (window["hmm_carry_regime_prob"] > 0.5).cast(int).to_numpy()
        runs = _run_lengths(states)
        held = sum(r for r in runs if r >= HELD_RUN_SESSIONS)
        run_rows.append(
            {
                "period": sp["fold"],
                "sessions": len(states),
                "state_changes": max(len(runs) - 1, 0),
                "shortest_run": min(runs) if runs else 0,
                "median_run": float(np.median(runs)) if runs else 0.0,
                "longest_run": max(runs) if runs else 0,
                "pct_in_long_runs": round(100 * held / max(len(states), 1), 1),
            }
        )
    run_length_table = pl.DataFrame(run_rows)
else:
    run_length_table = pl.DataFrame()

# %%
run_length_table

# %% [markdown]
# 图中展示一期的评估窗口。上图是模型读取的观测值，下图是前向递推处理完该观测值后，模型给出的高持有收益状态概率。这里只画评估窗口，因为一期的训练跨度要长一个数量级。若画出完整时期，上表所列长度的各段会挤得像一道栅栏。

# %%
if len(hmm_pl) > 0:
    # 最近一期的评估窗口由其自身的起止日期确定，无须取自
    # from a fold column the frame no longer has.
    viz_split = max(splits, key=lambda item: _as_date(item["val_start"]))
    hmm_viz = hmm_pl.filter(
        (pl.col("timestamp") >= _as_date(viz_split["val_start"]))
        & (pl.col("timestamp") <= _as_date(viz_split["val_end"]))
    ).sort("timestamp")
    port_viz = portfolio_carry.join(
        hmm_viz.select(["timestamp", "hmm_carry_regime_prob"]), on="timestamp", how="inner"
    ).sort("timestamp")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[
            "Carry averaged across the book, the one number the model reads",
            "Probability of the higher-carry state, run forward",
        ],
        vertical_spacing=0.1,
    )

    fig.add_trace(
        go.Scatter(
            x=port_viz["timestamp"].to_list(),
            y=port_viz["portfolio_carry"].to_list(),
            name="Average carry",
            line=dict(width=1, color=COLORS["slate"]),
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=port_viz["timestamp"].to_list(),
            y=port_viz["hmm_carry_regime_prob"].to_list(),
            name="P(higher-carry state)",
            line=dict(width=1, color=COLORS["copper"]),
            fill="tozeroy",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)

    fig.update_annotations(font_size=13)
    fig.update_layout(
        height=520,
        margin={"t": 130},
        title_text=(
            "The carry state holds in blocks, rather than changing session by session"
            "<br><sup>The most recent period's evaluation window. The run lengths, "
            "the short ones included, are in the table above.</sup>"
        ),
    )
    # 显示文字：平均持有收益（年化对数收益率）
    fig.update_yaxes(title_text="Average carry (annualized log)", row=1, col=1)
    # 显示文字：P(高持有收益状态)
    fig.update_yaxes(title_text="P(higher-carry state)", row=2, col=1)
    fig.update_xaxes(title_text="Session", row=2, col=1)
    # 显示文字：上下两幅图覆盖最近一期评估窗口，约含一年的交易日。上图的折线表示整个投资组合的平均持有收益，它在零值上下波动，窗口内大部分时间低于零。下图显示高持有收益状态的滤波概率，曲线下方用阴影填充，0.5 处的虚线作为参照。该概率很少在中间区域缓慢移动，而是连续数周保持在接近 0 或接近 1 的位置，并在两者之间迅速切换。因此，图中的状态呈连续区段，而非逐日来回波动。
    show_plotly_with_alt(
        fig,
        "Two stacked panels over the most recent evaluation window, about one year of sessions. "
        "The upper panel is a line of carry averaged across the book, wandering either side of "
        "zero and spending most of the window below it. The lower panel is the filtered "
        "probability of the higher-carry state, shaded under the line, against a dashed rule at "
        "0.5. That probability does not drift across the middle: it sits pinned near 0 or near "
        "1 for stretches of weeks and switches between them quickly, so the state reads as "
        "blocks rather than as a session-by-session wobble.",
    )

# %% [markdown]
# <a id="d-do-the-estimates-move-as-the-schedule-rolls"></a>
#
# ## D. 随着估计窗口向前推进，估计值会变化吗？
#
# 估计窗口每次扩展一个季度，因此相邻两次估计所用的数据几乎完全重合，参数按理应当缓慢变化。两个极端都可能暴露问题。如果每次估计的参数完全相同，说明重新估计没有带来任何收益，拟合一次就已足够。如果参数大幅摆动，说明由这些参数构建的特征在序列的不同位置含义不同，这提醒我们留意的是特征本身，而非模型。
#
# **这里只有隐马尔可夫模型的参数可供绘图。** 傅里叶变换不估计任何参数，因此同一观测无论用在哪里，变换值都相同。ARIMA 确实估计权重，但对每个品种，它每隔 `ARIMA_REFIT_FREQ` 个交易日就重新选择阶数和权重，因此没有一个统一的参数向量可沿公共坐标轴绘制。对于 ARIMA，同一个问题可以从逐步前推过程本身以及 C.1 节末尾的时间表得到回答。
#
# 左图显示两种状态各自的平均持有收益，单位与这两种状态据以命名的持有收益序列相同。右图把各状态在下一个交易日维持不变的概率换算成隐含的持续时长 $1/(1-p_{\text{stay}})$。`hmm_regime_duration` 依赖的也是这个概率。直接画概率时，各值都挤在坐标轴顶端，看不出变化。以交易日数绘制，就能看清持续时长实际变化了多少。表中同时列出两者：`persist_low` 和 `persist_high` 是概率，`run_low` 和 `run_high` 是相应的隐含持续时长。
#
# 横轴标记每次估计所用的最后一个交易日，而非时期编号。轴上的点数远多于时期数，相邻点的间距就是重新拟合的间隔。

# %%
if hmm_estimates:
    hmm_param_df = pl.DataFrame(hmm_estimates).sort("fit_end")
    # 显示文字：`{len(hmm_param_df)}` 次重新拟合得到的参数，各状态按平均持有收益排序：
    print(
        f"\nEstimated parameters over {len(hmm_param_df)} refits, states ordered by average carry:"
    )
    hmm_param_display = (
        hmm_param_df.with_columns(
            (1.0 / (1.0 - pl.col("persist_low"))).round(1).alias("run_low"),
            (1.0 / (1.0 - pl.col("persist_high"))).round(1).alias("run_high"),
        )
        .with_columns(
            pl.col("mean_carry_low", "mean_carry_high").round(4),
            pl.col("persist_low", "persist_high").round(4),
        )
        .rename({"fit_through": "last_session_estimated_on"})
        .select(
            "last_session_estimated_on",
            "mean_carry_low",
            "mean_carry_high",
            "persist_low",
            "persist_high",
            "run_low",
            "run_high",
            "n_train",
        )
    )
else:
    hmm_param_df = pl.DataFrame(
        schema={
            "fit_end": pl.Int64,
            "fit_through": pl.Date,
            "mean_carry_low": pl.Float64,
            "mean_carry_high": pl.Float64,
            "persist_low": pl.Float64,
            "persist_high": pl.Float64,
            "n_train": pl.Int64,
        }
    )
    hmm_param_display = hmm_param_df
    # 显示文字：未估计出参数，省略下方的参数图
    print("Nothing was estimated; the parameter panel below is omitted")

# %% [markdown]
# 表格较长，因此仅展示最初五次和最后五次重新拟合的结果。从首尾可以看出是否发生漂移，下图则绘出了每个数据点。

# %%
hmm_param_display.head(5)

# %%
hmm_param_display.tail(5)

# %%
if len(hmm_param_df) > 0:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Average carry in each state", "Sessions each state lasts"],
        horizontal_spacing=0.12,
    )
    for column, name, color in (
        ("mean_carry_high", "Higher-carry state", COLORS["copper"]),
        ("mean_carry_low", "Lower-carry state", COLORS["blue"]),
    ):
        fig.add_trace(
            go.Scatter(
                x=hmm_param_df["fit_through"].to_list(),
                y=hmm_param_df[column].to_list(),
                mode="lines",
                name=name,
                line={"color": color},
                legendgroup=name,
            ),
            row=1,
            col=1,
        )
    for column, name, color in (
        ("persist_high", "Higher-carry, expected run", COLORS["copper"]),
        ("persist_low", "Lower-carry, expected run", COLORS["blue"]),
    ):
        fig.add_trace(
            go.Scatter(
                x=hmm_param_df["fit_through"].to_list(),
                y=(1.0 / (1.0 - hmm_param_df[column])).to_list(),
                mode="lines",
                name=name,
                line={"color": color, "dash": "dot"},
                legendgroup=name,
            ),
            row=1,
            col=2,
        )
    fig.add_hline(y=0.0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)
    fig.update_annotations(font_size=13)
    # 显示文字：平均持有收益（年化对数收益率）
    fig.update_yaxes(title_text="Average carry (annualized log)", row=1, col=1)
    # 显示文字：预期持续时长（交易日）
    fig.update_yaxes(title_text="Expected run length (sessions)", rangemode="tozero", row=1, col=2)
    # 显示文字：估计所用的最后一个交易日
    fig.update_xaxes(title_text="Last session behind the estimate", row=1, col=1)
    fig.update_xaxes(title_text="Last session behind the estimate", row=1, col=2)
    fig.update_layout(
        title=(
            "The two carry states stay apart as the schedule rolls"
            "<br><sup>One point per refit, states ordered by average carry."
            "<br>The right panel reads each staying probability as the run length it "
            "implies, 1/(1 - p).</sup>"
        ),
        height=440,
        margin={"t": 150},
    )
    # 显示文字：两幅并排的折线图均以每次估计所用的最后一个交易日为横轴，从预热期结束一直到留出集开始，每个点对应一次季度重新拟合。左图显示各状态下的平均持有收益。高持有收益状态的均值在大部分时间高于零，在 2021 年和 2022 年前后略低于零。低持有收益状态的均值始终远低于零，两条线从未交叉。右图用两条点线分别表示两种状态的预期持续时长，均按各自维持原状态的概率，以 1/(1 - p) 换算。两条线走势相近，在约 50 至 155 个交易日之间变化，2020 年以前的值比之后高。因此，两种状态的差别体现在持有收益上，而非持续时长上。
    show_plotly_with_alt(
        fig,
        "Two side-by-side line panels against the last session behind each estimate, running "
        "from the end of the burn-in to the start of the holdout, one point per quarterly "
        "refit. The left panel plots average carry in each state: the higher-carry state "
        "sits above zero for most of the span and dips just below it around 2021 and 2022, "
        "the lower-carry state stays well below zero throughout, and the two lines never "
        "cross. The right panel plots one dotted line per state, each the run length that "
        "state's own staying probability implies as 1/(1 - p). The two lines track each "
        "other between about 50 and 155 sessions, higher before 2020 than after it, so the "
        "states differ in the carry they carry rather than in how long they last.",
    )

# %% [markdown] tags=["results"]
# **重新估计带来了什么。** 随着时间表向前推进，两种状态的均值从未交叉，因此该特征在整条序列中的含义始终一致。维持原状态的概率始终在约 0.98 至 0.99 之间，表中换算出的预期持续时长大约为两至七个月，2020 年之后比之前短。在十三年的扩展窗口估计中，状态均值始终保持同样的高低顺序，这说明重新估计是一项成本很低的保障，并非特征变化的来源。不过，这一结论只适用于该品种范围内的这个信号，不能据此在其他品种范围内省略重新估计。具体数值见上面两段表格摘录。这里不再引用，以免下次运行得出不同数值时，这段文字仍在描述上一次的结果。

# %% [markdown]
# ---
#
# <a id="e-combining-the-three-and-writing-the-file"></a>
#
# ## E. 合并三类特征并写入文件
#
# 三个模型各自按相应的粒度输出数值。对于 ARIMA，每个品种在每个交易日有一个值。频谱特征同样是每个品种在每个交易日各有一个值。市场状态特征每个交易日只有一个值，由所有品种共享，因为模型读取的是整个投资组合的数据。
#
# 把这三类特征放到同一个网格上。网格包含价格文件中交易日、品种与合约成交量排名的所有组合，直到留出集涵盖的最后一个交易日。随后用左连接把各类特征的已有值加到相应位置，没有值的单元格留空。这样既不会凭空造出数值，也不会因为缺少某个特征而丢弃任何一行。
#
# 网格只写入一次，以 `(timestamp, product, position)` 为键。如果每个时期都复制一份网格，并把时期编号纳入键，在某一期训练的模型就会拿到用该期训练窗口内的交易日估计出的特征。这里，每个拟合值所用的信息都由它自己的估计块限定，此后无论哪个时期选中这一行，拿到的都是同一个值。
#
# **必须明确指定时间上界；如果按时期构建网格，就不需要额外指定。** 每个时期本身就限定了自己的行，因此无论价格文件包含多少数据，按时期生成的文件最晚只会到最后一期的评估窗口。这里的前推过程却遍历每个实体的全部历史，如果不设上界，网格就会一直延伸到价格文件末尾。对于 `holdout_end` 之后的交易日，本案例没有任何阶段会对其进行评估，其特征值却仍会来自留出集开始前已冻结的估计。在这个面板上，两个截止日期恰好相同，过滤操作没有删去任何行。正因如此，才要用过滤和断言来落实上界：如果只用一句话说明，一旦价格文件更新到留出集之后，输出文件就会悄然扩大覆盖范围。

# %%
base = (
    df.select(["timestamp", "product", "position"])
    .unique()
    .filter(pl.col("timestamp") <= _date_lit(HOLDOUT_END))
)

if len(arima_pl) > 0:
    base = base.join(arima_pl, on=["product", "timestamp"], how="left")
    # 显示文字：已连接的 ARIMA 特征：`{[c for c in arima_pl.columns if c not in ('product', 'timestamp')]}`
    print(
        f"ARIMA features joined: "
        f"{[c for c in arima_pl.columns if c not in ('product', 'timestamp')]}"
    )
else:
    base = base.with_columns(
        pl.lit(None).cast(pl.Float64).alias("arima_carry_forecast"),
        pl.lit(None).cast(pl.Float64).alias("arima_carry_residual"),
    )

# %%
if len(fft_pl) > 0:
    base = base.join(fft_pl, on=["product", "timestamp"], how="left")
    # 显示文字：已连接的 FFT 特征：`{[c for c in fft_pl.columns if c not in ('product', 'timestamp')]}`
    print(
        f"FFT features joined: {[c for c in fft_pl.columns if c not in ('product', 'timestamp')]}"
    )
else:
    for col in [
        "fft_spectral_energy",
        "fft_dominant_period",
        "fft_spectral_entropy",
        "fft_energy_63d",
        "fft_energy_126d",
    ]:
        base = base.with_columns(pl.lit(None).cast(pl.Float64).alias(col))

# %%
# 每个交易日只有一个市场状态值，因此该值在当天的各个品种上重复出现。
if len(hmm_pl) > 0:
    base = base.join(hmm_pl, on="timestamp", how="left")
    # 显示文字：已连接的 HMM 特征：`{[c for c in hmm_pl.columns if c != 'timestamp']}`
    print(f"HMM features joined: {[c for c in hmm_pl.columns if c != 'timestamp']}")
else:
    base = base.with_columns(
        pl.lit(None).cast(pl.Float64).alias("hmm_carry_regime_prob"),
        pl.lit(None).cast(pl.Float64).alias("hmm_regime_duration"),
    )

temporal_features = base.sort(["product", "position", "timestamp"])

# %%
temporal_cols = [
    c for c in temporal_features.columns if c not in ("timestamp", "product", "position")
]
# 显示文字：`{len(temporal_features):,}` 行，`{len(temporal_cols)}` 个特征
print(f"\n{len(temporal_features):,} rows, {len(temporal_cols)} features")
# 显示文字：特征：`{temporal_cols}`
print(f"Features: {temporal_cols}")

# %% [markdown]
# 下面统计各个特征实际填充了多大比例的网格。分母是整个网格，它包括价格日历中的每个交易日，远大于任何单个模型能覆盖的范围。这些比例不用于给质量打分，而用于检查各类特征是否只出现在应有的位置。
#
# ARIMA 的填充比例在三者中最低，其原因有两个，都源于设计本身。第一，每个品种的历史开头都有预热期，这段时间无法预测。第二，部分品种因留出集开始前的历史过短而被排除。**这张表低估了下游模型实际能获得的特征覆盖率**，因为作为分母的网格大部分位于所有评估窗口之外。要了解实际覆盖率，应看 C.1 节输出的计数，其分母是各窗口内有报价的品种与交易日组合数。
#
# 频谱特征在全部历史上计算，因此几乎填满网格。市场状态特征则从预热期结束起覆盖每个交易日，当天各品种共享同一个值。

# %%
# 显示文字：各特征在网格中的填充比例：
print("\nShare of the grid each feature fills:")
for col in temporal_cols:
    non_null = temporal_features.select(pl.col(col).is_not_null().sum()).item()
    pct = non_null / len(temporal_features) * 100
    print(f"  {col}: {pct:.1f}%")

# %% [markdown]
# <a id="what-is-written-and-what-the-checks-before-the-write-are-for"></a>
#
# ### 写入什么，以及为什么要在写入前检查
#
# `features/financial.parquet` 和 `features/model_based.parquet` 是两个独立文件，生成其中任何一个都无须读取另一个。从第 11 章起，各模型笔记本同时读取这两个文件，并按 `(timestamp, product, position)` 连接。
#
# 写入文件前，用断言检查三项性质。首先，键唯一，避免下游连接悄然成倍增加行数。其次，没有时期列，因为每个值都由其自己的估计块限定，时期编号没有需要记录的信息。最后，在日期落入留出集的行中，有值的列恰好是允许有值的那些列。
#
# 最后一项值得仔细看。ARIMA 和隐马尔可夫模型都需要估计参数，而它们在留出集日期对应的单元格里必须**有值**，因为下游的留出集评估会读取这些值。两个模型采用相同的方法：冻结边界前最后一次估计的参数，并在整个留出窗口沿用。设置这项检查就是为了发现留出集为空的问题。如果断言写成“所有拟合特征列在留出集日期都没有值”，那么即使一次运行在留出集内什么也没输出，也会完全满足断言。
#
# 反过来，过去和现在都无法从数据框检验参数估计是否用到了留出集，因为权重并未保存在其中。估计所能使用的数据由调用方式、`freeze_after` 以及对 `_arima_walk` 输入施加的留出集截断共同限定。后两项在 C.1 和 C.3 节的相应使用位置都有断言检查。
#
# 频谱特征不估计参数，所用窗口只回看历史，因此它们在留出集日期的单元格中也有值，而且这些值不可能含有未来信息。

# %%
key = ["timestamp", "product", "position"]
# 自动推导特征列，无须逐一列举。这样，上面新增的特征也一定会纳入检查，确保每个声明的列都有值。
FEATURE_COLUMNS = [c for c in temporal_features.columns if c not in key]
duplicate_keys = temporal_features.select(pl.struct(key).is_duplicated().sum()).item()
assert duplicate_keys == 0, f"{duplicate_keys} duplicate rows on {key}"
assert temporal_features["timestamp"].max() <= HOLDOUT_END, (
    f"the artifact reaches {temporal_features['timestamp'].max()}, past the holdout end "
    f"{HOLDOUT_END}: no stage evaluates a session beyond it, and the value there would come "
    "from an estimate frozen before the holdout opened"
)
assert "fold" not in temporal_features.columns, (
    "the frame carries a fold column: a value here is bounded by the estimation schedule "
    "and not by a walk-forward period, so there is nothing for a period id to record"
)

FITTED_COLUMNS = [
    "arima_carry_forecast",
    "arima_carry_residual",
    "hmm_carry_regime_prob",
    "hmm_regime_duration",
]
FFT_COLUMNS = [c for c in temporal_cols if c.startswith("fft_")]
assert sorted(FITTED_COLUMNS + FFT_COLUMNS) == sorted(temporal_cols), (
    "a feature column belongs to neither the estimated nor the spectral family; "
    "classify it before the check below can mean anything"
)

held_out = temporal_features.filter(pl.col("timestamp") >= HOLDOUT_START)
holdout_counts = pl.DataFrame(
    {
        "feature": temporal_cols,
        "family": ["estimated" if c in FITTED_COLUMNS else "spectral" for c in temporal_cols],
        "holdout_rows_with_a_value": [
            held_out.select(pl.col(c).is_not_null().sum()).item() for c in temporal_cols
        ],
    }
)
for col, n_holdout in zip(
    holdout_counts["feature"], holdout_counts["holdout_rows_with_a_value"], strict=True
):
    if col not in FITTED_COLUMNS:
        continue
    assert n_holdout > 0, (
        f"{col} comes from an estimate and has no value inside the holdout, so a holdout "
        "retrain would fit this column on nulls - which is the whole reason the frozen "
        "estimate is carried across"
    )

# 显示文字：在全部 `{len(temporal_features):,}` 行中，键 `{key}` 唯一，且没有交叉验证折编号列
print(
    f"The key {key} is unique across all {len(temporal_features):,} rows, and there is no fold column"
)
# 显示文字：日期不早于留出集起始日的行数：`{len(held_out):,}`，总行数：`{len(temporal_features):,}`
print(f"Rows dated on or after the holdout opens: {len(held_out):,} of {len(temporal_features):,}")
holdout_counts

# %% [markdown]
# <a id="the-file-and-the-fingerprint-written-beside-it"></a>
#
# ### 特征文件及随附的指纹
#
# 写入特征文件时，还会生成一个小型配套文件，记录四项内容：特征值的**内容指纹**、行数、构成键的列，以及构建这些特征所用价格数据的指纹。
#
# 有了指纹，这份记录才能发挥实际作用。如果登记表只记录模型训练所用特征的*名称*，那么当两次训练使用同名但数值不同的特征时，就无法区分它们，而修改特征计算代码后恰好就会出现这种情况。即使行数和列名一致，只要两次运行的数值不同，其指纹就不同，所以下游训练可以记录自己读取的是哪个版本的特征。
#
# 上游输入的指纹根据原始结算价计算，因为 C 节从这些价格重新计算持有收益。本笔记本不从案例的其他文件中读取任何特征值，记录也反映了这一点。
#
# 与指纹一同写入的还有估计时间表，读者需要据此理解每个输出值的含义。如果改为记录各折的窗口划分，就只能回答“第 3 期对应哪个窗口”，而这份文件并不涉及这个问题。

# %%
output_path = FEATURES_DIR / "model_based.parquet"
record = write_model_based(
    temporal_features,
    output_path,
    keys=key,
    feature_columns=FEATURE_COLUMNS,
    time_column="timestamp",
    fold_column=None,
    written_by=f"case_studies/{STRATEGY_ID}/04_model_based_features.py",
    inputs={
        "load_cme_futures": value_digest(
            df.select(["product", "position", "timestamp", "raw_close"])
        )
    },
    metadata={
        "estimation_schedule": [
            {
                "model": "arima",
                "burnin": ARIMA_BURNIN,
                "refit_every": ARIMA_REFIT_FREQ,
                "order": list(ARIMA_ORDER),
                "per_entity": True,
                "frozen_from": str(HOLDOUT_START),
            },
            {
                "model": "hmm",
                "burnin": HMM_BURNIN,
                "refit_every": HMM_REFIT_EVERY,
                "per_entity": False,
                "observations": len(hmm_dates),
                "estimates": len(hmm_estimates),
                "first_value": str(hmm_pl["timestamp"].min()) if hmm_pl.height else None,
                "frozen_from": str(hmm_dates[HMM_FROZEN_AFTER - 1]),
            },
        ]
    },
)
print(
    f"Written to case_studies/{STRATEGY_ID}/features/model_based.parquet, "
    f"fingerprint {record['digest']}"
)

# %% [markdown]
# <a id="f-do-these-features-rank-products-the-returns-agree-with"></a>
#
# ## F. 按这些特征给品种排序，与随后的收益率排序一致吗？
#
# 这里仅针对评估窗口内的交易日问一个问题：按每个特征给品种排序，远期收益率是否印证这一排序？衡量指标是**信息系数**。在每个交易日，分别按特征值和随后实现的收益率给品种排序，再计算两个排名之间的相关系数。这样每个交易日得到一个数，对所有评估交易日的这些数取平均，就得到该特征的 IC。
#
# **这项检验不做任何特征选择。** 无论结果如何，上述每个特征都已写入文件。[`05_evaluation`](05_evaluation.ipynb) 才会结合本案例的其他全部信息，综合权衡有关特征的证据。
#
# 以下两条规则限定检验范围，确保这个数值确实衡量它所声称的量。
#
# **仅使用评估窗口内的交易日。** 每一期只提供日期落在本期评估窗口内的行，不使用训练窗口内的任何行。如果用估计模型时用过的交易日给特征评分，就等于拿它自己的答案给它评分。
#
# **边界取决于结果何时确定，而非决策何时作出。** 这是本笔记本中唯一读取远期收益率的地方，因此也只有在这里，留出集边界约束的是结果日期，而非参数估计。对于在 `t` 作出的决策，收益率跨越 `LABEL_HORIZON_SESSIONS` 个交易日，其结果要在 `t` 之后经过这么多个交易日才能确定。因此，最晚可评分的日期是 B 节输出的 `LAST_SCORABLE_DECISION_DATE`。

# %%
temporal_ic = {}
ic_table = pl.DataFrame()

# %% [markdown]
# 这里只保留检验允许使用的行。下方输出的计数表明，在各期窗口已经排除的行之外，按结果确定日期划定的边界又剔除了多少行，由此可以看出这条边界在本例中是否实际限制了样本。


# %%
def _build_temporal_eval_frame(features_df: pl.DataFrame):
    label_path = CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet"
    if not label_path.exists():
        return None, None
    label_df = pl.read_parquet(label_path)
    label_col = [c for c in label_df.columns if c not in ("timestamp", "product", "position")][0]

    # 只保留评估行，即各评估窗口的并集。这些窗口互不重叠，而且现在每个交易日只有一个值，不再每期各有一个，因此按日期过滤即可。过去必须分别从各期取出属于本期的行，以免多次拟合覆盖同一交易日时，每次都把该交易日计入。
    in_evaluation = pl.any_horizontal(
        [
            (pl.col("timestamp") >= _as_date(split["val_start"]))
            & (pl.col("timestamp") <= _as_date(split["val_end"]))
            for split in splits
        ]
    )
    validation = features_df.filter(in_evaluation)

    labelled = (
        validation.filter(pl.col("position") == 0)
        .join(
            label_df.filter(pl.col("position") == 0).select(["timestamp", "product", label_col]),
            on=["timestamp", "product"],
            how="inner",
        )
        .unique(subset=["timestamp", "product"], keep="first")
    )
    eval_df = labelled.filter(pl.col("timestamp") <= LAST_SCORABLE_DECISION_DATE).sort(
        ["timestamp", "product"]
    )
    # 显示文字：按结果确定日期划定的边界剔除了 `{len(labelled) - len(eval_df):,}` 行，带标签的评估行共有 `{len(labelled):,}` 行。
    print(
        f"The outcome boundary removes {len(labelled) - len(eval_df):,} of "
        f"{len(labelled):,} labelled evaluation rows."
    )
    return eval_df, label_col


# %% [markdown]
# 逐交易日的序列由 `cross_sectional_ic_series` 生成，该函数按日期顺序返回各行。下一次调用依赖这个顺序，原因如下。
#
# 相邻两天的决策所对应的收益窗口重叠。分别从今天和明天起算、覆盖 `LABEL_HORIZON_SESSIONS` 个交易日的两段收益，除一个交易日外，其余交易日都重合。因此，日度序列存在自相关，按观测相互独立的假设计算的常规标准误偏小。Newey-West 校正利用序列在若干滞后阶以内的自相关来调大标准误。
#
# **滞后阶数不单由重叠长度决定。** 重叠长度给出了下限：收益率覆盖 `LABEL_HORIZON_SESSIONS` 个交易日，就意味着相关性至少延续到比该期限少一个交易日的滞后阶。但收益期限以外的因素也可能使序列的自相关持续更久。因此，如果常用经验规则给出的滞后阶数更大，就采用该值；这条规则给出的阶数随交易日数增加而增大。实际使用的是两者中的较大值，下表逐个特征报告这一数值，无须读者根据收益期限猜测。
#
# 还有一点要留意：Newey-West 直接把行的排列顺序当作时间顺序，不会自行排序。按组汇总得到的序列沿用分组操作产生的顺序，这不是时间顺序，甚至不同次运行的结果顺序也不稳定。如果直接使用这种序列，就会沿打乱的时间线计算校正，得到的标准误反映的将是数据中并不存在的依赖关系。使用会按日期排序的函数生成序列，就能避免这个问题。


# %%
def _compute_temporal_ic_stats(eval_df, feature_cols, label_col):
    from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

    output = {}
    labels = eval_df.select(["timestamp", "product", label_col])
    for feat in feature_cols:
        ic_series = cross_sectional_ic_series(
            eval_df.select(["timestamp", "product", feat]),
            labels,
            pred_col=feat,
            ret_col=label_col,
            date_col="timestamp",
            entity_col="product",
            method="spearman",
            min_obs=10,
        )
        ic_vals = ic_series["ic"].drop_nulls().drop_nans().to_numpy()
        if len(ic_vals) >= 20:
            # 标签期限决定滞后阶数的下限。如果函数自身的规则要求更多阶，函数就会增加阶数，
            # 并通过 `effective_lags` 报告最终采用的滞后阶数。
            output[feat] = compute_ic_hac_stats(ic_vals, label_horizon=LABEL_HORIZON_SESSIONS)
            # 如果某个特征在部分交易日的截面观测数达不到 `min_obs` 的要求，计算时就会排除这些交易日，
            # 因此应在 t 统计量旁列出计算均值实际使用的交易日数。
            output[feat]["n_dates"] = len(ic_vals)
    return output


# %% [markdown]
# 所有可检验的特征都在相同的评估窗口内对照同一收益率进行检验。如果逐一按常规阈值检验，只报告通过的特征，那么检验多少个特征，就有多少次出现假阳性的机会。**Benjamini-Hochberg** 方法对此进行校正：它根据受检特征的数量提高各特征的显著性门槛，使 `FDR_ALPHA` 控制的是假阳性在*判定为显著*的特征中所占的比例，而非在全部检验中所占的比例。


# %%
def _apply_fdr_significance(ic_stats: dict[str, dict]) -> list[bool]:
    from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr

    features = list(ic_stats.keys())
    p_values = [ic_stats[f]["p_value"] for f in features]
    fdr_result = benjamini_hochberg_fdr(p_values, alpha=FDR_ALPHA, return_details=True)
    rejected = fdr_result["rejected"].tolist()
    for idx, feat in enumerate(features):
        ic_stats[feat]["fdr_significant"] = rejected[idx]
    return rejected


# %%
if len(temporal_features) > 0:
    eval_df, label_col = _build_temporal_eval_frame(temporal_features)
    if eval_df is None:
        # 显示文字：未找到标签文件，跳过检验
        print("Label file not found, skipping the screen")
    else:
        # 显示文字：使用结果截止日期之前的 `{len(eval_df):,}` 行近月合约数据，对照 `{label_col}` 进行检验
        print(
            f"Screening on {len(eval_df):,} front-month rows dated before the outcome "
            f"boundary, against {label_col}"
        )
        temporal_ic = _compute_temporal_ic_stats(eval_df, temporal_cols, label_col)
        if temporal_ic:
            rejected = _apply_fdr_significance(temporal_ic)
            n_fdr_sig = sum(rejected)
            n_naive_sig = sum(1 for f in temporal_ic if abs(temporal_ic[f]["t_stat"]) > 1.96)
            ic_table = pl.DataFrame(
                [
                    {
                        "feature": feat,
                        "mean_ic": stats["mean_ic"],
                        "hac_se": stats["hac_se"],
                        "hac_t": stats["t_stat"],
                        "hac_lags": stats["effective_lags"],
                        "decision_dates": stats["n_dates"],
                        "fdr_significant": stats["fdr_significant"],
                    }
                    for feat, stats in temporal_ic.items()
                ]
            ).sort("mean_ic", descending=True)
            # 显示文字：可检验的特征数：`{len(temporal_ic)}` 个，共 `{len(temporal_cols)}` 个
            print(
                f"\nFeatures the screen could measure: {len(temporal_ic)} of {len(temporal_cols)}"
            )
            # 显示文字：单独检验时满足 |t| > 1.96 的特征数：`{n_naive_sig}`
            print(f"Clearing |t| > 1.96 taken one at a time: {n_naive_sig}")
            # 显示文字：对全部特征进行 Benjamini-Hochberg 校正后，在 alpha=`{FDR_ALPHA}` 水平上显著的特征数：`{n_fdr_sig}`
            print(
                f"Clearing Benjamini-Hochberg across all of them at alpha={FDR_ALPHA}: {n_fdr_sig}"
            )
else:
    # 显示文字：没有可检验的特征
    print("No features to screen")

# %% [markdown]
# 每行对应一个特征，列出其在评估交易日的平均 IC、经 Newey-West 校正后的标准误和 t 统计量、校正使用的滞后阶数、计算均值所依据的交易日数，以及该特征是否通过多重检验校正后的阈值。将 `hac_lags` 与 `LABEL_HORIZON_SESSIONS` 对照：如果前者更大，说明经验法则要求的窗口比仅考虑收益期重叠时更宽。下图绘出第一列的均值，并用第二列的标准误绘制区间。

# %%
ic_table

# %% [markdown]
# <a id="what-the-screen-found"></a>
#
# ### 检验结果
#
# 下图按平均 IC 对特征排序。通过校正阈值的特征用实心条表示，其余用空心条表示。读图时应看条形是实心还是空心，不能只看旁边的 t 统计量：所有特征都在相同的评估窗口内对照同一收益率接受检验，所以某个特征的 t 统计量较大，本身不足以说明该特征显著。
#
# 图中没有两个市场状态特征。在同一个交易日，每个品种的这两个特征取值都相同，无法据此给品种排序，秩相关系数也就没有定义。这是度量方法本身的性质，不能据此判断特征的好坏。市场状态变量的作用在于为其他信号提供条件，而非单独给品种排序。要检验其作用，需要引入交互项，或比较拟合时使用和不使用该变量的模型。本笔记本没有做这两种检验，[`05_evaluation`](05_evaluation.ipynb) 中逐一检验特征时也没有做。
#
# **这项检验不用于选择特征。** 无论图中的条形显示什么结果，以上所有特征都已写入 E 节生成的 `model_based.parquet`。

# %%
if temporal_ic:
    ic_rows = sorted(temporal_ic.items(), key=lambda item: item[1]["mean_ic"])
    names = [name for name, _ in ic_rows]
    values = [stats["mean_ic"] for _, stats in ic_rows]
    errors = [1.96 * stats["hac_se"] for _, stats in ic_rows]
    retained = [bool(stats["fdr_significant"]) for _, stats in ic_rows]
    # 通过检验的用实心条，其余用空心条。调色板深色端的四种藏蓝色画成条形后难以区分，
    # 因此用明度加以区别。
    fill = [
        (COLORS["blue"] if value >= 0 else COLORS["copper"]) if keep else COLORS["silver_muted"]
        for value, keep in zip(values, retained, strict=True)
    ]
    edge = [
        (COLORS["blue"] if value >= 0 else COLORS["copper"]) if keep else COLORS["neutral"]
        for value, keep in zip(values, retained, strict=True)
    ]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker={"color": fill, "line": {"color": edge, "width": 1.2}},
            error_x={
                "type": "data",
                "array": errors,
                "color": COLORS["neutral"],
                "thickness": 1.2,
                "width": 4,
            },
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line_color=COLORS["neutral"], line_width=1)
    # 显示文字：没有特征通过多重检验校正后的阈值
    # 显示文字：各特征在评估交易日对品种的排序表现
    # 显示文字：与下一期收益率的平均秩相关系数
    fig.update_layout(
        title=(
            "No feature clears the multiplicity-corrected threshold"
            if n_fdr_sig == 0
            else "How the features rank products on evaluation sessions"
        )
        + (
            "<br><sup>Average rank correlation with the next return, on front-month "
            "evaluation rows before the outcome boundary.<br>Whiskers are Newey-West "
            "intervals; the lags each one used are in the table above.<br>"
            + (
                "No bar is filled, because nothing clears the corrected threshold.</sup>"
                if n_fdr_sig == 0
                else "Filled bars clear the corrected threshold; hollow bars do not.</sup>"
            )
        ),
        xaxis_title="Average rank correlation with the next return",
        yaxis_title="",
        height=460,
        margin={"l": 190, "t": 150},
    )
    # 显示文字：水平条形图展示各时序特征与下一期收益率的平均秩相关系数，每个特征对应一个条形，从上到下由最大正值排至最小负值。最上方的 fft_dominant_period 是唯一的实心条，也是最长的一条，约为 0.03，其 Newey-West 误差线完全位于零点右侧。其余六条均为空心，与零的距离都在千分之几以内，各自的误差线均为条形自身长度的许多倍，并且都跨过零点。
    show_plotly_with_alt(
        fig,
        "Horizontal bar chart of the average rank correlation with the next return, one bar per "
        "temporal feature, sorted from the most positive at the top to the most negative at the "
        "bottom. The top bar, fft_dominant_period, is the only one filled and the longest, at "
        "about 0.03, and its Newey-West whisker stays to the right of zero. The other six are "
        "hollow, within a few thousandths of zero, and each carries a whisker many times its "
        "own length that crosses zero.",
    )
else:
    # 显示文字：略去图表：没有特征在足够多的交易日上有可供度量的观测值。
    print("Chart omitted: no feature produced enough sessions to measure.")

# %% [markdown] tags=["results"]
# **检验得到的数值。** 在 1285 个评估交易日中，有 38,262 行近月合约数据带有收益率，9 个特征中只有 7 个可以对品种进行截面排序。平均秩相关系数最低的是 `fft_spectral_entropy`，为 -0.004028，校正后的 t 统计量为 -0.288417；最高的是 `fft_dominant_period`，为 0.030182，对应的 t 统计量为 2.779028。单独检验时，只有后一个特征满足 |t| > 1.96，对全部七个特征进行 Benjamini-Hochberg 校正后，它也通过了检验。
#
# 看条形图之前，值得先注意表中的两点。每个特征的校正都使用了 7 阶滞后，而非标签期限对应的 5 个交易日，因为经验法则要求的窗口比仅考虑收益期重叠时更宽。这也正是要报告实际滞后阶数、不能直接假定它等于标签期限的原因。结果截止日期排除了 0 行，因为各评估窗口本来就都在该日期之前结束。这里显式检查这条边界，是为了在将来窗口发生变化时仍能执行这项限制，尽管它目前没有排除任何行。

# %% [markdown]
# <a id="what-the-artifact-holds-and-what-it-owes"></a>
#
# ## 输出文件包含什么，哪些缺失需要本阶段解释
#
# 对于本阶段刚写出的文件，要问两个问题。第一个是每列包含什么：有多少空值和零值，分布主体离尾部有多远，以及是否有列始终取常数。如果某项指标越过阈值，就需要用一句话解释原因，单凭越过阈值还不能下结论。
#
# 第二个问题仅靠统计空值无法回答，而且在这里比在阶段 03 更重要。**模型积累了足以构成估计窗口的数据后，由它拟合得到的特征才有定义**，因此这个输出文件*预期*会比用于估计的面板短。恰恰是在预期会有缺失时，人们最容易忽略究竟缺了多少。因此，覆盖率以标签声明的键为基准，与阶段 03 采用同一参照，这样就能并列比较两个阶段的缺口，区分本阶段新增的部分和从上游继承的部分。
#
# 本阶段允许缺失的是每份合约历史开头的预热期。下面的预热额度取本阶段各模型声明的最长预热期，直接从估计计划中读取，而非手工填写，因为如果在预热最久的模型尚未凑足估计窗口时就输出值，这个值便没有模型拟合作为依据。其他缺失，无论是合约自身时间跨度内缺少的键，还是最后一个拟合值之后缺少的键，要么源于阶段 03 遵循的空值处理规则，要么需要由本阶段解释。下面的检查会区分这两种情况。

# %%
BURNIN_BUDGET = max(ARIMA_BURNIN, HMM_BURNIN)
# 显示文字：预热额度为 `{BURNIN_BUDGET}` 个结算日 = ARIMA 与市场状态模型两者中较长的预热期
print(f"burn-in budget {BURNIN_BUDGET} settlements = the longer of the ARIMA and regime burn-ins")

report = quality_report(
    temporal_features,
    name="model-based features",
    key_columns=key,
    expected=label_universe(CASE_DIR, keys=key),
    keys=key,
    entity=["product", "position"],
    session="timestamp",
    expected_missing={
        "leading": (BURNIN_BUDGET + 1, "the longer of the ARIMA and regime burn-ins")
    },
)
render_quality_report(report)

# %% [markdown]
# 声明的预热期仅涵盖每份合约历史的开头，因此，预热期以外的缺失都要对照阶段 03 实际提供的数据来检查。拟合需要数据行来估计参数。如果某个键对应的窗口内行数未达到预热要求，无论本阶段如何处理，都不可能为这个键生成特征值；如果行数足够却没有值，就需要由本阶段解释。

# %%
ENTITY_COLS = ["product", "position"]
offered = pl.read_parquet(FEATURES_DIR / "financial.parquet", columns=key)
sessions = (
    label_universe(CASE_DIR, keys=key)
    .select("timestamp")
    .unique()
    .sort("timestamp")
    .with_row_index("i")
)
supply = offered.join(sessions, on="timestamp").select(*ENTITY_COLS, "i")
# `quality_report` 仅在需要对缺失的键进行分类时才添加 `missing_*` 键，
# 因此这些键不存在表示“没有缺失”，并非出错。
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
    # 显示文字：预热期以外：缺少 `{outside.height:,}` 个键，其中 `{starved.height:,}` 个（`{starved.height / outside.height:.2%}`）键之前的历史数据不足拟合所需的 `{BURNIN_BUDGET}` 行
    print(
        f"outside the burn-in: {outside.height:,} missing keys, of which {starved.height:,} "
        f"({starved.height / outside.height:.2%}) have fewer than the {BURNIN_BUDGET} rows a fit "
        "reads behind them"
    )
else:
    # 显示文字：预热期以外：没有缺失
    print("outside the burn-in: nothing missing")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **如果特征值来自拟合后的模型，那么估计窗口也属于该特征的信息集。** 这是本阶段与上一阶段的区别，由此可得一条规则：用于生成某个交易日特征值的任何参数，都不能使用当天或之后的数据。这种风险不会表现为报错或明显不合理的数值，而会表现为某个特征在研究中有效，之后却失效。
# 2. **限定参数估计的数据范围只做对了一半，还必须向前应用模型。** 用于回答“市场当时处于哪种状态”的库函数默认以整个序列为条件，后续数据到来时，它对过去某个交易日给出的答案也会改变。应计算前向结果，然后删除后续观测，确认较早的数值没有变化。C.3 节实际做了核验，而没有只作口头断言。
# 3. **交叉验证时段本身并不限定估计所用的数据，以为它能做到这一点会付出高昂代价。** 在一个时段的整个训练窗口上拟合一次，再从该窗口的起点开始向前滤波，对评估行而言符合因果时序，对训练行却并非如此，因为训练行最终使用了依据其自身未来数据估计的参数。代码不会报错，因为时段内各行在形式上是一致的。解决办法是制定估计计划：经过预热期后拟合，用这次拟合的结果处理下一数据块，再重新拟合。一旦每个模型都按计划运行，就不再需要用交叉验证时段限定估计范围，输出文件也就不再包含时段列。
# 4. **验证估计计划需要另一类证据。** 没有一个统一日期可以用来核对每次拟合，因此要检查的是计划本身，而非特征值。`refit_boundaries` 返回前推计算使用的数据块，每个输出值的位置都必须在估计其参数的数据块结束处或之后。这项安排的代价是预热期，因此要明确报告它占用了多少数据。
# 5. **确认检查在应当失败时确实会失败。** 检验前向递推的直观方法是删掉序列尾部，再确认较早的值不变。但在定期重新拟合的情况下，这项检验几乎没有鉴别力：凡是窗口在截断点之前结束的数据块，两次运行收到的序列前缀都相同，无论如何应用模型，结果都必然一致。只有包含截断点的数据块能提供证据。本例中，即使用整段序列的结果替换前向结果，这项检验仍以 4e-12 的差异通过。替代检查验证的是两种结果在这个序列上是否相差足够大，如果差异不够大，笔记本就会停止运行。因为如果两种算法在这一列给出的结果相同，就无法证明它究竟来自哪一种。先实际执行一次你想防范的替换，亲眼看到检查失败，再相信这项检查。
# 6. **区分需要估计参数的模型和只做变换的模型。** ARIMA 和隐马尔可夫模型都要估计参数，因此需要估计计划。傅里叶变换不估计参数，和滚动平均一样，可以在整个历史序列上运行。E 节逐列打印填充比例，让读者直接看到两类特征覆盖情况的差异，无须假定两者相同。
# 7. **解读 t 统计量之前要做两项校正，并报告校正的实际情况。** 相邻决策的结果窗口大部分重叠，因此未经校正的标准误过小。同时检验一组特征时，有多少个特征，就有多少次出现假阳性的机会。两项校正都不能用单一固定数值概括。第一项校正的滞后阶数由数据决定，因此 F 节逐个特征打印该阶数，以免读者误以为它等于标签期限。
# 8. **记录特征的实际取值，而不只记录名称。** 与文件一同保存的指纹能让下游训练记录所读取的特征值版本。这样，在这里修复一个错误后，采用不同特征值的两次训练就不会在记录中显得完全相同。
#
# **已知局限。** 市场状态模型使用的平均持有收益根据当日有结算价的品种计算，其余品种最多沿用上次结算时的值两个交易日，因此篮子成分并不固定。C.3 节量化了这种填充弥补了多少缺口，还有多少未能弥补。两个市场状态特征在同一交易日对所有品种取值相同，F 节的检验完全无法度量它们，因此这里无法判断它们的价值。每次估计的参数都固定到下次重新拟合，因此，如果数据块内发生结构突变，模型仍用突变前估计的参数解读数据。市场状态链的这种滞后最长为一个季度，ARIMA 最长为一个月。在整个留出集上，两者都冻结在边界前最后一次估计的参数上，这是不使用留出集估计任何参数的代价。此外，开头的预热期完全没有特征值。最早的时段从面板的第一个交易日开始训练，因此 C.3 节打印了市场状态链长达 504 个交易日的预热期占用了该时段多少个训练交易日。
#
# **写入文件**：`features/model_based.parquet`，以 `(timestamp, product, position)` 为键，指纹随文件一同保存。
#
# **下一步**：[`05_evaluation`](05_evaluation.ipynb) 将这些特征与 [`03_financial_features`](03_financial_features.ipynb) 生成的特征一并比较评估。从第 11 章开始，建模笔记本会同时读取这两个文件。
