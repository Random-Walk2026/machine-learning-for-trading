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

# %% [markdown] tags=[]
# <a id="fx-pairs-features-built-from-fitted-models"></a>
#
# # 外汇货币对：用拟合模型构建特征
#
# **第 9 章：时间序列分析**
#
# 第 8 章的特征由历史价格直接计算得出，例如移动平均价、二十个交易日的收益率，或两个指标的比值。本笔记本构建另一类特征。这里的每个特征都是模型的输出，而模型参数本身又是用历史价格估计的，因此，估计参数所用的窗口也决定了特征包含哪些信息。下面分三节拟合三个模型：状态空间模型将即期汇率分解为缓慢变化的水平及其周围的报价噪声；双状态模型刻画美元何时平稳、何时动荡；短记忆收益率模型则用预测误差衡量走势偏离预期的程度。
#
# **学习目标**：
# - 将货币对价格分解为缓慢变动的水平及其周围的噪声。模型把价格水平视为隐藏状态，把每个观测价格视为该水平的含噪读数，拟合时只使用严格早于待描述交易日的数据。
# - 用双状态模型估计每个交易日美元处于动荡状态的概率，模型只能读取截至当日的交易数据。
# - 从向前一步的收益率预测中保留未能预测的部分，将其转化为特征，使该特征衡量偏离预期的程度，而非涨跌方向。
# - 按预先声明的计划更新各模型的参数，而非每个交叉验证折只更新一次，从而确保任何交易日的特征值都不含用其未来数据估计的参数。
# - 删除序列尾部，重新运行同一递推过程，检查较早的特征值是否保持不变，以验证特征没有前视偏差。
#
# **书中对应章节**：第 9 章，第 9.2 节（卡尔曼滤波）、第 9.5 节（HMM）、第 9.3 节（ARIMA）
#
# **先决条件**：外汇 4H K 线数据，第 1 节将其按交易日聚合；以及 [`02_labels`](02_labels.ipynb)，它写出第 3 节读取的标签 Parquet 文件，各折根据该文件的日期索引划分。
#
# **输出约定**：
# - `features/model_based.parquet` -- 共十列，其中五列来自拟合后的状态空间模型，两列来自美元市场状态模型，三列来自收益率模型
# - 键：`timestamp`、`symbol`。没有 `fold` 列。每个值所用的参数由 `setup.yaml` 声明的重新拟合计划决定，而非由交叉验证窗口决定，因此每个货币对在每个交易日只需一行，就可供所有折和所有已配置的标签使用
# - 每个值使用截至其所属交易日（含当日）的观测数据，所用参数则只根据严格早于该日的数据估计
# - 每个模型在首次估计前的预热期内均无特征值

# %% tags=[]
# 中文说明
# 外汇货币对：用拟合模型构建特征。
"""FX Pairs: Features Built From Fitted Models."""

import logging
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from hmmlearn.hmm import GaussianHMM
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from plotly.subplots import make_subplots
from scipy.optimize import minimize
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
    refit_boundaries,
    sort_states_by_variance,
    walk_forward_feature,
    write_model_based,
)
from data import load_fx_pairs
from utils.artifact_specs import load_setup_config, resolve_label_buffer
from utils.cv_splits import generate_cv_splits, load_evaluation_config, select_folds
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt

logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)

# %% [markdown] tags=[]
# 读者若想先小规模运行本笔记本，可在下一个单元格中调整两项设置：对多少个货币对进行拟合，以及最后的验证筛查覆盖多少个前推窗口。
#
# 估计计划*不在*此处设置。每个模型首次拟合需要多少历史数据、多久重新估计一次，都决定了特征的含义，不能为了缩短运行时间随意调整。因此，下面的单元格从 `setup.yaml` 一并读取这些设置和特征窗口。需要缩小运行规模时，可通过三个 `*_OVERRIDE` 设置进行调整：这里均设为零，表示“使用 `setup.yaml` 声明的设置”；正值则只在本次运行中替代相应的声明值。这样的命名可避免读取此文件时将临时缩减的设置误认为特征定义。
#
# `START_DATE` 是要加载的最早交易日。OANDA 的四小时历史数据始于 2011 年，因此这个起点覆盖整个文件，并非人为选取了其中一段。

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
# 0 表示使用所有货币对和所有折；设为正值时，相应地保留该数量的货币对或折。
MAX_SYMBOLS = 0
MAX_FOLDS = 0
START_DATE = "2011-01-01"
# 0 表示保留每个模型声明的重新拟合间隔。设为正值时，三个模型均改用该间隔。这样，冒烟测试就能在不缩小货币对范围的情况下减少前推计算量：估计次数更少，行和列均相同。预热期始终沿用原设置，因为缩短预热期会改变哪些交易日有特征值，而下文的覆盖范围断言检查的正是这一点。
REFIT_EVERY_OVERRIDE = 0
# 0 表示两个需要搜索最优解的模型均保留声明的搜索量。这两项设置分别限制单次估计为寻找最优解所做的搜索，不改变估计所用的数据窗口。
KALMAN_MAXITER_OVERRIDE = 0
N_HMM_RESTARTS_OVERRIDE = 0

# %% [markdown] tags=[]
# 交易日历从 `setup.yaml` 读取，不在这里另行指定。该日历按下午 5 点换日，据此确定每根四小时 K 线属于哪个交易日，`02_labels` 也读取同一个键。如果在此另写一份，本笔记本聚合数据所用的交易日划分就可能与构建标签时不同，连接时便会丢失一些行。

# %% tags=[]
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"
FEATURES_DIR = CASE_DIR / "features"

# 货币对少于这个数量时，Spearman IC 只是寥寥几个数据点的秩相关系数。未达到下限的日期从序列中剔除，不参与平均。
MIN_PAIRS_PER_DATE = 8

SETUP = load_setup_config(CASE_STUDY_ID)
SESSION_CALENDAR = SETUP["decision"]["session_calendar"]

# 本笔记本所需的两个窗口已在 `setup.yaml` 中设定，代码直接从中读取两者的设置，
# 无需手动填写。这样，配置一旦变更，模型就会采用新的窗口，
# 避免继续使用特征构建阶段已不再采用的窗口进行计算。
#
# `kalman_trend` 等于拟合水平减去价格的移动平均值，取特征配置声明的三个移动平均窗口中长度居中的一个。最短窗口比滤波器自身的响应时间还短，算出的差值主要会是滤波噪声；最长窗口的反应则比一折中为期一年的验证期还慢。选用与 `03_financial_features` 中 `price_to_ma_63d` 相同的窗口，也让两列能以同一基准衡量价格。
KALMAN_TREND_WINDOW = int(sorted(SETUP["features"]["windows"]["moving_average"])[1])
# 美元市场状态模型采用配置中最短的收盘到收盘波动率窗口，约为一个交易月。这个窗口既足够长，可以得到稳定的估计，又足够短，可以随市场变化而调整。
USD_VOL_WINDOW = int(min(SETUP["features"]["windows"]["close_to_close_volatility"]))
USD_VOL_COL = f"usd_vol_{USD_VOL_WINDOW}d"

# %% [markdown] tags=[]
# <a id="the-estimation-schedule"></a>
#
# ### 估计计划
#
# 下面拟合三个模型，每个模型都设定两个数：**预热期**，即首次估计所需的观测数；以及**重新拟合间隔**，即每经过多少个观测就重新估计一次。两者共同限定了本笔记本中每个参数可用的数据范围。`setup.yaml` 将它们与特征窗口一同声明，因为估计窗口和回看期一样，都是拟合特征定义的一部分。
#
# 这里直接读取这些数值，不再手动填写，因此，`setup.yaml` 中说明每个计数有何作用的注释，就写在本笔记本实际使用的数值旁边。

# %% tags=[]
MODEL_BASED = SETUP["model_based"]

KALMAN_BURNIN = int(MODEL_BASED["kalman"]["burnin"])
KALMAN_REFIT_EVERY = int(MODEL_BASED["kalman"]["refit_every"])
KALMAN_MAXITER = int(MODEL_BASED["kalman"]["maxiter"])

HMM_BURNIN = int(MODEL_BASED["hmm"]["burnin"])
HMM_REFIT_EVERY = int(MODEL_BASED["hmm"]["refit_every"])
HMM_N_STATES = int(MODEL_BASED["hmm"]["n_states"])
N_HMM_RESTARTS = int(MODEL_BASED["hmm"]["n_restarts"])
HMM_STABILITY_REL_TOL = float(MODEL_BASED["hmm"]["stability_rel_tol"])

ARIMA_BURNIN = int(MODEL_BASED["arima"]["burnin"])
ARIMA_REFIT_EVERY = int(MODEL_BASED["arima"]["refit_every"])
ARIMA_ORDER = tuple(int(term) for term in MODEL_BASED["arima"]["order"])

if REFIT_EVERY_OVERRIDE:
    KALMAN_REFIT_EVERY = ARIMA_REFIT_EVERY = HMM_REFIT_EVERY = REFIT_EVERY_OVERRIDE
    # 显示文字：缩小规模运行：所有重新拟合间隔均改为 `{REFIT_EVERY_OVERRIDE}`
    print(f"Reduced run: every refit cadence replaced with {REFIT_EVERY_OVERRIDE}")
if KALMAN_MAXITER_OVERRIDE:
    KALMAN_MAXITER = KALMAN_MAXITER_OVERRIDE
if N_HMM_RESTARTS_OVERRIDE:
    N_HMM_RESTARTS = N_HMM_RESTARTS_OVERRIDE

# 显示文字：估计计划，以各模型自身序列的交易日数计：
print("Estimation schedule, in sessions of each model's own series:")
# 显示文字：状态空间模型  预热 `{KALMAN_BURNIN:>4}` 个交易日，每 `{KALMAN_REFIT_EVERY:>3}` 个交易日重新拟合
print(f"  state-space  burn-in {KALMAN_BURNIN:>4}, refit every {KALMAN_REFIT_EVERY:>3}")
# 显示文字：美元市场状态模型 预热 `{HMM_BURNIN:>3}` 个交易日，每 `{HMM_REFIT_EVERY:>3}` 个交易日重新拟合
print(f"  dollar regime burn-in {HMM_BURNIN:>3}, refit every {HMM_REFIT_EVERY:>3}")
# 显示文字：收益率模型  预热 `{ARIMA_BURNIN:>3}` 个交易日，每 `{ARIMA_REFIT_EVERY:>3}` 个交易日重新拟合
print(f"  return model  burn-in {ARIMA_BURNIN:>3}, refit every {ARIMA_REFIT_EVERY:>3}")

# %% [markdown] tags=[]
# <a id="1-load-the-price-history-and-the-universe"></a>
#
# ## 1. 加载历史价格和货币对范围


# %% [markdown] tags=[]
# 价格文件存放四小时 K 线。这里的所有模型都以交易日为单位，因此先按照 `setup.yaml` 指定的交易日历聚合 K 线。该日历按下午 5 点换日，`02_labels` 使用的也是这份日历，因此两者对每根 K 线所属交易日的划分一致。

# %% tags=[]
fx_4h = load_fx_pairs(
    frequency="4h",
    start_date=START_DATE,
).select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])

cal = TradingCalendar(SESSION_CALENDAR)
sessions = cal.get_sessions(pd.DatetimeIndex(fx_4h["timestamp"].to_pandas()))
# 将原始 4H 时间戳保留为 `bar_ts`，确保 agg 内用于 OHLC 的 sort_by 按正确顺序处理数据（polars 的 group_by 不保证保留行序）。
fx_4h = (
    fx_4h.rename({"timestamp": "bar_ts"})
    .with_columns(pl.Series("timestamp", sessions.values).cast(pl.Date))
    .drop_nulls("timestamp")
)
prices = (
    fx_4h.group_by(["symbol", "timestamp"])
    .agg(
        pl.col("open").sort_by("bar_ts").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").sort_by("bar_ts").last().alias("close"),
        pl.col("volume").sum().alias("volume"),
    )
    .sort(["symbol", "timestamp"])
)

# %% [markdown] tags=[]
# <a id="select-the-universe"></a>
#
# ### 选择货币对范围
#
# 货币对范围以 `setup.yaml` 声明的清单为准。标签按这份清单构建，因此，如果纳入价格文件中存在但清单未列出的货币对，它就会参与此处的美元因子和横截面 IC 计算，却不会出现在后续的任何连接结果中。

# %% tags=[]
SYMBOLS = sorted(SETUP["universe"]["symbols"])
assert len(SYMBOLS) == SETUP["universe"]["n_assets"], (
    f"setup.yaml declares {SETUP['universe']['n_assets']} assets, "
    f"universe.symbols lists {len(SYMBOLS)}"
)
_loaded = set(prices["symbol"].unique().to_list())
assert set(SYMBOLS) <= _loaded, f"price file is missing {sorted(set(SYMBOLS) - _loaded)}"
prices = prices.filter(pl.col("symbol").is_in(SYMBOLS))
if MAX_SYMBOLS:
    SYMBOLS = SYMBOLS[:MAX_SYMBOLS]
    prices = prices.filter(pl.col("symbol").is_in(SYMBOLS))
n_symbols = len(SYMBOLS)
dates = prices.filter(pl.col("symbol") == SYMBOLS[0])["timestamp"].sort().to_list()

# 显示文字：已加载 `{n_symbols}` 个货币对，涵盖 `{len(dates)}` 个日期
print(f"Loaded: {n_symbols} pairs, {len(dates)} dates")
# 显示文字：时间范围：`{dates[0]}` 至 `{dates[-1]}`
print(f"Period: {dates[0]} to {dates[-1]}")

# %% [markdown] tags=[]
# <a id="what-is-in-this-universe"></a>
#
# ### 货币对范围的构成
#
# 要理解本笔记本后续内容，只知道货币对的数量还不够。三个模型处理货币对的方式不同，而单看数量看不出这些差异取决于哪些特征。
#
# 市场把这些报价分为两类。**美元货币对**的报价一方是美元，因此汇率变动在很大程度上反映美元本身的变动。第 5 节的美元市场状态模型只用这些货币对构建。**交叉货币对**的报价双方都是美元以外的货币。其中，日元交叉盘单列一组，因为日元报价以百分之一为单位，而非万分之一，其价格的数值尺度与文件中的其他货币对不同。
#
# 下表列出后续各节所需的信息：一是每组有多少个交易日，可据此核对是否满足第 4 节至少 252 个交易日的训练长度要求；二是单个交易日的收益率通常有多大的波动，状态空间模型需要将这种波动分解为价格水平的变动和报价噪声。正是因为尺度不同，模型才使用对数价格而非原始价格：日元货币对和欧元货币对的对数收益率可以比较，但价格水平不能直接比较。

# %% tags=[]
_group = (
    pl.when(pl.col("symbol").str.contains("USD"))
    .then(pl.lit("Dollar pair"))
    .when(pl.col("symbol").str.contains("JPY"))
    .then(pl.lit("Yen cross"))
    .otherwise(pl.lit("Other cross"))
)
universe_table = (
    prices.with_columns(
        _group.alias("group"),
        (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("_ret"),
    )
    .group_by("group")
    .agg(
        pl.col("symbol").n_unique().alias("pairs"),
        pl.col("symbol").unique().sort().str.join(", ").alias("which"),
        pl.col("timestamp").min().alias("first_session"),
        pl.col("timestamp").n_unique().alias("sessions"),
        (pl.col("_ret").std() * np.sqrt(252) * 100).round(1).alias("annualised_vol_pct"),
    )
    # 三组中有两组的货币对数量相同，如果只按数量排序，这两组的先后就取决于 `group_by` 恰好按什么顺序输出，而这个顺序每次运行可能不同。数量相同时再按组名排序，读者重新运行时就会看到与此处相同的表格。
    .sort(["pairs", "group"], descending=[True, False])
)
universe_table

# %% [markdown] tags=[]
# <a id="2-why-a-fitted-feature-is-different"></a>
#
# ## 2. 拟合得到的特征有何不同
#
# 第 8 章的特征是历史价格的函数。计算二十个交易日的收益率时，读取二十个收盘价，通过算术运算得到一个数。窗口移动后，算法不变，结果只取决于哪些价格落在窗口内。
#
# 这里的特征是*由价格估计出来的参数*的函数。第 4 节的状态空间模型要先知道报价噪声有多大，才能判断一天的价格变动中有多少是水平的持久变化。为此，模型用一段历史数据拟合两个方差。只有完成这一步，才能为单个交易日生成特征值。因此，任一日期的特征取决于两个窗口：一个涵盖递推所经过的交易日，另一个涵盖拟合参数所用的交易日。
#
# 第二个窗口带来了上一阶段没有的风险。如果用全样本拟合参数，模型给出的 2016 年某个交易日的值就受到了 2022 年行情的影响，递推过程再严谨也无法消除这种影响。特征看起来很普通，笔记本运行也不会报错，但基于它构建的策略在当时根本无法运行。从输出数值中看不出这一点：无论拟合是否泄露了未来信息，得到的列都有相同的形状和取值范围，看起来也同样合理。
#
# 消除这种风险的规则可以用一句话概括：**计算某个交易日的特征值时，任何参数都不得使用该交易日或其后的数据来估计。** 这条规则分为两部分，本笔记本接下来对三个模型分别落实这两点：
#
# 1. **按计划重新拟合，每次估计只用于之后的观测。**
#    先用最初的 `burn-in` 个观测拟合模型，用这次拟合的结果为接下来的 `refit_every` 个观测生成特征值，再用截至此时的全部数据重新估计。任何观测都不会参与拟合用于描述它自身的模型。
# 2. **模型只向前递推，绝不向后递推。** 对于过去的某个交易日，可以向拟合好的模型提出两个问题：根据截至当日的全部信息，如何判断当日的情况？如果连当日之后的信息也考虑在内，又该如何判断？第二个答案更准确，却不能用，因为作决策时，后来的数据还不存在。第 4、5、6 节均采用第一种答案，并在每节末尾实际运行检查，验证删除序列尾部不会改变较早的值。这是从外部区分两种做法的唯一方法。
#
# **仅靠交叉验证分折无法满足第一点，本笔记本过去的做法正好说明了原因。** 如果每折用完整训练窗口拟合一次，再从该窗口的*起点*向前滤波，就能防止验证期发生泄露，却无法防止每个训练日发生泄露：五年窗口中最早的训练行所用的参数包含了其后五年的信息，而验证行所用的参数只根据其过去的数据估计。结果，下游模型用同一列的一个版本拟合，却用另一个版本评分。程序不会报错，因为每折内部各行彼此一致，而输出文件并未记录估计窗口。现在，每次估计的数据范围由估计计划限定，不再由分折限定，因此本笔记本写出的文件没有折编号列。
#
# 这三个模型仅读取价格，从不读取标签，因此它们需要遵守的时间边界只有观测日期：拟合可以使用当时已经观测到的任何交易日，唯独不得使用留出集这段数据。至于涉及未来结果的约束，即不能让标签的结果窗口延伸到留出集，则到第 11 节首次引入标签时才适用。

# %% [markdown] tags=[]
# <a id="3-resolve-the-boundaries-before-anything-is-fitted"></a>
#
# ## 3. 拟合前先确定边界
#
# 以下各节受两类边界约束，两者都不是交叉验证折。
#
# 第一类边界是**留出集的起点**。这里的任何参数都不得使用留出集这段历史数据来估计。递推仍须为留出集中的交易日生成特征值，以供下游留出集评估使用。因此，每个前推过程都在边界前的最后一个交易日停止重新估计，并在整个留出窗口内沿用最后一次估计的参数。只要在留出集的交易日上重新拟合了系数，就等于用留出集估计了参数，无论其余递推步骤看起来多么严谨。
#
# 第二类边界是**前推验证窗口**。拟合范围由估计计划决定。第 10 节会用各观测日之后的收益率筛查输出的特征列。如果在参与拟合的交易日上筛查，结果只能说明模型对历史数据拟合得如何，不能说明它能否预测。因此，这里先确定验证窗口，再将筛查限制在这些窗口内。
#
# `generate_cv_splits` 读取标签文件及 `setup.yaml` 中的窗口长度，生成这些窗口。`05_evaluation` 使用的是同一调用。各窗口从留出集起始日向过去依次划分，因此**窗口 0 最近，编号最大的窗口最早**。

# %% tags=[]
all_dates = sorted(prices["timestamp"].unique().to_list())

# 标签取自案例配置中的主标签，不在这里手填名称：同一个配置键决定标签文件、分隔各窗口的缓冲期，以及下文使用的 HAC 滞后阶数。
PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
assert LABEL_BUFFER, f"No label buffer configured for {PRIMARY_LABEL}"
# 相邻两日决策的结果窗口重叠 (h - 1) 天，Newey-West 滞后阶数必须覆盖这段时间。从缓冲期读取期限，而不手动填写，这样案例改用更长期限的标签时，就不会沿用过时的滞后阶数。
LABEL_HORIZON_SESSIONS = int(re.match(r"^(\d+)", LABEL_BUFFER).group(1))
# 统一的留出集边界只确定一次。各前推过程都在这里停止重新估计；下方估计计划图中的界线和第 11 节断言检查的边界也都是它。
_EVAL_CONFIG = load_evaluation_config(CASE_STUDY_ID)
HOLDOUT_START = pd.Timestamp(_EVAL_CONFIG["holdout_start"]).date()
HOLDOUT_END = pd.Timestamp(_EVAL_CONFIG["holdout_end"]).date()
# 显示文字：主标签 `{PRIMARY_LABEL}`，缓冲期 `{LABEL_BUFFER}` -> HAC 滞后期限 `{LABEL_HORIZON_SESSIONS}`；留出集从 `{HOLDOUT_START}` 至 `{HOLDOUT_END}`
print(
    f"Primary label {PRIMARY_LABEL}, buffer {LABEL_BUFFER} -> HAC lag horizon "
    f"{LABEL_HORIZON_SESSIONS}; holdout runs {HOLDOUT_START} to {HOLDOUT_END}"
)

# %% [markdown] tags=[]
# 每个窗口由四个日期界定。日期旁的交易日数表示本笔记本的数据中有多少个交易日落在相应区间内。

# %% tags=[]
label_frame = pl.read_parquet(LABELS_DIR / f"{PRIMARY_LABEL}.parquet")
raw_folds = generate_cv_splits(
    label_frame.select("timestamp").unique().sort("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
)
folds = []
for split in raw_folds:
    fold = {
        "fold": int(split["fold"]),
        "train_start": pd.Timestamp(split["train_start"]).date(),
        "train_end": pd.Timestamp(split["train_end"]).date(),
        "val_start": pd.Timestamp(split["val_start"]).date(),
        "val_end": pd.Timestamp(split["val_end"]).date(),
    }
    fold["n_train"] = sum(fold["train_start"] <= d <= fold["train_end"] for d in all_dates)
    fold["n_val"] = sum(fold["val_start"] <= d <= fold["val_end"] for d in all_dates)
    folds.append(fold)

if MAX_FOLDS:
    folds = select_folds(folds, range(MAX_FOLDS))

# 显示文字：已确定 `{len(folds)}` 个前推窗口，供第 10 节筛查使用：
print(f"Resolved {len(folds)} walk-forward windows for the screen in section 10:")
for f in folds:
    # 显示文字：窗口 `{f['fold']}`：训练期 `{f['train_start']}`..`{f['train_end']}`（`{f['n_train']}` 个交易日），验证期 `{f['val_start']}`..`{f['val_end']}`（`{f['n_val']}` 个交易日）
    print(
        f"  Window {f['fold']}: train {f['train_start']}..{f['train_end']} "
        f"({f['n_train']} sessions), validation {f['val_start']}..{f['val_end']} "
        f"({f['n_val']} sessions)"
    )

# %% [markdown] tags=[]
# <a id="one-artifact-every-label"></a>
#
# ### 所有标签共用一份特征文件
#
# 除主标签外，本案例还配置了两个期限更长的标签。在本笔记本过去的流程中，这会带来一项需要单独检查的风险：特征文件保存的是按主标签划分的一组折，而用较长期限标签训练的模型先确定*自己的*分折边界，再按 `fold` 编号读取特征文件。这样做是否安全，取决于两组折的日期边界恰好如何对齐。
#
# 现在已没有这个问题。这里每个特征值都由估计计划限定，而估计计划完全不读取标签，因此每个货币对在每个交易日都只有一个值，各标签对应的模型均按时间戳读取它。两组折的划分不会再造成取值冲突。
#
# 真正起约束作用的是观测日期。第 11 节首次引入标签，并在那里检查结果窗口是否延伸到了留出集。

# %% [markdown] tags=[]
# <a id="the-estimation-schedule-drawn"></a>
#
# ### 估计计划图解
#
# 下图展示三个前推过程如何进行。每行代表一个模型及其使用的序列。左侧灰色段是预热期，这段观测用于首次估计，本身没有特征值。在蓝色段内，模型按声明的间隔重新拟合。每次拟合都使用截至该次拟合时已经取得的全部观测，所得参数只用于随后的观测。琥珀色段是留出集，整个留出期都沿用边界前最后一次估计的参数。
#
# 最下方一行在同一时间轴上画出八个验证窗口，便于与灰色段对照。所有验证窗口都在最后一个预热期结束数年后才开始，因此没有哪个窗口会在估计计划未生成特征值的交易日上进行筛查。

# %% tags=[]
SCHEDULE_ROWS = [
    ("Return model", ARIMA_BURNIN, ARIMA_REFIT_EVERY, all_dates[1:]),
    ("Dollar regime", HMM_BURNIN, HMM_REFIT_EVERY, None),  # 该序列在第 5 节构建
    ("State-space", KALMAN_BURNIN, KALMAN_REFIT_EVERY, all_dates),
]

# %% [markdown] tags=[]
# 第 5 节利用滚动波动率窗口构建美元因子，因此其序列始于价格面板之后，预热期的结束日期也晚于仅凭面板交易日索引推算的日期。图中的这一行按因子序列而非价格面板绘制，因此需要在这里先推导出该序列的日期。第 5 节运行相同的两行代码，并以断言确保两处结果一致。

# %% tags=[]
_usd_legs = [s for s in SYMBOLS if s.startswith("USD_") or s.endswith("_USD")]
_usd_window = int(min(SETUP["features"]["windows"]["close_to_close_volatility"]))
_usd_schedule_dates = (
    prices.filter(pl.col("symbol").is_in(_usd_legs))
    .with_columns((pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("ret"))
    .drop_nulls("ret")
    .group_by("timestamp")
    .agg(pl.col("ret").mean().alias("usd_ret"))
    .sort("timestamp")
    .with_columns(pl.col("usd_ret").rolling_std(_usd_window).alias("_vol"))
    .drop_nulls()["timestamp"]
    .to_list()
)
SCHEDULE_ROWS[1] = ("Dollar regime", HMM_BURNIN, HMM_REFIT_EVERY, _usd_schedule_dates)

# %% tags=[]
fig = go.Figure()
_phase_style = {
    "Burn-in, no value emitted": COLORS["neutral"],
    "Refitted on the declared cadence": COLORS["blue"],
    "Last pre-holdout estimate, carried frozen": COLORS["amber"],
}
_seen: set[str] = set()
schedule_summary = []
for row, burnin, refit_every, series in SCHEDULE_ROWS:
    frozen_at = sum(d < HOLDOUT_START for d in series)
    blocks = refit_boundaries(len(series), burnin, refit_every)
    live = [b for b in blocks if b[0] <= frozen_at]
    schedule_summary.append(
        {
            "model": row,
            "observations": len(series),
            "burnin": burnin,
            "refit_every": refit_every,
            "estimates": len(live),
            "first_value": series[burnin],
            "frozen_from": series[min(frozen_at, len(series) - 1)],
        }
    )
    for phase, (start, end) in (
        ("Burn-in, no value emitted", (series[0], series[burnin])),
        (
            "Refitted on the declared cadence",
            (series[burnin], series[min(frozen_at, len(series) - 1)]),
        ),
        (
            "Last pre-holdout estimate, carried frozen",
            (series[min(frozen_at, len(series) - 1)], series[-1]),
        ),
    ):
        fig.add_trace(
            go.Scatter(
                x=[start.isoformat(), end.isoformat()],
                y=[row, row],
                mode="lines",
                line={"width": 16, "color": _phase_style[phase]},
                name=phase,
                legendgroup=phase,
                showlegend=phase not in _seen,
            )
        )
        _seen.add(phase)

for f in folds:
    fig.add_trace(
        go.Scatter(
            x=[f["val_start"].isoformat(), f["val_end"].isoformat()],
            y=["Validation windows", "Validation windows"],
            mode="lines",
            line={"width": 10, "color": COLORS["copper"]},
            name="Validation window",
            legendgroup="Validation window",
            showlegend="Validation window" not in _seen,
        )
    )
    _seen.add("Validation window")

# %% tags=[]
fig.add_vline(x=HOLDOUT_START.isoformat(), line_dash="dash", line_color=COLORS["negative"])
fig.update_layout(
    title=(
        "No estimate reads the sessions it speaks for, and none reads the holdout"
        "<br><sup>One row per fitted model, on that model's own series."
        "<br>Dashed rule is where the holdout opens; past it the last estimate is carried"
        " frozen.</sup>"
    ),
    xaxis_title="Session",
    yaxis_title="",
    height=380,
    margin={"l": 140, "t": 120},
)
# 显示文字：四条横带沿交易日时间轴排列，时间从 2011 年延伸至 2025 年底。上面三条分别表示收益率模型、美元市场状态模型和状态空间模型。每条横带的左端是一小段灰色预热期，接着是较长的蓝色段，模型在此期间按声明的间隔重新拟合。竖直虚线标示留出集的起点，线后是一小段琥珀色区域，沿用最后一次估计的参数。各段灰带长短不一，因为各模型所需的预热期不同，且所用序列的起始日期也不同。最下面一行用八条独立的短线段表示依次向右排列的八个验证窗口。它们的起点都远在所有灰色段右侧，终点都在竖直虚线之前。
show_plotly_with_alt(
    fig,
    "Four horizontal bars against a session axis running from 2011 to the end of 2025. "
    "The top three are the return model, the dollar-regime model and the state-space "
    "model. Each begins with a short grey burn-in stretch at the left, then a long blue "
    "stretch over which it is refitted on its declared cadence, then a short amber "
    "stretch past the dashed vertical rule where the holdout opens and the last estimate "
    "is carried forward frozen. The grey stretches differ in length because the models "
    "spend different burn-ins on series that begin at different dates. The bottom row "
    "holds the eight validation windows as separate short segments stepping up to the "
    "right, all of them well to the right of every grey stretch and all of them ending "
    "before the rule.",
)

# %% [markdown] tags=[]
# 下表用数字列出同一份估计计划。`estimates` 表示每个前推过程在进入留出集、冻结参数前分别进行了多少次拟合。这个次数取代了原来的“每折一次”，也决定了本次运行的计算开销。

# %% tags=[]
schedule_table = pl.DataFrame(schedule_summary)
schedule_table

# %% [markdown] tags=[]
# <a id="4-where-the-price-level-is-and-how-fast-it-is-moving"></a>
#
# ## 4. 价格水平在哪里，变化有多快
#
# 第一个模型把观测价格看作某个无法直接观测的量的近似读数。价格有一个真实水平，它以一定速率漂移，而实际报价落在它附近。因此，每个交易日的价格变动有两种可能的来源：价格水平确实变了，或者水平没变，只是报价偏离了它。区分这两种来源的标准方法是使用**局部线性趋势**模型。这是一种状态空间模型，由随时间演变的隐藏状态及其含噪观测构成。
#
# 隐藏状态有两个分量，即水平和斜率；观测值则等于水平加上噪声：
#
# **状态**：$\mathbf{x}_t = [\text{level}_t, \text{slope}_t]^\top$
#
# **状态转移**：$\mathbf{x}_t = \mathbf{F}\mathbf{x}_{t-1} + \mathbf{w}_t$
#
# **观测**：$y_t = [1, 0]\mathbf{x}_t + v_t$
#
# 如何分解完全取决于两个噪声项的相对大小：$R$ 描述报价偏离水平的幅度，$Q$ 描述水平及其斜率自身变动的幅度。每个训练窗口都用最大似然法估计这些参数，即寻找使模型最有可能生成这组训练价格的参数值。拟合完成后，参数保持不变，递推过程向前贯穿验证期，期间不再重新估计。
#
# 模型使用价格的对数。日元货币对的价格接近 100，欧元货币对的价格接近 1，因此，同一个固定的 $R$ 对两者的含义不同。取对数后，两者都处于收益率的尺度上，各货币对的水平、斜率、预测误差和不确定性也就可以相互比较。


# %% tags=[]
def kalman_local_linear(
    prices_arr: np.ndarray,
    observation_noise: float = 1.0,
    level_noise: float = 0.01,
    slope_noise: float = 0.001,
) -> dict[str, np.ndarray]:
    # 中文说明
    # 局部线性趋势卡尔曼滤波器。
    #
    # 返回一个字典，包含水平、斜率、新息和不确定性数组。
    """Local linear trend Kalman filter.

    Returns dict with level, slope, innovation, uncertainty arrays.
    """
    n = len(prices_arr)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.array([[level_noise, 0.0], [0.0, slope_noise]])
    R = np.array([[observation_noise]])

    x = np.array([prices_arr[0], 0.0])
    P = np.eye(2) * 10.0

    levels = np.zeros(n)
    slopes = np.zeros(n)
    innovations = np.zeros(n)
    uncertainties = np.zeros(n)
    log_lik = 0.0

    for t in range(n):
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        y = prices_arr[t] - H @ x_pred
        S = H @ P_pred @ H.T + R

        log_lik += -0.5 * (np.log(2 * np.pi * S[0, 0]) + y[0] ** 2 / S[0, 0])

        K = P_pred @ H.T @ np.linalg.inv(S)
        x = x_pred + K @ y
        P = (np.eye(2) - K @ H) @ P_pred

        levels[t] = x[0]
        slopes[t] = x[1]
        innovations[t] = y[0]
        uncertainties[t] = P[0, 0]

    return {
        "level": levels,
        "slope": slopes,
        "innovation": innovations,
        "uncertainty": uncertainties,
        "log_likelihood": log_lik,
    }


# %% [markdown] tags=[]
# <a id="fit-the-two-noise-sizes-to-the-training-window"></a>
#
# ### 在训练窗口上拟合两类噪声的大小
#
# 上面的递推过程返回给定噪声大小时输入价格序列的对数似然，因此，拟合就是在这三个数的取值中搜索使训练价格序列似然最大的组合。三个数都是方差，必须为正，因此搜索在对数空间中进行，代入递推计算前再取指数。这样就消除了搜索中的正值约束，无须显式施加该约束。


# %% tags=[]
def neg_log_likelihood(params: np.ndarray, prices_arr: np.ndarray) -> float:
    # 中文说明
    # 最大似然估计优化所用的负对数似然。
    """Negative log-likelihood for MLE optimization."""
    obs_noise = np.exp(params[0])
    level_noise = np.exp(params[1])
    slope_noise = np.exp(params[2])
    result = kalman_local_linear(prices_arr, obs_noise, level_noise, slope_noise)
    return -result["log_likelihood"]


# %% [markdown] tags=[]
# 这类搜索需要指定起点，而起点决定搜索会到达哪个局部最优解。训练期收益率的方差是自然的选择：它本来就与这三个参数处于同一尺度，而且是用当前货币对的数据计算的。因此，日元货币对和欧元货币对都能从各自适合的量级出发，无须共用一个只适合其中一方的常数。


# %% tags=[]
def fit_kalman_mle(train_prices: np.ndarray, maxiter: int = 300) -> tuple[float, float, float]:
    # 中文说明
    # 用最大似然估计法在训练数据上估计卡尔曼滤波器的噪声参数。
    """Estimate Kalman noise parameters via MLE on training data."""
    return_variance = max(float(np.var(np.diff(train_prices))), 1e-10)
    x0 = np.log([return_variance * 0.5, return_variance * 0.1, return_variance * 0.01])
    opt = minimize(
        neg_log_likelihood,
        x0,
        args=(train_prices,),
        method="Nelder-Mead",
        options={"maxiter": maxiter},
    )
    return tuple(np.exp(opt.x))


# %% [markdown] tags=[]
# <a id="walk-it-forward-one-pair-at-a-time"></a>
#
# ### 逐个货币对向前递推
#
# 对每个货币对，沿其完整历史向前递推一次。最初的 `KALMAN_BURNIN` 个交易日用于首次估计，不产生特征值。此后，每隔 `KALMAN_REFIT_EVERY` 个交易日，就用截至当时的全部观测重新估计三项噪声方差。每次估计得到的参数用于计算此后直到下次估计前各交易日的特征值。任何一个交易日的数据都不会用于拟合描述该日的模型。
#
# 每次递推都从序列起点开始，遍历截至当前区块末尾的全部数据，不在区块边界重新启动。卡尔曼滤波器会把状态传递到下一步，重新启动就会丢失模型此前对价格水平的全部认识。用当前参数从头递推，只保留当前区块的数据行，得到的就是当时按计划更新模型所能得到的值。
#
# `case_studies/utils/temporal.py` 中的 `walk_forward_feature` 实现了这个循环，其他通过拟合模型构造特征的案例也共用它。`freeze_after` 是留出集开始前最后一个交易日的索引。越过该日后，递推停止重新估计，继续使用最近一次拟合的参数。因此，留出集中的交易日都有特征值，但不参与任何参数的估计。
#
# 这一过程输出五列。`kalman_trend` 表示拟合水平高于或低于价格的 63 个交易日移动平均线多少，`kalman_slope` 是模型当前估计的漂移速率，`kalman_slope_zscore` 用*估计*窗口内斜率的标准差将该漂移速率标准化，`kalman_innovation` 是观测价格与模型在看到该价格前所作预测的差值，`kalman_smoothness` 是模型对自身水平估计所给出的不确定性的倒数。
#
# 斜率的 z 分数需要说明参照基准。旧做法从每一折的训练窗口计算均值和标准差。这里改用当前区块自身的估计窗口，在拟合时计算这两个统计量，并将它们与模型参数一起保存，因此它们使用的数据与参数估计所用的数据有相同的截止日期。


# %% tags=[]
KALMAN_FEATURES = ["level", "slope", "slope_zscore", "innovation", "smoothness"]


def kalman_fit(train: np.ndarray) -> dict:
    # 中文说明
    # 在一个估计窗口内估计三项噪声方差，并确定斜率的标准化尺度。
    """Estimate the three noise sizes, and the slope scale, on one estimation window."""
    train_prices = train[:, 0]
    params = fit_kalman_mle(train_prices, maxiter=KALMAN_MAXITER)
    filtered = kalman_local_linear(train_prices, *params)
    return {
        "params": params,
        "slope_mean": float(np.mean(filtered["slope"])),
        "slope_std": float(np.std(filtered["slope"])) + 1e-10,
        "n_train": len(train_prices),
    }


def kalman_apply(fitted: dict, prefix: np.ndarray) -> np.ndarray:
    # 中文说明
    # 用一组参数对序列前缀进行滤波，每行输入对应一行特征。
    """Filter a prefix under one set of parameters, one row of features per input row."""
    filtered = kalman_local_linear(prefix[:, 0], *fitted["params"])
    return np.column_stack(
        [
            filtered["level"],
            filtered["slope"],
            (filtered["slope"] - fitted["slope_mean"]) / fitted["slope_std"],
            filtered["innovation"],
            1.0 / (filtered["uncertainty"] + 1e-10),
        ]
    )


# %% [markdown] tags=[]
# 每个货币对使用一个进程。原先每折执行一次 Nelder-Mead 搜索，现在沿历史数据向前递推，大约每季度搜索一次。每次搜索都要在不断扩展的整个序列前缀上评估滤波器，因此这一步占了本笔记本的大部分计算开销，而二十个货币对可以独立计算。这里显式指定 fork 上下文，因为 Python 3.14 默认使用 `forkserver`，它会重新导入父模块，无法访问在笔记本内核中定义的函数。


# %% tags=[]
def _kalman_one_symbol(
    payload: tuple[str, np.ndarray, np.ndarray, int],
) -> tuple[str, np.ndarray, list[dict]]:
    # 中文说明
    # 对一个货币对向前递推。返回其特征块和每次估计得到的参数。
    """Walk one pair. Returns its feature block and the parameters behind each estimate."""
    symbol, log_prices, sessions, frozen_at = payload
    estimates: list[dict] = []

    def fit(train: np.ndarray) -> dict:
        fitted = kalman_fit(train)
        estimates.append(
            {
                "symbol": symbol,
                "fit_end": int(len(train)),
                "observation_noise": float(fitted["params"][0]),
                "level_noise": float(fitted["params"][1]),
                "slope_noise": float(fitted["params"][2]),
            }
        )
        return fitted

    values = walk_forward_feature(
        log_prices.reshape(-1, 1),
        timestamps=sessions,
        burnin=KALMAN_BURNIN,
        refit_every=KALMAN_REFIT_EVERY,
        fit=fit,
        apply=kalman_apply,
        n_features=len(KALMAN_FEATURES),
        freeze_after=frozen_at,
    )
    return symbol, values, estimates


# %% tags=[]
kalman_payloads = []
kalman_dates: dict[str, list] = {}
for symbol in SYMBOLS:
    sym_data = prices.filter(pl.col("symbol") == symbol).sort("timestamp")
    sym_dates = sym_data["timestamp"].to_list()
    kalman_dates[symbol] = sym_dates
    kalman_payloads.append(
        (
            symbol,
            np.log(sym_data["close"].to_numpy()),
            sym_data["timestamp"].to_numpy(),
            sum(d < HOLDOUT_START for d in sym_dates),
        )
    )

_kalman_workers = max(1, min(len(kalman_payloads), (os.cpu_count() or 2) - 1))
# 显示文字：正在对 `{len(kalman_payloads)}` 个货币对进行滤波，共使用 `{_kalman_workers}` 个进程
print(f"Filtering {len(kalman_payloads)} pairs across {_kalman_workers} processes", flush=True)
with ProcessPoolExecutor(
    max_workers=_kalman_workers, mp_context=multiprocessing.get_context("fork")
) as pool:
    kalman_walks = list(pool.map(_kalman_one_symbol, kalman_payloads))

# %% [markdown] tags=[]
# `kalman_trend` 用移动平均线作为衡量价格水平的基准。这条均线使用固定权重的回看窗口，无须估计参数，因此只需对每个货币对的完整历史计算一次，无须在递推过程中计算。所用窗口与 `03_financial_features` 计算 `price_to_ma_63d` 时相同，因此两列都以同一基准衡量价格。

# %% tags=[]
kalman_frames = []
kalman_params = []
for symbol, values, estimates in kalman_walks:
    sym_dates = kalman_dates[symbol]
    moving_average = (
        pl.Series(np.log(prices.filter(pl.col("symbol") == symbol).sort("timestamp")["close"]))
        .rolling_mean(KALMAN_TREND_WINDOW, min_samples=1)
        .to_numpy()
    )
    kalman_params.extend(estimates)
    kalman_frames.append(
        pl.DataFrame(
            {
                "timestamp": sym_dates,
                "symbol": symbol,
                "kalman_trend": values[:, 0] - moving_average,
                "kalman_slope": values[:, 1],
                "kalman_slope_zscore": values[:, 2],
                "kalman_innovation": values[:, 3],
                "kalman_smoothness": values[:, 4],
            }
        )
    )

kalman_df = (
    pl.concat(kalman_frames)
    .filter(pl.col("kalman_slope").is_not_nan())
    .sort(["symbol", "timestamp"])
)
# 显示文字：状态空间特征：`{len(kalman_df):,}` 行，`{n_symbols}` 个货币对，`{len(kalman_params):,}` 次估计
print(
    f"\nState-space features: {len(kalman_df):,} rows, {n_symbols} pairs, "
    f"{len(kalman_params):,} estimates"
)

# %% [markdown] tags=[]
# **实际执行本节依赖的三项检查。** 任何一项检查失败都会中止笔记本，避免留下貌似合理的数字。
#
# *每个特征值所用参数的估计数据都截止于该值对应的交易日之前。* 本节正是为了保证这一点，而原先逐折冻结参数的做法违反了这一要求。`refit_boundaries` 返回递推实际使用的 `(fit_end, emit_end)` 索引对，每个输出值的索引都必须大于或等于所属区块的 `fit_end`。这里检查的是估计计划，而非输出值，因此断言检验的是参数估计环节，而非递推环节。
#
# *明确报告预热期的覆盖范围。* 每个货币对最初的 `KALMAN_BURNIN` 个交易日没有特征值。代码单元会指出具体是哪些交易日，以及它们占最早窗口训练行数的比例。
#
# *仅向前递推。* `kalman_local_linear` 是一个递推过程，因此它为交易日 `i` 给出的值，在删除 `i` 之后的观测时必须保持不变。正如第 2 节所说，仅从输出数字看不出这个区别，因为反向计算也会得到形状和取值范围相同的列。截断检验使用留出集之前的序列，与其他各代码单元读取数据时遵循的边界一致。

# %% tags=[]
for symbol, values, _ in kalman_walks:
    n_obs = len(kalman_dates[symbol])
    covered = np.zeros(n_obs, dtype=bool)
    for fit_end, emit_end in refit_boundaries(n_obs, KALMAN_BURNIN, KALMAN_REFIT_EVERY):
        covered[fit_end:emit_end] = True
    emitted = ~np.isnan(values[:, 0])
    assert not (emitted & ~covered).any(), (
        f"{symbol}: a value was emitted at an index no estimation block speaks for"
    )
    assert not emitted[:KALMAN_BURNIN].any(), (
        f"{symbol}: a value was emitted inside the burn-in, before any estimate existed"
    )

_first_valued = kalman_df["timestamp"].min()
_oldest = min(folds, key=lambda f: f["train_start"])
_burnt = sum(_oldest["train_start"] <= d < _first_valued for d in all_dates)
# 显示文字：在全部 `{len(SYMBOLS)}` 个货币对中，每个状态空间特征值的索引都位于相应参数估计区块的结束边界或其后。
print(
    f"Every state-space value sits at or after the end of the block that estimated it, "
    f"across {len(SYMBOLS)} pairs."
)
# 显示文字：预热期：首个特征值对应的日期为 `{_first_valued}`，因此最早的窗口 `{_oldest['fold']}` 损失了 `{_burnt}` 个训练交易日（共 `{_oldest['n_train']}` 个，占 `{_burnt / _oldest['n_train']:.0%}`），而 `{_oldest['n_val']}` 个验证交易日均未损失。
print(
    f"Burn-in: the first value is dated {_first_valued}, so the oldest window "
    f"{_oldest['fold']} loses {_burnt} of its {_oldest['n_train']} training sessions "
    f"({_burnt / _oldest['n_train']:.0%}) and none of its {_oldest['n_val']} validation "
    f"sessions."
)
assert _first_valued < min(f["val_start"] for f in folds), (
    "the burn-in reaches into a validation window, so the screen in section 10 would run "
    "on sessions this feature never valued"
)

# %% tags=[]
seal_prices = np.log(
    prices.filter((pl.col("symbol") == SYMBOLS[0]) & (pl.col("timestamp") < HOLDOUT_START))
    .sort("timestamp")["close"]
    .to_numpy()
)
cut = len(seal_prices) // 2
full_run = kalman_local_linear(seal_prices)
prefix_run = kalman_local_linear(seal_prices[:cut])
kalman_drift = max(
    float(np.abs(full_run[k][:cut] - prefix_run[k]).max()) for k in ("level", "slope", "innovation")
)
assert kalman_drift < 1e-10, f"Kalman state moved by {kalman_drift:.2e} - not a forward filter"
# 显示文字：删除 `{SYMBOLS[0]}` 最后的 `{len(seal_prices) - cut}` 个观测后，前 `{cut}` 个滤波状态的最大变化量为 `{kalman_drift:.2e}`
print(
    f"Deleting the last {len(seal_prices) - cut} observations of {SYMBOLS[0]} moves the "
    f"first {cut} filtered states by {kalman_drift:.2e}"
)

# %% [markdown] tags=[]
# <a id="5-when-the-dollar-is-calm-and-when-it-is-turbulent"></a>
#
# ## 5. 美元何时平静，何时动荡
#
# 第二个模型关注整个市场，而非单一货币对。汇率波动往往成段出现：美元可能连续数月走势平稳、波幅很小，随后经历一段动荡期，又恢复平静。**隐马尔可夫模型**是描述这一现象的标准方法。它假设市场始终处于少数几个不可观测状态之一，各状态产生的观测各有其均值和方差，并且每个状态都以固定的概率延续到下一个交易日。这里设定两个状态，拟合后将其排序，把方差较大的状态称为动荡状态。拟合本身不提供这一命名规则，因为每次返回的两个状态都没有固定顺序。
#
# 模型不直接判定市场处于哪个状态，而是根据截至每个交易日当天的数据，计算该日处于动荡状态的概率。概率保留了模型的不确定性，硬标签则会丢失这一信息。
#
# 方差较大的状态只表示市场动荡。方差反映美元波动的幅度，不反映方向，因此无法据此识别投资者正在规避风险的状态。识别避险状态还需要知道美元的变动方向，而模型没有得到这项信息。

# %% [markdown] tags=[]
# 模型读取一条序列，即对报价一侧为美元的七个货币对计算的平均美元收益率。这七个货币对就是标的池表中的美元货币对。求平均前必须统一正负号，因为 `USD_JPY` 上涨与 `EUR_USD` 上涨代表美元朝相反方向变动。两个方向的货币对都从已声明的标的池推导，无须在此逐一列出，因此标的池变动时，不会悄然漏掉本应计入平均值的货币对。

# %% tags=[]
USD_LONG = [s for s in SYMBOLS if s.startswith("USD_")]
USD_SHORT = [s for s in SYMBOLS if s.endswith("_USD")]
# 显示文字：美元因子的构成：多头 `{USD_LONG}`，空头 `{USD_SHORT}`
print(f"USD factor legs: long {USD_LONG}, short {USD_SHORT}")

daily_rets = prices.with_columns(
    (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("ret")
).drop_nulls(subset=["ret"])

usd_rets = daily_rets.filter(pl.col("symbol").is_in(USD_LONG + USD_SHORT)).with_columns(
    pl.when(pl.col("symbol").is_in(USD_LONG))
    .then(pl.col("ret"))
    .otherwise(-pl.col("ret"))
    .alias("usd_ret")
)

usd_daily = (
    usd_rets.group_by("timestamp").agg(pl.col("usd_ret").mean().alias("usd_ret")).sort("timestamp")
)

# %% [markdown] tags=[]
# 模型在每个交易日接收两个数值，而非一个：平均美元收益率，以及按上文确定的窗口计算的该收益率的滚动标准差。如果只使用收益率，模型只能根据各交易日收益率的离散程度区分状态。滚动标准差直接给出了近期的波动幅度，而这正是两个状态的区别所在。

# %% tags=[]
usd_daily = usd_daily.with_columns(pl.col("usd_ret").rolling_std(USD_VOL_WINDOW).alias(USD_VOL_COL))

# 显示文字：美元因子序列：`{len(usd_daily):,}` 个日期
print(f"USD factor series: {len(usd_daily):,} dates")

# %% [markdown] tags=[]
# <a id="reading-the-model-forward"></a>
#
# ### 用前向递推计算状态概率
#
# 库自带的 `predict_proba` 回答的正是第 2 节指出其结果不可用的那个问题：它给出的是以*整条*序列为条件的各状态概率，其中包含后续交易日。若只以截至待评估交易日当天的数据为条件，就要通过前向递推计算概率，这一递推由 `case_studies.utils.temporal.filtered_state_probs` 实现。本书有六个笔记本需要同一套递推，而且实现中调用了一个不属于公共接口的库方法，因此这里直接导入，只需在一处维护这一细节，无须在六处分别实现。


# %% [markdown] tags=[]
# 期望最大化算法会朝最接近起点的最优点迭代，因此要从多个起点重复拟合，保留似然最高的结果。如果最后一步使似然*下降*，则该次拟合尚未收敛，应予以丢弃，不能悄然采用。
#
# 仅固定起点还不足以复现拟合结果。特征文件由其数值的摘要标识，因此这种差异很重要。各状态的初始均值来自对训练样本的 k-means 聚类，而 k-means 会对样本并行求和。浮点加法不满足结合律，因此求和结果取决于计算任务如何分配到各个处理器线程，期望最大化算法又会把这种差异传递到转移矩阵以及模型给出的每一个概率。随机种子只能固定抽取哪些起点，不能固定算术运算的调度顺序。将拟合限制在单个线程上，也就固定了运算顺序。这里的序列只有一列日度数据，因此耗时仅为数秒。对本笔记本的拟合独立运行三次，实测发现：使用默认线程池时，每次得到的转移矩阵都不同；限制为单线程后，每次结果完全相同。另外两个模型也经过同样的检查，其结果本来就能在多次运行中复现。


# %% tags=[]
def fit_best_hmm(X_train: np.ndarray) -> tuple[GaussianHMM, float, int]:
    # 中文说明
    # 仅用训练数据拟合 HMM，返回稳定拟合结果中似然最高的一个。
    """Return the highest-likelihood stable training-only HMM fit."""
    best_ll = -np.inf
    best_model = None
    unstable = 0
    for seed in range(N_HMM_RESTARTS):
        try:
            with threadpool_limits(limits=1):
                model = GaussianHMM(
                    n_components=HMM_N_STATES,
                    covariance_type="full",
                    n_iter=100,
                    random_state=seed,
                    tol=1e-4,
                ).fit(X_train)
            history = list(model.monitor_.history)
            final_delta = history[-1] - history[-2] if len(history) >= 2 else 0.0
            # 按当前迭代的似然大小设置相对阈值：若使用以 nat 为单位的绝对阈值，
            # 最优点附近正常的浮点波动也会被判为异常；在这样的似然量级下，
            # 每次重新初始化的拟合结果都会被丢弃。
            scale = max(abs(history[-2]) if len(history) >= 2 else 1.0, 1.0)
            if final_delta < -HMM_STABILITY_REL_TOL * scale:
                unstable += 1
                continue
            score = model.score(X_train)
            if np.isfinite(score) and score > best_ll:
                best_ll, best_model = score, model
        except Exception:
            continue
    if best_model is None:
        raise RuntimeError("No stable HMM fit")
    return best_model, best_ll, unstable


# %% [markdown] tags=[]
# 模型输出两列。`hmm_regime_prob_high_vol` 是该交易日处于较高方差状态的概率，`hmm_regime_transition_5d` 是这一概率相对五个交易日前的变化量，由此将概率水平转化为市场状态变化的度量。
#
# 只有第一列通过拟合得到。五个交易日的差分直接由输出概率计算，无须估计参数，因此在递推结束后对整列计算一次即可。如果没有五个交易日前的概率可供相减，差分就记为空值，而非零。面板中已有一些行因为概率未变而差分确实为零，若也将缺失的差分写成零，两种情况就无法区分。
#
# 如果差分跨过一次重新拟合，两端的概率就来自不同时点估计的两组参数。这符合实际运行的情况：在模型更新当天，观察这一特征就会看到这样的变化。之所以要指出这一点，是因为只有在这里，列中的跳变才可能源于市场变动以外的因素。


# %% tags=[]
def hmm_fit(train: np.ndarray) -> tuple[GaussianHMM, np.ndarray, float, int]:
    # 中文说明
    # 在一个窗口内估计马尔可夫链，并按拟合得到的方差对状态排序。
    """Estimate the chain on one window, and order its states by fitted variance."""
    model, score, unstable = fit_best_hmm(train)
    return model, sort_states_by_variance(model), score, unstable


def hmm_apply(fitted: tuple, prefix: np.ndarray) -> np.ndarray:
    # 中文说明
    # 通过前向递推，计算序列前缀每一行的 P(较高方差状态)。
    """P(higher-variance state) at every row of a prefix, by forward recursion."""
    model, order, _, _ = fitted
    return filtered_state_probs(model, prefix)[:, order[1]].reshape(-1, 1)


# %% [markdown] tags=[]
# <a id="why-the-model-reads-percent-and-not-decimals"></a>
#
# ### 为什么模型使用百分数而非小数
#
# 传给模型的序列先乘以 100，这样，百分之零点几的美元变动在输入时就是接近一的数，而非接近千分之一的数。原因与市场无关，而在于 `GaussianHMM` 内部的两个常数：两者都会给状态方差加上固定的量，都不会随输入数据的尺度调整。
#
# - `min_covar` 加在拟合*开始*时使用的协方差上，因此它决定搜索从哪里开始，不决定搜索最终停在哪里。它并非拟合值的下限。
# - `covars_prior` 在拟合的每一步都要除以当前归入该状态的观测数，再加到方差上。这会抬高各状态的方差估计值，归入该状态的观测越多，增量就越小。
#
# 两个默认值都是按量级为一的数据设定的。外汇日收益率比这个量级低三个数量级，其方差低五个数量级，因此方差比两个常数都小。如果使用小数收益率，拟合所用的初始协方差将基本由第一个常数决定，几乎无法反映数据本身，而第二个常数会明显抬高最终的方差估计值。将序列乘以 100，方差就会乘以 10,000，落入设定这两个默认值时所针对的范围。
#
# 下面的代码单元直接在这两个常数所作用的序列上衡量它们各自的影响。

# %% tags=[]
HMM_SCALE = 100.0  # 小数收益率 -> 百分数，使两个固定常数相对较小
HMM_MIN_COVAR = GaussianHMM().min_covar  # 加到初始协方差上
HMM_COVARS_PRIOR = GaussianHMM().covars_prior  # 在拟合的每一步都加上

# %% [markdown] tags=[]
# 递推遍历整条序列，包括留出集中的交易日，因为留出集的每个交易日都需要一个特征值。不能使用留出集数据的是*参数估计*环节。这由 `freeze_after` 控制，无须截断输入：越过留出集开始前的最后一个交易日后，递推便停止重新估计，继续使用最近一次拟合的结果。
#
# 下方打印的方差仅用留出集之前的数据计算。整个缩放理由都建立在这项测量之上。只要在选取常数时参考了留出集，无论其他代码怎么写，这个常数就属于用留出集估计的参数。

# %% tags=[]
full_usd = usd_daily.drop_nulls(subset=["usd_ret", USD_VOL_COL])
usd_dates = full_usd["timestamp"].to_list()
usd_arr = full_usd.select(["usd_ret", USD_VOL_COL]).to_numpy() * HMM_SCALE
HMM_FROZEN_AFTER = sum(d < HOLDOUT_START for d in usd_dates)
_native = (
    full_usd.filter(pl.col("timestamp") < HOLDOUT_START).select(["usd_ret", USD_VOL_COL]).to_numpy()
)
assert len(_native) == HMM_FROZEN_AFTER, (
    "the pre-holdout prefix and the freeze index disagree, so the walk would re-estimate "
    "on a session the scaling measurement excludes"
)
# 显示文字：美元序列：`{len(usd_dates):,}` 个交易日，从 `{usd_dates[0]}` 到 `{usd_dates[-1]}`；参数在留出集开始前的最后一个交易日 `{usd_dates[HMM_FROZEN_AFTER - 1]}` 之后冻结
print(
    f"USD series: {len(usd_dates):,} sessions, {usd_dates[0]} to {usd_dates[-1]}; "
    f"parameters frozen after {usd_dates[HMM_FROZEN_AFTER - 1]}, the last before the holdout"
)

# %% [markdown] tags=[]
# 两项比较都以模型实际读取的收益率列的方差为基准。第二个常数要除以归入某一状态的观测数，因此只要假设拟合样本均分给两个状态，就能估算这一项的数量级，无须重新拟合。

# %% tags=[]
native_var = float(_native[:, 0].var())
scaled_var = float((_native[:, 0] * HMM_SCALE).var())
obs_per_state = len(_native) / HMM_N_STATES
prior_term = HMM_COVARS_PRIOR / obs_per_state

# 显示文字：美元收益率方差          原始尺度 `{native_var:.3e}`   缩放后 `{scaled_var:.3e}`
print(f"USD return variance          native {native_var:.3e}   scaled {scaled_var:.3e}")
# 显示文字：每个状态的观测数约为    `{obs_per_state:,.0f}`
print(f"Observations per state, approx.    {obs_per_state:,.0f}")
# 显示文字：拟合开始时，直接将 min_covar 加到协方差上：
print("\nAt the start, min_covar added straight to the covariance:")
# 显示文字：min_covar `{HMM_MIN_COVAR:.1e}` / 方差   原始尺度 `{HMM_MIN_COVAR / native_var:9.1f}`x   缩放后 `{HMM_MIN_COVAR / scaled_var:.4f}`x
print(
    f"  min_covar {HMM_MIN_COVAR:.1e} / variance   native {HMM_MIN_COVAR / native_var:9.1f}x"
    f"   scaled {HMM_MIN_COVAR / scaled_var:.4f}x"
)
# 显示文字：每一步都将 covars_prior 均摊到该状态的各个观测上：
print("\nAt every step, covars_prior spread over a state's observations:")
# 显示文字：先验项 `{prior_term:.2e}`          原始尺度下方差增至 `{1 + prior_term / native_var:.3f}`x   缩放后方差增至 `{1 + prior_term / scaled_var:.3f}`x
print(
    f"  prior term {prior_term:.2e}          native inflates "
    f"{1 + prior_term / native_var:.3f}x   scaled inflates {1 + prior_term / scaled_var:.3f}x"
)

# %% [markdown] tags=[]
# 沿整条序列向前递推一次，循环会记录有多少次重新初始化的拟合结果不得不丢弃，以及每次估计得到的转移矩阵。这里只有一条市场整体序列，因此只需递推一次，无须对每个货币对分别递推。

# %% tags=[]
hmm_estimates = []
unstable_hmm_fits = 0


def _hmm_recording_fit(train: np.ndarray) -> tuple:
    # 中文说明
    # 对一个区块进行估计并记录结果，供稳定性图使用。
    """Estimate one block and record what came out of it, for the stability panel."""
    global unstable_hmm_fits
    fitted = hmm_fit(train)
    model, order, score, unstable = fitted
    unstable_hmm_fits += unstable
    transition = model.transmat_[np.ix_(order, order)]
    hmm_estimates.append(
        {
            "fit_end": int(len(train)),
            "fit_through": usd_dates[len(train) - 1],
            "persist_low_vol": float(transition[0, 0]),
            "persist_high_vol": float(transition[1, 1]),
            "log_likelihood": float(score),
            "model": model,
            "order": order,
        }
    )
    return fitted


hmm_values = walk_forward_feature(
    usd_arr,
    timestamps=full_usd["timestamp"],
    burnin=HMM_BURNIN,
    refit_every=HMM_REFIT_EVERY,
    fit=_hmm_recording_fit,
    apply=hmm_apply,
    n_features=1,
    freeze_after=HMM_FROZEN_AFTER,
)
# 显示文字：市场状态马尔可夫链共估计 `{len(hmm_estimates)}` 次；因结果不稳定而排除的重新初始化次数：`{unstable_hmm_fits}`
print(
    f"Regime chain estimated {len(hmm_estimates)} times; unstable restarts excluded: {unstable_hmm_fits}"
)

# %% [markdown] tags=[]
# 下面的矩阵来自递推过程中的**首次**估计。这次拟合只使用预热期数据，因此对应本次运行中最早的窗口。这里显式选取首次估计，而非直接取循环结束时的结果，因为最后一次估计会沿用至整个留出集，描述的是最近的历史，与正文讨论的时期不同。
#
# 每一行对应当前交易日的起始状态，各列给出下一交易日处于相应状态的概率，因此对角线表示各状态延续到下一日的概率。若某状态以概率 $p$ 延续，则平均持续 $1/(1-p)$ 个交易日。最后一列给出的就是这个时长，比概率本身更直观。

# %% tags=[]
_first_estimate = hmm_estimates[0]
trans = _first_estimate["model"].transmat_[
    np.ix_(_first_estimate["order"], _first_estimate["order"])
]
transition_table = pl.DataFrame(
    {
        "from_state": ["low_vol", "high_vol"],
        "to_low_vol": [trans[0, 0], trans[1, 0]],
        "to_high_vol": [trans[0, 1], trans[1, 1]],
        "expected_sessions": [1.0 / (1.0 - trans[0, 0]), 1.0 / (1.0 - trans[1, 1])],
    }
)
# 显示文字：首次估计的转移矩阵，拟合数据截至 `{_first_estimate['fit_through']}`，各状态按方差排序：
print(
    f"Transition matrix of the first estimate, fitted through "
    f"{_first_estimate['fit_through']}, states ordered by variance:"
)
transition_table

# %% [markdown] tags=[]
# 如本节所述，这里直接对输出的概率列计算五个交易日的差分。最初五个已有概率值的交易日都没有五个交易日前的概率可供相减，因此 `shift(5)` 会将这些交易日的差分留为空值，整个预热期也始终为空值。

# %% tags=[]
hmm_df = (
    pl.DataFrame(
        {
            "timestamp": usd_dates,
            "hmm_regime_prob_high_vol": hmm_values[:, 0],
        }
    )
    .filter(pl.col("hmm_regime_prob_high_vol").is_not_nan())
    .sort("timestamp")
    .with_columns(
        (pl.col("hmm_regime_prob_high_vol") - pl.col("hmm_regime_prob_high_vol").shift(5)).alias(
            "hmm_regime_transition_5d"
        )
    )
)
# 显示文字：市场状态特征：`{len(hmm_df):,}` 个交易日，自 `{hmm_df['timestamp'].min()}` 起
print(f"Regime features: {len(hmm_df):,} sessions, {hmm_df['timestamp'].min()} onward")

# %% [markdown] tags=[]
# **对本节的输出执行三项检查。** 先检查估计计划，再报告预热期，最后进行截断检验。前向递推由我们自行实现，没有直接调用库函数，因此只能靠截断检验确认得到的是前向概率。如果算成以整条序列为条件的概率，每个较早的值都会包含其后所有交易日的信息。

# %% tags=[]
_covered = np.zeros(len(usd_dates), dtype=bool)
for fit_end, emit_end in refit_boundaries(len(usd_dates), HMM_BURNIN, HMM_REFIT_EVERY):
    _covered[fit_end:emit_end] = True
_emitted = ~np.isnan(hmm_values[:, 0])
assert not (_emitted & ~_covered).any(), (
    "a regime probability was emitted at an index no estimation block speaks for"
)
assert not _emitted[:HMM_BURNIN].any(), (
    "a regime probability was emitted inside the burn-in, before any estimate existed"
)
assert all(e["fit_through"] < HOLDOUT_START for e in hmm_estimates), (
    "an estimate read a holdout session, so `freeze_after` did not bind"
)
assert hmm_df["timestamp"].max() >= HOLDOUT_START, (
    "the walk emitted nothing inside the holdout, which is the vintage a holdout evaluation reads"
)

_first_regime = hmm_df["timestamp"].min()
_burnt_regime = sum(_oldest["train_start"] <= d < _first_regime for d in usd_dates)
# 显示文字：每个市场状态概率都对应于相应参数估计区块的结束边界或其后的交易日。共进行了 `{len(hmm_estimates)}` 次估计，最后一次所用数据截至 `{hmm_estimates[-1]['fit_through']}`，早于留出集的起始日期 `{HOLDOUT_START}`。
print(
    f"Every regime probability sits at or after the end of the block that estimated it, "
    f"and the last of the {len(hmm_estimates)} estimates reads through "
    f"{hmm_estimates[-1]['fit_through']}, before the holdout opens {HOLDOUT_START}."
)
# 显示文字：预热期：首个特征值对应的日期为 `{_first_regime}`，因此最早的窗口 `{_oldest['fold']}` 在训练期损失了 `{_burnt_regime}` 个美元因子交易日（共 `{sum((_oldest['train_start'] <= d <= _oldest['train_end'] for d in usd_dates))}` 个），验证期没有损失任何交易日。
print(
    f"Burn-in: the first value is dated {_first_regime}, so the oldest window "
    f"{_oldest['fold']} loses {_burnt_regime} of the {sum(_oldest['train_start'] <= d <= _oldest['train_end'] for d in usd_dates)} "
    f"dollar-factor sessions in its training window, and none in its validation window."
)
assert _first_regime < min(f["val_start"] for f in folds), (
    "the regime burn-in reaches into a validation window"
)

# %% tags=[]
seal_obs = usd_arr[:HMM_BURNIN]
seal_model, _, _ = fit_best_hmm(seal_obs)
cut = len(seal_obs) // 2
hmm_drift = float(
    np.abs(
        filtered_state_probs(seal_model, seal_obs)[:cut]
        - filtered_state_probs(seal_model, seal_obs[:cut])
    ).max()
)
assert hmm_drift < 1e-10, f"filtered probabilities moved by {hmm_drift:.2e} - not filtered"
# 显示文字：删除预热窗口最后的 `{len(seal_obs) - cut}` 个观测后，前 `{cut}` 个概率的最大变化量为 `{hmm_drift:.2e}`
print(
    f"Deleting the last {len(seal_obs) - cut} observations of the burn-in window moves the "
    f"first {cut} probabilities by {hmm_drift:.2e}"
)

# %% [markdown] tags=[]
# <a id="6-what-the-return-model-did-not-see-coming"></a>
#
# ## 6. 收益率模型未能预见的变动
#
# 第三个模型在三个模型中最简单，输出也最直接。对一个货币对的日收益率拟合 ARIMA(1,0,1)，意味着当日收益率一部分可由昨日收益率预测，另一部分可由昨日预测误差预测。模型含一个自回归项和一个移动平均项，这是该模型族所提供的最短记忆。汇率日收益率几乎不可预测，因此这样的拟合能解释的变动很少，而这正是用意所在：我们要保留的特征不是预测值，而是**预测未能捕捉到的变动**。预测误差大，表示该交易日的走势与近期表现不同，这与收益率大是两回事。
#
# 模型输出三列：预测值、预测误差，以及用*估计窗口*内误差的标准差去除该误差所得的值。这样就能比较波动平缓和波动剧烈的货币对。这个标准差随系数一同更新、保存，两者使用的数据也截止于同一时点。
#
# 当递推延伸到系数估计窗口之外时，拟合所得的系数必须保持不变。调用 `arima_one_step_forecast` 可以保证这一点：每得到一个新观测，状态递推就向前一步，而系数始终保持拟合时的取值。这里与 cme_futures 共用同一实现，因为两处都需要这项保证，另写一份只能寄望于两份实现恰好一致。
#
# 这一保证仍取决于底层库的行为，因此下面的检查绕过辅助函数，直接使用 `statsmodels` 逐元素核对参数向量。如果通过待检的辅助函数来验证它自身，检验就只是自我印证；这里需要一个独立的判定基准。这也解释了为什么下面的代码单元可以直接调用 `ARIMA(` 而不违反只用一个滤波实现的规则：该单元不输出任何特征值。


# %% tags=[]
def arima_fit(train: np.ndarray) -> dict:
    # 中文说明
    # 在一个窗口内估计系数，并计算该窗口内预测误差的标准差。
    """Estimate the coefficients on one window, and the spread of its own errors."""
    fitted = ARIMA(train[:, 0], order=ARIMA_ORDER).fit()
    return {"fit": fitted, "resid_std": float(np.std(fitted.resid)) + 1e-10}


def arima_apply(fitted: dict, prefix: np.ndarray) -> np.ndarray:
    # 中文说明
    # 对序列前缀逐步作单步预测，同时给出估计窗口内预测误差的标准差。
    """One-step forecasts over a prefix, with the estimation window's error spread."""
    predicted = arima_one_step_forecast(fitted["fit"], prefix[:, 0])
    return np.column_stack([predicted, np.full(len(prefix), fitted["resid_std"])])


# %% [markdown] tags=[]
# 对每个货币对的完整收益率序列向前递推一次。与状态空间模型一样，每个区块都从序列起点开始递推，只保留该区块自身的数据行，因为状态空间递推没有合理的中途重启点。与第 4 节的 Nelder-Mead 搜索相比，ARIMA 拟合的计算开销很小，因此直接在当前进程中运行，无须使用进程池。


# %% tags=[]
arima_frames = []
for symbol in SYMBOLS:
    sym_data = prices.filter(pl.col("symbol") == symbol).sort("timestamp")
    sym_dates = sym_data["timestamp"].to_list()
    sym_close = sym_data["close"].to_numpy()
    # 计算当日收益率需要前一交易日的价格，因此收益率序列比价格序列少一个观测，起点也晚一个交易日。
    sym_rets = np.diff(sym_close) / sym_close[:-1]
    ret_dates = sym_dates[1:]
    try:
        values = walk_forward_feature(
            sym_rets.reshape(-1, 1),
            timestamps=np.asarray(ret_dates),
            burnin=ARIMA_BURNIN,
            refit_every=ARIMA_REFIT_EVERY,
            fit=arima_fit,
            apply=arima_apply,
            n_features=2,
            freeze_after=sum(d < HOLDOUT_START for d in ret_dates),
        )
    except Exception as exc:
        raise RuntimeError(f"ARIMA walk failed for {symbol}") from exc
    residual = sym_rets - values[:, 0]
    arima_frames.append(
        pl.DataFrame(
            {
                "timestamp": ret_dates,
                "symbol": symbol,
                "arima_forecast": values[:, 0],
                "arima_residual": residual,
                "arima_residual_zscore": residual / values[:, 1],
            }
        )
    )

arima_df = (
    pl.concat(arima_frames)
    .filter(pl.col("arima_forecast").is_not_nan())
    .sort(["symbol", "timestamp"])
)
# 显示文字：收益率模型特征：共 `{len(arima_df):,}` 行，涵盖 `{n_symbols}` 个货币对
print(f"\nReturn-model features: {len(arima_df):,} rows across {n_symbols} pairs")

# %% [markdown] tags=[]
# **除相同的三项检查外，本节还需要一项专门检查。** 估计计划、预热期和截断检验与前文一样。在这些检查之间，还要验证本模型特有的一项行为：`apply(..., refit=False)` 会延续递推，而不会重新估计参数。仅靠截断检验无法发现重新拟合，因为即使模型在较长的序列上重新估计过，它仍然可以沿该序列向前递推。因此，还要逐元素比较两个参数向量。

# %% tags=[]
_arima_ret_dates = (
    prices.filter(pl.col("symbol") == SYMBOLS[0]).sort("timestamp")["timestamp"].to_list()[1:]
)
_covered = np.zeros(len(_arima_ret_dates), dtype=bool)
for fit_end, emit_end in refit_boundaries(len(_arima_ret_dates), ARIMA_BURNIN, ARIMA_REFIT_EVERY):
    _covered[fit_end:emit_end] = True
_valued_dates = set(arima_df.filter(pl.col("symbol") == SYMBOLS[0])["timestamp"].to_list())
assert not any(
    d in _valued_dates
    for d, is_covered in zip(_arima_ret_dates, _covered, strict=True)
    if not is_covered
), f"{SYMBOLS[0]}: a forecast was emitted at a session no estimation block speaks for"

_first_arima = arima_df["timestamp"].min()
_burnt_arima = sum(_oldest["train_start"] <= d < _first_arima for d in all_dates)
# 显示文字：每个预测值都对应于相应参数估计区块的结束边界或其后的交易日。预热期：首个预测值对应的日期为 `{_first_arima}`，因此最早的窗口 `{_oldest['fold']}` 损失了 `{_burnt_arima}` 个训练交易日（共 `{_oldest['n_train']}` 个），验证交易日则无一损失。
print(
    f"Every forecast sits at or after the end of the block that estimated it. Burn-in: the "
    f"first value is dated {_first_arima}, so the oldest window {_oldest['fold']} loses "
    f"{_burnt_arima} of its {_oldest['n_train']} training sessions and none of its "
    f"validation sessions."
)
assert _first_arima < min(f["val_start"] for f in folds), (
    "the return-model burn-in reaches into a validation window"
)

# %% tags=[]
seal_data = prices.filter(
    (pl.col("symbol") == SYMBOLS[0]) & (pl.col("timestamp") < HOLDOUT_START)
).sort("timestamp")
seal_close = seal_data["close"].to_numpy()
seal_rets = np.diff(seal_close) / seal_close[:-1]
seal_fit = ARIMA(seal_rets[:ARIMA_BURNIN], order=ARIMA_ORDER).fit()
seal_applied = seal_fit.apply(seal_rets, refit=False)
param_drift = float(np.abs(np.asarray(seal_fit.params) - np.asarray(seal_applied.params)).max())
assert param_drift == 0.0, f"apply() re-estimated: parameters moved by {param_drift:.2e}"

seal_cut = len(seal_rets) // 2
full_pred = np.asarray(seal_applied.predict(start=0, end=len(seal_rets) - 1))
prefix_pred = np.asarray(
    seal_fit.apply(seal_rets[:seal_cut], refit=False).predict(start=0, end=seal_cut - 1)
)
arima_drift = float(np.abs(full_pred[:seal_cut] - prefix_pred).max())
assert arima_drift < 1e-10, f"forecasts moved by {arima_drift:.2e} - not a forward pass"
# 显示文字：将 `{SYMBOLS[0]}` 的观测数从 `{ARIMA_BURNIN}` 增至 `{len(seal_rets)}` 后，拟合参数的最大变化量为 `{param_drift:.2e}`；删除最后 `{len(seal_rets) - seal_cut}` 个观测后，前 `{seal_cut}` 个预测值的最大变化量为 `{arima_drift:.2e}`
print(
    f"Extending {SYMBOLS[0]} from {ARIMA_BURNIN} to {len(seal_rets)} observations moves the "
    f"fitted parameters by {param_drift:.2e}, and deleting the last "
    f"{len(seal_rets) - seal_cut} of them moves the first {seal_cut} forecasts by "
    f"{arima_drift:.2e}"
)

# %% [markdown] tags=[]
# <a id="7-do-the-fitted-parameters-move-as-the-schedule-rolls"></a>
#
# ## 7. 随着定期重拟合，参数会变化吗？
#
# 按固定间隔重拟合是一项建模决策，这里检验它是否合适。状态空间模型和市场状态模型的估计窗口每次扩展一个季度，收益率模型的估计窗口每次扩展一个月。因此，相邻两次估计使用的数据几乎完全重合，参数理应缓慢变化。如果每次估计的参数都完全相同，说明重拟合没有带来收益，拟合一次就够了。如果参数大幅波动，说明依赖这些参数的特征在各区段中的含义不同，使用特征时就要留意这一点。
#
# 左图展示状态空间模型拟合出的三种噪声大小。每次估计都取各货币对的中位数，以免某个表现异常的货币对代表整个区段。纵轴采用对数刻度，因为在这个模型中，报价噪声、水平变动和斜率变动衡量的是不同的量，大小相差多个数量级。
#
# **先看观测噪声曲线。** 当它接近水平噪声时，模型能够按设计区分报价噪声与水平变动。当它降到实际上可以视为零时，说明似然搜索已将参数推到边界：$R$ 为零时，模型完全相信每个观测价格，因此估计的水平就是该价格，水平估计的不确定性也趋于零。`kalman_smoothness` 是这个不确定性的倒数，所以在这些区段中，它会达到由分母下限常数决定的饱和值。在同一区段内，这一列仍能给货币对排序，但不同区段的数值尺度并不统一，合并使用前需要了解这一点。
#
# 这是拟合本身的局限，估计过程仍遵守时间边界。即使搜索失败，它用到的也只是序列开头的一段历史数据，其截止日期早于随后应用估计结果的交易日。
#
# 右图展示美元的两种市场状态各自能持续多久。两种状态的自转移概率都很接近一，直接绘制会使两条曲线紧贴纵轴顶部，看不出差异。因此，图中绘制的是各自概率对应的预期持续时长 $1/(1-p_{\text{stay}})$。这也正是读者关心的量，`hmm_regime_transition_5d` 会随它而变化。
#
# 收益率模型按货币对分别重拟合，其两个系数在全市场层面没有可用同一坐标轴绘制的对应量，因此图中没有该模型的曲线。

# %% tags=[]
kalman_param_df = pl.DataFrame(kalman_params).with_columns(
    pl.col("fit_end").alias("estimate_through_index")
)
kalman_param_summary = (
    kalman_param_df.group_by("fit_end")
    .agg(
        pl.col("observation_noise").median().alias("observation_noise"),
        pl.col("level_noise").median().alias("level_noise"),
        pl.col("slope_noise").median().alias("slope_noise"),
        pl.len().alias("n_pairs"),
    )
    .sort("fit_end")
    .with_columns(
        pl.col("fit_end")
        .map_elements(lambda i: all_dates[min(int(i), len(all_dates)) - 1], return_dtype=pl.Date)
        .alias("fit_through")
    )
)
hmm_param_df = pl.DataFrame(
    [{k: v for k, v in e.items() if k not in ("model", "order")} for e in hmm_estimates]
).sort("fit_end")

# %% [markdown] tags=[]
# 观测噪声的变动幅度可以用一个数表示，无须读者对着跨度达二十个数量级的坐标轴自行估算。如果某个区段的 $R$ 中位数比所有区段中最大的中位数低了超过六个数量级，就判定该区段的观测噪声已塌缩。这一落差远超通常的区段间波动，两者不会混淆。最后一行量化了这种塌缩对使用该方差的特征有何影响。

# %% tags=[]
_r = kalman_param_summary["observation_noise"]
_zero_threshold = float(_r.max()) * 1e-6
_zeroed = kalman_param_summary.filter(pl.col("observation_noise") < _zero_threshold)
_intact = kalman_param_summary.filter(pl.col("observation_noise") >= _zero_threshold)
# 显示文字：`{len(kalman_param_summary)}` 次估计中，观测噪声 R 在各货币对上的中位数：
print(f"Observation noise R, median across pairs, over {len(kalman_param_summary)} estimates:")
# 显示文字：`{len(_intact)}` 次拟合正常的估计：`{_intact['observation_noise'].min():.2e}` 至 `{_intact['observation_noise'].max():.2e}`
print(
    f"  {len(_intact)} estimates fitting normally: "
    f"{_intact['observation_noise'].min():.2e} to {_intact['observation_noise'].max():.2e}"
)
if len(_zeroed):
    _drop = float(_intact["observation_noise"].min()) / float(_zeroed["observation_noise"].max())
    # 显示文字：`{len(_zeroed)}` 次估计中观测噪声降至零，首次出现在 `{_zeroed['fit_through'].min()}`，取值范围为 `{_zeroed['observation_noise'].min():.2e}` 至 `{_zeroed['observation_noise'].max():.2e}`
    print(
        f"  {len(_zeroed)} estimates where it went to zero, first "
        f"{_zeroed['fit_through'].min()}: {_zeroed['observation_noise'].min():.2e} to "
        f"{_zeroed['observation_noise'].max():.2e}"
    )
    # 显示文字：下降前后的比值为 `{_drop:.1e}`，相差 `{np.log10(_drop):.1f}` 个数量级
    print(f"  the fall is a factor of {_drop:.1e}, {np.log10(_drop):.1f} orders of magnitude")
# 显示文字：各次估计中，水平噪声的最大值与最小值之比为 `{float(kalman_param_summary['level_noise'].max() / kalman_param_summary['level_noise'].min()):.2f}`，斜率噪声的相应比值为 `{float(kalman_param_summary['slope_noise'].max() / kalman_param_summary['slope_noise'].min()):.1f}`
print(
    f"Level noise moves by a factor of "
    f"{float(kalman_param_summary['level_noise'].max() / kalman_param_summary['level_noise'].min()):.2f}"
    f" across estimates; slope noise by "
    f"{float(kalman_param_summary['slope_noise'].max() / kalman_param_summary['slope_noise'].min()):.1f}"
)

# %% tags=[]
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Fitted noise sizes", "Dollar-state run length"],
    horizontal_spacing=0.12,
)
for column, name, color in (
    ("observation_noise", "Observation noise R", COLORS["blue"]),
    ("level_noise", "Level noise", COLORS["amber"]),
    ("slope_noise", "Slope noise", COLORS["copper"]),
):
    fig.add_trace(
        go.Scatter(
            x=kalman_param_summary["fit_through"].to_list(),
            y=kalman_param_summary[column].to_list(),
            mode="lines",
            name=name,
            line={"color": color},
        ),
        row=1,
        col=1,
    )
# 两幅子图共用一个图例，因此市场状态曲线选用噪声曲线未使用的颜色。在同一图例中重复使用一种颜色，会让人以为画的是同一条序列。
for column, name, color in (
    ("persist_high_vol", "Turbulent state, run length", COLORS["negative"]),
    ("persist_low_vol", "Calm state, run length", COLORS["positive"]),
):
    fig.add_trace(
        go.Scatter(
            x=hmm_param_df["fit_through"].to_list(),
            y=(1.0 / (1.0 - hmm_param_df[column])).to_list(),
            mode="lines",
            name=name,
            line={"color": color, "dash": "dot"},
        ),
        row=1,
        col=2,
    )

# %% [markdown] tags=[]
# 两幅子图的单位不同，因此分别设置坐标轴。左图用十的幂标注刻度。plotly 默认使用国际单位制前缀，会把 $10^{-6}$ 写成“1u”，让人以为轴上带有单位，而这里的方差是无量纲的。

# %% tags=[]
# 显示文字：方差（对数刻度）
fig.update_yaxes(
    title_text="Variance (log scale)",
    type="log",
    exponentformat="power",
    row=1,
    col=1,
)
# 显示文字：预期持续时长（交易日）
fig.update_yaxes(title_text="Expected run length (sessions)", rangemode="tozero", row=1, col=2)
# 显示文字：估计所用的最后一个交易日
fig.update_xaxes(title_text="Last session behind the estimate", row=1, col=1)
fig.update_xaxes(title_text="Last session behind the estimate", row=1, col=2)
fig.update_layout(
    title=(
        "Every fitted parameter moves as the schedule rolls, one of them to zero"
        "<br><sup>Left: median across pairs of the three noise sizes, on a log axis."
        "<br>Right: one market-level estimate per refit, read as 1/(1 - p) sessions."
        "<br>Both panels are estimated parameters, not feature means.</sup>"
    ),
    height=460,
    margin={"t": 150},
)
# 显示文字：两幅子图的横轴均为每次估计所用的最后一个交易日，从 2012 年延伸至留出集起点。左图以对数刻度展示状态空间模型拟合出的三种噪声大小。水平噪声最大，曲线近乎水平。斜率噪声比它低多个数量级，也基本平稳。大多数估计的观测噪声接近水平噪声，但在搜索将观测噪声推至零的几次估计中，它下降了十个数量级以上。右图以交易日为单位，展示美元两种市场状态的预期持续时长。每次重拟合对应一个点，两条曲线均随估计窗口扩展而缓慢变化。
show_plotly_with_alt(
    fig,
    "Two panels against the last session behind each estimate, running from 2012 to the "
    "start of the holdout. On the left, the three fitted state-space noise sizes on a "
    "logarithmic axis: the level noise is the largest and holds a nearly flat line, the "
    "slope noise sits many orders below it and also holds, while the observation noise "
    "tracks near the level noise for most estimates and drops away by more than ten orders "
    "of magnitude on the ones where the search puts it at zero. On the right, the expected "
    "run length of each dollar-regime state in sessions, one point per refit, the two "
    "traces moving gradually as their estimation windows expand.",
)

# %% [markdown] tags=[]
# <a id="8-bring-the-three-sets-together"></a>
#
# ## 8. 合并三组特征
#
# 三个模型生成的数据框形状不同。状态空间模型和收益率模型按货币对分别拟合，因此每行以货币对和交易日为键。美元市场状态模型读取一条覆盖全市场的序列，因此每行不区分货币对，同一个交易日内，所有货币对都使用相同的两个特征值。与这张表连接时是多对一匹配，而两张按货币对拟合的表之间是一对一匹配。每次连接都声明预期的匹配关系，因此一旦上游数据形状变化导致关系不符，笔记本就会在这里停止，避免行数悄然成倍增加。
#
# 键仅由 `(timestamp, symbol)` 构成。在笔记本原先的做法中，键还包含第三列 `fold`，用来记录哪次拟合生成了该行，同一交易日在各折中的取值也不同。现在，每个值所用的参数由估计计划决定，不再受折的边界约束，因此每个货币对在每个交易日只有一个值，也就无须再用一列记录所属的折。

# %% tags=[]
temporal_df = kalman_df.sort(["symbol", "timestamp"])

if len(hmm_df) > 0:
    temporal_df = temporal_df.join(hmm_df, on="timestamp", how="left", validate="m:1")

if len(arima_df) > 0:
    temporal_df = temporal_df.join(arima_df, on=["symbol", "timestamp"], how="left", validate="1:1")

temporal_df = temporal_df.sort(["symbol", "timestamp"])

temporal_feature_cols = [c for c in temporal_df.columns if c not in {"timestamp", "symbol"}]
duplicate_keys = temporal_df.select(pl.struct("timestamp", "symbol").is_duplicated().sum()).item()
assert duplicate_keys == 0, f"Duplicate temporal keys: {duplicate_keys}"

# 显示文字：合并后的特征：`{len(temporal_df):,}` 行，`{len(temporal_feature_cols)}` 列
print(f"\nMerged features: {len(temporal_df):,} rows, {len(temporal_feature_cols)} columns")
# 显示文字：特征：`{temporal_feature_cols}`
print(f"Features: {temporal_feature_cols}")

# %% [markdown] tags=[]
# <a id="where-the-joins-left-a-gap"></a>
#
# ### 连接后哪些位置有缺口
#
# 上面的重复键检查能发现连接造成的行数倍增，却发现不了另一种相反的问题：左连接找不到匹配项时会写入空值，行数完全不变。因此，键仍然唯一，相应列在该行却已没有测量值。无论是否匹配，行数都相同，所以还需要单独检查。
#
# 这里有两处预期的缺口，都来自预热期。三个模型中，市场状态模型的预热期最长，需要美元因子的 504 个交易日，而该因子本身要等 21 个交易日的波动率窗口填满后才开始。因此，数据框开头的交易日有状态空间和收益率特征值，却没有市场状态特征值。收益率模型自身的预热期比状态空间模型短一个交易日，因为计算收益率需要前一个交易日的价格。我们保留这些行，统计并报告其数量，因为其中已有值的列仍可使用。
#
# 缺口是否重要，取决于它出现在哪里。所有这些缺口都位于面板开头，比最早的验证窗口早了好几年，所以每个验证行都必须具备全部特征值，下面的断言检查的正是这一点。如果验证行中出现空值，就说明连接键没有匹配上。这样的缺口看似来自预热期，却恰好落在第 11 节要评估的行中。

# %% tags=[]
IN_ANY_VALIDATION = pl.any_horizontal(
    [pl.col("timestamp").is_between(f["val_start"], f["val_end"], closed="both") for f in folds]
)
validation_rows = temporal_df.filter(IN_ANY_VALIDATION)
null_census = temporal_df.select(
    [pl.col(c).null_count().alias(c) for c in temporal_feature_cols]
).to_dicts()[0]
val_nulls = validation_rows.select(
    [pl.col(c).null_count().alias(c) for c in temporal_feature_cols]
).to_dicts()[0]

for column, n_null in null_census.items():
    if not n_null:
        continue
    missing = temporal_df.filter(pl.col(column).is_null())
    # 显示文字：`{column}`：空值 `{n_null:,}` 个，共 `{len(temporal_df):,}` 个值（`{n_null / len(temporal_df):.3%}`），涉及 `{missing['timestamp'].n_unique()}` 个交易日，从 `{missing['timestamp'].min()}` 至 `{missing['timestamp'].max()}`
    print(
        f"  {column}: {n_null:,} null of {len(temporal_df):,} "
        f"({n_null / len(temporal_df):.3%}), {missing['timestamp'].n_unique()} sessions, "
        f"{missing['timestamp'].min()} to {missing['timestamp'].max()}"
    )
assert not any(val_nulls.values()), (
    f"a validation row is missing a feature value: { {c: n for c, n in val_nulls.items() if n} }"
)
# 显示文字：无缺失值的列数：`{sum((1 for n in null_census.values() if not n))}`，总列数：`{len(temporal_feature_cols)}`。`{len(validation_rows):,}` 个验证行中的空值数：0
print(
    f"Columns fully populated: {sum(1 for n in null_census.values() if not n)} "
    f"of {len(temporal_feature_cols)}; "
    f"nulls in the {len(validation_rows):,} validation rows: 0"
)

# %% [markdown] tags=[]
# <a id="9-write-the-artifact"></a>
#
# ## 9. 写入特征文件
#
# 写入文件前要检查两项性质，都与键有关。
#
# 键为 `(timestamp, symbol)`，必须唯一，以免下游连接悄然造成行数倍增。文件中也不能有 `fold` 列。如果读取程序发现这一列，就会按折标记选行，而不按当前拟合所用标签的时间边界选行，回到本笔记本已经弃用的做法。因此，这里用断言实施检查。如果只在正文中说明，今后修改代码时即便重新引入了该列，也可能要等到下游连接使面板行数翻倍才会被发现。

# %% tags=[]
assert "fold" not in temporal_df.columns, (
    "the frame carries a fold column: a value here is bounded by the estimation schedule "
    "and not by a cross-validation window, so there is nothing for a fold id to record"
)
assert temporal_df.select(pl.struct("timestamp", "symbol").n_unique()).item() == len(temporal_df), (
    "the artifact is not one row per (timestamp, symbol)"
)
# 显示文字：特征文件：以 (timestamp, symbol) 为键，共 `{len(temporal_df):,}` 行，涵盖 `{temporal_df['symbol'].n_unique()}` 个货币对、`{temporal_df['timestamp'].n_unique():,}` 个交易日，日期从 `{temporal_df['timestamp'].min()}` 至 `{temporal_df['timestamp'].max()}`，无 fold 列。
print(
    f"Artifact: {len(temporal_df):,} rows on (timestamp, symbol), "
    f"{temporal_df['symbol'].n_unique()} pairs, {temporal_df['timestamp'].n_unique():,} "
    f"sessions from {temporal_df['timestamp'].min()} to {temporal_df['timestamp'].max()}, "
    f"no fold column."
)

# %% [markdown] tags=[]
# 写入 Parquet 文件时，还会在旁边写入一份简短记录，格式与 `03_financial_features` 为其特征矩阵写入的记录相同。记录中包含一个摘要，即根据文件内容计算出的短字符串。两个文件的值相同，所得字符串就相同，任何一个值发生变化，所得字符串也会不同。摘要根据特征值计算，而非根据原始文件字节计算。因此，重新运行笔记本若产生相同的数值，摘要便保持不变，拟合结果发生变化时，摘要也随之改变。
#
# 记录还注明了这些值的数据来源，这里只有价格文件。如果把标签文件也列入，就会记下一项并不存在的依赖。只有当标签文件决定折的边界、而折的边界又决定拟合范围时，拟合才依赖标签文件。本例的估计计划不读取任何标签。
#
# 一并写入记录的还有估计计划本身。读者需要了解这个计划，才能理解每个输出值的含义。

# %% tags=[]
output_path = FEATURES_DIR / "model_based.parquet"
ARTIFACT_KEY = ["timestamp", "symbol"]
# 从现有列推导特征列表，无须逐项列出。这样，检查所有声明的列是否都有值时，就不会漏掉上面新增的特征。
FEATURE_COLUMNS = [c for c in temporal_df.columns if c not in ARTIFACT_KEY]

FEATURES_DIR.mkdir(parents=True, exist_ok=True)
record = write_model_based(
    temporal_df,
    output_path,
    keys=ARTIFACT_KEY,
    feature_columns=FEATURE_COLUMNS,
    time_column="timestamp",
    fold_column=None,
    written_by="case_studies/fx_pairs/04_model_based_features.py",
    inputs={"load_fx_pairs:4h": value_digest(prices)},
    metadata={
        "estimation_schedule": [
            {
                "model": row["model"],
                "burnin": row["burnin"],
                "refit_every": row["refit_every"],
                "observations": row["observations"],
                "estimates": row["estimates"],
                "first_value": str(row["first_value"]),
                "frozen_from": str(row["frozen_from"]),
            }
            for row in schedule_summary
        ]
    },
)
print(f"Saved: {output_path.relative_to(CASE_DIR)}")
print(f"  Shape: {temporal_df.shape}")
print(f"  Digest: {record['digest']}")

# %% [markdown] tags=[]
# <a id="10-take-the-validation-rows-and-look-at-them"></a>
#
# ## 10. 取出并查看验证行
#
# 从这里开始，我们考察的都是本笔记本中各模型生成相应特征时未用于拟合的行。八个验证窗口首尾相接：窗口 7 的最后一个交易日正好是窗口 6 开始前的一个交易日。因此，取这些窗口的并集会得到一段连续的交易日，且没有哪个交易日被重复计算。下面的代码用断言检查这一点，而不把它当作假设。
#
# 训练行可以作为下游模型的拟合输入，但不能用作评判特征的证据，因为较晚的特征值所依据的估计使用过这些训练数据。由于所有验证窗口都在留出集之前结束，同一次截取也排除了留出集。
#
# 这里没有可供筛选的折标记。按原先的做法，本节必须取出各折各自的行再纵向拼接，因为同一交易日在每一折中都有不同的值，其中只有一个是样本外值。现在每个交易日只有一个值，且仅对在其参数估计完成之后才开始的窗口而言，该值才属于样本外。估计计划已经保证了这一点，因此只需按日期筛选。

# %% tags=[]
eval_features = validation_rows.sort(["timestamp", "symbol"])
eval_duplicates = eval_features.select(
    pl.struct("timestamp", "symbol").is_duplicated().sum()
).item()
assert eval_duplicates == 0, f"Overlapping validation features: {eval_duplicates}"
assert eval_features["timestamp"].max() < HOLDOUT_START, (
    "a validation row is dated inside the holdout"
)
# 显示文字：验证数据：`{len(eval_features):,}` 行，覆盖 `{eval_features['timestamp'].n_unique():,}` 个交易日，从 `{eval_features['timestamp'].min()}` 至 `{eval_features['timestamp'].max()}`
print(
    f"Validation rows: {len(eval_features):,} across {eval_features['timestamp'].n_unique():,} "
    f"sessions, {eval_features['timestamp'].min()} to {eval_features['timestamp'].max()}"
)

# %% [markdown] tags=[]
# <a id="what-the-regime-model-inferred-and-what-it-read"></a>
#
# ### 市场状态模型推断出了什么，又读取了什么
#
# 在评分之前，值得先把一个拟合量与推断它所用的序列放在一起看。上图绘制每个验证交易日处于动荡状态的概率，下图绘制模型读取的 21 个交易日美元波动率。两者的走势应该相近，但不会是同一条曲线。模型并非按波动率阈值划分状态，而是根据它对昨日市场状态的判断，推断在哪种状态下最有可能观测到当日的这两个数值。
#
# 点线标出向前推进过程中重拟合的位置。每两条点线之间的曲线都来自一次单独的估计，使用截至该段起点的全部历史数据。因此，如果曲线恰好在点线处跳变，反映的是相邻两次估计有分歧，而非市场发生变化。这一点只有本图能显示，第 7 节的稳定性图无法显示。这里的点线远多于原先各折之间的交接点，变化就在于此：模型过去每年更新一次，现在每季度更新一次。

# %% tags=[]
if "hmm_regime_prob_high_vol" in eval_features.columns:
    hmm_validation = (
        eval_features.select("timestamp", "hmm_regime_prob_high_vol")
        .unique("timestamp", keep="last")
        .sort("timestamp")
        .drop_nulls()
        .join(usd_daily.select("timestamp", USD_VOL_COL), on="timestamp", how="left")
    )
    high_vol_share = float((hmm_validation["hmm_regime_prob_high_vol"] >= 0.5).mean())
    # 显示文字：模型判定处于动荡状态的概率达到 0.5 或以上的验证交易日占 `{high_vol_share:.1%}`，验证交易日共 `{len(hmm_validation):,}` 个
    print(
        f"Validation sessions the model puts in the turbulent state with probability 0.5 "
        f"or more: {high_vol_share:.1%} of {len(hmm_validation):,}"
    )
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.62, 0.38],
        vertical_spacing=0.07,
    )
    fig.add_trace(
        go.Scatter(
            x=hmm_validation["timestamp"],
            y=hmm_validation["hmm_regime_prob_high_vol"],
            mode="lines",
            line={"color": COLORS["blue"], "width": 1.2},
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hmm_validation["timestamp"],
            y=(hmm_validation[USD_VOL_COL] * 100),
            mode="lines",
            line={"color": COLORS["copper"], "width": 1.2},
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color=COLORS["amber"], row=1, col=1)
    _shown = (hmm_validation["timestamp"].min(), hmm_validation["timestamp"].max())
    for estimate in hmm_estimates:
        if _shown[0] <= estimate["fit_through"] <= _shown[1]:
            fig.add_vline(
                x=estimate["fit_through"].isoformat(),
                line_dash="dot",
                line_color=COLORS["neutral"],
            )
    # 显示文字：P(动荡状态)
    fig.update_yaxes(title_text="P(turbulent)", range=[0, 1], row=1, col=1)
    # 显示文字：美元波动率，`{USD_VOL_WINDOW}` 日 (%)
    fig.update_yaxes(
        title_text=f"Dollar volatility, {USD_VOL_WINDOW}d (%)",
        rangemode="tozero",
        row=2,
        col=1,
    )
    # 显示文字：验证交易日
    fig.update_xaxes(title_text="Validation session", row=2, col=1)
    fig.update_layout(
        title=(
            "The turbulent state switches on and off, tracking the volatility below"
            "<br><sup>Validation sessions only, one continuous run."
            "<br>Dotted rules are refits: each stretch comes from a model fitted"
            "<br>on everything up to that point.</sup>"
        ),
        height=560,
        margin={"t": 130},
    )
    # 显示文字：上下两幅子图共用一条验证交易日时间轴。上图展示模型给出的动荡状态概率。该概率大部分时间停留在零或一，在两者之间突然切换，很少缓慢过渡。下图展示同期的美元波动率，其持续上升的时段与上图概率保持为一的时段相对应。竖直点线标出模型重拟合的位置，大约每季度一条，序列跨过这些点线连续绘制。
    show_plotly_with_alt(
        fig,
        "Two stacked panels sharing a time axis of validation sessions. The upper panel "
        "is the probability the model assigns to the turbulent state, which spends most "
        "of its time pinned at zero or one and switches between them abruptly rather "
        "than drifting. The lower panel is the dollar volatility over the same "
        "sessions, and its sustained rises line up with the stretches the upper panel "
        "holds at one. Dotted vertical rules mark where the model was refitted, roughly "
        "one per quarter, and the series runs continuously across them.",
    )
else:
    high_vol_share = float("nan")
    # 显示文字：已略过市场状态图：本次缩小规模运行未生成美元序列。
    print("Regime figure omitted: the reduced run produces no dollar series.")

# %% [markdown] tags=[]
# <a id="11-does-any-of-this-rank-the-cross-section"></a>
#
# ## 11. 这些特征能在横截面上给货币对排序吗？
#
# 这项检验对每个输出列都问同一个问题：在验证行中，逐个交易日计算该列与下一交易日收益率在各货币对之间的秩相关系数，再取平均，所得均值是否异于零？这一统计量称为信息系数，是检验某一列能否用于横截面排序的标准第一步。这里仅用它做诊断，不据此选取或剔除任何特征。
#
# `05_evaluation` 将这些列与第 8 章的金融特征集连接，衡量它们带来的增量贡献。这项比较需要两份特征文件，因此放在那里进行。

# %% tags=[]
label_col = [c for c in label_frame.columns if c not in {"timestamp", "symbol"}][0]
label_endpoints = label_frame.sort(["symbol", "timestamp"]).with_columns(
    pl.col("timestamp").shift(-1).over("symbol").alias("_label_end")
)
eval_df = eval_features.join(label_endpoints, on=["timestamp", "symbol"], how="inner")
assert eval_df["_label_end"].max() < HOLDOUT_START, (
    "A validation decision resolves its label inside the holdout window"
)
# 显示文字：评分：共 `{len(eval_df):,}` 行，涵盖 `{eval_df['timestamp'].n_unique():,}` 个交易日，以 `{label_col}` 为评估标签，最后一个结果在 `{eval_df['_label_end'].max()}` 确定
print(
    f"Scored: {len(eval_df):,} rows over {eval_df['timestamp'].n_unique():,} sessions "
    f"against {label_col}; the last outcome resolves {eval_df['_label_end'].max()}"
)

# %% [markdown] tags=[]
# 上面的连接将每个验证行与标签文件为该行记录的收益率配对，旁边的检查确保遵守有监督比较所受的时间边界：最后一个验证交易日做出的决策，要再过一个交易日才能知道结果，而该结果必须在留出集开始前确定。这就是第 2 节暂未处理的约束。三个模型拟合时只读取价格，从不读取标签，所以只受观测日期约束。一旦引入标签，还要受其结果确定日期的约束。
#
# 每个交易日先在各货币对之间计算相关系数，得到一个数值，再对各交易日的数值取平均。相邻交易日的结果窗口有一部分重叠，使序列存在自相关，常规标准误因此会偏小。Newey-West 校正会根据重叠程度相应调大标准误。该校正把行的顺序当作时间顺序，因此序列必须排好序。`cross_sectional_ic_series` 会按日期列排序，这也是这里采用它而不自行编写循环的原因。
#
# 计算会返回两类缺失值，都必须剔除。如果某个交易日可用的货币对数量低于下限，就返回 **null**，表示未计算相关系数。如果某一列在该交易日对所有货币对的取值都相同，就返回 **NaN**，因为无法排序，相关系数无定义。两列美元市场状态特征都反映全市场情况，同一交易日内各货币对的取值相同，因此每个交易日都属于第二种情况。
#
# 只剔除 null 与两类缺失值都不剔除一样有害。只要有一个 NaN 进入下一个单元格，相应的均值和 p 值就会变成 NaN，继而使**每一列**的校正后 p 值都成为 NaN，因为多重检验程序会把整组检验的 p 值放在一起排序。这样，检验会得不到任何结果，却会报告为“未发现显著结果”，输出与真正的阴性结果完全相同。

# %% tags=[]
temporal_ic = {}
for feature in temporal_feature_cols:
    ic_series = (
        cross_sectional_ic_series(
            eval_df.select("timestamp", "symbol", feature),
            eval_df.select("timestamp", "symbol", label_col),
            pred_col=feature,
            ret_col=label_col,
            date_col="timestamp",
            entity_col="symbol",
            method="spearman",
            min_obs=MIN_PAIRS_PER_DATE,
        )
        .drop_nulls("ic")
        .drop_nans("ic")
    )
    if len(ic_series) >= 20:
        temporal_ic[feature] = compute_ic_hac_stats(
            ic_series, ic_col="ic", label_horizon=LABEL_HORIZON_SESSIONS
        )

# %% [markdown] tags=[]
# 同时检验十列时，单独解读某个 p 值会产生误导：只要拿足够多的列去和噪声做检验，无论阈值固定在哪里，都可能有一列碰巧达标。Benjamini-Hochberg 方法按检验次数进行校正。它控制的是被拒绝的原假设中误拒比例的期望值，而非至少发生一次误拒的概率。当目的是判断哪些特征值得继续研究时，这样的权衡是合适的。
#
# 使用缩减后的货币对集合运行时，没有一个交易日的货币对数量达到下限，因而会生成一个空数据框。下面的分支会处理这种情况，程序仍可继续运行。

# %% tags=[]
feature_names = list(temporal_ic)
if feature_names:
    p_values = [temporal_ic[feature]["p_value"] for feature in feature_names]
    fdr_result = benjamini_hochberg_fdr(p_values, alpha=0.05, return_details=True)
    eval_summary = pl.DataFrame(
        {
            "feature": feature_names,
            "ic_mean": [temporal_ic[f]["mean_ic"] for f in feature_names],
            "hac_se": [temporal_ic[f]["hac_se"] for f in feature_names],
            "naive_tstat": [temporal_ic[f]["naive_t_stat"] for f in feature_names],
            "hac_tstat": [temporal_ic[f]["t_stat"] for f in feature_names],
            "p_value": p_values,
            "adjusted_p": list(fdr_result["adjusted_p_values"]),
            "significant_fdr05": list(fdr_result["rejected"]),
        }
    ).sort(pl.col("ic_mean").abs(), descending=True)
    n_naive_sig = sum(abs(temporal_ic[f]["naive_t_stat"]) > 1.96 for f in feature_names)
    n_hac_sig = sum(p < 0.05 for p in p_values)
    n_fdr_sig = int(fdr_result["n_rejected"])
    # 显示文字：可计算排序的列数：`{len(feature_names)}`，总列数：`{len(temporal_feature_cols)}`
    print(
        f"Columns with a computable ranking: {len(feature_names)} of {len(temporal_feature_cols)}"
    )
    # 显示文字：未校正窗口重叠时满足 |t| > 1.96 的列数：`{n_naive_sig}`
    print(f"  clearing |t| > 1.96 with no overlap correction: {n_naive_sig}")
    # 显示文字：校正窗口重叠后满足 p < 0.05 的列数：`{n_hac_sig}`
    print(f"  clearing p < 0.05 once the overlap is corrected for: {n_hac_sig}")
    # 显示文字：对十次检验进行校正后仍达到 0.05 显著性水平的列数：`{n_fdr_sig}`
    print(f"  still clearing 0.05 after adjusting for ten tests: {n_fdr_sig}")
else:
    eval_summary = pl.DataFrame(
        schema={
            "feature": pl.String,
            "ic_mean": pl.Float64,
            "hac_se": pl.Float64,
            "naive_tstat": pl.Float64,
            "hac_tstat": pl.Float64,
            "p_value": pl.Float64,
            "adjusted_p": pl.Float64,
            "significant_fdr05": pl.Boolean,
        }
    )
    n_fdr_sig = 0
    # 显示文字：已略过排序：本次运行中没有一个交易日的货币对数量达到 `{MIN_PAIRS_PER_DATE}` 个。
    print(f"Ranking omitted: no session reaches {MIN_PAIRS_PER_DATE} pairs in this run.")

# %% [markdown] tags=[]
# 下表给出完整检验结果，每个特征列占一行，按相关系数绝对值从大到小排列，因此较强的负相关排在较弱的正相关之前。横向阅读每一行，可以看到平均相关系数、相应的校正后标准误、校正前后的 t 统计量各自显示的结果，以及在对同时检验十列进行校正后是否仍达到显著性阈值。两个 t 统计量之间的差距表明，相邻结果窗口的重叠使证据强度被高估了多少。

# %% tags=[]
eval_summary

# %% [markdown] tags=[]
# <a id="what-this-screen-can-and-cannot-settle"></a>
#
# ### 这项检验能回答哪些问题，又有哪些局限？
#
# 十列中有两列根本无法画在图上。两列美元市场状态特征在同一交易日对所有货币对的取值都相同，因此横截面相关分析无从排序。这是全市场变量本身的性质，并非关于其效果的检验结果。使用这种列的方法是把它作为条件，让模型区别处理平静和动荡的交易日。要检验这种用法，需要评估模型，单看相关系数无法判断。
#
# 对其余八列，条形表示估计值，误差线显示该估计有多大不确定性。如果某一列的区间跨过零，就尚未证明它在这段时间内能按该标签给货币对排序。这个判断只针对本次测量，不能据此删除该列。整组特征合用时贡献多少，相较于第 8 章的特征集又增加多少，要在 `05_evaluation` 中衡量。

# %% [markdown] tags=[]
# 只有当绝对值最大的估计未达到校正后的显著性阈值时，其条形才标为金色。副标题的文字与配色使用同一条件分支，因此描述的一定是本次运行实际绘出的图。

# %% tags=[]
if len(eval_summary):
    plot_summary = eval_summary.sort("ic_mean")
    leader = eval_summary["feature"][0]
    bar_colors = [
        COLORS["positive"]
        if row["significant_fdr05"] and row["ic_mean"] > 0
        else COLORS["negative"]
        if row["significant_fdr05"]
        else COLORS["amber"]
        if row["feature"] == leader
        else COLORS["neutral"]
        for row in plot_summary.to_dicts()
    ]
    leader_significant = bool(eval_summary["significant_fdr05"][0])
    leader_note = (
        f"{leader} is the largest in absolute size and clears the adjusted threshold."
        if leader_significant
        else f"Gold marks {leader}, largest in absolute size; it does not clear the threshold."
    )
    ic_title = (
        "Some columns clear the threshold once ten tests are adjusted for"
        if n_fdr_sig
        else "No column clears the threshold once ten tests are adjusted for"
    ) + (
        f"<br><sup>{len(feature_names)} of {len(temporal_feature_cols)} columns can be"
        " ranked across pairs; the two dollar-regime"
        "<br>columns take one value per session and are not rankable."
        "<br>Whiskers are +/-1.96 overlap-corrected standard errors."
        f"<br>{leader_note}</sup>"
    )

# %% [markdown] tags=[]
# 条形上不标数值：上表已将每个估计值列至小数点后三位，在图中重复标注会挤占误差线的空间。图的作用在于方便比较：哪些列的相关方向相同，以及相对于各自的估计值，其不确定性范围有多大。

# %% tags=[]
if len(eval_summary):
    fig = go.Figure(
        go.Bar(
            x=plot_summary["ic_mean"],
            y=plot_summary["feature"],
            orientation="h",
            marker_color=bar_colors,
            # 如果不画区间，一个条形的长度是另一个的三倍，就容易被理解为其证据强度也是三倍。
            error_x={
                "type": "data",
                "array": (1.96 * plot_summary["hac_se"]).to_list(),
                "color": COLORS["neutral"],
                "thickness": 1.2,
                "width": 4,
            },
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
    # 显示文字：与下一交易日收益率的平均秩相关系数
    fig.update_layout(
        title=ic_title,
        xaxis_title="Mean rank correlation with the next session's return",
        yaxis_title="",
        margin={"l": 180, "r": 60, "t": 140},
        height=520,
    )
    # 显示文字：水平条形表示各模型特征列与下一交易日收益率的平均秩相关系数，从下到上由最负排到最正。每个条形的误差线向两侧各延伸 1.96 个经窗口重叠校正的标准误。图中展示 `{len(feature_names)}` 列。每个估计值相对其误差线都很小，所有误差线都跨过图中的零线。因此，尽管条形已按数值大小排列，考虑各自的不确定性后，没有一个估计值能与零明确区分。
    show_plotly_with_alt(
        fig,
        "Horizontal bars of the mean rank correlation between each model-derived column "
        "and the next session's return, ordered from the most negative at the bottom to "
        "the most positive at the top, each carrying a whisker of plus and minus 1.96 "
        f"overlap-corrected standard errors. {len(feature_names)} columns are shown. "
        "Every estimate is small against its own whisker, and the whiskers cross the "
        "zero rule the chart draws, so the bars are ordered by size without any of them "
        "standing clear of its own uncertainty.",
    )
else:
    # 显示文字：已略过此图：没有一个交易日的货币对数量达到 `{MIN_PAIRS_PER_DATE}` 个。
    print(f"Chart omitted: no session reaches {MIN_PAIRS_PER_DATE} pairs.")

# %% [markdown] tags=[]
# <a id="what-the-artifact-holds-and-what-it-owes"></a>
#
# ## 特征文件包含什么，缺口从何而来
#
# 对于本阶段刚写入的文件，要问两个问题。第一个问题是各列中有什么：有多少空值和零值，分布主体距尾部有多远，是否有恒定不变的列。若某项指标越过阈值，需要用一句话说明原因，单凭越过阈值本身不能下结论。
#
# 第二个问题是单靠统计空值无法回答的，而且在本阶段比在阶段 03 更重要。**在模型拥有可用的估计窗口之前，拟合特征没有定义**，因此，生成的特征文件*预期*会比用于估计的面板短。可恰恰因为知道会缺数据，实际缺了多少反而容易被忽视。因此，我们以标签声明的键为基准衡量覆盖范围。阶段 03 使用同一基准，这样就能并排比较两者的缺口，区分本阶段新增的缺口和从上游继承的缺口。
#
# 本阶段可以合理缺失的是预热期，它位于每个货币对历史序列的开头。下面将各模型声明的最长预热期作为允许缺失的上限，并直接从估计计划中读取，不手工填入，因为在预热最慢的模型凑足估计窗口之前就为它输出的值，并非模型实际生成的值。其余缺失，无论是货币对自身覆盖区间内的键，还是最后一个拟合值之后的键，要么源于阶段 03 所受的基础数据窗口限制，要么需要由本阶段解释。下面的检查会区分这两种情况。

# %% tags=[]
BURNIN_BUDGET = max(KALMAN_BURNIN, HMM_BURNIN, ARIMA_BURNIN)
# 显示文字：预热期允许缺失的上限为 `{BURNIN_BUDGET}` 个交易日 = 状态空间模型、市场状态模型和 ARIMA 模型三者中最长的预热期
print(
    f"burn-in budget {BURNIN_BUDGET} sessions = the longest of the state-space, regime and ARIMA burn-ins"
)

report = quality_report(
    temporal_df,
    name="model-based features",
    key_columns=ARTIFACT_KEY,
    expected=label_universe(CASE_DIR, keys=ARTIFACT_KEY),
    keys=ARTIFACT_KEY,
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (BURNIN_BUDGET + 1, "the longest of the state-space, regime and ARIMA burn-ins")
    },
)
render_quality_report(report)

# %% [markdown] tags=[]
# 声明的预热期只覆盖各货币对历史序列的开头，因此，超出该范围的缺失都要对照阶段 03 实际提供的数据来衡量。拟合需要足够的数据行。如果某个键对应窗口内的行数不足以满足预热要求，本阶段无论怎么做都无法为该键生成特征值。如果行数充足却仍没有值，就需要由本阶段解释。

# %% tags=[]
ENTITY_COLS = "symbol" if isinstance("symbol", list) else ["symbol"]
offered = pl.read_parquet(FEATURES_DIR / "financial.parquet", columns=ARTIFACT_KEY)
sessions = (
    label_universe(CASE_DIR, keys=ARTIFACT_KEY)
    .select("timestamp")
    .unique()
    .sort("timestamp")
    .with_row_index("i")
)
supply = offered.join(sessions, on="timestamp").select(*ENTITY_COLS, "i")
# 只有存在需要分类的缺失键时，`quality_report` 才会添加 `missing_*` 键。因此，未出现这些键表示“没有缺失”，并非出错。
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
    # 显示文字：预热期外缺失 `{outside.height:,}` 个键，其中 `{starved.height:,}` 个（`{starved.height / outside.height:.2%}`）在该键之前可用的数据不足拟合所需的 `{BURNIN_BUDGET}` 行
    print(
        f"outside the burn-in: {outside.height:,} missing keys, of which {starved.height:,} "
        f"({starved.height / outside.height:.2%}) have fewer than the {BURNIN_BUDGET} rows a fit "
        "reads behind them"
    )
else:
    # 显示文字：预热期外没有缺失键
    print("outside the burn-in: nothing missing")

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 将这套方法用于自己的数据时，可按以下顺序操作：
#
# 1. **拟合任何模型之前，先明确参数估计计划。** 模型首次估计需要积累多少历史数据，
#    此后多久重新估计一次，都是特征定义的一部分。把这些设置与特征窗口写在一起，
#    后来的读者就不必从实际运行的循环中反推估计计划。
# 2. **每次估计得到的参数只用于后续观测。** 交叉验证的分折本身不能保证这一点：
#    如果每折只拟合一次，再从该折训练窗口的起点开始滤波，每个训练行使用的参数都会包含该行之后的信息，
#    而验证行使用的参数只来自各自的过去。这样一来，模型在同一列的一个版本上训练，
#    在另一个版本上评分，整个过程却不会报错。
# 3. **采用前向推断的结果，即使另一个结果更准确。** 任何能拟合序列模型的库都可以根据整个序列，
#    给出模型对过去某个交易日的判断。这样的判断更精确，却无法在当时得到。
# 4. **通过截断序列来检验。** 删除序列尾部，重新运行，再比较保留部分在截断前后的值。
#    前向递推与后向递推生成的列形状完全相同，只有这样才能区分两者。
# 5. **先确保拟合结果可复现，再信任摘要值。** 如果数值计算分配给多个线程，
#    仅固定随机种子还不够。
#
# **已知局限**
#
# - 每次估计得到的参数都固定到下一次重新拟合，因此，如果区段内发生结构突变，模型仍使用突变前估计的参数来解读它。
#   状态空间模型和市场状态模型每季度重新拟合一次，收益率模型每月一次；突变发生时，
#   所用参数距上次估计最多相隔一个相应的重估周期。
# - 序列开头的预热期没有任何特征值。预热期比最早的验证窗口早数年，因此不影响这里的任何筛查结果。
#   不过，如果下游模型的训练窗口从面板起点开始，它在这些交易日上拟合时用的是填补值，而非实测值。
#   第 4 节会打印这样的交易日数。
# - 整个留出集期间，参数都固定在留出集开始前最后一次估计的值，因此用于留出集的模型最多已有两年未更新。
#   这是为了完全避免用留出集估计参数而有意付出的代价。
# - 美元市场状态模型以一条覆盖整个市场的序列拟合，因此在同一个交易日，它的两列特征各自在所有货币对上的取值都相同，
#   无法据此对货币对进行横截面排序。
# - `kalman_smoothness` 取状态空间模型对自身价格水平估计的不确定性的倒数。在线性高斯模型中，
#   这种不确定性只根据噪声参数和交易日索引递推，完全不使用价格。因此，在同一区段内，
#   该列对货币对的排序只取决于各货币对拟合得到的噪声大小，与接受评分的交易日内发生的情况无关。
# - 收益率模型不按货币对单独选阶，而是对所有货币对、每次估计都固定使用 $(1,0,1)$，
#   因此其误差衡量的是实际收益率相对于同一种假定动态过程的意外程度。
# - 第 11 节单独评估每一列。整组特征的共同贡献，以及它们在第 8 章特征基础上的增量贡献，
#   由 `05_evaluation` 评估。

# %% [markdown] tags=["results"]
# **特征文件的内容，以及验证窗口中的筛查结果。**

# %% tags=[]
# 显示文字：写入的特征列数：  `{len(temporal_feature_cols)}`
print(f"Feature columns written:  {len(temporal_feature_cols)}")
# 显示文字：写入的行数：             `{len(temporal_df):,}`，以 (timestamp, symbol) 为键
print(f"Rows written:             {len(temporal_df):,} on (timestamp, symbol)")
for row in schedule_summary:
    # 显示文字：`{row['model']:<14}` `{row['estimates']:>3}` 次估计，预热期 `{row['burnin']}` 个交易日，每隔 `{row['refit_every']}` 个交易日重新拟合，首个特征值日期为 `{row['first_value']}`
    print(
        f"  {row['model']:<14} {row['estimates']:>3} estimates, burn-in "
        f"{row['burnin']}, refit every {row['refit_every']}, first value {row['first_value']}"
    )
if len(eval_summary):
    top_result = eval_summary.row(0, named=True)
    # 显示文字：可对货币对进行横截面排序的列数：            `{len(feature_names)}`
    print(f"Columns rankable across pairs:            {len(feature_names)}")
    # 显示文字：达到校正后 5% 显著性阈值的列数：       `{n_fdr_sig}`
    print(f"Clearing the adjusted 5% threshold:       {n_fdr_sig}")
    # 显示文字：平均秩相关系数绝对值最大的特征：                 `{top_result['feature']}` (`{top_result['ic_mean']:+.4f}`, t `{top_result['hac_tstat']:+.2f}`)
    print(
        f"Largest in absolute size:                 {top_result['feature']} "
        f"({top_result['ic_mean']:+.4f}, t {top_result['hac_tstat']:+.2f})"
    )
else:
    # 显示文字：已跳过排序：计算单个交易日的秩相关系数至少需要 `{MIN_PAIRS_PER_DATE}` 个货币对，本次运行中没有交易日达到这一数量。
    print(
        f"Ranking omitted: a per-session rank correlation needs {MIN_PAIRS_PER_DATE} "
        "pairs on a session and no session in this run reaches that."
    )

# %% [markdown] tags=[]
# **下一步**：[`05_evaluation.py`](05_evaluation.ipynb) 将读取此特征文件和第 8 章的金融特征，
# 评估两组特征的共同贡献。
