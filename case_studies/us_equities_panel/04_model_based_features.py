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
# <a id="us-equities-panel-model-based-features"></a>
#
# # 美国股票面板：基于模型的特征
#
# [`03_financial_features`](03_financial_features.ipynb) 中的每项特征都是历史行情条的函数：给定某行对应的历史，无论面板中还有什么，都返回相同值。本页的特征却是*根据行情估计出的参数*的函数，因此估计窗口决定了特征知道什么。如果只用全样本拟合一次参数，就会把整个样本的信息带入每一行，包括稍后给模型评分的那些行。
#
# 避免这种泄漏的方法是制定**估计日程**。每个模型先积累一段预热历史，再用即将计算的区块之前的所有历史拟合，输出该区块的特征值。下一块开始时，再用截至该块开始前的全部数据重估。这样，在每个日期，特征都是该日自身历史与严格在此前估计的参数的函数，而不仅是某个窗口结束后才满足条件。估计边界由日程决定；交叉验证折只选择记录，不决定估计边界。因此同一股票同一日期在产物中只有一个值，无论后来由哪一折读取。
#
# 这里构造三种变换，分别在实际使用处说明：
#
# 1. **状态距离。** 用此前历史学习两个参考月份，将近期各月的市场整体收益与它们对照，给每个日期记录到较近参考月的距离。见第 2 节。
# 2. **分数阶差分价格。** 以分数阶数对价格水平差分，从而保留一部分价格水平的信息，而普通收益率会丢掉这些信息。权重只由阶数决定，无需估计，所以不用安排重估日程。见第 3 节。
# 3. **条件波动率。** 每只有足够历史的股票分别拟合波动率模型，按日程重估，两次估计之间向前递推。历史不足以满足预热要求的股票，则采用市场层面的拟合。见第 4 节。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 区分拟合型特征的两个日期范围：用来估计参数的窗口，以及用这些参数生成特征的窗口，并使前者始终严格早于后者
# - 结合交易日历解读估计日程：预热需要多少历史、参数多久更新一次，以及必须在哪里停止重估，确保不在留出期拟合
# - 绘制模型参数随着重估日程推进的变化，并据此判断值得隔多久重估一次
# - 衡量选定的差分阶数会丢掉多少记忆，又能换来多少平稳性，而不直接沿用库的默认值
# - 仅用测试行衡量某一列对个股后续收益的排序能力；针对序列持续性校正标准误，再根据尝试的列数校正检验门槛
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应内容、前置条件与产物
#
# 第 9 章第 9.1 节（平稳性）、第 9.3 节（波动率）、第 9.5 节（市场状态）。假定已运行 [`02_labels`](02_labels.ipynb) 和 [`03_financial_features`](03_financial_features.ipynb)。
#
# 通过 `load_us_equities()` 读取复权日频面板，从 `config/setup.yaml` 读取估计日程、验证折设计和留出期边界。另读取 [`02_labels`](02_labels.ipynb) 写出的主标签文件，用于第 7 节的排序检查。写出 `features/model_based.parquet`；建模阶段会按 `(symbol, timestamp)` 将其与阶段 03 的矩阵连接。同时写出一个小型附属文件，记录写入的内容，即第 6 节介绍的摘要伴随文件。

# %%
# 中文说明
# 美国股票面板：基于模型的特征。
"""US Equities Panel: Model-Based Features."""

import gc
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from arch import arch_model
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from ml4t.engineer.features.fdiff import ffdiff, get_ffd_weights
from numpy.typing import NDArray
from statsmodels.tsa.stattools import adfuller

from case_studies.utils.artifact_digest import read_digest, value_digest
from case_studies.utils.coverage import assert_sessions_complete
from case_studies.utils.cv_window import modeling_fold_boundaries
from case_studies.utils.feature_engineering import contiguous_run
from case_studies.utils.temporal import (
    fit_wasserstein_kmeans,
    garch11_conditional_volatility,
    lift_stream,
    refit_boundaries,
    walk_forward_feature,
    wasserstein_distance_1d,
    write_model_based,
)
from data import load_us_equities
from utils.artifact_specs import resolve_label_horizon
from utils.cv_splits import select_folds
from utils.data_quality import top_entities
from utils.paths import display_path, get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

CASE_DIR = get_case_study_dir("us_equities_panel")
FEATURES_DIR = CASE_DIR / "features"

# 合格性筛选与 02_labels 和 03_financial_features 共用三项常量和同一组列，确保三个阶段筛选的是同一个股票池。
MIN_ADV_USD = 1_000_000
MIN_PRICE = 5.0
ADV_WINDOW = 21

# 变换参数在这里声明，因为它们定义变换本身。定义策略的设置则在下方从 setup.yaml 绑定。
FFD_D = 0.4  # 股票类别的默认值；第 3 节衡量这种选择的代价与收益
FFD_D_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
FFD_THRESHOLD = 1e-5

FDR_ALPHA = 0.05

FloatArray = NDArray[np.float64]

# %% [markdown]
# <a id="the-values-a-run-can-be-given"></a>
#
# ### 运行可接收的参数
#
# 只有这些设置可由调用者覆盖，因此单列在 Papermill 可以访问的参数单元中，下面不再重新赋值。各设置的作用如下：
#
# - **`START_DATE`** 是开始读取价格面板的首个交易日，必须与 `02_labels` 的起点一致。第 1 节会断言本笔记本读入的面板摘要与第 7 节评分所用标签文件中记录的摘要相同。
# - **`MAX_FOLDS`** 只保留最早的 *n* 个交叉验证折。默认为零，即保留所有折。验证折只确定第 7 节对哪些行评分，不决定任何估计的边界，因此缩短运行所测的仍是同样的特征，只是评分跨度更短。
# - **`MAX_SYMBOLS`** 限制有多少只股票单独拟合波动率模型，通过 `top_entities` 选取收益历史最长的股票。默认为零，即给所有达到预热门槛的股票拟合。它有意**不**缩小整个面板：状态特征与市场波动率特征使用横截面中位数，只用五只股票的中位数不足以代表市场。代价是，这里与设了上限的 `05_evaluation` 按不同数据选股：前者用完整收益历史，后者用经过合格性筛选、验证折窗口和标签连接后剩下的行，两者选中的股票可能不同。若阶段 05 评分的某只股票在阶段 04 没有单独拟合，第 5 节的合并回退会给它市场层面的波动率。这里的检查无法发现这种部分错配：只有某日剩下的*所有*股票都采用广播的市场值时，第 7 节的变异表才把 `garch_cond_vol` 标为市场层面。只要有部分重叠，个股拟合值与替代值就会混在一个仍有横截面变异的列中。因此，只有先核实两处选中相同股票，才宜把上限设为相同数字；否则此处保持零。
# - **`XS_MIN_STOCKS`** 是用来概括某日收益分布的最小横截面规模。第 2 节聚类读取的是该分布的中位数，少数股票的中位数不足以代表市场。它是面板的属性，所以与上面的变换常量分开。在较小股票池上运行必须相应降低门槛，否则所有日期都会被排除，聚类就没有可拟合的数据。
# - **`GARCH_MIN_OBS`** 和 **`REGIME_MIN_OBS`** 覆盖 `setup.yaml` 声明的两项预热期：为个股拟合方差模型前需有该股自身 504 个交易日的收益，首次聚类前则需 756 个交易日的市场历史。默认为零，表示采用声明值。若只用较短历史运行，就应降低它们，否则没有序列能通过预热要求，所有区块都会为空。
#
# `SEED` 固定本笔记本唯一的随机步骤，即第 2 节 Wasserstein 聚类的初始化。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
START_DATE = "1990-01-01"
MAX_FOLDS = 0
MAX_SYMBOLS = 0
XS_MIN_STOCKS = 50
GARCH_MIN_OBS = 0
REGIME_MIN_OBS = 0
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 估计日程、验证折设计、留出期边界及主标签均来自 `config/setup.yaml`。标签期限约束第 7 节：对未来一个交易日的收益计算 IC 时，Newey-West 滞后阶数需由该期限决定；可评分的验证窗口也应在留出期开始前一个交易日结束，不能延伸到留出期起始日。
#
# 期限按交易日表示，缓冲期则按自然日表示，因为划分器接受这两种单位。一日缓冲指某折训练期最后一个交易日与评分期首日间留出的间隔，使最后一项训练决策的结果在验证窗口开始时已知。
#
# 每个模型用两个数规定估计日程：首次估计前消耗多少历史，以及每次估计负责多少个交易日、何时由下一次取代。两者均为预设，未经搜索；第 4b 节会衡量这种更新频率的价值。

# %%
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_HORIZON = int(resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP).rstrip("Dd"))
LABEL_BUFFER = SETUP["labels"]["buffer"]
HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])
END_DATE = str(SETUP["evaluation"]["holdout_end"])
CALENDAR = SETUP["evaluation"]["calendar"]

_REGIME = SETUP["model_based"]["regime"]
_GARCH = SETUP["model_based"]["garch"]
N_CLUSTERS = int(_REGIME["n_clusters"])
WASSERSTEIN_WINDOW = int(_REGIME["window"])
WASSERSTEIN_OVERLAP = int(_REGIME["overlap"])
REGIME_BURNIN = REGIME_MIN_OBS or int(_REGIME["burnin"])
REGIME_REFIT_EVERY = int(_REGIME["refit_every"])
GARCH_BURNIN = GARCH_MIN_OBS or int(_GARCH["burnin"])
GARCH_REFIT_EVERY = int(_GARCH["refit_every"])

# 显示文字：状态模型：以长 `{WASSERSTEIN_WINDOW}` 个交易日、重叠 `{WASSERSTEIN_OVERLAP}` 个交易日的窗口聚为 `{N_CLUSTERS}` 个状态；预热 `{REGIME_BURNIN}` 个交易日，以后每 `{REGIME_REFIT_EVERY}` 个交易日重估。
print(
    f"Regime model: {N_CLUSTERS} states clustered from {WASSERSTEIN_WINDOW}-session windows "
    f"overlapping by {WASSERSTEIN_OVERLAP}, after a {REGIME_BURNIN}-session burn-in and "
    f"re-estimated every {REGIME_REFIT_EVERY} sessions."
)
# 显示文字：波动率模型：每只股票预热 `{GARCH_BURNIN}` 个交易日后单独拟合一个 GARCH(1,1)，每 `{GARCH_REFIT_EVERY}` 个交易日重估。
print(
    f"Volatility model: one GARCH(1,1) per stock after a {GARCH_BURNIN}-session burn-in, "
    f"re-estimated every {GARCH_REFIT_EVERY} sessions."
)
# 显示文字：第 7 节相对于 `{PRIMARY_LABEL}` 评分，即未来 `{LABEL_HORIZON}` 个交易日的收益，因此其 Newey-West 滞后阶数由 `{LABEL_HORIZON}` 决定。
print(
    f"Section 7 scores against {PRIMARY_LABEL}, the return over the next {LABEL_HORIZON} "
    f"session(s), so its Newey-West lag is set from {LABEL_HORIZON}."
)
# 显示文字：向前滚动设计在每折最后一个训练交易日和首个评分交易日之间留出 `{LABEL_BUFFER}`。
print(
    f"The walk-forward design leaves {LABEL_BUFFER} between a fold's last training session "
    "and the first session it is scored on."
)
# 显示文字：从 `{HOLDOUT_START}` 至 `{END_DATE}` 全部留出；本页的参数都不在该区间估计，也不在该区间计算任何评估指标。
print(
    f"Everything from {HOLDOUT_START} to {END_DATE} is held out: no parameter here is "
    "estimated from it, and no number here is measured on it."
)
# 显示文字：股票在某日符合条件，须当天实际收盘报价高于 `{MIN_PRICE:.0f}` 美元，并且此前 `{ADV_WINDOW}` 个交易日的平均美元成交额高于 `{MIN_ADV_USD:,}` 美元；这与 02_labels 和 03_financial_features 的筛选相同。
print(
    f"A stock is eligible on a date when its printed close is above ${MIN_PRICE:.0f} and its "
    f"dollar volume has averaged above ${MIN_ADV_USD:,} over the previous {ADV_WINDOW} "
    "sessions - the screen 02_labels and 03_financial_features apply."
)

# %% [markdown]
# <a id="why-this-panel-is-given-regime-and-volatility-features"></a>
#
# ## 为什么要给本面板添加市场状态与波动率特征
#
# 本案例的策略给股票做横截面排名，做多排名靠前者，做空靠后者。这种排序策略可以长时间稳定获利，却也会在短短几周内回吐此前数年的收益；回吐常发生在市场下跌后急剧反转的阶段。Daniel 和 Moskowitz（2016）将其称为动量崩盘，发现这类事件集中在波动率较高而市场反弹时。若模型只看到单只股票自身的价格历史，就无从辨认这些星期与普通时期的不同。
#
# 因此，下面三种变换各自提供个股价格特征无法单独提供的信息：
#
# - **整个横截面当前处于什么位置。** 第 2 节的 Wasserstein 聚类将最近一个月的市场整体收益与训练窗口中学出的两个参考月比较，并报告与之接近的程度。真正有用的输出是*距离*，因为崩盘往往发生在市场从一个状态向另一个状态转换的途中。
# - **每只股票目前有多动荡。** 第 4 节的 GARCH 拟合给每只股票估计会响应其近期价格变动的条件波动率，而动量崩盘文献正是按这个量考察条件差异。
# - **可继续用作解释变量的价格水平。** 第 3 节的分数阶差分保留价格水平所含的部分信息，普通收益率则会完全丢掉这一部分。
#
# 三者都不是直接交易规则。后续阶段的模型可以把它们作为条件输入，是否有帮助应由 `05_evaluation` 和建模笔记本判断。

# %% [markdown]
# <a id="1-load-the-panel-and-screen-it"></a>
#
# ## 1. 载入并筛选面板
#
# 这里执行的两项筛查与 [`02_labels`](02_labels.ipynb) 和 [`03_financial_features`](03_financial_features.ipynb) 已执行的相同。用同一组常量和列重新计算，确保三个阶段描述同一个股票池。
#
# **先给交易日编号。** 原始归档在交易所未开市的少数日期也有零星成交记录，这些日期无法实际建仓。`get_sessions` 能识别它们：映射回自身的是交易日，零星记录则会映射到邻近交易日。删除非交易日后给剩余日期连续编号，两行编号之差便表示相隔的交易日数，而非行数。本页所有窗口都依赖这一点：方差递推、分数阶差分卷积与滚动平均成交额都按次序读取输入，把相邻元素视为相邻交易日。
#
# **再按三项条件筛选。** 当日实际收盘报价高于 5 美元，此前一个月的平均美元成交额 `close * volume` 高于 100 万美元，且这个月必须由连续交易日组成，不能随便拿股票已有的二十一行凑数。前两项使用当日行情带已经记载的数值，不依赖尚未发生的公司行动。[`02_labels`](02_labels.ipynb) 的 B 节推导了为什么两项都不能使用复权收盘价。第三项防止停牌后复牌的股票凭停牌前的成交量通过筛选。
#
# **合格性仅限制输出的行，不限制各变换读取的输入。** 如果在筛过的面板上构造个股窗口，数到的将是*合格*记录。股票若因不达门槛消失两年后又恢复，卷积和方差递推便会跨过这两年，仿佛两侧是连续交易日。两类计算都在完整交易日面板上运行，合格面板仅决定本笔记本最后输出哪些行。
#
# 此处读取面板所得的摘要，须与 [`02_labels`](02_labels.ipynb) 为第 7 节评分所用标签文件登记的摘要一致。下方断言确保两份文件具有可比性，而不只是同时存在。

# %%
# 本笔记本只读取六列，使用 `lazy=True` 让列选择下推至 parquet 扫描，而不是在已读取的数据框上再筛。原始归档共十四列、约 14.5M（1,450 万）行；这里不用的八列包括未复权开盘、最高、最低价及其复权版本，外加股息和拆股比例。先完整加载再选列仍会将八列全部实例化。2026-09-10 的实测是 1.40 GB 对 0.53 GB，峰值内存为 2.88 GB 对 1.66 GB。
#
# 下方摘要给出可以实际确认的依据。`value_digest` 只对传入的列计算哈希，所用五列都在上述六列中。2026-09-10 用两种方式载入均返回 81db7d7920165013，正是 `02_labels` 为标签文件登记的值。
READ_COLS = ["symbol", "timestamp", "close", "volume", "adj_close", "adj_volume"]

raw_df = (
    load_us_equities(start_date=START_DATE, end_date=END_DATE, lazy=True)
    .select(READ_COLS)
    .collect()
)

if raw_df.schema["timestamp"] == pl.Datetime:
    raw_df = raw_df.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))

raw_df = raw_df.sort(["symbol", "timestamp"])

MARKET_DATA_DIGEST = value_digest(raw_df, ["symbol", "timestamp", "close", "volume", "adj_close"])
LABEL_INPUT_DIGEST = read_digest(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")["inputs"][
    "market_data"
]
print(f"market_data digest: {MARKET_DATA_DIGEST}")
assert MARKET_DATA_DIGEST == LABEL_INPUT_DIGEST, (
    f"the labels were written against market_data {LABEL_INPUT_DIGEST} and this stage read "
    f"{MARKET_DATA_DIGEST}. Re-run 02_labels before scoring features against its output."
)

# %%
# 交易日计数器的构建方式与 02_labels 和 03_financial_features 完全一致。
_dates = raw_df.select("timestamp").unique().sort("timestamp")
_settling_session = pl.Series(
    TradingCalendar(CALENDAR)
    .get_sessions(pd.DatetimeIndex(_dates["timestamp"].to_list(), tz="UTC"))
    .to_numpy()
).cast(pl.Date)
_sessions = (
    _dates.filter(_settling_session == pl.col("timestamp"))
    .with_row_index("session")
    .with_columns(pl.col("session").cast(pl.Int64))
)
_archive_rows = raw_df.height
raw_df = (
    raw_df.join(_sessions, on="timestamp", how="inner")
    .with_columns(contiguous_run("session", "symbol").alias("_run"))
    .sort(["symbol", "timestamp"])
)
# 显示文字：归档共 `{_dates.height:,}` 个日期，其中 `{_sessions.height:,}` 个是 `{CALENDAR}` 的交易日；其余 `{_dates.height - _sessions.height}` 个日期只有零星成交，共排除 `{_archive_rows - raw_df.height:,}` 行
print(
    f"{_sessions.height:,} of {_dates.height:,} dates in the archive are {CALENDAR} sessions; "
    f"the other {_dates.height - _sessions.height} carry stray prints and take "
    f"{_archive_rows - raw_df.height:,} rows with them"
)

# 归档缺少交易所确实开市的一天，即周三 `2017-11-08`。缺失来自上游原始归档，当天根本没有记录，故非本案例任何阶段删除。从 1962-01-02 到 2018-03-27 整个归档的 14,156 个纽约证券交易所交易日中，只有这一天缺失。在这里显式声明，是为了有意识地允许这一个例外，并在出现第二个例外时拒绝继续。
#
# 上面的筛选只能回答一个方向的问题：归档中哪些日期交易所没有开市。反方向——交易所确实开市但归档毫无记录的日期——没有可检查的行。不会触发异常，各项查询都能成功，只是整天的记录无声消失。正因如此，这个缺口直到对某个不相关的量做两次计数时得到相差一的结果才被发现。
KNOWN_ABSENT_SESSIONS = [date(2017, 11, 8)]

_declared = assert_sessions_complete(
    _sessions["timestamp"].to_list(),
    calendar=CALENDAR,
    known_absent=KNOWN_ABSENT_SESSIONS,
    source="04_model_based_features session index",
)
# 显示文字：从 `{_sessions['timestamp'].min()}` 至 `{_sessions['timestamp'].max()}`，除前面明确声明的 `{_declared}` 外，所有 `{CALENDAR}` 交易日都在归档中
print(
    f"Every {CALENDAR} session between {_sessions['timestamp'].min()} and "
    f"{_sessions['timestamp'].max()} is in the archive except {_declared}, which is declared "
    "above"
)

# %%
# 与 `03_financial_features` 一样，只在单只股票连续的交易日区间内计算收益。若上一行不是上一交易日，例如漏了一次报价，或交易所将代码重新分配给另一家公司，就不能得出单交易日收益；否则下方的横截面中位数与方差模型会把跨月变动当成一天的变动。
raw_df = raw_df.with_columns(
    (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol", "_run") - 1).alias(
        "returns"
    ),
    (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
)
raw_df = raw_df.with_columns(
    pl.col("dollar_volume").rolling_mean(ADV_WINDOW).over("symbol").alias("adv_21d"),
    (pl.col("session") - pl.col("session").shift(ADV_WINDOW - 1) == ADV_WINDOW - 1)
    .over("symbol")
    .alias("adv_covered"),
)

ELIGIBLE = pl.col("adv_covered") & (pl.col("close") > MIN_PRICE) & (pl.col("adv_21d") > MIN_ADV_USD)
df = raw_df.filter(ELIGIBLE)

# 显示文字：共 `{len(raw_df):,}` 行交易日记录，涵盖 `{raw_df['symbol'].n_unique():,}` 个不同的股票代码，日期从 `{raw_df['timestamp'].min()}` 至 `{raw_df['timestamp'].max()}`。
print(
    f"{len(raw_df):,} session rows on {raw_df['symbol'].n_unique():,} symbols, "
    f"{raw_df['timestamp'].min()} to {raw_df['timestamp'].max()}"
)
# 显示文字：其中有 `{len(df):,}` 行通过全部三项条件，可以输出，涉及 `{df['symbol'].n_unique():,}` 个不同的股票代码。
print(
    f"{len(df):,} of them on {df['symbol'].n_unique():,} symbols pass all three conditions and "
    "are eligible to be emitted"
)

# %% [markdown]
# 这两项总数是二十八年的合计，下面的每种变换实际处理的是面板的单日切片。图中沿时间展示这些切片，即每个交易日的合格股票数，并画出依赖该数量的两个门槛。
#
# 在拟合前值得先看这张图，因为本页有两个决定与该数量有关。第 2 节的聚类在单日切片上取中位数，少于 `XS_MIN_STOCKS` 只的日期会被跳过。阈值线与曲线的相对位置可说明门槛是否真的起过约束作用。股票数在大部分样本期内先升后降，因此两个交易日长度相同的窗口，看到的股票数量未必可比。

# %%
_coverage = df.group_by("timestamp").len().sort("timestamp")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：该交易日符合条件
ax.plot(
    _coverage["timestamp"],
    _coverage["len"],
    color=COLORS["blue"],
    lw=0.8,
    label="eligible on the session",
)
# 显示文字：`{XS_MIN_STOCKS}`：低于此数时不汇总该日期
ax.axhline(
    XS_MIN_STOCKS,
    color=COLORS["neutral"],
    ls=":",
    lw=1.0,
    label=f"{XS_MIN_STOCKS}: below this a date is not summarized",
)
ax.set_ylim(0, None)
# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：合格股票数
ax.set_ylabel("Eligible stocks")
ax.legend(frameon=False, fontsize=7, loc="upper left")
# 显示文字：用来拟合这些变换的面板，规模先增长约二十年，随后转为下降
# 显示文字：每个交易日通过价格与美元成交额筛选的股票数
add_message_title(
    ax,
    "The panel these transforms fit on grows for two decades, then turns down",
    subtitle="Stocks passing the price and dollar-volume screen on each session",
)
# 显示文字：单条折线表示样本中各交易日的合格股票数。它在约二十年间上升，2008 年危机中急跌，随后回升至最高点，并在最后几年下降。远低于该曲线的水平参考线表示当日可以被汇总的数量下限，合格股票数整段时间都高于该线。
show_with_alt(
    fig,
    "A single line counts the stocks eligible on each session across the sample. It climbs "
    "for about two decades, drops sharply in the 2008 crisis, recovers to its highest point "
    "and then declines over the final years. One flat reference line sits far below it, "
    "marking the count below which a date is not summarized; the eligible-stock line stays "
    "above it throughout.",
)

# %% [markdown]
# <a id="1b-what-bounds-an-estimate-and-what-selects-a-row"></a>
#
# ## 1b. 什么决定估计边界，什么决定选择哪些行
#
# **估计的边界由日程确定。** 下面各模型先积累预热历史，然后用待输出区块之前的交易日拟合，在该区块中生成值，到下一区块开始时再用此前所有信息重新估计。无论处于序列哪个位置，都不会用某一天来拟合描述该日的模型，而不只是等某个窗口结束后才执行这项约束。越过 `holdout_start` 后不再重估，由开发期最后一次估计负责剩余时段。无论外围递推看起来多么遵守时序，只要在留出期重新拟合系数，就已经用留出数据估计了参数。
#
# **验证折选择行。** 这里解析向前滚动验证折，是因为第 7 节要在各折的验证交易日上给每列评分，也因为拟合前值得查看下图。折本身不参与任何拟合，也不是产物的键：同一股票同一日期只有一个值，不论后来哪一折读取。
#
# **验证折从标签文件解析，而且使用与建模阶段完全相同的调用。** 向前滚动划分器会在传入的数据框中，从留出期边界按行向前倒数，还会按要预测的标签期限封住各验证窗口的末端。这两者都是标签文件的属性，并非价格面板的属性。`modeling_fold_boundaries` 读取标签文件自身的日期索引，以及为该标签配置的缓冲期和期限。连接另一侧的 `load_modeling_dataset` 也调用它，因此本笔记本评分的交易日与建模阶段验证的交易日实际相同，而不是另外生成、仅在编号上碰巧一致的一组折。
#
# **窗口的两个端点均包括在内**：`train_end` 是某折实际使用的最后一个训练交易日，
# `val_end` 则是它实际评分的最后一个交易日。

# %%
holdout_start = date.fromisoformat(HOLDOUT_START)
holdout_end = date.fromisoformat(END_DATE)

# 划分验证折时计数的交易日历，直接取自标签文件。
SESSIONS = sorted(
    pl.read_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")["timestamp"]
    .unique()
    .to_list()
)

# 按各折实际评分的交易日排序，使下方按时间顺序输出。后面的 `MAX_FOLDS` 缩减会明确列出保留的折标识；直接取排序结果的前几行只说明数量，不能说明究竟保留了哪些窗口。
folds = sorted(
    (
        {
            "fold": split["fold"],
            "train_start": split["train_start"],
            "train_end": split["train_end"],
            "test_start": split["val_start"],
            "test_end": split["val_end"],
        }
        for split in modeling_fold_boundaries(CASE_STUDY_ID, PRIMARY_LABEL)
    ),
    key=lambda f: f["test_start"],
)
if MAX_FOLDS > 0:
    folds = select_folds(folds, range(MAX_FOLDS))

# 显示文字：共 `{len(folds)}` 个交叉验证折，用于选择评分行，不约束任何参数估计：
print(f"{len(folds)} cross-validation folds, which select rows and bound no estimate:")
for f in folds:
    # 显示文字：第 `{f['fold']}` 折：训练从 `{f['train_start']}` 至 `{f['train_end']}`，评分从 `{f['test_start']}` 至 `{f['test_end']}`
    print(
        f"  Fold {f['fold']}: trained on {f['train_start']} to {f['train_end']}, "
        f"scored on {f['test_start']} to {f['test_end']}"
    )

# 第 7 节所依赖的关键条件必须用断言核实：验证窗口即使悄悄越过边界，程序照样能评分、打印表格。
for f in folds:
    assert f["train_end"] < f["test_start"], f"fold {f['fold']} trains into its own validation"
    assert f["test_end"] < holdout_start, (
        f"fold {f['fold']} is scored through {f['test_end']}, past the holdout opening "
        f"{holdout_start}"
    )
# 显示文字：每个验证窗口均在 `{holdout_start}` 前结束
print(f"  every validation window closes before {holdout_start}")


# %%
def in_validation_windows(column: str = "timestamp") -> pl.Expr:
    # 中文说明
    # 某个交易日落在任一交叉验证折的验证窗口内时返回真。
    """True on a session inside any cross-validation fold's validation window."""
    spans = [
        (pl.col(column) >= pl.lit(f["test_start"]).cast(pl.Date))
        & (pl.col(column) <= pl.lit(f["test_end"]).cast(pl.Date))
        for f in folds
    ]
    expr = spans[0]
    for span in spans[1:]:
        expr = expr | span
    return expr


# %% [markdown]
# 图中每行表示一折：实心条为训练时段，空心条为评分时段，虚线表示留出期的起始日。按每次一年向前回推窗口，没有空心条越过虚线，因此第 7 节评估每个特征列时都只使用开发期交易日。
#
# 图上没有特征参数估计窗口，因为验证折本身不决定这一窗口。第 4b 节另绘约束参数估计的日程。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
for row, f in enumerate(folds):
    tr0, tr1 = f["train_start"], f["train_end"]
    te0, te1 = f["test_start"], f["test_end"]
    ax.barh(row, (tr1 - tr0).days, left=tr0, height=0.62, color=COLORS["blue"], alpha=0.85)
    ax.barh(
        row,
        (te1 - te0).days,
        left=te0,
        height=0.62,
        facecolor="none",
        edgecolor=COLORS["neutral"],
        linewidth=1.2,
    )
ax.axvline(holdout_start, color=COLORS["copper"], ls="--", lw=1.4)
ax.set_yticks(range(len(folds)))
ax.set_yticklabels([str(f["fold"]) for f in folds], fontsize=7)
ax.invert_yaxis()
# 显示文字：日期
ax.set_xlabel("Date")
ax.set_ylabel("Fold")
# 显示文字：用来给特征列评分的每个交易日，都早于留出期开始日
# 显示文字：实心条是各折训练期，空心条是评分期
add_message_title(
    ax,
    "Every session a column is scored on lies before the date the holdout opens",
    subtitle="Filled: the fold's training span. Outlined: the span it is scored on",
)
# 显示文字：每一横行表示一个交叉验证折，长实心条表示训练窗口，之后的短空心条表示评分窗口。逐行向下，两种条形向更晚的日期移动。竖虚线标出留出期起始日，两种条形都没有越过它。
show_with_alt(
    fig,
    "One horizontal row per cross-validation fold. Each row is a long filled bar for the "
    "window the fold trains on, followed by a short outlined bar for the window it is scored "
    "on. The pairs step later in time down the rows. A dashed vertical line marks the date "
    "the holdout opens, and no bar of either kind crosses it.",
)

# %% [markdown]
# <a id="2-wasserstein-regime-distance"></a>
#
# ## 2. Wasserstein 状态距离
#
# 每个日期取当天参与交易的所有合格股票收益的中位数。每天这一个数衡量整个横截面的中心如何变动，本节所有步骤都读取这个序列。
#
# 方法将近期一个月的序列与训练期学出的参考月份比较，因此需要定义月份之间的距离。两个月的收益分别由二十一个数组成。这里关心的是分布之间的差别，不必按具体日期位置逐一对齐；同一个月把顺序打乱，仍是相同的一组市场收益。**Wasserstein 距离**正用于衡量这种差异：对两组数分别排序，将最小值与最小值配对，最大值与最大值配对，以此类推，再求各配对需要移动的距离的平均值。它回答的是“把一个月的分布变为另一个月，需要搬动多少收益质量，各搬动多远”。
#
# 有了距离，就能使用标准的 k 均值方法。**k 均值**反复把每个窗口分给 $k$ 个参考窗口中最近的一个，再把每个参考窗口更新为其所属窗口的中心，直到参考窗口不再移动。这些中心称为**质心**。取 $k=2$ 时，最终两个质心将平静且温和上涨的月份与下跌且动荡的月份区分开。两个状态是能表达这种区别的最粗划分，也是动量崩盘文献使用的划分。
#
# 质心按日程重估：先用截至某个边界的市场历史拟合，随后一个季度内保持质心固定，用它给窗口评分，再在下一边界用此前全部历史重估。由于聚类的是整个市场的序列，每只股票在同一日期都取相同值。
#
# 估计器本身包括窗口提升变换、距离、重心和外层 k 均值，分别实现为 `case_studies/utils/temporal.py` 中的 `lift_stream`、`wasserstein_distance_1d`、`wasserstein_barycenter_1d` 和 `fit_wasserstein_kmeans`，与其他案例采用的隐马尔可夫模型（HMM）辅助函数放在一起。本笔记本依照下方日程组合它们。若想从头理解算法，[`09_model_based_features/12_wasserstein_regimes`](../../09_model_based_features/12_wasserstein_regimes.ipynb) 会从零构建同样的四项对象。


# %% [markdown]
# <a id="the-series-the-clustering-reads"></a>
#
# ### 聚类使用的序列
#
# 每个日期在当天有交易的合格股票中取一次中位数。横截面少于 `XS_MIN_STOCKS` 只股票的日期直接删除，因为少数股票的中位数只能描述这些股票，无法代表市场。

# %%
xs_stats = (
    df.filter(pl.col("returns").is_not_null())
    .group_by("timestamp")
    .agg(
        pl.col("returns").median().alias("xs_median_ret"),
        pl.col("returns").count().alias("n_stocks"),
    )
    .sort("timestamp")
    .filter(pl.col("n_stocks") >= XS_MIN_STOCKS)
)

market_ret = xs_stats["xs_median_ret"].to_numpy()
dates = xs_stats["timestamp"].to_list()

# 显示文字：有 `{len(xs_stats):,}` 个日期至少有 `{XS_MIN_STOCKS}` 只合格股票，已纳入汇总；各日股票数的中位数为 `{int(xs_stats['n_stocks'].median()):,}`
print(
    f"{len(xs_stats):,} dates carry a cross-section of at least {XS_MIN_STOCKS} eligible "
    f"stocks and are summarized; the median date carries "
    f"{int(xs_stats['n_stocks'].median()):,}"
)

# %% [markdown]
# <a id="fitting-the-centroids-on-the-schedule"></a>
#
# ### 按日程拟合质心
#
# 对整个市场序列向前遍历一次来执行聚类。首次拟合前预热 `REGIME_BURNIN` 个交易日，随后 `REGIME_REFIT_EVERY` 个交易日根据该次拟合的质心评分，然后在再下一个区块开始前以截至该时的所有历史重新估计。因此，每个窗口用于比对的参考都是用其开启前已收盘的交易日学习的；所有交易日都满足这个条件，而非仅限于某折内。
#
# 每日输出包括所属簇、到较近与较远质心的距离、两者的比率，以及窗口中最好和最差两天相对于匹配质心的位置有何不同。
#
# k 均值的标签编号本身是任意的，例如两个状态中哪个碰巧编号为零，取决于初始化。因此每次拟合后按均值重新排序，规定状态零始终是较低收益的那个。否则下游模型可能在重拟合前后看到相同市场状态对应上了不同数字。


# %%
def fit_regime_centroids(train: FloatArray) -> FloatArray:
    # 中文说明
    # 将训练前缀聚为 `N_CLUSTERS` 个参考窗口，按均值由低到高排列。
    """Cluster the training prefix into `N_CLUSTERS` reference windows, lowest mean first."""
    lifted = lift_stream(train[:, 0], WASSERSTEIN_WINDOW, WASSERSTEIN_OVERLAP)
    _, centroids = fit_wasserstein_kmeans(
        lifted.sorted_segments, n_clusters=N_CLUSTERS, random_state=SEED
    )
    return centroids[np.argsort([c.mean() for c in centroids])]


def assign_regime_features(centroids: FloatArray, prefix: FloatArray) -> FloatArray:
    # 中文说明
    # 根据拟合好的质心，给前缀内每个交易日评分。
    #
    # 每个输入行对应一个输出行，便于遍历时只保留所请求区块。当天仅使用严格早于它的 `WASSERSTEIN_WINDOW` 个交易日评分，所以最初 `WASSERSTEIN_WINDOW` 行没有值：它们之前还凑不齐一个完整窗口。
    """Score every session of a prefix against fitted centroids.

    One row per input row, so the walk can keep the block it asked for. A session is scored
    on the `WASSERSTEIN_WINDOW` sessions strictly before it, which is why the first
    `WASSERSTEIN_WINDOW` rows carry no value: there is no complete window behind them.
    """
    series = prefix[:, 0]
    out = np.full((len(series), 5), np.nan, dtype=float)
    if len(series) <= WASSERSTEIN_WINDOW:
        return out

    # 从 t 达到窗口长度时开始，对每个 t 使用起于 t-WASSERSTEIN_WINDOW、止于 t-1 的窗口。随后排序，因为下方的距离比较分布，不比较日期次序；同一个月把顺序打乱，不改变所描述的市场收益分布。
    windows = np.sort(
        np.lib.stride_tricks.sliding_window_view(series[:-1], WASSERSTEIN_WINDOW), axis=1
    )
    distances = np.stack(
        [wasserstein_distance_1d(windows, centroids[k][None, :]) for k in range(len(centroids))],
        axis=1,
    )
    cluster = distances.argmin(axis=1)
    nearest = centroids[cluster]
    min_dist = distances.min(axis=1)
    max_dist = distances.max(axis=1)
    tail_div = np.abs(windows[:, -5:] - nearest[:, -5:]).mean(axis=1) - np.abs(
        windows[:, :5] - nearest[:, :5]
    ).mean(axis=1)

    out[WASSERSTEIN_WINDOW:] = np.column_stack(
        [cluster, min_dist, max_dist, min_dist / (max_dist + 1e-10), tail_div]
    )
    return out


# %% [markdown]
# 在整个市场序列上只驱动一次遍历。`freeze_after` 为开发期交易日数，之后复用留出期前最后一次估计的质心，不再重估，所以聚类拟合不会读取留出期交易日。预热区间必须足以形成 k 均值需要的最少窗口数，并用断言核实。否则缩短的运行可能只用两个窗口拟合质心，却不作任何提示。

# %%
REGIME_COLS = [
    "wass_cluster",
    "wass_dist_min",
    "wass_dist_max",
    "wass_dist_ratio",
    "wass_tail_div",
]

_step = WASSERSTEIN_WINDOW - WASSERSTEIN_OVERLAP
_min_windows = 2 * N_CLUSTERS - 1
assert WASSERSTEIN_WINDOW + _min_windows * _step <= REGIME_BURNIN, (
    f"a {REGIME_BURNIN}-session burn-in lifts into "
    f"{max(0, (REGIME_BURNIN - WASSERSTEIN_WINDOW) // _step + 1)} windows, fewer than the "
    f"{_min_windows + 1} k-means needs to separate {N_CLUSTERS} centroids"
)

regime_fits: list[dict] = []


def _fit_and_record(train: FloatArray) -> FloatArray:
    centroids = fit_regime_centroids(train)
    regime_fits.append(
        {
            "fit_end_session": dates[len(train) - 1],
            "n_fit": len(train),
            "stress_centroid_mean": float(centroids[0].mean()),
            "normal_centroid_mean": float(centroids[-1].mean()),
            "centroid_separation": float(np.abs(centroids[-1] - centroids[0]).mean()),
        }
    )
    return centroids


regime_freeze_after = int(sum(1 for d in dates if d < holdout_start))
regime_values = walk_forward_feature(
    market_ret.reshape(-1, 1),
    timestamps=dates,
    burnin=REGIME_BURNIN,
    refit_every=REGIME_REFIT_EVERY,
    fit=_fit_and_record,
    apply=assign_regime_features,
    n_features=len(REGIME_COLS),
    freeze_after=regime_freeze_after,
)

wass_df = (
    pl.DataFrame(
        {
            "timestamp": dates,
            **{col: regime_values[:, i] for i, col in enumerate(REGIME_COLS)},
        }
    )
    # `walk_forward_feature` 用 `np.nan` 标记预热期，Polars 会把它视为浮点数，而非 null。如果此处不作转换，下方删除空值时会留下预热行，使一个整整三年都没有值的列在产物中显示空值数为零。
    .with_columns(pl.col(col).fill_nan(None) for col in REGIME_COLS)
    .drop_nulls(subset=REGIME_COLS)
    .with_columns(pl.col("wass_cluster").cast(pl.Int64))
)
regime_fit_df = pl.DataFrame(regime_fits)

# 显示文字：在 `{len(dates):,}` 个交易日上执行了 `{len(regime_fits)}` 次聚类，最后一次拟合的历史截至 `{regime_fit_df['fit_end_session'].max()}`；自 `{wass_df['timestamp'].min()}` 起，有 `{wass_df.height:,}` 个交易日具有状态值
print(
    f"{len(regime_fits)} clusterings over {len(dates):,} sessions, the last fitted on "
    f"sessions through {regime_fit_df['fit_end_session'].max()}; "
    f"{wass_df.height:,} sessions carry a regime value, from {wass_df['timestamp'].min()}"
)
_cluster_counts = wass_df.group_by("wass_cluster").len().sort("wass_cluster")
for row in _cluster_counts.iter_rows(named=True):
    state = "lower-return" if row["wass_cluster"] == 0 else "higher-return"
    print(f"  state {row['wass_cluster']} ({state}): {row['len']:,}")

# 日程本身就是来源证据，因此按日程实际核查：每次拟合所用前缀都在其负责区块之前结束，没有一次拟合使用留出期交易日。
_scheduled = refit_boundaries(len(dates), REGIME_BURNIN, REGIME_REFIT_EVERY)
_estimated = [pair for pair in _scheduled if pair[0] <= regime_freeze_after]
assert len(regime_fits) == len(_estimated), (
    f"{len(regime_fits)} clusterings against a schedule of {len(_estimated)}"
)
assert regime_fit_df["fit_end_session"].max() < holdout_start, (
    f"a clustering read sessions through {regime_fit_df['fit_end_session'].max()}, inside "
    f"the holdout opening {holdout_start}"
)
# 显示文字：每次拟合都在 `{holdout_start}` 之前结束，之后的 `{len(_scheduled) - len(_estimated)}` 个区块复用开发期最后一次估计
print(
    f"  every fit ended before {holdout_start}; the {len(_scheduled) - len(_estimated)} "
    "blocks past it reuse the last development estimate"
)

# %% [markdown]
# <a id="what-the-clustering-inferred-on-the-sessions-a-model-is-scored-over"></a>
#
# ### 模型评分时段内，聚类识别出什么
#
# 图中只对各折验证期的交易日绘制特征实际包含的量。每个值都来自在其对应窗口之前拟合的质心，因而绘制的是约一百次不同拟合生成的一连串样本外归类，而非一次全样本拟合对整段历史的事后划分。
#
# 曲线是归类所用的近期横截面中位数收益；下面的面板则给出每月被分到较低收益质心的交易日占比。拟合过程没有事先要求这些交易日恰好就是市场承压日期。
#
# **下方面板展示的仍是较弱的那个输出。** 状态零只是*本次拟合所用历史中*均值较低的质心。它消除了单次拟合中 k 均值标签编号的任意性，却不能保证不同拟合中的数字含义完全相同：截至 2008 年下跌期拟合的低收益质心与十年后拟合的质心位置不同。尽管如此，图中的归类落在了读者可能预期的位置：2008 年和 2002 年几乎每个交易日都属于较低状态，而 1995 年不足十分之一。`wass_dist_ratio` 是按当次拟合计算的两个距离之比，无须跨拟合比较标签，但它回答的问题也不同：只衡量窗口对较近质心的匹配有多明确，并舍弃到底匹配了哪个质心的信息。因此无论是典型平静状态还是典型压力状态，比率都会趋近零。需要方向信息的模型仍须读取状态归类。
#
# 将每日归类汇总成每月占比，而非直接画日度色带。把十六年的日频标记挤在一张图上，每个交易日只能分到不到一个像素，孤立的日期会消失，读者可能误以为该状态不再出现。

# %%
_val_regime = wass_df.filter(in_validation_windows()).sort("timestamp")
_val_ret = xs_stats.join(_val_regime.select("timestamp", "wass_cluster"), on="timestamp").sort(
    "timestamp"
)
_smoothed = _val_ret.select(
    "timestamp",
    pl.col("xs_median_ret").rolling_mean(WASSERSTEIN_WINDOW).alias("trailing"),
    "wass_cluster",
).drop_nulls()

fig, (ax1, ax2) = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["single"],
    sharex=True,
    height_ratios=[3, 1],
    gridspec_kw={"hspace": 0.22},
)
ax1.plot(_smoothed["timestamp"], _smoothed["trailing"], color=COLORS["blue"], lw=0.8)
ax1.axhline(0, color=COLORS["neutral"], lw=0.7)
# 显示文字：近期中位数收益
ax1.set_ylabel("Trailing median return", fontsize=8)
ax1.locator_params(axis="y", nbins=4)
_monthly = (
    _smoothed.with_columns(pl.col("timestamp").dt.truncate("1mo").alias("month"))
    .group_by("month")
    .agg((pl.col("wass_cluster") == 0).mean().alias("share"))
    .sort("month")
)
ax2.fill_between(_monthly["month"], 0, _monthly["share"], color=COLORS["copper"], lw=0, step="mid")
ax2.set_ylim(0, 1)
ax2.set_yticks([0, 1])
# 显示文字：处于较低状态的占比
ax2.set_ylabel("Share in the\nlower state", fontsize=7)
# 显示文字：日期
ax2.set_xlabel("Date")
# 显示文字：市场下跌的年份里，绝大多数交易日都处于低收益状态
# 显示文字：仅统计评分交易日；下图为每月被归入该状态的比例
add_message_title(
    ax1,
    "The lower-return state fills the years the market was falling",
    subtitle="Scored sessions only. Below: monthly share assigned to that state",
)
# 显示文字：两个面板共用评分期日期轴。上图是噪声较大的近期中位数收益，围绕零波动，最大偏离出现在 2008 年和 2009 年。下图用填充面积表示每个月属于较低收益状态的交易日占比。它在上下边界之间摆动，没有持续单向趋势；2000 至 2003 年，以及 2008、2009 年接近上限，1990 年代中期及 2012 至 2014 年接近下限。
show_with_alt(
    fig,
    "Two stacked panels sharing a date axis over the scored sessions. The upper panel is a "
    "noisy trailing median return oscillating around zero, with its largest excursions in "
    "2008 and 2009. The lower panel is a filled area of the monthly share of sessions "
    "assigned to the lower-return state. It swings between the top and the bottom of the "
    "panel rather than trending: it is near the ceiling through 2000 to 2003 and again "
    "across 2008 and 2009, and close to the floor in the middle of the 1990s and again from "
    "2012 to 2014.",
)

_shaded = _smoothed.filter(pl.col("wass_cluster") == 0)
_runs = _smoothed.with_columns(
    (pl.col("wass_cluster").diff().fill_null(1) != 0).cum_sum().alias("run")
)
_run_lengths = _runs.filter(pl.col("wass_cluster") == 0).group_by("run").len()["len"]
# 显示文字：共 `{_smoothed.height:,}` 个评分交易日，其中 `{_shaded.height:,}` 个（`{_shaded.height / _smoothed.height:.0%}`）被归入低收益状态；该状态的近期平均收益为 `{_shaded['trailing'].mean():+.5f}`，另一状态为 `{_smoothed.filter(pl.col('wass_cluster') == 1)['trailing'].mean():+.5f}`
print(
    f"scored sessions {_smoothed.height:,}, assigned to the lower-return state "
    f"{_shaded.height:,} ({_shaded.height / _smoothed.height:.0%}); mean trailing return "
    f"{_shaded['trailing'].mean():+.5f} in that state against "
    f"{_smoothed.filter(pl.col('wass_cluster') == 1)['trailing'].mean():+.5f} in the other"
)
# 显示文字：共 `{_run_lengths.len():,}` 段，持续交易日数中位数为 `{_run_lengths.median():.0f}`，最长 `{_run_lengths.max():,}`；首次归入该状态在 `{_shaded['timestamp'].min()}`，最后一次在 `{_shaded['timestamp'].max()}`，整个评分期延伸至 `{_smoothed['timestamp'].max()}`
print(
    f"  {_run_lengths.len():,} runs, median {_run_lengths.median():.0f} sessions and longest "
    f"{_run_lengths.max():,}; first assigned {_shaded['timestamp'].min()}, last "
    f"{_shaded['timestamp'].max()}, and the scored span runs to "
    f"{_smoothed['timestamp'].max()}"
)

# %% [markdown]
# 聚类的第二项输出 `wass_dist_ratio` 是较近质心距离除以较远质心距离。一个窗口若明确落入某个状态，该值趋近零；若与两边等距，则趋近一。因此该特征表示匹配有多*确定*，并不告诉模型具体选了哪个状态。这是动量模型需要的方面，因为动量崩盘容易发生在状态转换期，而不是某个状态的内部。
#
# 仅聚类中位数会付出一个明确代价：它能读取横截面中心的移动；若市场中心不变、只是两端尾部分布变宽，在它看来就没有变化。要捕捉后者需要改用分位数向量聚类，而非对标量聚类；这属于更换变换方法，无法仅靠调参实现。

# %% [markdown]
# <a id="3-fractional-differencing"></a>
#
# ## 3. 分数阶差分
#
# 对数价格不平稳，而对数收益会丢掉价格水平携带的全部信息。分数阶差分（Hosking，1981；Lopez de Prado，2018）采用非整数阶数 $d$，在两端之间提供可调的选择：取 $d=0$ 时保留水平序列，取 $d=1$ 时成为一阶差分，介于两者之间的取值都以牺牲部分记忆换取部分平稳性。本笔记本沿用股票类别默认值 `FFD_D`。
#
# **这里对默认值的效果进行实测。** 下方单元在股票样本上运行整组 `FFD_D_GRID`。对每个阶数，同时报告差分后序列与原对数价格的相关系数（衡量保留了多少价格水平的记忆），以及增广迪基–富勒检验拒绝单位根的股票占比。两者正是选择阶数时的取舍，运行之前都无法得知。
#
# **这里无需进行参数估计，所以也无需重估日程。** 固定宽度分数阶差分（FFD）的权重是 $d$ 与截断阈值的闭式函数，因而不带估计窗口。每只股票只需在其完整序列上计算一次。它正好可与前后两节对照：本阶段要防范的风险来自估计时使用了未来信息，而变换本身没有需要从样本估计的参数，就没有这一类风险。


# %%
def apply_ffd_per_symbol(
    data: pl.DataFrame, d: float = FFD_D, threshold: float = FFD_THRESHOLD
) -> pl.DataFrame:
    # 中文说明
    # 对每个股票代码的对数价格应用分数阶差分。
    #
    # 返回含有 (symbol, date, ffd_log_price, ffd_log_volume) 的数据框。
    """Apply fractional differencing to log prices per symbol.

    Returns DataFrame with (symbol, date, ffd_log_price, ffd_log_volume).
    """
    results = []
    # 只对变换读取的两列按股票分区。`partition_by` 会将传入数据框复制为每只股票一个数据框；若将调用者的完整面板拿去分区，就等于为所有列再保留一份副本，而这里处理的是整个面板，不是合格行子集。
    by_symbol = (
        data.select(["symbol", "timestamp", "adj_close", "adj_volume"])
        .sort(["symbol", "timestamp"])
        .partition_by("symbol", as_dict=True)
    )

    n_success = 0
    n_fail = 0

    for (sym,) in sorted(by_symbol):
        # 用弹出方式逐项取出分区，而非只读不删：结果一旦追加，该分区便无后续用途。如果保留到循环结束，就会让一份完整面板与正在逐步构建的结果同时占用内存。
        sym_data = by_symbol.pop((sym,))

        if len(sym_data) < 100:
            n_fail += 1
            continue

        log_price = sym_data["adj_close"].log()
        # 将成交量下限设为 1，避免 log(0) = -inf
        log_vol = sym_data["adj_volume"].clip(lower_bound=1).log()

        try:
            ffd_price = ffdiff(log_price, d=d, threshold=threshold)
            ffd_vol = ffdiff(log_vol, d=d, threshold=threshold)

            sym_result = pl.DataFrame(
                {
                    "symbol": [sym] * len(sym_data),
                    "timestamp": sym_data["timestamp"],
                    "ffd_log_price": ffd_price,
                    "ffd_log_volume": ffd_vol,
                }
            ).drop_nulls()

            if len(sym_result) > 0:
                results.append(sym_result)
                n_success += 1
        except Exception:
            n_fail += 1

    # 显示文字：FFD：`{n_success}` 只股票成功，`{n_fail}` 只失败或跳过
    print(f"  FFD: {n_success} symbols succeeded, {n_fail} failed/skipped")
    return pl.concat(results) if results else pl.DataFrame()


# %% [markdown]
# 扫描使用股票样本：从合格历史足够长的全部股票中按固定步长抽取，避免只取按字母排序的前几百只。增广迪基–富勒检验问的是序列是否存在单位根，即“持续游走而不回归”的正式表述。这里报告拒绝单位根的样本股票*比例*，因为一只股票的结果说明不了多少，真正要问的是这一阶数是否在整个面板中有效。
#
# **扫描在两个方面都止于留出期边界。** 它为参数设置提供依据，属于开发期决策，因此不可读取任何留出的行情条。这个要求既约束读取哪些行情，也约束抽取哪些股票：如果按全样本历史长度选股，2016 年之后的记录就会影响股票能否进入样本。

# %%
_ffd_dev = raw_df.filter(pl.col("timestamp") < holdout_start)
_ffd_symbols = (
    df.filter(pl.col("timestamp") < holdout_start)
    .group_by("symbol")
    .len()
    .filter(pl.col("len") >= 2000)
    .sort("symbol")["symbol"]
    .to_list()
)
_ffd_sample = _ffd_symbols[:: max(1, len(_ffd_symbols) // 120)][:120]
_ffd_panel = _ffd_dev.filter(pl.col("symbol").is_in(_ffd_sample)).sort(["symbol", "timestamp"])
_ffd_by_symbol = _ffd_panel.partition_by("symbol", as_dict=True)

grid_rows = []
for d in FFD_D_GRID:
    corrs, rejects = [], []
    for key in sorted(_ffd_by_symbol):
        _lp = _ffd_by_symbol[key]["adj_close"].log().drop_nulls()
        if len(_lp) < 500:
            continue
        _fd = ffdiff(_lp, d=d, threshold=FFD_THRESHOLD)
        _pair = pl.DataFrame({"level": _lp, "ffd": _fd}).drop_nulls()
        if _pair.height < 500 or _pair["ffd"].std() == 0:
            continue
        corrs.append(abs(float(np.corrcoef(_pair["level"], _pair["ffd"])[0, 1])))
        rejects.append(adfuller(_pair["ffd"].to_numpy(), autolag="AIC")[1] < FDR_ALPHA)
    grid_rows.append(
        {
            "d": d,
            "memory": float(np.mean(corrs)),
            "stationary_share": float(np.mean(rejects)),
            "n_symbols": len(corrs),
        }
    )

ffd_grid = pl.DataFrame(grid_rows)
# 扫描已经结束，`_ffd_dev` 是留出期前的面板，占整个归档的大部分，也是本页此后不再读取的最大对象。在笔记本中，变量通常会一直保留到内核退出；若不释放它，启动波动率拟合子进程时它仍然存在，而且每个工作进程都会继承它。在完整面板上于 2026-09-10 实测，创建子进程时父进程占用 3.56 GB，其中 0.95 GB 来自该对象。
del _ffd_dev, _ffd_panel, _ffd_by_symbol

# 显示文字：共 `{len(FFD_D_GRID)}` 个差分阶数，均使用同一批 `{ffd_grid['n_symbols'].max()}` 只抽样股票，在 `{holdout_start}` 前的行情上测量
print(
    f"{len(FFD_D_GRID)} differencing orders, each measured on the same "
    f"{ffd_grid['n_symbols'].max()} sampled stocks, on bars before {holdout_start}"
)
display(ffd_grid)

# %% [markdown]
# 两条曲线相交的位置揭示了为何选择分数阶数。随着 $d$ 增加，记忆下降，通过平稳性检验的股票占比上升。最右端是一阶差分：它平稳，却不再保留价格水平的记忆。

# %%
_chosen = ffd_grid.filter(pl.col("d") == FFD_D).row(0, named=True)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(ffd_grid["d"], ffd_grid["memory"], color=COLORS["blue"], marker="o", ms=4, label="memory")
# 显示文字：通过 ADF 检验的比例
ax.plot(
    ffd_grid["d"],
    ffd_grid["stationary_share"],
    color=COLORS["copper"],
    marker="s",
    ms=4,
    label="share passing ADF",
)
ax.axvline(FFD_D, color=COLORS["neutral"], ls="--", lw=1.2)
# 显示文字：差分阶数 $d$
ax.set_xlabel("Differencing order $d$")
# 显示文字：与对数价格水平的相关系数 / 股票占比
ax.set_ylabel("Correlation with the log level / share of stocks")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8, loc="center right")
# 显示文字：分数阶数保留了一阶差分丢弃的部分记忆
# 显示文字：与对数价格水平的相关系数，以及拒绝单位根的股票占比
add_message_title(
    ax,
    "A fractional order keeps memory the first difference throws away",
    subtitle="Correlation with the log level, and the share of stocks rejecting a unit root",
)
# 显示文字：两条曲线的横轴均为差分阶数。一条表示差分序列与原对数价格水平的相关，从零阶时的一单调降至一阶时接近零。另一条表示拒绝单位根的股票占比，从接近零升至一，随后持平。竖虚线标出选用的阶数，恰在上升曲线刚达到上限、下降曲线仍保留相当一部分高度的位置。
show_with_alt(
    fig,
    "Two curves against the differencing order on the horizontal axis. One falls "
    "monotonically from one at order zero to near zero at order one, the correlation the "
    "series keeps with its own log level. The other rises from near zero to one and then "
    "runs flat, the share of stocks whose unit root is rejected. A dashed vertical line "
    "marks the order chosen; it stands where the rising curve has just reached its ceiling "
    "and the falling curve still retains a substantial part of its height.",
)

# 显示文字：d=`{FFD_D}` 时，记忆指标为 `{_chosen['memory']:.3f}`，在 `{_chosen['n_symbols']}` 只样本股票中，拒绝单位根假设的占比为 `{_chosen['stationary_share']:.1%}`；d=`{ffd_grid['d'].max()}` 时，记忆指标为 `{ffd_grid.filter(pl.col('d') == ffd_grid['d'].max())['memory'][0]:.3f}`，相应占比为 `{ffd_grid.filter(pl.col('d') == ffd_grid['d'].max())['stationary_share'][0]:.1%}`
print(
    f"at d={FFD_D}: memory {_chosen['memory']:.3f}, {_chosen['stationary_share']:.1%} of "
    f"{_chosen['n_symbols']} sampled stocks reject a unit root | "
    f"at d={ffd_grid['d'].max()}: memory "
    f"{ffd_grid.filter(pl.col('d') == ffd_grid['d'].max())['memory'][0]:.3f}, "
    f"{ffd_grid.filter(pl.col('d') == ffd_grid['d'].max())['stationary_share'][0]:.1%}"
)
# 显示文字：d=`{FFD_D}` 时，权重向量截断于第 `{len(get_ffd_weights(FFD_D, threshold=FFD_THRESHOLD))}` 阶滞后
print(
    f"  the weight vector at d={FFD_D} truncates at "
    f"{len(get_ffd_weights(FFD_D, threshold=FFD_THRESHOLD))} lags"
)

# %% [markdown]
# <a id="apply-the-transform-to-the-panel"></a>
#
# ### 将变换应用于面板
#
# 对每只股票的完整价格序列应用变换。原因见第 1 节：权重向量向后覆盖数百个交易日，若使用筛查后的面板，所数到的只是合格行，可能并不连续。

# %%
# 显示文字：正在计算分数阶差分特征……
print("Computing fractional differencing features...")
ffd_df = apply_ffd_per_symbol(raw_df)
# 显示文字：FFD 特征：`{len(ffd_df):,}` 行，`{ffd_df['symbol'].n_unique()}` 只股票
print(f"FFD features: {len(ffd_df):,} rows, {ffd_df['symbol'].n_unique()} symbols")

# %% [markdown]
# <a id="4-garch-conditional-volatility"></a>
#
# ## 4. GARCH 条件波动率
#
# 这才是本阶段真正要讨论的问题。GARCH 条件波动率不只是个股历史收益的函数，还取决于 $(\mu, \omega, \alpha,
# \beta)$，而这些参数需要在某个窗口内作极大似然拟合。如果在全部数据上只拟合一次，每一行的波动率都会间接知道全样本信息。
#
# 因此，对每只股票沿自身收益历史分别向前遍历：
#
# 1. 起初用 `GARCH_BURNIN` 个收益观测预热，这些观测不生成值，但为首次估计提供历史。
# 2. 在下一区块开始前，用截至该点的收益以极大似然拟合 GARCH(1,1)。
# 3. 保持系数固定，向前递推方差，只保留区块自身的行；到再下一个区块开始时，使用截至该时的所有历史重新估计。
# 4. 越过留出期边界后停止重估，继续沿用开发期最后的系数，确保没有系数估自留出期的交易日。
#
# 对每个满足预热要求的股票都进行拟合。历史较短的股票采用市场层面的拟合，它是在横截面收益中位数序列上进行相同的向前遍历，使每个输出行都能得到条件波动率。
#
# 提供给每次拟合的收益来自各股票的**完整**序列。方差递推按顺序读取数据，把相邻元素视作相邻交易日。如果只输入合格行，就会把一段不合格时期的两端拼在一起，把跨越整段缺口的跳变当成一天的变化。


# %%
# 模型规格取自 `setup.yaml::model_based.garch`，而非在这行另行指定，确保介绍给读者的模型与实际拟合模型来自同一份声明。这里直接采用 `arch_model` 自身的参数名，并原样传递。
GARCH_KW = {
    "mean": str(_GARCH["mean"]),
    "vol": str(_GARCH["vol"]),
    "p": int(_GARCH["p"]),
    "o": int(_GARCH["o"]),
    "q": int(_GARCH["q"]),
    "dist": str(_GARCH["dist"]),
}

# `garch11_conditional_volatility` 是 GARCH(1,1) 递推，可选择包含一个非对称项。对于它无法表示的已声明参数，必须在这里明确报错，否则参数可能在传向滤波器时无声丢失，使拟合估计的是一种模型、输出列却采用另一种模型。这恰是声明本来要防止的问题。
if GARCH_KW["vol"] != "GARCH" or GARCH_KW["p"] != 1 or GARCH_KW["q"] != 1:
    raise ValueError(
        f"model_based.garch declares vol={GARCH_KW['vol']} p={GARCH_KW['p']} q={GARCH_KW['q']}; "
        "the filter this notebook emits through is GARCH(1,1)"
    )
if GARCH_KW["o"] not in (0, 1):
    raise ValueError(f"model_based.garch declares o={GARCH_KW['o']}; the filter carries 0 or 1")
if GARCH_KW["mean"] not in ("Constant", "Zero"):
    raise ValueError(
        f"model_based.garch declares mean={GARCH_KW['mean']}; the filter subtracts a single "
        "constant, so only Constant and Zero are representable"
    )


def garch_walk(
    payload: tuple[str, FloatArray, int, list],
) -> tuple[str, FloatArray, list[dict]]:
    # 中文说明
    # 对每条序列分别向前滚动运行 GARCH：按日程重估，向前滤波，在留出期冻结参数。
    #
    # 输入为百分比形式的收益，返回十进制表示的年化条件波动率；预热期以及拟合未收敛的区块取 ``nan``。每次估计另有一条记录，供第 4b 节衡量重新估计改变了什么。
    """One walk-forward GARCH per series: refit on schedule, filter forward, freeze at the
    holdout.

    Takes and returns percent returns' annualized conditional volatility in decimal, ``nan``
    over the burn-in and over any block whose fit did not converge, and one record per
    estimation so Section 4b can measure what re-estimating moved.
    """
    symbol, returns_pct, freeze_after, sessions = payload
    fits: list[dict] = []

    def fit(X_train: FloatArray) -> dict[str, float]:
        result = arch_model(X_train[:, 0], **GARCH_KW).fit(disp="off", show_warning=False)
        # 无论优化器是否成功，`arch` 都会返回结果，只给出警告；`show_warning=False` 又会吞掉警告。未收敛的参数向量不能视为估计，因此这里拒绝使用，再由 `on_fit_error="skip"` 使该区块留空。其代价会显示在第 5 节的覆盖表中。
        if result.convergence_flag != 0:
            raise RuntimeError(
                f"the variance model did not converge on {symbol}: scipy flag "
                f"{result.convergence_flag}"
            )
        coefficients = {
            # 零均值设定完全不估计 `mu`，参数向量里自然没有这一项可读。滤波器仍按公式减去均值，此时均值为零。
            "mu": float(result.params["mu"]) if GARCH_KW["mean"] == "Constant" else 0.0,
            "omega": float(result.params["omega"]),
            "alpha": float(result.params["alpha[1]"]),
            # `o=1` 时的杠杆系数，在对称模型中为零。应从拟合结果读取，确保声明的 `o` 确实影响输出值。
            "gamma": float(result.params["gamma[1]"]) if GARCH_KW["o"] else 0.0,
            "beta": float(result.params["beta[1]"]),
            # 这是递推的初始值，由 `arch` 仅依据**估计窗口**的残差计算。必须在此处生成，因为当前能看到的只有训练收益；`apply` 接收的数组一直延伸到待输出区块末端，如果在那里推导初始值，就会读到区块自身的交易日。
            "backcast": float(result.model.volatility.backcast(np.asarray(result.resid))),
        }
        fits.append({"symbol": symbol, "fit_end": len(X_train), **coefficients})
        return coefficients

    def apply(coefficients: dict[str, float], X_prefix: FloatArray) -> FloatArray:
        # 使用 `garch11_conditional_volatility`，不用拟合结果对象自带的 `conditional_volatility`，后者正是 `arch_model(...).fix(params)` 的返回内容。`arch` 会根据传入的整段数组重新推导残差、用于初始化递推的回溯估计和方差边界，而这里的数组延伸到待输出区块末尾。若采用它，某个已经输出的值就可能随同一区块后续收益到达而变化。辅助函数从 `fit` 取这三项，当时只允许读取更早的收益。
        #
        # 递推使用百分比收益；输出时还原为十进制并年化。
        sigma = garch11_conditional_volatility(X_prefix[:, 0], **coefficients)
        return sigma * np.sqrt(252) / 100

    values = walk_forward_feature(
        returns_pct.reshape(-1, 1),
        timestamps=sessions,
        burnin=GARCH_BURNIN,
        refit_every=GARCH_REFIT_EVERY,
        fit=fit,
        apply=apply,
        n_features=1,
        freeze_after=freeze_after,
        # 某个收益窗口不收敛时，令该区块为空并继续向前。若直接抛错，就会因一个窗口丢掉一只股票的整条序列。
        on_fit_error="skip",
    )
    return symbol, values[:, 0], fits


# %% [markdown]
# 各只股票的向前遍历相互独立，因此分配到不同进程。单次遍历中的区块须顺序执行，因为每次重估要读取此前所有数据；每次 `arch_model` 拟合也只用一个线程，在其他环节并行没有收益。这里显式指定 fork 上下文，因为 Python 3.14 默认使用 forkserver，它会重新导入父模块，无法访问定义在笔记本内核中的函数。

# %%
returns_panel = (
    raw_df.select("symbol", "timestamp", "returns")
    .drop_nulls(subset=["returns"])
    .sort(["symbol", "timestamp"])
    .with_columns(ret=pl.col("returns") * 100)
)
symbol_sessions = {
    symbol: group["timestamp"].to_list()
    for (symbol,), group in returns_panel.group_by(["symbol"], maintain_order=True)
}
symbol_returns = {
    symbol: group["ret"].to_numpy()
    for (symbol,), group in returns_panel.group_by(["symbol"], maintain_order=True)
}

garch_symbols = sorted(symbol_returns)
if MAX_SYMBOLS > 0:
    # 这里用 `top_entities` 选股。各加载器的 `apply_max_symbols` 和笔记本 05 在限制股票数量时都采用这条规则，目的是让本笔记本为缩小规模后的 05 将要评分的股票拟合波动率模型。两处用于选股的数据范围不同，实际选中的股票仍可能不同。此前按股票代码的字母顺序取前几只时，所有参与评分的股票用的都是同一个市场层面波动率。代码顺利运行，衡量的却成了市场波动率，而非这些股票各自的波动率。
    garch_symbols = sorted(top_entities(returns_panel, MAX_SYMBOLS, "symbol"))

payloads, n_too_short = [], 0
for symbol in garch_symbols:
    sessions = symbol_sessions[symbol]
    if len(sessions) <= GARCH_BURNIN:
        n_too_short += 1
        continue
    freeze_after = sum(1 for d in sessions if d < holdout_start)
    payloads.append((symbol, symbol_returns[symbol], freeze_after, sessions))

# 显示文字：共 `{len(garch_symbols):,}` 只股票，`{len(payloads):,}` 只的历史超过 `{GARCH_BURNIN}` 个交易日的预热期，分别拟合；其余 `{n_too_short:,}` 只采用市场层面波动率
print(
    f"{len(payloads):,} of {len(garch_symbols):,} stocks carry more than the "
    f"{GARCH_BURNIN}-session burn-in and are fitted; the other {n_too_short:,} take the "
    "market-level volatility"
)
_scheduled_blocks = sum(
    len(refit_boundaries(len(returns), GARCH_BURNIN, GARCH_REFIT_EVERY))
    for _, returns, _, _ in payloads
)
# 显示文字：日程上共 `{_scheduled_blocks:,}` 个区块
print(f"  {_scheduled_blocks:,} blocks on the schedule", flush=True)

# 使用 `process_cpu_count` 而非 `cpu_count`：它报告该进程实际可以使用的核心数，共享机器上的 CPU 亲和掩码或 cgroup 配额因而会缩小进程池。`cpu_count` 只报告硬件核心数，会不顾实际分配而用上所有核心。
workers = max(1, min(len(payloads), (os.process_cpu_count() or 2) - 1))
# 显示文字：正在 `{workers}` 个进程中拟合
print(f"  fitting across {workers} processes", flush=True)

# `payloads` 已持有拟合读取的数组和交易日清单，因此可删除生成它们的数据框。应当在 fork 之前清理，因为子进程会继承创建时仍存活的内容；这里涉及 0.32 GB。
del returns_panel

# fork 产生的子进程通过写时复制共享父进程的堆，在有操作写入前，内存页可保持共享。Python 循环垃圾回收器却会写入这些页：每次回收遍历受跟踪对象并更新对象头字段，触发包含对象的页面复制为私有页。于是即使子进程永远不读父进程的数据，也可能各自白白复制一部分。`freeze` 将已分配对象移到不再遍历的永久代。
#
# 可节省的上限取决于 *Python 对象*所占的堆。Polars 数据框的值位于回收器不跟踪的 Arrow 缓冲区，所以无论有多少行，上面的每个数据框本身都只算一个受跟踪对象。值得在此优化的是例外 `symbol_sessions`：按股票分别保存的清单包含 14.5M（1,450 万）个 `date` 对象。2026-09-10，在有 23 个子进程、相同形态的堆上实测，冻结后进程树的 Pss 为 0.66 GB；三次未冻结运行中为 0.77–1.06 GB，其差异还取决于回收器恰好何时启动。
gc.collect()
gc.freeze()
try:
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        walked = list(pool.map(garch_walk, payloads, chunksize=8))
finally:
    gc.unfreeze()

garch_df = (
    pl.concat(
        [
            pl.DataFrame(
                {
                    "symbol": [symbol] * len(values),
                    "timestamp": symbol_sessions[symbol],
                    "garch_cond_vol": values,
                }
            )
            for symbol, values, _ in walked
        ]
    )
    # 与市场状态列相同，将 `nan` 转为空值。理由也相同：预热期和不收敛区块用 `np.nan` 标记，但 Polars 将其当作浮点值，并不会将其识别为 null。
    .with_columns(pl.col("garch_cond_vol").fill_nan(None))
    .drop_nulls(subset=["garch_cond_vol"])
)
garch_fits = [record for _, _, fits in walked for record in fits]
garch_params = pl.DataFrame(garch_fits).with_columns(
    pl.Series(
        "fit_end_session",
        [symbol_sessions[record["symbol"]][record["fit_end"] - 1] for record in garch_fits],
    )
)

# 上面两个数据框都已构建，进程池返回的逐股票数组已无后续用途。
del walked, garch_fits, payloads, symbol_returns, symbol_sessions

# 显示文字：个股条件波动率：`{garch_df['symbol'].n_unique():,}` 只股票，共 `{garch_df.height:,}` 行，由 `{garch_params.height:,}` 次估计得到
print(
    f"Per-stock conditional volatility: {garch_df.height:,} rows on "
    f"{garch_df['symbol'].n_unique():,} stocks, from {garch_params.height:,} estimations"
)
assert garch_params["fit_end_session"].max() < holdout_start, (
    f"a volatility model read sessions through {garch_params['fit_end_session'].max()}, "
    f"inside the holdout opening {holdout_start}"
)
# 显示文字：所有拟合均在 `{holdout_start}` 前结束
print(f"  every fit ended before {holdout_start}")

# %% [markdown]
# 市场层面序列采用相同的向前遍历。历史不足以满足预热要求的股票会使用其结果；它本身也是一项特征：面板中心的波动率是同一交易日所有股票共用的市场层面变量。

# %%
_market_freeze_after = int(sum(1 for d in dates if d < holdout_start))
_, mkt_values, mkt_fits = garch_walk(("__market__", market_ret * 100, _market_freeze_after, dates))
mkt_garch_df = (
    pl.DataFrame({"timestamp": dates, "mkt_garch_vol": mkt_values})
    .with_columns(pl.col("mkt_garch_vol").fill_nan(None))
    .drop_nulls(subset=["mkt_garch_vol"])
)
# 显示文字：市场层面条件波动率：经 `{len(mkt_fits)}` 次估计，共得到 `{mkt_garch_df.height:,}` 个交易日的条件波动率，首个有值的交易日为 `{mkt_garch_df['timestamp'].min()}`
print(
    f"Market-level conditional volatility: {mkt_garch_df.height:,} sessions from "
    f"{len(mkt_fits)} estimations, first value {mkt_garch_df['timestamp'].min()}"
)

# %% [markdown]
# <a id="4b-what-re-estimating-moves"></a>
#
# ## 4b. 重新估计改变了什么
#
# 依照这个日程，每个序列在每个区块都要拟合一次，问题是参数变动是否足够大，值得这份开销。三项变换中有两项含参数可以追踪：GARCH 持续性 $\alpha + \beta$ 说明波动冲击要多久才衰减；两个 Wasserstein 质心之间的距离说明聚类发现的两个市场状态相隔多远。FFD 按构造没有需要估计的参数。
#
# 参数路径平坦，说明除保证特征仅用既往信息外，重估频率几乎没带来更多好处，一次拟合可能就足以产生类似数值；若路径大幅摆动，说明变换正在追逐移动的目标，读者评估该特征的权重时应考虑这一点。这里两个答案不同，体现了实测的意义：波动持续性在几乎每次估计后都接近同一值，而两个状态质心的最大间距几乎是最小间距的四倍。
#
# **每条路径各只取一条序列绘图**，即市场层面波动率模型与市场层面聚类，因此曲线变化反映参数变化，不混入面板成分的变动。如果将个股路径在横截面上汇集，波动同时来自两方面：系数会变，每年有足够历史可拟合的股票也会变。下图另以数值报告股票间的离散程度，不把它画成参数路径。
#
# 图中也展示了估计日程。每个标记位于该次拟合读取的最后一个交易日；左侧阴影表示尚不输出数值的预热期，竖虚线处停止重估，之后一直沿用开发期的最后一次估计。

# %%
_mkt_params = pl.DataFrame(mkt_fits).with_columns(
    pl.Series("fit_end_session", [dates[record["fit_end"] - 1] for record in mkt_fits]),
    # alpha + gamma/2 + beta。`gamma` 为杠杆系数，在本案例声明的对称设定下等于零；除以二得到对称冲击下非对称项的贡献。因此这里等于 alpha + beta，今后如果把 `model_based.garch.o` 声明为 1，该表达式也仍然表示持续性。
    (pl.col("alpha") + pl.col("gamma") / 2 + pl.col("beta")).alias("persistence"),
)

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=FIGSIZE["dual_v"], sharex=True, gridspec_kw={"hspace": 0.18}
)
ax1.plot(
    _mkt_params["fit_end_session"],
    _mkt_params["persistence"],
    color=COLORS["blue"],
    marker="o",
    ms=2.5,
    lw=0.9,
)
# 显示文字：市场 GARCH $\alpha+\beta$
ax1.set_ylabel(r"Market GARCH $\alpha+\beta$", fontsize=8)
ax2.plot(
    regime_fit_df["fit_end_session"],
    regime_fit_df["centroid_separation"],
    color=COLORS["copper"],
    marker="s",
    ms=2.5,
    lw=0.9,
)
# 显示文字：两个质心之间的距离
ax2.set_ylabel("Distance between\nthe two centroids", fontsize=8)
# 显示文字：该次拟合读取的最后一个交易日
ax2.set_xlabel("Last session the fit read")
for ax, burnin_end in (
    (ax1, dates[min(GARCH_BURNIN, len(dates) - 1)]),
    (ax2, dates[min(REGIME_BURNIN, len(dates) - 1)]),
):
    ax.axvspan(dates[0], burnin_end, color=COLORS["neutral"], alpha=0.12, lw=0)
    ax.axvline(holdout_start, color=COLORS["copper"], ls="--", lw=1.2)
# 显示文字：重新拟合能重现波动持续性，但状态间距会变
# 显示文字：每个标记表示一次重估；阴影为预热期，虚线为停止重估的位置
add_message_title(
    ax1,
    "Refits reproduce the volatility persistence but not the regime separation",
    subtitle="One marker per re-estimation. Shaded: burn-in. Dashed: re-estimation stops",
)
# 显示文字：两个面板共用重估日期轴。上图绘制市场波动率模型拟合的持续性，大部分样本中密集标记都靠近纵轴顶端，但有几次明显下探。下图显示两个状态质心间的距离，最大约为最小的四倍，在 2000 年代初及 2009 年前后走高，期间回落。每幅图左侧的阴影标出预热期，竖虚线标出重估停止之处。
show_with_alt(
    fig,
    "Two stacked panels against the date of each re-estimation, sharing a date axis. The "
    "upper panel plots the market volatility model's fitted persistence: a dense line of "
    "markers sitting close to the top of the axis for almost the whole sample, with a few "
    "sharp dips away from it. The lower panel plots the distance between the two regime "
    "centroids, which moves over a range of about four to one, rising into the early 2000s "
    "and again around 2009 and falling back between. A shaded band at the left of each panel "
    "marks the burn-in and a dashed vertical line marks where re-estimation stops.",
)

# %% [markdown] tags=["results"]
# **估计日程推进时，拟合参数变化多少？** 前两个范围来自图中各面板的市场层面序列。第三个范围则汇总每次个股估计，描述股票之间的分布差异。它衡量两只股票的行为可能多么不同，与同一只股票的系数如何随时间变化是两个不同的量。

# %%
# 显示文字：市场 GARCH 持续性，基于 `{_mkt_params.height}` 次估计：`{_mkt_params['persistence'].min():.4f}` 至 `{_mkt_params['persistence'].max():.4f}`，中位数 `{_mkt_params['persistence'].median():.4f}`
print(
    f"Market GARCH persistence over {_mkt_params.height} estimations: "
    f"{_mkt_params['persistence'].min():.4f} to {_mkt_params['persistence'].max():.4f}, "
    f"median {_mkt_params['persistence'].median():.4f}"
)
# 显示文字：两个 Wasserstein 质心的距离，基于 `{regime_fit_df.height}` 次估计：`{regime_fit_df['centroid_separation'].min():.5f}` 至 `{regime_fit_df['centroid_separation'].max():.5f}`
print(
    f"Distance between the two Wasserstein centroids over {regime_fit_df.height} "
    f"estimations: {regime_fit_df['centroid_separation'].min():.5f} to "
    f"{regime_fit_df['centroid_separation'].max():.5f}"
)
_stock_persistence = (
    garch_params["alpha"] + garch_params["gamma"] / 2 + garch_params["beta"]
).drop_nulls()
# 显示文字：个股持续性，基于 `{garch_params['symbol'].n_unique():,}` 只股票的 `{garch_params.height:,}` 次估计：中位数 `{_stock_persistence.median():.4f}`，四分位区间 `{_stock_persistence.quantile(0.25):.4f}` 至 `{_stock_persistence.quantile(0.75):.4f}`
print(
    f"Per-stock persistence over {garch_params.height:,} estimations on "
    f"{garch_params['symbol'].n_unique():,} stocks: median {_stock_persistence.median():.4f}, "
    f"interquartile {_stock_persistence.quantile(0.25):.4f} to "
    f"{_stock_persistence.quantile(0.75):.4f}"
)

# %% [markdown]
# <a id="5-assemble-the-panel"></a>
#
# ## 5. 组装面板
#
# 生成一个以股票和交易日为键的数据框。从合格的“股票—日期”组合出发，将三项变换连接上去。聚类与市场层面波动率每天各只有一个值，会广播给当天所有交易股票；分数阶差分与个股波动率则按两列键共同连接。
#
# 股票若因历史过短尚未完成波动率预热，就用市场层面的数值代替自己的波动率，避免输出行缺少条件波动率。

# %%
for _name, _frame in (("regime", wass_df), ("ffd", ffd_df), ("garch", garch_df)):
    assert _frame.height > 0, (
        f"the {_name} transform emitted nothing, so the column it contributes would be joined "
        "as an empty frame rather than raise"
    )

skeleton = df.select(["symbol", "timestamp"]).unique()

temporal = (
    skeleton.join(wass_df, on="timestamp", how="left")
    .join(ffd_df, on=["symbol", "timestamp"], how="left")
    .join(garch_df, on=["symbol", "timestamp"], how="left")
    .join(mkt_garch_df, on="timestamp", how="left")
    .with_columns(
        pl.coalesce(pl.col("garch_cond_vol"), pl.col("mkt_garch_vol")).alias("garch_cond_vol")
    )
    .sort(["symbol", "timestamp"])
)

temporal_feature_cols = [c for c in temporal.columns if c not in ("symbol", "timestamp")]
n_temporal_features = len(temporal_feature_cols)

# 所有变换已连到一个数据框，供连接的三张输入表及用于提取骨架的合格面板均已无用。`garch_df` 是例外：第 6 节记录来源时仍需统计它覆盖了多少只股票。
del skeleton, wass_df, ffd_df, mkt_garch_df, df

# %% [markdown]
# 缺失值须用 null 表示。当输入对数价格不是有限值时，`ffdiff` 返回浮点 NaN，而 Polars 不把它当成缺失：`drop_nulls` 会保留该行，之后任何涉及该值的汇总都会返回 NaN 而不是跳过，包括紧接着打印的汇总。所以在这里进行转换，不能等到写入时才做。`03_financial_features` 也出于同一原因转换其振荡指标中的 NaN。

# %%
_nan_columns = {
    c: int(temporal[c].is_nan().sum())
    for c in temporal_feature_cols
    if temporal.schema[c] in (pl.Float32, pl.Float64) and temporal[c].is_nan().any()
}
if _nan_columns:
    temporal = temporal.with_columns(pl.col(c).fill_nan(None) for c in _nan_columns)
# 显示文字：已在 `{n_temporal_features}` 个特征中的 `{len(_nan_columns)}` 个特征内将 NaN 转换为 null，共 `{sum(_nan_columns.values()):,}` 个值：`{sorted(_nan_columns)}`
print(
    f"NaN converted to null in {len(_nan_columns)} of {n_temporal_features} features, "
    f"{sum(_nan_columns.values()):,} values: {sorted(_nan_columns)}"
)
# 显示文字：`{n_temporal_features}` 个特征，`{temporal.height:,}` 行，涵盖 `{temporal['symbol'].n_unique():,}` 只股票和 `{temporal['timestamp'].n_unique():,}` 个交易日
print(
    f"\n{n_temporal_features} features on {temporal.height:,} rows, "
    f"{temporal['symbol'].n_unique():,} stocks, {temporal['timestamp'].n_unique():,} sessions"
)

# %% [markdown]
# <a id="what-the-assembled-panel-holds"></a>
#
# ### 组装后的面板包含什么
#
# 拟合型特征本来就要在估计窗口结束后才有值，因此应报告开头的缺口，不能断言它不存在。下游不易看出这个缺口：`sequence_dataset` 会把空特征转为 `0.0`，而归一化后的该值相当于特征均值。缺特征的一行因而会作为平均观测被拟合，不会报错。相同的覆盖范围还会写入摘要伴随文件，后续阶段可以直接对照，无需再手工测量。
#
# `first value`、`rows with a value` 和 `coverage` 计入全部输出行，包括留出期交易日。建模阶段会读取这些行以进行唯一一次留出期评分，因此若某列在此处无值，就意味着下游要读取的数据中确有缺失。
#
# `mean` 和 `std` 汇总特征的具体取值；留出期内的具体取值不允许本阶段查看。所以这两项只在开发期历史上计算。

# %%
_development = temporal.filter(pl.col("timestamp") < pl.lit(holdout_start).cast(pl.Date))
display(
    pl.DataFrame(
        [
            {
                "feature": c,
                "first value": temporal.filter(pl.col(c).is_not_null())["timestamp"].min(),
                "rows with a value": temporal[c].drop_nulls().len(),
                "coverage": temporal[c].drop_nulls().len() / temporal.height,
                "mean (development)": _development[c].drop_nulls().mean(),
                "std (development)": _development[c].drop_nulls().std(),
            }
            for c in temporal_feature_cols
        ]
    )
)
_scored = temporal.filter(in_validation_windows())
# 显示文字：模型实际读取各折验证交易日的数据。特征在这些交易日的覆盖情况如下：
print(
    "Coverage over the sessions the folds validate on, which is what a model actually reads: "
    + ", ".join(
        f"{c} {_scored[c].drop_nulls().len() / _scored.height:.1%}" for c in temporal_feature_cols
    )
)

# %% [markdown]
# <a id="6-write-the-artifact"></a>
#
# ## 6. 写入产物
#
# 面板的键为 `(symbol, timestamp)`。每个“股票—日期”组合只有一个值，因为本页所有估计都由日程限定，该日程不依赖后来哪个验证折挑出这行。下游按这两列左连接，不会放大行数。
#
# 写入前先检查文件应满足的各项条件：列集合与三种变换承诺输出的列完全相同；没有缺失值以 NaN 形式漏过；两列组成的键唯一；每个输出行都属于通过合格性筛选的股票和日期；没有行晚于留出期最后一个交易日。`write_model_based` 还要求键非空、无重复，且每个已声明特征列都不能全空。
#
# 写 parquet 时还会在旁边写一个小文件，即**摘要伴随文件**。摘要是数据框内数值的哈希，摘要相同意味着两个文件包含相同数值。伴随文件让读取者无须重跑就能确定产物的来源：它记录本次写出值的摘要、行数、标识一行的列、生成文件的笔记本、每个模型采用的估计日程，以及输入价格面板的摘要。最后一项就是第 1 节开头所作对照的依据，建模笔记本也据此确认要连接的特征与标签来自同一次下载。[`02_labels`](02_labels.ipynb) 与 [`03_financial_features`](03_financial_features.ipynb) 也为各自产物留下同样的记录。

# %%
EMITTED_FEATURES = [
    "wass_cluster",
    "wass_dist_min",
    "wass_dist_max",
    "wass_dist_ratio",
    "wass_tail_div",
    "ffd_log_price",
    "ffd_log_volume",
    "garch_cond_vol",
    "mkt_garch_vol",
]
assert sorted(temporal_feature_cols) == sorted(EMITTED_FEATURES), (
    f"emitted {sorted(temporal_feature_cols)} against declared {sorted(EMITTED_FEATURES)}"
)

# 不允许 NaN 写入产物。在第 5 节转换，在这里核实。
_still_nan = [
    c
    for c in temporal_feature_cols
    if temporal.schema[c] in (pl.Float32, pl.Float64) and temporal[c].is_nan().any()
]
assert not _still_nan, f"features reaching the artifact with NaN: {_still_nan}"

KEY_COLS = ["symbol", "timestamp"]
assert temporal.select(KEY_COLS).n_unique() == temporal.height, (
    f"{temporal.height - temporal.select(KEY_COLS).n_unique()} duplicate rows on {KEY_COLS}"
)
assert "fold" not in temporal.columns, (
    "a fold column reached the panel; the schedule is what bounds an estimate here"
)
assert temporal["timestamp"].max() <= holdout_end, (
    f"the panel reaches {temporal['timestamp'].max()}, past the holdout's last session "
    f"{holdout_end}, which no stage of this case study reads"
)
# 显示文字：共 `{temporal.height:,}` 行，每个合格的股票和交易日组合一行，无记录晚于 `{holdout_end}`
print(f"{temporal.height:,} rows, one per eligible stock-session, none past {holdout_end}")

# %%
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
output_path = FEATURES_DIR / "model_based.parquet"
record = write_model_based(
    temporal,
    output_path,
    keys=KEY_COLS,
    feature_columns=temporal_feature_cols,
    time_column="timestamp",
    fold_column=None,
    written_by=f"case_studies/{CASE_STUDY_ID}/04_model_based_features.py",
    inputs={"market_data": MARKET_DATA_DIGEST},
    metadata={
        "regime": {
            "burnin": REGIME_BURNIN,
            "refit_every": REGIME_REFIT_EVERY,
            "n_clusters": N_CLUSTERS,
            "window": WASSERSTEIN_WINDOW,
            "overlap": WASSERSTEIN_OVERLAP,
            "n_estimations": regime_fit_df.height,
        },
        "garch": {
            "burnin": GARCH_BURNIN,
            "refit_every": GARCH_REFIT_EVERY,
            "n_estimations": garch_params.height,
            "n_symbols": int(garch_df["symbol"].n_unique()),
        },
        "freeze_after": HOLDOUT_START,
    },
)
# 显示文字：已将 `{n_temporal_features}` 项特征保存至 `{display_path(output_path)}`
print(f"Saved {n_temporal_features} features to {display_path(output_path)}")
# 显示文字：model_based.parquet：`{record['n_rows']:,}` 行，摘要 `{record['digest']}`
print(f"model_based.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# <a id="7-what-each-column-ranks-on-its-own"></a>
#
# ## 7. 各列单独能给股票排出怎样的顺序
#
# 一列的**信息系数**是指在某日受评股票的横截面上，该列赋予各股票的特征值与实际后续收益之间的秩相关系数。每天一个相关系数组成序列，下面要汇总的是这个序列。
#
# 此处衡量的是每列**单独**的能力。它与每列的增量价值不是同一个问题。一列特征可能给横截面排得很好，但未提供阶段 03 矩阵之外的新信息；反之，一列单独几乎没有排名能力，在作为条件变量时仍可能很重要。要判断增量价值，须在相同折上分别用包含与不包含这些列的配置拟合，需要两份矩阵与一个模型，因此由 [`05_evaluation`](05_evaluation.ipynb) 处理。本节既不回答增量问题，也不作筛选。
#
# **只纳入评分交易日。** 下方数据框使用各交叉验证折验证窗口的并集，即后续阶段实际验证模型的那些交易日。此限制不是用来防止拟合泄漏的；估计日程已保证产物每行仅使用此前估计的参数。但如果只在模型根本没见到的交易日上算单变量 IC，就无法说明模型实际收到的特征表现。
#
# **边界按标签何时实现来定。** 最后一折的最后一个验证交易日观察到的那一行，其结果在 `LABEL_HORIZON` 个交易日后才确定；如果该日落在 `holdout_start` 当天或之后，这一行就读入了留出期结果。因此能用的最后一个决策日，其前瞻窗口必须在留出期开始前闭合。下方直接根据面板自己的交易日历推导边界。
#
# **按时间先后排序。** `cross_sectional_ic_series` 对返回日期排序。如果按各分区扫描的顺序拼接序列，再作 Newey-West 校正，所估计的滞后结构就基于时间的任意排列，标准误结果既不正确，也可能在不同运行间不稳定。
#
# **分别进行两种校正。** Newey-West 将 IC 序列自身的持续性计入每个特征的 t 统计量；Benjamini–Hochberg 则考虑同时尝试了多个特征。二者不能互相替代。
#
# **只对横截面统计量能够测量的特征评分。** 本笔记本的大部分输出都处在市场层面：Wasserstein 特征描述某日面板的中心，`mkt_garch_vol` 描述其波动率，因此同一日所有股票的取值相同。信息系数衡量的是*横截面内部*的相关；一列若没有横截面变异，就不存在可定义的横截面相关系数。即使评分辅助函数仍返回一个数，它也只是并列排名处理方式的产物。下方单元通过统计同一天内的不同取值数给输出列分类，只对实际可变的列评分。单独搁置哪些列由数据测量决定，无须手工维护一份清单。
#
# 暂时搁置不意味着特征没有价值。日度市场状态可以通过交互影响横截面排名，例如以市场状态为条件的动量与普通动量是不同信号，它也可以用于叠加择时。两者都需拟合模型，应由下游评估，这里的统计量均无法回答。

# %% [markdown]
# 标签终点是该股自身序列中往后的第 `LABEL_HORIZON` 个交易日，应从完整价格表读取。若只看合格行，读到的会是它下一次仍然符合条件的交易日，那是一个更晚的日期，且由决策之后发生的事情决定。
#
# 本节依赖两个断言。第一，各验证窗口不重叠，因为相关系数辅助函数按日期自连接，同一交易日若进入两次，就会无声倍增横截面。第二，每个受评行的标签都必须在留出期前确定。

# %%
_label_df = pl.read_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
label_col = PRIMARY_LABEL

_label_end = raw_df.select(
    "symbol",
    "timestamp",
    pl.col("timestamp").shift(-LABEL_HORIZON).over("symbol").alias("_label_end"),
)

_spans = sorted((f["test_start"], f["test_end"]) for f in folds)
for (_, earlier_end), (later_start, _) in zip(_spans, _spans[1:]):
    assert earlier_end < later_start, (
        f"validation windows overlap at {later_start}; a session would be scored twice"
    )

_val_rows = temporal.filter(in_validation_windows())

eval_df = (
    _val_rows.join(_label_df, on=["symbol", "timestamp"], how="inner")
    .join(_label_end, on=["symbol", "timestamp"], how="left")
    .filter(pl.col("_label_end") < holdout_start)
    .drop("_label_end")
)
assert eval_df["timestamp"].max() < holdout_start, "a scored row resolves inside the holdout"

# 显示文字：相对于 `{label_col}` 给 `{len(temporal_feature_cols)}` 列评分
print(f"Scoring {len(temporal_feature_cols)} columns against {label_col}")
# 显示文字：`{eval_df['timestamp'].n_unique():,}` 个交易日共 `{eval_df.height:,}` 个受评行，最后一项结果在 `{holdout_start}` 之前确定
print(
    f"  {eval_df.height:,} scored rows over {eval_df['timestamp'].n_unique():,} sessions, "
    f"the last resolving before {holdout_start}"
)

# %% [markdown]
# 计算当日相关系数所需的最小横截面取各日股票数中位数的一半。理由见 `02_labels`：在寥寥几只股票上算秩相关主要是噪声，固定门槛在一百只的面板与一千只的面板上也有不同意义。低于门槛的日期不向序列贡献观测。

# %%
_min_obs = int(eval_df.group_by("timestamp").len()["len"].median() // 2)
# 显示文字：某日有至少 `{_min_obs:,}` 只股票可排序时，才对该日评分
print(f"A date is scored when at least {_min_obs:,} stocks are ranked on it")

# %% [markdown]
# 哪些列具有横截面变异，应实际测量。对于典型交易日（取各日期不同值数量的中位数）只有一个不同取值的特征，按市场层面变量搁置。输出逐列打印计数，因此若数百只股票只有寥寥几种不同值，读者也能看出它只是*接近*常数，不能把它当作充分细分的横截面信息。

# %%
_variation = (
    eval_df.group_by("timestamp")
    .agg(pl.col(c).n_unique().alias(c) for c in temporal_feature_cols)
    .select(pl.col(c).median().alias(c) for c in temporal_feature_cols)
    .row(0, named=True)
)
CROSS_SECTIONAL = [c for c in temporal_feature_cols if _variation[c] > 1]
MARKET_LEVEL = [c for c in temporal_feature_cols if _variation[c] <= 1]

display(
    pl.DataFrame(
        [
            {
                "feature": c,
                "distinct_values_on_median_date": int(_variation[c]),
                "scored_below": _variation[c] > 1,
            }
            for c in temporal_feature_cols
        ]
    )
)
assert CROSS_SECTIONAL, "no emitted feature varies across the cross-section"

# %%
ic_rows = []
for feat in CROSS_SECTIONAL:
    _ic = cross_sectional_ic_series(
        eval_df,
        eval_df,
        pred_col=feat,
        ret_col=label_col,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=_min_obs,
    ).drop_nulls("ic")
    if _ic.height < 20:
        continue
    stats = compute_ic_hac_stats(_ic, ic_col="ic", label_horizon=LABEL_HORIZON)
    ic_rows.append(
        {
            "feature": feat,
            "n_dates": _ic.height,
            "ic_mean": stats["mean_ic"],
            "hac_se": stats["hac_se"],
            "hac_tstat": stats["t_stat"],
            "p_value": stats["p_value"],
        }
    )

temporal_ic = pl.DataFrame(ic_rows)
assert temporal_ic.height > 0, "no temporal feature carried enough scored dates to compute an IC"

_fdr = benjamini_hochberg_fdr(
    temporal_ic["p_value"].to_list(), alpha=FDR_ALPHA, return_details=True
)
temporal_ic = temporal_ic.with_columns(
    pl.Series("adjusted_p", list(_fdr["adjusted_p_values"])),
    pl.Series("significant_fdr05", list(_fdr["rejected"])),
).sort(pl.col("ic_mean").abs(), descending=True)

# %% [markdown] tags=["results"]
# **在验证行上考察各列单独的排序能力。** 被搁置的是横截面统计无法衡量的市场层面列。其余列中，第一个数是按各自 t 统计量通过 5% 水平的列数，第二个数是同时检验多列、经过 Benjamini–Hochberg 校正后仍通过的列数。

# %%
# 显示文字：共 `{len(temporal_feature_cols)}` 列，评分 `{temporal_ic.height}` 列（`{len(MARKET_LEVEL)}` 列因属于市场层面而搁置）；逐列检验显著的有 `{int((temporal_ic['p_value'] < FDR_ALPHA).sum())}` 列，经过 Benjamini–Hochberg 校正后为 `{int(_fdr['n_rejected'])}` 列
print(
    f"{temporal_ic.height} of {len(temporal_feature_cols)} columns scored "
    f"({len(MARKET_LEVEL)} set aside as market-level); "
    f"{int((temporal_ic['p_value'] < FDR_ALPHA).sum())} significant on their own and "
    f"{int(_fdr['n_rejected'])} after Benjamini-Hochberg"
)
display(temporal_ic.select("feature", "n_dates", "ic_mean", "hac_tstat", "significant_fdr05"))

# %% [markdown]
# 条形保留正负号，因为一个特征正向排序和另一个反向排序是两种不同信号，只按绝对值排序会掩盖这种区别。误差线为 $\pm2$ 个 Newey-West 标准误，填充表示经 Benjamini–Hochberg 校正仍拒绝该列的原假设。图中仅展示在股票之间取值不同的列，上表列出已搁置的列。与阶段 03 特征的对比留给 [`05_evaluation`](05_evaluation.ipynb)，由它在同一个数据框上评估两份矩阵。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
_order = temporal_ic.sort("ic_mean")
_ypos = np.arange(_order.height)
ax.barh(
    _ypos,
    _order["ic_mean"],
    xerr=2 * _order["hac_se"].to_numpy(),
    color=[
        COLORS["blue"] if s else COLORS["silver_muted"]
        for s in _order["significant_fdr05"].to_list()
    ],
    error_kw=dict(ecolor=COLORS["neutral"], lw=0.9),
    height=0.45,
)
ax.set_yticks(_ypos)
ax.set_yticklabels(_order["feature"].to_list(), fontsize=8)
ax.set_ylim(-0.6, _order.height - 0.4)
ax.axvline(0, color=COLORS["neutral"], lw=0.8)
# 显示文字：验证行上相对于 `{label_col}` 的平均信息系数
ax.set_xlabel(f"Mean information coefficient against {label_col}, validation rows")
# 显示文字：个股间有差异的特征列可呈现正向或反向排名能力
# 显示文字：带符号的平均 IC，误差线为两个 Newey-West 标准误；实心表示通过 BH 校正
add_message_title(
    ax,
    "The columns that vary across stocks rank in both directions",
    subtitle="Mean signed IC with two Newey-West standard errors. Filled: survives BH",
)
# 显示文字：每个受评特征一根水平条，数值是在评分交易日上与未来一天收益的平均信息系数；误差线为两个 Newey-West 标准误，竖线标出零值。共有三根条形：分数阶差分成交量向右，分数阶差分价格和条件波动率向左，距离相近。三者均为实心，表示通过错误发现率校正，且没有误差线跨零。
show_with_alt(
    fig,
    "One horizontal bar per scored feature, giving its mean information coefficient against "
    "the one-day forward return over the scored sessions, with a whisker of two Newey-West "
    "standard errors and a vertical line at zero. Three bars appear: the fractionally "
    "differenced volume extends to the right of zero and the fractionally differenced price "
    "and the conditional volatility extend to the left by a similar distance. All three are "
    "filled solid, marking them as surviving the false-discovery correction, and no whisker "
    "crosses the zero line.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **拟合型特征有两条可能泄漏未来信息的渠道，关闭一条并不能同时关闭另一条。** 一条取决于用哪些观测计算特征值，另一条取决于用哪些观测估计参数。按时间向前递推可以关闭第一条。要关闭第二条，拟合日程必须保证每次估计只使用严格早于待输出区块的历史数据。这样，从每个交易日来看都不会泄漏未来信息，无须等某个窗口过去才生效。
# 2. **估计日程限定估计所用的数据，验证折选择行。** 日程与之后哪一折读取某行无关，因此产物对每个股票与交易日组合只有一个值，仅按 `(symbol, timestamp)` 即可连接。这里仍从建模阶段使用的同一数据框确定各折边界，但仅用于确定第 7 节在哪些交易日评分。
# 3. **窗口按交易日计数，交易日取自交易所日历。** 历史归档中会有休市日期的零星成交记录。滚动平均、差分卷积和方差递推都按顺序读取输入，把相邻元素当作相邻交易日，因此一条零星记录就会悄然拉宽所有跨过它的窗口。先按交易所日历筛选，才能保证“二十一个交易日”确实指二十一个交易日。
# 4. **即使参数只用过去的数据估计，库返回的拟合结果对象也未必满足因果性要求。** `arch_model(...).fix(params)` 用传入的系数递推，并从传入的数组推导残差、用于初始化的回溯估计和方差边界。如果数组延伸到待输出区块的末尾，该区块的收益就会被用于计算日期早于这些收益的值。因此，初始值和边界必须在只能读取更早收益时计算，并与系数一起传递。
# 5. **在留出期开始前停止重新估计，并说明为何仍可为留出期生成特征值。** 这些变换读取价格，从不读取标签，因此可以使用完全在开发期交易日拟合的参数向前递推，*为留出期交易日*生成特征值，供建模阶段进行唯一一次留出期评分。参数估计不得读取留出期行情，`freeze_after` 保证了这一点。
# 6. **实测默认值体现的取舍。** 这里没有搜索差分阶数，也无须搜索。但只用几行代码就能衡量这个阶数保留了多少记忆、换来了多少平稳性，因此值得实际测量，而非仅仅引用已有说法。
# 7. **在模型接受验证的交易日上按时间顺序评分，并准确说明结果衡量的是什么。** 如果逐日 IC 序列按分区顺序排列，Newey-West 标准误就会基于打乱的时间顺序计算。多重检验校正与自相关校正各有作用。逐特征 IC 衡量的是边际关联，无论做多少项校正，都无法据此判断加入该特征能带来多少增量价值。
# 8. **报告统计量之前，先确认它能衡量该列。** 市场层面变换的大部分输出在同一交易日内为常数。若横截面上的取值全都相同，秩相关系数便没有定义，不能记为零。相关系数辅助函数接收这样的列仍会返回一个数，其数值取决于如何处理并列排名。因此应根据数据确定对哪些列评分，对无法衡量的列逐一列名并搁置，不纳入排名。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 大多数输出列都是市场层面变量，作为主效应不含横截面信息。第 7 节的不同取值计数指出了具体是哪些列。仍然输出这些列，是因为模型可以通过交互作用或择时叠加策略使用它们。这两种用途均未在此检验。
# - 对横截面中位数进行聚类，可以识别面板中心的移动。如果市场状态的变化表现为中心不变而尾部变宽，这种方法就无法识别。
# - 重新估计的频率由设计者选定。频率要足够高，以免参数严重陈旧，也要足够低，使整个面板的拟合能在一夜的计算预算内完成。第 4b 节测量了相邻两次估计之间参数的实际变动幅度。对波动率模型而言，变动不大。
# - 聚类输出的状态编号只能在产生该编号的那次拟合内比较，不能跨拟合比较，原因见第 2 节。`wass_dist_ratio` 携带相同的信息，又没有编号的可比性问题，因此应优先使用这一列。译注：根据第 2 节对该指标的定义，它保留的是对最近状态的匹配程度，不保留状态本身的方向。
# - 在每只股票的完整序列上运行变换，可以避免窗口把合格行数当作交易日数，但完整序列仍可能有缺口。一只股票停牌后再复牌，相邻两行可能相隔数月，移位、FFD 卷积和方差递推却都会将其视为相邻交易日。[`02_labels`](02_labels.ipynb) 的 D 节测量了这种情况在前瞻窗口中出现的频率。本笔记本没有按这类缺口对序列分段，因此复牌后首行的特征仍有一部分来自停牌前的数据。
