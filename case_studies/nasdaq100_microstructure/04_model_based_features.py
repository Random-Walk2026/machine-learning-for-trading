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
# <a id="nasdaq-100-microstructure-features-a-model-has-to-be-fitted-to-produce"></a>
#
# # NASDAQ-100 微观结构：需要拟合模型才能生成的特征
#
# **第 9 章：基于模型的特征提取**
#
# 上一阶段直接对历史 K 线做算术运算，得到买卖价差、已实现方差、成交量占比等特征。本阶段构建的特征只有在估计模型后才有数值：所得数值取决于用数据拟合出的参数，因此，用于估计参数的数据窗口也是特征信息集的一部分。这就是本笔记本的主题，A 节将阐明其中的道理。
#
# 下面三种方法都用于分钟级面板数据，按与普通算术运算的差异由小到大排列：
#
# | 方法 | 生成什么 | 估计什么 |
# |---|---|---|
# | HAR 回归 | 未来几分钟的方差预测值，以及上一次预测的误差 | 三个回归系数，每根 K 线都重新拟合 |
# | 滚动傅里叶变换 | 近期交易活动的波动有多少分布在各个频率上 | 无需估计，对窗口数据做固定变换 |
# | 深度为 2 的路径签名 | 价格、订单流和交易强度变化的先后顺序 | 无需估计，对窗口数据做固定变换 |
#
# **学完后你将能做到什么**
#
# - 将波动率预测分解为按不同历史窗口长度度量的分量，并随时间推进重新拟合，确保估计系数时不会用到预测之后的 K 线。
# - 将滚动窗口内的成交量转换为少量数值，并从中读出近期交易活动的重复程度。
# - 用一列模型可以使用的特征，概括一小段时间内价格和订单流谁先变化。
# - 写出以 K 线为键的特征表，不按折分行，并检查它是否覆盖每个已配置预测目标所需的全部窗口。
# - 衡量这些特征中是否有能对横截面上的股票排序的特征，并在计算标准误时考虑时间序列相邻观测之间的依赖性。
#
# **读取和写入的数据**
#
# - 通过 `load_nasdaq100_bars` 读取 AlgoSeek 分钟级历史数据，并从 `labels/` 下的标签文件中仅读取时间戳，用它们确定前向滚动窗口。
# - 写入 `features/model_based.parquet`，每个 (`timestamp`, `symbol`) 组合占一行，不设 `fold` 列，原因见 E 节。同目录下的 `.digest.json` 附属文件记录写入的内容及其数据来源。
#
# **先决条件**：必须先运行 [`02_labels`](02_labels.ipynb)，因为其输出定义了这里使用的窗口。无需先运行 [`03_financial_features`](03_financial_features.ipynb)，其输出仅用于连接后统计覆盖行数，不读取其中的特征值。
#
# **分别讲解这三种方法的笔记本**：
# [`09_har_rough_volatility`](../../09_model_based_features/09_har_rough_volatility.ipynb)、
# [`05_spectral_features`](../../09_model_based_features/05_spectral_features.ipynb)、
# [`06_path_signatures`](../../09_model_based_features/06_path_signatures.ipynb)。

# %%
# 中文说明
# NASDAQ-100 微观结构：基于模型的特征（第 9 章）。
"""NASDAQ-100 Microstructure: Model-Based Features (Ch9)."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.temporal import walk_forward_feature, write_model_based
from data import load_nasdaq100_bars
from utils.artifact_specs import resolve_label_buffer, resolve_label_horizon
from utils.cv_splits import generate_cv_splits, load_evaluation_config
from utils.data_quality import top_entities
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
START_DATE = "2020-01-01"
END_DATE = "2021-12-31"
MAX_SYMBOLS = 0
# 输出文件的写入位置。留空时使用生产路径，与本案例的其他特征文件放在一起。
# 缩小规模运行时，将此项设为临时目录，以免五只股票的预览结果覆盖包含 115 只股票的特征文件。
# 所有已登记的训练运行都通过文件哈希绑定到该文件。
# 读取路径始终不变：预览仍从已提交的数据文件中读取标签和面板数据，
# 因此运行的仍是本笔记本，而非一个规模更小的案例。
WORKSPACE = ""

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 本次运行依赖的各项设置都从 `config/setup.yaml` 读取，无需在这里手动填写。因此，修改案例声明的窗口或标签集后，本笔记本无需改动即可采用新配置。
# 下文的估计窗口属于本笔记本自身的模型设定，取自同一文件的 `model_based` 配置项。如果把窗口长度直接写在调用处，读者就必须到代码里找到那个数字，才能知道模型是用多长的数据拟合的。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
FEATURES_DIR = CASE_DIR / "features"
LABELS_DIR = CASE_DIR / "labels"
OUTPUT_DIR = Path(WORKSPACE) / "features" if WORKSPACE else FEATURES_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
EVAL_CFG = load_evaluation_config(CASE_STUDY_ID)
PRIMARY_LABEL = SETUP["labels"]["primary"]
CONFIGURED_LABELS = [PRIMARY_LABEL, *SETUP["labels"].get("variants", [])]
UNIVERSE = sorted(SETUP["universe"]["symbols"])
CALENDAR = EVAL_CFG["calendar"]
HOLDOUT_START = pd.Timestamp(EVAL_CFG["holdout_start"])
HOLDOUT_END = pd.Timestamp(EVAL_CFG["holdout_end"])
# 配置给出的是留出集的最后一个日期。解析为时间戳后，它指向该日零点，
# 早于当天所有盘中 K 线。因此，判断一根 K 线是否在留出集结束前时，
# 统一使用不含端点的上界。
HOLDOUT_END_EXCLUSIVE = HOLDOUT_END + pd.Timedelta(days=1)

# 每根 K 线长一分钟，因此以时长表示的期限可以精确换算成 K 线根数。
BAR = pd.Timedelta(minutes=1)
# 这里取标签所度量的期限，不取为防止标签重叠而留出的缓冲区。缓冲区多出一根 K 线，
# 因为标签需要读取自身期限结束后下一根 K 线的报价。如果按缓冲区长度对 IC 采样，
# 相邻观测之间的间隔就会与任何标签的实际期限都不相符。
LABEL_HORIZON = SETUP["labels"]["horizons"][PRIMARY_LABEL]
LABEL_HORIZON_BARS = int(pd.Timedelta(LABEL_HORIZON) // BAR)
IC_SAMPLE_STEP = LABEL_HORIZON_BARS

# 从 `setup.yaml::model_based` 读取模型设定，包括 HAR 回归计算收益率平方均值时采用的三个历史窗口长度、
# 每次重新拟合所用的历史长度、重新拟合的频率、每次拟合所需的最少有效观测数，
# 以及每个频谱和每条签名路径各自覆盖的窗口长度。
MODEL_BASED = SETUP["model_based"]
HAR_COMPONENTS = tuple(MODEL_BASED["har"]["components"])
HAR_FIT_WINDOW = MODEL_BASED["har"]["fit_window"]
HAR_REFIT_EVERY = MODEL_BASED["har"]["refit_every"]
HAR_MIN_TRAIN_OBS = MODEL_BASED["har"]["min_train_obs"]
# 重新拟合的窗口也是预热窗口：前向滚动中的首次估计读取 `HAR_FIT_WINDOW` 根 K 线，
# 从下一根 K 线起才有可用的参数。
HAR_BURNIN = HAR_FIT_WINDOW + 1
FFT_WINDOW = MODEL_BASED["spectrum"]["window"]
FFT_LOW_FREQ_PERIOD = MODEL_BASED["spectrum"]["low_frequency_period"]
SIG_WINDOW = MODEL_BASED["signature"]["window"]

# 交易所的常规交易时段。任何决策都不使用该时段以外的 K 线。
OPEN_HOUR, OPEN_MINUTE, CLOSE_HOUR = 9, 30, 16

# 下文的每张表都很短，可以完整展示。如果只显示十行再加一个省略号，
# 读者就只能相信未显示的部分也没有问题。
pl.Config.set_tbl_rows(40)

# %%
# 显示文字：样本：`{START_DATE}` 至 `{END_DATE}`，采用 `{CALENDAR}` 交易日历上的分钟 K 线。
print(f"Sample: {START_DATE} to {END_DATE}, minute bars on the {CALENDAR} calendar.")
# 显示文字：留出集从 `{HOLDOUT_START.date()}` 至 `{HOLDOUT_END.date()}`。不在留出集上做任何拟合，下文输出的数值也都不在留出集上度量。仍会为留出集写入特征，所用窗口都在留出集开始前结束，以便模型在留出集上评分时有输入可用。
print(
    f"The holdout runs {HOLDOUT_START.date()} to {HOLDOUT_END.date()}. Nothing is fitted on it "
    "and no number printed below is measured over it; features are still written for it, from "
    "windows that end before it, so that a model scored there has inputs."
)
# 显示文字：预测目标为 `{PRIMARY_LABEL}`，即未来 `{LABEL_HORIZON}`（`{LABEL_HORIZON_BARS}` 根 K 线）的收益率。本案例还配置了 `{', '.join(CONFIGURED_LABELS[1:])}`，这些目标的期限各不相同，各自需要不同的前向滚动划分，因此 B 节会为每个标签单独确定划分。
print(
    f"Predictions are made for {PRIMARY_LABEL}, the return over the next {LABEL_HORIZON} "
    f"({LABEL_HORIZON_BARS} bars). The case study also configures "
    f"{', '.join(CONFIGURED_LABELS[1:])}, whose horizons differ, and each of them asks for a "
    "different walk-forward split - which is why Section B resolves one per label."
)
# 显示文字：HAR 回归分别读取过去 `{HAR_COMPONENTS[0]}`、`{HAR_COMPONENTS[1]}` 和 `{HAR_COMPONENTS[2]}` 分钟的收益率平方，并用最近 `{HAR_FIT_WINDOW}` 根 K 线重新拟合。这个窗口足够长，能识别四个系数，也足够短，能让拟合跟上当天的变化，而不至于只反映整个季度的情况。
print(
    f"The HAR regression reads {HAR_COMPONENTS[0]}, {HAR_COMPONENTS[1]} and "
    f"{HAR_COMPONENTS[2]} minutes of squared returns and is refitted on the trailing "
    f"{HAR_FIT_WINDOW} bars: long enough for the four coefficients to be identified, short "
    "enough that the fit follows the day rather than the quarter."
)
# 显示文字：每个频谱覆盖 `{FFT_WINDOW}` 根 K 线，可分辨最长一小时的周期。每条签名路径覆盖 `{SIG_WINDOW}` 根 K 线，这是预期能观察到订单流与价格谁先变化的时间尺度。
print(
    f"Each spectrum spans {FFT_WINDOW} bars, which resolves periods up to an hour, and each "
    f"signature path spans {SIG_WINDOW} bars, which is the horizon over which order flow and "
    "price are expected to lead one another."
)
if MAX_SYMBOLS:
    # 显示文字：股票池仅保留 K 线数量最多的 `{MAX_SYMBOLS}` 只股票。
    print(f"Universe limited to the {MAX_SYMBOLS} symbols with the most bars.")

# %% [markdown]
# <a id="the-panel-this-notebook-reads"></a>
#
# ## 本笔记本读取的面板数据
#
# 历史数据中，每只股票每分钟占一行，记录该分钟结束时的买卖双方报价、按成交价相对当时报价的位置划分的成交量，以及在交易所外报告的成交量。这里只保留三种方法实际使用的列。原始数据共有六十多列，若把其余各列也保留下来，本笔记本的内存占用会增至三倍，而这些列在这里根本用不到。

# %%
READ = [
    "timestamp",
    "symbol",
    "close_bid_price",
    "close_ask_price",
    "volume",
    "finra_volume",
    "total_trades",
    "trade_at_bid",
    "trade_at_bid_mid",
    "trade_at_mid_ask",
    "trade_at_ask",
]

# 有了 `lazy=True`，上面的列投影才能发挥作用。`include_microstructure`
# 返回原始数据的完整模式，自身不做列投影。如果先执行查询再选列，就会把全部六十列读入内存，
# 最终却只保留十一列。推迟执行查询，可以把列投影、股票池筛选和交易时段筛选都下推到
# parquet 扫描阶段，这样只有本笔记本实际使用的行和列才会载入内存。
_lf = load_nasdaq100_bars(
    start_date=START_DATE,
    end_date=str(END_DATE),
    include_microstructure=True,
    symbols=UNIVERSE,
    lazy=True,
).select(READ)

if MAX_SYMBOLS:
    # 这里使用 `top_entities`，不在本地自行排序。面板中每只股票的报价都按同一套分钟网格补齐，
    # 因此，缩小股票池时用作排序依据的行数，对于在整个窗口内都有交易的股票都一样。
    # 按行数降序排列时，并列项沿用分组操作返回的顺序。Polars 不固定这个顺序，
    # 所以两次运行本笔记本的结果也可能不同。2026-09-05 在这里用同一缩减配置运行两次，
    # 选出的股票分别是 {AAPL, MSFT, TSLA} 和 {AMZN, FB,
    # GOOG}。共用的规则按股票代码打破平局，因此缩减版 04 读取的股票池
    # 与缩减版 02、03 和 05 写出的股票池相同。
    top_syms = top_entities(_lf, MAX_SYMBOLS)
    _lf = _lf.filter(pl.col("symbol").is_in(pl.Series("symbol", top_syms).implode()))
    # 显示文字：仅保留 `{MAX_SYMBOLS}` 只股票：`{top_syms}`
    print(f"Restricted to {MAX_SYMBOLS} symbols: {top_syms}")

_hour, _minute = pl.col("timestamp").dt.hour(), pl.col("timestamp").dt.minute()
df = (
    _lf.filter(
        ((_hour > OPEN_HOUR) | ((_hour == OPEN_HOUR) & (_minute >= OPEN_MINUTE)))
        & (_hour < CLOSE_HOUR)
    )
    .with_columns(pl.col("timestamp").dt.date().alias("session_date"))
    .collect()
)
del _lf

# %% [markdown]
# 数据供应商每天都提供补齐至 390 根 K 线的网格，即使交易所当天下午提前收盘也不例外。收盘后的 K 线沿用最后一次报价，届时已无法建仓，因此为那一分钟计算特征，描述的就是一个根本无法做出交易决策的时点。这里根据交易所日历确定每天的实际交易时长，并在构建任何特征之前删除填充的 K 线。因此，下文的特征只描述交易所开市期间的分钟。

# %%
_schedule = TradingCalendar(CALENDAR).calendar.schedule(start_date=START_DATE, end_date=END_DATE)
sessions = pl.DataFrame(
    {
        "session_date": [d.date() for d in _schedule.index],
        "session_bars": (
            (_schedule["market_close"] - _schedule["market_open"]).dt.total_seconds() // 60
        ).astype("int32"),
    }
)
SHORT = sessions.filter(pl.col("session_bars") < sessions["session_bars"].max())
_unscheduled = set(df["session_date"].unique()) - set(sessions["session_date"])
assert not _unscheduled, f"{len(_unscheduled)} session dates are not on the {CALENDAR} calendar"

_minute_of_day = (
    pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
    + pl.col("timestamp").dt.minute().cast(pl.Int32)
    - (OPEN_HOUR * 60 + OPEN_MINUTE)
)
_padded = df.height
df = (
    df.join(sessions, on="session_date", how="inner")
    .filter(_minute_of_day < pl.col("session_bars"))
    .drop("session_bars")
    .sort(["symbol", "timestamp"])
)
# 显示文字：交易日历共安排 `{sessions.height}` 个交易日，其中 `{SHORT.height}` 个提前收盘
print(f"{sessions.height} scheduled sessions, {SHORT.height} of them early closes")
# 显示文字：已删除预定收盘时间之后的 `{_padded - df.height:,}` 根填充 K 线
print(f"{_padded - df.height:,} padded bars dropped past the scheduled close")

# %% [markdown]
# 开始计算前，先看面板数据的构成：有多少只股票、历史跨度多长，
# 以及一只股票平均在每个交易日里实际交易了多长时间。

# %%
sessions_seen = df.group_by("session_date").agg(pl.col("symbol").n_unique().alias("symbols"))
symbol_sessions = df.group_by("session_date", "symbol").agg(pl.len().alias("bars"))
display(
    pl.DataFrame(
        {
            "quantity": [
                "symbols",
                "sessions",
                "minute bars",
                "first bar",
                "last bar",
                "median bars a name trades in a session",
                "median names quoting per session",
            ],
            "value": [
                f"{df['symbol'].n_unique():,}",
                f"{df['session_date'].n_unique():,}",
                f"{df.height:,}",
                str(df["timestamp"].min()),
                str(df["timestamp"].max()),
                f"{symbol_sessions['bars'].median():,.0f}",
                f"{sessions_seen['symbols'].median():,.0f}",
            ],
        }
    )
)

# %% [markdown]
# <a id="the-series-the-three-procedures-read"></a>
#
# ### 三种方法读取的序列
#
# **报价中点**是买价和卖价的平均值，代表买卖双方均未支付价差时的价格。其一分钟对数变动构成收益率序列，下文所有波动率相关指标均由此计算。序列在每个交易日开盘时重新开始，因此一分钟收益率不会包含隔夜价格变动。
#
# **有符号成交量**等于卖价一侧的成交量减去买价一侧的成交量。买方主动跨越价差成交占优时，该值为正。除以同一统计范围内的总成交量后，就得到介于 -1 和 1 之间的占比，可以用来比较交投活跃和交投清淡的股票。分母必须包含场内和场外**两者**的成交量，因为分子按成交价相对报价的位置分组统计，覆盖该根 K 线内的每笔交易，包括向 FINRA 交易报告设施而非交易所报告的交易。单用 `volume` 只会计入交易所成交量，场外交易活跃时占比就会超过一。下文用断言实际检验这个界限。
#
# **成交笔数**是 C.3 节签名路径的第三个维度，直接取自原始数据。它表示一根 K 线的成交量由多少笔独立交易构成，因此能区分一笔大额成交和一百笔小额成交。

# %%
TRADED_VOLUME = (pl.col("volume") + pl.col("finra_volume")).clip(lower_bound=1)
signed_vol = (pl.col("trade_at_ask") + pl.col("trade_at_mid_ask")) - (
    pl.col("trade_at_bid") + pl.col("trade_at_bid_mid")
)
mid = (pl.col("close_bid_price") + pl.col("close_ask_price")) / 2

df = df.with_columns(mid_close=mid)
df = df.filter(pl.col("mid_close").is_not_null() & (pl.col("mid_close") > 0))

group_cols = ["symbol", "session_date"]
df = df.with_columns(
    r1m=(pl.col("mid_close").log() - pl.col("mid_close").log().shift(1).over(group_cols)),
    signed_vol=signed_vol,
    signed_vol_share=(signed_vol / TRADED_VOLUME),
    bar_of_day=pl.col("timestamp").rank("ordinal").over(group_cols).cast(pl.Int32) - 1,
)

_worst = df["signed_vol_share"].abs().max()
assert _worst <= 1.0 + 1e-9, (
    f"signed volume share reaches {_worst:.3f}: the denominator does not cover the numerator"
)
# 显示文字：有符号成交量占比始终在 [-1, 1] 内，最大绝对值为 `{_worst:.3f}`。
print(f"Signed volume share stays inside [-1, 1]; the largest magnitude is {_worst:.3f}.")

# 在此计算实际使用的面板数据的摘要值，使它精确对应三种方法读取的数据行。
# E 节末尾会将其写入特征文件的附属文件。
RAW_DIGEST = value_digest(df.select(READ))
# 显示文字：分钟级面板数据摘要值：`{RAW_DIGEST}`
print(f"Minute panel digest: {RAW_DIGEST}")

# %% [markdown]
# <a id="a-why-a-fitted-feature-is-different"></a>
#
# ## A. 通过拟合得到的特征有何不同
#
# 金融特征是历史 K 线的函数。具体写出来，就是算术运算：取最近三十个报价中点，求其标准差，就得到了特征值。两个人用同样的三十根 K 线会得到相同的结果，到了 10:46，10:45 的结果也不会改变。
#
# 基于模型的特征则是*从 K 线估计出的参数*的函数。10:45 的 HAR 预测值是三个已实现方差的加权和，权重来自对某一段历史数据的回归。即使三个方差不变，换一段历史数据，预测值也会改变。因此，特征的信息集包括直接读取的窗口，**加上**估计参数时用到的每一根 K 线。
#
# 即使代码看不出明显的错误，前视偏差也可能由此渗入整组特征。如果只在全样本上拟合一次回归，权重就会把样本末尾的信息带入样本开头做出的预测。这样一来，每个预测都在一定程度上概括了后来才发生的事。预测看起来会不错，由此得到的回测结果看起来会更好，但当时谁也得不到这两种结果。
#
# 为消除前视偏差，必须将估计窗口纳入特征定义，并确保窗口始终位于所描述的 K 线之前。这里的构造方式本身就满足这一点：每到一根 K 线，都用紧邻它之前的一段数据重新拟合 HAR。因此，10:45 的权重由截至 10:44 的 K 线估计得出，无须考虑这次拟合属于哪一折。傅里叶变换和路径签名则完全不需要估计参数，只对回溯窗口做固定变换。把它们放在这里，是为了让读者在了解 HAR 的前视风险后，再看看没有参数需要确定估计时点时，遵守同一原则要付出怎样的代价。
#
# 由此得到的两点贯穿本笔记本余下部分。第一，特征值完全不依赖前向滚动划分，所以 E 节写出的特征文件不含折编号列：不同折的特征值无需区分，针对某个标签拟合时，按该标签自身的边界选行即可。如果一个案例的模型每折只拟合一次，就不能这样做，E 节会说明这种情况下有什么不同。第二，*诊断统计量*不会自动获得同样的保护：输出一个描述特征的数值，与估计参数一样可能读到留出集。因此，接下来要先确定各折的边界，再做任何计算或输出。

# %% [markdown]
# <a id="b-the-fold-contract"></a>
#
# ## B. 各折划分必须满足的条件
#
# 前向滚动划分把历史数据分为训练窗口及随后紧接的验证窗口，两者之间留出足够长的间隔，确保最后一次训练决策的结果在验证窗口开始前已经实现。间隔宽度取决于预测期限，因此**每个预测目标都有自己的划分**：五分钟收益率要隔开五分钟，六十分钟收益率要隔开一小时，两者的训练窗口终点和验证窗口终点各不相同。
#
# 本案例配置了多个期限不同的预测目标，所以本笔记本为每个目标单独确定划分，不共用一套划分。每套划分均从该目标自身的标签文件推导，下游的 `load_modeling_dataset` 使用的也是这张表。各折边界是时间戳索引中的位置，如果改用其他表，例如价格面板，或已删除预热行的特征表，两个索引相差多少个时间戳，各个边界就会随之偏移多少。这样生成的特征文件所对应的折，就与下游实际需要的折不一致。

# %%
label_splits: dict[str, list[dict]] = {}
label_timeline_digest: dict[str, str] = {}
for label in CONFIGURED_LABELS:
    label_path = LABELS_DIR / f"{label}.parquet"
    if not label_path.exists():
        raise FileNotFoundError(f"{label} is configured but not built - run 02_labels.py first.")
    label_ts = pl.scan_parquet(label_path).select("timestamp").unique().collect()
    label_timeline_digest[label] = value_digest(label_ts)
    label_splits[label] = generate_cv_splits(
        label_ts,
        case_study_id=CASE_STUDY_ID,
        label_buffer=resolve_label_buffer(CASE_STUDY_ID, label, SETUP),
        outcome_horizon=resolve_label_horizon(CASE_STUDY_ID, label, SETUP),
        date_col="timestamp",
    )

splits = label_splits[PRIMARY_LABEL]
N_FOLDS = len(splits)
assert all(len(s) == N_FOLDS for s in label_splits.values()), (
    "the configured labels do not agree on how many folds there are"
)

display(
    pl.DataFrame(
        [
            {
                "label": label,
                "seals": resolve_label_buffer(CASE_STUDY_ID, label, SETUP),
                "fold": s["fold"],
                "train_start": s["train_start"],
                "train_end": s["train_end"],
                "val_start": s["val_start"],
                "val_end": s["val_end"],
            }
            for label, label_split in label_splits.items()
            for s in label_split
        ]
    ).sort(["fold", "label"])
)

# %% [markdown]
# 下一个代码单元实际检验这些条件。第一项检查确保每个训练窗口都不与用于给它评分的验证窗口重叠。第二项检查约束的是监督学习的目标值：$t$ 时点的验证 K 线所对应的结果要到 $t + h$ 才能确定，所以一个目标能使用的最后一根验证 K 线，应比留出集起点至少早 $h$，而不能只早一根 K 线。对每个已配置的目标都要做这两项检查，因为满足十五分钟收益率要求的划分，可能不满足六十分钟收益率的要求。

# %%
for label, label_split in label_splits.items():
    seal = pd.Timedelta(resolve_label_buffer(CASE_STUDY_ID, label, SETUP))
    for s in label_split:
        assert pd.Timestamp(s["train_end"]) < pd.Timestamp(s["val_start"]), (
            f"{label} fold {s['fold']}: training window runs into its own validation window"
        )
        assert pd.Timestamp(s["val_end"]) + seal <= HOLDOUT_START, (
            f"{label} fold {s['fold']}: a validation outcome resolves inside the holdout"
        )
# 显示文字：每个目标的 `{N_FOLDS}` 折均满足上述条件，共检查了 `{len(label_splits)}` 个目标。
print(f"The contract holds for {N_FOLDS} folds on each of {len(label_splits)} targets.")

# %% [markdown]
# 四个目标的期限相差若干分钟，因此同一折的起止时间也相差若干分钟。一折所需覆盖的范围，要从所有目标中最早的训练起点一直延伸到最晚的验证终点，而下游覆盖检查恰好就是按分钟计数。
#
# 这些范围规定了特征文件要覆盖哪些时段，无须作为标记写入文件。E 节按每根 K 线写一行，不设折编号列，因此这里不决定模型读取哪些行，选行依据是所拟合标签的边界。这些范围用于 E 节的覆盖检查和下图。

# %%
fold_window = {
    s["fold"]: (
        min(
            pd.Timestamp(x["train_start"])
            for sp in label_splits.values()
            for x in sp
            if x["fold"] == s["fold"]
        ),
        max(
            pd.Timestamp(x["val_end"])
            for sp in label_splits.values()
            for x in sp
            if x["fold"] == s["fold"]
        ),
    )
    for s in splits
}
for fold, (start, end) in sorted(fold_window.items()):
    # 显示文字：第 `{fold}` 折需要覆盖 `{start}` .. `{end}`
    print(f"  Fold {fold} needs {start} .. {end}")
# 显示文字：第 `{N_FOLDS}` 折需要从 `{min((w[0] for w in fold_window.values()))}` 到 `{HOLDOUT_END.date()}` 的每根 K 线，并使用留出集开始前的全部数据训练。
print(
    f"  Fold {N_FOLDS} needs every bar from {min(w[0] for w in fold_window.values())} to "
    f"{HOLDOUT_END.date()}, and is trained on everything before the holdout opens."
)


# %%
def validation_rows(frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 仅保留数据表中属于主目标各折验证窗口的行。
    #
    # 本笔记本的每项诊断都经过这个函数。特征表本身没有折编号列，直接用它计算的统计量会覆盖整张表的时间范围，包括留出集。这里应使用主目标的窗口，因为 C、D 和 F 节的统计结果都针对这一目标。
    """Restrict a frame to the validation windows of the primary target's folds.

    Every diagnostic in this notebook goes through this function. The feature frame carries no
    fold column of its own, so a readout built straight from it spans whatever the frame spans,
    holdout included. The primary target's windows are the right ones here because that is the
    target the readouts in Sections C, D and F are about.
    """
    return pl.concat(
        [
            frame.filter(
                (pl.col("timestamp") >= pd.Timestamp(s["val_start"]))
                & (pl.col("timestamp") <= pd.Timestamp(s["val_end"]))
            ).with_columns(pl.lit(s["fold"], dtype=pl.Int32).alias("fold"))
            for s in splits
        ]
    )


# %% [markdown]
# **图 F1** 展示了特征文件必须覆盖的时间范围。每个验证折都包含一段训练期和随后的验证期。最上面一行对应留出集，该折的训练 K 线全部位于留出集开始之前。这样，在留出集上给模型评分时有特征可用，而这些特征的构建均未使用留出集数据。读图时应注意，没有任何训练期的 K 线落在分界线右侧。
#
# 特征文件覆盖图中所有时段的并集，每根 K 线占一行。图中画的是后续需要从文件中读取的范围，并非文件内的数据布局。

# %%
# 按折编号排序，使图中各行的顺序由本单元确定，不依赖 `generate_cv_splits` 恰好返回的顺序。
# Plotly 按类别首次出现的顺序从下往上排列分类轴。如果不排序，划分列表中的第一折就会出现在最下方，
# 而重新给各折编号恰恰会改变这一点。目前绘制的图没有变化；排序的作用是，即使编号改变，
# 下方的描述也仍然准确。
spans = [
    (f"Fold {s['fold']}", kind, pd.Timestamp(s[f"{key}_start"]), pd.Timestamp(s[f"{key}_end"]))
    for s in sorted(splits, key=lambda s: s["fold"])
    for kind, key in (("Training bars", "train"), ("Validation bars", "val"))
]
spans += [
    (
        f"Fold {N_FOLDS}",
        "Training bars",
        min(w[0] for w in fold_window.values()),
        HOLDOUT_START,
    ),
    (f"Fold {N_FOLDS}", "Holdout bars", HOLDOUT_START, HOLDOUT_END_EXCLUSIVE),
]
span_colors = {
    "Training bars": COLORS["blue"],
    "Validation bars": COLORS["amber"],
    "Holdout bars": COLORS["recede"],
}

fig = go.Figure()
seen = set()
for row, kind, start, end in spans:
    fig.add_trace(
        go.Scatter(
            x=[start.isoformat(), end.isoformat()],
            y=[row, row],
            mode="lines",
            line={"width": 16, "color": span_colors[kind]},
            name=kind,
            legendgroup=kind,
            showlegend=kind not in seen,
        )
    )
    seen.add(kind)

fig.add_vrect(
    x0=HOLDOUT_START.isoformat(),
    x1=HOLDOUT_END_EXCLUSIVE.isoformat(),
    fillcolor=COLORS["recede"],
    opacity=0.12,
    line_width=0,
    layer="below",
)
fig.add_vline(x=HOLDOUT_START.isoformat(), line_dash="dash", line_color=COLORS["negative"])
fig.update_layout(
    title=(
        "Every fold trains left of the validation span it is scored on"
        "<br><sup>The dashed rule is where the holdout opens and the shaded region is the"
        "<br>holdout itself. The last fold is the one written so that a model scored on the"
        "<br>holdout has features there; its training bars all predate the rule. Spans overlap"
        "<br>between folds because the fold tag selects rows rather than changing values.</sup>"
    ),
    xaxis_title="Session",
    yaxis_title="",
    height=460,
    margin={"l": 90, "t": 140},
)
# 显示文字：水平时间轴以交易日为刻度，每折一行，编号最小的折在最下方。除顶行外，每行都是一个验证折：较长的深海军蓝色条表示训练期，随后较短的琥珀色条表示用来评分的验证期。各验证窗口位于时间轴上的不同位置，不同行的训练期则有重叠，因为折标记只用于选行，不改变数值。红色虚线标出留出集的起点，右侧的阴影带表示留出集。顶行是为留出集额外写出的一折，没有验证期色条：训练期色条从左边缘延伸至虚线，浅灰色的留出期色条位于阴影带内，晚于所有验证窗口。各行的训练期色条均未越过虚线。
show_plotly_with_alt(
    fig,
    "Horizontal timeline with one row per fold on a session axis, lowest-numbered fold at the "
    "bottom. Every row below the top is a validation fold: a long dark navy training bar "
    "followed by the shorter amber validation bar it is scored on. The validation windows sit "
    "at different points along the axis and the training bars overlap between rows, because a "
    "fold tag selects rows rather than changing values. A dashed red rule marks where the "
    "holdout opens and a shaded band to its right is the holdout itself. The top row is the "
    "extra fold written for the holdout and has no validation bar: its training bar runs from "
    "the left edge up to the rule and its light grey holdout bar sits inside the band, later "
    "than every validation window. No training bar of any row crosses the rule.",
)

# %% [markdown]
# <a id="c-one-section-per-model-what-it-infers-and-why-it-cannot-see-ahead"></a>
#
# ## C. 逐个模型解读：它推断什么，为何看不到未来
#
# 三种方法都读取一个回溯窗口，为窗口末端对应的 K 线写入一个值。窗口按每只股票自身的 K 线根数计量，而一只股票的 K 线由各交易日的数据首尾相接而成。因此，如果从当天开盘至今的 K 线数不足一个窗口，窗口就会跨过隔夜间隔。收益率序列本身不会跨夜：`r1m` 在每次开盘时为空，在下文的窗口中按零处理。但聚合计算并未在开盘时重新开始，所以用于描述早盘 K 线的数据有一部分来自前一交易日的下午。
#
# 受影响的行数占比等于窗口长度除以交易时段长度，这一点值得实际度量。`bar_of_day` 表示一行在当日交易时段内的位置，因此，若某一行的 `bar_of_day` 小于窗口长度，其窗口就跨过了隔夜间隔。生产系统会把每个窗口限制在同一交易时段内。这里保留这种近似处理，是为了看清简化做法的代价，以及代价如何随窗口变长而增加。正因如此，拟合窗口取能够识别回归系数的最短长度，而不取可用的最长长度。

# %%
_bod = validation_rows(df.select("timestamp", "bar_of_day"))
display(
    pl.DataFrame(
        {
            "window": ["signature path", "spectrum", "HAR components", "HAR fit window"],
            "bars": [SIG_WINDOW, FFT_WINDOW, HAR_COMPONENTS[-1], HAR_FIT_WINDOW],
            "share of rows reaching across a session gap": [
                f"{_bod.select((pl.col('bar_of_day') < w).mean()).item():.1%}"
                for w in (SIG_WINDOW, FFT_WINDOW, HAR_COMPONENTS[-1], HAR_FIT_WINDOW)
            ],
        }
    )
)
del _bod

# %% [markdown]
# <a id="c1-har-a-variance-forecast-built-from-three-lengths-of-history"></a>
#
# ### C.1 HAR：利用三种历史窗口长度预测方差
#
# 已实现波动率具有持续性，而且这种持续性同时存在于多个时间尺度上：过去五分钟、过去一刻钟和过去一小时的情况都能提供信息，并且提供的信息各不相同。异质自回归模型（Corsi, 2009）是同时利用三者最简单的方法：以下一期已实现方差为因变量，以这三个窗口各自的已实现方差为自变量，做线性回归：
#
# $$RV_{t+1}^{(5)} = c + \beta_5 \, RV_t^{(5)} + \beta_{15} \, RV_t^{(15)} + \beta_{60} \, RV_t^{(60)} + \varepsilon_{t+1}$$
#
# Corsi 最初采用一天、一周和一个月三个分量，理由是不同市场参与者回顾的历史长度各不相同。将同样的思路用于分钟级数据，就得到几分钟、一刻钟和一小时三个尺度，也就是这里的三个分量。
#
# 由此得到两个特征。**预测值**是将拟合结果代入方程右侧得到的值，表示模型对未来几分钟方差的预测。**残差**是上一次预测的误差，即已实现方差减去此前对它作出的预测。两个特征之中，残差更值得关注，因为较大的正残差表示出现了近期走势未曾预示的额外波动：可能是新消息，也可能是流动性事件，总之是仅凭波动的持续性无法预见的变化。
#
# 期限为 $w$ 的已实现方差，取 $t$ **之前** $w$ 根 K 线的一分钟收益率平方的均值。因此，$t$ 时点的值绝不包含 $t$ 时点的 K 线。


# %%
def build_har_features_intraday(
    r1m: np.ndarray, components: tuple[int, int, int] = HAR_COMPONENTS
) -> dict[str, np.ndarray]:
    # 中文说明
    # HAR 三个期限各自的已实现方差。
    #
    # 每个窗口的右端点都是 ``t``，但不含该端点，因此 ``t`` 时点的值只取决于严格早于 ``t`` 的 K 线。
    """Realized variance at each of the three HAR horizons.

    Every window ends at ``t`` exclusive, so the value at ``t`` is a function of bars strictly
    before ``t``.
    """
    n = len(r1m)
    r2 = r1m**2
    window_5, window_15, window_60 = components

    rv_5 = np.full(n, np.nan)
    rv_15 = np.full(n, np.nan)
    rv_60 = np.full(n, np.nan)

    for t in range(window_60, n):
        rv_5[t] = np.mean(r2[t - window_5 : t])
        rv_15[t] = np.mean(r2[t - window_15 : t])
        rv_60[t] = np.mean(r2[t - window_60 : t])

    return {"rv_5m": rv_5, "rv_15m": rv_15, "rv_60m": rv_60}


# %% [markdown]
# 每根 K 线都用紧邻其前的一段历史数据重新拟合回归模型。这是以数据所允许的最细时间粒度落实 A 节的原则：描述 K 线 $t$ 的系数来自一项回归，其最后一个观测是 K 线 $t-1$，因此没有哪个窗口会让参数估计用到它所描述的那根 K 线的信息。如果重新拟合时可用观测少于 `HAR_MIN_TRAIN_OBS` 个，就跳过这次拟合，不勉强使用剩余观测，该根 K 线保留空值。
#
# 逐步向前推进拟合的调度逻辑没有写在这里。所有需要拟合模型的案例都由 `case_studies/utils/temporal.py` 中的 `walk_forward_feature` 统一调度。拟合型特征有两个信息来源：计算特征值用到的 K 线，以及估计参数用到的 K 线。调度机制确保两者都不晚于所描述的那根 K 线。本笔记本提供 HAR 特有的两部分：如何从一个重拟合窗口估计系数，以及如何用这些系数生成一根 K 线的预测值。
#
# `apply_scope="block"` 对应后一部分。GARCH 模型或卡尔曼滤波器必须从序列起点一路运行到所描述的 K 线，因此框架会传入从序列起点到当前数据块的所有行。HAR 预测只需将该根 K 线的三个回归变量与系数做点积，无须再传入更早的数据，因此框架只传入当前数据块。在 174,000 根 K 线上逐根重新拟合时，两种做法有实质差别：如果每次都传入序列前缀，每只股票就需要传入 1.5e10 行，最终只保留 174,000 行。


# %%
def fit_har_window(block: np.ndarray) -> np.ndarray:
    # 中文说明
    # 以三个分量为自变量，对下一根 K 线的短期方差做最小二乘回归。
    #
    # ``block`` 是一个重拟合窗口，形状为 ``(fit_window, 4)``：每根 K 线对应一行，前三列是回归变量，最后一列是因变量，即下一根 K 线的短期方差。将目标值放在同一数组的一列中，就能把拟合限制在调度程序传入的窗口内。从窗口外读取目标值，会引入调度程序未允许使用的观测。
    """Least squares of the next bar's short-horizon variance on the three components.

    ``block`` is one refit window, ``(fit_window, 4)``: the three regressors at each bar,
    followed by the value being regressed on them, which is the short-horizon variance of the
    bar after. Carrying the target as a column of the same array is what keeps the fit inside
    the window the schedule handed over - a target read from outside it would be an
    observation the schedule never sanctioned.
    """
    regressors = np.column_stack([np.ones(len(block)), block[:, :3]])
    target = block[:, 3]
    usable = np.isfinite(target) & np.all(np.isfinite(regressors), axis=1)
    if usable.sum() < HAR_MIN_TRAIN_OBS:
        raise ValueError(
            f"{usable.sum()} usable observations in the refit window, "
            f"below the declared {HAR_MIN_TRAIN_OBS}"
        )
    return np.linalg.lstsq(regressors[usable], target[usable], rcond=None)[0]


def apply_har(beta: np.ndarray, block: np.ndarray) -> np.ndarray:
    # 中文说明
    # 数据块中每根 K 线的预测值，以及生成该预测值的系数。
    #
    # 系数随预测值一同返回，因为 D 节要用它们判断拟合主要依赖三个时间尺度中的哪一个。系数与预测值一样，都是逐根 K 线生成的。
    """The forecast for each bar of the block, and the coefficients that produced it.

    The coefficients travel with the forecast because Section D reads them: they are what says
    which of the three horizons the fit is leaning on, and they exist per bar for the same
    reason the forecast does.
    """
    regressors = np.column_stack([np.ones(len(block)), block[:, :3]])
    forecast = np.where(np.all(np.isfinite(regressors), axis=1), regressors @ beta, np.nan)
    return np.column_stack([forecast, np.tile(beta[1:], (len(block), 1))])


# %% [markdown]
# 逐只股票处理：构造三个回归变量，在这些变量上滚动拟合，同时保留系数和特征。函数返回前，对每只股票的每个交易日只保留一组系数，因为 D 节关注的是拟合结果在数月间如何变化。要回答这个问题，两千万行数据并不比五万行更有用。


# %%
def compute_har_per_symbol(
    symbol_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 单只股票各交易日的 HAR 特征和滚动回归系数。
    """HAR features and rolling coefficients for one symbol's sessions."""
    r1m = symbol_df["r1m"].to_numpy().copy()
    r1m = np.nan_to_num(r1m, nan=0.0)

    har_regs = build_har_features_intraday(r1m)
    rv_5 = har_regs["rv_5m"]
    # 第四列是目标值，即下一根 K 线的短期方差。
    # 目标值存放在同一数组的一列中，而不作为第二个参数传入，因为向前滚动时只向 `fit_har_window` 传入一个切片，拟合范围由此限定。
    series = np.column_stack(
        [rv_5, har_regs["rv_15m"], har_regs["rv_60m"], np.append(rv_5[1:], np.nan)]
    )

    emitted = walk_forward_feature(
        series,
        # 这里传入的是单只股票已排序的 K 线：下方调用方按股票分组，再按时间戳排序。传入时间戳后，框架就能在顺序有误时拒绝调用，而无须假定顺序正确。
        timestamps=symbol_df["timestamp"],
        burnin=HAR_BURNIN,
        refit_every=HAR_REFIT_EVERY,
        window=HAR_FIT_WINDOW,
        fit=fit_har_window,
        apply=apply_har,
        apply_scope="block",
        n_features=4,
        # 如果窗口中的观测太少，无法识别回归系数，这反映的是该股票在这段历史中的数据状况，并非笔记本运行失败。该根 K 线保留空值，滚动过程继续进行下一次拟合。
        on_fit_error="skip",
    )
    har_forecast, har_betas = emitted[:, 0], emitted[:, 1:]

    # 残差衡量上一根 K 线所作预测的误差，因此根据已输出的列计算，不在滚动过程中计算：`har_residual[t] = rv_5[t] - forecast[t-1]`。
    # 只有前后两次预测都存在时才有残差。如果当前 K 线跳过了重拟合，就没有可供评判的系数。这里沿用了原先循环中的规则。
    previous_forecast = np.concatenate([[np.nan], har_forecast[:-1]])
    har_residual = np.where(
        np.isfinite(har_forecast) & np.isfinite(previous_forecast),
        rv_5 - previous_forecast,
        np.nan,
    )

    features = pl.DataFrame(
        {
            "timestamp": symbol_df["timestamp"],
            "symbol": symbol_df["symbol"],
            "har_rv5_pred": har_forecast,
            "har_residual": har_residual,
        }
    )

    betas = (
        pl.DataFrame(
            {
                "timestamp": symbol_df["timestamp"],
                "symbol": symbol_df["symbol"],
                "session_date": symbol_df["session_date"],
                "bar_of_day": symbol_df["bar_of_day"],
                "beta_5": har_betas[:, 0],
                "beta_15": har_betas[:, 1],
                "beta_60": har_betas[:, 2],
            }
        )
        .filter(pl.col("bar_of_day") == pl.col("bar_of_day").max().over("session_date"))
        .drop("bar_of_day")
        .with_columns(pl.col("^beta_.*$").fill_nan(None))
        .drop_nulls(["beta_5", "beta_15", "beta_60"])
    )

    return features, betas


# %%
symbols = df["symbol"].unique().sort().to_list()
har_results = []
beta_results = []

for i, sym in enumerate(symbols):
    sym_df = df.filter(pl.col("symbol") == sym).sort("timestamp")
    result, betas = compute_har_per_symbol(sym_df)
    har_results.append(result)
    beta_results.append(betas)
    if (i + 1) % 20 == 0 or (i + 1) == len(symbols):
        # 显示文字：HAR：已处理 `{i + 1}`/`{len(symbols)}` 只股票
        print(f"  HAR: {i + 1}/{len(symbols)} symbols processed")

har_df = pl.concat(har_results)
har_beta_df = pl.concat(beta_results)
del har_results, beta_results

for c in ["har_rv5_pred", "har_residual"]:
    har_df = har_df.with_columns(pl.col(c).fill_nan(None))

# 显示文字：HAR：在 `{har_df.height:,}` 根 K 线上得到 `{har_df['har_rv5_pred'].drop_nulls().len():,}` 个预测值，保留了 `{har_beta_df.height:,}` 组拟合结果。
print(
    f"HAR: {har_df['har_rv5_pred'].drop_nulls().len():,} forecasts on {har_df.height:,} bars, "
    f"from {har_beta_df.height:,} retained fits."
)

# %% [markdown]
# 没有哪一组系数足以代表整个模型：每根 K 线都要重新拟合，因此要考察的是这些拟合结果的分布。下列中位数表明拟合主要依赖三个时间尺度中的哪一个，它们之和则表示模型预计一次方差冲击到下一期还能保留多少。与这里的其他统计量一样，这些数值都只用验证行计算。

# %%
display(
    validation_rows(har_beta_df).select(
        pl.col("beta_5", "beta_15", "beta_60").median().round(4).name.suffix("_median"),
        (pl.col("beta_5") + pl.col("beta_15") + pl.col("beta_60"))
        .median()
        .round(4)
        .alias("persistence_median"),
        pl.len().alias("fits"),
    )
)

# %% [markdown]
# **预测采用无约束线性外推，其后果在结果中清晰可见。** HAR 对方差做回归，没有任何约束保证预测值非负。当个股事件、财报引发的跳空或停牌使某只股票的已实现方差跃出此前拟合窗口的取值范围很远时，模型便会外推，预测值可能落到零以下。下面用分位数报告分布，不使用均值和标准差，因为后两者由少数这样的观测决定，无法为读者提供有用的分布描述。常规补救方法是对方差的对数建模。这里保留无约束预测，让这一缺陷显现出来，避免截断预测值将它掩盖。

# %%
_fc = validation_rows(har_df.select("timestamp", "har_rv5_pred"))["har_rv5_pred"].drop_nulls()
display(
    pl.DataFrame(
        {
            "statistic": [
                "rows",
                "1st percentile",
                "median",
                "99th percentile",
                "minimum",
                "share below zero",
            ],
            "value": [
                f"{len(_fc):,}",
                f"{_fc.quantile(0.01):.3e}",
                f"{_fc.median():.3e}",
                f"{_fc.quantile(0.99):.3e}",
                f"{_fc.min():.3e}",
                f"{(_fc < 0).mean():.2%}",
            ],
        }
    )
)
del _fc

# %% [markdown]
# **图 F2** 展示了拟合模型实际推断出的结果。图中只使用验证行，将预测值与相应的已实现方差绘在一起，并标出相邻验证窗口的分界线。两个序列都取每个交易日各股票的横截面中位数，因为单只股票的分钟级已实现方差噪声太大，很难从全年的图中看清走势。
#
# 已实现方差序列直接从本笔记本的输出重建，无须另行读取：将 `har_residual[t] = rv_5[t] - har_forecast[t-1]` 移项即可得到 `rv_5[t] = har_forecast[t-1] + har_residual[t]`。按这种方式从两列还原序列，也能检验它们的实际含义是否与文档字符串的说明一致。

# %%
har_view = (
    validation_rows(har_df.select("timestamp", "symbol", "har_rv5_pred", "har_residual"))
    .sort(["symbol", "timestamp"])
    .with_columns(realized=pl.col("har_rv5_pred").shift(1).over("symbol") + pl.col("har_residual"))
    .with_columns(session=pl.col("timestamp").dt.date())
    .group_by("session")
    .agg(
        pl.col("har_rv5_pred").median().alias("forecast"),
        pl.col("realized").median().alias("realized"),
    )
    .sort("session")
)
# 显示文字：图中验证期交易日数：`{len(har_view):,}`
print(f"Validation sessions drawn: {len(har_view):,}")

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=har_view["session"],
        y=har_view["realized"],
        mode="lines",
        name="Realized 5-bar variance",
        line={"color": COLORS["blue"], "width": 1.5},
    )
)
fig.add_trace(
    go.Scatter(
        x=har_view["session"],
        y=har_view["forecast"],
        mode="lines",
        name="HAR forecast",
        line={"color": COLORS["amber"], "width": 2},
    )
)
for s in sorted(splits, key=lambda s: pd.Timestamp(s["val_start"]))[1:]:
    fig.add_vline(
        x=pd.Timestamp(s["val_start"]).isoformat(),
        line_dash="dot",
        line_color=COLORS["neutral"],
    )
# 显示文字：1 分钟对数收益率的平方均值
fig.update_layout(
    title=(
        "The HAR forecast tracks realized variance closely and overshoots its peaks"
        "<br><sup>Cross-sectional median across symbols per session, validation rows only."
        "<br>Each dotted rule is a boundary between consecutive validation windows. Both series"
        "<br>are means of squared one-minute log returns.</sup>"
    ),
    xaxis_title="Session",
    yaxis_title="Mean squared 1-minute log return",
    height=440,
    margin={"t": 120},
)
# 显示文字：两条曲线沿验证期各交易日展开，共用纵轴，表示一分钟对数收益率的平方均值。深藏蓝色细线表示 5 根 K 线的已实现方差，尖峰较多，偶尔出现孤立的高峰。较粗的琥珀色线表示 HAR 预测，紧随已实现方差的走势，在每个峰值处都高于藏蓝色线。靠近图中央的一条竖直点线标出两个相邻验证窗口的分界。
show_plotly_with_alt(
    fig,
    "Two lines over validation sessions on a shared axis of mean squared one-minute log return. "
    "A thin dark navy line is realized 5-bar variance, spiky, with occasional tall isolated "
    "peaks. A thicker amber line is the HAR forecast, tracking the same path closely and rising "
    "above the navy line at every peak. A single dotted vertical rule near the middle is the "
    "boundary between the two consecutive validation windows.",
)

# %% [markdown]
# <a id="c2-a-rolling-spectrum-of-volume-and-of-variance"></a>
#
# ### C.2 成交量与方差的滚动频谱
#
# 日内交易活动具有重复性。开盘时成交量大，盘中逐渐缩小，临近收盘又回升，这一形态每个交易日都会重现。波动率也会按其自身的频率集聚。对回看窗口做傅里叶变换，可以看出近期活动的变化有多少集中在哪些频率上。由此得到的条件特征描述当前这一小时的交易状态，并不预测价格方向。
#
# 每个窗口得到四个数值。**频谱能量**表示去除均值后的总变动量。**主导周期**是承载最多变动量的重复周期，以 K 线根数计。**谱熵**衡量变动量在各频率间分布得有多均匀：当某一种节奏占主导时，谱熵较低；当窗口内的信号更接近噪声时，谱熵较高。**低频占比**是周期长于 `FFT_LOW_FREQ_PERIOD` 根 K 线的变动量所占的比例，可用来区分交易活动的缓慢变化与分钟之间的起伏。
#
# 每个窗口的右端点为 $t$，且不包含该端点，因此当前 K 线及其之后的数据都不会进入当前 K 线的频谱。


# %%
def rolling_fft_features(
    signal: np.ndarray,
    window: int = FFT_WINDOW,
    low_frequency_period: int = FFT_LOW_FREQ_PERIOD,
) -> dict[str, np.ndarray]:
    # 中文说明
    # 描述 *signal* 各回看窗口功率谱的四个指标。
    """Four descriptions of the power spectrum of each trailing window of *signal*."""
    n = len(signal)
    spectral_energy = np.full(n, np.nan)
    dominant_period = np.full(n, np.nan)
    spectral_entropy = np.full(n, np.nan)
    low_freq_ratio = np.full(n, np.nan)

    for t in range(window, n):
        segment = signal[t - window : t]

        if np.all(np.isnan(segment)) or np.nanstd(segment) < 1e-12:
            continue

        seg_clean = np.nan_to_num(segment, nan=0.0)
        seg_clean = seg_clean - seg_clean.mean()

        fft_vals = np.fft.rfft(seg_clean)
        power = np.abs(fft_vals) ** 2
        freqs = np.fft.rfftfreq(window)

        total_power = np.sum(power[1:])
        if total_power <= 0:
            continue

        spectral_energy[t] = total_power

        dom_idx = np.argmax(power[1:]) + 1
        if freqs[dom_idx] > 0:
            dominant_period[t] = 1.0 / freqs[dom_idx]

        p_norm = power[1:] / total_power
        p_norm = p_norm[p_norm > 0]
        spectral_entropy[t] = -np.sum(p_norm * np.log(p_norm))

        low_mask = freqs[1:] < (1.0 / low_frequency_period)
        if low_mask.any():
            low_freq_ratio[t] = np.sum(power[1:][low_mask]) / total_power

    return {
        "spectral_energy": spectral_energy,
        "dominant_period": dominant_period,
        "spectral_entropy": spectral_entropy,
        "low_freq_ratio": low_freq_ratio,
    }


# %% [markdown]
# 对每只股票做两次变换，分别处理两个不同的信号。成交量反映近期交易活动的规律性，收益率平方则反映波动率的规律性。先对成交量取对数，因为一个交易日内各分钟的原始成交股数跨越好几个数量级，直接计算频谱会使成交量最大的几根 K 线主导结果。


# %%
def compute_fft_per_symbol(
    symbol_df: pl.DataFrame,
    window: int = FFT_WINDOW,
) -> pl.DataFrame:
    # 中文说明
    # 单只股票的成交量和收益率平方在回看窗口内的频谱特征。
    """Spectral descriptions of trailing volume and squared-return windows for one symbol."""
    vol_raw = symbol_df["volume"].to_numpy().astype(float)
    vol_signal = np.log1p(np.clip(vol_raw, 0, None))

    r1m = symbol_df["r1m"].to_numpy().copy()
    r2_signal = np.nan_to_num(r1m, nan=0.0) ** 2

    vol_fft = rolling_fft_features(vol_signal, window=window)
    r2_fft = rolling_fft_features(r2_signal, window=window)

    return pl.DataFrame(
        {
            "timestamp": symbol_df["timestamp"],
            "symbol": symbol_df["symbol"],
            "vol_spectral_energy": vol_fft["spectral_energy"],
            "vol_dominant_period": vol_fft["dominant_period"],
            "vol_spectral_entropy": vol_fft["spectral_entropy"],
            "vol_low_freq_ratio": vol_fft["low_freq_ratio"],
            "rv_spectral_energy": r2_fft["spectral_energy"],
            "rv_dominant_period": r2_fft["dominant_period"],
            "rv_spectral_entropy": r2_fft["spectral_entropy"],
            "rv_low_freq_ratio": r2_fft["low_freq_ratio"],
        }
    )


# %%
fft_results = []

for i, sym in enumerate(symbols):
    sym_df = df.filter(pl.col("symbol") == sym).sort("timestamp")
    fft_results.append(compute_fft_per_symbol(sym_df, window=FFT_WINDOW))
    if (i + 1) % 20 == 0 or (i + 1) == len(symbols):
        # 显示文字：FFT：已处理 `{i + 1}`/`{len(symbols)}` 只股票
        print(f"  FFT: {i + 1}/{len(symbols)} symbols processed")

fft_df = pl.concat(fft_results)
del fft_results

fft_feature_cols = [c for c in fft_df.columns if c not in ["timestamp", "symbol"]]
for c in fft_feature_cols:
    fft_df = fft_df.with_columns(pl.col(c).fill_nan(None))

# 显示文字：FFT：`{fft_df['vol_spectral_energy'].drop_nulls().len():,}`/`{fft_df.height:,}` 根 K 线有结果。
print(f"FFT: {fft_df['vol_spectral_energy'].drop_nulls().len():,} of {fft_df.height:,} bars.")

# %% [markdown]
# <a id="c3-path-signatures-which-moved-first-price-or-flow"></a>
#
# ### C.3 路径签名：价格与订单流，哪个先动？
#
# 本案例围绕一个市场微观结构问题展开：是订单流领先价格，还是价格领先订单流？两者的区别很重要。订单流先于价格变动，是知情交易的典型表现；价格先动而订单流随后到来，则像是流动性在追随价格。这两种情形对价格走势是否会延续到下一分钟给出了相反的信号。
#
# **路径签名**用一组数值概括多维路径，同时保留各维度变动的先后顺序。取回看窗口内的三个序列——价格、带符号成交量占比和成交笔数——将它们视为三维空间中的一条路径。签名是这条路径的一系列迭代积分。截断到二阶后，一条 $d$ 维路径得到 $d + d^2$ 个数值：$d$ 个净位移，每个维度一个，另有 $d^2$ 个交叉项。
#
# 关键在于交叉项。$S^{i,j}$ 累加维度 $j$ 的变动，并以维度 $i$ 此前的累计位移为权重，因此当 $i$ 先动时，该项的值较大。`sig2_svs_ret` 较大表示订单流先于价格变动，`sig2_ret_svs` 较大则表示价格先动。两项之差正是这里关注的不对称性。无论相关系数还是滞后回归，都无法像这样用一个数概括它。
#
# 二阶签名有闭式表达式，因此无须使用专门的库。


# %%
def compute_depth2_signature(path: np.ndarray) -> np.ndarray:
    # 中文说明
    # 形状为 ``(T, d)`` 的路径截断到 2 阶的签名。
    #
    # 先返回 ``d`` 个净位移，再返回按行优先顺序展平的 ``d * d`` 个迭代积分
    # ``S^{i,j} = int int_{s<t} dX^i_s dX^j_t``。
    #
    # 路径在相邻采样点之间呈线性，因此一对增量对 ``S^{i,j}`` 的贡献分为两部分：较早线段的完整贡献，即 ``s < t`` 时的 ``dX^i_s dX^j_t``，以及每段在其自身对角线下方的一半所贡献的 ``0.5 dX^i_t dX^j_t``。去掉后一项，签名就变成了严格滞后的二重求和。差别直接体现在对角线上：缺少这一项，下面的恒等式便不再成立，而且只要增量部分抵消，``S^{i,i}`` 就会变成负值。
    """The depth-2 truncated signature of a path of shape ``(T, d)``.

    Returns ``d`` net displacements followed by the ``d * d`` iterated integrals
    ``S^{i,j} = int int_{s<t} dX^i_s dX^j_t``, flattened row-major.

    The path is piecewise linear between samples, so a pair of increments contributes to
    ``S^{i,j}`` in two ways: whole earlier segments, ``dX^i_s dX^j_t`` for ``s < t``, and the
    half of each segment that lies below its own diagonal, ``0.5 dX^i_t dX^j_t``. Dropping the
    second is the difference between the signature and a strictly-lagged double sum, and it is
    visible in the diagonal: the identity below fails without it, and ``S^{i,i}`` goes negative
    whenever the increments partly cancel.
    """
    T, d = path.shape
    increments = np.diff(path, axis=0)

    sig1 = path[-1] - path[0]

    sig2 = np.zeros((d, d))
    cumsum = np.zeros(d)
    for t in range(len(increments)):
        sig2 += np.outer(cumsum, increments[t]) + 0.5 * np.outer(increments[t], increments[t])
        cumsum += increments[t]

    return np.concatenate([sig1, sig2.ravel()])


# %% [markdown]
# 任意路径的 2 阶签名都满足两个恒等式，因此可以用它们检验实现所计算的确实是路径签名。对角线项完全由净位移决定，即 $S^{i,i} = \frac{1}{2}(\Delta X^i)^2$，因此也必为非负。洗牌关系 $S^{i,j} + S^{j,i} = \Delta X^i \Delta X^j$ 表明，对称部分不包含一阶签名之外的信息，所以值得解读的特征是*反对称*部分。

# %%
_rng = np.random.default_rng(0)
for _trial in range(20):
    _p = np.cumsum(_rng.standard_normal((30, 3)), axis=0)
    _sig = compute_depth2_signature(_p)
    _s1, _s2 = _sig[:3], _sig[3:].reshape(3, 3)
    assert np.allclose(np.diag(_s2), 0.5 * _s1**2), (
        "depth-2 diagonal is not half the squared net move"
    )
    assert np.allclose(_s2 + _s2.T, np.outer(_s1, _s1)), "depth-2 shuffle identity fails"
# 显示文字：在 20 条随机生成的 3 维路径上，2 阶签名的恒等式均成立。
print("Depth-2 signature identities hold on 20 random 3-dimensional paths.")


# %%
def _window_normalize(x: np.ndarray) -> np.ndarray:
    # 中文说明
    # 用窗口自身的均值和标准差对窗口内的数据进行中心化和缩放。
    """Centre and scale a window by its own mean and standard deviation."""
    s = np.std(x)
    if s < 1e-12:
        return x - np.mean(x)
    return (x - np.mean(x)) / s


# %% [markdown]
# 这三个维度的尺度相差悬殊：对数收益率接近 $10^{-4}$，占比介于负一与一之间，成交笔数则以百计。直接对原始路径求签名，反映的主要是这些尺度，难以看出路径的形状。因此，在构造路径之前，先用每个窗口**自身**的均值和标准差进行标准化。这样，签名就不会用到任何基于全样本计算的量：每个窗口的缩放尺度都来自该窗口。如果用根据这只股票全部历史数据估计的常数来缩放，就会造成 A 节所说的信息泄漏。


# %%
def compute_signatures_per_symbol(
    symbol_df: pl.DataFrame,
    window: int = SIG_WINDOW,
) -> pl.DataFrame:
    # 中文说明
    # （收益率、带符号成交量占比、成交笔数）路径的滚动 2 阶签名。
    """Rolling depth-2 signatures of the (return, signed volume share, trades) path."""
    r1m = symbol_df["r1m"].to_numpy().copy()
    svs = symbol_df["signed_vol_share"].to_numpy().copy()
    trades = symbol_df["total_trades"].to_numpy().astype(float).copy()

    r1m = np.nan_to_num(r1m, nan=0.0)
    svs = np.nan_to_num(svs, nan=0.0)
    trades = np.nan_to_num(trades, nan=0.0)

    n = len(r1m)
    d = 3
    n_features = d + d * d

    sig_features = np.full((n, n_features), np.nan)

    for t in range(window, n):
        seg_r = np.cumsum(_window_normalize(r1m[t - window : t]))
        seg_svs = np.cumsum(_window_normalize(svs[t - window : t]))
        seg_trades = np.cumsum(_window_normalize(trades[t - window : t]))

        path = np.column_stack([seg_r, seg_svs, seg_trades])

        if np.all(np.abs(np.diff(path, axis=0)) < 1e-12):
            continue

        sig_features[t] = compute_depth2_signature(path)

    dims = ["ret", "svs", "trd"]
    col_names = [f"sig1_{name}" for name in dims]
    col_names += [f"sig2_{name_i}_{name_j}" for name_i in dims for name_j in dims]

    result = {
        "timestamp": symbol_df["timestamp"],
        "symbol": symbol_df["symbol"],
    }
    for k, col_name in enumerate(col_names):
        result[col_name] = sig_features[:, k]

    return pl.DataFrame(result)


# %%
sig_results = []

for i, sym in enumerate(symbols):
    sym_df = df.filter(pl.col("symbol") == sym).sort("timestamp")
    sig_results.append(compute_signatures_per_symbol(sym_df, window=SIG_WINDOW))
    if (i + 1) % 20 == 0 or (i + 1) == len(symbols):
        # 显示文字：路径签名：已处理 `{i + 1}`/`{len(symbols)}` 只股票
        print(f"  Signatures: {i + 1}/{len(symbols)} symbols processed")

sig_df = pl.concat(sig_results)
del sig_results

sig_feature_cols = [c for c in sig_df.columns if c not in ["timestamp", "symbol"]]
for c in sig_feature_cols:
    sig_df = sig_df.with_columns(pl.col(c).fill_nan(None))

# 显示文字：路径签名：`{sig_df['sig1_ret'].drop_nulls().len():,}`/`{sig_df.height:,}` 根 K 线有结果。
print(f"Signatures: {sig_df['sig1_ret'].drop_nulls().len():,} of {sig_df.height:,} bars.")

# %% [markdown]
# <a id="c4-withholding-the-future-changes-nothing"></a>
#
# ### C.4 去掉未来数据，结果依然相同
#
# 到目前为止，关于这三种方法的论述都归结为一点：$t$ 时刻的值只取决于 $t$ 之前的 K 线。笔记本仅凭自身结果一致无法证实这一点，因此下面的检查换一份输入重新计算特征：用相同代码处理在留出集起点截断的面板。如果任何窗口、拟合或标准化步骤用到了未来数据，截断面板就会改变两次运行共有行上的取值。
#
# 检查只选三只股票，无须遍历整个股票池，因为要验证的是代码的性质，而三只股票就足以让差异显现。检验标准是完全相等，不设容差，因为两次都是对相同的 K 线执行相同的算术运算。

# %%
_check_symbols = symbols[:3]
_full = (
    har_df.join(fft_df, on=["timestamp", "symbol"], how="inner")
    .join(sig_df, on=["timestamp", "symbol"], how="inner")
    .filter(pl.col("symbol").is_in(_check_symbols) & (pl.col("timestamp") < HOLDOUT_START))
    .sort(["symbol", "timestamp"])
)
_truncated_parts = []
for sym in _check_symbols:
    _sym = df.filter((pl.col("symbol") == sym) & (pl.col("timestamp") < HOLDOUT_START)).sort(
        "timestamp"
    )
    _h, _ = compute_har_per_symbol(_sym)
    _truncated_parts.append(
        _h.join(compute_fft_per_symbol(_sym, window=FFT_WINDOW), on=["timestamp", "symbol"]).join(
            compute_signatures_per_symbol(_sym, window=SIG_WINDOW), on=["timestamp", "symbol"]
        )
    )
_truncated = (
    pl.concat(_truncated_parts)
    .with_columns(
        [pl.col(c).fill_nan(None) for c in _full.columns if c not in ("timestamp", "symbol")]
    )
    .sort(["symbol", "timestamp"])
    .select(_full.columns)
)
assert _truncated.equals(_full), (
    "a feature moved when the panel was truncated at the holdout boundary: something reads ahead"
)
# 显示文字：使用在 `{HOLDOUT_START.date()}` 截断的面板重新计算了 `{len(_check_symbols)}` 只股票的 `{_full.height:,}` 行数据，每个值都完全一致。
print(
    f"{_full.height:,} rows on {len(_check_symbols)} symbols recomputed from a panel ending "
    f"{HOLDOUT_START.date()}; every value identical."
)
# 保留分钟面板自身的决策时点，因为 E 节的覆盖检查要比较面板提供的时点与输出文件实际包含的时点。关键在于从 `df` 取时点，而不能从特征表取：两者相差的恰好是预热行，如果比较两边都读取特征表，就成了表与自身的比较。
PANEL_TS = set(df["timestamp"].unique().to_list())
del _full, _truncated, _truncated_parts, df

# %% [markdown]
# <a id="d-fit-stability-across-folds"></a>
#
# ## D. 各折之间的拟合稳定性
#
# 三种方法中只有一种有参数，而且每根 K 线都重新拟合。因此，要回答“参数是否随窗口滚动而变化”，需要考察参数的分布，仅看每折的三个数值是不够的。**图 F3** 用验证行展示这一分布，每折的每个分量各有一个箱体。
#
# 读图时看系数与零的距离。如果某个分量的系数在每一折都远离零，预测就主要依靠这个分量。如果某个分量的系数分布以零为中心，则说明在当前频率下，它所代表的时间尺度没有提供额外信息。这一结论针对的是*采样频率*，并非 HAR 模型本身的性质，换用日 K 线会得到不同的结果。如果箱体的位置在各折之间变化剧烈，就有理由提高重新拟合的频率，不再每折只拟合一次。这里已经逐根 K 线重新拟合，因此要从图中判断的是，三个时间尺度究竟是否值得分别保留为三列。
#
# 滚动回归对方差建模且不加约束，少数拟合系数达到三位数，分布尾部延伸得很远，按完整范围绘图便难以看清主体。因此，箱须画到第 5 和第 95 百分位数，副标题也注明了这一点。

# %%
beta_long = validation_rows(
    har_beta_df.select("timestamp", "symbol", "beta_5", "beta_15", "beta_60")
).unpivot(
    index=["fold"],
    on=["beta_5", "beta_15", "beta_60"],
    variable_name="component",
    value_name="coefficient",
)

beta_summary = (
    beta_long.group_by(["fold", "component"])
    .agg(
        pl.col("coefficient").quantile(0.05).alias("p05"),
        pl.col("coefficient").quantile(0.25).alias("q25"),
        pl.col("coefficient").median().alias("median"),
        pl.col("coefficient").quantile(0.75).alias("q75"),
        pl.col("coefficient").quantile(0.95).alias("p95"),
        pl.len().alias("fits"),
    )
    .sort(["component", "fold"])
)
# 显示文字：在 `{beta_summary['fold'].n_unique()}` 折中共保留 `{beta_summary['fits'].sum():,}` 组拟合结果，下图汇总了这些结果。
print(
    f"{beta_summary['fits'].sum():,} retained fits across "
    f"{beta_summary['fold'].n_unique()} folds, summarised in the figure below."
)

# %%
fig = go.Figure()
_component_colors = {
    "beta_5": COLORS["amber"],
    "beta_15": COLORS["copper"],
    "beta_60": COLORS["slate"],
}
for component, color in _component_colors.items():
    part = beta_summary.filter(pl.col("component") == component).sort("fold")
    fig.add_trace(
        go.Box(
            x=part["fold"].cast(pl.Utf8),
            lowerfence=part["p05"],
            q1=part["q25"],
            median=part["median"],
            q3=part["q75"],
            upperfence=part["p95"],
            name=component,
            marker_color=color,
        )
    )
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：滚动回归系数
fig.update_layout(
    title=(
        "The short-horizon component carries the volatility fit in every fold"
        "<br><sup>Distribution of the rolling regression coefficients, one fit retained per"
        "<br>symbol-session, on validation rows. Boxes span the quartiles and whiskers the"
        "<br>5th to 95th percentiles; the unconstrained fit has tails well beyond them.</sup>"
    ),
    xaxis_title="Fold",
    yaxis_title="Rolling regression coefficient",
    boxmode="group",
    height=440,
    margin={"t": 120},
)
# 显示文字：分组箱线图，横轴上每折对应一组三个箱体，琥珀色、铜色和石板灰色分别表示 5、15 和 60 分钟分量。水平虚线标出零点。每一折中，琥珀色的 5 分钟箱体都位于最高处，且处于零线上方。代表两个较长时间尺度的铜色和石板灰色箱体位置较低，均跨过零线。箱体从下四分位数延伸到上四分位数，箱须延伸至第 5 和第 95 百分位数。
show_plotly_with_alt(
    fig,
    "Grouped box plots with one group of three boxes per fold along the horizontal axis, "
    "coloured amber, copper and slate for the 5-, 15- and 60-minute components. A dashed rule "
    "marks zero. In every fold the amber 5-minute box sits highest and above the rule, while the "
    "copper and slate boxes for the two longer horizons sit lower and straddle it. Boxes span "
    "the quartiles and the whiskers the 5th to 95th percentiles.",
)

# %% [markdown] tags=["results"]
# <a id="what-the-coefficient-distributions-say"></a>
#
# ### 系数分布说明了什么
#
# 上图逐折展示了各分量拟合系数中间一半的取值范围。要相互比较三个中位数，而不能只看各自的绝对水平。是否值得将三个时间尺度拆成三列，取决于两点：在回归中纳入最短时间尺度后，两个较长时间尺度的系数能否与零区分开来，以及两折是否得出相同的结论。将三个中位数相加得到的持续性指标，表示模型预计一次方差冲击有多少会延续到下一期。该值接近一，表示方差近似随机游走；远低于一，则表示模型预计方差冲击会在几分钟内衰减。

# %% [markdown]
# <a id="e-combine-and-emit"></a>
#
# ## E. 合并并输出特征
#
# 按面板的键连接三组特征，删除三种方法都无法给出数值的预热行，再用 B 节确定的折标记结果，一次写出。

# %%
temporal_df = har_df.join(fft_df, on=["timestamp", "symbol"], how="inner")
temporal_df = temporal_df.join(sig_df, on=["timestamp", "symbol"], how="inner")
del har_df, fft_df, sig_df

meta_cols = ["timestamp", "symbol"]
temporal_feature_cols = [c for c in temporal_df.columns if c not in meta_cols]

for col in temporal_feature_cols:
    temporal_df = temporal_df.with_columns(pl.col(col).fill_nan(None))

warmup_cols = ["har_rv5_pred", "vol_spectral_energy", "sig1_ret"]
temporal_clean = temporal_df.drop_nulls(subset=warmup_cols)
# 显示文字：`{temporal_clean.height:,}` 行数据包含 `{len(temporal_feature_cols)}` 个特征，已删除 `{temporal_df.height - temporal_clean.height:,}` 个预热行。
print(
    f"{len(temporal_feature_cols)} features on {temporal_clean.height:,} rows; "
    f"{temporal_df.height - temporal_clean.height:,} warm-up rows dropped."
)
del temporal_df

for col in temporal_feature_cols:
    temporal_clean = temporal_clean.with_columns(
        pl.when(pl.col(col).is_infinite()).then(None).otherwise(pl.col(col)).alias(col)
    )

# %% [markdown]
# 下面汇总特征块的内容。所有统计量都只在验证行上计算，因此不会描述留出集。在将各列传给下游之前，值得先看看它们的离散程度。签名项在构造时就采用了统一尺度，各频谱能量却没有。对尺度敏感的模型需要标准化，这一步在后续建模阶段执行。

# %%
_n = len(temporal_feature_cols)
_stats = (
    validation_rows(temporal_clean)
    .select(
        [pl.col(c).count().alias(f"n_{c}") for c in temporal_feature_cols]
        + [pl.col(c).median().alias(f"med_{c}") for c in temporal_feature_cols]
        + [
            (pl.col(c).quantile(0.95) - pl.col(c).quantile(0.05)).alias(f"spr_{c}")
            for c in temporal_feature_cols
        ]
    )
    .row(0)
)
display(
    pl.DataFrame(
        {
            "feature": temporal_feature_cols,
            "rows with a value": [f"{v:,}" for v in _stats[:_n]],
            "median": [f"{v:.3g}" for v in _stats[_n : 2 * _n]],
            "width of the 5th to 95th percentile range": [f"{v:.3g}" for v in _stats[2 * _n :]],
        }
    )
)
del _stats

# %% [markdown]
# 这些特征与标签及第 8 章的特征块使用相同的键，因此三者无须重命名就能连接。模型实际收到的是下面的交集，后续应采用这个行数。如果它少于本笔记本自身的行数，差额就是另外两张表中至少有一张缺少的那些行。

# %%
labels_path = LABELS_DIR / f"{PRIMARY_LABEL}.parquet"
features_path = FEATURES_DIR / "financial.parquet"

labels_keys = pl.scan_parquet(labels_path).select("timestamp", "symbol").collect()
temporal_keys = temporal_clean.select("timestamp", "symbol")
join_rows = {"labels": labels_keys.height, "this notebook": temporal_keys.height}
joined = temporal_keys.join(labels_keys, on=["timestamp", "symbol"], how="inner")
if features_path.exists():
    features_keys = pl.scan_parquet(features_path).select("timestamp", "symbol").collect()
    join_rows["financial features"] = features_keys.height
    joined = joined.join(features_keys, on=["timestamp", "symbol"], how="inner")
    del features_keys
join_rows["all of them"] = joined.height
display(
    pl.DataFrame(
        {
            "frame": list(join_rows),
            "rows": [f"{v:,}" for v in join_rows.values()],
        }
    )
)
del labels_keys, temporal_keys, joined

# %% [markdown]
# <a id="the-artifact-carries-no-fold-column-and-why-that-is-the-correct-shape-here"></a>
#
# ### 为什么这里的输出文件无须包含折编号列
#
# 直观的做法是为每个（K 线，折）组合写一行：一根 K 线落在哪些向前滚动窗口中，就分别用这些窗口的折编号标记它。这样，下游读取第 1 折时，就能得到第 1 折的所有行。对于每折拟合一次的模型，这是唯一正确的结构，因为同一根 K 线在各折的参数下确实会有不同的特征值。过去所有案例都采用这种结构，直到估计所用的数据范围改由重拟合计划限定，不再按折限定。
#
# 这种结构不适合本案例。A 节在开始计算前已说明原因：**这三种方法都不按折估计任何参数。** HAR 在每根 K 线上都用紧邻其前的一段历史数据重新拟合，傅里叶变换和路径签名则完全无须估计参数。无论哪一折读取某根 K 线，它的二十二个特征值都相同。
#
# 因此，折编号列唯一的用途是选行，而下游已有更好的选行方式。`split_frames` 在读取时序特征之前，就已按**正在拟合的标签**所对应的 `train_start .. train_end` 和 `val_start .. val_end` 筛选数据集。因此，无论是否写入折编号，选行都是按日期完成的。如果再写入折标记，就需要为每个所属折复制一遍数据行，重复记录日期已经表达的信息。
#
# 这带来两个结果，其中第二个值得细说。
#
# 1. **输出文件的行数减半。** 原先 20,010,985 个键对应 40,110,414 行，现在只有 20,010,985 行。按下文的方法缩小列的数据类型后，文件从 6.2 GB 缩小到 1.5 GB。后续每个阶段都加载这份文件，`06_linear` 在拟合期间会将其保存在内存中。
# 2. **此阶段写死的折标记只能属于一个标签。** 每行标记所用的窗口必须来自某个标签的划分。本案例配置了四个预测期限不同的标签，因此各自划分出的训练结束时间并不一致。输出四种划分的并集可以覆盖每个标签，但这样得到的标记不能代表任何单一标签的窗口边界。完全省去折标记，才能让每个标签仅按自身边界选行。
#
# 特征以 `Float32` 存储。这里存放的是最终数值，不用来累加：每个值都以双精度计算，只写入一次，因此唯一的误差来自数值表示，该格式的相对误差上限为 6e-08。标签仍使用 `Float64`。这里测量的秩相关系数为 1e-03 量级，6e-08 远小于这个量级。

# %%
FEATURE_COLS = [c for c in temporal_clean.columns if c not in ("timestamp", "symbol")]
temporal_out = temporal_clean.with_columns(
    [pl.col(c).cast(pl.Float32) for c in FEATURE_COLS if temporal_clean.schema[c] == pl.Float64]
)
# 显示文字：共 `{temporal_out.height:,}` 行，每个 (timestamp, symbol) 组合一行，`{len(FEATURE_COLS)}` 个特征以 Float32 存储。
print(
    f"{temporal_out.height:,} rows, one per (timestamp, symbol), "
    f"{len(FEATURE_COLS)} features stored as Float32."
)

# %% [markdown]
# 下面检查输出文件能否提供下游所需的数据。对每个已配置的目标和每一折，取出该目标在训练窗口和验证窗口中需要的决策时点，分别检查两个问题。**时点是否出现在面板中？** 没有报价的 K 线无法生成特征，以后也不会有，这里只报告计数，不对其做断言。**时点是否出现在输出文件中？** 面板中可用的每个时点原则上都应包含在内，因为目标需要某个决策时点而输出文件遗漏它，恰恰会导致下游隔了三个阶段才报出覆盖不足，却看不出原因。
#
# 去掉折编号列后，第二列的覆盖数就足以回答问题。过去输出文件带有折标记，这个单元格还必须检查标记：即使某行存在，只要标在另一折名下，需要它的那一折就会将其视为缺失。现在没有折标记会与日期冲突，只需检查覆盖情况。
#
# 比较时，面板一侧取的是分钟面板，不能取特征表。如果两边都读取特征表，两列的计数必然相等，下面的断言也就永远不会失败。这个单元格过去正是这样做的。两者的差异来自预热期：最早有数据的股票，其最初 `HAR_BURNIN` 根 K 线没有拟合结果，因而被删除。这些 K 线对应的决策时点是目标所需的，也出现在面板中，却没有写入输出文件。遗漏的只能是开头这一段，断言检验的正是这一点：所有未写入的决策时点都必须早于文件中的第一根 K 线。此后任何位置出现缺口，都是这项检查要捕捉的问题。

# %%
written_ts = set(temporal_out["timestamp"].unique().to_list())
ARTIFACT_START = temporal_out["timestamp"].min()
uncarried: set = set()
coverage_rows = []
for label, label_split in label_splits.items():
    label_ts = (
        pl.scan_parquet(LABELS_DIR / f"{label}.parquet")
        .select("timestamp")
        .unique()
        .collect()["timestamp"]
        .sort()
    )
    for s in label_split:
        for window, start_key, end_key in (
            ("train", "train_start", "train_end"),
            ("validation", "val_start", "val_end"),
        ):
            start, end = pd.Timestamp(s[start_key]), pd.Timestamp(s[end_key])
            asked = label_ts.filter((label_ts >= start) & (label_ts <= end)).to_list()
            available = [t for t in asked if t in PANEL_TS]
            missing = [t for t in available if t not in written_ts]
            uncarried.update(missing)
            coverage_rows.append(
                {
                    "label": label,
                    "fold": s["fold"],
                    "window": window,
                    "decision times asked for": len(asked),
                    "in the panel": len(available),
                    "in the artifact": len(available) - len(missing),
                    "lost to warm-up": len(missing),
                }
            )
coverage = pl.DataFrame(coverage_rows)
display(coverage.sort(["label", "fold", "window"]))
_late = sorted(t for t in uncarried if t >= ARTIFACT_START)
assert not _late, (
    f"{len(_late):,} decision times between {_late[0]} and {_late[-1]} are in the panel and not "
    "in the artifact, after the artifact has started: this is a hole rather than a warm-up"
)
# 显示文字：从 `{ARTIFACT_START}` 起，输出文件覆盖全部 `{len(label_splits)}` 个已配置目标的每一折窗口。此前有 `{len(uncarried):,}` 个决策时点因 `{HAR_BURNIN}` 根 K 线的预热期而未写入。
print(
    f"Every fold window of all {len(label_splits)} configured targets is carried by the artifact "
    f"from {ARTIFACT_START} on; {len(uncarried):,} earlier decision times are lost to the "
    f"{HAR_BURNIN}-bar warm-up."
)
del written_ts, PANEL_TS, uncarried

# %% [markdown]
# 写入通过 `write_model_based` 完成。每个阶段 04 的笔记本都需要的检查集中在这里：键列必须存在，键值不能为空，不能有重复键，每个声明的特征列至少要有一个非空值，而且附属文件必须记录数据框中每列取值的起止位置。本笔记本以前自行执行的重复键检查也在其中，因此下文不再重复。
#
# 附属文件记录产物中各值的摘要、行数、键列，以及生成该产物所用输入的摘要。摘要按内容计算，因此行顺序和 Parquet 元数据不会影响它，而任何一个特征值发生变化都会改变它。这里的 `inputs` 包含两项。第一项显然是分钟面板，因为每个特征值都来自这个面板。第二项是每个已配置目标的决策时点集合。记录的是目标的时间轴，因为它决定了各折的边界；标签值本身并未参与任何特征的计算。目标的决策时点一旦变动，产物所附的 `fold` 列也随之变动。
#
# 即使现在已不再写入折编号列，`inputs` 中仍保留各时间轴的摘要。哪些 K 线必须被覆盖，仍由相应的时间轴决定，上面的覆盖检查也以这些时间轴为准。因此，如果某个目标的决策时点有变，产物就可能无法继续满足该目标的覆盖要求，附属文件必须能反映这一点。

# %%
record = write_model_based(
    temporal_out,
    OUTPUT_DIR / "model_based.parquet",
    keys=["timestamp", "symbol"],
    feature_columns=FEATURE_COLS,
    time_column="timestamp",
    # 基于上述理由，不写入折编号列。在这一设置下，如果同时传入
    # `expected_folds`，`write_model_based` 会直接拒绝，不会将其忽略，
    # 从而避免两项声明出现矛盾。
    fold_column=None,
    written_by="case_studies/nasdaq100_microstructure/04_model_based_features.py",
    inputs={
        "load_nasdaq100_bars": RAW_DIGEST,
        **{f"timeline/{label}": digest for label, digest in label_timeline_digest.items()},
    },
)
print(f"Wrote features/model_based.parquet, digest {record['digest']}, {record['n_rows']:,} rows")

# %%
_written = pl.scan_parquet(OUTPUT_DIR / "model_based.parquet")
_written_schema = _written.collect_schema()
assert _written.select(pl.len()).collect().item() == temporal_out.height
assert "fold" not in _written_schema.names(), (
    "the artifact carries a fold column: a reader would select rows by a tag rather than by the "
    "boundaries of the label it is fitting"
)
assert {_written_schema[c] for c in FEATURE_COLS} == {pl.Float32}, (
    "a feature column was not written as Float32"
)
# 显示文字：产物核对完毕：以 (timestamp, symbol) 为键，共 `{temporal_out.height:,}` 行，含 `{len(FEATURE_COLS)}` 个 Float32 特征，无折编号列。
print(
    f"Artifact reconciled: {temporal_out.height:,} rows on (timestamp, symbol), "
    f"{len(FEATURE_COLS)} Float32 features, no fold column."
)

# %% [markdown]
# <a id="f-incremental-evaluation-does-a-temporal-feature-rank-the-cross-section-on-its-own"></a>
#
# ## F. 增量评估：单个时序特征能否按收益率对股票做截面排序？
#
# 在本阶段的输出交给下游之前，需要回答一个问题：这组特征能否提供额外信息？要完整回答，就得在相同的数据行上与第 8 章的特征比较。[`05_evaluation`](05_evaluation.ipynb) 会加载两组特征并进行比较。这里先衡量无需另一组特征就能回答的那一半：单看每个时序特征，它能否在截面上排出实际收益率的高低？
#
# 衡量指标是信息系数（IC）。先在每个决策时点计算特征与已实现收益率之间的截面 Spearman 秩相关系数，再对整个系数序列取平均。**这里不据此选择任何特征。** 任何特征都不会因此被剔除，下游决策也不会使用这个指标。这项初筛只用来指出哪些列值得进一步查看。
#
# 要让这个数值具有上述含义，需要满足三个条件。
#
# 1. **只使用验证行。** 特征本身没有折编号列，因此数据框先经过 `validation_rows`，确保留出集始终不参与评分。下方的断言强制检查这一点。
# 2. **序列按日期排序。** Newey-West 校正将行顺序视为时间顺序，不会自行排序；而对 Polars 数据框做分组时，各组的返回顺序取决于分组操作本身。如果打乱时间顺序再做校正，即使序列具有很强的自相关，也会得出没有自相关的结果。`cross_sectional_ic_series` 会按日期排序，因此这里用它生成序列，而不自行编写循环。
# 3. **观测窗口互不重叠。** 每个标签期限只保留一个时间戳，因此相邻两个观测值分别反映两个互不重叠的窗口中收益率与特征的相关性。这样就消除了窗口重叠本身给带宽设定的下限。窗口互不重叠并不意味着观测值彼此独立，因此带宽仍由 Newey-West 经验法则确定，不预先固定，并报告该法则选取的滞后阶数。

# %%
labels_primary = pl.read_parquet(labels_path)
eval_df = validation_rows(temporal_clean).join(
    labels_primary, on=["timestamp", "symbol"], how="inner"
)
del labels_primary
assert eval_df["timestamp"].max() < HOLDOUT_START, "the IC evaluation reached into the holdout"

sample_ts = eval_df["timestamp"].unique().sort().gather_every(IC_SAMPLE_STEP)
eval_sample = eval_df.join(sample_ts.to_frame("timestamp"), on="timestamp", how="semi")
# 显示文字：带标签的验证行共 `{eval_df.height:,}` 行，覆盖 `{eval_df['timestamp'].min()}` 至 `{eval_df['timestamp'].max()}`，抽样后保留 `{len(sample_ts):,}` 个决策时点（`{eval_sample.height:,}` 行）。
print(
    f"{eval_df.height:,} labelled validation rows spanning {eval_df['timestamp'].min()} to "
    f"{eval_df['timestamp'].max()}, thinned to {len(sample_ts):,} decision times "
    f"({eval_sample.height:,} rows)."
)
del eval_df

# %% [markdown]
# 截面中要有足够多的股票，排序才有意义。因此，若某个决策时点同时有特征值和结果值的股票不足十只，就跳过该时点。若某个特征最终得到的序列不足二十个观测值，就不对该特征做检验。

# %%
n_symbols = eval_sample["symbol"].n_unique()
min_cs_size = min(10, n_symbols)

ic_data = {}
for feat in temporal_feature_cols:
    frame = eval_sample.select("timestamp", "symbol", feat, PRIMARY_LABEL).drop_nulls()
    if frame.is_empty():
        continue
    ic_by_ts = cross_sectional_ic_series(
        frame,
        frame,
        pred_col=feat,
        ret_col=PRIMARY_LABEL,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=min_cs_size,
    )
    if len(ic_by_ts) >= 20:
        ic_data[feat] = ic_by_ts

# 显示文字：已计算 `{len(ic_data)}`/`{len(temporal_feature_cols)}` 个特征的 IC 序列
print(f"IC series computed for {len(ic_data)}/{len(temporal_feature_cols)} features")

# %% [markdown]
# <a id="a-standard-error-that-allows-for-dependence-and-a-correction-for-testing-many-columns"></a>
#
# ### 考虑序列相关性的标准误与多重检验校正
#
# 要根据平均 IC 得出结论，需要做两项调整。Newey-West 校正通过增大标准误，计入序列中相邻观测值之间的相关性。随后，Benjamini-Hochberg 方法控制所有被判为显著的特征中的错误发现率。这一步很重要，因为在百分之五的显著性水平下检验这么多列，即使只有噪声，预期也会出现一两个显著结果。

# %%
IC_LABEL_HORIZON = max(1, -(-LABEL_HORIZON_BARS // IC_SAMPLE_STEP))

hac_rows = []
for feat, ic_df in ic_data.items():
    stats = compute_ic_hac_stats(ic_df, ic_col="ic", label_horizon=IC_LABEL_HORIZON)
    stats["feature"] = feat
    hac_rows.append(stats)

if hac_rows:
    hac_df = pl.DataFrame(hac_rows)
    fdr_result = benjamini_hochberg_fdr(
        hac_df["p_value"].to_list(), alpha=0.05, return_details=True
    )
    hac_df = hac_df.with_columns(fdr_significant=pl.Series(fdr_result["rejected"].tolist()))
    hac_df = hac_df.sort(pl.col("mean_ic").abs(), descending=True)
else:
    hac_df = pl.DataFrame(
        schema={
            "feature": pl.Utf8,
            "mean_ic": pl.Float64,
            "hac_se": pl.Float64,
            "t_stat": pl.Float64,
            "p_value": pl.Float64,
            "naive_t_stat": pl.Float64,
            "fdr_significant": pl.Boolean,
        }
    )

# %%
n_tested = len(hac_df)
n_naive_sig = (
    int(hac_df.filter(pl.col("naive_t_stat").abs() > 1.96).shape[0]) if n_tested > 0 else 0
)
n_fdr_sig = int(hac_df.filter(pl.col("fdr_significant")).shape[0]) if n_tested > 0 else 0
if n_tested > 0:
    _hac_mean = hac_df["t_stat"].abs().mean()
    inflation = (
        round(float(hac_df["naive_t_stat"].abs().mean() / _hac_mean), 2)
        if _hac_mean and _hac_mean > 0
        else 1.0
    )
    _lag_lo = int(hac_df["effective_lags"].min())
    _lag_hi = int(hac_df["effective_lags"].max())
    hac_lags = f"{_lag_lo}" if _lag_lo == _lag_hi else f"{_lag_lo}-{_lag_hi}"
else:
    inflation = 1.0
    hac_lags = "none"

# 显示文字：接受检验的特征数：`{n_tested}`
print(f"Features tested: {n_tested}")
# 显示文字：未经任何校正时显著的特征数（|t| > 1.96）：`{n_naive_sig}`
print(f"Significant before any correction (|t| > 1.96): {n_naive_sig}")
# 显示文字：Benjamini-Hochberg 方法在 5% 水平下保留的特征数：`{n_fdr_sig}`
print(f"Retained by Benjamini-Hochberg at 5%: {n_fdr_sig}")
# 显示文字：自动规则选取的 Newey-West 滞后阶数：`{hac_lags}`
print(f"Newey-West lags chosen by the automatic rule: {hac_lags}")
# 显示文字：校正前与校正后的 |t| 之比：`{inflation:.1f}`x
print(f"Ratio of uncorrected to corrected |t|: {inflation:.1f}x")

# %% [markdown]
# **图 F4** 展示了初筛结果。每个条形表示一个特征在验证集上的平均 IC，并附有 Newey-West 区间。Benjamini-Hochberg 方法保留的特征用彩色标出，其余用中性色表示。查看区间有助于避免把排序本身当成结论：特征按点估计值排序，而大多数估计值与零没有显著差异。

# %%
if n_tested > 0:
    plot_ic = hac_df.sort("mean_ic")
    bar_colors = [
        COLORS["positive"]
        if row["fdr_significant"] and row["mean_ic"] > 0
        else COLORS["negative"]
        if row["fdr_significant"]
        else COLORS["neutral"]
        for row in plot_ic.to_dicts()
    ]
    ic_title = (
        "A few features rank the cross-section; the rest cannot be told from zero"
        if n_fdr_sig
        else "No temporal feature ranks the cross-section on its own"
    ) + (
        "<br><sup>Mean cross-sectional Spearman IC against the primary label on validation"
        "<br>rows, with Newey-West 95% intervals. Coloured bars are the features retained by"
        "<br>Benjamini-Hochberg at 5% across those tested.</sup>"
    )
    fig = go.Figure(
        go.Bar(
            x=plot_ic["mean_ic"],
            y=plot_ic["feature"],
            orientation="h",
            marker_color=bar_colors,
            error_x={
                "type": "data",
                "array": (1.96 * plot_ic["hac_se"]).to_list(),
                "color": COLORS["slate"],
                "thickness": 1,
            },
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
    # 显示文字：平均截面 Spearman IC（验证折）
    fig.update_layout(
        title=ic_title,
        xaxis_title="Mean cross-sectional Spearman IC (validation folds)",
        yaxis_title="Feature",
        margin={"l": 180, "t": 120},
        height=580,
    )
    # 显示文字：水平条形图，每个条形对应一个时序特征。左侧列出特征名称，底部横轴表示平均截面 Spearman IC，从上到下按 IC 排列，最大正值在顶部，最小负值在底部。所有条形都很短，与零的距离均不超过百分之一，每个条形都附有表示 Newey-West 95% 区间的误差线。虚线标出零点。大多数误差线都跨过零线，对应的条形为深石板灰色。Benjamini-Hochberg 方法保留的两个特征以彩色标出：顶部 IC 为正的条形为绿色，底部 IC 为负的条形为红色。
    show_plotly_with_alt(
        fig,
        "Horizontal bar chart with one bar per temporal feature, feature names down the left and "
        "mean cross-sectional Spearman IC across the bottom, sorted from the most positive at "
        "the top to the most negative at the bottom. Every bar is short, within one hundredth of "
        "zero, and each carries a Newey-West 95% interval whisker. A dashed rule marks zero; most "
        "whiskers cross it and those bars are left dark slate, while the two features "
        "Benjamini-Hochberg retains are coloured, green for the positive IC at the top and red "
        "for the negative one at the bottom.",
    )
else:
    # 显示文字：未绘制验证集 IC 图：每个时间戳的股票数量太少，无法进行截面排序。
    print("Validation IC chart omitted: too few symbols per timestamp to rank a cross-section.")

# %% [markdown] tags=["results"]
# <a id="what-the-validation-screen-found"></a>
#
# ### 验证集初筛的结果
#
# 上方的输出列出了 Benjamini-Hochberg 方法保留的特征数，图 F4 也展示了这一结果。解读时需要结合输出中的另外两个数值。
#
# 第一个是校正采用的滞后阶数。每个标签期限只保留一个决策时点，消除了原本会迫使带宽增大的窗口重叠。但不重叠的收益率也并非彼此独立，因此带宽由自动规则选取。在这种情况下，校正前后的 $t$ 之比接近一才有意义：校正考察了所选阶数以内的各阶滞后，发现剩余的相关性不足以明显增大标准误。如果事先把滞后阶数固定为一，也会得到同样的比值，却无法据此得出上述结论。
#
# 第二个是未经任何校正时显著的特征数。它与 Benjamini-Hochberg 方法保留的特征数之差，反映了同时检验所有列的代价。正因如此，报告这类初筛结果时要给出特征数并注明校正方法，而非列出一份排名。
#
# 需要警惕的是，收益率的计算窗口**确实重叠**，这一比值却接近一。按日期分组后直接拼成序列就会产生这样的结果，因为传入校正过程的序列顺序是任意的，即使自相关很强，结果也会显示没有自相关。这表明处理流程出了问题，不能当作流程正常的证据。对观测值做间隔抽样并按时间排序，正是为了区分这两种情况。
#
# **本次初筛不决定任何特征的取舍。** 这组特征能否在第 8 章的特征之外提供额外信息，将在 `05_evaluation` 中使用相同的验证行判定。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# **估计窗口是特征的一部分。** 用拟合参数计算的特征包含了估计这些参数时用到的全部信息。本阶段的核心要求，就是让估计窗口始终位于特征所描述的 K 线之前。代价最低的做法是按数据频率重新拟合，而非每折只拟合一次。这样也就不必再问某个特征值属于哪一折。
#
# **用第二次计算验证时间因果性，仅有自身一致性还不够。** 即使特征读取了未来数据，笔记本也可以正常运行并得到自洽的结果。把面板提前截断后重新计算，要求两次计算在共有行上的结果完全相同。这项检查无法靠巧合通过，耗时也只相当于计算三只股票的特征。
#
# **在执行任何计算或打印任何结果之前，先确定各个前向滚动窗口。** 这些特征本身没有折编号列，因此直接从特征数据框得出的任何统计结果都会覆盖整个数据框，包括留出集。先确定各折，再让所有统计都使用同一个仅含验证行的切片，就能消除整类误用。这类问题没有测试能捕捉到，因为诊断过程即使读取了留出集，也不会写出任何产物。
#
# **不同目标各有自己的前向滚动划分。** 划分时预留的间隔取决于预测目标的期限，因此包含多个预测期限的案例就有多套划分。仅为其中一套划分构建的特征产物会悄然漏掉其他划分所需的时点。这里不会报错，要到三个阶段之后，下游笔记本才会报告覆盖不足。应使用与下游使用方相同的数据框推导划分，并在写入产物时检查覆盖情况。
#
# **逐日期计算的 IC 序列必须按日期排序。** Newey-West 将行顺序视为时间顺序，不会自行排序，而 Polars 的 `group_by` 会以任意顺序返回各组。二者直接连用，得到的标准误其实是按打乱的时间顺序算出的，结果却看起来令人乐观。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# 1. **方差预测没有约束。** 这里对方差做线性回归，没有任何约束能让预测值保持在零以上，因此当冲击超出回溯窗口内的取值范围时，线性外推会产生负的预测值。C.1 节计算了这类行的占比。它们虽然很少，却左右了该列的均值和标准差，使这两个统计量无法反映特征的典型取值。标准做法是对方差的对数建模。
# 2. **聚合窗口跨越交易时段边界。** 一分钟收益率只在同一交易时段内计算，但三种方法读取的回溯窗口没有这个限制，因此开盘后不久的 K 线也会有一部分特征信息来自前一个交易日的下午。C 节开头计算了受影响行的占比，窗口越长，这一占比就越高。
# 3. **路径签名在二阶截断。** 三阶签名可以记录三个维度变化的先后顺序，而二阶只能记录两个维度之间的顺序，代价是每条路径再增加 $d^3$ 项。对于三维路径，这是否值得再增加二十七列，本笔记本没有给出结论。
#
# **下一步**：[`05_evaluation`](05_evaluation.ipynb) 将在相同的验证行上，把这组特征与第 8 章的特征放在一起做初筛。
