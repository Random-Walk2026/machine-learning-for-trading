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
# <a id="us-equities-panel-label-engineering"></a>
#
# # 美国股票面板：标签工程
#
# 本案例的每个模型都要预测这里定义的标签。如果定义出错，当场未必有任何迹象，但所有后续指标与回测都会受影响。本笔记本明确在哪个价格买入、在哪个价格卖出、两者相隔多久；逐行检查标签的两端都有价格；量化前瞻窗口重叠后数据仍含多少独立信息；在任何特征构建之前，测量案例本就认为有效的信号能赚多少；最后写出阶段 03 要读取的文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 用公式定义前瞻收益，写清按哪个价格建仓、按哪个价格平仓，以及两端相隔多少个交易日
# - 实际检验每个有标签的行是否在恰好指定数量的交易日之后有价格，并对每个无标签行说明原因
# - 先计算收益，再按最低价格与最低成交额筛选，避免删除某一行改变其他行的前瞻期限
# - 量化相邻行共享多少前瞻窗口，并据此换算文件中重叠收益所代表的独立观测数
# - 在构建其他特征之前，把原先就有依据的信号与标签对照，采用允许窗口重叠的标准误衡量其表现
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应内容、前置条件与产物
#
# 第 7 章第 7.2 节。通过 `load_us_equities()` 读取考虑拆股和股息的复权日频面板，其覆盖范围见 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb)；另读取声明标签集合、期限和留出期边界的 `config/setup.yaml`。写出 `labels/fwd_ret_1d.parquet`、`labels/fwd_ret_5d.parquet` 与 `labels/fwd_ret_21d.parquet`，每份文件旁均有小型 JSON 记录其内容哈希。`03_financial_features.py` 按名称直接读取 `fwd_ret_1d.parquet`，建模阶段通过 `labels.variants` 读取其他变体。

# %%
# 中文说明
# 美国股票面板的标签工程。
"""US Equities Panel: Label Engineering."""

import math
import warnings
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.coverage import assert_sessions_complete
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from data import load_us_equities
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, format_pct_axis, show_with_alt

warnings.filterwarnings("ignore")

CASE_STUDY_ID = "us_equities_panel"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# `START_DATE` 是价格历史的起点。向后推迟它的代价不止少掉几个交易日：B 节的可交易性筛选需先积累一个月的成交量历史才能让任何股票入选，所以新起点后的首批交易日可能没有任何合格股票。E 节的离散程度和 G 节的秩相关又都需要每个交易日具有足够宽的横截面才有意义。

# %% tags=["parameters"]
START_DATE = "1990-01-01"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签的全部设置均在 `config/setup.yaml` 中声明并从那里读取，避免本笔记本与下游建模阶段各自保存一份可能不一致的期限。
#
# `resolve_label_horizon` 优先读取显式的 `labels.horizons` 条目，缺失时回退到交叉验证缓冲期。两者使用不同字段，因为确保折之间独立的间隔不必等于结果实现的期限；本案例中二者恰好相同，均按交易日声明。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"].get("variants", [])]
HORIZONS = {
    name: int(resolve_label_horizon(CASE_STUDY_ID, name, setup).rstrip("Dd"))
    for name in LABEL_NAMES
}
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
END_DATE = setup["evaluation"]["holdout_end"]

# B 节的可交易性筛选。`03_financial_features` 使用相同的三项常量重建该筛选。
MIN_PRICE, MIN_ADV_USD, ADV_WINDOW = 5.0, 1_000_000, 21

for name in LABEL_NAMES:
    role = "the primary label" if name == PRIMARY_LABEL else "a variant"
    plural = "s" if HORIZONS[name] > 1 else ""
    # 显示文字：`{name}` 即 `{role}`，表示未来 `{HORIZONS[name]}` 个交易日的收益。因此模型预测的是这一期限的变动，采用它的策略也按相应长度持仓（即英文的 session`{plural}`）。
    print(
        f"{name} is {role}: the return over the next {HORIZONS[name]} trading session{plural}, "
        "so a model trained on it predicts a move that far out and a strategy using it holds a "
        "position that long."
    )
# 显示文字：价格从 `{START_DATE}` 至 `{END_DATE}`，下方所有诊断均在 `{HOLDOUT_START}` 截止。届时尚未实现的收益属于留出期，可以写入标签文件，但直到案例最终评估前都不读取。
print(
    f"Prices run from {START_DATE} to {END_DATE}, and every diagnostic below stops at "
    f"{HOLDOUT_START}. A return that has not finished by then belongs to the holdout, which is "
    "written into the label files and read by nothing until the case study is finished."
)
# 显示文字：股票要在某交易日可交易，实际收盘报价必须超过 `{MIN_PRICE:.0f}` 美元，而且截至当日的连续 `{ADV_WINDOW}` 个交易日必须每天参与交易，平均美元成交额超过 `{MIN_ADV_USD:,}` 美元。这大致是使一个十分位组内的仓位能够成交而不明显推动价格所需的条件。
print(
    f"A stock is tradable on a session when its printed close is over ${MIN_PRICE:.0f} and its "
    f"dollar volume over the {ADV_WINDOW} sessions ending on it - all of which it has to have "
    f"traded - averaged more than ${MIN_ADV_USD:,}, which is roughly what a decile-sized "
    "position needs in order to be filled without moving the price."
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 假设涉及横截面及其广度。没有一只美国股票单独含有很强的可预测收益，但面板很宽。主动管理基本定律认为，把微弱的单股优势用于数千只股票，仍可能汇成组合层面的优势。要检验的是能否依据近期价格历史给股票彼此排序，所以标签是前瞻价格收益，策略对排名的十分位组做多、做空。
#
# 决策频率来自 `setup.yaml`：每日收盘决定头寸，下一次开盘入场。主预测期限因此为一个交易日，也恰是重叠最少、独立观测最多的期限。周频和月频变体则问，当组合换手频率分别降至原先的五分之一和二十分之一时，同一排序是否仍带来收益。考察的是成本与换手，无须另提一个预测假设。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 构造标签前的准备
#
# 只有当价格序列已复权、按时间排列且所需数据齐全时，前瞻窗口才有意义。`adj_close` 包含拆股与股息调整，使跨越拆股的收益不会把拆股本身误当作价格波动。先按 `symbol` 再按 `timestamp` 排序，才能让移位表示“该股票的下一个交易日”。
#
# 可交易性筛选回答不同的问题，因此需要另一种价格。股票要在某日入选，其**当日实际收盘报价**必须超过五美元，且此前一个月实际平均每天成交额超过一百万美元。价格条件用 `close`，流动性条件用 `close * volume` 的 21 个交易日平均值。两者都是当天行情带已有的数值，决策时可以知道。
#
# 流动性条件按交易日计算，与 C 节前瞻窗口一致。均值使用该股自身的行，因为没有参与的交易日未贡献成交量；但只有在这 21 行恰好是截至当日的连续 21 个交易日时，该行才合格。否则，股票停牌一个月再复牌，还能凭停牌前的交易量入选，而那不代表它当前的成交水平。[`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 在同一面板上用相同条件筛选，[`03_financial_features`](03_financial_features.ipynb) 又从相同三项常量重建筛选，因此三个阶段纳入相同的“股票—交易日”组合。
#
# 复权序列不能回答可交易性问题，因为复权因子的基准在供应商文件末尾。早年的 `adj_close` 是当时价格除以从那时至文件最后一个交易日的全部拆股、股息调整，因而 `close /
# adj_close` 在各股最后一个交易日等于一，向历史回溯时会增大。在这种价格上设五美元下限，筛掉的可能是未来公司行动的影响，而非当时股价。于是某些当日实际明显高于五美元的记录也会被删掉，且主要集中在最早几折用于训练的样本前段。
#
# 美元成交额根本不需要调整。一次一拆二使价格减半、成交股数翻倍，`close * volume` 在拆股前后不变。但 `adj_close * adj_volume` 无法通过同样检验：`adj_volume` 只含拆股因子，而 `adj_close` 同时含拆股与股息，二者相乘后还残留以样本末端为基准的股息因子，从而低估派息股票的成交金额，日期越早低估越严重。
#
# **先计算前瞻收益，再执行筛选。** 若先删除不合格行，保留行之后的下一行未必是下一交易日。股票若一度低于任一门槛再恢复，其标签就会包含整个不合格阶段，却被报告成单日收益。后筛选可得到相同的合格股票池，同时只删除整行，绝不改变保留行查看哪个未来时点。D 节先检查每个窗口，再应用筛选。

# %%
prices = load_us_equities(start_date=START_DATE, end_date=END_DATE)
if prices.schema["timestamp"] == pl.Datetime:
    prices = prices.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))
prices = prices.sort(["symbol", "timestamp"])

# 记录为每个标签的 `inputs`，否则换用更新后的下载再运行将无法与本次区分。`adj_close` 决定标签值，实际收盘报价和成交量决定哪些行最终写出，因此仅修正成交量也会改变产物。
MARKET_DATA_DIGEST = value_digest(prices, ["symbol", "timestamp", "close", "volume", "adj_close"])

# 显示文字：`{prices['symbol'].n_unique():,}` 只股票，`{prices.height:,}` 行
print(f"{prices['symbol'].n_unique():,} stocks, {prices.height:,} rows")
# 显示文字：日期从 `{prices['timestamp'].min()}` 至 `{prices['timestamp'].max()}`
print(f"Dates {prices['timestamp'].min()} to {prices['timestamp'].max()}")
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# 计算任何期限之前，须先确定归档中的哪些日期是真实交易日。交易日是交易所开市的日期，但归档在少数休市日也有零星成交，那些日期不能实际建仓或平仓。`config/setup.yaml` 中的 `evaluation.calendar` 指明交易所，`get_sessions` 把每个日期映射到相应交易日；映射到自身就代表当天开市，零星成交则映射到相邻交易日。[`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 对同一归档也做了这项检查。
#
# 将剩下的日期依次编号，两个编号之差就是相隔的交易日数。有了这个计数器，“未来五个交易日”才不是简单的后五行。连接时同时删除休市日零星记录，不让它们进入标签文件。由于文件只含交易日，[`utils/cv_splits.py`](../../utils/cv_splits.py) 才能在标签文件自身的时间线上按位置计算清除间隔，并确实得到交易日数。

# %%
dates = prices.select("timestamp").unique().sort("timestamp")
settling_session = pl.Series(
    TradingCalendar(setup["evaluation"]["calendar"])
    .get_sessions(pd.DatetimeIndex(dates["timestamp"].to_list(), tz="UTC"))
    .to_numpy()
).cast(pl.Date)
sessions = (
    dates.filter(settling_session == pl.col("timestamp"))
    .with_row_index("session")
    .with_columns(pl.col("session").cast(pl.Int64))
)

panel = prices.join(sessions, on="timestamp", how="inner").sort(["symbol", "timestamp"])

# 显示文字：归档共 `{dates.height:,}` 个日期，其中 `{sessions.height:,}` 个是 `{setup['evaluation']['calendar']}` 的交易日；其余 `{dates.height - sessions.height}` 个日期只有零星成交，共排除 `{prices.height - panel.height:,}` 行
print(
    f"{sessions.height:,} of {dates.height:,} dates in the archive are "
    f"{setup['evaluation']['calendar']} sessions; the other {dates.height - sessions.height} "
    f"carry stray prints and take {prices.height - panel.height:,} rows with them"
)

# %% [markdown]
# 上方过滤器只回答一个方向的问题：归档包含哪些交易所未开市的日期。反过来，如果交易所**确实**开市，归档却没有任何成交记录，就没有可检查的行。查询都会成功，不会抛错，只有整天的数据消失。下游滚动窗口按顺序读取输入，把相邻元素当成相邻交易日，结果会把漏掉这一日后的跨日跳变当成单日变化。
#
# 该归档恰好缺失一个交易日，即周三 `2017-11-08`。原始归档当天就没有任何记录，属于上游缺失。在 1962-01-02 至 2018-03-27 的整个归档中，它是 14,156 个纽约证券交易所交易日中唯一缺少的一个。在这里显式声明这一例外，允许它通过；若出现第二个，将在写入任何文件前拒绝继续。

# %%
KNOWN_ABSENT_SESSIONS = [date(2017, 11, 8)]

_session_dates = sessions["timestamp"]
_declared = assert_sessions_complete(
    _session_dates.to_list(),
    calendar=setup["evaluation"]["calendar"],
    known_absent=KNOWN_ABSENT_SESSIONS,
    source="02_labels session index",
)
# 显示文字：从 `{_session_dates.min()}` 至 `{_session_dates.max()}`，除前面明确声明的 `{_declared}` 外，所有 `{setup['evaluation']['calendar']}` 交易日都在归档中
print(
    f"Every {setup['evaluation']['calendar']} session between {_session_dates.min()} and "
    f"{_session_dates.max()} is in the archive except {_declared}, which is declared above"
)

# %% [markdown]
# 按十年查看面板内容，其中两项变化影响本笔记本后续分析。第一，每日有报价的股票数在样本期内持续增加，所以固定股票数量的门槛在起点与终点意义不同；G 节改以典型日期股票数中位数的一定比例设定横截面下限。第二，典型股票的日成交金额比股价增长快得多，所以美元成交额筛选对早期影响最大，对后期几乎没有影响。对照最后两列即可看到：价格列大致平坦，成交额列却不是。

# %%
panel.with_columns((pl.col("timestamp").dt.year() // 10 * 10).alias("decade")).group_by(
    "decade"
).agg(
    pl.col("timestamp").n_unique().alias("sessions"),
    pl.col("symbol").n_unique().alias("stocks"),
    (pl.len() / pl.col("timestamp").n_unique()).round(0).alias("stocks_per_session"),
    pl.col("close").median().round(2).alias("median_close"),
    (pl.col("close") * pl.col("volume")).median().round(0).alias("median_dollar_volume"),
).sort("decade")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构造
#
# 一次写清成交价格约定，在三个期限上一致采用：
#
# $$r^{(h)}_{i,t} = \frac{P_{i,t+h}}{P_{i,t}} - 1$$
#
# 其中 $P$ 为股票 $i$ 的复权收盘价，$t+h$ 是 $h$ 个**交易日**后对应的时点。这是第 7.2 节的收盘到收盘约定。实际回测按 `setup.yaml` 在下一次开盘成交，两者确有差距。[`19_costs`](19_costs.ipynb) 后续会处理相关交易成本，但它扫描的是佣金与价差，不会改写收益定义。
#
# 在一只股票内部向后数 $h$ 行，未必等于向后数 $h$ 个交易日。停牌或供应商漏报价时，该股自己的记录中缺少相应日期，向后第 $h$ 行就可能落在超过 $h$ 个交易日之后，使较长的价格变动被标成较短期限。这种情况在面板中罕见，危险也正源于此：抽查很难碰到，但仍足以让一个文件出现数千行下游无法辨认的错标。
#
# 因此平仓价不取自后面第 $h$ 行，而是按交易日编号增加 $h$ 后精确查找。`rows_sessions_ahead` 取出股票当日在自己序列中的那一行，改以窗口开启日为键，使普通连接即可把当前行与真正的终点价格配在一起。如果该股票在那个确切交易日无观测，就没有可用于计算的匹配价格，标签留空；中间日期不进入公式，也无需全有观测。
#
# `from_end` 从每只股票自己的最后一个交易日向前计数，供 D 节分析边界形态。它和 `session` 都不会写入标签文件，该文件只写三列。


# %%
def rows_sessions_ahead(horizon: int) -> pl.DataFrame:
    # 中文说明
    # 查找每只股票在 `horizon` 个交易日后的记录，并将键改为窗口开始的交易日。
    """Each stock's row `horizon` sessions later, re-keyed to the session the window opens on."""
    return panel.select(
        "symbol",
        (pl.col("session") - horizon).alias("session"),
        pl.col("session").alias("_end_session"),
        pl.col("timestamp").alias("_label_end"),
        pl.col("adj_close").alias("_end_close"),
    )


labels_df = panel.with_columns(
    (pl.col("session").max().over("symbol") - pl.col("session")).alias("from_end")
)
for label_name, horizon in HORIZONS.items():
    labels_df = (
        labels_df.join(
            rows_sessions_ahead(horizon).select("symbol", "session", "_end_close"),
            on=["symbol", "session"],
            how="left",
        )
        .with_columns((pl.col("_end_close") / pl.col("adj_close") - 1).alias(label_name))
        .drop("_end_close")
    )

# 显示文字：已为 `{panel.height:,}` 个“股票—交易日”组合构造 `{', '.join(LABEL_NAMES)}`
print(f"Constructed {', '.join(LABEL_NAMES)} on {panel.height:,} stock-sessions")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 移位通常都能返回某个结果，问题是它是否真是标签声称的量。以下各项即使失效，也会留下看似合理的数字，所以都须用断言实际核实。
#
# 第三项断言进行完整对账。每个无标签行都必须且只能归入一个原因：窗口超出该股最后交易日，该股在窗口终点无观测，或两端之一的价格缺失。这三类加上有标签行，共四项计数，必须等于数据框高度。标签跨过股票代码边界，或短期标签被长期标签的空值集合误删，都会破坏这个等式。本面板更可能出现后一问题：与日标签相比，每只股票的月标签多出二十行空值，共用一个 `drop_nulls` 会悄悄将日标签文件的范围裁成月标签文件的范围。

# %%
for label_name, horizon in HORIZONS.items():
    checked = labels_df.join(rows_sessions_ahead(horizon), on=["symbol", "session"], how="left")
    tail = pl.col("from_end") < horizon
    absent = ~tail & pl.col("_end_session").is_null()
    unpriced = ~tail & ~absent & (pl.col("adj_close").is_null() | pl.col("_end_close").is_null())
    causes = {
        "past the stock's last session": tail,
        "the stock did not trade on the closing session": absent,
        "no price at an end": unpriced,
    }
    labelled = checked.drop_nulls(label_name)

    # 1. 若窗口超出该股票的最后一个交易日，标签必须为空。
    assert checked.filter(tail)[label_name].null_count() == checked.filter(tail).height

    # 2. 每个有标签窗口的终点恰好在起点之后 `horizon` 个交易日。
    span = pl.col("_end_session") - pl.col("session")
    assert labelled.filter(span != horizon).height == 0, label_name

    # 3. 有标签行加上三种缺标签原因必须涵盖全部记录，每行只计一次。
    counts = {cause: checked.filter(cond).height for cause, cond in causes.items()}
    assert labelled.height + sum(counts.values()) == checked.height, (label_name, counts)

    # 4. 不得从空收益派生离散标签。本笔记本只写连续型标签，因此从类型上此处自然满足。
    assert labels_df.schema[label_name] == pl.Float64, label_name

    unlabelled = ", ".join(f"{n:,} {cause}" for cause, n in counts.items())
    # 显示文字：`{label_name}`：`{labelled.height:,}` 行有标签，全部恰好在 `{horizon}` 个交易日后结束；无标签 `{unlabelled}` 行
    print(
        f"{label_name}: {labelled.height:,} labelled, every one closing exactly {horizon} "
        f"session(s) later; unlabelled {unlabelled}"
    )

# %% [markdown]
# 下图位置零代表每只股票最后一个交易日。非空率必须在最后恰好 `horizon` 个位置内降到零，更早处近似平坦。单个有效行总数不能暴露本检查针对的两项问题：尾部被编出假值，或短期限标签被长期限的缺失范围遮掉。平坦段实际上接近一；期限之外仍为空的是前面计数过的终点缺报价记录，比例太小，在这个尺度上不易看见。图中只读取缺失状态，不查看任何标签数值，故不受留出期结果影响。在可交易性筛选前绘图，因为筛选会删除整行，不会将标签置空。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(name).is_not_null().mean().alias(name) for name in LABEL_NAMES])
    .sort("from_end")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in zip(LABEL_NAMES, (COLORS["blue"], COLORS["amber"], COLORS["copper"])):
    ax.step(profile["from_end"], profile[name], where="mid", color=colour, lw=1.8, label=name)
    ax.axvline(HORIZONS[name] - 0.5, color=colour, linestyle=":", lw=1)
# 显示文字：距离各股票序列末端的交易日数
ax.set_xlabel("Sessions from the end of each stock's series")
# 显示文字：标签非空的股票比例
ax.set_ylabel("Share of stocks with a non-null label")
ax.set_ylim(-0.05, 1.08)
# 显示文字：各标签的空值尾部深度恰等于自身期限
# 显示文字：点线标出各期限；若人为填造尾部，曲线会平坦地穿过边界
add_message_title(
    ax,
    "Each label's null tail is exactly as deep as its own horizon",
    subtitle="Dotted lines mark each horizon; a fabricated tail would sit flat across it",
)
ax.legend(loc="center left", frameon=False)
# 显示文字：按距各股票序列末端的位置计算标签非空率。
show_with_alt(fig, "Non-null label rate by position from the end of each stock's series.")

# %% [markdown]
# 在上方断言已核查窗口的数据框上应用 B 节声明的可交易性筛选。`session` 取自市场自己的日期清单，筛选后不会重新编号，因此被删除的时段在 F 节仍表现为缺口，不会悄悄压缩。计算窗口重叠统计必须使用这个时间网格。

# %%
ADV_COVERED = pl.col("session") - pl.col("session").shift(ADV_WINDOW - 1) == ADV_WINDOW - 1

# 先排序，因为上面的标签连接不保证顺序，而下方滚动均值与覆盖检查都要读取相邻行。
screened = labels_df.sort(["symbol", "timestamp"]).with_columns(
    (pl.col("close") * pl.col("volume")).rolling_mean(ADV_WINDOW).over("symbol").alias("adv_21d"),
    ADV_COVERED.over("symbol").alias("adv_covered"),
)
eligible = screened.filter(
    pl.col("adv_covered") & (pl.col("close") > MIN_PRICE) & (pl.col("adv_21d") > MIN_ADV_USD)
)

# 显示文字：合格记录：`{labels_df.height:,}` 个股票交易日组合中有 `{eligible.height:,}` 个（`{eligible.height / labels_df.height:.1%}`），共 `{eligible['symbol'].n_unique():,}` 只股票
print(
    f"Eligible: {eligible.height:,} of {labels_df.height:,} symbol-sessions "
    f"({eligible.height / labels_df.height:.1%}), {eligible['symbol'].n_unique():,} stocks"
)
# 显示文字：有 `{screened.filter(~pl.col('adv_covered').fill_null(False)).height:,}` 行不具备连续 `{ADV_WINDOW}` 个交易日的成交量窗口，无法按成交额筛选
print(
    f"  {screened.filter(~pl.col('adv_covered').fill_null(False)).height:,} rows carry no "
    f"unbroken {ADV_WINDOW}-session volume window and cannot be screened on turnover at all"
)

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准比率
#
# 标签处于什么数量级？它在不同股票和不同市场状态中含义是否相同？从这里到 G 节的所有计算，都只纳入前瞻窗口在留出期开始之前**结束**的行。如果某行在边界前数日观测到，但收益由留出期内的价格决定，仅按观测日期筛选，就会在看似排除了留出期的诊断中混入留出价格。标签文件本身仍保留包括留出期在内的每个可交易行；受限制的是本笔记本允许查看什么。

# %%
dev = {}
for label_name, horizon in HORIZONS.items():
    # 标签实现的日期由标签本身决定，必须从构造标签所用的完整序列取出。若在筛选后数据框中查找，读到的是下一次可交易日期，可能更晚，还会受决策后发生的事情影响。
    ends = rows_sessions_ahead(horizon).select("symbol", "session", "_label_end")
    dev[label_name] = (
        eligible.join(ends, on=["symbol", "session"], how="left")
        .filter(pl.col("_label_end") < HOLDOUT_START)
        .drop_nulls(label_name)
    )
    frame = dev[label_name]
    # 显示文字：`{label_name}`：开发期共 `{frame.height:,}` 行，截至 `{frame['timestamp'].max()}`
    print(f"{label_name}: {frame.height:,} development rows through {frame['timestamp'].max()}")

# %% [markdown]
# 将三种标签画在同一坐标轴上，采用相同分箱以及对数计数轴。图要支持的结论是形态而非宽度，三个离散程度指标足以描述宽度，下方会打印。随着期限拉长，概率质量从中心向两端尾部移动，并非整个主体等比例摊开。横轴对称且比任何一种标签的完整范围都窄，落在轴外的行在下方计数，不绘入图中。

# %%
bins = np.linspace(-0.30, 0.30, 121)
styles = [
    dict(color=COLORS["copper"], alpha=0.55, zorder=1),
    dict(color=COLORS["amber"], alpha=0.55, zorder=2),
    dict(color=COLORS["blue"], histtype="step", lw=2, zorder=3),
]
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, style in zip(reversed(LABEL_NAMES), styles):
    series = dev[name][name]
    ax.hist(series.to_numpy(), bins=bins, label=f"{name}, std {series.std():.3f}", **style)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
# 显示文字：按复权收盘价计算的前瞻收益
ax.set_xlabel("Forward return on the adjusted close")
# 显示文字：每个区间的行数（对数刻度）
ax.set_ylabel("Rows per bin, log scale")
# 显示文字：期限越长，分布中心的质量越向两端尾部转移
# 显示文字：开发窗口，相同分箱；超出横轴范围的行在下方计数
add_message_title(
    ax,
    "The longer horizons move mass out of the centre into both tails",
    subtitle="Identical bins, development window; rows beyond the axis are counted below",
)
ax.legend(loc="lower center", frameon=False)
# 显示文字：三种标签的直方图，共用相同分箱与对数计数轴。
show_with_alt(fig, "Histograms of all three labels on identical bins and a log count axis.")

std = {name: dev[name][name].std() for name in LABEL_NAMES}
for name in LABEL_NAMES:
    frame, column = dev[name], pl.col(name)
    out = frame.filter(column < bins[0]).height, frame.filter(column > bins[-1]).height
    root_h = math.sqrt(HORIZONS[name] / PRIMARY_HORIZON)
    # 显示文字：`{name}`：标准差 `{std[name]:.5f}`，为主标签的 `{std[name] / std[PRIMARY_LABEL]:.2f}` 倍，期限平方根缩放预测为 `{root_h:.2f}` 倍；峰度 `{frame[name].kurtosis():.1f}`，横轴左侧之外 `{out[0]:,}` 行、右侧之外 `{out[1]:,}` 行
    print(
        f"{name}: std {std[name]:.5f}, {std[name] / std[PRIMARY_LABEL]:.2f}x the primary label "
        f"against {root_h:.2f} under square-root-of-horizon scaling, kurtosis "
        f"{frame[name].kurtosis():.1f}, {out[0]:,} left and {out[1]:,} right of the axis"
    )

# %% [markdown]
# 第 7.2 节要求沿时间追踪基准比率。对要在横截面上排序的连续标签，真正需要稳定的是排名所跨越的收益离散程度；若它变化，同样的秩相关所对应的收益幅度也会不同。先逐交易日在股票间测量离散程度，再按年取平均，图中描述的是某天两只股票的收益可能相差多少，即排序模型实际面对的量，而非整体面板在相邻两天之间变动多少。

# %%
annual = (
    dev[PRIMARY_LABEL]
    .group_by("timestamp")
    .agg(pl.col(PRIMARY_LABEL).std().alias("dispersion"))
    .with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.col("dispersion").mean())
    .sort("year")
)
peak, low = (annual.sort("dispersion", descending=d).row(0, named=True) for d in (True, False))
median_dispersion = annual["dispersion"].median()

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.bar(annual["year"], annual["dispersion"], color=COLORS["blue"], width=0.7)
# 显示文字：各年取值的中位数
ax.axhline(median_dispersion, color=COLORS["copper"], linestyle="--", lw=1.2, label="median year")
ax.set_xticks(annual["year"].to_list()[::4])
# 显示文字：年份
ax.set_xlabel("Year")
# 显示文字：横截面标准差，按交易日取平均
ax.set_ylabel("Cross-sectional std, mean over sessions")
format_pct_axis(ax)
# 显示文字：最动荡年份的横截面离散程度超过最平静年份的两倍
# 显示文字：`{PRIMARY_LABEL}` 的每日股票间收益离散程度，按年平均
add_message_title(
    ax,
    "Cross-sectional dispersion more than doubles from quietest year to loudest",
    subtitle=f"Daily spread across stocks in {PRIMARY_LABEL}, averaged over each year",
)
ax.legend(loc="upper right", frameon=False)
# 显示文字：主标签日度横截面离散程度的年度平均值。
show_with_alt(fig, "Annual mean of the daily cross-sectional dispersion of the primary label.")

# 显示文字：离散程度在 `{peak['year']:.0f}` 达到峰值 `{peak['dispersion']:.2%}`，而 `{low['year']:.0f}` 为 `{low['dispersion']:.2%}`，相差 `{peak['dispersion'] / low['dispersion']:.2f}` 倍；各年中位数为 `{median_dispersion:.2%}`
print(
    f"dispersion peaks at {peak['dispersion']:.2%} in {peak['year']:.0f} against "
    f"{low['dispersion']:.2%} in {low['year']:.0f}, a ratio of "
    f"{peak['dispersion'] / low['dispersion']:.2f}; median year {median_dispersion:.2%}"
)

# %% [markdown] tags=["results"]
# 在开发窗口，日标签标准差为 0.02849，周标签为 0.06187，月标签为 0.12338；后两者分别是日标签的 2.17 倍和 4.33 倍，略低于按期限平方根缩放所预期的 2.24 倍与 4.58 倍，即比连续独立日度变动应产生的分布稍窄。期限增加时尾部也变薄：超额峰度从日标签的 96.5 降至月标签的 21.6，因为一个月的收益平滑了主导日度尾部的单日跳变。排序面对的横截面尺度并不恒定：2000 年离散程度高达 4.31%，2013 年为 1.88%，相差 2.29 倍，各年中位数为 2.15%。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 窗口重叠与有效样本量
#
# 每个交易日都对跨多个交易日的标签采样，会使相邻行共享大部分前瞻窗口，所以总行数高估了证据量。用两类不同单位的测量回答问题：重叠衰减得有多快，以及计入重叠后这些行相当于多少有效观测。`effective_sample_size` 按股票应用第 7.2 节的平均唯一性加权，因为同时覆盖相同收益区间的窗口数，是同一股票自身窗口的属性。
#
# 两种计算都基于市场日期清单 `session`，而非在筛后幸存行上的位置。否则原本隔着一段被删除时段的两行会被视作相邻，把完全不共享收益的窗口配对，高估重叠程度。
#
# 日标签可用于核对这套算术：相邻单交易日前瞻收益由不重叠的收益区间构成，所以有效样本数必须精确等于行数。若把作为起点的行情也当作已占用，结果就会错误地减半。

# %%
max_lag = max(HORIZONS.values()) + 4
acf = {
    name: panel_autocorrelation(dev[name], name, max_lag=max_lag, bar_col="session")
    for name in LABEL_NAMES
}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, max_lag + 1)
for name, colour in zip(LABEL_NAMES, (COLORS["blue"], COLORS["amber"], COLORS["copper"])):
    ax.plot(lags, acf[name], "o-", ms=3, c=colour, lw=1.6, label=name)
    ax.axvline(HORIZONS[name], color=colour, linestyle=":", lw=1.2)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
# 显示文字：滞后交易日数
ax.set_xlabel("Lag in trading sessions")
# 显示文字：面板自相关
ax.set_ylabel("Panel autocorrelation")
# 显示文字：每种标签的窗口重叠效应都在其自身期限处衰减到零
# 显示文字：点线标出各期限；期限之后剩余的相关性不再来自窗口重叠
add_message_title(
    ax,
    "The overlap in each label decays to zero at its own horizon",
    subtitle="Dotted lines mark each horizon; what remains past one is not overlap",
)
ax.legend(loc="upper right", frameon=False)
# 显示文字：三种标签的面板自相关与滞后交易日数。
show_with_alt(fig, "Panel autocorrelation of all three labels against lag in trading sessions.")

# 期限为 h 的标签使用窗口内实现的 h 个收益，与晚一个交易日的相邻窗口共享 h-1 个，因此平均唯一性趋近 1/h。
for label_name, horizon in HORIZONS.items():
    n_rows, n_eff = effective_sample_size(dev[label_name], horizon=horizon, bar_col="session")
    at_horizon = "" if horizon == 1 else f" and {acf[label_name][horizon - 1]:.3f} at lag {horizon}"
    # 显示文字：`{label_name}`：N=`{n_rows:,}`，N_eff=`{n_eff:,.0f}`，比率为 `{n_eff / n_rows:.4f}`，这种充分重叠窗口的理论比率为 `{1 / horizon:.4f}`；滞后 1 时自相关为 `{acf[label_name][0]:.3f}``{at_horizon}`
    print(
        f"{label_name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / horizon:.4f} for windows overlapping this fully; autocorrelation "
        f"{acf[label_name][0]:.3f} at lag 1{at_horizon}"
    )

# %% [markdown] tags=["results"]
# 日标签的 8,764,331 行开发期记录对应 8,764,331 个有效观测，比率恰好为 1.0000，符合窗口无重叠的要求。周标签的 8,754,174 行对应 1,776,784 个有效观测，比率 0.2030，充分重叠的五日窗口理论为 0.2000；月标签的 8,713,856 行对应 436,516 个有效观测，比率 0.0501，理论为 0.0476。两个变体均略高于参考值，因为股票退出可交易股票池会使重叠提前结束。滞后 1 时的自相关分别为日标签 -0.015、周标签 0.784、月标签 0.944；周标签在滞后 5 时降至 -0.044，月标签在滞后 21 时降至 -0.019。因此按日采样月标签虽获得约二十倍于按月采样的行数，每行对应的证据却只约有二十分之一。各折所需的清除间隔由前瞻窗口本身决定，不由这些计数决定。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基准门槛
#
# 在前述相同的开发期行上，无需做任何特征工程，先用一个信号对照主标签：案例假设中指明的跳月动量，即十二个月前至一个月前的收益。`setup.yaml` 将其声明为因果处理变量，`03_financial_features` 会以 `ret_12m_skip` 的名称重新计算。Jegadeesh 和 Titman（1993）剔除最近一个月，是因为该月内短期反转与动量方向相反。先量化已有信号，后续所谓改进才有有意义的参照。
#
# 信息系数是同一交易日报价的个股中，信号与标签的秩相关，再跨交易日求平均。排序模型据此评分：按每一天分别判断，信号排在前面的股票是否跑赢排在后面的股票。横截面太窄的交易日不会进入平均值。门槛使用各日横截面规模中位数的一半，便于迁移到不同规模的股票池。标准误采用 HAC 校正，允许 IC 序列在相邻交易日间自相关；普通标准误假定不存在这种依赖，可能给出过窄的范围。
#
# 两个回看端点均像标签终点那样在交易日清单上查找。理由相同：若个股漏过交易日，向前回溯 252 行就会超出十二个月。

# %%
MOMENTUM_LOOKBACK, MOMENTUM_SKIP = 252, 21  # 以交易日定义的 12-1 动量


def close_sessions_back(lag: int, name: str) -> pl.DataFrame:
    # 中文说明
    # 给出各股票在 `lag` 个交易日前的收盘价，并将键重设为读取该价格的交易日。
    """Each stock's close `lag` sessions earlier, re-keyed to the session reading it."""
    return panel.select(
        "symbol", (pl.col("session") + lag).alias("session"), pl.col("adj_close").alias(name)
    )


# 在完整价格序列上构建，原因与标签相同：若在筛选后的数据框上回看，就会穿过筛选所删除的交易日，实际回看期变长。
momentum = (
    panel.select("symbol", "timestamp", "session")
    .join(close_sessions_back(MOMENTUM_SKIP, "_skip"), on=["symbol", "session"], how="left")
    .join(close_sessions_back(MOMENTUM_LOOKBACK, "_start"), on=["symbol", "session"], how="left")
    .select("symbol", "timestamp", (pl.col("_skip") / pl.col("_start") - 1).alias("ret_12m_skip"))
)
baseline = (
    dev[PRIMARY_LABEL]
    .join(momentum, on=["symbol", "timestamp"], how="left")
    .drop_nulls("ret_12m_skip")
)
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="ret_12m_skip",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 在任意打乱的时间顺序上计算 HAC 自协方差没有意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=PRIMARY_HORIZON)

# 显示文字：基准：跳月动量相对于 `{PRIMARY_LABEL}`，共 `{baseline.height:,}` 行；横截面至少 `{min_obs:,}` 只股票
print(
    f"Baseline: skip-month momentum against {PRIMARY_LABEL}, "
    f"{baseline.height:,} rows, minimum cross-section {min_obs:,} stocks"
)
# 显示文字：有 `{ic.height:,}` 个交易日同时具备信号和标签，其中 `{stats['n_periods']:,}` 个通过最小横截面门槛，纳入平均值
print(
    f"  {ic.height:,} sessions carry both the signal and the label; {stats['n_periods']:,} of "
    f"them clear the minimum cross-section and are the ones averaged"
)
# 显示文字：平均 IC 为 `{stats['mean_ic']:.4f}`
print(f"  mean IC {stats['mean_ic']:.4f}")
# 显示文字：采用 `{stats['effective_lags']}` 阶 Bartlett 滞后的 HAC t 值为 `{stats['t_stat']:.2f}`，朴素 t 值为 `{stats['naive_t_stat']:.2f}`，p 值为 `{stats['p_value']:.3g}`
print(
    f"  HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 跳月动量相对日标签的平均信息系数为 0.0105，为正，与动量假设一致。总共有 6,300 个交易日至少有部分股票同时具备信号和标签，其中 5,062 个交易日有至少 631 只这样的股票，用于计算均值；排除的 1,238 个交易日处在样本早期，横截面过窄，秩相关说明不了多少问题。普通标准误给出的 t 统计量为 5.35。Newey-West 规则在此选择 9 阶滞后，明显高于单交易日期限本身需要的零阶，HAC t 值为 4.76，p 值为 2e-06。因此后续特征要超越的是一个经校正后仍与零有别、平均 IC 达 0.0105 的基准。即使标签本身不重叠，这项校正仍使统计量减少约十分之一，原因是 IC 序列自身有持续性，而滞后阶数的选择正是对它作出响应。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 产物与审计记录
#
# 各标签文件旁都会写出一个小型 JSON 文件 `labels/<name>.digest.json`，让后续阶段无须重新读取数据，即可判断当前文件是否就是构建下游时所依据的那一版。JSON 包含标签值的哈希，任一数值或任一行变化都会改变哈希。此外记录文件行数、主键列、写入它的笔记本，以及生成标签所用价格数据的哈希。最后一项能区分重新下载更新数据后重跑与沿用原下载重跑，若没有它便难以察觉。
#
# 每份文件只删除自身的空标签行，因此日标签可以保留月标签无法覆盖的记录。
#
# 用于训练模型的各折由 `case_studies/utils/cv_window.py` 按标签分别从 `config/setup.yaml` 及这里写出的标签 parquet 时间线推导，所以哪些行真正写入文件，会决定验证折边界的位置。

# %%
for label_name in LABEL_NAMES:
    keys = ["timestamp", "symbol"]
    record = write_artifact(
        eligible.select([*keys, label_name]).drop_nulls(),
        LABELS_DIR / f"{label_name}.parquet",
        keys=keys,
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    # 显示文字：`{label_name}`.parquet：`{record['n_rows']:,}` 行，摘要 `{record['digest']}`
    print(f"{label_name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 第 7.2 节要求在标签定义完成时留下此记录，每个标签一行。内容由上面实际计算的数值构建，无需手填。

# %%
readers = {PRIMARY_LABEL: "03_financial_features.py, as the label it names directly"}
# 显示文字：标签审计记录
print("\nLabel audit record")
for label_name, horizon in HORIZONS.items():
    frame = dev[label_name]
    # 显示文字：`{label_name}` 起点：t 时点经拆股与股息调整的收盘价；期限：`{horizon}` 个交易日（session`{('s' if horizon > 1 else '')}`），按市场日历计数；终点：固定在 t+h，日收盘价不涉及日内触及顺序；重叠：相邻行共享 `{horizon - 1}` 个交易日（session`{('s' if horizon != 2 else '')}`）；基准分布：均值 `{frame[label_name].mean():+.5f}`，标准差 `{frame[label_name].std():.5f}`；使用方：`{readers.get(label_name, 'the model stages, as a variant')}`。
    print(
        f"\n{label_name}\n  anchor       split- and dividend-adjusted close at t"
        f"\n  horizon      {horizon} trading session{'s' if horizon > 1 else ''}, counted on the"
        " market's calendar and not on the stock's own rows"
        f"\n  resolution   fixed at t+h; daily closes need no intraday tie-break"
        f"\n  overlap      {horizon - 1} session{'s' if horizon != 2 else ''} shared by"
        " consecutive rows"
        f"\n  base rate    mean {frame[label_name].mean():+.5f}, std {frame[label_name].std():.5f}"
        f"\n  consumed by  {readers.get(label_name, 'the model stages, as a variant')}"
    )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **用市场交易日清单计量期限。** 对每只股票向后数五行，只有其间每天都有报价时才等于五个交易日。其间若缺失报价，标签就会用较短期限的名字报告较长的价格变动。先统一编号，再在窗口应结束的确切交易日查到平仓价；若没有报价，就不生成标签。
# 2. **先构造标签，再筛选股票池。** 先作可交易性筛选会让前瞻移位只数幸存行，使窗口悄悄跨过被删除的整个阶段，不再按真实交易日计量。后筛选可得到同一股票池，同时只删整行，不改变保留行实际查看的未来时点。
# 3. **给每个无标签行一个原因，且确认各原因加总能对上。** 窗口越过股票历史终点、股票漏掉某一交易日，以及标签从一只股票越界跨入下一只，都可能不会报错。只数有标签行，会漏过这三类问题；要求总计等于数据框高度的对账能揭示它们。
# 4. **按结果何时可知来限定诊断。** 某行虽在留出期以前观察到，若其收益在留出期内才结束，就属于留出数据；可用边界应从留出期开头按交易日倒推相应期限。
# 5. **前瞻窗口重叠会使行数高估证据量。** 有效样本数给出高估程度。单交易日标签是验证算术的特例：其窗口不共享收益，有效计数应与原始行数完全一致。
# 6. **先确定已知信号的表现，再构建新特征。** 对假设中已指明的基准信号，使用允许标签重叠的标准误评估。之后才有依据判断所谓改进是实质发现，还是单纯多了一个数字。
#
# **已知局限。** 标签采用收盘到收盘，而回测在下次开盘成交，这个差距在此没有量化。窗口只核查两端，因此即使股票在 21 个交易日窗口的中途无法交易，仍可能获得标签。基准也只有一个信号，只涉及价格历史。
#
# **下一步**：[`03_financial_features`](03_financial_features.ipynb) 构建动量、
# 波动率、流动性与价值特征，并筛选与这些标签连接的面板。
