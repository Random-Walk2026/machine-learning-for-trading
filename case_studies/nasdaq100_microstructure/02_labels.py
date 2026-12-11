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
# <a id="nasdaq-100-microstructure-label-engineering"></a>
#
# # NASDAQ-100 市场微观结构：标签工程
#
# 本案例的所有模型都预测这里定义的标签。因此，标签定义有误时，错误在源头不会显现，却会影响后续的每一项指标和每一次回测。本笔记本明确交易执行约定，验证每个带标签的行都有完整的前瞻窗口，且窗口位于交易所规定的同一交易时段内。它还衡量这些行包含多少独立信息，确定特征必须超过的基准，并写出评估和建模阶段所需的标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 用交易执行约定定义日内前瞻收益率，明确在哪根 K 线上开仓、在哪根 K 线上平仓，而非仅用行移位来定义
# - 测量用于计算预测期限的 K 线时间间隔，据此将声明的时长换算为 K 线数，而不预设两者吻合
# - 用断言验证每个带标签的窗口在单个交易时段内都是完整的，而非仅用文字描述
# - 从重叠的衰减和有效行数两个角度，量化逐根 K 线生成标签时窗口重叠的影响
# - 使用计入窗口重叠的标准误，确定特征必须超过的基准
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 对应章节、前置条件与产出文件
#
# 见第 7 章第 7.2 节。本笔记本通过 `load_nasdaq100_bars()` 读取含全国最佳买卖报价（NBBO）的 AlgoSeek NASDAQ-100 分钟 K 线，其数据覆盖范围由 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 确认。它还读取纽约证券交易所交易日历，以及声明股票池、标签集、预测期限和留出集边界的 `config/setup.yaml`。写出的文件为 `labels/fwd_ret_5m.parquet`、`labels/fwd_ret_15m.parquet`、`labels/fwd_ret_60m.parquet` 和 `labels/fwd_dir_15m.parquet`，每个文件都附有一个 `.digest.json` 配套文件。[`05_evaluation`](05_evaluation.ipynb) 将这些文件与特征面板连接。从 `06_linear` 开始，各建模笔记本通过 `utils.modeling.load_modeling_dataset` 加载主标签。`03_financial_features.py` 不读取任何标签文件，它直接从 K 线构建特征，连接操作交由 `05_evaluation` 完成。

# %%
# 中文说明
# NASDAQ-100 市场微观结构：标签工程。
"""NASDAQ-100 Microstructure: Label Engineering."""

import warnings
from datetime import date, datetime, time, timedelta

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from ml4t.engineer.labeling import fixed_time_horizon_labels

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from data import load_nasdaq100_bars
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

warnings.filterwarnings("ignore")

CASE_STUDY_ID = "nasdaq100_microstructure"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 下文读取全部三个参数。`MAX_SYMBOLS` 保留由随机种子确定的股票池子集，两个日期则限定历史数据范围。调整其中任一参数都能缩短运行时间，代价是面板数据变少：G 节的秩相关要求每个决策分钟都有足够多的股票构成横截面，而 D 节的边界曲线需要完整的交易时段。

# %% tags=["parameters"]
MAX_SYMBOLS = 0
START_DATE = "2020-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签所需的一切都在 `config/setup.yaml` 中声明，并在此处绑定。若在单元格中手动输入期限或边界，就会为流程中其他步骤从文件读取的值另建一份副本。只要修改其中一处，两者就会出现偏差。
#
# `resolve_label_horizon` 以时长形式返回每个标签的预测期限，例如 `15min`，而非行数。本笔记本后续也沿用这一形式。方向标签的持平区间由成本模型声明的摩擦成本下限确定：低于该下限的价格变动不足以覆盖买卖价差。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())


def declared_horizon(label: str) -> timedelta:
    # 中文说明
    # 以时长表示 `setup.yaml` 为 *label* 声明的预测期限。
    """The outcome horizon `setup.yaml` declares for *label*, as a duration."""
    spec = resolve_label_horizon(CASE_STUDY_ID, label, setup)
    return timedelta(minutes=int(spec.removesuffix("min")))


# %%
PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"].get("variants", [])]
RETURN_LABELS = [n for n in LABEL_NAMES if n.startswith("fwd_ret")]
DIRECTION_LABEL = next(n for n in LABEL_NAMES if n.startswith("fwd_dir"))
HORIZONS = {name: declared_horizon(name) for name in LABEL_NAMES}
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
FLAT_BAND = setup["costs"]["friction_floor_bps"] / 10_000
CALENDAR = setup["evaluation"]["calendar"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
HOLDOUT_TS = datetime.combine(HOLDOUT_START, time())
UNIVERSE = sorted(setup["universe"]["symbols"])
GROUP_COLS = ["symbol", "session_date"]
PALETTE = dict(zip(RETURN_LABELS, (COLORS["blue"], COLORS["amber"], COLORS["copper"])))

# 显示文字：标签 `{LABEL_NAMES}`，主标签 `{PRIMARY_LABEL}`，持平区间阈值 `{FLAT_BAND:.2%}`
print(f"Labels {LABEL_NAMES}, primary {PRIMARY_LABEL}, flat band {FLAT_BAND:.2%}")
# 显示文字：股票池：`setup.yaml` 声明的 `{len(UNIVERSE)}` 只股票
print(f"Universe: the {len(UNIVERSE)} names `setup.yaml` declares")
# 显示文字：交易时段取自 `{CALENDAR}` 交易日历，留出集始于 `{HOLDOUT_START}`
print(f"Sessions come from the {CALENDAR} calendar; holdout opens {HOLDOUT_START}")
# 显示文字：每个标签都按自身窗口的终点划定边界，而非按最初观测信号的 K 线划定
print("Each label is sealed on its own endpoint, not on the bar it was observed from")

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 本案例的假设是，过去几分钟的订单流包含有关某只 NASDAQ-100 股票未来几分钟成交价的信息，但即使有据此获利的空间，也小到足以被交易成本吞噬。因此，标签必须是日内交易者实际有机会获得的收益率，要以两个可以成交的价格计算，并如实反映从观察到信号到订单成交的延迟。
#
# 决策频率由 `setup.yaml` 给定：一根 K 线收盘时，其收盘价是最后一项可观测信息，到下一根 K 线才开仓。主预测期限取三个期限中的中间值，既足够长，使价格变动有可能超过价差，又足够短，使窗口能落在同一交易时段和微观结构特征所描述的同一市场状态内。短期和长期变体分别以主期限的三分之一和四倍来检验同一问题，即相对于利用信息所需的交易成本，信息衰减得有多快。方向标签变体将主标签离散化，从而可以把同一假设表述为分类任务。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 构建标签前的准备
#
# 价格序列必须满足三个条件，前瞻窗口才有意义。
#
# **价格必须反映市场价位，而非恰好是哪一方主动成交。** 随着买方和卖方入场，成交价在买价与卖价之间交替，因此用两个成交价计算的收益率会包含与信息无关的买卖价反跳（Hasbrouck, 2007）。使用每根 K 线收盘时的 NBBO 中间价可以消除这种反跳。中间价本身并非实际成交价，因为可立即成交的订单会跨越价差，在买价或卖价成交。因此，据此计算的是中间价收益率，跨越价差的成本则在 E 节根据同一报价的半价差另行扣除。
#
# **窗口必须完整落在同一交易时段内，且该时段以交易所安排为准。** 隔夜跳空并非日内变动，因此将 `session_date` 与 `symbol` 共同作为实体键，任何标签都不能跨越其中任一键的边界。这里只使用常规交易时段，盘前和盘后的订单簿深度很浅，其报价反映的是不同的市场。
#
# 单看钟点无法判断交易时段何时结束，因为数据供应商每天都将数据填充到相同的时间网格。下方列出的半日交易虽提前收盘，K 线却仍延伸至通常的收盘时间，沿用的是收盘前的报价。保留这些 K 线会造成两个问题，其中只有第一个显而易见：填充的 K 线也会获得标签。第二个问题在流程后续无论怎样筛选都依然存在：收盘前最后 `horizon` 分钟内的真实 K 线会从收盘后的报价中取得**平仓**价格。任何交易都不可能按该价格平仓，因此也无人能获得这样的收益。时段边界必须取自交易所日历，并在构建任何标签之前应用。
#
# **构建标签前不做资格筛选。** 一旦删除序列中间的行，移位操作就只计算保留下来的行，而非原有的 K 线，窗口也会悄然跨过被删除的部分。D 节正是为了检测这种错误。`setup.yaml` 声明的、交易成本可承受的股票池到回测时才应用。
#
# 微观结构数据共有六十列，这里只读取四列。标签只需买卖双方的报价和键列。在扫描时就选取所需列，可将整个股票池的运行内存控制在约两 GB，而读取全部列需要二十八 GB。

# %%
_exchange = TradingCalendar(CALENDAR).calendar
_schedule = _exchange.schedule(start_date=START_DATE, end_date=END_DATE).apply(
    lambda col: col.dt.tz_convert(_exchange.tz).dt.tz_localize(None)
)
sessions = pl.DataFrame(
    {
        "session_date": [stamp.date() for stamp in _schedule.index],
        "session_open": _schedule["market_open"].to_list(),
        "session_close": _schedule["market_close"].to_list(),
    }
)
_scheduled = sessions["session_close"] - sessions["session_open"]
N_EARLY = int((_scheduled < _scheduled.max()).sum())
_lengths = ", ".join(sorted({str(length) for length in _scheduled}))
# 显示文字：共 `{sessions.height}` 个 `{CALENDAR}` 交易时段，时长为 `{_lengths}`，其中 `{N_EARLY}` 个提前收盘
print(f"{sessions.height} {CALENDAR} sessions of length {_lengths}, {N_EARLY} closing early")

# %%
_clock = pl.col("timestamp").dt.time()
_widest = (sessions["session_open"].dt.time().min(), sessions["session_close"].dt.time().max())
_bid, _ask = pl.col("close_bid_price"), pl.col("close_ask_price")

padded = (
    load_nasdaq100_bars(
        start_date=START_DATE,
        end_date=END_DATE,
        include_microstructure=True,
        max_symbols=MAX_SYMBOLS,
        symbols=UNIVERSE,
        lazy=True,
    )
    .select(["timestamp", "symbol", "close_bid_price", "close_ask_price", "vwap"])
    .filter((_clock >= _widest[0]) & (_clock < _widest[1]))
    .with_columns(
        ((_bid + _ask) / 2).alias("mid_close"),
        ((_ask - _bid) / (_bid + _ask)).alias("half_spread"),
        pl.col("timestamp").dt.date().alias("session_date"),
    )
    .collect()
)
bars = (
    padded.join(sessions, on="session_date", how="inner")
    .filter(pl.col("timestamp").is_between(pl.col("session_open"), pl.col("session_close"), "left"))
    .drop(["session_open", "session_close"])
)
quoted = bars.filter(pl.col("mid_close") > 0).sort([*GROUP_COLS, "timestamp"])

# %%
# 显示文字：最宽的预定交易窗口内有 `{padded.height:,}` 根 K 线，涵盖 `{padded['symbol'].n_unique()}` 只股票
print(
    f"{padded.height:,} bars inside the widest scheduled window, {padded['symbol'].n_unique()} symbols"
)
# 显示文字：在 `{N_EARLY}` 个提前收盘日，剔除了预定收盘时间之后的 `{padded.height - bars.height:,}` 根 K 线
print(f"{padded.height - bars.height:,} dropped past the scheduled close on {N_EARLY} early closes")
# 显示文字：因报价中间价缺失或非正而剔除 `{bars.height - quoted.height:,}` 根 K 线
print(f"{bars.height - quoted.height:,} dropped for a missing or non-positive quote midpoint")
# 显示文字：共 `{quoted.height:,}` 根有报价的 K 线，覆盖 `{quoted['session_date'].n_unique():,}` 个交易时段
print(f"{quoted.height:,} quoted bars over {quoted['session_date'].n_unique():,} sessions")

# %% [markdown]
# 预测期限以分钟声明，却要应用于 K 线数据表，因此两者之间的换算取决于 K 线间隔。只有在一分钟网格上，移位 15 行才对应 15 分钟收益率，而加载器返回原始分区，并不保证其间隔为一分钟。因此要实测间隔，要求每个交易时段内的网格均匀，并要求每个期限都对应整数根 K 线，且至少为两根，以确保开仓和平仓位于不同的 K 线。
#
# 网格均匀这个条件没有听起来那么强，也不能替代前述时段边界：填充后的网格同样完全均匀，因此在提前收盘日，无论是否移除了填充数据，这项断言都会通过。剔除填充数据靠的是交易日程，这里只检查间隔。

# %%
_gap = pl.col("timestamp") - pl.col("timestamp").shift(1).over(GROUP_COLS)
spacing = quoted.select(_gap.drop_nulls().unique().alias("gap"))["gap"].to_list()
assert len(spacing) == 1, f"the intraday grid is not uniform: spacings {sorted(spacing)}"
BAR = spacing[0]
HORIZON_BARS = {name: horizon // BAR for name, horizon in HORIZONS.items()}
# 读取平仓价格的 K 线位置：预测期限，再加上等待开仓已经用去的一根 K 线。
# 为这个偏移量命名，而不在每个需要终点的地方都写 `+ 1`，因为后来的读者若只看标签名称，恰恰容易漏掉这个 `+ 1`。另一个原因是，若只按预测期限设置清除间隔，最后一根训练 K 线仍会落在第一个留出标签的窗口内。
LABEL_HORIZON_END_BARS = {name: bars + 1 for name, bars in HORIZON_BARS.items()}
for name, horizon in HORIZONS.items():
    assert horizon % BAR == timedelta(0), f"{name}: {horizon} is not a whole number of {BAR} bars"
    assert HORIZON_BARS[name] >= 2, (
        f"{name}: a {horizon} horizon is {HORIZON_BARS[name]} bar on a {BAR} grid, so the "
        f"entry bar and the exit bar are the same bar and the label cannot be formed"
    )

# 显示文字：K 线间隔为 `{BAR}`，每个交易时段内间隔均匀。以 K 线数表示的预测期限为 `{HORIZON_BARS}`
print(f"Bar spacing {BAR}, uniform within every session; horizons in bars {HORIZON_BARS}")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构建
#
# 三个预测期限共用同一套交易执行约定，只需定义一次：
#
# $$r^{(H)}_{s,t} = \frac{V_{s,t+B+H}}{V_{s,t+B}} - 1$$
#
# 其中，$V$ 是股票 $s$ 在一根 K 线内的成交量加权成交价，$B$ 是一根 K 线的时长，$H$ 是声明的预测期限。在 $t$ 时刻收盘的 K 线上做出决策，最早可在下一根 K 线上执行。从这次成交到下次成交，持仓时间为 $H$。因此，从开仓到平仓恰好相隔 $H$，一次决策的平仓点也是下一次决策的开仓点。
#
# **现在，两端都采用基于实际成交的价格，这正是本次改动之处。** 本笔记本的早期版本在两端都使用报价中间价，衡量的是市场价格变动了多少，而非一笔交易可以实现多少收益。配套回测则每十五分钟撮合一次，因此标签预测的区间与策略实际持仓的区间完全不重叠。这一问题在审查中没有被发现，是因为两个区间都长十五分钟，而输出内容没有区分它们。
#
# 成交量加权平均价（VWAP）并非单笔订单保证能获得的价格，也并非不含价差。它反映该分钟内实际成交量对应的平均价格，平均而言位于买卖报价之间，也反映买卖哪一方更为主动。由于它并非中间价，价差不再是完全游离于标签之外、尚未计入的额外成本，其中一部分已经体现在这两个价格中。成本分析阶段分别按两种假设显式计入执行成本，一种采用固定基点数，另一种采用当时的报价半价差，并报告两者的差异，而不从中择一。下文 G 节仍将往返交易价差的中位数与标签分布画在一起。按当前约定，图中比较的是实际价格变动与一次往返交易所跨越的价差，而非标签忽略的一项成本。
#
# **某分钟内若无成交，就没有 VWAP，因而既无法成交，也没有标签。** 这种缺口不能填补：在 K 线 $t$ 收盘时，无法知道 $t+B$ 是否会有成交记录。若以中间价替代，或沿用上一笔成交价，就会在标签中引入决策时不可能掌握的信息。因此，只要开仓或平仓任一端没有成交，就剔除对应行。在交易时段内，这使测试数据中原本可用的 K 线减少了 0.0211%，生产数据中减少了 0.2384%。在常规交易时段之外，这一比例还要高一个数量级，而本笔记本已排除了这些时段。
#
# 全部四个标签都在原始数据的**分钟**网格上计算，区别在于预测期限：收益率标签分别取五分钟、十五分钟和六十分钟，方向标签则由十五分钟收益率划分而来。因此，$B$ 是一分钟。只有分钟网格完整时，$H$ 分钟的期限才等同于移位 $H$ 行。这正是上节测量、D 节用断言验证的条件。第 16 章对本案例进行再平衡的频率低于构建标签的频率。第 16 章现在每十五分钟决策一次，在决策后的下一分钟成交，与这里的执行约定相同。两者必须一致，测试用断言验证了这一点，无须在此假定。
#
# 开仓价格取下一根 K 线的 VWAP。根据上文断言验证的均匀网格，按实际经过的时间计算，两者恰好相隔一根 K 线。两种情况下无法开仓，因此也没有标签：交易时段的最后一根 K 线没有后继 K 线，而后继 K 线无成交时，也没有可用于开仓的成交量加权价。平仓点按**时间**确定，无须计算行数：程序库查找恰好位于开仓后 $H$ 的 K 线。若该 K 线缺失，就找不到平仓点，标签也置为空值，避免移位跨过缺口、让名义上较短的窗口实际覆盖更长时间。将开仓价格单独存为一列，程序库就能表达这一约定：它以 $t$ 时刻的价格为分母，因此将价格序列提前一根 K 线对齐，就把“晚一根 K 线开仓”变成了“从这里开始”。

# %%
priced = quoted.with_columns(
    pl.col("vwap").shift(-1).over(GROUP_COLS).alias("entry_vwap")
).drop_nulls("entry_vwap")

# %%
for name in RETURN_LABELS:
    # 使用声明的预测期限，不再减去一根 K 线。旧版本之所以做这项减法，只是因为程序库以 t 时刻的价格为分母，而把开仓点放在下一根 K 线上，已经用去了区间中的一根 K 线。读者若看到 `HORIZONS - BAR` 后在心里取个约数，就会把十四分钟的标签读成十五分钟。
    # 这个错位就是这样几个月都没有被察觉。按当前约定，从开仓成交到平仓成交的时长*就是*预测期限，所以这里直接写该期限。
    held = f"{HORIZONS[name] // timedelta(minutes=1)}m"
    priced = fixed_time_horizon_labels(
        priced,
        horizon=held,
        method="returns",
        price_col="entry_vwap",
        group_col=GROUP_COLS,
        timestamp_col="timestamp",
        tolerance="0s",
    ).rename({f"label_return_{held}": name})

# 显示文字：已在 `{priced.height:,}` 根可开仓成交的 K 线上构建 `{', '.join(RETURN_LABELS)}`
print(f"Constructed {', '.join(RETURN_LABELS)} on {priced.height:,} bars with a fillable entry")

# %% [markdown]
# 方向标签通过在零附近设置一个区间，将主标签的收益率离散化：小于摩擦成本下限的价格变动不足以覆盖买卖价差，因此归为持平。程序库的二元方法以零为分界，只报告价格是否发生变化，无法表达持平区间，因此该区间在本笔记本中单独实现。
#
# 这里使用算术运算，而不使用 `when`/`otherwise` 条件链，因为算术运算会传递空值，而该条件链不会。在 Polars 中，与空值进行比较的结果不为真，所以如果不加防护，每个缺少前瞻窗口的行都会触发 `otherwise`，被归为“下跌”。采用这里的写法，凡是收益率为空值，判断其是否落在区间外的结果也为空值，再乘以收益率的符号仍保留该空值。

# %%
_outside = (pl.col(PRIMARY_LABEL).abs() > FLAT_BAND).cast(pl.Int8)
_direction = (_outside * pl.col(PRIMARY_LABEL).sign()).cast(pl.Int8)
_position = pl.int_range(pl.len()).over(GROUP_COLS)

labels_df = (
    quoted.join(
        priced.select(["symbol", "timestamp", *RETURN_LABELS]),
        on=["symbol", "timestamp"],
        how="left",
    )
    .with_columns(_direction.alias(DIRECTION_LABEL))
    .with_columns(
        (pl.len().over(GROUP_COLS) - 1 - _position).alias("from_end"),
        _position.alias("bar_in_session"),
        # 使用 t+H+1，而非 t+H：标签还会读取其名义期限未指明的一条报价，根据此列设置的每个间隔都必须涵盖这条报价。
        pl.col("timestamp")
        .shift(-LABEL_HORIZON_END_BARS[PRIMARY_LABEL])
        .over(GROUP_COLS)
        .alias("_label_end"),
    )
)

# %%
MARKET_DATA_DIGEST = value_digest(quoted, ["symbol", "timestamp", "mid_close"])
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 移位操作总会返回某种结果，问题在于返回的量是否与标签声称衡量的量一致。即便下列条件不成立，也不会自动报错，得到的数值仍可能貌似合理，因此每一项都要用断言验证。
#
# 第二项检查体现了当前构建方法与旧的按行移位方法的区别。每个带标签的窗口按实际经过的时间计算，都必须恰好覆盖声明的预测期限，仅仅 K 线数碰巧吻合还不够。这样，只要某处的实际网格比表面看来更稀疏，或存在更多缺口，程序就会在这里报错，而不会把较长期限的收益率当作较短期限的收益率输出。
#
# 第三项检查用于发现短期标签被长期标签的空值掩盖的情况。在每个交易时段的尾部，缺少某一标签的 K 线数等于该标签自身的期限所对应的 K 线数**加一**。额外的一根用于开仓，因为时段的最后一根 K 线之后已没有下一根可供成交。除此之外，每个缺失的标签都必须能说明原因。按先前基于中间价的方法，不存在其他缺失原因，因为每根 K 线都有中间价，核对确切数量就足够了。VWAP 则不一定存在。交易时段内的任何一分钟只要没有成交，就没有成交量加权价，原本应在该分钟开仓的 K 线和应在该分钟平仓的 K 线都会失去标签。
#
# 因此，检查的是尾部以外的每个无标签行是否至少有一端价格为空，而非要求这些行一概不存在。这一条件更严格：若某个标签受到另一个标签的空值制约，只要总数碰巧吻合，单纯核对数量也能通过。这里的检查则逐行核实缺失原因，不会放过这种错误。

# %%
for name, h_bars in ((n, HORIZON_BARS[n]) for n in RETURN_LABELS):
    span = pl.col("timestamp").shift(-h_bars).over(GROUP_COLS) - pl.col("timestamp")
    checked = labels_df.with_columns(span.alias("_span"))
    tail = checked.filter(pl.col("from_end") <= h_bars)
    labelled = checked.drop_nulls(name)
    # 1. 前瞻窗口不完整时，标签始终为空值。
    assert tail[name].null_count() == tail.height, name
    # 2. 按实际经过的时间计算，每个带标签的窗口都恰好覆盖声明的预测期限。
    assert labelled.filter(pl.col("_span") != HORIZONS[name]).height == 0, name
    # 3. 在该尾部区间以外，只有开仓或平仓至少一端没有成交时，该行才没有标签。任何标签都不会跨越交易时段边界，也不会受其他标签的空值制约。
    exit_vwap = pl.col("vwap").shift(-LABEL_HORIZON_END_BARS[name]).over(GROUP_COLS)
    unexplained = (
        checked.with_columns(pl.col("vwap").shift(-1).over(GROUP_COLS).alias("_entry"))
        .with_columns(exit_vwap.alias("_exit"))
        .filter(
            pl.col("from_end").gt(h_bars)
            & pl.col(name).is_null()
            & pl.col("_entry").is_not_null()
            & pl.col("_exit").is_not_null()
        )
    )
    assert unexplained.height == 0, (
        f"{name}: {unexplained.height:,} rows carry no label with both legs quoted"
    )
    untraded = checked.filter(pl.col("from_end").gt(h_bars) & pl.col(name).is_null()).height
    # 显示文字：`{name}`：`{labelled.height:,}` 行有标签，每个窗口的时长均恰好为 `{HORIZONS[name]}`。因开仓或平仓一端没有成交，剔除了交易时段内的 `{untraded:,}` 根 K 线
    print(
        f"{name}: {labelled.height:,} labelled, every window exactly {HORIZONS[name]}; "
        f"{untraded:,} in-session bars dropped for an untraded leg"
    )

# %%
# 4. 收益率为空值时，不生成离散标签。
_unlabelled = labels_df.filter(pl.col(PRIMARY_LABEL).is_null())[DIRECTION_LABEL]
assert _unlabelled.null_count() == _unlabelled.len()
# 显示文字：`{DIRECTION_LABEL}`：在 `{PRIMARY_LABEL}` 为空值的全部 `{_unlabelled.len():,}` 根 K 线上也为空值
print(f"{DIRECTION_LABEL}: null on all {_unlabelled.len():,} bars where {PRIMARY_LABEL} is null")

# %% [markdown]
# 下图的位置零是每个交易时段的最后一根 K 线。每个标签的非空率必须恰好在最后 `horizon` 个位置降为零，在该区间之外保持平稳，三条曲线应在三个不同的位置呈阶梯式下降。这种画法能发现两类错误，而单看有效行总数，两者都看不出来：一是为尾部编造数值，而没有置为空值；二是短期标签沿用了长期标签的空值位置，使 5 分钟曲线与 15 分钟曲线完全重合。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZON_BARS.values()) + 2)
    .group_by("from_end")
    .agg([pl.col(name).is_not_null().mean().alias(name) for name in RETURN_LABELS])
    .sort("from_end")
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in PALETTE.items():
    ax.plot(profile["from_end"], profile[name], ds="steps-mid", lw=1.8, c=colour, label=name)
    ax.axvline(HORIZON_BARS[name] + 0.5, color=colour, linestyle=":", lw=1)
# 显示文字：距交易时段结束的 K 线数
ax.set_xlabel("Bars from the end of the session")
# 显示文字：带标签的 K 线占比
ax.set_ylabel("Share of bars carrying a label")
sub = "Dotted lines mark each horizon; curves lying on top of each other mean one masked another"
# 显示文字：每个预测期限只将其对应的时段尾部标签置为空值
# 显示文字：点线标示各预测期限，曲线重合表示一个标签掩盖了另一个标签
add_message_title(ax, "Each horizon nulls its own tail of the session and no other", sub)
ax.legend(loc="center right", frameon=False)
# 显示文字：标签非空率随 K 线距各交易时段末尾的位置而变化。
show_with_alt(fig, "Non-null label rate by bar position from the end of each trading session.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准比例
#
# 标签的数值有多大？在面板的不同股票和不同时期，它的含义是否一致？从这里到 G 节的所有计算都只使用开发窗口，按标签的**终点**而非观测信号的 K 线划定边界：即使决策在留出集开始之前不久做出，其结果仍可能要到留出集内才能确定，因此仅按观测时间筛选，看似隔离了留出集，实际并没有。标签文件保留所有行，因为这一边界限定的是本笔记本分析哪些数据，而非写出哪些数据。
#
# 每个标签都按自身终点划定边界，因为它们的结果并非同时确定。从同一根 K 线开始，15 分钟窗口结束后，60 分钟窗口还要再持续四分之三个小时。如果对三个期限使用同一个决策时间边界，最长期限的标签就会伸入留出集最深。将股票和交易时段合并为一个 `entity` 键，因为任何标签都不能跨越这一实体的边界，F 节也在这一实体内部统计重叠。


# %%
_entity = (pl.col("symbol") + "|" + pl.col("session_date").cast(pl.Utf8)).alias("entity")
dev = {
    name: labels_df.with_columns(
        pl.col("timestamp")
        .shift(-LABEL_HORIZON_END_BARS[name])
        .over(GROUP_COLS)
        .alias("_label_end"),
        _entity,
    )
    .filter(pl.col("_label_end") < HOLDOUT_TS)
    .drop_nulls(name)
    .select(["timestamp", "symbol", "half_spread", "entity", "bar_in_session", name])
    for name in LABEL_NAMES
}
for name in LABEL_NAMES:
    # 显示文字：`{name}`：开发窗口共有 `{dev[name].height:,}` 行，截至 `{dev[name]['timestamp'].max()}`
    print(f"{name}: {dev[name].height:,} development rows through {dev[name]['timestamp'].max()}")

# %% [markdown]
# 三个期限的数据画在同一坐标系中，使用相同的分箱，计数轴采用对数刻度。这里关注的是分布形状，而不只是宽度：期限越长，累积的方差就越大。如果三者是对同一过程在不同时长下的观测，分布主体的宽度应与期限的平方根成正比，而各期限的分布都应保持厚尾。横轴范围对称，且比任一标签的取值范围都窄。超出范围的行不在图中绘出，其数量在下方列出。

# %%
bins = np.linspace(-0.02, 0.02, 161)
primary_std = dev[PRIMARY_LABEL][PRIMARY_LABEL].std()
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in PALETTE.items():
    series = dev[name][name]
    tag = f"{name}, std {series.std():.5f}"
    ax.hist(series.to_numpy(), bins=bins, histtype="step", lw=1.8, color=colour, label=tag)
ax.set_yscale("log")
# 显示文字：从开仓 K 线起算的中间价前瞻收益率
ax.set_xlabel("Forward midprice return from the entry bar")
# 显示文字：每个分箱的 K 线数（对数刻度）
ax.set_ylabel("Bars per bin, log scale")
sub = "Identical bins on the development window; rows beyond the axis are counted below"
# 显示文字：期限越长，标签分布越宽，但尾部始终与正态分布相去甚远
# 显示文字：开发窗口内使用相同的分箱，超出横轴范围的行数在下方列出
add_message_title(ax, "Each horizon widens the label while its tails stay far from normal", sub)
ax.legend(loc="lower center", frameon=False)
# 显示文字：三个标签采用相同分箱绘制的直方图，计数轴为对数刻度。
show_with_alt(fig, "Histograms of the three labels on identical bins, log count axis.")

# %%
for name in RETURN_LABELS:
    series = dev[name][name]
    out = series.filter((series < bins[0]) | (series > bins[-1])).len()
    root_h = np.sqrt(HORIZONS[name] / PRIMARY_HORIZON)
    # 显示文字：`{name}`：标准差 `{series.std():.6f}`，峰度 `{series.kurtosis():.1f}`，标准差为主标签的 `{series.std() / primary_std:.2f}`x，按期限平方根缩放的预期倍数为 `{root_h:.2f}`，有 `{out:,}` 行超出横轴范围
    print(
        f"{name}: std {series.std():.6f}, kurtosis {series.kurtosis():.1f}, "
        f"{series.std() / primary_std:.2f}x the primary label against {root_h:.2f} under "
        f"square-root-of-horizon scaling, {out:,} beyond the axis"
    )

# %% [markdown]
# 标签衡量一笔交易扣除成本前的收益率，而价差占交易成本的大部分。两者单位相同，应当放在同一坐标轴上比较。曲线表示各期限内价格绝对变动幅度的分布，竖线表示在同一批 K 线上完成一次**往返交易**所跨越的价差。由于开仓和平仓各一次，该价差为半价差的两倍。
#
# 这一比较说明了为什么值得开展本案例研究，却还不能给出结论。价格变动大于价差，是该期限具备可交易性的必要条件，却远非充分条件：策略赚取的收益取决于价格变动幅度乘以判断对方向的频率，而 G 节衡量的正是这里可供利用的空间有多小。

# %%
round_trip = 2 * dev[PRIMARY_LABEL]["half_spread"].median() * 10_000
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in PALETTE.items():
    moves = (dev[name][name].abs() * 10_000).sort().to_numpy()
    ax.plot(moves, np.arange(1, len(moves) + 1) / len(moves), lw=1.8, color=colour, label=name)
# 显示文字：往返交易价差中位数
ax.axvline(round_trip, color=COLORS["neutral"], ls="--", lw=1.2, label="median round trip")
ax.set_xscale("log")
ax.set_xlim(0.1, 1000)  # 低于十分之一个基点的变动反映的是陈旧报价，而非实际价格变动
# 显示文字：前瞻价格变动的绝对幅度（基点，对数刻度）
ax.set_xlabel("Absolute forward move, basis points, log scale")
# 显示文字：变动幅度不超过横轴值的 K 线占比
ax.set_ylabel("Share of bars at or below")
sub = "Absolute label against twice the median half-spread, development window"
# 显示文字：期限越长，价格变动幅度越大，而各期限的价差成本相同
# 显示文字：开发窗口内标签绝对值与半价差中位数的两倍对比
add_message_title(ax, "The spread costs the same at every horizon while the move grows", sub)
ax.legend(loc="upper left", frameon=False)
# 显示文字：各期限价格绝对变动幅度的经验累积分布函数与往返交易价差中位数的对比。
show_with_alt(fig, "Empirical CDF of absolute moves per horizon against the median round trip.")

# %%
for name in RETURN_LABELS:
    frame, moved = dev[name], dev[name][name].abs()
    clears = (moved > 2 * frame["half_spread"]).mean()
    # 显示文字：`{name}`：价格绝对变动幅度的中位数为 `{moved.median() * 10000:.2f}`bps，往返交易价差为 `{2 * frame['half_spread'].median() * 10000:.2f}`bps，`{clears:.1%}` 的 K 线变动幅度超过各自的往返交易价差
    print(
        f"{name}: median absolute move {moved.median() * 10_000:.2f}bps against a "
        f"{2 * frame['half_spread'].median() * 10_000:.2f}bps round trip, {clears:.1%} clears it"
    )

# %% [markdown]
# 第 7.2 节要求跟踪基准比例随时间的变化。方向标签可以回答这个问题：它按固定的持平区间划分为三类，各类占比可以随时间变化。只有当这些占比变化不大时，在一种市场状态下训练、在另一种市场状态下评分的分类器，其表现才具有可比性。其中值得关注的是持平类，其占比反映交易时段内有多少时间的价格变动不值得为之支付交易成本。

# %%
monthly = (
    dev[DIRECTION_LABEL]
    .with_columns(pl.col("timestamp").dt.truncate("1mo").alias("month"))
    .group_by("month")
    .agg([(pl.col(DIRECTION_LABEL) == k).mean().alias(str(k)) for k in (-1, 0, 1)])
    .sort("month")
)

# %%
classes = {"0": "flat", "1": "up", "-1": "down"}
shades = (COLORS["neutral"], COLORS["blue"], COLORS["copper"])
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
for (key, tag), colour in zip(classes.items(), shades):
    ax.plot(monthly["month"], monthly[key], lw=1.8, color=colour, label=tag)
ax.set_ylim(0, 1)
ax.set_xticks(monthly["month"].to_list()[::4])
# 显示文字：月份
ax.set_xlabel("Month")
# 显示文字：占带标签 K 线的比例
ax.set_ylabel("Share of labelled bars")
sub = f"Class shares of {DIRECTION_LABEL} by month, development window"
# 显示文字：上涨与下跌的占比保持均衡，持平的占比则随时间波动
# 显示文字：开发窗口内 `{DIRECTION_LABEL}` 各类别的月度占比
add_message_title(ax, "Up and down stay balanced; the flat share does not hold still", sub)
ax.legend(loc="upper right", frameon=False)
# 显示文字：开发窗口内三分类方向标签各类别的月度占比。
show_with_alt(
    fig, "Monthly class shares of the ternary direction label across the development window."
)

for key, tag in classes.items():
    lo, hi = monthly[key].min(), monthly[key].max()
    share = (dev[DIRECTION_LABEL][DIRECTION_LABEL] == int(key)).mean()
    # 显示文字：`{tag}`：占带标签 K 线的 `{share:.3f}`，各月占比介于 `{lo:.3f}` 与 `{hi:.3f}` 之间
    print(f"{tag}: {share:.3f} of labelled bars, ranging {lo:.3f} to {hi:.3f} across months")

# %% [markdown] tags=["results"]
# 在开发窗口内，主标签的标准差为 0.004139，5 分钟和 60 分钟标签的标准差分别为 0.002315 和 0.007887，相当于主标签标准差的 0.56x 和 1.91x。按期限平方根法则推算，这两个倍数应为 0.58x 和 2.00x，因此短期限的结果符合法则预测，长期限的结果则略低于预测。三者的分布都远非正态：峰度从 60 分钟的 85.4 升至 5 分钟的 1135.3，期限越短，方差就越集中在少数罕见的 K 线上。
#
# 与成本相比，5 分钟、15 分钟和 60 分钟的绝对变动幅度中位数分别为 8.77bps、16.39bps 和 32.84bps，而在各自对应的 K 线上，往返交易成本中位数分别为 4.94、4.99 和 5.22bps。期限每延长一档，变动幅度就大致翻倍，价差却几乎不变。变动幅度超过往返成本的 K 线占比从 65.5% 升至 79.5%，再升至 89.0%。以 5bps 的交易摩擦下限划分类别，方向标签中上涨、下跌和持平的占比分别为 0.415、0.405 和 0.180。各月的上涨和下跌占比分别保持在 0.372-0.471 和 0.360-0.468，持平占比则从 0.061 到 0.268 不等。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 窗口重叠与有效样本量
#
# 在每根 K 线上对跨多根 K 线的标签取样，会使相邻行的前瞻窗口大部分重叠，因此行数会夸大证据量。可以用两种不同的度量来衡量这种影响：重叠衰减得有多快，以及计入重叠后这些行相当于多少个有效观测。两者都按 K 线在交易时段内的位置计算，这正是此前把期限换算为 K 线根数时采用的时间网格。两者也都把同一标的的一个交易时段视为一个实体，因为隔夜缺口两侧的窗口不可能在时间上重叠。
#
# 标签用到的是收益率区间，区间数恰好等于以 K 线根数表示的期限：在决策后的下一根 K 线上建仓，再过 H 根 K 线平仓，两次成交价之间恰好经历 H 次价格变动。相邻两行只有一个区间不共享，因此重叠程度沿直线下降，滞后每增加一期，共享区间就减少一个。相隔 `lag` 根 K 线的两行共享 `H - lag` 个区间，因此仍有共享区间的最后一个滞后阶数是 `H - 1`，首次没有共享区间的滞后阶数是 `H`。图中的点线就位于这些位置。
# 最长期限标签的自相关降到零后还会继续降至负值。这源于交易时段本身：一小时窗口占一个交易日的五分之一，所以每个时段只有少数几个独立窗口。用这么少的观测减去该时段自身的均值，会使余下的偏差在较长滞后下呈负相关。

# %%
max_lag = max(HORIZON_BARS[name] for name in RETURN_LABELS) + 4
acf = {
    name: panel_autocorrelation(
        dev[name], name, max_lag=max_lag, bar_col="bar_in_session", entity_col="entity"
    )
    for name in RETURN_LABELS
}

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, max_lag + 1)
for name, colour in PALETTE.items():
    ax.plot(lags, acf[name], lw=1.8, color=colour, label=name)
    ax.axvline(HORIZON_BARS[name], color=colour, linestyle=":", lw=1.2)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
# 显示文字：滞后阶数（K 线根数）
ax.set_xlabel("Lag in bars")
# 显示文字：面板自相关系数
ax.set_ylabel("Panel autocorrelation")
sub = "Dotted lines mark the first lag sharing no interval; pooled across symbol-sessions"
# 显示文字：各期限的窗口重叠程度均随滞后阶数线性衰减
# 显示文字：点线标出首次没有共享区间的滞后阶数；结果汇总了各标的在各交易时段内的观测
add_message_title(ax, "Overlap decays linearly with lag at every horizon", sub)
ax.legend(loc="upper right", frameon=False)
# 显示文字：各前瞻收益率标签的面板自相关系数随滞后阶数（K 线根数）的变化。
show_with_alt(fig, "Panel autocorrelation of each forward-return label against lag in bars.")

# %%
for name in RETURN_LABELS:
    spans = HORIZON_BARS[name]
    n_rows, n_eff = effective_sample_size(
        dev[name], horizon=spans, bar_col="bar_in_session", entity_col="entity"
    )
    # 显示文字：`{name}`：N=`{n_rows:,}`，N_eff=`{n_eff:,.0f}`，比率为 `{n_eff / n_rows:.4f}`，`{spans}` 个区间完全重叠时的参考比率为 `{1 / spans:.4f}`；滞后一期时自相关系数为 `{acf[name][0]:.3f}`，滞后 `{spans - 1}` 期时仍共享一个区间，系数为 `{acf[name][spans - 2]:.3f}`，滞后 `{spans}` 期时已无共享区间，系数为 `{acf[name][spans - 1]:.3f}`
    print(
        f"{name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / spans:.4f} for {spans} intervals overlapping fully; autocorrelation "
        f"{acf[name][0]:.3f} at lag one, {acf[name][spans - 2]:.3f} at lag {spans - 1} "
        f"where one interval is still shared, and {acf[name][spans - 1]:.3f} at lag {spans} "
        f"where none is"
    )

# %% [markdown] tags=["results"]
# 主标签在开发窗口内的 14,474,850 行数据相当于 1,069,852 个有效观测，比率为 0.0739，十四个区间完全重叠时的参考值为 0.0714。5 分钟标签的 14,861,830 行相当于 3,744,481 个有效观测，比率为 0.2520，参考值为 0.2500；60 分钟标签的 12,733,440 行相当于 253,863 个有效观测，比率为 0.0199，参考值为 0.0169。各期限的比率都高于参考值，因为交易时段结束会提前截断重叠。最长期限标签的比率高出参考值最多，因为相对于其窗口长度，它最容易遇到收盘。约一千四百万行只相当于约一百万个有效观测：用行数衡量证据量，夸大的倍数大致等于每个标签跨越的区间数。
#
# 主标签的自相关系数从滞后一期的 0.923 降至滞后十三期的 0.032，此时还剩最后一个共享区间；到滞后十四期，首次没有共享区间，系数降至 -0.040。短期限标签的自相关系数从 0.748 降至滞后三期的 0.233，再降至滞后四期的 -0.020。60 分钟标签的系数从 0.977 降至滞后五十八期的 -0.198，再降至滞后五十九期的 -0.218。它在滞后五十期附近就已穿过零点，早于其窗口边界。每个交易时段只容得下少数几个一小时窗口，用这几个观测自身的均值做中心化，会使余下的偏差呈负相关。每个交叉验证折所需的剔除间隔由前瞻窗口本身决定，不能用上述任何计数来设定。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基线门槛
#
# 在已按标签终点与留出集隔离的开发窗口内，只用一个未经特征工程处理的信号衡量其对主标签的预测能力：取与标签前瞻期限等长的过去一段时间的收益率。如果过去十五分钟的订单流含有关于未来十五分钟的信息，最简单的表现就是价格走势延续或反转。第 8 章的特征只有超过这个信号的预测水平，才值得采用。
#
# 在每个决策分钟，对当时有价格的标的计算信号与标签的横截面秩相关系数，再对各分钟取平均，即得这里的信息系数。这也是排序模型的评分指标。横截面所需的最少标的数取各分钟标的数中位数的一半，不设固定数量，因此换用不同规模的标的池时，这一要求仍有相同的含义。
#
# 这里采用异方差与自相关一致（HAC）标准误：它根据相邻观测的信息重复程度扩大误差棒，而不假设各次取样相互独立。这一点很重要，因为主标签跨越十四个一分钟收益率区间，相邻决策分钟共享其中十三个。两次观测的结果几乎相同，未经调整的统计量却会把每一分钟都算作新证据。输出中列出了未经调整的统计量，以便与调整后的数值比较；两者之差就是误差的大小。

# %%
_h = HORIZON_BARS[PRIMARY_LABEL]
_trailing = pl.col("mid_close") / pl.col("mid_close").shift(_h).over(GROUP_COLS) - 1
baseline = (
    labels_df.with_columns(
        _trailing.alias("trailing_return"),
        pl.col("timestamp").shift(-_h).over(GROUP_COLS).alias("_label_end"),
    )
    .filter(pl.col("_label_end") < HOLDOUT_TS)
    .drop_nulls([PRIMARY_LABEL, "trailing_return"])
)
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="trailing_return",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 打乱时间顺序后，HAC 自协方差就失去了意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=_h)

# %%
# 显示文字：基线：用过去 `{PRIMARY_HORIZON}` 的收益率预测 `{PRIMARY_LABEL}`
print(f"Baseline: trailing {PRIMARY_HORIZON} return against {PRIMARY_LABEL}")
# 显示文字：`{baseline.height:,}` 行，每个横截面至少包含 `{min_obs}` 个标的
print(f"  {baseline.height:,} rows, minimum cross-section {min_obs} symbols")
# 显示文字：参与评分的决策分钟数 `{stats['n_periods']:,}`，平均 IC `{stats['mean_ic']:.5f}`，HAC t 统计量 `{stats['t_stat']:.2f}`（采用 `{stats['effective_lags']}` 阶 Bartlett 滞后），未经调整的 t 统计量 `{stats['naive_t_stat']:.2f}`，p 值 `{stats['p_value']:.3g}`
print(
    f"  decision minutes scored {stats['n_periods']:,}, mean IC {stats['mean_ic']:.5f}, "
    f"HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 在 13,894,380 行数据中，共有 135,360 个决策分钟参与评分，每个横截面至少包含 51 个标的。过去 15 分钟收益率与主标签的平均信息系数为 -0.00781。系数为负，表明在这个标的池中，价格近期的涨跌往往会部分反转，而非延续。
#
# Newey-West 规则选取了 19 阶 Bartlett 滞后，得到的 t 统计量为 -5.91，未经调整时为 -16.47。计入重叠后，表面上的证据强度降低了近三分之二，但调整后的统计量仍远离零，p 值为 3.5e-09。这就是基线门槛：如果某个特征的横截面排序能力不超过过去一刻钟的价格变动，它就没有提供额外信息。这一门槛衡量的是排序能力，不代表利润。与 E 节估算的往返交易成本相比，这样大小的系数很小；本案例后续要探讨的正是这两者之间的矛盾。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 输出文件与审计记录
#
# 写入每个标签文件时，还会在旁边写入一份配套摘要文件，记录所写数值的内容摘要、行数、键列、写入文件的笔记本，以及构建标签所用价格数据的摘要。最后一个字段将标签与相应的数据版本关联起来：缺少它，就无法区分一次重跑用的是重新下载的更新数据，还是本次使用的数据。
#
# 写入每个文件时，只剔除该标签自身为空的行，因此三个期限对应的行数各不相同。`case_studies/utils/cv_window.py` 根据 `config/setup.yaml` 和这里写出的标签 parquet 文件的时间轴，为每个标签分别划分模型训练所用的交叉验证折。因此，哪些行写入这些文件，就决定了各折的边界落在哪里。

# %%
readers = {PRIMARY_LABEL: "05_evaluation.py, and every modelling notebook from 06_linear on"}
for name in LABEL_NAMES:
    record = write_artifact(
        labels_df.select(["timestamp", "symbol", name]).drop_nulls(),
        LABELS_DIR / f"{name}.parquet",
        keys=["timestamp", "symbol"],
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    # 显示文字：`{name}`.parquet：`{record['n_rows']:,}` 行，摘要 `{record['digest']}`
    print(f"{name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 第 7.2 节要求在完成标签定义时给出这份记录，每个标签一行，直接由上面算出的数值生成，无需手工填写。

# %%
# 显示文字：标签审计记录
print("\nLabel audit record")
for name in LABEL_NAMES:
    horizon, h_bars = HORIZONS[name], HORIZON_BARS[name]
    series = dev[name][name]
    scale = (
        f"mean {series.mean():+.6f}, std {series.std():.6f}"
        if name in RETURN_LABELS
        else ", ".join(f"{k}: {(series == k).mean():.3f}" for k in (-1, 0, 1))
    )
    # 显示文字：`{name}`
    #   锚点         决策 K 线之后第一根 K 线的报价中点
    #   期限         `{horizon}`，在此网格上相当于 `{h_bars}` 根 K 线
    #   取值规则     固定在 t+`{horizon}`；同一根 K 线内有多个报价时，取收盘 NBBO 报价
    #   重叠         与下一行共享 `{h_bars - 2}` 个收益率区间，共 `{h_bars - 1}` 个
    #   基准发生率   `{scale}`
    #   使用方       `{readers.get(name, '05_evaluation.py, as a declared variant')}`
    print(
        f"\n{name}\n  anchor       quote midpoint one bar after the decision bar"
        f"\n  horizon      {horizon}, which is {h_bars} bars on this grid"
        f"\n  resolution   fixed at t+{horizon}; the closing NBBO quote breaks the within-bar tie"
        f"\n  overlap      {h_bars - 2} of its {h_bars - 1} return intervals, with the next row"
        f"\n  base rate    {scale}"
        f"\n  consumed by  {readers.get(name, '05_evaluation.py, as a declared variant')}"
    )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **按交易执行约定定义标签，再按时间确定平仓点。** 明确建仓和平仓的两个时点，即在决策后的下一根 K 线上建仓、持有至期限结束时平仓，就确定了标签数值的含义。按时间戳查找平仓点，而非按行数推移，才能在缺少 K 线时保留这一含义。
# 2. **将声明的期限换算为 K 线根数之前，先测量 K 线网格。** 只有在一分钟网格上，平移 15 行才对应 15 分钟收益率。返回原始数据分区的加载器并不保证这一点。先测量 K 线间隔，再要求期限恰好对应整数根 K 线，换算就有了实测依据。
# 3. **以交易所公布的时间确定何时收盘，不能从数据中推断。** 如果供应商把每个交易日都填充到同一网格，提前收盘后就还会有 K 线。这些 K 线的间隔同样均匀，因此检查网格也发现不了。受影响的还有收盘前最后 `horizon` 根真实 K 线，它们会从填充的 K 线中取平仓价。构建前瞻窗口之前，应按公布的交易日程划定时段边界。
# 4. **写入每个标签时，按它自身的空值剔除行。** 如果保存其他标签前先按主标签剔除行，就会在收盘处悄然截掉较短期限的有效标签。由于文件依然很大，行数看起来仍然合理。
# 5. **以标签终点划定诊断范围。** 如果在留出集开始前做出决策，但结果要到留出集内才能确定，该行就属于留出集。因此，要在交易时段内从留出集边界向前回推一个标签期限，才能得到可用数据的边界。
# 6. **前瞻窗口重叠时，行数会夸大证据量。** 有效样本量能说明夸大的程度，HAC 标准误则能防止重叠抬高 t 统计量。本例中，未经调整的 t 统计量绝对值被放大到近三倍。
#
# **已知局限。** 报价中点并非成交价：可立即成交的订单会跨越买卖价差。E 节图中所示的往返成本取自报价价差，并非实测执行成本。它未计入佣金、市场冲击或排队位置，因此只是交易成本的下限。该估算将决策 K 线上的半价差乘以二，得到一个完整价差，而没有将建仓和平仓时实际跨越的两个半价差相加。因此，它按决策时刻而非两次成交时刻估算往返成本。标的池采用 `setup.yaml` 声明的名单，底层历史档案按各时点的实际成分记录数据：每只股票只在其属于指数成分股的交易时段才有 K 线。因此，AAL 和 WLTW 的数据在 2020 年 5 月被调出指数时终止，样本末期的横截面比初期更窄。所声明的名单确定了整个样本期内有哪些标的曾是成分股，并不保证它们在每个时段都出现。所有标的和市场状态都采用同一个固定的持平区间，而它所代表的价差既因标的而异，也随市场状态变化。基线只考察一个期限上的一个信号。
#
# **下一步**：`03_financial_features.py` 使用同一批 K 线构建订单流、流动性和波动率特征；`05_evaluation.py` 将这些特征与标签关联，并用这些标签评估每个特征。
