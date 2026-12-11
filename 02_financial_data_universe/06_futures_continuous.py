# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="constructing-continuous-futures-contracts"></a>
#
# # 构建连续期货合约
#
# **Docker 镜像**：`ml4t`
#
# **目的**：逐步演示如何用各个有到期日的合约构建连续期货价格序列：识别换月，比较不同的价格处理方法（保留原价、巴拿马法 / 加法回溯调整、比率法 / 乘法回溯调整），并用数据供应商构建的连续序列验证结果。
#
# **学习目标**：
#
# - 根据成交量识别近月合约，据此确定换月日期（施加禁止回切约束，避免误切换）。
# - 应用巴拿马法（加法）回溯调整，使跨换月的美元盈亏保持不变。
# - 应用比率法（乘法）回溯调整，使跨换月的百分比收益率保持不变。
# - 将构建的连续价格与 Databento 预先构建的连续序列交叉核对，并量化差异。
#
# **对应书中章节**：§2.2“各类资产的市场数据概况”中的期货部分。本节对各种方法的比较，为该节的一项工程决策提供了依据：同时存储各合约的原始历史数据和一种或多种连续序列。
#
# **前提条件**：`PYTHONPATH` 中包含 `data` 包；ES 单合约数据的 Parquet 文件位于 `ML4T_DATA_PATH/futures/market/individual/ES/data.parquet`，合约定义的 Parquet 文件位于 `ML4T_DATA_PATH/futures/market/contract_definitions.parquet`。两者均由 `data/futures/market/databento_individual.py` 生成，生成合约定义时需使用 `--definitions`。

# %%
# 中文说明
# 构建连续期货合约。
"""Continuous Futures Construction."""

import re
from datetime import UTC, datetime, timedelta

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_cme_futures
from utils import ML4T_DATA_PATH
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="two-declared-parameters"></a>
#
# ### 声明两个参数
#
# `MIN_OUTRIGHT_PRICE` 用于区分单腿合约和跨期价差合约。CME 同时挂牌这两类合约，跨期价差合约按不同月份之间的价差交易，单腿合约则按指数点位交易。因此，设置价格下限即可区分两者，无需单独的合约类型字段。指数点位较高时调高下限，点位较低时则调低。
#
# `CALENDAR_ROLL_SESSIONS_BEFORE` 指定日历法在合约最后交易日之前多久切换到下一份合约，按**交易时段**而非日历日计数。对股指期货来说，提前五个交易时段属于常用范围中较为保守的一端。这里的单位很重要：ES 总是在周五到期，往前数五个日历日是此前的周日，切换就会推迟到周一。
#
# 在这里统一声明这两个参数，既方便 Papermill 在 CI 中覆盖它们，也避免后续代码重复指定相同的默认值。

# %% tags=["parameters"]
MIN_OUTRIGHT_PRICE = 500.0
CALENDAR_ROLL_SESSIONS_BEFORE = 5

# %% [markdown]
# <a id="1-understanding-the-data"></a>
#
# ## 1. 了解数据
#
# <a id="loading-the-individual-contracts"></a>
#
# ### 加载各个合约

# %%
es_individual = load_cme_futures(products=["ES"], frequency="hourly", continuous=False)

# 显示文字：单合约数据：`{es_individual.shape}`
print(f"Individual contracts: {es_individual.shape}")
# 显示文字：不同合约数（按 instrument_id 区分）：`{es_individual['instrument_id'].n_unique()}`
print(f"Unique contracts (by instrument_id): {es_individual['instrument_id'].n_unique()}")
# 显示文字：日期范围：`{es_individual['timestamp'].min()}` 至 `{es_individual['timestamp'].max()}`
print(f"Date range: {es_individual['timestamp'].min()} to {es_individual['timestamp'].max()}")
# 显示文字：样例：
print("Sample:")
es_individual.head()

# %% [markdown]
# <a id="the-bar-length-is-in-the-data-not-in-the-argument-name"></a>
#
# ### 从数据本身确定 K 线周期，不能只看参数名
#
# `frequency="hourly"` 选择的是按合约采集的原始数据，而非 `05_futures_session_aggregation` 写出的、按交易时段聚合的日线文件。这个参数不保证得到小时线，单合约数据实际也不是小时线：Databento 按日采集了这路行情。采集数据在 `rtype` 中记录了自身的 K 线周期：34 表示小时线，35 表示日线。因此可以直接查询数据表，无需猜测；相邻时间戳间隔的众数还能独立验证结果。
#
# 这一点关系到本笔记本后续的分析。验证部分会将我们构建的序列与供应商的连续序列比较，而后者*确实*是小时线。若忽略这一点，只按时间戳连接两者，就会在不知不觉中把一整天的数据与当天一个小时的数据配对。

# %%
_RTYPE_BAR = {32: "1 second", 33: "1 minute", 34: "1 hour", 35: "1 day"}


def describe_bars(frame: pl.DataFrame, label: str) -> None:
    # 中文说明
    # 报告数据表声明的 K 线周期和实际观测到的时间间隔。
    """Report a frame's declared bar length and the spacing actually observed."""
    codes = frame["rtype"].unique().to_list()
    declared = ", ".join(_RTYPE_BAR.get(c, f"rtype {c}") for c in sorted(codes))
    stamps = frame.select("timestamp").unique().sort("timestamp")["timestamp"]
    modal_gap = stamps.diff().drop_nulls().value_counts().sort("count", descending=True)[0, 0]
    # 显示文字：`{label}`：声明的周期为 `{declared}`；最常见的时间戳间隔为 `{modal_gap}`
    print(f"{label}: declared {declared}; most common gap between timestamps {modal_gap}")


describe_bars(es_individual, "individual ES contracts")

# %%
contract_stats = (
    es_individual.group_by("instrument_id")
    .agg(
        pl.col("timestamp").min().alias("first_trade"),
        pl.col("timestamp").max().alias("last_trade"),
        pl.col("volume").sum().alias("total_volume"),
        pl.len().alias("trading_days"),
    )
    .sort("first_trade", "instrument_id")
)

# 显示文字：合约数：`{len(contract_stats)}`（按首次成交时间排序）
print(f"Contracts: {len(contract_stats)} (sorted by first trade)")
contract_stats.head(10)

# %% [markdown]
# <a id="reading-a-contract-symbol"></a>
#
# ### 解读合约代码
#
# CME 合约代码依次由品种代码、月份代码和年份代码组成：
#
# - H = 三月，M = 六月，U = 九月，Z = 十二月（标准季度周期）
# - F = 一月，G = 二月，J = 四月，K = 五月，N = 七月，Q = 八月，V = 十月，X = 十一月
#
# 月份代码没有歧义。**年份代码却有歧义**，本笔记本读取的合约定义文件只用一位数字表示年份。`ESM1` 是年份尾数为 1 的六月合约；如果历史跨度足够长，年份可能是 2001、2011、2021 或 2031。单看代码无法确定是哪一年。如果解析器假定年份有两位并补足位数，就会把 `ESM1` 解读为 2001 年六月。
#
# 下一个单元格将实际衡量这一假设对本文件的影响，而不只是断言它有问题。

# %%
_MONTH_CODES = {
    "F": 1,
    "G": 2,
    "H": 3,
    "J": 4,
    "K": 5,
    "M": 6,
    "N": 7,
    "Q": 8,
    "U": 9,
    "V": 10,
    "X": 11,
    "Z": 12,
}
_SYMBOL_RE = re.compile(r"^([A-Z]+)([FGHJKMNQUVXZ])(\d+)$")


def parse_contract_symbol(symbol: str) -> dict:
    # 中文说明
    # 将合约代码拆解为代码本身能够确定的各个部分。
    #
    # 合约代码能唯一确定品种代码和交割月份，却不能唯一确定年份，因此原样返回年份数字，具体属于哪个年代须从其他来源确定。
    """Split a contract symbol into the parts the symbol actually determines.

    The product code and the delivery month are fully determined by the symbol. The year is
    not, so it is returned as the raw digits and a decade has to come from somewhere else.
    """
    match = _SYMBOL_RE.match(symbol)
    if not match:
        raise ValueError(f"Cannot parse symbol: {symbol}")
    product, month_code, year_code = match.groups()
    return {
        "product": product,
        "month_code": month_code,
        "month": _MONTH_CODES[month_code],
        "year_code": year_code,
    }


def naive_year(year_code: str) -> int:
    # 中文说明
    # 假定年份为两位数；保留此方法仅为在下文衡量这一假设的影响。
    """The two-digit-year assumption, kept only so its cost can be measured below."""
    year = int(year_code)
    return year + 2000 if year < 50 else year + 1900


# %%
defn_path = ML4T_DATA_PATH / "futures" / "market" / "contract_definitions.parquet"
contract_defs = pl.read_parquet(defn_path).filter(pl.col("product") == "ES")
contract_df = (
    pl.DataFrame([parse_contract_symbol(s) for s in contract_defs["symbol"]])
    .hstack(contract_defs.select("symbol", "expiration"))
    .with_columns(
        pl.col("expiration").dt.year().alias("year"),
        pl.col("year_code").map_elements(naive_year, return_dtype=pl.Int64).alias("naive_year"),
    )
    .sort("expiration")
)

_year_code_widths = sorted({len(c) for c in contract_df["year_code"]})
_wrong = contract_df.filter(pl.col("naive_year") != pl.col("year"))
_reused = contract_df.group_by("symbol").len().filter(pl.col("len") > 1).height
# 显示文字：ES 合约定义：`{contract_df.height}` 份合约
print(f"ES contract definitions: {contract_df.height} contracts")
# 显示文字：文件中对应两份不同合约的代码数：`{_reused}`
print(f"Symbols that name two different contracts in this file: {_reused}")
# 显示文字：文件中的年份代码有 `{_year_code_widths}` 位数字
print(f"Year codes in this file are {_year_code_widths} digit(s) wide")
# 显示文字：因假定年份为两位数而判错年代的合约数：`{_wrong.height}`（共 `{contract_df.height}` 份）
print(
    f"Contracts the two-digit-year assumption dates to the wrong decade: "
    f"{_wrong.height} of {contract_df.height}"
)
# 显示文字：从代码中读出的交割月份对每份合约都是正确的。
print("The delivery month it reads off the symbol is right for every one of them.")
contract_df.select("symbol", "month_code", "month", "naive_year", "year", "expiration").head(10)

# %% [markdown]
# 这个假设对文件中的每份合约都给出了错误结果。输出表也说明了读者为何很容易漏掉这类错误：`naive_year` 和 `expiration` 就在同一行，内容相互矛盾，但整张表看起来既没有空值，也没有缺项。
#
# 更巧妙的解析器也解决不了这个问题。一位数的年份代码不含年代信息，因此任何规则都无法仅凭合约代码推断出年代；当文件中的到期日期跨度超过十年时，就会有两份合约共用同一个代码。应以 `expiration` 列为准，上面的 `year` 就从这一列读取。合约由代码和到期日共同标识。如果没有合约定义文件，下一节将演示如何从价格历史本身还原同样的信息。

# %% [markdown]
# <a id="recovering-expiration-from-the-price-history"></a>
#
# ### 从价格历史还原到期日
#
# 合约定义文件按代码给出到期日，价格 K 线则以 `instrument_id` 为键。两个文件都不包含对方的键，因此无法连接，而下文的日历换月法需要知道 *K 线数据中每份合约*的到期日。
#
# 即使没有这些定义，也能还原到期日。期货合约到期后便不再有成交记录，因此最后一次成交的日期就是该合约的最后交易日。这是观测结果，并非合约规则，值得用规则核对：ES 在交割月的第三个周五到期，因此每份合约的最后交易日都应是 15 日至 21 日之间的某个周五。

# %%
contract_life = (
    es_individual.filter(pl.col("close") >= MIN_OUTRIGHT_PRICE)
    .with_columns(pl.col("timestamp").dt.date().alias("date"))
    .group_by("instrument_id")
    .agg(
        pl.col("date").min().alias("first_trade"),
        pl.col("date").max().alias("last_trade"),
        pl.col("volume").sum().alias("total_volume"),
        pl.len().alias("sessions"),
    )
    .sort("last_trade")
)

_liquid = contract_life.filter(pl.col("total_volume") >= pl.col("total_volume").median())
_third_friday = _liquid.filter(
    (pl.col("last_trade").dt.weekday() == 5) & (pl.col("last_trade").dt.day().is_between(15, 21))
)
# ES 在交割月的第三个周五到期。最后一笔成交落在这一天的合约，其成交记录确实止于到期日；其余合约只是停止了成交。
scheduled_contracts = contract_life.filter(
    (pl.col("last_trade").dt.weekday() == 5) & (pl.col("last_trade").dt.day().is_between(15, 21))
)
_all_third_friday = scheduled_contracts
# 显示文字：有历史价格记录的单腿合约数：`{contract_life.height}`
print(f"Outright contracts with a price history: {contract_life.height}")
# 显示文字：成交记录止于当月第三个周五的合约数：全部合约中有 `{_all_third_friday.height}` 份（共 `{contract_life.height}` 份），成交量高于中位数的合约中有 `{_third_friday.height}` 份（共 `{_liquid.height}` 份）
print(
    f"Ending on the third Friday of their month: {_all_third_friday.height} of "
    f"{contract_life.height} overall, {_third_friday.height} of {_liquid.height} among those "
    f"with above-median volume"
)
contract_life.filter(pl.col("total_volume") >= pl.col("total_volume").quantile(0.9)).sort(
    "last_trade"
).head(10)

# %% [markdown]
# 对于成交活跃的合约，这条规则无一例外地成立，而这正是换月逻辑关注的合约群体。规则并不适用于所有合约，这也在意料之中：例外都是交投清淡的远月合约，最后一笔成交只说明从那天起再也无人愿意交易，那个日期并非到期日。
#
# 因此，这里分别给出两个合约群体的计数，而不把观测结果当作通则。“最后成交日就是到期日”对整个文件并不成立，对本笔记本实际使用的那部分合约却成立。分别计数正是为了看清这一区别。

# %% [markdown]
# <a id="2-roll-detection"></a>
#
# ## 2. 识别换月
#
# “换月”指从近月合约切换至下一份合约。
# 换月有几种方法：
#
# 1. **按成交量**：当下一份合约的日成交量超过当前合约时换月
# 2. **按持仓量**：当下一份合约的持仓量超过当前合约时换月
# 3. **按固定日程**：在到期前 N 天换月（例如到期月的第一个周四）
#
# 我们先实现成交量换月法，再实现日历换月法，然后比较两者。
#
# 下文始终用 `instrument_id` 作标识符，而非上文 `ESH24` 这类合约代码。价格文件以金融工具 ID 为键，没有字段能将它与合约代码表连接，因此下文的列名反映的是实际存储的内容。


# %%
def identify_front_month(
    individual_df: pl.DataFrame, min_outright_price: float = MIN_OUTRIGHT_PRICE
) -> pl.DataFrame:
    # 中文说明
    # 按成交量选取每天的近月合约，已换出的合约不再选用。
    """Pick each day's front contract by traded volume, and never return to a retired one."""
    # 跨期价差合约按月份间的价差而非指数点位交易，因此设置价格下限即可将其与单腿合约区分开来。
    outrights = individual_df.filter(pl.col("close") >= min_outright_price)

    daily_volume = (
        outrights.with_columns(pl.col("timestamp").dt.date().alias("date"))
        .group_by(["date", "instrument_id"])
        .agg(pl.col("volume").sum().alias("daily_volume"))
    )

    daily_leader = (
        daily_volume.group_by("date")
        .agg(pl.col("instrument_id").sort_by("daily_volume").last().alias("volume_leader"))
        .sort("date")
    )

    # 禁止回切约束：切换到新领先的合约，但不切回已换出的合约。
    leader_ids = daily_leader["volume_leader"].to_list()
    dates = daily_leader["date"].to_list()
    retired = {leader_ids[0]}
    current_front = leader_ids[0]
    front = [current_front]

    for i in range(1, len(leader_ids)):
        if leader_ids[i] != current_front and leader_ids[i] not in retired:
            current_front = leader_ids[i]
            retired.add(current_front)
        front.append(current_front)

    daily_front = pl.DataFrame(
        {"date": dates, "volume_leader": leader_ids, "front_instrument_id": front}
    )

    bars = individual_df.select("timestamp").unique().sort("timestamp")
    bars = bars.with_columns(pl.col("timestamp").dt.date().alias("date"))
    front_month = bars.join(daily_front, on="date", how="left").drop("date")

    front_month = front_month.with_columns(
        pl.col("front_instrument_id").shift(1).alias("prev_front"),
    ).with_columns(
        (pl.col("front_instrument_id") != pl.col("prev_front")).alias("is_roll"),
    )
    return front_month


# %%
front_months = identify_front_month(es_individual, min_outright_price=MIN_OUTRIGHT_PRICE)
# 显示文字：近月合约识别结果（2024 年样本）：
print("Front month identification (2024 sample):")
front_months.filter(pl.col("timestamp") >= datetime(2024, 1, 1, tzinfo=UTC)).head(20)

# %%
roll_dates = front_months.filter(pl.col("is_roll"))
# 显示文字：检测到的换月次数：`{len(roll_dates)}`
print(f"Roll events detected: {len(roll_dates)}")
# 显示文字：最近 10 次换月：
print("Most recent 10 rolls:")
roll_dates.tail(10).select("timestamp", "prev_front", "front_instrument_id")

# %% [markdown]
# <a id="what-the-no-rollback-constraint-is-worth"></a>
#
# ### 禁止回切约束有多大作用
#
# 上面的循环用于防止两个合约的日成交量接近时，连续序列在两者之间来回切换。这种问题确有可能发生，防范成本也很低。它在这份数据中是否发生，同样可以检验：只有当实际成交量最高的合约与施加约束后继续选用的合约不同时，约束才改变当天的结果。
#
# 值得实际核查，因为这项防护也有反方向的风险。切换不可撤销：一旦误选了暂时领先的合约，这次切换就成为定局，序列再也无法回到真正的近月合约。

# %%
_disagree = front_months.filter(pl.col("volume_leader") != pl.col("front_instrument_id")).select(
    "timestamp", "volume_leader", "front_instrument_id"
)
# 显示文字：实际成交量最高的合约与禁止回切约束下的近月合约不同的天数：`{_disagree.height}`（共 `{front_months.height}` 天）
print(
    f"Days where the raw volume leader differs from the no-rollback front: "
    f"{_disagree.height} of {front_months.height}"
)
if _disagree.height:
    print(_disagree.head(10))
else:
    # 显示文字：在这段历史数据中，该约束从未改变合约选择。
    print("On this history the constraint never changes the contract selected.")

# %% [markdown]
# 在这段 ES 样本中，约束从未触发：实际成交量领先的合约已经是单向更替，因此有无约束得到的都是同一条序列。这项防护应当保留，因为它没有额外代价，而成交清淡的品种确实会出现合约来回切换。但本笔记本不应告诉读者，是这项防护让这里的换月日期正确无误，因为它对这份数据的结果毫无影响。上面列出的换月日期完全由成交量规则决定。

# %% [markdown]
# <a id="rolling-on-the-calendar-instead"></a>
#
# ### 改按日历换月
#
# 另一种方法是忽略成交量，在合约停止交易前固定天数换月。该方法可预测、可复现，换月日期可以提前一年公布，也不依赖供应商可能修订的成交量字段。
#
# 每份合约的最后交易日都已从自身的价格历史中还原，因此日历法可以使用与成交量法相同的数据表。这样就能直接比较两者的输出，无需只凭方法描述来判断。


# %% [markdown]
# 计算交易时段数还需要一步，原因是本笔记本已两次提到的同一个问题。这些日线以 UTC 日历日期为键，而 CME 的一个交易时段跨越两个这样的日期：周一下午结束的交易时段在周日晚间开盘，因此文件中有一根标为周日的 K 线，记录了开盘后的几个小时。
#
# 如果将每个日期都算作一个交易时段，周日就会被计作一个交易日。从周五到期日回数五个这样的“交易时段”，会落在此前的周日，而不是前一个周五。虽然算法不同，结果却与按日历日计数犯了同样的错。我们将周日的 K 线并入它所属的周一交易时段，下面的单元格用成交量验证这一归属。


# %%
def session_grid(individual_df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 为文件中的交易时段编号，并将每个 UTC 日期映射到所属的交易时段。
    #
    # 标为周日的 K 线记录了周一交易时段开盘后的几个小时，因此沿用周一的交易时段编号，不单独编号。
    """Number the trading sessions in the file and map each UTC date onto its session.

    A Sunday-dated bar holds the opening hours of Monday's session, so it carries Monday's
    session number rather than one of its own.
    """
    dates = individual_df.select(pl.col("timestamp").dt.date().alias("date")).unique().sort("date")
    dates = dates.with_columns(
        pl.when(pl.col("date").dt.weekday() == 7)
        .then(pl.col("date").dt.offset_by("1d"))
        .otherwise(pl.col("date"))
        .alias("session_date")
    )
    numbering = (
        dates.select("session_date")
        .unique()
        .sort("session_date")
        .with_columns(pl.int_range(pl.len()).alias("session_no"))
    )
    return dates.join(numbering, on="session_date", how="left").select(
        "date", "session_date", "session_no"
    )


# %%
_grid = session_grid(es_individual)
_by_weekday = (
    es_individual.with_columns(pl.col("timestamp").dt.date().alias("date"))
    .group_by("date")
    .agg(pl.col("volume").sum().alias("volume"))
    .with_columns(pl.col("date").dt.weekday().alias("weekday"))
    .group_by("weekday")
    .agg(pl.col("volume").median().alias("median_volume"), pl.len().alias("dates"))
    .sort("weekday")
)
# 显示文字：文件中的 UTC 日期数：`{_grid.height}`
print(f"UTC dates in the file: {_grid.height}")
# 显示文字：将周日并入周一后的交易时段数：`{_grid['session_no'].n_unique()}`
print(f"Trading sessions once Sunday folds onto Monday: {_grid['session_no'].n_unique()}")
# 显示文字：按星期几分组的 UTC 单日成交量中位数（1 = 周一）：
print("Median volume per UTC date, by weekday (1 = Monday):")
_by_weekday

# %% [markdown]
# 标为周日的 K 线，其成交量仅为工作日成交量的一小部分，这正符合晚间几个小时与一个完整交易时段的成交量之比。周日并非交投清淡的独立交易日，而是下一个交易日的一部分。


# %%
def identify_front_month_calendar(
    individual_df: pl.DataFrame,
    scheduled_df: pl.DataFrame,
    roll_sessions_before: int = CALENDAR_ROLL_SESSIONS_BEFORE,
    min_outright_price: float = MIN_OUTRIGHT_PRICE,
) -> pl.DataFrame:
    # 中文说明
    # 每天从距到期仍超过 N 个交易时段的合约中，选取最早到期的一份作为近月合约。
    #
    # ``scheduled_df`` 只能包含最后交易日确为到期日的合约。否则，仅仅不再有成交记录的冷清合约也会被当作即将到期的近月合约，导致序列在几天内使用它的价格。
    #
    # 提前量按数据中的交易时段计数，而非按日历日计数，因为 ES 总是在周五到期，从到期日回数相应的日历天数会落在周末。
    """Pick each day's front contract as the nearest one still more than N sessions from expiry.

    ``scheduled_df`` must hold only contracts whose last trading day is a real expiry. A thin
    listing that merely stopped printing would otherwise be treated as an expiring front month
    and pull the series onto it for a few days.

    The offset counts trading sessions taken from the data rather than calendar days, because
    an ES expiry is always a Friday and counting calendar days back from one lands on a
    weekend.
    """
    sessions = session_grid(individual_df)

    last_day = (
        scheduled_df.select("instrument_id", "last_trade")
        .join(sessions, left_on="last_trade", right_on="date", how="inner")
        .with_columns((pl.col("session_no") - roll_sessions_before).alias("roll_out_session"))
        .select("instrument_id", "last_trade", "roll_out_session")
    )

    candidates = (
        individual_df.filter(pl.col("close") >= min_outright_price)
        .with_columns(pl.col("timestamp").dt.date().alias("date"))
        .join(sessions, on="date", how="inner")
        .join(last_day, on="instrument_id", how="inner")
        .filter(pl.col("session_no") < pl.col("roll_out_session"))
    )

    front = (
        candidates.sort(["date", "last_trade", "instrument_id"])
        .group_by("date")
        .first()
        .select("date", pl.col("instrument_id").alias("front_instrument_id"))
        .sort("date")
    )

    return front.with_columns(
        pl.col("front_instrument_id").shift(1).alias("prev_front")
    ).with_columns((pl.col("front_instrument_id") != pl.col("prev_front")).alias("is_roll"))


# %%
calendar_front = identify_front_month_calendar(es_individual, scheduled_contracts)
calendar_rolls = calendar_front.filter(pl.col("is_roll"))

volume_front_daily = (
    front_months.with_columns(pl.col("timestamp").dt.date().alias("date"))
    .group_by("date")
    .agg(pl.col("front_instrument_id").last())
    .sort("date")
)

both = volume_front_daily.join(
    calendar_front.select("date", pl.col("front_instrument_id").alias("calendar_front")),
    on="date",
    how="inner",
)
agree = both.filter(pl.col("front_instrument_id") == pl.col("calendar_front"))

_uncovered = volume_front_daily.join(calendar_front.select("date"), on="date", how="anti")

# 显示文字：按成交量换月的次数：   `{len(roll_dates)}`
print(f"Volume-based rolls:   {len(roll_dates)}")
# 显示文字：按日历换月的次数： `{calendar_rolls.height}`
print(f"Calendar-based rolls: {calendar_rolls.height}")
# 显示文字：两种方法持有同一合约的天数：`{agree.height}` / `{both.height}`（`{100 * agree.height / both.height:.1f}`%）
print(
    f"Days the two methods hold the same contract: {agree.height} of {both.height} "
    f"({100 * agree.height / both.height:.1f}%)"
)
if _uncovered.height:
    # 显示文字：日历法无法覆盖的天数：`{_uncovered.height}`（`{_uncovered['date'].min()}` 至 `{_uncovered['date'].max()}`）
    print(
        f"Days the calendar method cannot cover: {_uncovered.height} "
        f"({_uncovered['date'].min()} to {_uncovered['date'].max()})"
    )

# %% [markdown]
# <a id="volume-against-calendar"></a>
#
# ### 比较成交量法与日历法
#
# 两种方法几乎每天都选中同一份合约，只有在换月前后才有分歧。选择哪种方法，取决于每次分歧持续多久，因此这里逐段统计实际持续时间。
#
# 这项比较也未能覆盖样本末尾，上面的计数给出了缺少的天数。下载数据截止时，最近到期的合约仍未到期，因此最后观测到的成交日期只是数据截止日，并非到期日。它也就未能通过筛选日历换月候选合约所用的“第三个周五”检验。生产流程从交易所日历读取到期日，不会有这种缺口。仅凭价格历史，本笔记本无法知道仍在交易的合约何时到期，因此应如实报告未纳入比较的天数，不能任由内连接悄悄丢掉这些日期。

# %% [markdown]
# 给各段分歧期编号时，使用按日期排好序的完整比较表，而非只看存在分歧的那些行。如果按分歧日期之间的间隔划分，凡是跨周末或节假日的一段分歧期都会被拆成两段，报告的换月分歧持续时间就只有实际的一半。

# %%
_flagged = both.sort("date").with_columns(
    (pl.col("front_instrument_id") != pl.col("calendar_front")).alias("differs")
)
_flagged = _flagged.with_columns(
    (pl.col("differs") & ~pl.col("differs").shift(1).fill_null(False)).cum_sum().alias("episode")
)
_disagreements = _flagged.filter(pl.col("differs"))
if _disagreements.height:
    _episode_lengths = (
        _disagreements.join(_grid.select("date", "session_date"), on="date", how="left")
        .group_by("episode")
        .agg(
            pl.col("date").min().alias("from"),
            pl.col("date").max().alias("to"),
            pl.col("session_date").n_unique().alias("sessions"),
        )
        .sort("from")
    )
    # 显示文字：分歧期段数：`{_episode_lengths.height}`
    print(f"Disagreement episodes: {_episode_lengths.height}")
    # 显示文字：持续时间（交易时段数）：中位数 `{_episode_lengths['sessions'].median():.0f}`，最大值 `{_episode_lengths['sessions'].max()}`
    print(
        f"Length in trading sessions: median {_episode_lengths['sessions'].median():.0f}, "
        f"max {_episode_lengths['sessions'].max()}"
    )
    _episode_lengths.tail(10)
else:
    # 显示文字：在这段历史数据中，两种方法的结果始终一致。
    print("The two methods never disagree on this history.")

# %% [markdown]
# **选择方法时要权衡什么。** 对 ES 而言，两种方法的换月时间只相差一两个交易时段。因此，选择其中一种方法的代价，只是每年有几次会多持有另一份合约一两天。这个结论针对的是流动性充裕、成交量领先地位迅速交替的股指期货，不能一概而论。对于流动性逐渐转移的品种，成交量规则与任何固定换月日程不一致的时间都会长得多。
#
# 除此之外，仍是常见的权衡。按成交量换月会跟随流动性，因此序列始终采用多数人实际交易的合约，但换月日随市场变化，事后才能确定。按日历换月则提前定好日期，任何掌握到期日程的人都能复现；代价是有一段时间即使下一份合约的流动性已经更好，仍会继续持有当前合约。
#
# 本笔记本后续使用成交量法识别换月，因为验证部分要将我们构建的序列与供应商按同一方法构建的序列对照，目的正是比较口径一致的结果。

# %% [markdown]
# <a id="3-adjustment-methods"></a>
#
# ## 3. 价格调整方法
#
# 从合约 A 换到合约 B 时，两者通常有价差。
# 如果不作调整，时间序列就会出现人为跳变。
#
# <a id="no-adjustment-raw"></a>
#
# ### 不作调整（原始价格）
#
# 直接使用原始价格。用这种序列算出的换月日收益率无效。


# %%
def create_continuous_raw(individual_df: pl.DataFrame, front_months: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 使用未经调整的原始价格构建连续序列。
    """Create continuous series with no adjustment (raw prices)."""
    # 将各合约的价格与近月合约信息连接
    continuous = (
        individual_df.join(
            front_months.select(["timestamp", "front_instrument_id"]), on="timestamp", how="inner"
        )
        .filter(pl.col("instrument_id") == pl.col("front_instrument_id"))
        .select(["timestamp", "open", "high", "low", "close", "volume", "instrument_id"])
        .sort("timestamp")
    )

    return continuous


# %%
es_continuous_raw = create_continuous_raw(es_individual, front_months)
# 显示文字：原始连续序列：`{len(es_continuous_raw)}` 根日线，每个交易时段取近月合约的一根日线
print(
    f"Raw continuous series: {len(es_continuous_raw)} daily bars, one per session on the front contract"
)
es_continuous_raw.head(10)

# %% [markdown]
# <a id="panama-or-additive-back-adjustment"></a>
#
# ### 巴拿马法，即加法回溯调整
#
# 将换月价差加到此前所有历史价格上。这样能保持美元盈亏不变，但会使早期数据的百分比收益率失真。
#
# Gap = Close_new_contract - Close_old_contract
# Adjusted_price = Price + cumulative_gap
#
# 注意：这里加上价差（而非减去），因为要将旧价格向上调到当前合约的价格水平，消除换月日的价格跳变。


# %%
def _compute_roll_gaps(individual_df: pl.DataFrame, front_months: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算每个换月日的价差（新合约收盘价 - 旧合约收盘价）。
    """Compute price gaps at each roll date (new - old contract close)."""
    roll_info = front_months.filter(pl.col("is_roll"))
    prices_lookup = individual_df.select(["timestamp", "instrument_id", "close"])

    old_prices = (
        roll_info.select(["timestamp", pl.col("prev_front").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "old_close"})
    )

    new_prices = (
        roll_info.select(["timestamp", pl.col("front_instrument_id").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "new_close"})
    )

    return (
        old_prices.select(["timestamp", "old_close"])
        .join(new_prices.select(["timestamp", "new_close"]), on="timestamp", how="inner")
        .with_columns((pl.col("new_close") - pl.col("old_close")).alias("gap"))
        .select(["timestamp", "gap"])
        .drop_nulls()
    )


# %% [markdown]
# <a id="panama-adjustment"></a>
#
# ### 巴拿马法调整
#
# 从后向前累加计算出的价差，并据此调整原始序列。


# %%
def create_continuous_panama(
    individual_df: pl.DataFrame, front_months: pl.DataFrame
) -> pl.DataFrame:
    # 中文说明
    # 使用巴拿马法（回溯调整）构建连续序列。
    #
    # 使用 Polars 的向量化连接代替逐行迭代，时间复杂度为 O(n)。
    """Create continuous series with Panama (back) adjustment.

    Uses vectorized Polars joins instead of row-by-row iteration for O(n) complexity.
    """
    raw = create_continuous_raw(individual_df, front_months)
    roll_info = front_months.filter(pl.col("is_roll"))

    if len(roll_info) == 0:
        return raw.with_columns(pl.lit(0.0).alias("cumulative_adjustment"))

    gaps_df = _compute_roll_gaps(individual_df, front_months)

    if len(gaps_df) == 0:
        return raw.with_columns(pl.lit(0.0).alias("cumulative_adjustment"))

    # 每次换月的调整只适用于严格早于该换月日的日期
    raw_with_gaps = raw.join(gaps_df, on="timestamp", how="left").with_columns(
        pl.col("gap").fill_null(0.0)
    )

    # 逆序累加，移位 1 期，使本次调整不包含换月日
    raw_with_gaps = raw_with_gaps.with_columns(
        pl.col("gap")
        .reverse()
        .cum_sum()
        .shift(1)
        .fill_null(0.0)
        .reverse()
        .alias("cumulative_adjustment")
    )

    adjusted = raw_with_gaps.with_columns(
        [
            (pl.col("open") + pl.col("cumulative_adjustment")).alias("adj_open"),
            (pl.col("high") + pl.col("cumulative_adjustment")).alias("adj_high"),
            (pl.col("low") + pl.col("cumulative_adjustment")).alias("adj_low"),
            (pl.col("close") + pl.col("cumulative_adjustment")).alias("adj_close"),
        ]
    )

    return adjusted


# %%
es_continuous_panama = create_continuous_panama(es_individual, front_months)
panama_first = es_continuous_panama["cumulative_adjustment"][0]
panama_first_close = es_continuous_panama["close"][0]
# 显示文字：巴拿马法：回溯至序列起点的累计调整量为 `{panama_first:+.2f}` 个指数点
print(
    f"Panama: the adjustment carried back to the start of the series is {panama_first:+.2f} "
    f"index points"
)
# 显示文字：对于最早的收盘价 `{panama_first_close:,.2f}`，这相当于变动 `{100 * panama_first / panama_first_close:+.1f}`%
print(
    f"  applied to the earliest close of {panama_first_close:,.2f}, that is a shift of "
    f"{100 * panama_first / panama_first_close:+.1f}%"
)
# 显示文字：每次调整时，各历史价格变动的点数相同，因此美元盈亏保持不变
print("  every historical price moves by the same number of points, so dollar P&L is preserved")
es_continuous_panama.select(
    "timestamp", "close", "adj_close", "cumulative_adjustment", "instrument_id"
).head(10)

# %% [markdown]
# <a id="ratio-or-multiplicative-back-adjustment"></a>
#
# ### 比率法，即乘法回溯调整
#
# 将历史价格乘以新合约价格与旧合约价格之比。
# 这样能保持百分比收益率不变，但会使美元盈亏金额失真。
#
# Ratio = Close_new_contract / Close_old_contract
# Adjusted_price = Price * cumulative_ratio


# %%
def _compute_roll_ratios(individual_df: pl.DataFrame, front_months: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算每个换月日的价格比率（新合约价格/旧合约价格）。
    """Compute price ratios (new/old) at each roll date."""
    roll_info = front_months.filter(pl.col("is_roll"))
    prices_lookup = individual_df.select(["timestamp", "instrument_id", "close"])

    old_prices = (
        roll_info.select(["timestamp", pl.col("prev_front").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "old_close"})
    )

    new_prices = (
        roll_info.select(["timestamp", pl.col("front_instrument_id").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "new_close"})
    )

    return (
        old_prices.select(["timestamp", "old_close"])
        .join(new_prices.select(["timestamp", "new_close"]), on="timestamp", how="inner")
        .filter(pl.col("old_close") != 0)
        .with_columns((pl.col("new_close") / pl.col("old_close")).alias("ratio"))
        .select(["timestamp", "ratio"])
        .drop_nulls()
    )


# %% [markdown]
# <a id="ratio-adjustment"></a>
#
# ### 比率法调整
#
# 从后向前累乘计算出的比率，并据此调整原始序列。


# %%
def create_continuous_ratio(
    individual_df: pl.DataFrame, front_months: pl.DataFrame
) -> pl.DataFrame:
    # 中文说明
    # 使用比率法调整构建连续序列。
    #
    # 使用 Polars 的向量化连接代替逐行迭代，时间复杂度为 O(n)。
    """Create continuous series with ratio adjustment.

    Uses vectorized Polars joins instead of row-by-row iteration for O(n) complexity.
    """
    raw = create_continuous_raw(individual_df, front_months)
    roll_info = front_months.filter(pl.col("is_roll"))

    if len(roll_info) == 0:
        return raw.with_columns(pl.lit(1.0).alias("cumulative_ratio"))

    ratios_df = _compute_roll_ratios(individual_df, front_months)

    if len(ratios_df) == 0:
        return raw.with_columns(pl.lit(1.0).alias("cumulative_ratio"))

    # 每次换月的调整只适用于严格早于该换月日的日期
    raw_with_ratios = raw.join(ratios_df, on="timestamp", how="left").with_columns(
        pl.col("ratio").fill_null(1.0)
    )

    # 逆序累乘，移位 1 期，以排除换月日
    raw_with_ratios = raw_with_ratios.with_columns(
        pl.col("ratio")
        .reverse()
        .cum_prod()
        .shift(1)
        .fill_null(1.0)
        .reverse()
        .alias("cumulative_ratio")
    )

    adjusted = raw_with_ratios.with_columns(
        [
            (pl.col("open") * pl.col("cumulative_ratio")).alias("adj_open"),
            (pl.col("high") * pl.col("cumulative_ratio")).alias("adj_high"),
            (pl.col("low") * pl.col("cumulative_ratio")).alias("adj_low"),
            (pl.col("close") * pl.col("cumulative_ratio")).alias("adj_close"),
        ]
    )

    return adjusted


# %%
es_continuous_ratio = create_continuous_ratio(es_individual, front_months)
ratio_first = es_continuous_ratio["cumulative_ratio"][0]
# 显示文字：比率法：回溯至序列起点的累计调整因子为 `{ratio_first:.4f}`
print(f"Ratio: the factor carried back to the start of the series is {ratio_first:.4f}")
# 显示文字：这相当于最早的收盘价变动 `{100 * (ratio_first - 1):+.1f}`%
print(f"  that is a shift of {100 * (ratio_first - 1):+.1f}% at the earliest close")
# 显示文字：每次调整时，各历史价格按相同比例变动，因此百分比收益率保持不变
print("  every historical price moves by the same proportion, so percentage returns are preserved")

# %% [markdown]
# 两种方法对最早一段价格的调整结果有差异，而差异的大小正是方法选择之所以重要的原因。巴拿马法将历史起点的价格平移固定的指数点数；这些点数在 2016 年占指数的比例很大，放到今天所占的比例就会很小。比率法则按固定比例调整起点价格，同一比例无论用于何时，占比都相同。这两种方法并非彼此的修正，它们保留的是不同的量。笔记本末尾的表格说明了各种用途该选哪一种。

# %%
es_continuous_ratio.select(
    "timestamp", "close", "adj_close", "cumulative_ratio", "instrument_id"
).head(10)

# %% [markdown]
# <a id="4-validation"></a>
#
# ## 4. 验证
#
# 检验一种构建方法，要看它能否复现独立构建的序列。Databento 提供预先构建的 ES 连续序列，同样按成交量换月，因此可以用来核对我们的序列。
#
# **两张数据表的 K 线周期不同。** 加载数据时已经测过：单合约数据是时间戳标在 UTC 午夜的日线，供应商的连续序列则是小时线。按 `timestamp` 连接，会将我们一整天的数据仅与供应商午夜那一个小时的数据配对。这段比较代码可以正常运行，输出的差异也看似合理，但实际衡量的对象错了。
#
# 因此，先将供应商的小时线按日聚合。**聚合单位是 UTC 日历日**，与单合约日线现用的口径相同。这里必须说清楚，因为 UTC 日历日与 CME 交易时段并不重合。
#
# CME 股指期货的一个交易时段于芝加哥时间 17:00 开盘，次日下午收盘，因此一个 UTC 日历日包含一个交易时段的尾段和下一个交易时段的开头。芝加哥冬季比 UTC 晚六小时，夏季晚五小时，因此当地 17:00 开盘，在美国中部标准时间下对应 UTC 23:00，在夏令时下对应 UTC 22:00。一个 UTC 日历日内的最后一根小时线是 23:00 的 K 线，冬季对应下一个交易时段开盘后的第一个小时，夏季则对应第二个小时。
#
# 无论冬夏，这根 K 线都属于当晚开始的交易时段，而非当天下午已经收盘的时段，因此其收盘价准确地说是 UTC 日收盘价。下面的单元格将实际统计每天最后一根小时线落在哪个时刻，而不是直接采信这一判断。
#
# 采用与供应商一致的日线口径，比较才有效：两边衡量的是同一对象，差异才反映换月逻辑的不同。这也正是 `05_futures_session_aggregation` 要替换的口径，因为 UTC 日历日会从中间截断交易时段，不适合作为任何下游分析的时间划分单位。

# %%
es_databento = load_cme_futures(products=["ES"], tenors=[0], frequency="hourly", continuous=True)
# 显示文字：Databento 连续序列：`{es_databento.shape}`
print(f"Databento continuous: {es_databento.shape}")
describe_bars(es_databento, "vendor continuous ES")
es_databento.head()

# %%
_day_edges = (
    es_databento.with_columns(pl.col("timestamp").dt.date().alias("date"))
    .sort("timestamp")
    .group_by("date")
    .agg(pl.col("timestamp").last().alias("last_bar"))
)
_modal_last_hour = (
    _day_edges.select(pl.col("last_bar").dt.time().alias("hour"))
    .group_by("hour")
    .agg(pl.len().alias("days"))
    .sort("days", descending=True)
)
# 显示文字：UTC 日历日内最后一根小时线的分布（按小时统计）：
print("Last hourly bar inside a UTC calendar day, by hour of day:")
print(_modal_last_hour.head(4))
# 显示文字：23:00 的 K 线属于当晚开始的交易时段，不属于当天下午收盘的交易时段，
# 因此其收盘价是 UTC 日收盘价，而非交易时段收盘价。
print(
    "The 23:00 bar belongs to the session starting that evening, not to the one that closed \n"
    "that afternoon, so it is a UTC day close rather than a session close."
)

# %%
databento_daily = (
    es_databento.with_columns(pl.col("timestamp").dt.date().alias("date"))
    .group_by("date")
    .agg(
        pl.col("close").sort_by("timestamp").first().alias("first_hour_close"),
        pl.col("close").sort_by("timestamp").last().alias("utc_day_close"),
        pl.len().alias("hours"),
    )
    .sort("date")
)

ours_daily = es_continuous_raw.select(
    pl.col("timestamp").dt.date().alias("date"),
    pl.col("close").alias("our_close"),
    "instrument_id",
)

comparison = ours_daily.join(databento_daily, on="date", how="inner").with_columns(
    (pl.col("our_close") - pl.col("utc_day_close")).alias("diff"),
    (pl.col("our_close") - pl.col("first_hour_close")).alias("diff_vs_first_hour"),
)

# 显示文字：参与比较的天数：`{len(comparison):,}`
print(f"Days compared: {len(comparison):,}")
for label, col in [
    ("against the vendor's first hour", "diff_vs_first_hour"),
    ("against the vendor's UTC day close", "diff"),
]:
    series = comparison[col]
    # 显示文字：`{label:36s}` 平均绝对差 $`{series.abs().mean():7.2f}`   差值中位数 $`{series.median():+6.2f}`   最大绝对差 $`{series.abs().max():7.2f}`
    print(
        f"  {label:36s} mean abs ${series.abs().mean():7.2f}   "
        f"median ${series.median():+6.2f}   max abs ${series.abs().max():7.2f}"
    )

# %% [markdown]
# 两行结果相差一个数量级以上，只有第二行反映的是序列构建上的差异。这里，对齐 K 线并非展示上的细节：是否对齐，决定了验证结果是显示我们的换月逻辑与数据商处处不一致，还是显示两者几乎处处一致。
#
# <a id="where-the-remaining-disagreement-lives"></a>
#
# ### 剩余差异出现在哪段时间
#
# 对齐 K 线后，就可以追溯剩余差异的来源。按照我们的成交量规则，一旦下一份合约的成交量超过即将到期的合约，就切换到下一份合约；数据商则按自己的时点换月。从我们的换月日到旧合约停止交易的那一天，两个序列可能分别采用不同合约的报价，读者看到的差异就是两份合约的跨期价差。
#
# 我们预测差异会出现在这段时间。这个区间是推导出来的，并非自行选定：它从每次换月之日起，一直延续到刚刚换出的合约的最后交易日。在区间之外，两个序列应该始终持有同一份合约，价格也应一致。窗口长度并非调参得出的常数，因此这项检验有可能不通过。

# %%
_rolls = (
    es_continuous_raw.select(pl.col("timestamp").dt.date().alias("date"), "instrument_id")
    .sort("date")
    .with_columns(pl.col("instrument_id").shift(1).alias("left_behind"))
    .filter(pl.col("instrument_id") != pl.col("left_behind"))
    .join(
        contract_life.select("instrument_id", pl.col("last_trade").alias("old_last_trade")),
        left_on="left_behind",
        right_on="instrument_id",
        how="inner",
    )
)

_handover = set()
for _roll_date, _old_last in zip(
    _rolls["date"].to_list(), _rolls["old_last_trade"].to_list(), strict=True
):
    _day = _roll_date
    while _day <= _old_last:
        _handover.add(_day)
        _day += timedelta(days=1)

inside = comparison.filter(pl.col("date").is_in(list(_handover)))
outside = comparison.filter(~pl.col("date").is_in(list(_handover)))
_total_abs = comparison["diff"].abs().sum()
_span_days = [
    (o - r).days
    for r, o in zip(_rolls["date"].to_list(), _rolls["old_last_trade"].to_list(), strict=True)
]

# 显示文字：所构建序列的换月次数：`{_rolls.height}`
print(f"Rolls in the constructed series: {_rolls.height}")
# 显示文字：交接期从换月日到旧合约最后交易日：中位数为 `{sorted(_span_days)[len(_span_days) // 2]}` 个日历日，最长为 `{max(_span_days)}` 个日历日
print(
    f"Handover spans roll to old contract's last trade: median "
    f"{sorted(_span_days)[len(_span_days) // 2]} calendar days, max {max(_span_days)}"
)
# 显示文字：交接期内：`{inside.height:5,}` 天，平均绝对差为 $`{inside['diff'].abs().mean():7.2f}`，最大绝对差为 $`{inside['diff'].abs().max():7.2f}`
print(
    f"  inside the handover: {inside.height:5,} days, mean abs ${inside['diff'].abs().mean():7.2f}, "
    f"max ${inside['diff'].abs().max():7.2f}"
)
# 显示文字：交接期外：          `{outside.height:5,}` 天，平均绝对差为 $`{outside['diff'].abs().mean():7.2f}`，最大绝对差为 $`{outside['diff'].abs().max():7.2f}`
print(
    f"  outside it:          {outside.height:5,} days, mean abs ${outside['diff'].abs().mean():7.2f}, "
    f"max ${outside['diff'].abs().max():7.2f}"
)
# 显示文字：交接期内的绝对差占全部绝对差的比例：`{100 * inside['diff'].abs().sum() / _total_abs:.1f}`%
print(
    f"  share of all absolute difference inside the handover: "
    f"{100 * inside['diff'].abs().sum() / _total_abs:.1f}%"
)

# %% [markdown]
# 结果与预测完全吻合。交接期外，两个序列的价格不只是接近，而是每天都分毫不差。所有差异都落在交接期内，而这个窗口是根据换月机制推导出来的，并非对残差拟合而得。
#
# 这个结果比本笔记本原本要报告的结论更强，只有先对齐 K 线才能看出来。未对齐时，每天的价格看起来都不同，任何窗口都无法把有差异的日子和没有差异的日子区分开来：信号一直存在，只是被错位造成的大一个数量级的假象掩盖了。
#
# 剩余差异都可以用同一个效应解释。按照我们的成交量规则，一旦下一份合约的成交量超过即将到期的合约，就切换到下一份合约；数据商则会再持有旧合约大约一周，直到其最后交易日。在此期间，两个序列采用不同合约的报价，两者之差就是两个到期月份之间的跨期价差。这个价差大多数时候很小，但在期限结构变动时会扩大，因此最大的差异出现在 2020 年 3 月和 6 月合约到期时。

# %%
comparison.with_columns(pl.col("diff").abs().alias("abs_diff")).sort(
    "abs_diff", descending=True
).head(10).select("date", "instrument_id", "our_close", "utc_day_close", "diff")

# %% [markdown]
# <a id="the-size-of-the-handover-gap-is-not-constant"></a>
#
# ### 交接期价差的大小并不固定
#
# 交接期内，两个序列之差就是两个到期月份之间的价差，反映的是持有成本。它大致等于指数点位乘以融资利率与股息率之差，再乘以两次交割之间的时长。这三项都不固定，因此当融资利率接近股息率时，价差应该较小，两者相距较远时，价差应该较大。
#
# 将价差换算成相对于指数点位的基点数，就能消除指数点位本身的影响，剩下的便是与利率有关的部分。

# %%
gap_by_year = (
    comparison.filter(pl.col("diff") != 0)
    .with_columns(pl.col("date").dt.year().alias("year"))
    .group_by("year")
    .agg(
        pl.len().alias("days_apart"),
        pl.col("diff").abs().mean().alias("mean_gap_points"),
        pl.col("diff").abs().max().alias("max_gap_points"),
        pl.col("utc_day_close").mean().alias("index_level"),
    )
    .with_columns(
        (10_000 * pl.col("mean_gap_points") / pl.col("index_level")).alias("mean_gap_bps")
    )
    .sort("year")
    .select("year", "days_apart", "mean_gap_points", "max_gap_points", "mean_gap_bps")
)
# 显示文字：各年交接期价差（仅统计两个序列的价格有差异的日子）：
print("Handover gap by year (days on which the two series differ at all):")
gap_by_year

# %% [markdown]
# 从样本的前四年到最后三年，价差扩大了约一个数量级。无论以指数点数还是以基点衡量，价差都扩大了，因此原因并非指数点位上升。在零利率时期，相邻到期月份的合约几乎没有价差。一旦融资利率比股息率高出几个百分点，一个季度的持有成本就相当于几十个指数点，两个序列持有不同合约一周所产生的差异也就显现出来了。
#
# 两个序列价格不同的天数也随之变化，原因相同。交接窗口的长度始终相同，但早些年的价差很小，两份合约的收盘价经常相同，此时差异恰好为零。
#
# 对读者来说，这一现象不只是个有趣的发现，也说明了上一节调整方法的实际意义：最常用于原型开发的数据，恰好来自换月规则影响最小的时期，而如今它的影响最大。

# %% [markdown]
# <a id="seeing-the-difference"></a>
#
# ### 从图中观察差异

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    row_heights=[0.62, 0.38],
    vertical_spacing=0.08,
    subplot_titles=("ES continuous close", "Difference, ours minus vendor"),
)

comp_pd = comparison.sort("date").to_pandas()

fig.add_trace(
    go.Scatter(
        x=comp_pd["date"],
        y=comp_pd["our_close"],
        name="Our construction",
        line=dict(color=COLORS["blue"], width=1.2),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=comp_pd["date"],
        y=comp_pd["utc_day_close"],
        name="Databento",
        line=dict(color=COLORS["amber"], width=1.2, dash="dot"),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=comp_pd["date"],
        y=comp_pd["diff"],
        name="Difference",
        line=dict(color=COLORS["slate"], width=0.9),
        showlegend=False,
    ),
    row=2,
    col=1,
)
# 显示文字：ES 指数点数
fig.update_yaxes(title_text="ES index points", row=1, col=1)
# 显示文字：指数点数
fig.update_yaxes(title_text="Index points", row=2, col=1)
# 显示文字：ES 连续序列：两个按成交量换月的序列及其差值
fig.update_layout(
    height=620,
    title="ES continuous: two volume-rolled constructions and their difference",
    legend=dict(orientation="h", yanchor="bottom", y=-0.14, x=0),
)
# 显示文字：上下两幅图共用一条从 2016 年到 2025 年的日期轴。上图叠加绘制了我们构建的 ES 连续收盘价与 Databento 的连续收盘价。在这个尺度下，两条线看起来像一条上升曲线，从约两千个指数点升至接近七千点。下图绘出了两者的差值，曲线长时间与零线完全重合，间或出现向上或向下的孤立窄尖峰。2020 年以前，尖峰几乎看不见；2020 年出现了一簇向下的尖峰，最低跌破负一百五十点。从 2022 年起，向上的尖峰按季度规律出现，形似梳齿，并且越来越高，最高约达一百五十个指数点。
show_plotly_with_alt(
    fig,
    "Two panels sharing a date axis from 2016 to 2025. The upper panel draws our constructed "
    "ES close and Databento's over each other; at this scale they read as a single rising "
    "line, from roughly two thousand index points to close to seven thousand. The lower panel "
    "draws the difference between them, which lies exactly on zero for long stretches and "
    "breaks into narrow isolated spikes in both directions. The spikes are barely visible "
    "before 2020, appear as a cluster of downward spikes in 2020 reaching below minus one "
    "hundred and fifty, and from 2022 onward become a regular quarterly comb of upward spikes "
    "that grows steadily taller, the largest reaching about one hundred and fifty index "
    "points.",
)

# %% [markdown]
# <a id="5-construct--validate-helper"></a>
#
# ## 5. 构建与验证辅助函数
#
# 不同品种可以共用这套构建逻辑，因此值得将它封装成函数。封装时必须保留验证一节确立的按日对齐步骤：如果辅助函数仍然直接按原始时间戳连接数据，那么每用于一个品种，都会重现同样的错误。
#
# 这里只对 ES 应用该函数，因为磁盘上只有 ES 的单份合约数据。随书提供的 Databento 订阅对其余 29 个品种只提供预先构建的连续序列，因此没有可用于重建这些序列的单份合约数据。


# %%
def construct_and_validate(product: str, min_outright_price: float = MIN_OUTRIGHT_PRICE) -> dict:
    # 中文说明
    # 为一个品种构建未经调整的连续序列，并以数据商的序列为基准量化差异。
    """Build a raw continuous series for one product and score it against the vendor's."""
    individual = load_cme_futures(products=[product], frequency="hourly", continuous=False)
    fronts = identify_front_month(individual, min_outright_price=min_outright_price)
    continuous_raw = create_continuous_raw(individual, fronts)

    vendor = load_cme_futures(products=[product], tenors=[0], frequency="hourly", continuous=True)
    vendor_daily = (
        vendor.with_columns(pl.col("timestamp").dt.date().alias("date"))
        .group_by("date")
        .agg(pl.col("close").sort_by("timestamp").last().alias("vendor_close"))
    )
    ours_daily = continuous_raw.select(
        pl.col("timestamp").dt.date().alias("date"), pl.col("close").alias("our_close")
    )

    paired = ours_daily.join(vendor_daily, on="date", how="inner")
    diff = (paired["our_close"] - paired["vendor_close"]).abs()
    return {
        "product": product,
        "rows": len(continuous_raw),
        "contracts_used": continuous_raw["instrument_id"].n_unique(),
        "validation_days": len(paired),
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff_bps": float((diff / paired["vendor_close"]).mean() * 10_000),
    }


# %%
validation_summary = pl.DataFrame([construct_and_validate("ES", MIN_OUTRIGHT_PRICE)])
# 显示文字：自建序列与数据商序列的对照验证（ES）：
print("Construction-vs-vendor validation (ES):")
validation_summary

# %% [markdown]
# <a id="6-production-pipeline"></a>
#
# ## 6. 生产流程
#
# 上面的教学示例以单个品种演示了换月检测和价格调整方法。
# 生产环境采用以下流程：
#
# 1. **下载**：Databento 提供近月、次近月和第三近月已完成换月拼接的连续合约数据（小时级 OHLCV） -> `data/futures/market/continuous/hourly/`
# 2. **按交易时段聚合**：[`05_futures_session_aggregation`](05_futures_session_aggregation.ipynb) 为每根 K 线确定所属的 CME 交易日，并将小时 K 线聚合为日度 OHLCV -> `data/futures/market/continuous/daily/continuous_daily.parquet`
# 3. **加载**：`load_cme_futures()` 读取日度 Parquet 文件，供后续分析使用

# %% [markdown]
# ---
#
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **合约代码不能确定完整日期。** 合约定义文件仅用一位数字表示年份，因此 `ESM1` 表示年份以 1 结尾的 6 月合约，但代码并未指明是哪个年代。若解析器将年份补齐为两位数，就会把文件中的每份合约都归入错误的年代，并在同一行输出错误的年份和正确的到期日。交割月份可以从合约代码中解析出来，年份则必须从到期日列中读取，或像本笔记本所做的那样，从历史价格数据中推断。
#
# 2. **参数名称中的 K 线周期并不保证数据采用该周期。** `frequency="hourly"` 选择的是按合约采集的原始数据；对于单份合约，采集的是日线。数据表在 `rtype` 中注明了 K 线周期，时间戳之间的间隔也印证了这一点。由于验证取决于实际周期，本笔记本直接查询数据来确认。
#
# 3. **对齐 K 线是验证的关键。** 如果直接按时间戳连接我们的日度序列与数据商的小时序列，就会把一整个交易日与数据商午夜那一个小时配对，产生的差异比我们要研究的差异大一个数量级。这个结果从数字上看也完全说得通：对于几千点的指数，几十点的平均绝对差看起来像是构建方法不同所致的普通差异。先将数据商的小时数据聚合为 UTC 自然日收盘价，两个序列才具有可比性。
#
# 4. **对齐之后，除交接期外，两种方法构建的序列完全一致。** 从我们的换月日到旧合约最后交易日这一段时间之外，样本中的每一天，两个序列的价格都分毫不差；在这段时间内，两者采用不同合约的报价，相差一个跨期价差。所有差异都集中在这段时间。这个窗口是根据换月机制推导出来的，并非拟合而得，因此检验原本可能不通过。如果用未对齐的数据比较，检验就会失败，因为每天都有差异，换月日的差异也不比平常更大。
#
# 5. **在这段历史数据中，禁止切回旧合约的约束从未触发。** 本笔记本统计了该约束改变合约选择的天数，结果为零：在整个样本中，单按成交量选出的合约就已经只向后续月份切换。这项防护的成本很低，而成交较少的品种确实会在两份合约间反复切换，因此予以保留。不过，ES 换月日期之所以清晰，并非这项约束的功劳，本笔记本也不再作此归因。
#
# 6. **原始的单份合约数据中混有跨期价差合约。** CME 将跨期价差合约和单腿合约一同挂牌，前者按不同月份合约的价差交易，并非按指数点位交易。`MIN_OUTRIGHT_PRICE` 设定的价格下限可防止成交量大的跨期价差合约被选为近月合约；样本中就有报价为一位数负数的跨期价差记录。
#
# 7. **巴拿马法保留以美元计的盈亏，比率法保留百分比收益率；在十年的 ES 数据中，两种方法得出的期初价格相差很大。** 调整一节直接输出两种方法的数值，此处不再列举，因为每次延长历史序列，这两个数值都会变化。
#
# <a id="adjustment-method-selection"></a>
#
# ### 调整方法的选择
# | 使用场景 | 推荐方法 | 原因 |
# |----------|-------------------|--------|
# | 回测盈亏 | 巴拿马法（加法调整） | 换月时保留以美元计的盈亏 |
# | 统计分析 | 比率法 | 准确保留百分比收益率 |
# | 实盘交易 | 原始价格 + 头寸管理 | 在交易执行层处理换月 |
#
# <a id="next-steps"></a>
#
# ### 后续内容
#
# - **第 8 章**：基于连续序列构建持有收益与动量特征。
# - **第 16 章**：使用调整后的盈亏进行回测。
