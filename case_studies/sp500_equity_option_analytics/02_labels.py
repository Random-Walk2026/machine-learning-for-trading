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
# <a id="sp-500-equity--option-analytics-label-engineering"></a>
#
# # 标普 500 股票与期权分析：标签工程
#
# 策略从个股的上市期权中提取信号，实际持有的是股票，因此这里每个模型预测的都是股票的前瞻收益率。本笔记本构建计算该收益率所用的价格序列，明确用哪两个价格计算收益率，并检查每个有标签的观测行是否都在同一只证券内拥有完整的前瞻窗口。随后，我们衡量相邻窗口重叠时这些行包含多少独立信息，检验现有最简单的信号对标签已有多大预测力，最后为每个标签写出一个文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 利用反映拆股和股息的复权因子，以及公司更换股票代码后仍然沿用的标识符，将原始日线行情转换为可计算收益率的价格序列
# - 用策略实际可能成交的一对价格定义前瞻收益率，再用代码检查每个窗口是否完整且仅覆盖同一只证券
# - 从收益率推导涨跌标签，对无法计算收益率的行保留空值，避免凭空指定类别
# - 按标签结果揭晓的日期截断诊断窗口，而非按读取信号的日期截断，确保这里的所有度量都未使用留出集数据
# - 衡量一个未经处理的信号对标签的预测力，计算标准误时考虑相邻标签的前瞻窗口大部分重叠这一事实
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应章节、前置条件与输出文件
#
# 对应第 7 章第 7.2 节。本笔记本通过 `load_sp500_daily_bars()` 和 `load_sp500_options_surface()` 读取股票日线行情和期权曲面，两者的数据覆盖范围已在 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 中确认。同时读取 `config/setup.yaml`，其中声明了标签集、各标签的期限和缓冲期，以及留出集边界。每个已声明的标签都以单独的 Parquet 文件写入 `labels/`，并附有一个 `.digest.json` 配套文件。[`05_evaluation`](05_evaluation.ipynb) 读取主标签，依据它评估构造出的特征。各建模阶段读取训练所用的标签，`case_studies/utils/cv_window.py` 则读取每个文件自身的时间轴，据此划分模型训练和验证所用的折。

# %%
# 中文说明
# 标普 500 股票与期权分析 - 标签工程。
"""S&P 500 Equity + Option Analytics - Label Engineering."""

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_surface
from utils.artifact_specs import resolve_label_buffer, resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% [markdown]
# 股票日线行情和期权曲面均为经授权的数据摘录，覆盖这五年，因此默认设置使用全部数据。缩短窗口可减少运行时间，但 C 节计算历史波动率时可用的历史数据会减少，从 E 节起各项计算所用的开发窗口也会覆盖更少的年份。

# %% tags=["parameters"]
START_DATE = "2017-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签所需的全部参数都在 `config/setup.yaml` 中声明，并在此处绑定到变量。如果在单元格中手动输入期限或边界，就会为流水线其他环节从文件读取的值另建一份副本。只要修改其中一处，两者就会出现偏差。
#
# 这里用两个独立的键声明两个量，多数案例研究将两者设为相同值。**结果期限**是头寸的持有时间，决定用哪两个价格计算标签。**缓冲期**是前向滚动划分在训练折结束与随后验证折开始之间留出的间隔。由于评估使用纽约证券交易所的交易日历，这段间隔以交易日计。如果缓冲期短于结果期限，训练折末尾某行的结果就要等到相邻的验证窗口内才会揭晓。主标签的结果期限为五个交易日，缓冲期为十个交易日，是保持独立性所需间隔的两倍。每个变体的缓冲期则恰好等于其自身的结果期限。`resolve_label_horizon` 和 `resolve_label_buffer` 分别从对应的键读取这两个量，H 节为每个标签记录两者。

# %%
CASE_STUDY_ID = "sp500_equity_option_analytics"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"]["variants"]]
HORIZONS = {
    n: int(resolve_label_horizon(CASE_STUDY_ID, n, setup).rstrip("Dd")) for n in LABEL_NAMES
}
BUFFERS = {n: resolve_label_buffer(CASE_STUDY_ID, n, setup) for n in LABEL_NAMES}
DIRECTION_SOURCE = setup["labels"]["classification_eval_label"]
SCALED_LABEL = next(n for n in LABEL_NAMES if "risk_adj" in n)
PLAIN_RETURNS = [n for n in LABEL_NAMES if n.startswith("fwd_ret_") and n != SCALED_LABEL]
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
PERIODS_PER_YEAR = setup["evaluation"]["periods_per_year"]
ENTITY = "sec_id"
IV_COL = "iv_30_atm"
IV_LAG = int(setup["decision"]["iv_feature_lag"].split("_")[0])
RV_WINDOW = 20

# 显示文字：`{PRIMARY_LABEL}` 是主标签，所有后续阶段均默认使用它。各标签的设置如下：
print(f"{PRIMARY_LABEL} is the primary label, and every later stage defaults to it. Each label:")
for name in LABEL_NAMES:
    # 显示文字：`{name}` 的持有期为 `{HORIZONS[name]}` 个交易日，训练折在对应验证折开始前 `{int(BUFFERS[name].rstrip('Dd'))}` 个交易日结束
    print(
        f"  {name} is held {HORIZONS[name]} trading sessions, and a training fold ends "
        f"{int(BUFFERS[name].rstrip('Dd'))} sessions before its validation fold begins"
    )
# 显示文字：留出集始于 `{HOLDOUT_START}`，每个开发窗口都提前结束，提前的交易日数等于对应标签的期限，因此下文衡量的结果均在留出集开始前揭晓
print(
    f"The holdout opens {HOLDOUT_START}; each development window ends a label's own horizon of "
    f"sessions earlier, so nothing measured below resolves inside the holdout"
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 本案例的假设关注横截面，考察两个市场对同一家公司的看法有何分歧。期权市场为个股未来一个月各种可能结果的分布定价，股价则反映股票市场今天愿意为该股支付的价格。假设认为，可以按期权定价相对于股票后续实际走势的昂贵程度对个股排序，并在随后一周凭此排序获得收益。因此，标签是**股票**的前瞻收益率，而非任何期权的收益率：策略观察期权，持有股票。
#
# 决策频率由 `setup.yaml` 指定。策略在周五收盘时观察行情，期权指标相对该时点滞后一个交易日，因为每个交易日的曲面汇总以当天收盘为时间戳，最早只能在下一交易日据此行动。由此确定的投资组合在周一开盘时建仓。主标签的期限因此定为一个交易周。两周变体考察组合换仓频率减半后，同一信号是否仍能带来收益。这是在考察成本和换手，并未提出第二个假设。波动率缩放变体考察同一问题，但将目标值调整为可在波动率差异很大的个股之间比较。两个方向变体把一周和两周收益率预测改写为分类任务，供建模阶段的逻辑回归配置训练使用。
#
# 标签在每个交易日采样，而非仅在周五采样。这样一来，观测行数增至五倍，代价是相邻窗口彼此重叠。F 节将衡量这些行实际提供了多少独立观测。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 构建标签前的准备
#
# **这里记录的是原始成交价，直接据此算出的前瞻收益率并不代表持有者的实际收益率。** 每一行都包含当日实际成交的 `open` 和 `close`，以及累计复权因子 `adj_factor`。该因子使当日价格能与同一证券历史上的其他价格直接比较。拆股、并股、分拆和现金股息都会改变这个因子。价格乘以该因子后，在所得序列中，一股拆成四股不会被计作损失四分之三，股息也会计作持有人收到的款项，而非价格下跌。由于该因子同时反映股息和拆股，下文的标签衡量的是股票持有人的**总收益率**。
#
# 标签不得跨越的实体边界是**证券**，标识证券的列是 `sec_id`，而非股票代码。合并或分拆后，股票代码可能被重新分配，`adj_factor` 也会从新证券重新起算。因此，跨过这一变化的窗口会拿一家公司的价格与另一家公司的价格相比。下文统计了这份数据摘录中出现了多少次这种切换，其中大多数发生时序列并未中断，无法靠缺口察觉。
#
# `session` 为整个市场的交易日编号，C、D 和 F 节都按这个编号而非行数计数。一只股票停牌两周后复牌，停牌前后的两行仍然相邻，只有全市场的交易日索引才能显出中间的缺口。移位前不做资格筛选，因为一旦删除序列内部的行，移位就只会数剩下的行，期限便不再以交易日计，窗口也会悄然跨过被删掉的部分。下游的 `03_financial_features` 会依据各时点可得的信息筛选合格股票。
#
# **构建任何标签之前，先按 `setup.yaml::universe` 声明的范围限定股票池。** `eligibility_rule` 的值为 `sp500_with_options`。个股要符合这项规则，期权曲面汇总中就必须有它的记录：策略根据期权信息给股票排序，因此没有上市期权的股票无论流动性多好，都不在候选之列。股票日线数据摘录覆盖的范围更广，加载函数虽接受 `symbols=` 参数，此前却没有任何调用传入它。如果不限定范围，下文的每项统计和每个标签文件都会包含策略根本不可能持有的股票。
#
# 股票名单直接从期权曲面提取，无需手工录入。随后，逐只对照股票日线行情检查，因为能参与排序的股票也必须有可供成交的价格。
#
# **股票名单从整份数据摘录提取，而非仅从指定窗口提取**，因为哪些股票有上市期权是数据集本身的属性。如果只按 `START_DATE` 之后的数据生成名单，就会漏掉所有尚未上市的标的，股票池范围也会随一个本笔记本明确允许调整的参数而变化。
#
# **股票数量取决于实际使用的数据摘录，因此这里只报告数量，不对数量作断言。** `universe.n_assets` 描述的是生产数据集，而持续集成（CI）使用的精简摘录本来就只收录少数几只股票。如果断言数量必须相符，检查会因为样本小而失败，即使数据完全正确。`tests/test_eoa_universe_roster.py` 用生产数据核对声明值，只有在生产数据上，这项比较才有意义。
#
# 交易日网格取自**未经股票池筛选**的数据摘录，因为交易日由整个市场决定，而非由股票池决定，标签期限也按这一网格计数。

# %%
full_surface = load_sp500_options_surface()
full_bars = load_sp500_daily_bars()
ROSTER = sorted(full_surface["symbol"].unique().to_list())

assert ROSTER, "the option-surface extract carries no names to rank"
priced = set(full_bars["symbol"].unique().to_list())
assert not set(ROSTER) - priced, f"no share bars for {sorted(set(ROSTER) - priced)}"
outside = sorted(priced - set(ROSTER))

window = pl.col("timestamp").is_between(
    pl.lit(START_DATE).str.to_date(), pl.lit(END_DATE).str.to_date()
)
surface = full_surface.filter(window)
extract = full_bars.filter(window)

sessions = extract.select("timestamp").unique().sort("timestamp").with_row_index("session")
sessions = sessions.with_columns(pl.col("session").cast(pl.Int64))
bars = extract.filter(pl.col("symbol").is_in(ROSTER))
prices = (
    bars.join(sessions, on="timestamp")
    .with_columns(
        (pl.col("open") * pl.col("adj_factor")).alias("adj_open"),
        (pl.col("close") * pl.col("adj_factor")).alias("adj_close"),
    )
    .sort([ENTITY, "session"])
)

# 每个标签的 `inputs`：缺少它，就无法辨别重新运行时是否使用了更新下载的数据。该摘要根据限定股票池后的面板计算，因为标签实际就是根据这个面板构建的。
PRICE_COLS = ["symbol", "sec_id", "timestamp", "open", "close", "adj_factor"]
MARKET_DATA_DIGEST = value_digest(bars, PRICE_COLS)
print(f"market_data digest: {MARKET_DATA_DIGEST}")
DECLARED = setup["universe"]["n_assets"]
against = (
    "as universe.n_assets declares"
    if len(ROSTER) == DECLARED
    else f"a reduced extract; universe.n_assets declares {DECLARED}"
)
# 显示文字：股票池中有 `{len(ROSTER)}` 只有期权曲面的股票（`{against}`），另有 `{len(outside)}` 只股票虽有价格但无期权曲面，已排除（`{', '.join(outside)}`）
print(
    f"Universe {len(ROSTER)} names with an option surface ({against}); "
    f"{len(outside)} priced names carry no surface and are excluded ({', '.join(outside)})"
)

pairs = prices.select("symbol", ENTITY).unique()
shared = {
    key: pairs.group_by(key).len().filter(pl.col("len") > 1).height for key in ("symbol", ENTITY)
}
moves = (
    prices.sort(["symbol", "session"])
    .with_columns(
        (pl.col(ENTITY) != pl.col(ENTITY).shift(1).over("symbol")).alias("_moved"),
        pl.col("session").diff().over("symbol").alias("_gap"),
    )
    .filter(pl.col("_moved") & pl.col("_gap").is_not_null())
)

# 显示文字：`{prices['symbol'].n_unique()}` 个股票代码，覆盖 `{sessions.height:,}` 个交易日
print(f"{prices['symbol'].n_unique()} tickers over {sessions.height:,} sessions")
# 显示文字：共 `{prices.height:,}` 条个股交易日记录，涉及 `{prices[ENTITY].n_unique()}` 只证券
print(f"{prices.height:,} name-sessions in {prices[ENTITY].n_unique()} securities")
# 显示文字：`{shared['symbol']}` 个股票代码对应多只证券，`{shared[ENTITY]}` 只证券曾以多个股票代码交易。紧接着在下一交易日发生的证券切换有 `{moves.filter(pl.col('_gap') == 1).height}` 次，切换总数为 `{moves.height}` 次
print(
    f"{shared['symbol']} tickers cover more than one security and {shared[ENTITY]} securities "
    f"trade under more than one ticker; {moves.filter(pl.col('_gap') == 1).height} of "
    f"{moves.height} changeovers land on the very next session"
)

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构建
#
# 两个期限采用同一套成交约定，只需定义一次：
#
# $$r^{(h)}_{i,t} = \frac{C_{i,t+h}}{O_{i,t+1}} - 1$$
#
# 其中，$O$ 和 $C$ 分别是证券 $i$ 的复权开盘价和复权收盘价，$t+h$ 表示向后数 $h$ 个**交易日**。策略在 $t$ 收盘时读取信号，在下一交易日开盘时建仓，并在信号发出后第 $h$ 个交易日收盘时平仓。这是 `setup.yaml` 在 `decision` 中声明的约定。这里有意区别于第 7.2 节的收盘到收盘形式：以 $t$ 的收盘价为起点，会把信号出现到首次可成交价格之间的隔夜涨跌也计入策略收益。
#
# 库中的 `fixed_time_horizon_labels` 无法表达这一约定：它以 $t$ 时点的价格为分母，且分子取自同一列，而这里分子是收盘价，分母是开盘价。因此，下文直接写出构建过程，并沿用库原本会采用的规则：只有窗口内每个价格都存在，且窗口两端恰好相隔 $h$ 个交易日，窗口才有效。
#
# 在完整序列上计算三个辅助列，因为只有在删行前计算，它们才具有预期含义：`from_end` 表示当前行距该证券最后一个交易日有多远，`session` 是全市场的交易日索引，第三列是单个交易日的收益率，用于计算缩放标签所需的历史波动率。


# %%
def forward_return(df: pl.DataFrame, horizon: int, name: str) -> pl.DataFrame:
    # 中文说明
    # 从下一交易日开盘到第 `horizon` 个交易日收盘的收益率，窗口不完整时为空值。
    """Next-open-to-close return over `horizon` sessions, null unless the window is complete."""
    entry = pl.col("adj_open").shift(-1).over(ENTITY)
    exit_price = pl.col("adj_close").shift(-horizon).over(ENTITY)
    spans_horizon = pl.col("session").shift(-horizon).over(ENTITY) - pl.col("session") == horizon
    return df.with_columns(
        pl.when(spans_horizon & (entry > 0) & (exit_price > 0))
        .then(exit_price / entry - 1)
        .alias(name)
    )


ONE_SESSION = pl.col("session").diff().over(ENTITY) == 1
labels_df = prices.with_columns(
    (pl.len().over(ENTITY) - 1 - pl.int_range(pl.len()).over(ENTITY)).alias("from_end"),
    pl.when(ONE_SESSION).then(pl.col("adj_close").pct_change().over(ENTITY)).alias("_daily_ret"),
)
for label_name in PLAIN_RETURNS:
    labels_df = forward_return(labels_df, HORIZONS[label_name], label_name)

# %% [markdown]
# 缩放变体将周收益率除以过去二十个交易日（约一个交易月）的已实现波动率，年化时使用 `setup.yaml` 声明的每年交易日数。这样，走势平稳的公用事业股与半导体股即使一周都上涨百分之五，目标值也会不同。对分母有两重保护。只有相邻两个交易日之间的收益率才是日收益率，因此，只要该证券前一个交易日没有交易，当日收益率就为空值。滚动窗口会一直保持空值，直到积累满一个月的连续收益率，以免跳过缺口、把前后两段当成连续数据。如果证券在整个回看期内价格毫无变化，比值便无定义。此时保留空值，因为给分母设置一个常数下限会得到一个极大的数值。
#
# 方向变体取决于对应收益率的正负，`setup.yaml::labels.classification_eval_label` 指定各变体依据哪项收益率。**本单元格的关键在于外层 `when` 的保护条件。** 在 Polars 中，空值谓词不为真，因此 `when(ret > 0).then(1).otherwise(0)` 会在收益率为空的每一行明确写入零，包括每只证券最后一周根本没有前瞻窗口的所有行。事后无法再按空值剔除这些行，因为它们已有数值，只是值错了。

# %%
trailing_rv = pl.col("_daily_ret").rolling_std(RV_WINDOW).over(ENTITY) * PERIODS_PER_YEAR**0.5
labels_df = labels_df.with_columns(trailing_rv.alias("_trailing_rv"))
labels_df = labels_df.with_columns(
    pl.when(pl.col("_trailing_rv") > 0)
    .then(pl.col(PRIMARY_LABEL) / pl.col("_trailing_rv"))
    .alias(SCALED_LABEL)
)
for label_name, source in DIRECTION_SOURCE.items():
    sign = pl.when(pl.col(source).is_not_null()).then((pl.col(source) > 0).cast(pl.Int32))
    labels_df = labels_df.with_columns(sign.alias(label_name))

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 移位操作总会返回某个结果，问题是它返回的是否确实是标签要衡量的量。下面每项条件即使未满足，也可能不会报错，并留下看似合理的数字，因此逐项用断言检验。
#
# 第二条断言做的是完整的行数核对，而非仅检查一个界限。每个无标签行必须且只能归于一个原因：位于该证券序列的末尾、窗口两端之间有缺口，或某一端缺少价格。各类行数与有标签行数相加，必须等于数据框的总行数。若标签跨越证券边界，或短期限标签被较长期限标签的空值范围遮蔽，这一等式就不再成立。
#
# 第三条断言为有标签窗口的日历跨度设置上限，用日历来核验交易日计数，避免用计数验证它自身。按每周五个交易日计算，$h$ 个交易日约跨越 $7h/5$ 个日历日，再为交易所节假日预留一周。如果某只证券停牌一年后复牌，跨过停牌期的窗口会远远超过任何节假日安排所能解释的跨度。

# %%
for label_name in [*PLAIN_RETURNS, SCALED_LABEL]:
    horizon = HORIZONS[label_name]
    checked = labels_df.with_columns(
        (pl.col("timestamp").shift(-horizon).over(ENTITY) - pl.col("timestamp"))
        .dt.total_days()
        .alias("_span")
    )
    tail = pl.col("from_end") < horizon
    holed = pl.col("session").shift(-horizon).over(ENTITY) - pl.col("session") != horizon
    unfilled = ~tail & ~holed & pl.col(label_name).is_null()
    warm_up = unfilled & pl.col(PRIMARY_LABEL).is_not_null() & (label_name == SCALED_LABEL)
    causes = {"no forward window": tail, "a hole in the window": ~tail & holed}
    causes |= {"no trailing volatility yet": warm_up, "a missing price": unfilled & ~warm_up}
    labelled = checked.drop_nulls(label_name)

    # 1. 前瞻窗口不完整时，标签必须为空，不能有数值。
    assert checked.filter(tail)[label_name].null_count() == checked.filter(tail).height
    # 2. 有标签行数加上按原因统计的无标签行数，必须涵盖全部行，每个无标签行只归入一个原因。
    counts = {cause: checked.filter(cond).height for cause, cond in causes.items()}
    assert labelled.height + sum(counts.values()) == checked.height, (label_name, counts)
    # 3. 任何有标签窗口的日历跨度都不能超过仅靠节假日便能解释的范围。
    tolerance = -(-horizon * 7 // 5) + 7
    assert labelled.filter(pl.col("_span") > tolerance).height == 0, label_name
    unlabelled = ", ".join(f"{n:,} with {cause}" for cause, n in counts.items() if n)
    # 显示文字：`{label_name}`：`{labelled.height:,}` 行有标签，最大跨度 `{labelled['_span'].max()}` 天，容许上限 `{tolerance}` 天；无标签行 `{unlabelled}`
    print(
        f"{label_name}: {labelled.height:,} labelled, spans up to {labelled['_span'].max()}d "
        f"against a {tolerance}d tolerance; unlabelled {unlabelled}"
    )

# 4. 不能从空值收益率生成方向标签。
for label_name, source in DIRECTION_SOURCE.items():
    fabricated = labels_df.filter(pl.col(source).is_null() & pl.col(label_name).is_not_null())
    assert fabricated.height == 0, (label_name, fabricated.height)
    # 显示文字：`{label_name}`：由 `{source}` 的正负确定，凡 `{source}` 为空之处均为空值
    print(f"{label_name}: the sign of {source}, and null wherever {source} is")

# %% [markdown]
# 下图中的位置零代表每只证券的最后一个交易日。从序列末尾往前数，非空率必须恰好在最后 `horizon` 个位置为零，在更早的位置保持平稳。每个方向标签的非空率也必须在其来源收益率下降的同一位置下降。仅看有效行的总数，无法发现这里能查出的两类错误：末尾若被明确填成零，看起来会全部有效；短期限标签若被较长期限标签的空值范围遮蔽，统计出的就会是较长期限标签的有效行数。该图只检查哪些行为空，从不读取标签的具体数值，因此覆盖整份数据摘录，而 E 至 G 节仅使用开发窗口。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(n).is_not_null().mean().alias(n) for n in LABEL_NAMES])
    .sort("from_end")
)
family = {5: COLORS["blue"], 10: COLORS["amber"]}
styles = {n: dict(lw=1.8, color=family[HORIZONS[n]]) for n in LABEL_NAMES}
styles |= {n: dict(marker="o", ms=7, mfc="none", ls="none", **styles[n]) for n in DIRECTION_SOURCE}
styles[SCALED_LABEL] = dict(lw=1.4, ls="--", color=COLORS["copper"])

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for label_name in LABEL_NAMES:
    ax.plot(profile["from_end"], profile[label_name], label=label_name, **styles[label_name])
for horizon, colour in family.items():
    ax.axvline(horizon - 0.5, color=colour, linestyle=":", lw=1)
# 显示文字：距各证券自身序列末尾的交易日数
ax.set_xlabel("Sessions from the end of each security's own series")
# 显示文字：标签非空的证券占比
ax.set_ylabel("Share of securities with a non-null label")
ax.set_ylim(-0.05, 1.15)
# 显示文字：每个标签在序列末尾留空的交易日数恰好等于自身期限
# 显示文字：点线标出各标签的期限；若末尾填入虚构值，曲线将水平穿过相应的点线
add_message_title(
    ax,
    "Every label nulls exactly its own horizon of trailing sessions",
    subtitle="Dotted lines mark each horizon; a fabricated tail would sit flat across it",
)
ax.legend(loc="center left", frameon=False, fontsize=8)
# 显示文字：各标签的非空率，按距证券序列末尾的位置展示。
show_with_alt(fig, "Non-null rate of each label by position from the end of a security's series.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准率
#
# 每个标签的数值尺度如何？在不同个股和不同市场状态下，相同数值的含义是否一致？从本节到 G 节，所有计算都只使用开发窗口。窗口按每个标签的结果**已知**的日期截断，而非按读取信号的日期截断。留出集开始前不久观测到的一行，其结果仍可能在留出期内才揭晓，因此按观测日期筛选会使诊断包含留出集的结果。各标签的期限不同，因而要按各自的终点截断。标签文件仍保留所有行：截断只限定本笔记本检查的数据范围，不影响写入范围。

# %%
dev = {
    name: labels_df.with_columns(
        pl.col("timestamp").shift(-horizon).over(ENTITY).alias("_label_end")
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls(name)
    for name, horizon in HORIZONS.items()
}
for label_name, frame in dev.items():
    # 显示文字：`{label_name}`：开发窗口共有 `{frame.height:,}` 行，观测日期截至 `{frame['timestamp'].max()}`
    print(f"{label_name}: {frame.height:,} development rows through {frame['timestamp'].max()}")

# %% [markdown]
# 两个收益率标签绘在同一坐标系中，使用相同的分箱，计数轴采用对数刻度。宽度由两个离散程度统计量给出，图中要检验的是分布形状：延长期限增加的不只是尾部的观测，分布主体各处的观测也随之增多。横轴范围关于零对称，比任一标签的实际取值范围都窄，超出范围的行不在图中绘制，其数量在下方报告。

# %%
bins = np.linspace(-0.15, 0.15, 81)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
hist_styles = (dict(color=COLORS["amber"]), dict(color=COLORS["blue"], histtype="step", lw=2))
for label_name, style in zip(PLAIN_RETURNS[::-1], hist_styles, strict=True):
    series = dev[label_name][label_name]
    ax.hist(series.to_numpy(), bins=bins, label=f"{label_name}, std {series.std():.3f}", **style)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
# 显示文字：按复权股价计算的前瞻总收益率
ax.set_xlabel("Forward total return on the adjusted share price")
# 显示文字：各分箱的行数（对数刻度）
ax.set_ylabel("Rows per bin, log scale")
# 显示文字：延长期限后，不仅尾部，整个分布主体的观测也随之增多
# 显示文字：开发窗口内使用相同分箱，超出横轴范围的行数见下方
add_message_title(
    ax,
    "The longer horizon adds mass across the whole body, not only the tails",
    subtitle="Identical bins, development window; rows beyond the axis are counted below",
)
ax.legend(loc="upper left", frameon=False)
# 显示文字：两个前瞻收益率标签的直方图，采用相同分箱，计数以对数刻度显示。
show_with_alt(fig, "Histograms of the two forward-return labels on identical bins, log counts.")

for label_name in [*PLAIN_RETURNS, SCALED_LABEL]:
    series, on_axis = dev[label_name][label_name], label_name != SCALED_LABEL
    beyond = f", {int((series.abs() > bins[-1]).sum()):,} rows beyond the axis" if on_axis else ""
    # 显示文字：`{label_name}`：标准差 `{series.std():.5f}`，峰度 `{series.kurtosis():.2f}``{beyond}`
    print(f"{label_name}: std {series.std():.5f}, kurtosis {series.kurtosis():.2f}{beyond}")
short, long_ = (dev[n][n].std() for n in PLAIN_RETURNS)
root_h = (HORIZONS[PLAIN_RETURNS[1]] / PRIMARY_HORIZON) ** 0.5
# 显示文字：实际宽度比为 `{long_ / short:.2f}`，按期限平方根缩放得到的宽度比为 `{root_h:.2f}`
print(f"width ratio {long_ / short:.2f} against {root_h:.2f} under square-root-of-horizon scaling")

# %% [markdown]
# 缩放变体使用不同的尺度，表示收益率是个股自身波动率的多少倍，因此没有绘在上面的收益率轴上，而是单独输出其分布宽度。除以波动率的作用可以从峰度看出：一周上涨百分之五，对一只股票可能很寻常，对另一只却可能是极端表现。若不经缩放便将它们合并，波动最大股票的普通周收益率就会落在模型视为目标极值的区域。

# %% [markdown]
# 第 7.2 节要求跟踪基准率随时间的变化。对于在横截面上排序的连续标签，需要保持稳定的是模型排序时面对的横截面离散程度。如果离散程度不稳定，同样的秩相关系数就会对应不同的收益。计算时，先求每个交易日个股之间的标准差，再取全年各交易日的平均值。如果把一年内所有个股交易日观测合在一起求一个标准差，就会把市场均值在不同交易日之间的波动与同一交易日个股之间的离散程度混在一起，而排序模型只按后者评估。对于方向标签，对应的问题是正类行所占的比例，它是设定分类器阈值时的参照。


# %%
def annual_profile(name: str) -> pl.DataFrame:
    # 中文说明
    # 按年统计：收益率标签取各交易日横截面标准差的年内均值，方向标签取正类占比。
    """Per year: the spread across names on a session for a return, the positive share for a sign."""
    frame = dev[name].with_columns(pl.col("timestamp").dt.year().alias("year"))
    if name in DIRECTION_SOURCE:
        return frame.group_by("year").agg(pl.col(name).mean().alias("value")).sort("year")
    return (
        frame.group_by("timestamp", "year")
        .agg(pl.col(name).std().alias("value"))
        .group_by("year")
        .agg(pl.col("value").mean())
        .sort("year")
    )


annual = {n: annual_profile(n) for n in [*PLAIN_RETURNS, *DIRECTION_SOURCE]}

# %% [markdown]
# 两幅子图共用年份轴，便于在两图中找到同一市场状态。右图的虚线表示两类各占一半。此时，在模型介入之前，仅凭方向标签的类别比例无法获得任何预测信息。由于实际占比非常接近参照值，纵轴不宜从零起画，因此图中用折线与参照线直接对照。如果使用柱状图，比较就要依赖柱形的基线。

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"], layout="tight")
for offset, name in zip((-0.2, 0.2), PLAIN_RETURNS, strict=True):
    table = annual[name]
    axes[0].bar(
        table["year"] + offset, table["value"], 0.4, color=family[HORIZONS[name]], label=name
    )
for name in DIRECTION_SOURCE:
    table = annual[name]
    axes[1].plot(
        table["year"], table["value"], "o-", ms=4, color=family[HORIZONS[name]], label=name
    )
axes[1].axhline(0.5, color=COLORS["neutral"], linestyle="--", lw=0.8)
axes[1].set_ylim(0.45, 0.65)
# 显示文字：个股横截面标准差的交易日均值
axes[0].set_ylabel("Cross-name spread, mean over sessions")
# 显示文字：正类行占比
axes[1].set_ylabel("Share of rows in the positive class")
for ax, loc in zip(axes, ("upper left", "lower left"), strict=True):
    ax.set_xticks(annual[PRIMARY_LABEL]["year"].to_list())
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(loc=loc, frameon=False, fontsize=8)
# 显示文字：横截面离散程度和正类占比都随时间变化
# 显示文字：开发窗口内的统计，虚线表示两类各占一半
add_message_title(
    axes[0],
    "Neither the spread nor the positive-class share holds still",
    subtitle="Development window; the dashed line marks an even split",
)
fig.tight_layout()
# 显示文字：各标签的年度个股横截面离散程度和年度正类占比。
show_with_alt(fig, "Annual cross-name dispersion and annual positive-class share, by label.")

for label_name, table in annual.items():
    peak, low = (table.sort("value", descending=d).row(0, named=True) for d in (True, False))
    # 显示文字：`{label_name}`：由 `{low['year']}` 年的 `{low['value']:.4f}` 升至 `{peak['year']}` 年的 `{peak['value']:.4f}`
    print(
        f"{label_name}: {low['value']:.4f} in {low['year']} rising to {peak['value']:.4f} in {peak['year']}"
    )

# %% [markdown] tags=["results"]
# 在开发窗口内，一周标签的标准差为 0.04697，两周标签为 0.06540，两者之比为 1.39，按期限平方根缩放推算的比值为 1.41。将一周标签除以各股自身的历史波动率后，峰度从 16.48 降至 7.16。离散程度和基准率都不稳定：一周标签的日度个股横截面标准差从 2017 年的 0.0285 到 2020 年的 0.0476，周收益率为正的比例从 2018 年的 0.5070 到 2019 年的 0.5783。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 窗口重叠与有效样本量
#
# 对跨多个交易日的标签逐日采样，会使相邻两行的前瞻窗口大部分重叠，因此总行数会夸大独立证据的数量。以下用两种不同单位来衡量这一影响：一是重叠效应衰减得有多快，二是计入重叠后这些行相当于多少个独立观测。`effective_sample_size` 对每只证券分别应用第 7.2 节的平均唯一性加权法，因为并发程度取决于同一只证券自身的窗口如何重叠。
#
# 这两项度量都按构建标签时所用的交易日网格 `session` 计数，而非按开发数据框中保留下来的行的位置计数。忽略个股交易序列中的缺口，会把毫无重叠的窗口配成一对，从而高估重叠程度。

# %%
max_lag = max(HORIZONS.values()) + 4
acf = {
    name: panel_autocorrelation(
        dev[name], name, max_lag=max_lag, bar_col="session", entity_col=ENTITY
    )
    for name in PLAIN_RETURNS
}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, max_lag + 1)
for label_name in PLAIN_RETURNS:
    colour = family[HORIZONS[label_name]]
    ax.plot(lags, acf[label_name], "o-", ms=3, c=colour, lw=1.8, label=label_name)
    ax.axvline(HORIZONS[label_name], color=colour, linestyle=":", lw=1.5)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
# 显示文字：滞后期（交易日）
ax.set_xlabel("Lag in trading sessions")
# 显示文字：面板自相关系数
ax.set_ylabel("Panel autocorrelation")
# 显示文字：当滞后期达到标签自身的期限时，其窗口重叠衰减至零
# 显示文字：点线标出各标签的期限，超过相应期限后仍存在的相关性并非来自窗口重叠
add_message_title(
    ax,
    "The overlap in each label decays to zero at its own horizon",
    subtitle="Dotted lines mark each horizon; what remains past one is not overlap",
)
ax.legend(loc="upper right", frameon=False)
# 显示文字：两个收益率标签的面板自相关系数随滞后交易日数的变化。
show_with_alt(fig, "Panel autocorrelation of both return labels against lag in trading sessions.")

# %% [markdown]
# 第二项度量将同样的重叠程度折算为行数。平均唯一性按每行前瞻窗口中未被同期其他标签覆盖的份额赋予该行权重，这些权重之和就是整个数据框相当的独立观测数。期限为 h 的标签用到窗口内实现的 h 个收益率，晚一个交易日的相邻标签与它共享其中 h-1 个，因此平均唯一性趋近于 1/h。下文给出的有效样本量占总行数的比值也趋近于这一数值。

# %%
for label_name, horizon in HORIZONS.items():
    n_rows, n_eff = effective_sample_size(
        dev[label_name], horizon=horizon, bar_col="session", entity_col=ENTITY
    )
    # 显示文字：`{label_name}`：N=`{n_rows:,}`，N_eff=`{n_eff:,.0f}`，比值为 `{n_eff / n_rows:.4f}`，如此充分重叠的窗口对应的理论比值为 `{1 / horizon:.4f}`
    print(
        f"{label_name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / horizon:.4f} for windows overlapping this fully"
    )
for label_name in PLAIN_RETURNS:
    decay, horizon = acf[label_name], HORIZONS[label_name]
    # 显示文字：`{label_name}`：滞后一个交易日时自相关系数为 `{decay[0]:.3f}`，滞后 `{horizon}` 个交易日时为 `{decay[horizon - 1]:.3f}`
    print(
        f"{label_name}: autocorrelation {decay[0]:.3f} at lag one, {decay[horizon - 1]:.3f} at lag {horizon}"
    )

# %% [markdown] tags=["results"]
# 周度标签在开发窗口内的 503,079 行相当于 101,099 个有效观测，比率为 0.2010，五个交易日的窗口按日充分重叠时的理论值为 0.2000。双周标签的 500,062 行相当于 50,548 个有效观测，比率为 0.1011，理论值为 0.1000。两个比率都略高于各自的参考值，因为证券停止交易会使窗口重叠提前结束。周度标签的面板自相关从滞后一个交易日时的 0.772 降至滞后五个交易日时的 -0.051，双周标签则从滞后一个交易日时的 0.891 降至滞后十个交易日时的 0.005。每折所需的隔离间隔取决于前瞻窗口本身，与这些观测数无关。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 特征需要超越的基线
#
# 在开发窗口内，只用一个未经特征工程处理的信号对照主标签进行评估。这个信号是三十天期平值隐含波动率，[`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 已衡量过它的持续性。按 `setup.yaml::decision.iv_feature_lag` 的设定滞后一个交易日后，直接使用原值。`03_financial_features` 中所有期权衍生特征都由这个量构造，因此它是这些特征需要超越的基线。先衡量基线，再构造特征，之后才能判断是否有所改进。
#
# 滞后一期指同一证券在市场日历上回溯一个交易日，并非在期权曲面数据中回溯一行。曲面的覆盖范围按月周期性波动。在覆盖较窄的那些周里，一只股票的上一条报价可能已是两周前的数据。如果直接沿曲面数据行移位，就会把两周前的波动率当成昨天的波动率交给模型。先把曲面数据连接到稠密的价格面板上，缺少报价的交易日就会显示为空值，随后由保护条件将其剔除。
#
# 信息系数的计算方法是先求每个交易日的横截面秩相关系数，再对各日取平均。排名模型正是按这个量评分的。如果把所有股票在所有交易日的观测混在一起，就会把横截面关系与时间序列关系混为一谈。计算标准误之前，要先将序列恢复为时间顺序，因为该标准误的计算用到了不同交易日之间的相关性。
#
# 仅凭几只股票算出的相关性只是噪声，因此只有当日有报价的股票数达到最低要求时，才对该交易日评分。门槛取每日横截面股票数中位数的一半，而非固定只数，这样即使股票池规模不同，门槛的含义也相同。未达门槛的交易日不纳入统计，下方输出的是窗口内实际参与评分的交易日数。标准误采用 HAC 调整，因为逐日相关系数序列也受到标签窗口重叠的影响，而朴素统计量会把同一周收益所涉及的连续五个交易日当成五份独立证据。

# %%
signal_panel = (
    prices.select("timestamp", "symbol", ENTITY, "session")
    .join(surface.select("timestamp", "symbol", IV_COL), on=["timestamp", "symbol"], how="left")
    .sort([ENTITY, "session"])
    .with_columns(
        pl.when(ONE_SESSION).then(pl.col(IV_COL).shift(IV_LAG).over(ENTITY)).alias("signal")
    )
    .drop_nulls("signal")
)
baseline = dev[PRIMARY_LABEL].join(
    signal_panel.select("timestamp", "symbol", "signal"), on=["timestamp", "symbol"], how="inner"
)
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="signal",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 打乱时间顺序后计算的 HAC 自协方差没有意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=PRIMARY_HORIZON)

# 显示文字：基线：将 `{IV_COL}` 滞后 `{IV_LAG}` 个交易日后对照 `{PRIMARY_LABEL}` 评分，共 `{baseline.height:,}` 行，横截面至少需有 `{min_obs}` 只股票
#   参与评分的交易日为 `{stats['n_periods']:,}` 个，窗口内共有 `{ic.height:,}` 个，平均 IC 为 `{stats['mean_ic']:.4f}`
#   HAC t 统计量为 `{stats['t_stat']:.2f}`，采用 `{stats['effective_lags']}` 个 Bartlett 滞后项，朴素 t 统计量为 `{stats['naive_t_stat']:.2f}`，p 值为 `{stats['p_value']:.3g}`
print(
    f"Baseline: {IV_COL} lagged {IV_LAG} session against {PRIMARY_LABEL}, "
    f"{baseline.height:,} rows, minimum cross-section {min_obs} names\n"
    f"  sessions scored {stats['n_periods']:,} of the {ic.height:,} in the window, "
    f"mean IC {stats['mean_ic']:.4f}\n"
    f"  HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 滞后的平值隐含波动率与周度标签之间的平均信息系数为 -0.0072。开发窗口共有 1,001 个交易日，每天都有至少 130 只股票有报价，达到了横截面的最低要求，因此全部 1,001 个交易日都参与评分。按朴素标准误计算，t 统计量为 -0.93。Newey-West 规则在这里选取了 6 个滞后项，多于单按标签期限所需的四个。HAC 调整后的 t 统计量为 -0.50，p 值为 0.614。特征需要超越的基线就是这个平均 IC，现有数据无法证明它异于零，因此它的正负号也没有解释意义。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 输出文件与审计记录
#
# 笔记本在每个标签文件旁另写一个小型 JSON 文件 `<label>.digest.json`，以便下游环节判断当前读取的标签值是否仍与该环节构建时所用的值一致。核对依靠**摘要**，即根据文件中的值计算出的短哈希值。只要任一值改变，摘要就会改变，重新写入相同的值则会得到相同的摘要。这个配套文件记录了摘要、行数、各列、键列、写入文件的笔记本，以及构造标签所用价格数据的摘要。最后一项将标签与特定版本的数据关联起来。缺少它，就无法区分重新运行时用的是更新后下载的数据还是原先的同一份数据。
#
# `timestamp` 和 `symbol` 组成联合键，所有下游文件都按这两个字段连接。`sec_id` 标识构造标签时所限定的证券实体，该字段不写入文件。
#
# `case_studies/utils/cv_window.py` 根据 `config/setup.yaml` 和这里写出的标签 parquet 文件的时间线，为每个标签分别划分模型训练所用的折。因此，哪些行写入这些文件，决定了各折的边界落在哪里。

# %%
KEYS = ["timestamp", "symbol"]
for label_name in LABEL_NAMES:
    record = write_artifact(
        labels_df.select([*KEYS, label_name]).drop_nulls(),
        LABELS_DIR / f"{label_name}.parquet",
        keys=KEYS,
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    # 显示文字：`{label_name}`.parquet：`{record['n_rows']:,}` 行，摘要为 `{record['digest']}`
    print(f"{label_name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 第 7.2 节要求在完成标签定义时生成这份记录，每个标签一行，直接从上面计算出的值生成，无需手工填写。本案例分别设定标签期限和缓冲期，因此也将两者分开输出。

# %%
readers = {
    PRIMARY_LABEL: "05_evaluation.py, which scores the features against it, and the model stages"
}
# 显示文字：标签审计记录
print("\nLabel audit record")
for label_name, horizon in HORIZONS.items():
    frame, source = dev[label_name], DIRECTION_SOURCE.get(label_name)
    anchor = f"the sign of {source}" if source else "the adjusted open of the session after t"
    buffer_sessions = int(BUFFERS[label_name].rstrip("Dd"))
    # 显示文字：`{label_name}`
    #   锚点         `{anchor}`
    #   期限         `{horizon}` 个交易日，对应的折间缓冲期为 `{buffer_sessions}` 个交易日
    #   结果确定时点 固定为 t+`{horizon}` 日收盘时，日线数据无需裁定先后顺序
    #   重叠         相邻行共享 `{horizon - 1}` 个交易日
    #   基准率       均值 `{frame[label_name].mean():+.5f}`，标准差 `{frame[label_name].std():.5f}`
    #   使用环节     `{readers.get(label_name, 'the model stages, as a variant')}`
    print(
        f"\n{label_name}\n  anchor       {anchor}"
        f"\n  horizon      {horizon} trading sessions, against a {buffer_sessions}-session fold buffer"
        f"\n  resolution   fixed at the close of t+{horizon}; daily bars need no tie-break"
        f"\n  overlap      {horizon - 1} sessions shared by consecutive rows"
        f"\n  base rate    mean {frame[label_name].mean():+.5f}, std {frame[label_name].std():.5f}"
        f"\n  consumed by  {readers.get(label_name, 'the model stages, as a variant')}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签的取值与应有的覆盖范围
#
# 前几节逐一核对每个标签是否符合自身定义：方向是否与收益率的符号一致，源数据为空时是否凭空生成了值，序列末尾的交易日是否按要求留空。本节转而检查文件本身，回答两个问题。
#
# 第一个问题是各标签的分布如何：空值占多少，恰好为零的值占多少，极端值离分布主体有多远。大量取值集中在零，对收益率标签意味着异常，对类别均衡的方向标签却符合预期。因此检查程序报告具体比例，由本笔记本根据标签类型加以判断。
#
# 第二个问题是覆盖率，其分母必须独立于标签本身。**参照数据是 `bars`**，其中包含名单内每只证券实际交易的每个交易日。原则上，这些观测都有可能算出前瞻收益率。如果把一个标签与其余标签的并集比较，五个标签同时缺失的交易日就会被漏掉。与价格面板比较则能发现这些缺失。
#
# 单凭百分比无法下结论，因此每个标签还要声明*哪些位置*允许缺失，以及允许缺失多少。解读报告时应对照这项声明，不能只看覆盖率数值。一只证券历史记录的最后 `horizon` 个交易日无需给出前瞻收益率，因为确定收益率所需的价格已超出样本末端。风险调整标签还需在回溯波动率窗口填满之前留空。这两类缺失都按证券分别计数，因此较晚进入面板的股票从自己的起始日期算起，单独经历预热期。最终验收需要说明的是扣除预期缺失后的剩余缺口：哪些键缺在证券自身的交易区间内部，无法用窗口长度解释，以及哪些证券的缺失数超过了这一机制允许的数量。

# %%
expected_keys = bars.select(KEYS).unique()
# 显示文字：价格面板：`{expected_keys.height:,}` 个有成交记录的 (symbol, session) 键，涵盖 `{expected_keys['symbol'].n_unique()}` 只证券和 `{expected_keys['timestamp'].n_unique()}` 个交易日
print(
    f"price panel: {expected_keys.height:,} traded (symbol, session) keys across "
    f"{expected_keys['symbol'].n_unique()} securities and "
    f"{expected_keys['timestamp'].n_unique()} sessions\n"
)
for label_name in LABEL_NAMES:
    written = labels_df.select([*KEYS, label_name]).drop_nulls()
    budget: dict[str, tuple[int | None, str]] = {
        "trailing": (
            HORIZONS[label_name],
            f"{HORIZONS[label_name]}-session forward window past the end of the sample",
        )
    }
    if label_name == SCALED_LABEL:
        budget["leading"] = (
            RV_WINDOW,
            f"{RV_WINDOW}-session trailing realized volatility in the denominator",
        )
    render_quality_report(
        quality_report(
            written,
            name=label_name,
            key_columns=KEYS,
            expected=expected_keys,
            keys=KEYS,
            entity="symbol",
            session="timestamp",
            expected_missing=budget,
        )
    )
    print()

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收结论
#
# **价格面板包含 632,602 个有成交记录的键，涵盖 633 只证券和 1,259 个交易日。每个标签输出的键都能在面板中找到，没有额外的键，也没有任何一列触及分布异常阈值。** 三种覆盖率之间的差额符合各标签定义所预示的结果。这正是在输出覆盖率之前先声明允许缺失量的原因：97.53% 和 99.50% 都达到了各自应有的覆盖范围，只看百分比无法得出这个结论。
#
# - **`fwd_ret_5d` 和 `fwd_dir_5d` 的覆盖率达到 99.50%。** 两者缺少的 3,159 个键中，有 3,071 个所需的窗口终点落在证券最后一个交易日之后。每只证券因此缺失的键数中位数为 5，与声明的期限 5 一致。前瞻窗口超出了样本末端，没有未来价格可供计算收益率。这些位置留空说明边界检查起到了作用，在那里填入任何值都只能是编造的。
# - **`fwd_ret_10d` 和 `fwd_dir_10d` 的覆盖率达到 99.01%**，同样因为窗口超出末端而缺少 6,087 个键。每只证券因此缺失的键数中位数为 10，与期限 10 一致。期限翻倍，损失的历史观测也随之翻倍。选择期限就有这样的代价，值得用数据核实。
# - **`fwd_ret_risk_adj_5d` 的覆盖率达到 97.53%**，只有这个标签在序列的*两端*都有预期缺失。与普通收益率标签一样，它因五个交易日的前瞻期限缺少 3,070 个键，又在各证券历史记录的起始阶段合计缺少 12,187 个键，每只证券的起始缺失期中位数恰好为 20 个交易日。这是因为分母采用回溯已实现波动率，只有填满 20 个交易日的窗口才能计算。608 只证券中只有两只的起始缺失期超过 20 个交易日，两者合计多缺 27 个键。**模型环节以这个标签为依据进行选择**，因此读者需要知道，它涵盖的决策比同为五个交易日的普通收益率标签少 2%，少的是最早的那些决策。
#
# **预期缺失机制解释不了的键，在缺口最大的标签上有 350 个，在主标签上有 88 个。** 这些键分两类，两类的规模都很小，不足以影响结果。少数证券完全没有标签，十个交易日期限下有七只，五个交易日期限下有三只，因为它们在面板中出现的整个时段都短于标签期限。只交易了四天的股票，没有第五个交易日的价格可供计算收益率。其余缺失都落在证券自身的交易区间内部，每只证券缺失的交易日数中位数相当于一个标签期限。这正是前瞻窗口跨过交易中断时损失的观测数。即使在缺口最大的标签上，这些缺失也只占面板的 0.06%，两类缺失都不会改变折的划分、模型拟合或排序。之所以列出这些剩余缺口，是因为如果从不报告，即使缺口扩大也不会有人察觉。
#
# **方向标签的两个取值各占近一半，均未触发警报。** 涨跌二元指标本就应当如此。如果占比远离一半，就说明方向判定或空值处理出了问题，因此需要报告实际占比，不能想当然。两个方向标签的零值占比都略低于一半，体现了股票收益的向上漂移：在这段样本内，上涨的交易日多于下跌的交易日。设置零值占比上限是为了发现取值大多为零的*收益率*标签。上限特意设得较宽，以免本应有一半零值的标签触发警报。
#
# **收益率标签呈厚尾分布，且几乎从不恰好为零。** 这正是按日采样的股票前瞻收益率的分布特征，也是设置风险调整标签的原因。这里不做缩尾处理，如何处理尾部留待下游建模时决定。
#
# **没有任何标签列为常数，也没有任何标签列包含非有限值。** 上述检查只要遇到这两种情况中的任何一种就会报警，五个标签均未出现这两种情况。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **处理原始股票面板时，先重建可用于计算交易收益的价格序列，再写入标签。** 拆股、分拆上市或股票代码改配给另一家公司，都不会改动已记录的原始价格，却会让跨越这些事件算出的收益率失去意义，而且这些情况都不会报错。
# 2. **用代码检查窗口，并逐一说明每行缺少标签的原因。** 窗口不完整、证券序列有缺口、窗口跨越证券更替，都会导致错误而不抛出异常。要求有标签的行数与各类缺失行数加总后等于总行数，就能发现单看行数会漏掉的问题。
# 3. **推导离散标签时，显式检查空值。** 在条件判断中，与空收益率比较会按假处理，不会让结果自动留空。因此，朴素写法会给每个无法计算收益率的行都填上一个确定的类别，之后再用 `drop_nulls` 也无法识别这些行。
# 4. **按标签结果确定的日期截断诊断窗口，不能只看观测日期。** 即使一行数据在留出集开始前就已观测到，只要其结果在留出期内才确定，它就属于留出集。因此，每个标签的可用边界都要从留出集起始日期向前扣除该标签自身的期限，按交易日计数。
# 5. **前瞻窗口重叠时，行数会夸大证据量。** 有效观测数说明夸大了多少。隔离间隔则由前瞻窗口决定，与有效观测数无关。
#
# **已知局限。** 标签衡量股票持有人的总收益率，因为复权因子同时计入股息和拆股。如果策略只计价格收益，评估目标就会略有不同。按 `universe.eligibility_rule` 的声明，股票池包括所有具有期权曲面数据的股票，未按各时点的流动性进行筛选。股票只要有上市期权即可入选，不要求期权成交量达到一定水平。各时点的入选资格由 `03_financial_features` 判定。缺口规则检查每只证券在市场交易日历上的记录位置，因此能发现缺失的交易日，却无法发现几乎没有成交的交易日。基线只用一个信号，直接从期权曲面读取原值，没有按各股票通常的波动率水平进行调整。
#
# **下一步**：`03_financial_features.py` 使用相同的两个数据源构造波动率曲面、方差溢价、偏斜和股票动量特征。`05_evaluation.py` 首次以这里写出的主标签为参照，对这些特征进行评分。
