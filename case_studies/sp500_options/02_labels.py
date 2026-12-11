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
# <a id="sp-500-options-label-engineering"></a>
#
# # 标普 500 期权：标签工程
#
# 标签是卖出跨式组合的收益率，即同时卖出同一只股票的一份看涨期权和一份看跌期权，两者的行权价和到期日均相同。期权仓位与股票仓位有一项区别：若要买回平仓，买回的必须是开仓时卖出的那份合约，而合约何时到期在卖出时就已确定。本笔记本将这一交易约定写成公式，核查每笔带标签交易在窗口两端是否都有价格，衡量重叠交易包含多少独立信息，并在开展特征工程之前，检验一个简单信号对交易收益率的排序能力。最后，笔记本写出供后续模型训练使用的标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在开仓和平仓时分别对同一份期权合约定价，以此构造仓位的前瞻收益率，避免简单平移价格列。
# - 检查每笔带标签交易在窗口两端是否都有报价，并逐行说明缺少标签的原因。
# - 按每笔仓位的结算日排除留出期数据。结算日由各自的合约约定，观察到信号的日期不能用作划分依据。
# - 当连续交易日建立的仓位在随后数周内重叠时，衡量标签能提供多少独立证据。
# - 在开展特征工程之前，对照收益率标签检验一个简单信号的排序能力，并在估计标准误时计入持仓窗口重叠的影响。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应内容、前置条件与产物
#
# 第 7 章第 7.2 节。通过 `load_sp500_options_straddles()` 和 `load_sp500_options_straddles_raw()` 分别读取按行权价配对的日度跨式组合面板和原始期权链，其数据覆盖范围见 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb)。通过 `load_sp500_daily_bars()` 读取标的股票的收盘价，并从 `config/setup.yaml` 读取标签集、交叉验证缓冲期和留出期边界。
#
# 写出五个标签文件：`labels/ret_to_expiry.parquet`、`labels/fwd_ret_5d.parquet`、`labels/fwd_ret_10d.parquet`、`labels/fwd_ret_dh_5d.parquet` 和 `labels/fwd_ret_dh_10d.parquet`。每个文件均有一份随附文件记录其输入来源。`04_model_based_features.py` 和 `05_evaluation.py` 读取主标签，建模和回测阶段分别通过 `utils/modeling.py` 和 `case_studies/utils/backtest_loaders.py` 加载主标签。`05_evaluation.py` 和 `90_ic_diagnostic.py` 读取 `fwd_ret_dh_10d`，`90_ic_diagnostic.py` 还读取 `fwd_ret_10d`。构造标签所用的两个中间数据框 `labels/contract_returns.parquet` 和 `labels/hedge_path.parquet` 由 `_label_artifacts.py` 生成，因为下文所述的往返交易无法通过平移价格列构造。

# %%
# 中文说明
# 标普 500 期权：标签工程。
"""S&P 500 Options: Label Engineering."""

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.sp500_options._htm_backtest import SPLIT_GUARD_HIGH, SPLIT_GUARD_LOW
from case_studies.sp500_options._label_artifacts import accrued_hedge_pnl, ensure_label_artifacts
from case_studies.sp500_options._underlying_returns import reconcile_underlying_log_returns
from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_straddles
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_STUDY_ID = "sp500_options"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 两个参数可缩短运行，默认都不设置。`START_DATE` 将起点后移，缩短历史；`MAX_SYMBOLS` 仅保留报价最多的指定数量标的。两者都以面板变薄换取速度，直接影响按单个交易日跨标的计算的两项指标：E 节的离散度及 G 节的秩相关，都需要当日有足够宽的截面才有意义。

# %% tags=["parameters"]
MAX_SYMBOLS = 0
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签的全部要素均在 `config/setup.yaml` 声明，再在这里绑定。把期限或边界另写在某个单元，会造成流水线所用配置值的第二个副本，只要有一处被修改，二者就可能分歧。
#
# 主标签与四个诊断变体分开声明，区别在用途：模型用 `ret_to_expiry` 训练，固定期限变体只展示同一交易提前平仓或对冲方向敞口时赚取什么收益。`labels.buffer` 是净化间隔，即训练折与随后验证折之间不用的数据区间，避免验证开始时还有训练行结果没有揭晓。它与结果的实际形成期限不是同一个量，故分开声明，H 节将打印两者。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
VARIANT_LABELS = list(setup["labels"]["variant_buffers"])
LABEL_NAMES = [PRIMARY_LABEL, *VARIANT_LABELS]
HORIZONS = {
    name: int(resolve_label_horizon(CASE_STUDY_ID, name, setup).rstrip("Dd"))
    for name in VARIANT_LABELS
}
LABEL_BUFFER = setup["labels"]["buffer"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
HOLDOUT_END = date.fromisoformat(setup["evaluation"]["holdout_end"])
RV_WINDOW = setup["features"]["windows"]["vrp_reference"]
SESSIONS_PER_YEAR = setup["evaluation"]["periods_per_year"]
INSTRUMENT_ID = "straddle_30d_atm"

# 所有图中每个标签沿用同一视觉样式：主标签采用强调色，各固定期限族各用一种颜色，族内 delta 对冲版本使用虚线。
SHORT = min(HORIZONS.values(), default=0)
STYLES = {
    name: dict(
        color=COLORS["blue"]
        if name == PRIMARY_LABEL
        else COLORS["amber" if HORIZONS[name] == SHORT else "copper"],
        linestyle="--" if "_dh_" in name else "-",
        lw=2.2 if name == PRIMARY_LABEL else 1.4,
    )
    for name in LABEL_NAMES
}

# 显示文字：模型以 `{PRIMARY_LABEL}` 训练，即卖出跨式组合并持有到合约到期的收益。四个诊断变体改在 `{' or '.join((str(h) for h in sorted(set(HORIZONS.values()))))}` 个交易日后平仓，各有未对冲和 delta 对冲版本；没有模型使用这些变体训练。
# 每个折在训练与验证期间空出 `{LABEL_BUFFER}` 的历史，须覆盖交易可能存续的最长时段。
# `{HOLDOUT_START}` 至 `{HOLDOUT_END}` 的交易日为留出期：标签文件保留这些行，下方诊断概不读取。
# G 节基准信号将隐含波动率与 `{RV_WINDOW}` 个交易日的实现波动率比较，按每年 `{SESSIONS_PER_YEAR}` 个交易日年化。
print(
    f"Models train on {PRIMARY_LABEL}, the return on a straddle held until its contract "
    f"expires. Four diagnostic variants close the same trade after "
    f"{' or '.join(str(h) for h in sorted(set(HORIZONS.values())))} sessions instead, each "
    f"plain and delta-hedged; no model trains on them.\nEvery fold leaves {LABEL_BUFFER} of "
    f"history unused between its training and validation periods, which has to cover the "
    f"longest a trade stays open.\nSessions from {HOLDOUT_START} to {HOLDOUT_END} are the "
    f"holdout: the label files carry them and no diagnostic below reads them.\nThe baseline "
    f"signal in Section G reads implied volatility against {RV_WINDOW} sessions of realised "
    f"volatility, annualised over {SESSIONS_PER_YEAR} trading days."
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 期权价格隐含了对股票在到期前会移动多远的看法。用期权定价模型从价格反推，这个看法体现为合约的*隐含波动率*，即与报价权利金相符的年化价格变动幅度。后来股票实际表现出的则是*实现波动率*。案例检验的假设是前者平均高于后者，且这道差距因标普 500 成分股而异。
#
# 卖出跨式正是试图赚取这道差距的仓位。看涨和看跌的行权价相同，标的向某个方向移动时，一条腿受损而另一条腿受益，因此刚开仓时对价格方向近乎不敏感，主要承担价格移动了多远。行权价选在*平值*，即最接近标的市价处，此时方向抵消最明显。于是标签定义为在一段窗口内持有卖出跨式的收益，并在标的间相对排名；使用它的策略卖出排名最高标的的跨式。
#
# 决策节奏来自 `setup.yaml`：观察某日收盘，在下一交易日收盘开仓，卖出距到期约一个月的跨式组合。收盘是唯一可用的价格。AlgoSeek 期权链每份合约每天只有一条日终观测，含 `LastBidPrice`、`LastAskPrice`、`LastMidPrice` 以及匹配的标的中间价，无开盘、最高或最低价。因此信号与成交都基于收盘报价，入场使用下一日买方报价与卖方报价的中点。一个收盘形成的信号到下一收盘才成交，比信号晚一个交易日，之后却要持仓数周。C 节计算风险暴露窗口时已排除入场交易日本身。主标签持有至到期，按到期日标的价格现金结算。标签每天都取样，而不只在周五取样；这样行数约增至五倍，代价是交易彼此重叠，F 节衡量它们实际值多少独立观测。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 构建标签前的准备
#
# **期权的前瞻收益必须基于同一合约的一次往返交易；本数据很容易诱使人算错。** 日面板对每个标的、每天都选一个 30 天期平值跨式，背后的合约却会随日历更换。今天距到期 30 天的合约，明天只剩 29 天，因此明天的行可能已换行权价，到期日也常不同。若将面板价格列平移后作差，就会把两份不同合约的价差当成利润。真正需要的是在较晚日期给*今天选中的那份合约*定价，只有原始期权链提供它。因此 `_label_artifacts.py` 使用 `(symbol, strike, expiration)` 查找每份实际持有的合约，返回入场权利金、各个期限的退出权利金，以及持有期间各日该合约本身的 delta。
#
# 标签不可越过的实体边界就是该合约。入场安排在信号后的下一交易日，完整持有窗口都严格落在信号行的未来。先在完整面板上构建标签，之后才根据 `setup.yaml:
# backtest.sweep.universe_filter` 声明的流动性限制筛选实际可交易标的。顺序很重要：前移偏移量按行计数，若先筛选，数到的是剩余行而非真实交易日。某标的若两周未满足筛选再度出现，窗口就可能无声跨过整个缺口。

# %%
ensure_label_artifacts(max_symbols=MAX_SYMBOLS, start_date=START_DATE)
contract_returns = pl.read_parquet(LABELS_DIR / "contract_returns.parquet")
hedge_path = pl.read_parquet(LABELS_DIR / "hedge_path.parquet")
straddles = load_sp500_options_straddles()
underlying = load_sp500_daily_bars()

# 以每个标签的 `inputs` 记录输入，否则重新下载并刷新数据后的运行将难以与本次区别。
CONTRACT_DIGEST = value_digest(contract_returns)
HEDGE_DIGEST = value_digest(hedge_path)
MARKET_DATA_DIGEST = value_digest(underlying, ["symbol", "timestamp", "close"])

signals = contract_returns["feature_date"]
per_session = signals.value_counts()["count"]
# 显示文字：`{contract_returns['symbol'].n_unique()}` 个标的，`{contract_returns.height:,}` 笔往返交易，信号日期 `{signals.min()}` 至 `{signals.max()}`；每交易日标的数中位数 `{per_session.median():,.0f}`，最少 `{per_session.min():,}`，最多 `{per_session.max():,}`
# 摘要：contract_returns `{CONTRACT_DIGEST}`，hedge_path `{HEDGE_DIGEST}`，market_data `{MARKET_DATA_DIGEST}`
print(
    f"{contract_returns.height:,} round trips on {contract_returns['symbol'].n_unique()} names, "
    f"signalled {signals.min()} to {signals.max()}; {per_session.median():,.0f} names on the "
    f"median session, {per_session.min():,} on the thinnest and {per_session.max():,} on the "
    f"widest\nDigests - contract_returns {CONTRACT_DIGEST}, hedge_path {HEDGE_DIGEST}, "
    f"market_data {MARKET_DATA_DIGEST}"
)

# %% [markdown]
# 下方所有窗口按市场交易日计数。这里根据原始面板统一给日历编号一次，不只使用后来能形成标签的行。断言核实这是市场日历：样本内跨式面板有报价的交易日与标的股票实际交易的全部日期完全一致，两边均不缺日。若改按有标签的行编号，会得到不同的量：这里每个标的约一半交易日有报价，缺口前后两行在该编号下紧邻，本来毫无共同持有日的窗口就会被算作重叠。

# %%
calendar = straddles.select("timestamp").unique().sort("timestamp").with_row_index("_bar")
N_SESSIONS = calendar.height
span = pl.col("timestamp").is_between(calendar["timestamp"].min(), calendar["timestamp"].max())
assert sorted(underlying.filter(span)["timestamp"].unique()) == calendar["timestamp"].to_list()

# 信号后的下一交易日才入场，所以期限为 h 的交易要在信号后 h+1 个交易日平仓。
calendar = calendar.with_columns(
    (N_SESSIONS - 1 - pl.col("_bar")).alias("from_end"),
    *(
        pl.col("timestamp").shift(-horizon - 1).alias(f"_end_{horizon}d")
        for horizon in set(HORIZONS.values())
    ),
)

panel = contract_returns.rename({"feature_date": "timestamp"}).join(
    calendar, on="timestamp", how="left"
)
# 显示文字：面板共 `{N_SESSIONS:,}` 个交易日，其中 `{panel['timestamp'].n_unique():,}` 个有信号
print(f"{N_SESSIONS:,} panel sessions; {panel['timestamp'].n_unique():,} carry a signal")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构造
#
# 这里统一规定交易的执行方式。若在 $t{+}1$ 卖出跨式组合，收取权利金 $P_{t+1} = C_{t+1} + Q_{t+1}$，并在 $h$ 个交易日后以 $P_{t+1+h}$ 买回，开仓和平仓均取*同一合约*的中间价，则合约 $i$ 的收益率为
#
# $$r^{(h)}_{i,t} = \frac{P_{i,t+1} - P_{i,t+1+h}}{P_{i,t+1}}$$
#
# 全文采用卖方的符号约定：正值表示卖出跨式盈利。分母是开仓收取的权利金，因此按原文的说法，标签已经表示相对于该笔交易所承担风险资本的收益率，无须再缩放。〔译注：公式实际以所收权利金为基数。卖出跨式的亏损可能超过权利金，因此该比率不能直接解释为实际风险资本的收益率。〕
#
# Delta 对冲变体从损益中扣除方向性成分。跨式组合只在开仓时对股价涨跌方向近乎中性。随着股价偏离行权价，两条期权腿的方向敞口不再抵消，剩余的敏感度就是仓位的 *delta* $\Delta_d$，即股价每变动一美元时仓位价值的变化量。用 $\Delta_d$ 股标的股票对冲，可以抵消这一敞口。由于 delta 每日变化，须沿实际持有合约的价格路径，在每个交易日收盘时重新调整对冲仓位：
#
# $$r^{(h),\text{dh}}_{i,t} = r^{(h)}_{i,t}
#   + \frac{1}{P_{i,t+1}}\sum_{d=1}^{h} \Delta_{i,d-1}\,(S_{i,d} - S_{i,d-1})$$
#
# 这里使用实际持有合约自身的 delta。面板中的固定期限 delta 每天会切换到不同合约，用它对冲就会对冲一个实际并未持有的仓位。`accrued_hedge_pnl` 同时返回累计对冲损益和找到合约报价的天数。若报价路径有缺口，沿路径求和只能得到部分对冲的结果，据此构造的标签不符合上述公式的定义。D 节将这类标签置空，以免将其列作完全对冲的收益。
#
# 主标签将平仓环节整个替换为到期结算。跨式组合持有至到期时按内在价值现金结算，无须平仓交易：
#
# $$r^{\text{exp}}_{i,t} = \frac{P_{i,t+1} - |S_{i,T} - K_i|}{P_{i,t+1}}$$
#
# 其中 $K_i$ 是行权价，$T$ 是到期日，$S_{i,T}$ 是标的当日收盘价。结算采用未复权的历史收盘价，因为挂牌行权价和到期现货价使用同一时期的价格基准，单独调整一方会使两者的尺度不一致。只有开仓至到期之间未发生公司行动，这一共同基准才成立。下文会检验该条件，并在条件不成立时将标签置空。
#
# **三种约定都以开仓价为分母，而非对价格序列作差，因此都不能用简单移位来实现，`fixed_time_horizon_labels` 也无法表达其中任何一种。** 因此，完整的往返交易先在 `_label_artifacts.py` 中构建，再由此处读回。

# %%
panel = panel.join(accrued_hedge_pnl(hedge_path), on=["timestamp", "symbol"], how="left")

# %% [markdown]
# 每个标签可写成往返交易数据框上的一个表达式，并附上其结果完全可观察的日期。固定期限交易为平仓交易日；主标签为合约开仓时已确定、但每笔交易可能不同的到期日。D 节将二者与日历核对。E 至 G 节准许读取哪些观测，取决于这一日期，不取决于信号日。

# %% [markdown]
# 按行权价与到期收盘价结算，前提是两者采用同一价格基准。开仓至到期之间发生公司行动会破坏这一前提：面板中的挂牌行权价仍为原值，标的价格却已按新基准列示。例如，一股拆为四股后，若将 200 美元的行权价与 50 美元的股价相比，就会记出一笔相当于权利金许多倍、实际交易中并不存在的亏损。现实中的合约会相应调整，但面板没有记录调整后的条款，因而无法据此确定交易结果，应将标签置空。
#
# 如果供应商提供的 `adjustment_factor` 超出设定区间，或者标的未复权收盘价与上一交易日收盘价之比超出该区间，就将当天标记为价格基准发生变化的交易日。后一项检查能发现供应商漏标的价格重述，代价是少数合约的标签也会被置空，即使其标的股票当天确实出现了如此大的涨跌。`SPLIT_GUARD_LOW/HIGH` 从 `_htm_backtest` 导入，因为后续回测会对同一问题应用同一检验，分别维护两份阈值容易造成不一致。
#
# 整个面板中有 67 个交易日被标记为价格基准发生变化。354,473 份合约中有 731 份在开仓至到期之间经历了这样的交易日。这组交易的 `ret_to_expiry` 中位数为 -5.59，全体交易的中位数为 +0.19。在账面亏损超过权利金十倍的 244 份合约中，有 139 份属于这一组。

# %%
settlement = underlying.select(
    "symbol",
    pl.col("timestamp").alias("expiration"),
    pl.col("close").alias("_close_at_expiry"),
)
regime = (
    underlying.sort(["symbol", "timestamp"])
    .with_columns(
        (
            (
                ~(pl.col("close") / pl.col("close").shift(1).over("symbol")).is_between(
                    SPLIT_GUARD_LOW, SPLIT_GUARD_HIGH
                )
            ).fill_null(False)
            | (
                ~pl.col("adjustment_factor").is_between(SPLIT_GUARD_LOW, SPLIT_GUARD_HIGH)
            ).fill_null(False)
        )
        .cast(pl.Int32)
        .alias("_is_regime_change")
    )
    .with_columns(pl.col("_is_regime_change").cum_sum().over("symbol").alias("_regime_id"))
    .select("symbol", "timestamp", "_regime_id")
)
panel = (
    panel.join(settlement, on=["symbol", "expiration"], how="left")
    .join(
        regime.rename({"_regime_id": "_regime_at_entry"}),
        on=["symbol", "timestamp"],
        how="left",
    )
    .join(
        regime.rename({"timestamp": "expiration", "_regime_id": "_regime_at_expiry"}),
        on=["symbol", "expiration"],
        how="left",
    )
    .with_columns(
        pl.when(pl.col("_regime_at_expiry") > pl.col("_regime_at_entry"))
        .then(None)
        .otherwise(
            (pl.col("entry_straddle_mid") - (pl.col("_close_at_expiry") - pl.col("strike")).abs())
            / pl.col("entry_straddle_mid")
        )
        .alias(PRIMARY_LABEL),
        (pl.col("expiration") - pl.col("timestamp"))
        .dt.total_days()
        .cast(pl.Int32)
        .alias("dte_calendar"),
    )
)
for name, horizon in HORIZONS.items():
    exit_mid = pl.col(f"exit_straddle_mid_{horizon}d")
    ret = (pl.col("entry_straddle_mid") - exit_mid) / pl.col("entry_straddle_mid")
    if name.startswith("fwd_ret_dh_"):
        complete = pl.col(f"hedge_days_{horizon}d") == horizon
        hedge = pl.col(f"hedge_pnl_{horizon}d") / pl.col("entry_straddle_mid")
        ret = pl.when(complete).then(ret + hedge)
    panel = panel.with_columns(ret.alias(name))

END_OF = {PRIMARY_LABEL: pl.col("expiration")} | {
    name: pl.col(f"_end_{horizon}d") for name, horizon in HORIZONS.items()
}

# %% [markdown]
# 主标签在合约约定的日期结算，而非固定交易日数之后，因此资金占用时间本身也有分布。第 7.2 节要求，只要结果揭晓时间不固定，就应报告这种分布。有些窗口比另一些长三分之一，就不能视作同一固定期限；净化间隔和持有成本都须覆盖这段差异。下方风险暴露按仓位实际处于市场中的收益区间数计：信号后一交易日入场，所以若在交易日 $e$ 结算，承担风险的区间数为 $e - t - 1$。

# %%
expiry_bar = calendar.select(pl.col("timestamp").alias("expiration"), pl.col("_bar").alias("_e"))
panel = panel.join(expiry_bar, on="expiration", how="left").with_columns(
    (pl.col("_e") - pl.col("_bar") - 1).alias("window")
)
resolution = panel.drop_nulls(PRIMARY_LABEL)
PRIMARY_WINDOW = int(resolution["window"].median())
LONGEST_WINDOW = int(resolution["window"].max())

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.hist(resolution["dte_calendar"].to_numpy(), bins=np.arange(24.5, 36.5, 1), color=COLORS["blue"])
ax.axvline(resolution["dte_calendar"].median(), color=COLORS["copper"], linestyle="--", lw=1.2)
# 显示文字：从信号日至合约到期的日历天数
ax.set_xlabel("Calendar days from signal to expiration")
# 显示文字：交易笔数
ax.set_ylabel("Trades")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
# 显示文字：交易持有时长的变化约相当于窗口本身的三分之一
# 显示文字：虚线为中位数；合约到期时标签揭晓
add_message_title(
    ax,
    "How long a trade is held varies by about a third of its own window",
    subtitle="Dashed line marks the median; the label resolves when the contract expires",
)
# 显示文字：直方图显示信号日至到期日的间距，范围 24 至 36 个日历日。分布有多个峰，约在 25、28、29 至 31、32 和 35 天，每个高柱约含 34,000 至 68,000 笔交易；26 和 33 天的组几乎为空。虚线标记中位数 30 天。因此同样称为“一个月期”的交易，实际持有约三周半至五周。
show_with_alt(
    fig,
    "Histogram of the calendar days between the signal date and the contract's expiration, "
    "spanning 24 to 36 days. It is lumpy rather than concentrated: tall bars at about 25, 28, "
    "29 to 31, 32 and 35 days, each holding between 34,000 and 68,000 trades, separated by "
    "near-empty bins at 26 and 33. A dashed line marks the median at 30 days. So the same "
    "nominal one-month trade is held for anywhere from three and a half to five weeks.",
)

# 显示文字：结算：`{resolution['dte_calendar'].min()}` 至 `{resolution['dte_calendar'].max()}` 个日历日；风险暴露 `{resolution['window'].min()}` 至 `{LONGEST_WINDOW}` 个交易日，中位数 `{PRIMARY_WINDOW}`
print(
    f"Settlement: {resolution['dte_calendar'].min()}-{resolution['dte_calendar'].max()} calendar days, "
    f"{resolution['window'].min()}-{LONGEST_WINDOW} sessions of exposure, "
    f"median {PRIMARY_WINDOW}"
)

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 验证持有窗口
#
# 连接操作总能返回某些内容，关键是得到的究竟是否为标签声称的量。以下问题都可能无声失败并留下貌似合理的数值，所以逐项设置断言。
#
# 第二项断言要求完全对账。每个无标签的行只能归于一个原因：入场无权利金报价、退出交易日超出面板末尾、退出日缺实际持有合约的报价、部分持有日无报价而对冲路径不完整、到期日超出标的面板、到期当天标的未交易，或入场至到期有公司行动。各原因与有标签行合计，必须恰好等于整个数据框行数。若误用过期的平仓价，或暗中从邻近合约取价，该恒等关系将被破坏。
#
# 第三项断言将记录的退出日与声明期限相连。往返交易构建器已把每笔退出日写入产物，因此可以实际验证：沿面板日历平移相应期限，应落在记录的同一交易日；遇面板末端时，二者应同时缺失；整个窗口也必须在合约到期当天或之前结束。

# %%
NO_PREMIUM = pl.col("entry_straddle_mid").is_null()
CAUSES = {
    PRIMARY_LABEL: {
        "no entry premium": NO_PREMIUM,
        "expiry past the underlying panel": pl.col("expiration") > underlying["timestamp"].max(),
        "no underlying close at expiry": pl.col("_close_at_expiry").is_null(),
        "corporate action between entry and expiry": pl.col("_regime_at_expiry")
        > pl.col("_regime_at_entry"),
    }
} | {
    name: {
        "no entry premium": NO_PREMIUM,
        "exit session past the end of the panel": END_OF[name].is_null(),
        "no quote at exit": pl.col(f"exit_straddle_mid_{HORIZONS[name]}d").is_null(),
    }
    | (
        {"incomplete hedge path": pl.col(f"hedge_days_{HORIZONS[name]}d") != HORIZONS[name]}
        if "_dh_" in name
        else {}
    )
    for name in VARIANT_LABELS
}
for name, causes in CAUSES.items():
    # 1. 窗口不完整则标签为空，不能产生数值。
    unlabelled = panel.filter(pl.any_horizontal(*causes.values()))
    assert unlabelled[name].null_count() == unlabelled.height, name

    # 2. 有标签的行再加上按唯一原因归类的无标签行，应恰好覆盖每一行。
    seen, counts = pl.lit(False), {}
    for cause, cond in causes.items():
        counts[cause] = panel.filter(cond & ~seen).height
        seen = seen | cond
    assert panel.drop_nulls(name).height + sum(counts.values()) == panel.height, (name, counts)

    # 3. 每个记录的退出日都应与声明期限推导的日期相等，并且不越过合约到期日。
    # 使用 ne_missing 而非 !=，使两侧同时为空算一致、仅一侧为空算不一致，不会在比较中悄悄漏掉。
    if name in HORIZONS:
        exit_date = pl.col(f"exit_{HORIZONS[name]}d_date")
        assert panel.filter(exit_date.ne_missing(END_OF[name])).height == 0, name
    assert panel.filter(END_OF[name] > pl.col("expiration")).height == 0, name

    # 4. 不能由空收益派生离散标签；此处只写连续标签，按数据类型这项要求自动满足。
    assert panel.schema[name] == pl.Float64, name

    unlabelled = ", ".join(f"{n:,} {c}" for c, n in counts.items())
    # 显示文字：`{name}`：`{panel.drop_nulls(name).height:,}` 条有标签；无标签 `{unlabelled}`
    print(f"{name}: {panel.drop_nulls(name).height:,} labelled; unlabelled {unlabelled}")

# %% [markdown]
# 下图位置零表示面板最后一个交易日。每种标签在靠近末端、其自身持有窗口不再能完整覆盖时必须降至零，窗口可完整覆盖的更早区域应平稳。单看有效行总数，发现不了这里要抓的两种错误：编造尾部标签会使曲线一直平到位置零；短期限标签若在长期限失效处一同停止，不同期限的曲线就会在同一位置骤降。这里各标签分别按自己的深度失效。主标签需标的面板覆盖到期日，约一个月，最长固定期限退出只需十个交易日，所以须从面板末端往更早处退才能恢复完整。图中只读取是否为空，不读取标签值，因此可在包含留出期的全组日期绘图。

# %%
profile = (
    calendar.select("timestamp", "from_end")
    .join(panel.select("timestamp", *LABEL_NAMES), on="timestamp", how="left")
    .filter(pl.col("from_end") <= 40)
    .group_by("from_end")
    .agg([pl.col(name).is_not_null().mean().alias(name) for name in LABEL_NAMES])
    .sort("from_end")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name in LABEL_NAMES:
    ax.plot(profile["from_end"], profile[name], ds="steps-mid", label=name, **STYLES[name])
ax.axvline(PRIMARY_WINDOW, color=COLORS["neutral"], linestyle=":", lw=1.2)
# 显示文字：距跨式面板末端的交易日数
ax.set_xlabel("Sessions from the end of the straddle panel")
# 显示文字：标签非空的行所占比例
ax.set_ylabel("Share of rows with a non-null label")
ax.set_ylim(-0.05, 1.08)
# 显示文字：每种标签都把无法观察的尾部留空
# 显示文字：点线为结算期中位数；若尾部系编造，曲线会平直穿过此线
add_message_title(
    ax,
    "Every label nulls its tail rather than fabricating one",
    subtitle="Dotted line marks the median settlement; a fabricated tail would sit flat across it",
)
ax.legend(loc="center right", frameon=False, fontsize=7)
# 显示文字：阶梯图以距跨式面板末端 0 至 40 个交易日为横轴，各标签一条线，纵轴为非空标签占比。各曲线在自身期限无法覆盖的尾段均为零，随后升至约 1.0 并稳定。fwd_ret_5d 和 fwd_ret_dh_5d 在 5 日处恢复，fwd_ret_10d 和 fwd_ret_dh_10d 在 10 日处恢复；ret_to_expiry 在 18 日时先升到约 0.42，20 日时达到 1.0。竖点线标记结算中位数 20 个交易日。若尾部是虚构的，曲线会平直穿过这里而不会呈阶梯。
show_with_alt(
    fig,
    "Step chart of the share of rows carrying a non-null label against how far the row sits "
    "from the end of the straddle panel, from 0 to 40 sessions, one line per label. Each line "
    "is flat at zero across the tail its own horizon cannot reach and then steps up to about "
    "1.0 and stays there: fwd_ret_5d and fwd_ret_dh_5d at 5 sessions, fwd_ret_10d and "
    "fwd_ret_dh_10d at 10, and ret_to_expiry through an intermediate step near 0.42 at 18 "
    "sessions before reaching 1.0 at 20. A dotted line marks the median settlement at 20 "
    "sessions. A fabricated tail would run flat across it instead of stepping.",
)

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布和基准水平
#
# 标签的尺度怎样，在不同标的和市场状态中是否含义一致？从本节到 G 节的全部计算均只使用开发期，按每笔交易的**结算日**截断。例如 12 月第一周卖出的跨式可能到 1 月才到期，信号日与结算日分别位于留出界限两侧。若按信号日截断，就会保留由留出期价格决定收益的行。标签文件本身仍保留所有记录；限制的只是本笔记本能查看哪些值。

# %%
dev = {
    name: panel.with_columns(END_OF[name].alias("_label_end"))
    .drop_nulls(name)
    .filter(pl.col("_label_end") < HOLDOUT_START)
    for name in LABEL_NAMES
}
for name, frame in dev.items():
    # 显示文字：`{name}`：`{frame.height:,}` 条开发期记录，最后日期为 `{frame['timestamp'].max()}`
    print(f"{name}: {frame.height:,} development rows through {frame['timestamp'].max()}")

# %% [markdown]
# 五种标签共用相同分箱和对数频数轴。要比较的是形状：提前平仓会截短收益分布两端，对冲方向会使分布主体更集中而不大移动中心；持有到期却保留亏损超过权利金数倍的尾部。图示横轴窄于主标签的完整范围，超界行在下方计数。

# %%
bins = np.linspace(-2.0, 1.0, 121)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name in LABEL_NAMES:
    series = dev[name][name]
    label = f"{name}, std {series.std():.2f}"
    ax.hist(series.to_numpy(), bins=bins, histtype="step", label=label, **STYLES[name])
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
ax.set_ylim(top=ax.get_ylim()[1] * 40)
# 显示文字：收益占所收权利金的比例
ax.set_xlabel("Return as a fraction of the premium collected")
# 显示文字：每个分箱的交易数（对数尺度）
ax.set_ylabel("Trades per bin, log scale")
# 显示文字：提前平仓会截短亏损尾部，而持有到期会保留它
# 显示文字：相同分箱，使用开发窗口；横轴外的交易在下方统计
add_message_title(
    ax,
    "Carrying to expiration keeps a loss tail the early exits truncate",
    subtitle="Identical bins, development window; trades beyond the axis are counted below",
)
ax.legend(loc="upper left", frameon=False, fontsize=7)
# 显示文字：五个阶梯直方图重叠显示标签收益占所收权利金的比例，共用 -2.0 至 +1.0 的分箱及对数频数轴。ret_to_expiry 最宽，标准差 1.04，亏损尾部横跨整幅图，每箱约 200 至 4,000 笔；在恰好 +1.0 处另有约 4,000 笔的尖峰，表示跨式到期归零、卖方保留全部权利金。四种早退标签窄得多，标准差 0.16 至 0.35，峰值均在零的略右侧，每箱接近 30,000 笔，左右约 0.8 处频数已接近零。虚线标出零，超出横轴的交易另列于下方文字。
show_with_alt(
    fig,
    "Five overlaid step histograms of label value as a fraction of the premium collected, on "
    "identical bins from -2.0 to +1.0 and a logarithmic count axis. ret_to_expiry is much the "
    "widest, standard deviation 1.04, with a loss tail that runs the full width of the axis at "
    "between 200 and 4,000 trades a bin and a spike of about 4,000 at exactly +1.0, where the "
    "straddle expires worthless and the seller keeps the whole premium. The four early-exit "
    "labels are far narrower, standard deviations 0.16 to 0.35, each peaking near 30,000 "
    "trades just above zero and falling away to nothing by about 0.8 either side. A dashed "
    "line marks zero; trades beyond the axis are counted in the text below.",
)

for name, frame in dev.items():
    beyond = frame.filter(~pl.col(name).is_between(bins[0], bins[-1])).height
    # 显示文字：`{name}`：均值 `{frame[name].mean():+.4f}`，标准差 `{frame[name].std():.4f}`，正收益占比 `{(frame[name] > 0).mean():.1%}`，横轴外 `{beyond:,}` 笔
    print(
        f"{name}: mean {frame[name].mean():+.4f}, std {frame[name].std():.4f}, "
        f"share positive {(frame[name] > 0).mean():.1%}, {beyond:,} beyond the axis"
    )

# %% [markdown]
# 第 7.2 节要求追踪基准水平如何随时间变化。对截面排序的连续标签，须关注的是模型所排名的截面离散度是否稳定；若不稳定，同样的秩相关可对应不同的收益幅度。先对每个交易日跨标的计算离散度，再在年内平均。若把一年内全部“标的–日期”合并求一个标准差，就会把全体均值随日期的变动也加到同日标的间的差异里；排序模型只按后者评分。

# %%
annual = (
    dev[PRIMARY_LABEL]
    .group_by("timestamp")
    .agg(pl.col(PRIMARY_LABEL).std().alias("dispersion"), pl.len().alias("names"))
    .with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.col("dispersion").mean(), pl.col("names").median())
    .sort("year")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.bar(annual["year"], annual["dispersion"], color=COLORS["blue"], width=0.6)
# 显示文字：年度中位数
ax.axhline(
    annual["dispersion"].median(),
    color=COLORS["copper"],
    linestyle="--",
    lw=1.2,
    label="median year",
)
ax.set_xticks(annual["year"].to_list())
ax.set_ylim(0, annual["dispersion"].max() * 1.45)
# 显示文字：年份
ax.set_xlabel("Year")
# 显示文字：截面标准差在各交易日上的均值
ax.set_ylabel("Cross-sectional std, mean over sessions")
# 显示文字：各开发年份中供模型排序的截面离散程度接近稳定
# 显示文字：`{PRIMARY_LABEL}` 每日跨标的离散程度，按年平均
add_message_title(
    ax,
    "The spread a model ranks within is stable across the development years",
    subtitle=f"Daily spread across names in {PRIMARY_LABEL}, averaged over each year",
)
ax.legend(loc="upper right", frameon=False)
# 显示文字：柱状图显示 ret_to_expiry 在各标的间的每日截面标准差，再于各开发年份内平均。四根柱分别约为 2017 年 0.86、2018 年 0.78、2019 年 0.73、2020 年 0.78。虚线为年度中位数，接近 0.78。四年全距小于 0.15，说明开发窗口各年的截面排序范围相近。
show_with_alt(
    fig,
    "Bar chart of the daily cross-sectional standard deviation of ret_to_expiry across names, "
    "averaged over each development year. Four bars: about 0.86 in 2017, 0.78 in 2018, 0.73 in "
    "2019 and 0.78 in 2020, against a dashed line at the median year near 0.78. The whole "
    "range across the four years is under 0.15, so the spread a model ranks within is close to "
    "the same size in every year of the development window.",
)

print(annual.with_columns(pl.col("dispersion").round(3)))

# %% [markdown] tags=["results"]
# 开发窗口内，持有到期标签的均值为所收权利金的 -0.0487，标准差 1.0369，却有 58.5% 的交易盈利：多数仓位到期有利，少数不利仓位的亏损却是盈利的数倍。改为第十个交易日平仓，均值变为 +0.0552，标准差 0.3547；再对冲这笔交易的方向敞口，标准差降至 0.2182，均值为 +0.0159，因为对冲会同时移除两侧方向变动。开发期各年的截面离散度较稳定，最低 0.727，最高 0.861。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 重叠与有效样本量
#
# 每天对一笔长约一个月的交易取样，连续行几乎共享整个持有期，因此行数会高估证据量。这里从不同单位做两种测量：重叠衰减得多快，以及计入重叠后等效于多少独立记录。`effective_sample_size` 对每个标的应用第 7.2 节的平均独特性加权法，因为并发程度取决于同一标的内部各笔交易的重叠情况。
#
# 两者均应基于生成窗口时采用的面板交易日历计数。各标的平均只有约一半交易日有报价；若忽略空档把有标签行硬接起来，就会配对原本互不重叠的交易，高估重叠程度。
#
# 后一个测量的权重决定等效样本量的含义。承担 $h$ 个交易日风险的交易使用这 $h$ 个交易日的收益，而晚一个交易日开仓的交易与之共享 $h-1$ 个。没有缺口的网格中，一笔交易窗口里不与其他交易共享的平均份额趋近 $1/h$。主标签以每笔交易自身的风险暴露长度赋权，不用中位数，否则估计的只是某个虚构的“中位交易”的重叠。

# %%
max_lag = LONGEST_WINDOW + 4
acf = {
    name: panel_autocorrelation(dev[name], name, max_lag=max_lag, bar_col="_bar")
    for name in LABEL_NAMES
}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, max_lag + 1)
for name in LABEL_NAMES:
    window = PRIMARY_WINDOW if name == PRIMARY_LABEL else HORIZONS[name]
    ax.plot(lags, acf[name], label=name, **STYLES[name])
    ax.axvline(window, color=STYLES[name]["color"], linestyle=":", lw=1.0)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
# 显示文字：滞后期（面板交易日）
ax.set_xlabel("Lag in panel sessions")
# 显示文字：面板自相关
ax.set_ylabel("Panel autocorrelation")
# 显示文字：各标签的重叠效应到各自持有期处衰减至零
# 显示文字：点线标记各自持有期，越过该期限后留下的相关不再是窗口重叠造成的
add_message_title(
    ax,
    "Each label's overlap decays to zero at its own holding window",
    subtitle="Dotted lines mark each holding window; what remains past one is not overlap",
)
ax.legend(loc="upper right", frameon=False, fontsize=7)
# 显示文字：折线图显示面板自相关随 1 至 28 个面板交易日滞后的变化，各标签一条曲线，竖点线画在 5、10、20 日，表示相应持有期。各线在滞后 1 时较高：ret_to_expiry 约 0.91，四种早退标签在 0.6 至 0.85 之间。自相关均在自身持有期处而非之前衰减到零：5 日标签在 5 日、10 日标签在 10 日、ret_to_expiry 在 20 日。此后各线只在零附近轻微摆动，因此超过持有期的剩余部分不是窗口重叠导致的。
show_with_alt(
    fig,
    "Line chart of panel autocorrelation against lag in panel sessions, from 1 to 28, one line "
    "per label, with dotted vertical rules at 5, 10 and 20 marking each label's own holding "
    "window. Every line starts high at lag 1 - about 0.91 for ret_to_expiry and between 0.6 "
    "and 0.85 for the four early-exit labels - and decays to zero at its own window and not "
    "before: the 5-session labels at 5, the 10-session labels at 10, ret_to_expiry at 20. "
    "Beyond that each line sits on the zero rule with only small wiggles, so what is left past "
    "a label's own window is not overlap.",
)

for name in LABEL_NAMES:
    window = PRIMARY_WINDOW if name == PRIMARY_LABEL else HORIZONS[name]
    per_row = {"horizon_col": "window"} if name == PRIMARY_LABEL else {"horizon": window}
    n_rows, n_eff = effective_sample_size(dev[name], bar_col="_bar", **per_row)
    # 显示文字：`{name}`：N=`{n_rows:,}`，N_eff=`{n_eff:,.0f}`，比例为 `{n_eff / n_rows:.4f}`；若 `{window}` 个交易日的窗口充分重叠，参照比例为 `{1 / window:.4f}`。一阶自相关为 `{acf[name][0]:.3f}`，滞后一个窗口时为 `{acf[name][window - 1]:.3f}`
    print(
        f"{name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / window:.4f} for windows of {window} sessions overlapping fully; "
        f"autocorrelation {acf[name][0]:.3f} at lag one, {acf[name][window - 1]:.3f} at that lag"
    )

# %% [markdown] tags=["results"]
# 主要标签在开发期有 282,470 行，折合 22,897 个有效观测，比例为 0.0811；如果 20 个交易日的窗口充分重叠，参照值为 0.0500。这里按每笔交易实际暴露的时长加权，而非统一采用中位数。差距来自面板本身的稀疏性：某只股票若只有一半交易日有报价，同时未平仓的交易就比每天都有报价时少，并非持有窗口变短。较短期限的标签同理：五日窗口的实际比例为 0.2463，参照值为 0.2000。自相关从滞后一期的 0.915 降至滞后一个中位持有窗口的 -0.009。若训练集与验证集之间剔除的间隔短于实际暴露期，两边仍会用到同一交易结果。因此，应由持有窗口本身决定剔除间隔，不能由观测数决定。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基准信号的门槛
#
# 在开发期，仅用一个未经特征工程处理的信号检验主要标签。这个信号就是假设所说的方差风险溢价，在此以信号日平值期权的隐含波动率减去标的过去一个月的已实现波动率计算。先量出这个直观信号本身有多少预测力，才能判断后续加入特征是否有改进。
#
# 有两个条件决定上述差值中的已实现波动率是否名实相符。首先，以拆股调整后的收盘价计算，且仅限于同一股票代码确实代表同一家公司的连续时期。数据集用 `sec_id` 给这些区间编号，从而避免并购或分拆导致的复权因子重置被误认作行情波动。其次，按市场交易日历计算，不能只按各股票有报价的行取窗口。一只股票停牌一个月，停牌前后两行在报价表中依然相邻，这样截取的窗口实际跨过的交易日数便不符合名称。把每段证券身份映射到首次与末次报价之间的所有市场开市日；窗口只要跨过一个该股未交易的交易日，结果就记为缺失。
#
# 信息系数先在每个交易日计算横截面秩相关，再对各日取平均；这才与排序模型的评分对象一致。把所有股票和交易日混在一起会混淆横截面与时间序列上的主张。库函数按时间顺序返回序列，这一点会影响标准误。最低横截面规模取股票数中位数的一半，采用这一相对门槛，在规模不同的股票池中仍有相同含义。
#
# 标准误用 Newey–West 估计量校正自相关。相邻观测重复包含的信息越多，误差范围就越宽，避免把每次重复都当作新增证据。这里必须校正，因为 IC 序列继承了标签窗口的重叠，连续一个月的交易日评分大多对应同一批交易。带宽决定纳入多少个相邻交易日；以所有交易中的最长窗口来设定，使它覆盖序列中全部重叠，而非只能覆盖一半。

# %% [markdown]
# 按证券身份一次建好交易日网格。每段只覆盖该身份首次至末次有报价的交易日，避免在上市前或退出后给股票添加记录。

# %%
dense = (
    underlying.group_by(["symbol", "sec_id"])
    .agg(pl.col("timestamp").min().alias("_first"), pl.col("timestamp").max().alias("_last"))
    .join(underlying.select("timestamp").unique(), how="cross")
    .filter(pl.col("timestamp").is_between(pl.col("_first"), pl.col("_last")))
    .select("symbol", "sec_id", "timestamp")
    .join(underlying, on=["symbol", "sec_id", "timestamp"], how="left")
)
# 显示文字：各标的在上市期间共有 `{dense.height:,}` 个标的交易日，对应 `{underlying.height:,}` 行报价；其中 `{dense.height - underlying.height:,}` 个标的交易日股票仍上市但未交易
print(
    f"{underlying.height:,} quoted rows over {dense.height:,} sessions the names were listed "
    f"for: {dense.height - underlying.height:,} sessions a listed name did not trade on"
)

# %%
RV_COL = f"rv_{RV_WINDOW}d"
annualised_rv = pl.col("clean_log_return").rolling_std(RV_WINDOW).over(["symbol", "sec_id"])
realised = (
    reconcile_underlying_log_returns(dense)
    .sort(["symbol", "sec_id", "timestamp"])
    .with_columns((annualised_rv * np.sqrt(SESSIONS_PER_YEAR)).alias(RV_COL))
)
baseline = (
    straddles.select(["timestamp", "symbol", "iv_atm"])
    .join(realised.select(["timestamp", "symbol", RV_COL]).drop_nulls(), on=["timestamp", "symbol"])
    .with_columns((pl.col("iv_atm") - pl.col(RV_COL)).alias("vrp_proxy"))
    .join(
        dev[PRIMARY_LABEL].select(["timestamp", "symbol", PRIMARY_LABEL]),
        on=["timestamp", "symbol"],
    )
    .drop_nulls(["vrp_proxy", PRIMARY_LABEL])
)
median_cross_section = int(baseline.group_by("timestamp").len()["len"].median())
min_obs = median_cross_section // 2

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="vrp_proxy",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 时间顺序被打乱后，计算 HAC 自协方差就失去了意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=LONGEST_WINDOW)

# 显示文字：基准：以隐含波动率减去已实现波动率预测 `{PRIMARY_LABEL}`，共 `{baseline.height:,}` 行
print(
    f"Baseline: implied minus realised volatility against {PRIMARY_LABEL}, {baseline.height:,} rows"
)
# 显示文字：横截面中位数为 `{median_cross_section}` 只股票，最低要求为 `{min_obs}` 只
print(f"  median cross-section {median_cross_section} names, minimum {min_obs}")
# 显示文字：纳入评分的交易日为 `{stats['n_periods']:,}` 个，平均 IC 为 `{stats['mean_ic']:.4f}`
print(f"  sessions scored {stats['n_periods']:,}, mean IC {stats['mean_ic']:.4f}")
# 显示文字：HAC t 统计量为 `{stats['t_stat']:.2f}`，Bartlett 滞后阶数为 `{stats['effective_lags']}`；朴素 t 统计量为 `{stats['naive_t_stat']:.2f}`，p 值为 `{stats['p_value']:.3g}`
print(
    f"  HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 在 950 个可评分交易日中，每日横截面至少有 123 只股票。方差风险溢价对持有至到期标签的平均信息系数为 -0.0100。方向与假设相反：期权定价所含波动率比近期已实现波动率高得越多，其卖出跨式组合的收益反而倾向于越低。朴素标准误得到 t 统计量 -3.21；使用 23 阶 Bartlett 滞后的 Newey–West 校正后，t 值降至 -1.06，p 值为 0.291。表面上的显著性完全来自把重叠观测当作额外证据。后续特征需要超过的门槛是平均 IC 为 -0.0100，而数据无法将它与零区分开。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 输出文件与审计记录
#
# 每个标签文件旁边都写入一份小型 JSON 文件。几个月后，读者面对一份 Parquet 文件和一个靠它训练的模型，会问：这还是模型当时看到的那份数据吗？文件内各值的短哈希可直接回答。记录的其余部分说明哈希覆盖什么、数据来自哪里，包括行数、确定一行身份的列、写出文件的笔记本，以及上游各数据框的哈希。没有上游哈希，就无法区分这次重跑用的是重新下载后已更新的期权链，还是原先那一份。
#
# 一行由日期、标的名称和该标的上的具体期权结构（`instrument_id`）共同标识。一只股票可能对应多种结构，将标签与同一持仓的特征相连时，三个键缺一不可。
#
# `case_studies/utils/cv_window.py` 根据 `config/setup.yaml` 以及这里写出的标签 Parquet 文件的时间范围，为每个标签推导模型训练使用的交叉验证折。因此，哪些行进入这些文件，决定了各折的边界。

# %%
KEYS = ["timestamp", "symbol", "instrument_id"]
for name in LABEL_NAMES:
    extra = {"market_data": MARKET_DATA_DIGEST} if name == PRIMARY_LABEL else {}
    inputs = {"contract_returns": CONTRACT_DIGEST} | (
        {"hedge_path": HEDGE_DIGEST} if "_dh_" in name else extra
    )
    # 主要标签自带结算日期。建模笔记本利用该日期确定每行的标签终点，不能套用固定期限。
    columns = [name, "dte_calendar"] if name == PRIMARY_LABEL else [name]
    record = write_artifact(
        panel.drop_nulls(name).select(
            "timestamp", "symbol", pl.lit(INSTRUMENT_ID).alias("instrument_id"), *columns
        ),
        LABELS_DIR / f"{name}.parquet",
        keys=KEYS,
        written_by="02_labels",
        inputs=inputs,
    )
    # 显示文字：`{name}`.parquet：`{record['n_rows']:,}` 行，摘要为 `{record['digest']}`
    print(f"{name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 这里给出第 7.2 节要求的标签定义审计记录，每种标签一行，全部取自上文实际计算的值。缓冲期与结果期限分开列示，因为在本例中二者取值不同。缓冲期按自然日声明，必须覆盖最晚的结算；结果期限则用于衡量标签重叠。

# %%
READERS = {
    PRIMARY_LABEL: "04_model_based_features.py, 05_evaluation.py, and every model and "
    "backtest stage through the shared loaders, as labels.primary",
    "fwd_ret_10d": "90_ic_diagnostic.py",
    "fwd_ret_dh_10d": "05_evaluation.py and 90_ic_diagnostic.py",
}
# 显示文字：标签审计记录——每种标签的交叉验证缓冲期均为 `{LABEL_BUFFER}`
print(f"\nLabel audit record - cross-validation buffer {LABEL_BUFFER} for every label")
for name in LABEL_NAMES:
    primary, frame = name == PRIMARY_LABEL, dev[name]
    window = PRIMARY_WINDOW if primary else HORIZONS[name]
    exit_leg = "cash settlement at intrinsic value" if primary else "mid of the same contract"
    when = (
        f"variable: {resolution['window'].min()}-{LONGEST_WINDOW} sessions of exposure"
        if primary
        else f"fixed at {window} sessions from entry"
    )
    # 显示文字：`{name}`
    #   入场锚点     信号发出一个交易日后卖出跨式组合的中间价
    #   退出方式     `{exit_leg}`
    #   持有期       `{window}` 个交易日`{(' (median)' if primary else '')}`
    #   确定结果时间 `{when}`
    #   重叠         同一标的的相邻交易共用 `{window - 1}` 个交易日
    #   基准分布     均值 `{frame[name].mean():+.5f}`，正收益比例 `{(frame[name] > 0).mean():.3f}`
    #   下游使用者   `{READERS.get(name, 'nothing downstream; written for comparison here')}`
    print(
        f"\n{name}\n  anchor       mid of the straddle sold one session after the signal"
        f"\n  exit         {exit_leg}"
        f"\n  horizon      {window} sessions{' (median)' if primary else ''}"
        f"\n  resolution   {when}"
        f"\n  overlap      {window - 1} sessions shared by consecutive trades in one name"
        f"\n  base rate    mean {frame[name].mean():+.5f}, share positive {(frame[name] > 0).mean():.3f}"
        f"\n  consumed by  {READERS.get(name, 'nothing downstream; written for comparison here')}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签文件记录了什么，还应覆盖哪些交易
#
# 对于这个阶段刚写出的文件，有两个问题，现存的行只能回答其中之一。第一个问题是每列里有什么：空值有多少，恰好为零的占比是多少，极端值与分布主体相距多远，是否存在常数列。超过阈值只意味着需要解释，本身不能给出结论。经 Delta 对冲的期权收益*本来就可能*厚尾且不对称，但指出这一点不能代替实际测量。
#
# 第二个问题是覆盖范围，需要一个独立于已有标签的分母。**参照集是 `panel`**，也就是各标的上所有可能开立跨式仓位的决策日，原则上这些位置都可能生成标签。若只把一个标签与另外六个比较，七个标签同时缺失的日期就会被掩盖。
#
# 七种标签允许缺失的范围不同，而这个差别正是检验的重点。固定期限的变体持有固定数量的交易日，对各标的历史末尾的 `horizon` 个交易日无需给出标签。**主要标签根本没有固定期限**：每行在自身合约结算时才确定，其前瞻窗口由该合约所需时间决定。因此，应按实际观测的最长窗口预留尾部范围。若使用中位数，就会把正确封存边界的三分之二误报为缺陷。计数按标的分别进行。最后验收需要解释的是余下部分，即各标的自身覆盖区间内部缺失的键。

# %%
expected_keys = (
    panel.select(["timestamp", "symbol"])
    .unique()
    .with_columns(pl.lit(INSTRUMENT_ID).alias("instrument_id"))
)
# 显示文字：合约面板有 `{expected_keys.height:,}` 个（交易日，标的）决策键，覆盖 `{expected_keys['symbol'].n_unique()}` 个标的和 `{expected_keys['timestamp'].n_unique()}` 个交易日
print(
    f"contract panel: {expected_keys.height:,} (session, underlying) decision keys across "
    f"{expected_keys['symbol'].n_unique()} underlyings and "
    f"{expected_keys['timestamp'].n_unique()} sessions\n"
)
for name in LABEL_NAMES:
    written = panel.drop_nulls(name).select(
        "timestamp", "symbol", pl.lit(INSTRUMENT_ID).alias("instrument_id"), name
    )
    budget, why = (
        (LONGEST_WINDOW, f"variable settlement, longest observed window {LONGEST_WINDOW} sessions")
        if name == PRIMARY_LABEL
        else (HORIZONS[name], f"{HORIZONS[name]}-session forward window past the end of the sample")
    )
    report = quality_report(
        written,
        name=name,
        key_columns=KEYS,
        expected=expected_keys,
        keys=KEYS,
        entity=["symbol", "instrument_id"],
        session="timestamp",
        expected_missing={
            "trailing": (budget, why),
            "interior": (None, "the same contract carries no mid at the far end of the window"),
        },
    )
    render_quality_report(report)

    # 关于区间内部缺失的说明是一项需要检验的判断。D 节已建好检验工具：`CAUSES` 为每一行未生成的标签指定唯一成因；对固定期限标签，此处关注 `no quote at exit`，即建仓时的那份合约在窗口终点交易日没有报价。面板当天是否还存在一行不能说明问题，因为那行是新换入的跨式合约，并非实际持有的合约。因此，要用这份归因记录核对区间内部缺失的键。
    interior = report.get("missing_classified")
    if name != PRIMARY_LABEL and interior is not None:
        interior = interior.filter(pl.col("where") == "interior")
        if interior.height:
            # 经 Delta 对冲的标签还要求沿持仓路径每天都有该合约报价，因此两种缺失成因都应计入；未对冲标签只有一种。
            reasons = [CAUSES[name]["no quote at exit"]]
            if "incomplete hedge path" in CAUSES[name]:
                reasons.append(CAUSES[name]["incomplete hedge path"])
            unquoted = (
                panel.filter(pl.any_horizontal(*reasons))
                .select("timestamp", "symbol")
                .unique()
                .join(
                    interior.select("timestamp", "symbol"), on=["timestamp", "symbol"], how="semi"
                )
                .height
            )
            # 显示文字：区间内部缺失 `{interior.height:,}` 个键，涉及 `{interior['symbol'].n_unique()}` 个标的；其中 `{unquoted:,}` 个在窗口所需日期没有建仓合约的报价
            print(
                f"  interior: {interior.height:,} key(s) across "
                f"{interior['symbol'].n_unique()} underlyings; the contract entered is unquoted "
                f"where the window needs it for {unquoted:,} of them"
            )
    print()

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收结论
#
# **七种标签均已完成，在所有案例中，只有本例的缺口主要不在样本两端。** 合约面板提供 360,837 个决策键，横跨 627 个标的、1,258 个交易日。覆盖率从 `fwd_ret_5d` 的 98.14% 到 `fwd_ret_dh_10d` 的 89.75% 不等。缺失几乎都发生在各标的自身区间*内部*，而非最后一个交易日之后。这与其他所有案例相反，只看覆盖率会掩盖这一点。
#
# 原因在于，计算跨式组合收益需要窗口两端都能给**同一份合约**定价；对冲变体还需要中间每个交易日的报价。某标的在决策日有跨式报价，但十个交易日后没有原合约报价，就生成不了标签。即使面板在后一天有行，也只是新换入的合约，不能证明原持仓有报价。D 节的归因表给出了检验结果：**对区间内部缺失的键，`fwd_ret_5d` 有 95.6% 得到解释，`fwd_ret_10d` 有 99.2%，两种经 Delta 对冲的标签均为 100%**。后两者需要完整的每日对冲路径，因此更常缺失，归因覆盖也更完整。
#
# **不同持有期限的排序完全符合这一机制。** 十个交易日比五个交易日缺失更多，因为窗口越长，越容易遇到合约没有报价。同一期限内，对冲变体又比未对冲变体缺失更多，因为前者要求每日都有报价，后者只需首尾两日。`fwd_ret_dh_10d` 的覆盖率为 89.75%，正是两项要求共同作用的结果。这取决于期权面板提供哪些报价，并非本阶段处理所造成。
#
# **主要标签按实际观测到的最长窗口验收。** `ret_to_expiry` 在各合约自己的结算日确定，没有固定期限。若按中位数预留末端范围，会把正确封存边界的三分之二误报为缺陷。采用实际最长窗口时，覆盖率达到 98.03%，仍有 29 个键未找到解释。
#
# **七种标签中没有任何一列越过分布检查阈值。** 没有常数列，也没有非有限值。卖出跨式组合的收益上限为收到的权利金，下方无界，因此不对称和左尾来自工具本身，并非应当缩尾处理的异常值；此处没有对任何值进行截断。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **在期权面板上，前瞻收益来自同一合约的一次完整开仓和平仓。** 30 天期平值记录每天对应不同合约；简单地把价格列平移并求差，会把换约带来的价格变化当成利润。应到原始期权链查找实际持有的合约。
# 2. **为每行未生成的标签确定一个成因，并使归因汇总与缺失总数相符。** 退出时无报价、权利金从未有过报价、对冲路径中断或者到期日超出价格面板，都可能在不触发异常的情况下导致缺失。要求总数勾稽相符，才能发现扫一眼行数会漏掉的问题。
# 3. **以持仓结算日期划出留出集。** 若结算日写在合约条款里，而不是固定几个交易日后，边界就应取实际结算日。在留出期之前建仓、在留出期内到期的交易也属于留出集。
# 4. **持有窗口相互重叠时，行数会夸大证据量。** 有效观测数衡量按行计算究竟多算了多少；标准误纳入同样的重叠后，原本看似有决定性的 t 统计量就可能与零无法区分。
# 5. **评价基准强弱之前，先查方向是否符合假设。** 在这个股票池里，方差风险溢价的方向与假设相反。这是横截面上的事实，围绕溢价平均水平的论证会漏掉它。
#
# **已知局限。** 开仓与平仓均按中间价计，交易者实际成交并非如此。`15_costs.py` 会对开仓半价差和佣金做参数扫描；主要标签能免去平仓半价差，仅仅因为现金结算无需平仓成交。Delta 对冲在收盘时调整，假设调仓免费。股票池包含所有能以相同行权价配出有报价跨式组合的标的，流动性筛选留到下游。基准只使用一个信号，已实现波动率也只取一个月。
#
# **下一步**：`03_financial_features.py` 在同一面板上构造波动率曲面、期限结构和合约状态特征；`05_evaluation.py` 首次检验这些特征对这里写出的标签有多大预测力。
