# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# <a id="crypto-perps-funding-feature-engineering"></a>
#
# # 加密货币永续合约资金费率：特征工程
#
# 永续合约没有到期日，将其价格与现货价格联系起来的唯一机制，是持仓双方之间的资金费支付。资金费按资金费率结算，费率的正负决定谁向谁付款：费率为正时，多头头寸持有者向空头头寸持有者付款；费率为负时，付款方向相反。费率的正负主要取决于合约成交价相对现货价格的偏离，但交易所还会计入一个很小的利息项，因此即使合约成交价略低于现货，多头仍有可能付款。资金费通常每八小时结算一次，但交易所可以缩短个别合约的结算间隔。B 节统计了这种情况在本样本中出现的次数。
#
# 交易所计算资金费率的依据是**溢价指数**，这是交易所自行发布的指标，用于衡量合约价格偏离其跟踪的现货价格的程度。“溢价指数”在这里涉及两个取值，本笔记本的特征只使用其中一个：资金费率公式取截至结算时刻的整个区间内溢价指数的时间加权平均值，再计入利息项并施加限幅；下文的特征读取的是 `premium_index_close`，即每根八小时 K 线收盘时的指数值。凡是用于给合约做相对排名的特征，都是对该序列和已结算资金费率的变换。另有少数特征描述排名形成时的条件，数据另有来源：用合约自身的价格计算波动率，用时间戳判断一行数据属于每日三次结算中的哪一次，用配置确定手续费档位。对每个特征，首先要问的是它在当时是否可知，然后才谈得上预测能力：在结算时，哪些观测值已经公布？特征又如何利用这些观测值？
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在编写特征计算代码前，说明特征的时序约定，即回看长度和信息滞后
# - 将数据提供方给每根 K 线标注的开盘时间改为其完整数据可知的时间，并理解为什么后续所有移位、连接和窗口运算都沿用这一决定
# - 验证剔除较晚的结算数据后，每个特征值都保持不变，从而区分回看统计量与用全样本拟合的统计量
# - 在把特征集交给模型之前，考察其尺度、离散程度、冗余性和衰减速度
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 对应章节、前置条件与产物
#
# 对应第 8 章。通过 `load_crypto_perps()` 读取永续合约的八小时 K 线和溢价指数，通过 `load_funding_rates()` 读取 Binance 官方结算序列，并读取 `config/setup.yaml`。输出 `features/financial.parquet` 及其 `.digest.json` 附属文件。[`04_model_based_features`](04_model_based_features.ipynb) 读取该产物，在此基础上逐折拟合市场状态和波动率特征；[`05_evaluation`](05_evaluation.ipynb) 也读取该产物，检验其中是否有特征具备预测能力。[`02_labels`](02_labels.ipynb) 给前瞻收益率标注时间戳的方式与 B 节给这些特征标注时间戳的方式相同，因此时间戳相同的特征行和标签行对应同一次决策。本笔记本全程不读取标签。

# %%
# 中文说明
# 加密货币永续合约资金费率：特征工程。
"""Crypto Perps Funding: Feature Engineering."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import yaml
from IPython.display import display
from ml4t.engineer.features.ml import percentile_rank_features

from case_studies.crypto_perps_funding.funding_data import load_funding_rates
from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.feature_engineering import (
    EPS,
    assert_values_agree,
    assign_families,
    contiguous_run,
    cross_sectional_percentile,
    families_from_config,
    family_coverage,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    rolling_zscore,
    trailing_volatility,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_crypto_perps
from utils.paths import get_case_study_dir

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("crypto_perps_funding")
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# `START_DATE` 未设置，因此下面的加载器返回每个永续合约的完整历史数据。读者可以通过 Papermill 改设该参数，在较短的时间窗口上运行本笔记本。合约数量没有相应的上限：同一结算时点的特征会将每个永续合约与当时正在交易的其他合约一起排名，缩小合约范围会改变每个合约的这类特征值。

# %% tags=["parameters"]
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 所有窗口、截断界限、手续费档位、待排名的列和留出集边界都在 `config/setup.yaml` 中声明，并在此处绑定到变量。如果在单元格里直接写入窗口长度，同一个数值就有了两份，而预热审计和时序图都必须与之吻合；只要修改其中一份，两份就会不一致。每个窗口映射的格式都是 `suffix: bars`：有些特征族的输出名称用小时表示窗口长度，另一些则用天。这套命名规则是后续各阶段读取数据所依据的模式。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
features_cfg = setup["features"]
FAMILIES = families_from_config(setup)
W = features_cfg["windows"]
CLIP = features_cfg["clip"]
MAJORS = set(features_cfg["majors"])
RANKED = features_cfg["ranked"]
REDUNDANCY_CUT = features_cfg["redundancy_cut"]
BAR_HOURS = features_cfg["bar_hours"]
BARS_PER_YEAR = setup["evaluation"]["periods_per_year"] * 24 / BAR_HOURS
HOLDOUT_START = datetime.fromisoformat(setup["evaluation"]["holdout_start"]).replace(tzinfo=UTC)
WINDOW_END = datetime.fromisoformat(setup["evaluation"]["holdout_end"]).replace(
    tzinfo=UTC
) + timedelta(days=1)

# 显示文字：已声明 `{len(FAMILIES)}` 个特征族，结算 K 线周期为 `{BAR_HOURS}` 小时
print(f"{len(FAMILIES)} declared families, {BAR_HOURS}-hour settlement bars")
# 显示文字：留出集始于 `{HOLDOUT_START.date()}`；D 节将剔除留出集后重建面板
print(f"Holdout opens {HOLDOUT_START.date()}; Section D rebuilds the panel without it")

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 按策略假设，哪些量应当包含信息
#
# 这是一项关于持仓拥挤程度的横截面假设。当永续合约的成交价高于现货指数时，多头向空头支付资金费以维持持仓，支付额的大小衡量了持仓偏向一侧的程度。预计在随后的几个结算期内，持仓者支付资金费最多的永续合约，其表现将落后于合约池中的其他合约。由此引出三点。
#
# **信号族**来自资金费率及计算该费率所用的溢价。原始溢价既不能跨合约直接比较，也不能跨市场状态直接比较，因此采用四种表示：原始水平、相对自身历史的 z 分数、同一结算时点的横截面百分位，以及回归速度。效应究竟体现在哪种表示上，是 `05_evaluation` 要检验的问题。
#
# **条件变量**描述市场状态。在平静的一周里，拥挤持仓的消退方式与连环强平时不同。连环强平期间，价格下跌迫使杠杆头寸平仓，平仓又进一步压低价格，引发更多强平。因此矩阵也包含溢价和价格各自的离散程度、短期与长期波动率之比、溢价持续性指标和结算时段。这些特征不用于给合约排名，而是描述排名形成时的环境。特征登记表的 `role` 列记录的正是这一用途，单凭数值无法用任何断言推断出来。
#
# **失效情形**在声明特征族时就一并说明，无须等到事后才发现：交易所对资金费率施加固定限幅，因此恰恰在最重要的市场状态下，费率触及界限后便不再变化；动量和均值回归又以相反的符号解读同一序列，模型同时使用两者时，其作用可能相互抵消。登记表中所有信息滞后均为零，B 节将说明其依据。

# %%
register_frame(FAMILIES).select(["family", "role", "inputs", "lookback (bars)", "lag (bars)"])

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入及其可观测性
#
# Binance 用每根 K 线的**开盘**时间标注时间戳，因此标为午夜的一行所记录的收盘价、成交量和溢价指数，要到八小时后才能得知。在执行任何连接、移位或筛选之前，先将序列的时间戳调晚一个 K 线周期，得到的 `timestamp` 就是该根完整 K 线可用的时点。[`02_labels`](02_labels.ipynb) 也以同样的方式调整时间戳，因此时间戳相同的特征行和标签行对应同一次决策。
#
# 官方结算序列无须这样移位。它的 `calc_time` 就是结算时刻。费率取截至该时刻的区间内溢价的时间加权平均值，加上利息项，再按交易所规则限幅。因此，在某一时间戳，`funding_rate` 的最新输入也以该时刻为时间戳。如果时间对齐有误，下面最后两行就能揭示问题：由截至其标注时刻的区间决定的费率，会与该区间的收益率联动；如果时间戳早标了一根 K 线，它就会与标注时刻之后那个区间的收益率联动。
#
# 有一个特征按资金费率序列自身的结算时间求和，而不是在八小时面板上取固定行数。当溢价大幅偏离其区间时，Binance 可以将合约的结算间隔缩短至两小时或四小时，这时七天内的结算次数就会超过二十一次。固定取二十一行求和会遗漏实际发生的现金流，因此七天总额按七天的*时间*窗口计算，计入窗口内的所有结算。下方输出的缩短间隔数说明了样本受影响的范围。
#
# **C 节每个按合约计算的窗口都以结算期计数，但面板并非每期都有一行。** 2022 年发生了两次数据中断，分别持续两天和三天，交易所在此期间没有发布部分合约的 K 线。因此，有时上一行记录已是几天前的数据。直接沿永续合约的数据行移位或滚动计算，会把跨越中断的价格变动当成一个结算期的收益，也会把跨越中断的窗口当成只覆盖其标称时长。`_run` 为每个永续合约的各段连续结算记录编号，下面所有窗口都按 `SERIES = ["symbol", "_run"]` 分组计算：窗口跨越缺口时不返回值，缺口过后重新预热。下面输出的计数说明这些缺口将面板分成了多少段。

# %%
available_at = (pl.col("timestamp") + pl.duration(hours=BAR_HOURS)).alias("timestamp")
prices = (
    load_crypto_perps(frequency=f"{BAR_HOURS}h", start_date=START_DATE)
    .with_columns(available_at)
    .filter(pl.col("timestamp") < WINDOW_END)
    .sort(["symbol", "timestamp"])
)
funding = load_funding_rates(symbols=prices["symbol"].unique().to_list())
required = {"open", "high", "low", "close", "volume", "premium_index_close"}
assert not required - set(prices.columns), (
    f"loader missing {sorted(required - set(prices.columns))}"
)

cashflow_label, cashflow_days = next(iter(W["funding_cashflow"].items()))
cashflows = (
    funding.with_columns(pl.col("funding_rate").clip(lower_bound=0.0).alias("_paid"))
    .rolling(
        index_column="timestamp", period=f"{cashflow_days}d", group_by="symbol", closed="right"
    )
    .agg(pl.col("_paid").sum().alias(f"cum_positive_funding_{cashflow_label}"))
)
panel = (
    prices.join(
        funding.select("timestamp", "symbol", "funding_rate"),
        on=["timestamp", "symbol"],
        how="left",
    )
    .join(cashflows, on=["timestamp", "symbol"], how="left")
    .with_columns(
        contiguous_run("timestamp", "symbol", size=timedelta(hours=BAR_HOURS)).alias("_run")
    )
)
SERIES = ["symbol", "_run"]
observability = panel.sort(["symbol", "timestamp"]).select(
    pl.corr(pl.col("funding_rate"), pl.col("close").log().diff().over(SERIES)).alias("backward"),
    pl.corr(
        pl.col("funding_rate"), pl.col("close").log().diff().over(SERIES).shift(-1).over(SERIES)
    ).alias("forward"),
)
# 显示文字：`{len(panel):,}` 根结算 K 线，涵盖 `{panel['symbol'].n_unique()}` 个永续合约
print(f"{len(panel):,} settlement bars over {panel['symbol'].n_unique()} perpetuals")
# 显示文字：其中 `{panel['funding_rate'].is_not_null().mean():.4%}` 有官方结算记录
print(f"{panel['funding_rate'].is_not_null().mean():.4%} of them carry an official settlement")
# 显示文字：`{funding.filter(pl.col('funding_interval_hours') != BAR_HOURS).height}` 个缩短的结算间隔
print(f"{funding.filter(pl.col('funding_interval_hours') != BAR_HOURS).height} shortened intervals")
# 显示文字：`{panel.select(SERIES).n_unique() - panel['symbol'].n_unique()}` 个缺口将永续合约的 `{BAR_HOURS}` 小时 K 线历史分段
print(
    f"{panel.select(SERIES).n_unique() - panel['symbol'].n_unique()} gaps in the "
    f"{BAR_HOURS}-hour bars split a perpetual's history"
)
# 显示文字：资金费率与其计算区间收益率的相关系数： `{observability['backward'][0]:+.4f}`
print(f"funding against the interval it is computed from: {observability['backward'][0]:+.4f}")
# 显示文字：资金费率与下一区间收益率的相关系数：     `{observability['forward'][0]:+.4f}`
print(f"funding against the interval that follows it:     {observability['forward'][0]:+.4f}")

# %% [markdown]
# <a id="what-is-actually-in-the-panel"></a>
#
# ### 面板实际包含哪些数据
#
# 合约池是固定的十九个永续合约，面板则是非平衡的：每个合约从 Binance 上市之日起进入面板，不回填此前的数据。下表列出后文用到的三项属性，[`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 对合约池有完整说明。
#
# **首次结算**是合约在面板中提供的第一根 K 线所对应的日期。这些日期各不相同，形成了非平衡面板，因此 C.5 按当时有报价的合约数对横截面位置做归一化，而不固定按十九个合约计算。**溢价缺失数**统计交易所未发布溢价指数的 K 线数。E 节衡量的就是这些缺口造成的损失，而缺口在各合约间的分布并不均匀。**手续费档位**对应 `cost_tier_alt` 特征，记录的是一项假设，而非实测结果：配置假定规模最大的五个合约可以被动挂单成交，按两个基点支付挂单手续费，其余合约必须主动吃单，支付四个基点。矩阵纳入该特征，仅供模型用作条件变量。它不决定后续任何环节的交易费用，因为回测配置对所有合约收取相同费率的佣金。因此，报告结果中两组之间若有差异，来源是模型使用了这一列，而不是某一组支付了更高的手续费。

# %%
universe = (
    panel.group_by("symbol")
    .agg(
        pl.col("timestamp").min().dt.date().alias("first settlement"),
        pl.len().alias("bars"),
        pl.col("premium_index_close").is_null().sum().alias("missing premium"),
    )
    .with_columns(
        pl.when(pl.col("symbol").is_in(list(MAJORS)))
        .then(pl.lit("maker"))
        .otherwise(pl.lit("taker"))
        .alias("fee tier")
    )
    .sort(["first settlement", "symbol"])
)
with pl.Config(tbl_rows=universe.height, tbl_cols=universe.width):
    display(universe)

# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 特征构建：每小节一个特征族
#
# <a id="c1-carry-the-funding-rate-and-the-premium-it-is-computed-from"></a>
#
# ### C.1 持有收益：资金费率及计算费率所用的溢价
#
# z 分数是一种共用的回看计算：用当前值减去截至该行的历史窗口均值，再除以同一窗口的标准差。案例辅助函数用一个很小的下限 `EPS` 防止分母为零，这样即使序列在整个窗口内毫无变化，也能返回有界数值，避免除以零。这个下限无法补救根本算不出标准差的窗口：尚未填满或含有缺失观测值的窗口，在施加下限前是空值，之后仍是空值。对 z 分数本身做截断，则是配置中明确作出的选择，而非防止计算错误的措施；否则，结算日的一个异常值就会决定模型读到的数值尺度。
#
# 没有现成的库函数计算这里的半衰期，因此在本地实现。半衰期是已结算资金费率的偏离衰减一半所需的时间，由滚动 AR(1) 系数推算。该系数是将费率对其前一期值做回归所得的斜率，$\rho = \mathrm{Cov}(r_t, r_{t-1}) / \mathrm{Var}(r_{t-1})$。它是斜率；若计算相关系数，分母应为两个标准差的乘积。以 $\rho$ 为公比按几何级数衰减的序列，经过 $-\log 2 / \log|\rho|$ 个周期减半。两个矩都用回看窗口计算，无须在全样本上估计。当系数接近一、隐含半衰期趋于无穷时，对结果做截断。
#
# 这里有两项选择值得说明，因为读者用自己的数据构建同一特征时也会遇到。第一，先检查分母是否**为正**，而不是把 `EPS` 设为分母下限。只有当下限远低于它要保护的量时，才起保护作用。这取决于量的单位，与代码本身无关：这里的分母是费率的方差，而费率的典型量级是一个基点，平方后整个分布都靠近下限。定义下方的实测结果给出了下限在这一分布中的位置。如果下限落在分布内部，设置下限就从保护计算变成了决定结果；此时真正需要的保护是检查分母是否为正。
#
# 第二，系数无法估计时，没有一个适用于所有情况的合理默认值，因此要逐种明确处理，而不是统统归入一个 `otherwise` 分支。在回看窗口的矩可以算出之前，系数不存在，该列为空值。如果系数恰好为零，表示序列**已经**回归，因此半衰期取配置的下限。另一种看似自然的做法是给这些行赋予窗口长度，结果却会把持续性最弱的行报告为衰减最慢的行。


# %%
def carry_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 资金费率与溢价的水平、按离散程度标准化后的值，以及回归速度。
    """Funding and premium level, dispersion-normalized, and the reversion speed."""
    z = CLIP["zscore"]
    df = df.with_columns(
        [
            rolling_zscore("premium_index_close", bars, SERIES)
            .clip(-z, z)
            .alias(f"premium_zscore_{label}")
            for label, bars in W["premium_zscore"].items()
        ]
        + [
            rolling_zscore("funding_rate", bars, SERIES)
            .clip(-z, z)
            .alias(f"funding_rate_zscore_{label}")
            for label, bars in W["funding_zscore"].items()
        ]
        + [pl.col("premium_index_close").alias("premium_level")]
    )
    for label, bars in W["funding_half_life"].items():
        df = funding_moments(df, bars).with_columns(
            half_life(bars, clip_variance=False, zero_to_window=False).alias(
                f"funding_half_life_{label}"
            )
        )
    return df.drop("_cov", "_var")


def funding_moments(df: pl.DataFrame, bars: int) -> pl.DataFrame:
    # 中文说明
    # 结算费率序列与其滞后一期值的回看协方差，以及该滞后值的回看方差。
    """Trailing covariance of the settlement series with its own lag, and the lag's variance."""
    lagged = pl.col("funding_rate").shift(1).over(SERIES)
    return df.with_columns(
        (
            (pl.col("funding_rate") * lagged).rolling_mean(bars).over(SERIES)
            - pl.col("funding_rate").rolling_mean(bars).over(SERIES)
            * lagged.rolling_mean(bars).over(SERIES)
        ).alias("_cov"),
        lagged.rolling_var(bars, ddof=0).over(SERIES).alias("_var"),
    )


def half_life(bars: int, *, clip_variance: bool, zero_to_window: bool) -> pl.Expr:
    # 中文说明
    # 由回看 AR(1) 系数推算的半衰期，可分别启用两种缺陷。
    #
    # 两个标志都不对应某个特定的历史版本。每个标志各自复现该估计量的一种错误，使下方单元格可以针对每种错误分别做断言，无须依赖修复时一同编写的测试样例。
    """Half-life implied by the trailing AR(1) coefficient, with two defects switchable.

    Neither flag reproduces a particular past revision; each reproduces a way this estimator
    can be wrong, so the cell below can assert against each rather than against a fixture
    written beside the fix.
    """
    floor, ceiling = CLIP["half_life"]
    if clip_variance:
        # 给分母设下限，用截断代替正值检查，
        # 因此即使方差非正，仍会执行除法并返回数值，而非空值。
        rho = (pl.col("_cov") / pl.col("_var").clip(lower_bound=EPS)).clip(
            -CLIP["ar1"], CLIP["ar1"]
        )
    else:
        rho = (
            pl.when(pl.col("_var") > 0)
            .then(pl.col("_cov") / pl.col("_var"))
            .clip(-CLIP["ar1"], CLIP["ar1"])
        )
    if zero_to_window:
        # 系数接近零时，将半衰期设为窗口长度，
        # 并保留这类分支通常会在内部对对数值做的截断。
        return (
            pl.when(rho.is_null())
            .then(None)
            .when(rho.abs() > 1 / bars)
            .then(-np.log(2) / rho.abs().log().clip(lower_bound=-10))
            .otherwise(pl.lit(float(bars)))
            .clip(floor, ceiling)
        )
    return (
        pl.when(rho.is_null())
        .then(None)
        .when(rho == 0)
        .then(pl.lit(floor))
        .otherwise(-np.log(2) / rho.abs().log())
        .clip(floor, ceiling)
    )


# %% [markdown]
# `EPS` 是否适合作为分母下限，取决于这个面板采用的单位，直接测量比推理更省事。将回看方差与下限直接比较：如果下限落在分布主体内，而非分布下方，那么方差低于下限的行会直接用这个下限作分母，所得半衰期便取决于该常数，而非费率本身。在任何序列上复用共用的 epsilon 之前，都值得做同样的比较：同一个量分别用百分比和基点表示，平方后相差四个数量级，两种表示中只有一种能高于固定下限。

# %%
_bars = W["funding_half_life"]["14d"]
_var = funding_moments(panel.sort(["symbol", "timestamp"]), _bars)["_var"]
_estimable = _var.drop_nulls()
# 显示文字：分母下限 EPS：                        `{EPS:.0e}`
print(f"denominator floor EPS:                        {EPS:.0e}")
# 显示文字：已结算资金费率的回看方差中位数： `{_estimable.median():.2e}`
print(f"median trailing variance of the settled rate: {_estimable.median():.2e}")
# 显示文字：方差可估计的行中低于该下限的比例：     `{(_estimable < EPS).mean():.2%}`
print(f"share of estimable rows below that floor:     {(_estimable < EPS).mean():.2%}")
# 显示文字：改用正值检查时被排除的比例：    `{(_estimable <= 0).mean():.2%}`
print(f"share the positivity test rejects instead:    {(_estimable <= 0).mean():.2%}")


# %% [markdown]
# 笔记本中的其他检查都没有约束这两个分支的行为。无论是重新给分母设下限，还是在系数接近零时返回窗口长度，预热审计和留出集隔离检查都能通过，两者都察觉不到底层估计量已发生变化。由于表达式定义在这个单元格里，单独的测试文件只能重新实现一遍表达式，结果自然会与编写测试时所参照的实现一致。
#
# 因此，估计量保留了两个标志，可以分别启用两种错误版本；然后在整个面板上，将笔记本实际输出的列与每个错误版本分别对照，执行断言。只要统计量定义在使用它的笔记本里，这种做法就值得借鉴：与准备固定测试样例相比，用开关复现错误可以更低的成本建立检验基准，而且数据变化后依然有效。必须分别对两种错误版本做断言，因为同时启用两种错误的检查无法说明它究竟检出了哪一种。

# %%
_sorted = panel.sort(["symbol", "timestamp"])
# `now` 直接取自 `carry_features` 的输出，不在这里重新计算。如果在这里显式指定标志后重算，
# 这个单元格就成了自己与自己比较，无论怎样修改 `carry_features`，检查都会通过。
_v = funding_moments(_sorted, _bars).select(
    carry_features(_sorted)["funding_half_life_14d"].alias("now"),
    half_life(_bars, clip_variance=True, zero_to_window=False).alias("eps_clipped"),
    half_life(_bars, clip_variance=True, zero_to_window=True).alias("both_defects"),
    ((pl.col("_var") > 0) & (pl.col("_var") < EPS)).alias("thin"),
)
_thin = _v.filter(pl.col("thin"))
_differs = (_thin["now"] - _thin["eps_clipped"]).abs() > 1e-9
# 预热行还没有可用于判断回归的系数，因此无法通过该分支得到窗口长度。
# 只在有系数的行中计算比例，否则仅凭预热行就可能通过检查。
_estimated = _v.filter(pl.col("both_defects").is_not_null())
_at_window = (_estimated["both_defects"] == float(_bars)).mean()
assert (_v["now"] == float(_bars)).sum() == 0, "a reverted coefficient reports the window length"
assert _differs.mean() > 0.5, "the variance is being clipped: thin rows agree with the EPS oracle"
assert _at_window > 0.01, "no row reaches the window length carrying both defects"
# 显示文字：有 `{_v['thin'].mean():.2%}` 的行方差为正，但低于共用下限
print(f"variance positive but below the shared floor on {_v['thin'].mean():.2%} of rows")
# 显示文字：在这些行中，若将分母设为该下限，`{_differs.mean():.2%}` 的行会得到不同的半衰期
print(f"  of those, {_differs.mean():.2%} would move if the denominator were floored there")
# 显示文字：有系数的行中，半衰期等于窗口长度的比例：两种缺陷同时存在时为 `{_at_window:.2%}`，现在为 0
print(f"at the window length, of rows with a coefficient: {_at_window:.2%} with both, 0 now")


# %% [markdown]
# <a id="c2-mean-reversion-where-the-premium-sits-in-its-own-recent-range"></a>
#
# ### C.2 均值回归：溢价在自身近期区间中的位置
#
# 滚动百分位用 `ml4t.engineer.features.ml.percentile_rank_features` 计算，它将当前溢价与截至当前时点的窗口内各值一起排名。这是*时间序列*百分位，并非横截面百分位。它回答的是“与这个合约近期的溢价相比，现在算高吗”，而 C.5 回答的是“与其他合约现在支付的水平相比，算高吗”。之所以将两者作为独立特征，是因为每当整个合约池同步变动时，两者就会给出不同的答案。


# %%
def mean_reversion_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 相对回看均值的偏离、在回看窗口分布中的位置，以及符号的持续性。
    """Deviation from a trailing mean, position in the trailing distribution, sign persistence."""
    windows = W["premium_quantile"]
    ranks = percentile_rank_features(RANKED, windows=list(windows.values()))
    return df.with_columns(
        [
            (pl.col(RANKED) - pl.col(RANKED).rolling_mean(bars).over(SERIES)).alias(
                f"premium_dev_mean_{label}"
            )
            for label, bars in W["premium_dev_mean"].items()
        ]
        + [
            ranks[f"rank_{bars}"].over(SERIES).alias(f"premium_quantile_pos_{label}")
            for label, bars in windows.items()
        ]
        + [
            (pl.col(RANKED) > 0)
            .cast(pl.Float64)
            .rolling_mean(bars)
            .over(SERIES)
            .alias(f"premium_persistence_{label}")
            for label, bars in W["premium_persistence"].items()
        ]
    )


# %% [markdown]
# <a id="c3-momentum-how-the-premium-got-where-it-is"></a>
#
# ### C.3 动量：溢价如何变动至当前水平
#
# 计算六个回看期限上的差分，再对这些差分做两组相减。加速度项将较短窗口与较长窗口作比较，因此，上个结算期走阔但整周总体收窄的溢价，与短期和整周均走阔的溢价，会得到不同的读数。


# %%
def momentum_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 六个期限上的溢价差分、资金费率的变化，以及两个加速度项。
    """Premium differences at six horizons, the funding-rate change, and two accelerations."""
    horizons = W["premium_momentum"]
    df = df.with_columns(
        [
            (pl.col(RANKED) - pl.col(RANKED).shift(bars).over(SERIES)).alias(
                f"premium_change_{label}"
            )
            for label, bars in horizons.items()
        ]
        + [
            (pl.col("funding_rate") - pl.col("funding_rate").shift(bars).over(SERIES)).alias(
                f"funding_rate_change_{label}"
            )
            for label, bars in W["funding_change"].items()
        ]
    )
    short, medium, long = list(horizons)[1:4]
    return df.with_columns(
        (pl.col(f"premium_change_{short}") - pl.col(f"premium_change_{medium}")).alias(
            "premium_accel_short"
        ),
        (pl.col(f"premium_change_{medium}") - pl.col(f"premium_change_{long}")).alias(
            "premium_accel_medium"
        ),
    )


# %% [markdown]
# <a id="c4-volatility-two-dispersions-that-are-not-the-same-quantity"></a>
#
# ### C.4 波动率：两种不同的离散程度
#
# 价格波动率通过共用的回看计算函数求得：以永续合约的对数收益率为输入，按本案例每年的 K 线数年化，使结果采用波动率的常用尺度，也便于与另外八个案例比较。溢价波动率则在本地计算，不做年化：溢价指数是有自身计量单位的比率，并非收益率，乘以时间平方根因子所得的数值也就不具有年化波动率的含义。


# %%
def volatility_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 回看窗口内溢价变动与价格变动各自的离散程度，以及短期与长期波动率之比。
    """Trailing dispersion of the premium and of the price, plus short-over-long ratios."""
    df = df.with_columns(
        [
            pl.col("_premium_change").rolling_std(bars).over(SERIES).alias(f"premium_vol_{label}")
            for label, bars in W["premium_volatility"].items()
        ]
        + [
            trailing_volatility("_log_return", bars, SERIES, periods_per_year=BARS_PER_YEAR).alias(
                f"price_vol_{label}"
            )
            for label, bars in W["price_volatility"].items()
        ]
    )
    short, medium, long, longest = list(W["premium_volatility"])
    cap = CLIP["vol_ratio"]
    return df.with_columns(
        (pl.col(f"premium_vol_{short}") / pl.col(f"premium_vol_{long}").clip(lower_bound=EPS))
        .clip(upper_bound=cap)
        .alias("vol_ratio_short"),
        (pl.col(f"premium_vol_{medium}") / pl.col(f"premium_vol_{longest}").clip(lower_bound=EPS))
        .clip(upper_bound=cap)
        .alias("vol_ratio_medium"),
    )


# %% [markdown]
# <a id="c5-cross-sectional-position-within-one-settlement"></a>
#
# ### C.5 单次结算时的横截面位置
#
# 三个统计量均用 `.over("timestamp")` 计算，因此每个统计量都读取该结算时点所有在交易的合约，不涉及其他日期。百分位采用共用的计算函数，以合约数加一为分母，使溢价最大的永续合约也不会落在上界。这样，该列表示的是横截面中的位置，而非名次除以最大名次。这一区别使数值能够跨日期比较，上表说明了它在这里为什么重要：面板是非平衡的，早期一次结算可能只有少数几个合约参与排名，后期则有十九个。如果名次除以最大名次，溢价最大的合约无论只超过两个合约还是超过十八个，都会位于刻度顶端。


# %%
def cross_sectional_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 溢价相对本次结算横截面中位数的偏差、溢价的横截面 z 分数，以及实付资金费率的离散程度。
    """Distance from the settlement's median, its z-score, and the dispersion of funding paid."""
    return df.with_columns(
        (pl.col(RANKED) - pl.col(RANKED).median().over("timestamp")).alias("premium_vs_median"),
        (
            (pl.col(RANKED) - pl.col(RANKED).mean().over("timestamp"))
            / pl.col(RANKED).std().over("timestamp").clip(lower_bound=EPS)
        )
        .clip(-CLIP["zscore"], CLIP["zscore"])
        .alias("premium_xs_zscore"),
        pl.col("funding_rate").std().over("timestamp").alias("xs_funding_dispersion"),
    )


# %% [markdown]
# <a id="c6-regime-and-calendar"></a>
#
# ### C.6 市场状态与日历特征
#
# 这里的振荡指标是相对强弱指数：取近期向上变动幅度占总变动幅度的比例，映射到零至一百的刻度上。因此，溢价若一直走阔，读数就接近一百；若一直收窄，读数就接近零。库函数 `ml4t.engineer.features.momentum.rsi` 实现了标准形式，这里特意没有使用它。它采用 Wilder 平滑法，这是一种递归平均，每个值都由前一个值计算而来，递归无法跳过缺失观测值：溢价指数存在缺口，合约遇到的第一个缺失值会传播到之后的每一个值。固定窗口平均则对两种情况都有明确的处理：窗口包含缺口时不返回值，缺口移出窗口后就能得到可用的数值。两者是不同的统计量，而非同一统计量的两种实现，因此这一列不称为 Wilder RSI。
#
# 结算时段和手续费档位是完全无须回看的两列：时段由时间戳决定，档位则由配置中声明的固定名单决定。


# %%
def regime_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 溢价持续性指标、有界振荡指标、结算时段和手续费档位。
    """Sustained-premium indicator, bounded oscillators, settlement slot and fee tier."""
    return df.with_columns(
        [
            pl.when(pl.col(RANKED) > 0)
            .then(1.0)
            .otherwise(-1.0)
            .rolling_mean(bars)
            .over(SERIES)
            .alias(f"premium_regime_{label}")
            for label, bars in W["premium_regime"].items()
        ]
        + [
            (
                100
                - 100
                / (
                    1
                    + pl.col("_premium_change").clip(lower_bound=0).rolling_mean(bars).over(SERIES)
                    / (-pl.col("_premium_change"))
                    .clip(lower_bound=0)
                    .rolling_mean(bars)
                    .over(SERIES)
                    .clip(lower_bound=EPS)
                )
            ).alias(f"premium_rsi_{label}")
            for label, bars in W["premium_rsi"].items()
        ]
        + [
            (pl.col("timestamp").dt.hour() // BAR_HOURS).cast(pl.Int32).alias("funding_session"),
            pl.when(pl.col("symbol").is_in(list(MAJORS)))
            .then(0)
            .otherwise(1)
            .cast(pl.Int32)
            .alias("cost_tier_alt"),
        ]
    )


# %% [markdown]
# <a id="c7-the-order-the-three-steps-run-in"></a>
#
# ### C.7 三个步骤的执行顺序
#
# 以上按单个永续合约自身历史计算的各项特征，计算步骤的先后无关紧要。同一结算时点的四个统计量则不同：空值筛选必须放在两组计算**之间**，不能等两组都算完再做。百分位、中位数和离散程度都是所在横截面的属性，因此最终不进入矩阵的合约也不能参与横截面计算；如果把它留下，每个入选合约的计算结果都会改变。先做筛选，再仅用保留下来的行计算横截面统计量。
#
# 这个顺序决定了读取哪个横截面，但还不能确保存在可用的横截面。z 分数和离散程度的计算都用到了当次结算的横截面标准差，而单个观测值的标准差没有定义。因此，如果某次结算筛选后只剩一个永续合约，这两项就都没有可写入的值。筛选由此增加第二个条件：只有至少 `MIN_CROSS_SECTION` 个永续合约通过筛选，该结算时点才能进入矩阵。中位数和百分位也遵循同一条件，因为在仅含一个合约的横截面中，相对位置没有意义。


# %%
def per_symbol_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在任何筛选之前，根据单个永续合约自身的历史计算的全部特征。
    """Everything computed from one perpetual's own history, before any gate."""
    return (
        df.sort(["symbol", "timestamp"])
        .with_columns(
            (pl.col(RANKED) - pl.col(RANKED).shift(1).over(SERIES)).alias("_premium_change"),
            pl.col("close").log().diff().over(SERIES).alias("_log_return"),
        )
        .pipe(carry_features)
        .pipe(mean_reversion_features)
        .pipe(momentum_features)
        .pipe(volatility_features)
        .pipe(regime_features)
    )


# 取二，因为至少有两个观测值才能定义横截面标准差。
# 这不是需要调优的参数，因此没有在配置中声明。
MIN_CROSS_SECTION = 2


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 将完整构建过程封装为一个函数，供 D 节在较短的面板上重新运行。
    """The whole construction, as one function Section D can re-run on a shorter panel."""
    trailing = per_symbol_features(df)
    eligible = trailing.drop_nulls(subset=[c for c in SYMBOL_COLS if c in trailing.columns])
    contested = eligible.filter(pl.len().over("timestamp") >= MIN_CROSS_SECTION)
    return contested.pipe(cross_sectional_features).with_columns(
        cross_sectional_percentile(RANKED, "timestamp").alias("premium_rank")
    )


# 两列持有收益数据在 B 节并入面板，并作为特征输出，因此在求差集前要把它们加回输入数据框自身的列集合；只求差集会漏掉这两列。
CARRIED = {"funding_rate", f"cum_positive_funding_{cashflow_label}"}
EXCLUDED = (set(panel.columns) | {"_premium_change", "_log_return"}) - CARRIED
XS_COLS = ["premium_vs_median", "premium_xs_zscore", "xs_funding_dispersion", "premium_rank"]

trailing = per_symbol_features(panel)
SYMBOL_COLS = sorted(c for c in trailing.columns if c not in EXCLUDED)
built = build_features(panel)
feature_cols = sorted(assign_families(SYMBOL_COLS + XS_COLS, FAMILIES))
# 显示文字：`{len(trailing):,}` 根 K 线，每根包含 `{len(SYMBOL_COLS)}` 个按合约计算的特征
print(f"{len(trailing):,} bars carrying {len(SYMBOL_COLS)} per-symbol features")
# 显示文字：`{len(built):,}` 根 K 线通过筛选，包含 `{len(XS_COLS)}` 个按结算时点计算的截面特征
print(f"{len(built):,} pass the gate and carry the {len(XS_COLS)} within-settlement features")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时序约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各种构造方法读取哪些数据
#
# 上文用了三类运算。**滚动**窗口以当前行为终点，向前回看固定次数的结算，始终使用 `.over(SERIES)`。因此，滞后一期指的是“该永续合约的上一次结算”，绝不是“文件中的上一行”。`SERIES` 中的连续区段标识保证了即使 K 线有缺口，这条约定也成立。**截面**统计量（C.5 中的三个统计量以及百分位排名）使用 `.over("timestamp")` 计算，只读取该结算时点的所有永续合约，不读取其他日期的数据。**按时间滚动**的聚合运算依照结算序列自身的时间轴计算七天现金流，因此也能涵盖交易所缩短了结算间隔的时段。三类运算都不会读取未来数据，D.2 和 D.3 会实际检验这一点。覆盖率图下方的 F4 将同一时序约定画了出来。
#
# <a id="d2-warmup"></a>
#
# ### D.2 预热期
#
# 回溯窗口必须积累足够多的结算记录才能产生数值，因此每个特征族开头都有一段空值，长度与其回溯期相同。核查程序会实际检查这段长度：如果窗口尚不可能填满，列中却已经有值，就相当于读取了不存在的 K 线，程序会为此报错。即使窗口长度看起来一目了然，这项检查也值得运行，因为它能发现的问题并非窗口设错，而是某个分支本该返回空值却返回了备用值。如果一列从样本的第一根 K 线起就有值，说明某处设了默认值，而默认值一旦进入模型，就无法与估计值区分。
#
# 核查在筛选前的面板上运行，因为筛选会删掉要检查的预热段。核查还按 `SERIES` 的每个连续区段分别进行，而不是每份永续合约只查一次，因此，如果窗口在 K 线出现缺口后没有重新开始，也无法通过核查。

# %%
warmup_audit(
    trailing,
    {
        "premium_change_720h": W["premium_momentum"]["720h"],
        "premium_quantile_pos_30d": W["premium_quantile"]["30d"],
        "premium_zscore_14d": W["premium_zscore"]["14d"],
        "funding_rate_zscore_14d": W["funding_zscore"]["14d"],
        "funding_half_life_14d": W["funding_half_life"]["14d"],
        "price_vol_14d": W["price_volatility"]["14d"],
        "premium_vol_336h": W["premium_volatility"]["336h"],
        "vol_ratio_medium": W["premium_volatility"]["336h"],
        "premium_regime_72h": W["premium_regime"]["72h"],
    },
    entity=SERIES,
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 剔除留出集后，共有行的特征值不变
#
# 回溯统计量和同一结算时点的截面统计量有一个值得直接检验的共同性质：把面板截断在留出集开始之前再重新计算，两个面板共有的行会得到相同的值。用整列数据拟合的参数，例如缩尾处理的边界、缩放器或编码器的参数，不具备这个性质，因为截短数据列会改变参数，进而改变用它变换的每一行。构建两次面板就能一次检验整个构造过程，逐一比较所有输出列，无需抽样，也不必事先指出哪项变换做了拟合。一侧有值而另一侧为空也算差异；跳过空值的比较恰好会掩盖这类错误。

# %%
seal = assert_values_agree(
    built.filter(pl.col("timestamp") < HOLDOUT_START),
    build_features(panel.filter(pl.col("timestamp") < HOLDOUT_START)),
    columns=feature_cols,
    keys=["timestamp", "symbol"],
)
seal.filter(pl.col("column").is_in(["premium_rank", "premium_xs_zscore", "funding_half_life_14d"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖率
#
# 面板的键为 `symbol` + `timestamp`。矩阵排除了原始开盘价、最高价、最低价、收盘价、成交量和溢价指数。这些都是构造特征的输入，而且如果把当期收盘价与从同一价格推导的标签一起交给模型，就等于让模型看到自己的答案。各小节在构造特征时传递的两个中间量也被排除。`premium_level` 是有意保留的例外：这个名字表明溢价指数在这里作为信号输出。
#
# 空值处理规则只在 C.7 应用一次。一行要进入矩阵，须同时满足两个条件：该行按合约计算的每个特征都有观测值，且该结算时点至少保留了计算截面统计量所需的两份永续合约。随后只用通过筛选的行计算截面统计量。删掉整行是可选规则中最严格的一种，这里有意采用它：把空值交给模型，就必须指定处理方式，而后续阶段包含无法处理空值的序列模型。另一种做法是用前值或插补值填补缺口，这会凭空造出交易所从未发布过的观测值。下面的断言实际验证了生成的矩阵确实完整。
#
# 这条规则保证每个输出行的每个特征都有值，却不能保证各行连续：删掉一行就会在结算序列中留下一个缺口。逐行读取矩阵的模型按行数构造窗口，下游的序列模型正是如此。因此，一个跨越缺口的六十行窗口，实际经过的时间会超过六十个结算周期。这是输出面板自身的性质，使用者必须读取时间戳列才能发现。
#
# 这条规则会损失覆盖率，读图前值得先弄清损失来自哪里。永续合约的收盘价和成交量都是完整的，另外两项输入则有缺失：溢价指数有零星缺口，少部分 K 线也没有官方结算记录，B 节统计了这两类情况。其中任一输入只要缺一个观测值，每个跨过它且需要该值的窗口就会返回空值。损失多少行取决于统计量的计算方式：连续九十行各自的九十期滚动窗口都会包含同一个缺口，因此一个缺口就会损失九十行；而与九十个结算周期前的值作差只读取两行，因此只损失两行。相邻缺口造成的损失小于相距较远的缺口，因为受影响的区段会重叠：两个缺口相隔 k 个结算周期，若 k 小于窗口长度，损失的行数就是窗口长度加 k，而非窗口长度的两倍；不过，新增缺口总会带来额外损失。由于只有每个特征都有观测值才保留该行，每个缺口的影响范围由矩阵中最长的窗口决定。
#
# 下面的单元格通过实际计数，将丢弃的行分为缺口和预热造成的两类，无需推断哪个输入用于哪个特征。分界点是每份合约的第一个完整行：此前丢弃的行属于合约上市后积累窗口数据的阶段；此后丢弃的行出现在合约已经能够生成全部特征之后，只有输入缺失才会造成这种损失。因此，第二个计数是用排除法归因的，并未逐项检查输入；它只表明两项输入中有一项缺失，不能指出具体是哪一项。以观测到的分界点划分，而不用推测的原因重构损失，才能使两类行数之和恰好等于丢弃的总行数，没有余项。

# %%
features = built.select(["timestamp", "symbol", *feature_cols]).sort(["timestamp", "symbol"])
assert features.select(["timestamp", "symbol"]).is_duplicated().sum() == 0, "duplicate panel key"
incomplete = {c: features[c].null_count() for c in feature_cols if features[c].null_count()}
assert not incomplete, f"the gate left nulls behind: {incomplete}"
gaps = panel["premium_index_close"].is_null().sum()
first_complete = features.group_by("symbol").agg(pl.col("timestamp").min().alias("_first")).lazy()
discarded = (
    panel.lazy()
    .join(
        features.lazy().select("symbol", "timestamp").with_columns(pl.lit(True).alias("_kept")),
        on=["symbol", "timestamp"],
        how="left",
    )
    .filter(pl.col("_kept").is_null())
    .join(first_complete, on="symbol", how="left")
    .select((pl.col("timestamp") < pl.col("_first")).fill_null(True).alias("filling"))
    .collect()
)
filling_rows = int(discarded["filling"].sum())
# 显示文字：共汇集 `{trailing.height:,}` 根 K 线，其中 `{features.height:,}` 根的所有特征均完整
print(f"{trailing.height:,} bars assembled, {features.height:,} complete on every feature")
# 显示文字：输入中有 `{gaps:,}` 个溢价指数缺口，共丢弃 `{trailing.height - features.height:,}` 行
print(f"{gaps:,} premium-index gaps in the input, {trailing.height - features.height:,} discarded")
# 显示文字：其中 `{filling_rows:,}` 行因合约上市后窗口尚未填满而丢弃
print(f"  {filling_rows:,} of those are a contract still filling its windows after listing")
# 显示文字：另有 `{len(discarded) - filling_rows:,}` 行因后续窗口包含缺失的输入而丢弃
print(f"  {len(discarded) - filling_rows:,} are a missing input reaching through a window later")
assignment = assign_families(feature_cols, FAMILIES)
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 覆盖率随时间的变化
#
# 覆盖率图使用筛选前的面板绘制。如果用输出矩阵作图，只能验证筛选规则已经执行：按构造方式，所有线都会水平地停在一，除此之外看不出别的信息。用筛选所读取的面板作图，才能看出样本在哪些时段损失了覆盖率。
#
# 图本身不能说明损失的原因，尤其容易对图中的虚线作过度解读。虚线标出矩阵最早输出的一行，对应*最先*上市的那批合约填满窗口的结算时点，并不说明其余合约何时填满窗口。这是一个非平衡面板，每份合约的预热都从自己的上市日期开始。因此，上方合约池表中几乎所有合约都在虚线右侧才填满窗口，2022 年和 2023 年上市的合约甚至晚了好几年。只要有合约还在填充窗口，整个面板的非空行占比就会下降。2020 年内的低谷正源于新合约陆续上市、开始填充窗口；上表列出了相应日期。从 2021 年起，更深的低谷来自溢价指数缺口。这些缺口的出现没有固定时间，对最长窗口的影响最大。上面的计数区分了两种原因在整个样本中造成的损失，图则显示了两者各自发生的时间。缩短最长窗口会减少这两类损失，因为较短的窗口填满得更早，跨过的缺口也更少。不过，只有预热损失单由窗口长度限定：每份合约只损失开头的一段，而缺口损失还取决于缺口的数量。图中没有截面特征族，因为此时它还未生成：C.7 在筛选后才用保留的行计算这些特征。

# %%
plot_coverage_through_time(
    family_coverage(
        trailing, {c: f for c, f in assignment.items() if c in SYMBOL_COLS}, every="1mo"
    ),
    warmup_boundary=features["timestamp"].min(),
    title="Gaps in the premium index cost far more coverage than the warmup does",
    subtitle="Monthly non-null share per family before the null policy, on an axis scaled to the data",
    alt=(
        "Line chart of non-null share against date for the five per-symbol families - carry, mean "
        "reversion, momentum, volatility and regime - on a y-axis running from about 0.35 to one. "
        "Every family sits at one for most months, with sharp isolated dips scattered from 2020 "
        "to 2023 and a shallow one at the end of 2025. A dashed line at the left edge marks the "
        "first settlement at which the contracts listed at the start have filled their windows; "
        "the dips through the rest of 2020 are later contracts listing and filling theirs. The "
        "deepest dips come after that and are missing premium-index observations: mid-2021, where "
        "mean reversion falls to about 0.35 and volatility to about 0.6, then late 2022 and early "
        "2023. Mean reversion falls furthest at every dip because its longest window is the "
        "thirty-day percentile, and the other four follow it down by progressively less in the "
        "same months."
    ),
)

# %% [markdown]
# <a id="f4-the-timing-contract"></a>
#
# ### F4. 时序约定
#
# 图中画出了特征登记表的两个时序字段。每根条形都从决策时间戳向左延伸，长度等于该特征族的回溯期，表示它读取多远的历史数据。如果某个特征族需要等待数据，即最新输入在使用它的决策时点之后才发布，那么条形末端与决策线之间就会有空隙。这里没有这样的空隙，因为这些特征族读取的每个观测值都不晚于决策时间戳发布。真正需要满足的是这一条件，它比要求输入与决策共用同一时间网格更宽松：七天现金流有意计入 B 节所述间隔缩短为两小时或四小时的结算。它们发生在相邻的八小时决策时点之间，并不与决策时点重合，但到决策时仍然已经可知。

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="settlement periods",
    title="Every family reads up to the settlement and none of them waits",
    subtitle="Register lookback per family; a gap at the right edge would be an information lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision line "
        "by that family's lookback: ninety settlement periods for momentum and mean reversion, "
        "forty-three for carry and volatility, ten for regime and one for the cross-sectional "
        "family. Every bar reaches the decision line, and there is no hatched lag segment on any "
        "of them."
    ),
)

# %% [markdown] tags=["results"]
# 矩阵包含 **39 个特征**、**99,197 行**，覆盖 **19 份永续合约**，时间从 **2020-01-31** 到 **2025-12-31**，内容摘要为 **8e2640cd5107505f**。面板最初有 **108,298** 根结算周期 K 线，组装时丢弃了其中 **9,101** 根。大部分损失来自输入中缺失的 **537** 个溢价指数观测值，预热造成的损失较少。

# %%
# 显示文字：`{len(feature_cols)}` 个特征，`{len(features):,}` 行，`{features['symbol'].n_unique()}` 份永续合约
print(
    f"{len(feature_cols)} features, {len(features):,} rows, {features['symbol'].n_unique()} perps"
)
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}")

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征呈现出什么性质
#
# 四个性质决定了这个矩阵能否使用：各特征采用什么尺度，截面差异是否足以排序，有多少特征名称不同却给出同一种排序，以及一个特征值能持续多久。四者都是描述性性质，都不读取标签。特征是否有预测能力，需要按验证折检验，`05_evaluation` 会研究这个问题。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布
#
# 百分位排名的子图呈梳齿状，没有出现百分位数通常形成的平坦色块，这反映了截面的结构：十九份永续合约在每次结算时最多只有十九个不同的排名位置，而面板并不平衡，因此可能的取值会随参与排名的合约数变化。它仍能跨日期比较，这正是设计目标；不过，对于期望连续输入的模型，实际得到的更接近一个有序类别变量。

# %%
plot_feature_distributions(
    features,
    [
        "funding_rate",
        "funding_rate_zscore_14d",
        "premium_level",
        "premium_zscore_14d",
        "premium_rank",
        "funding_half_life_14d",
    ],
    title="Normalizing spreads a spiked settled rate across a range a model can read",
    subtitle="The carry family, display tails clipped at the half-percent",
    alt=(
        "Six histograms in two rows. The raw funding rate and the premium level are both a narrow "
        "spike at zero with thin tails either side, and almost no usable spread. Their trailing "
        "z-scores are broad: the funding z-score peaks just above zero and trails off to the left "
        "to about minus four, the premium z-score is close to symmetric between minus three and "
        "three. The cross-sectional percentile is not smooth but a comb of isolated bars spread "
        "evenly across the range. The half-life is concentrated at the short end, with a tall bar "
        "at the lower clip and a body that thins out over the first few settlements."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 截面离散程度随时间的变化
#
# 截面策略需要合约之间存在差异。如果某次结算的资金费率区间收窄到零，那么无论当天的平均资金费率是多少，都没有差异可供排序。

# %%
plot_cross_sectional_dispersion(
    features,
    "funding_rate",
    every="1mo",
    title="The gap between the most and least crowded perpetual shuts in quiet markets",
    subtitle="Monthly mean of the per-settlement 10th-90th percentile band of the funding rate",
    alt=(
        "Shaded band of the 10th to 90th percentile of the realized funding rate per settlement, "
        "averaged by month, with the median drawn through it. The band is widest through 2020 and "
        "2021, peaking sharply in the first quarter of 2021, then narrows to close to nothing "
        "from 2022 onward with only a brief reopening in early 2024. The median tracks the band "
        "and sits a little above zero for almost the whole sample."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 两个特征即便由不同的量构造，变化也可能足够同步，以至于模型同时使用两者几乎得不到额外收益。这里筛查的就是这种情况。对每个特征，将所有合约、所有结算时点的观测合并，在整个面板上排序，再计算各特征秩之间的相关系数。因此，一对特征若在样本中同涨同落，其距离 $1 - |\rho_s|$ 就很小。取绝对值使一个特征与其相反数归入同一组。切割线画在配置所定义的冗余相关阈值处；线右侧的合并对应更小的距离，相关强度超过该阈值。
#
# 解读时要记住两个局限，因为这张树状图容易让人对结论过于确信。第一，合并全部观测算出的相关性并不等同于多空策略据以交易的截面排序：两个特征在整个样本中可能走势相近，但在某个结算时点仍可能给合约排出不同的次序。第二，相关程度达到切割阈值只表示关联很强，并不等于共线；线性模型仍能估计两个系数，只是精度较低。因此，这项探索性筛查只用来找出值得放在一起研究的特征。至于从每一组中选哪个代表特征，`05_evaluation` 会结合标签、按验证折作出决定。

# %%
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=REDUNDANCY_CUT,
    title="Adjacent horizons pair off; the premium and the settled rate stay apart",
    subtitle=r"Average linkage on $1 - |\rho_s|$, cut drawn at the redundancy threshold",
    alt=(
        "Dendrogram of all 39 features. The cut leaves 23 clusters, nine of which hold more than "
        "one feature. The largest is the normalized premium block, seven columns joined above the "
        "cut: both z-scores, all three percentile positions, and both deviations from a trailing "
        "mean. Two clusters hold three features each - the three premium volatility windows, and "
        "a cross-sectional group of the premium rank, the premium against the cross-sectional "
        "median, and the cross-sectional z-score. The other six are pairs: the realized funding "
        "rate with its seven-day cash flow; each oscillator with the premium change over its own "
        "window, once at one day and once at three; the regime indicator with premium "
        "persistence; the one-day premium volatility with the short volatility ratio; and the two "
        "price volatility windows. The remaining fourteen features stand alone and merge only "
        "near the root, among them the medium volatility ratio, the funding dispersion, the "
        "session marker and the premium level."
    ),
)

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排名稳定性
#
# 左图计算的是特征自身的自相关，而非任何收益率的自相关，因此衡量的是特征值能持续多久，并不衡量它的效果。对每份永续合约，只用间隔恰好等于指定滞后期的结算观测对估计自相关，再取各合约估计值的中位数，并给出自助法区间。如果把所有合约在各个结算时点的观测合并起来计算相关性，只要合约之间的特征水平有差异，算出的相关性就会偏高，无论单份合约是否具有持续性。右图考察相邻两次再平衡之间的持续性，考察对象从特征水平换成了排名。本案例每次结算都进行交易决策，因此相邻的再平衡时点就是相邻的结算时点。
#
# 图中有两点值得留意。从一次结算到下一次，回溯波动率和已结算的资金费率大体保留了原有排序，标准化溢价特征的原有排序则几乎没有保留。这只是在衡量衰减，即特征值和排序变化得有多快，整个过程没有用到标签。这是特征集最早能给出的换手预警：如果一次排名到下次再平衡时就已消失，那么每次按排名选出的头寸都会不同。这里还不能断定实际头寸是否如此变化，因为策略实际交易什么，取决于如何把排名映射为头寸、持有多少个品种、如何赋权，以及配置要求权重变化和交易规模至少达到多少才触发再平衡。回测阶段会在这些规则下度量实际换手率，这张图则指出哪些特征会推动换手。至于这些特征在当前或更长的预测期内是否有预测能力，`05_evaluation` 会对照标签检验；本图既不能肯定，也不能否定。
#
# 第二点是，当滞后期等于振荡指标自身的窗口长度时，其自相关转为负值。当差分本身没有记忆性时，对固定个数的差分求有界均值就会有这种表现：它反映的是指标自身的窗口，而非市场的记忆长度。
#
# 右图需要再平衡时点列表，才能计算相邻两次排名的相关性。绘图程序通过 Python 字典索引这些时点，字典中的时间精度为微秒，而矩阵的时间戳精度为毫秒，因此传给绘图程序的副本会转换为微秒精度。输出矩阵保留原有精度。

# %%
persistence_frame = features.with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
DECISION_DATES = persistence_frame["timestamp"].unique().sort().to_list()

plot_persistence(
    persistence_frame,
    ["funding_rate", "premium_zscore_14d", "premium_rank", "price_vol_14d", "premium_rsi_72h"],
    entity="symbol",
    max_lag=W["premium_zscore"]["14d"],
    decision_dates=DECISION_DATES,
    title="Volatility persists across rebalances; the normalized premium does not",
    subtitle="Median over perpetuals across two weeks of settlements; rank correlation across rebalances",
    alt=(
        "Two panels. On the left, autocorrelation against lag. The two-week price volatility "
        "starts at one and decays slowly to about 0.45 at the longest lag. The realized funding "
        "rate starts near 0.75 and falls to about 0.25. The premium z-score and the "
        "cross-sectional percentile both start near 0.25 and are at zero within about twenty "
        "settlements. The oscillator falls fastest, crossing zero and reaching about minus 0.35 "
        "at a lag equal to its own window before returning to zero. Bootstrap ribbons are narrow "
        "throughout. On the right, the rank correlation between consecutive rebalances orders "
        "them the same way: price volatility at one, the funding rate around 0.6, the percentile "
        "around 0.25, and the z-score and the oscillator both near 0.15."
    ),
)

# %% [markdown] tags=["results"]
# 综合四张图来看，矩阵中特征的尺度适合使用，但重复信息很多，排名变化也很快。除最平静、几乎无从排序的时段外，合约之间都有截面差异。把样本中走势一致的特征归在一起，**39** 列可分成 **23** 组。从一次结算到下一次，只有回溯波动率和原始结算资金费率保留了原有排序，标准化溢价特征的排序则几乎全部改变。这些结果都不能说明特征是否含有预测信息，这里的图都没有衡量预测能力。

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 输出
#
# 矩阵写入 `features/financial.parquet`，所有下游阶段都从这里读取。[`04_model_based_features`](04_model_based_features.ipynb) 直接打开该文件，将其与主标签连接，并在此基础上逐折拟合波动率和市场状态特征。[`05_evaluation`](05_evaluation.ipynb) 也直接打开该文件，逐列筛查其信息含量。从 `06_linear` 开始，各个拟合模型的笔记本通过 `utils.modeling` 中的共享加载器读取矩阵。加载器将该文件、基于模型的特征和标签组装为一个训练数据框。
#
# Parquet 文件旁还会写入一个**摘要伴随文件**。这个小型 JSON 文件记录了所写入数据的短哈希值、行数、键列，以及按相同方法为构建矩阵的每项输入计算的哈希值。这样做的意义在于，哈希依据数据内容计算，而非依据文件字节计算。因此，改变行序后重写文件不会改变哈希值，但改变一个特征值就会改变它。实验登记库本身无法完成这项检查：它记录的是特征集的*名称*，因此修正一个特征就可能改变下游的每个数值，而登记库的记录却丝毫不变。伴随文件使这种变化可见。

# %%
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=["symbol", "timestamp"],
    written_by="case_studies/crypto_perps_funding/03_financial_features.py",
    inputs={
        "load_crypto_perps": value_digest(prices),
        "load_funding_rates": value_digest(funding),
    },
)
print(f"Wrote case_studies/crypto_perps_funding/features/financial.parquet, {record['digest']}")
# 显示文字：按 F5 图中的阈值切割后得到 `{len(set(clusters.values()))}` 个冗余特征簇
print(f"{len(set(clusters.values()))} redundancy clusters at the cut drawn in F5")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含什么，还缺了什么
#
# 对于本阶段刚写出的文件，有两个问题。第一，各列中有什么：有多少空值，恰好等于零的值占多大比例，极端值离分布主体有多远，有没有常数列。某项指标越过阈值，值得用一句话解释，但不能据此就下定论。例如，资金费率有三分之一的周期恰好为零，可以是合约本身的特性；如果动量特征也如此，那就是缺陷。
#
# 第二个问题是仅靠空值计数无法回答的。**覆盖率以标签声明的键为基准，而非以矩阵中现有的行为基准。** 如果某个 `(symbol, timestamp)` 有标签却没有对应的特征行，就没有模型能对它评分；在任何模型开始拟合之前，所有模型族就都已失去了这条观测。
#
# 相对于这个基准，覆盖不足本身并不构成缺陷，因此要先声明哪些缺失符合矩阵的设计。在这里，有两种机制会造成这样的缺失。按照空值规则，只有当单份合约的所有回溯特征窗口都已填满，才会保留相应行。因此，每份永续合约都会损失登记表中最长窗口所需的周期数，按合约自身的周期计算。**截面筛选还会造成单合约窗口无法描述的损失**：某一期符合条件的永续合约少于 `MIN_CROSS_SECTION` 份时，整期都会被丢弃。因此，在该期*原本符合条件*的每份合约也会失去这一期，而且损失发生在各自数据区间的内部，而非开头。样本初期，大部分永续合约仍在填充窗口，多数周期都是这种情况。如果只声明窗口长度，筛选造成的损失就会被报告为十八份合约同时出现了无法解释的缺口。

# %%
LEADING_BUDGET = max(w for family in W.values() for w in family.values())
# 显示文字：期初允许缺失的范围为 `{LEADING_BUDGET}` 个周期，即空值处理规则等待最长回溯窗口填满的时长。期初窗口尚未填满会减少合格的永续合约数；只要某期合格的永续合约少于 `{MIN_CROSS_SECTION}` 份，就对所有合约一并剔除该期，连当期已有完整特征的合约也不例外。
print(
    f"leading budget {LEADING_BUDGET} periods = the longest trailing window the null policy "
    f"waits for; below that, fewer than {MIN_CROSS_SECTION} perpetuals are eligible and the "
    "period is dropped for all of them"
)

report = quality_report(
    features,
    name="financial features",
    key_columns=["symbol", "timestamp"],
    expected=label_universe(CASE_DIR, keys=["symbol", "timestamp"]),
    keys=["symbol", "timestamp"],
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (LEADING_BUDGET, "the longest trailing symbol feature filling"),
        "interior": (None, f"a period with fewer than {MIN_CROSS_SECTION} eligible perpetuals"),
        "trailing": (None, f"a period with fewer than {MIN_CROSS_SECTION} eligible perpetuals"),
    },
)
render_quality_report(report)

# %% [markdown]
# 上述声明还有待核实，这里就来检验。主要原因只有一个，并会引起连锁反应，两者并不独立。**某次结算缺少溢价指数时，只要最长窗口仍回溯到该时点，溢价特征就无法计算**。缺一个值损失的是连续九十个周期，而非一行。如果同时受影响的永续合约足够多，该期符合条件的合约数就会低于 `MIN_CROSS_SECTION`，所有合约都会失去该期，包括自身溢价数据完好的合约。因此，损失表现为十八份合约各自数据区间内部的缺口。价格 K 线是另一个可能原因：B 节统计的缺口会使此后的所有窗口重新开始预热，因此，缺口之后九十个周期内的键会因这一原因缺失。下面的检查先单独统计这部分，再对其余缺失归因。

# %%
sessions = panel.select("timestamp").unique().sort("timestamp").with_row_index("i")
missing_at = (
    report["missing_classified"].filter(pl.col("where") != "leading").join(sessions, on="timestamp")
)
bars = (
    panel.filter(pl.col("close").is_not_null())
    .select("symbol", "timestamp")
    .join(sessions, on="timestamp")
)
behind = (
    missing_at.join(bars, on="symbol", suffix="_b")
    .filter(pl.col("i_b").is_between(pl.col("i") - LEADING_BUDGET, pl.col("i") - 1))
    .group_by(["symbol", "i"])
    .len()
)
bar_gap = behind.filter(pl.col("len") < LEADING_BUDGET).select("symbol", "i")
# 显示文字：回看价格 K 线：`{bar_gap.height:,}` 个键（共 `{missing_at.height:,}` 个）的面板数据在此前 `{LEADING_BUDGET}` 个周期内有缺口
print(
    f"price bars behind: {bar_gap.height:,} of {missing_at.height:,} keys have a gap in the panel "
    f"within the {LEADING_BUDGET} periods before them"
)

no_premium = (
    panel.filter(pl.col("premium_index_close").is_null())
    .select("symbol", "timestamp")
    .join(sessions, on="timestamp")
)
shadow = (
    no_premium.select(
        "symbol", pl.int_ranges(pl.col("i"), pl.col("i") + LEADING_BUDGET + 1).alias("i")
    )
    .explode("i")
    .unique()
)
dropped_period = missing_at.join(features.select("timestamp").unique(), on="timestamp", how="anti")
attributed = pl.concat(
    [
        dropped_period.select("symbol", "timestamp"),
        missing_at.join(shadow, on=["symbol", "i"], how="semi").select("symbol", "timestamp"),
    ]
).unique()
after_bar_gap = missing_at.join(bar_gap, on=["symbol", "i"], how="semi").select(
    "symbol", "timestamp"
)
unexplained = missing_at.height - pl.concat([attributed, after_bar_gap]).unique().height
# 显示文字：预热期外缺失的 `{missing_at.height:,}` 个键中，`{attributed.height:,}` 个（`{attributed.height / missing_at.height:.2%}`）位于缺少溢价指数的结算时点及其后 `{LEADING_BUDGET}` 个周期内，或位于截面筛选因此丢弃的周期；另有 `{after_bar_gap.join(attributed, on=['symbol', 'timestamp'], how='anti').height:,}` 个出现在价格 K 线缺口之后；还有 `{unexplained:,}` 个无法用上述原因解释
print(
    f"of {missing_at.height:,} missing keys outside the warmup, {attributed.height:,} "
    f"({attributed.height / missing_at.height:.2%}) sit within {LEADING_BUDGET} periods of a "
    f"settlement with no premium index, or on a period the cross-section filter dropped as a "
    f"consequence; {after_bar_gap.join(attributed, on=['symbol', 'timestamp'], how='anti').height:,} "
    f"more follow a gap in the price bars; {unexplained:,} are accounted for by none of these"
)

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 核验结论
#
# **特征矩阵覆盖了标签所声明键的 91.60%。覆盖缺口主要源于溢价指数缺失及其连带影响，价格 K 线的缺口也占一部分。** 预热期占 1,710 个缺失键：19 个永续合约各自恰好损失 90 期，
# 正好等于空值处理规则要求填满的最长回溯窗口，没有一个合约损失更多。其余 7,390 个键位于各合约特征覆盖的时段内或该时段之后。
# **其中 720 个键位于价格 K 线缺口之后**。B 节共统计到八处数据中断，每次中断后，所有窗口都重新预热，不跨越缺口读取数据。上面的检查先单独统计这些键，再对其余缺失键归因。
#
# 其余缺失键大多源于溢价指数。一次结算缺少溢价值，回溯窗口涵盖该次结算的九十期都无法计算完整的溢价特征，因此缺一个值就会损失连续一段数据，而非仅仅一行。
# 当同时受影响的永续合约足够多时，当期符合条件的合约数就会低于 `MIN_CROSS_SECTION`，所有合约都要剔除这一期，包括自身溢价数据完好的合约。
# **这解释了 7,390 个缺失键中的 5,642 个**。两种影响高度重叠，因为后一种由前一种引起，两者并不独立。
#
# **仍有 1,028 个键（占全部标签键的 0.9%）无法用上述原因解释**。本笔记本保留这个数字，不强行为它归因。把窗口扩大到 132 或 180 期，这个数字的变化还不到百分之零点五，说明这些缺失键另有原因，并非已有缺口影响得更久。
# 这部分缺失不足以改变任何一个验证折或任何一项排名，但仍值得报告。若不输出这项未解释的差额，即使它不断扩大，也不会有人察觉。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **先调整时间戳，再构建特征。** 数据提供方用开盘时刻标记 K 线，
#   特征则必须用其数值已可获知的时刻来标记。这里的每一次移位、联接和窗口计算都沿用这一约定，
#   `02_labels` 也采用同一约定。
# - **编写特征代码前，先明确时序约定。** 特征登记表通过配置固定每个特征族的回溯长度和信息滞后。
#   预热期断言和时序图都直接读取这些数值，无须再从代码中推导。
# - **通过重建来验证留出集边界，不能只靠查看代码。** 排除留出集后重建整个面板，再逐列比较，
#   就能发现用全样本拟合的变换，无须事先知道该检查哪个变换。
# - **对受交易所规则扭曲的数值做标准化。** 结算资金费率受限幅约束，分布呈尖峰状。其滚动 z 分数和在同次结算中的相对位置，
#   在不同合约和市场状态之间仍具可比性。F6 展示了这种差异如何体现在持续性上。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 研究范围是由十九个合约组成的固定面板，未按各时点的流动性排名选取。`01_feasibility_analysis` 记录了这一选择偏差，
#   本笔记本也沿用了这一设定。
# - 手续费档位由配置中的固定清单指定。如果某个永续合约在样本期内变更了档位，
#   它在部分时段的档位就会标错。
# - 资金费率到结算时刻才能获知，因此，要在结算前采取行动的策略只能使用溢价指数特征。
# - 这里的每个特征都按预先写好的规则计算。`04_model_based_features` 增加的特征本身就是模型输出，
#   其计算规则由数据估计得出。
