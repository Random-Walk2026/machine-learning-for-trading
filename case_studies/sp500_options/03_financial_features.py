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
# <a id="sp-500-options-feature-engineering"></a>
#
# # 标普 500 期权：特征工程
#
# 本案例的研究假设是，期权价格所反映的隐含方差高于随后实现的方差，而且这一差距在某些标普 500 成分股上比在其他成分股上更大。这里构建的矩阵记录了这一差距、相关期权报价所在的波动率曲面，以及用作比较基准的实现波动率。要赚取这项溢价，就需要卖出跨式组合，因此矩阵也记录了组合的权利金水平和卖出时面临的买卖价差。
#
# 以下所有窗口的构造都取决于同一个数据特性。**并非每个标的在每个交易日都有 30 天期平值跨式组合挂牌**。B.1 节统计同一标的相邻两条报价相隔超过一个交易日的频率。因此，按跨式报价行数计算的窗口与按交易日计算的窗口并不等价。本笔记本按交易日计数。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 对每组特征写明它回看多少个交易日，以及最新输入距决策时点有多久，并在编写代码之前把这两个数写入配置。
# - 对于间歇性报价的工具，按标的资产的交易日网格计算每个回看窗口，而非按实际有报价的行数计算。
# - 区分交易对象（跨式组合及其价格对现货价格、时间和波动率的敏感度）与预测所针对的量（期权报价所对应的波动率），并在同日有报价的标的之间比较后者。
# - 证明剔除留出期数据后，共有行上的每个特征值都保持不变。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应内容、前置条件与产物
#
# 第 8 章第 8.1–8.6 节。本笔记本通过 `load_sp500_options_straddles()` 读取预先生成的 30 天期平值跨式组合数据，通过 `load_sp500_daily_bars()` 读取标的日线数据，并读取 `config/setup.yaml`。输出文件为 `features/financial.parquet` 及其 `.digest.json` 随附文件。[`04_model_based_features`](04_model_based_features.ipynb) 从中读取划分前滚验证折所用的日期范围，并加入通过拟合标的波动率模型得到的特征。[`05_evaluation`](05_evaluation.ipynb) 读取其中每一列，逐折检验哪些特征具有预测力。

# %%
# 中文说明
# 标普 500 期权：特征工程。
"""S&P 500 Options: Feature Engineering."""

import math
from collections import Counter
from datetime import date

import polars as pl
import yaml

from case_studies.sp500_options._underlying_returns import reconcile_underlying_log_returns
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
    trailing_return,
    trailing_volatility,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_straddles
from utils.paths import display_path, get_case_study_dir

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("sp500_options")
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# 正式运行将 `START_DATE` 设为 `None`；持续集成测试覆盖此参数以缩短窗口。不设标的数上限，因为下文的截面百分位需在当日整个截面中排名。

# %% tags=["parameters"]
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 所有窗口长度、阈值、待排序列和空值处理规则都在 `config/setup.yaml` 声明，再于此绑定。下方特征登记表、D.2 的预热断言及时间图须报告同一特征族的一致回看长度；只有数据来自同一个地方才能相互核验。
#
# 其中一项设置针对本数据的稀疏报价。一个跨式组合并非每日有报价，所以 252 个交易日的窗口中报价可能少于 252 条。`min_observations_fraction` 指定产生任何数值前，窗口中至少多少比例的交易日须有报价。下方打印实际绑定值，C.4 评估这一规则的收益与代价。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FEATURES = setup["features"]
FAMILIES = families_from_config(setup)
WINDOWS = FEATURES["windows"]
LEVEL = FEATURES["thresholds"]
RANKED = FEATURES["ranked"]
METADATA = list(FEATURES["metadata"])
NULL_POLICY = list(FEATURES["null_policy"])
TARGET_DTE = FEATURES["target_dte"]
HOLD_SESSIONS = FEATURES["hold_sessions"]
MIN_OBS = FEATURES["min_observations_fraction"]
PERIODS_PER_YEAR = setup["evaluation"]["periods_per_year"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])

# 面板的键，以及所有回看窗口共用的分段方式。`sec_id` 是证券身份标识：若同一股票代码转而代表另一家公司，那是新序列，不能把两边价格差当作一次市场变动。
SEGMENT = ["symbol", "sec_id"]
PANEL_KEY = ["symbol", "instrument_id", "timestamp"]

# 显示文字：已声明 `{len(FAMILIES)}` 个特征族，`{TARGET_DTE}` 天期跨式组合持有约 `{HOLD_SESSIONS}` 个交易日
print(
    f"{len(FAMILIES)} declared families, {TARGET_DTE}-day straddle held ~{HOLD_SESSIONS} sessions"
)
# 显示文字：当回看窗口内至少 `{MIN_OBS:.0%}` 的交易日有报价时才产生数值
print(f"A trailing window produces a value once {MIN_OBS:.0%} of its sessions carry a quote")
# 显示文字：留出期始于 `{HOLDOUT_START}`；D 节将其移除后重建面板
print(f"Holdout starts {HOLDOUT_START}; Section D rebuilds the panel without it")

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 按研究假设，哪些量应当含有信息？
#
# 整个案例围绕方差风险溢价展开，具体用平值隐含波动率减去同一标的的实现波动率衡量。卖出跨式试图收取它，假设是其平均为正、且因标的而异。用五个期限构造，因为实现波动率该按多长时间测量是建模选择。还分别表示为差值、比率和标准分数，因为同样五个点的溢价，对平常报价为二的标的与平常报价为十五的标的含义不同。
#
# 其余特征族要说明的不只是市场报价中存在溢价，还包括它是否真的收得到。工具状态族度量成本：平值期权报价价差相对权利金很宽，若跨式价差处在最高十分位，优势可能在开仓时已被花掉。实现波动率族和标的特征族描述风险。质量族按设计并不预测行情，保留它是为了识别模型是否依赖数据质量差异。
#
# 下表是特征登记表，每族一行，在 `config/setup.yaml` 中声明。凡须保持一致的步骤都从此读取。`frame` 列说明特征的参照系，是同一标的自身历史，还是同日全部有报价的标的。这决定了特征可作何用：同一周五策略只卖部分标的的跨式，能驱动这种选择的是相对于当日其他有报价标的的位置，四个百分位列记录的正是这种位置。
#
# `lag` 每行都为零：跨式报价及标的收盘价均归属于产生它们的交易日，决策也在该日收盘作出，所以没有任何特征需要等决策之后才到达的数据。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入及其可观测性
#
# 共有两个来源。跨式面板每个标的每个交易日一行，含 30 天期平值跨式的中间价、买价、卖价、隐含波动率、合计希腊字母、距到期日数及求解器收敛状态码。标的面板同样按标的和交易日记录，含收盘价、累计调整因子、成交量以及 `sec_id`，即该股票代码在当日实际代表的公司身份。
#
# `sec_id` 正是必须额外加载标的面板的原因。同一代码若从一家公司重新分配给另一家，由此跨界算出的价格比率不是真实收益。`reconcile_underlying_log_returns` 将这种值设为空，防止它污染任何包含它的窗口。若某个跨式的身份无法确定，下方连接操作明确报错，不会随意丢弃。

# %%
straddles = load_sp500_options_straddles()
underlying = load_sp500_daily_bars()
if START_DATE is not None:
    window = pl.lit(START_DATE).str.to_date()
    straddles = straddles.filter(pl.col("timestamp") >= window)
    underlying = underlying.filter(pl.col("timestamp") >= window)

# 显示文字：`{straddles['symbol'].n_unique()}` 个标的共有 `{len(straddles):,}` 条跨式报价
print(f"{len(straddles):,} straddle quotes over {straddles['symbol'].n_unique()} symbols")
# 显示文字：`{len(underlying):,}` 条标的交易日记录，覆盖 `{underlying['timestamp'].n_unique()}` 个交易日
print(f"{len(underlying):,} underlying sessions, {underlying['timestamp'].n_unique()} trading days")


# %%
def attach_security_identity(straddle_df: pl.DataFrame, prices_df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 给每个跨式组合关联当时唯一正确的证券身份。
    """Attach the unique contemporaneous security identity to each straddle."""
    identity = prices_df.select("timestamp", "symbol", "sec_id")
    duplicate_keys = identity.group_by("timestamp", "symbol").len().filter(pl.col("len") != 1)
    if duplicate_keys.height:
        raise ValueError(
            "Underlying identity map is not unique on (timestamp, symbol): "
            f"{duplicate_keys.height} duplicate keys"
        )
    if identity["sec_id"].null_count():
        raise ValueError("Underlying identity map contains null sec_id values")
    joined = straddle_df.join(identity, on=["timestamp", "symbol"], how="left", validate="m:1")
    if joined["sec_id"].null_count():
        raise ValueError(
            "Straddle rows lack contemporaneous security identity: "
            f"{joined['sec_id'].null_count()} unmapped rows"
        )
    return joined


# %% [markdown]
# <a id="b1-the-session-grid-and-why-every-window-is-counted-on-it"></a>
#
# ### B.1 交易日网格，以及所有窗口为何都按它计数
#
# 跨式报价面板是稀疏的。本笔记本最重要的结构选择，是将其重新索引到市场自身的交易日历上。因此无论各标的报价历史如何，`shift(5)` 就是向前五个交易日，`rolling(252)` 就是 252 个交易日的窗口。直接在跨式报价行上则无法保证；下方统计量化这种差距。
#
# 网格使用**市场日历**。即使在本数据中它只在少数行上与个别证券实际有记录的日期不一致，差异也出现在关键情形：某只证券可能停牌，或在公司行动后恢复报价，原序列的相邻两行并非相邻交易日。先从市场日历生成时间跨度，再将证券左连接上去，可显式保留缺价日期，跨越缺口的收益便为空值。

# %%
STRADDLE_COLUMNS = [
    "instrument_id",
    "instr_mid",
    "instr_bid",
    "instr_ask",
    "instr_rel_spread",
    "instr_pct_of_S",
    "instr_dte",
    "instr_delta",
    "instr_gamma",
    "instr_theta",
    "instr_vega",
    "iv_atm",
    "call_iv",
    "put_iv",
    "call_convergence",
    "put_convergence",
    "qc_any_estimated_iv",
    "underlying_price",
]
quotes = attach_security_identity(straddles, underlying).select(
    ["timestamp", *SEGMENT, *STRADDLE_COLUMNS]
)


# %%
def session_grid(prices: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 每个证券身份自身活跃期内的所有市场交易日。
    #
    # 日历是**任意**证券发生交易日期的并集；某只证券缺席期间，这些交易日仍以无价格行保留。这样窗口就不会在不知情时跨过缺口。
    """Every market session inside each security identity's own active span.

    The calendar is the union of sessions **any** security traded, not the rows this one happens
    to have, so a security absent for a stretch gets those sessions back as rows carrying no
    price - which is what stops a window closing over the absence.
    """
    calendar = prices.select("timestamp").unique().sort("timestamp")
    return (
        prices.group_by(SEGMENT)
        .agg(pl.col("timestamp").min().alias("_first"), pl.col("timestamp").max().alias("_last"))
        .join(calendar, how="cross")
        .filter(pl.col("timestamp").is_between(pl.col("_first"), pl.col("_last")))
        .select(["timestamp", *SEGMENT])
        .sort([*SEGMENT, "timestamp"])
    )


# %%
panel = (
    session_grid(underlying)
    .join(
        underlying.select(["timestamp", *SEGMENT, "close", "adj_factor", "volume"]),
        on=["timestamp", *SEGMENT],
        how="left",
    )
    .join(quotes, on=["timestamp", *SEGMENT], how="left")
    .sort([*SEGMENT, "timestamp"])
)
QUOTED = pl.col("instrument_id").is_not_null()

# %%
WIDEST = WINDOWS["iv_momentum"][-1]
on_rows = (
    straddles.select(["timestamp", "symbol", "strike", "expiration"])
    .join(underlying.select(["timestamp", *SEGMENT]), on=["timestamp", "symbol"])
    .join(
        panel.with_columns(pl.col("timestamp").rank("dense").alias("session")).select(
            "timestamp", *SEGMENT, "session"
        ),
        on=["timestamp", *SEGMENT],
    )
    .sort([*SEGMENT, "timestamp"])
    .with_columns(
        (pl.col("session") - pl.col("session").shift(WIDEST).over(SEGMENT)).alias("spanned"),
        (pl.col("session") - pl.col("session").shift(1).over(SEGMENT) == 1).alias("adjacent"),
        (
            (pl.col("strike") == pl.col("strike").shift(1).over(SEGMENT))
            & (pl.col("expiration") == pl.col("expiration").shift(1).over(SEGMENT))
        ).alias("same_contract"),
    )
)
spanned = on_rows.drop_nulls("spanned")
off_grid = spanned.filter(pl.col("spanned") != WIDEST)
pairs = on_rows.drop_nulls("adjacent")

# 对标的数据作相同普查。C.1 要求窗口内每个观测均存在。一次缺失段指该证券在交易日网格上一段连续没有收盘价的时期。
absent = pl.col("close").is_null()
underlying_gaps = panel.select(
    absent.sum().alias("sessions"),
    (absent & ~absent.shift(1, fill_value=False).over(SEGMENT)).sum().alias("runs"),
).row(0, named=True)

# %%
# 显示文字：网格共 `{len(panel):,}` 条证券–交易日记录，其中 `{panel.filter(QUOTED).height:,}` 条有报价
print(f"{len(panel):,} session rows, {panel.filter(QUOTED).height:,} of them quoted")
# 显示文字：相邻报价仅隔一个交易日的比例：`{pairs['adjacent'].mean():.1%}`；相同行权价及到期日的比例：`{pairs['same_contract'].mean():.1%}`
print(
    f"consecutive quotes one session apart: {pairs['adjacent'].mean():.1%}; "
    f"on the same strike and expiration: {pairs['same_contract'].mean():.1%}"
)
# 显示文字：若只在跨式报价行上移动 `{WIDEST}` 行，则 `{off_grid.height:,}`／`{spanned.height:,}` 行（`{off_grid.height / spanned.height:.1%}`）实际跨度并非 `{WIDEST}` 个交易日，最长达 `{spanned['spanned'].max()}` 个交易日
print(
    f"a {WIDEST}-row shift on the straddle rows alone spans something other than {WIDEST} "
    f"sessions on {off_grid.height:,} of {spanned.height:,} rows "
    f"({off_grid.height / spanned.height:.1%}), up to {spanned['spanned'].max()} sessions"
)
# 显示文字：标的在 `{underlying_gaps['sessions']:,}` 个网格交易日上没有收盘价，共形成 `{underlying_gaps['runs']:,}` 段连续缺口
print(
    f"the underlying carries no close on {underlying_gaps['sessions']:,} grid sessions, "
    f"in {underlying_gaps['runs']:,} runs"
)

# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 按特征族构建特征
#
# <a id="c1-underlying-returns-and-realized-volatility"></a>
#
# ### C.1 标的收益与实现波动率
#
# 标的面板较为稠密，B.1 已统计无收盘价交易日及连续缺口。因此这里要求各窗口内每条观测都存在，与 C.4 的跨式报价窗口不同。共享计算函数为 `trailing_return` 和 `trailing_volatility`，且把 `sec_id` 纳入分段键，收益和波动率均不能跨越证券身份变化。实现波动率是溢价中 RV 一侧，使用后续步骤所期待的 `rv_` 前缀，不沿用基础函数的 `vol_` 命名。


# %%
def underlying_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在同一证券身份内计算复权收益、实现波动率及相对成交量。
    """Adjusted returns, realized volatility and relative volume, within one security identity."""
    df = reconcile_underlying_log_returns(df)
    volume_window = WINDOWS["volume_zscore"]
    mean = pl.col("volume").rolling_mean(volume_window).over(SEGMENT)
    std = pl.col("volume").rolling_std(volume_window).over(SEGMENT)
    return df.with_columns(
        *[
            trailing_return("adjusted_close", w, SEGMENT).alias(f"ret_{w}d")
            for w in WINDOWS["underlying_return"]
        ],
        *[
            trailing_volatility(
                "clean_log_return", w, SEGMENT, periods_per_year=PERIODS_PER_YEAR
            ).alias(f"rv_{w}d")
            for w in WINDOWS["realized_volatility"]
        ],
        ((pl.col("volume") - mean) / std.clip(lower_bound=EPS)).alias("volume_zscore"),
    )


# %% [markdown]
# <a id="c2-instrument-state"></a>
#
# ### C.2 工具状态
#
# 跨式组合的成本及其风险敞口。`theta_vega_ratio` 衡量单位波动率敞口对应的时间衰减，即仓位用所承担的风险换取什么。其分母以下限参数 `vega_floor` 截断，不采用通用数值防护阈值，因为千分之一的 vega 可能是真实报价，但由它算出的比率确实不宜解读。
#
# `instr_ret_1d` 和 `instr_ret_5d` **都不是投资者实际持有能够赚取的收益**。30 天期平值跨式每天重新选合约，B.1 的普查显示，相邻报价对应相同行权价和到期日的情形不到三分之一。因此 `instr_mid` 的变化是滚动合成工具价格的变化。保留它是因为价格水平跟踪期权市场对方差的报价；在此明确说明，避免下游把它解读为持仓损益。


# %%
def instrument_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 所交易跨式组合的成本、敞口和价格变化。
    """Cost, exposure and price change of the straddle being traded."""
    mid = pl.col("instr_mid")
    return df.with_columns(
        (pl.col("instr_theta") / pl.col("instr_vega").clip(lower_bound=LEVEL["vega_floor"])).alias(
            "theta_vega_ratio"
        ),
        (pl.col("instr_dte") / TARGET_DTE).alias("dte_normalized"),
        pl.col("instr_delta").abs().alias("abs_net_delta"),
        *[
            (mid / mid.shift(w).over(SEGMENT).clip(lower_bound=EPS) - 1).alias(f"instr_ret_{w}d")
            for w in WINDOWS["instrument_return"]
        ],
    )


# %% [markdown]
# <a id="c3-the-variance-risk-premium-and-the-surface-level"></a>
#
# ### C.3 方差风险溢价与曲面水平
#
# 各实现波动率期限的溢价均为隐含减实现，两者都是年化波动率，单位相同。比率是同一差异的乘法表示，其分母以下限 `realized_volatility_floor` 防护；否则某股票在参考窗口内完全没动过时会除以零，异常比率足以主导排名。
#
# `iv_skew_atm` 是同一行权价的看涨隐含波动率减去看跌隐含波动率。对真正的平值配对，看涨–看跌平价使两者应当接近，因此它衡量的是两条腿的剩余不一致，既反映曲面，也反映报价质量。


# %%
def premium_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 每个实现波动率期限上隐含波动率减去实现波动率。
    """Implied minus realized, at every realized-volatility horizon."""
    reference = WINDOWS["vrp_reference"]
    return df.with_columns(
        *[(pl.col("iv_atm") - pl.col(f"rv_{w}d")).alias(f"vrp_{w}d") for w in WINDOWS["vrp"]],
        (
            pl.col("iv_atm")
            / pl.col(f"rv_{reference}d").clip(lower_bound=LEVEL["realized_volatility_floor"])
        ).alias("iv_rv_ratio"),
        (pl.col("call_iv") - pl.col("put_iv")).alias("iv_skew_atm"),
    )


# %% [markdown]
# <a id="c4-surface-and-premium-dynamics"></a>
#
# ### C.4 曲面和溢价的动态
#
# 衡量隐含波动率和溢价在各自近期历史中处于什么位置，以及变化了多少。两个 z 分数均采用回看口径，各行的均值、标准差来自自身截至当时的历史，不跨整个样本估计。
#
# 回看 z 分数用现值减去最近 *n* 个交易日的均值，再除以这些日子的标准差。它反映今天的水平对该标的有多异常。共享基础函数要求窗口内每个交易日都存在数据才返回数值，这对稠密价格序列合理，却不适合这里：若每五天中只有四天有跨式报价，整个样本可能没有一段完整的 252 日窗口。因此这里单独编写 `session_zscore`。它采用同样的回看均值和离散度、同样防止标准差为零，只额外规定窗口内必须实际有多少交易日报价。
#
# 这个数由 `min_observations_fraction` 决定，下方单元测量它的取舍。若要求全窗口有报价，最长 z 分数几乎没有哪条有报价行能算出；配置规则可恢复大部分。代价是可比性下降：相同日历长度、使用不同观测数的 z 分数并不完全是同一统计量，下游也不会被告知拿到的是哪一种。


# %%
def min_observations(window: int) -> int:
    # 中文说明
    # 窗口能够产出特征值前，至少需有多少带报价的交易日。
    #
    # 须向**上**取整，因为配置比例是下限。例如 63 个交易日的 80% 是 50.4，若四舍五入为 50，则 50/63 仅为 79.4%。
    """Quoted sessions a window must hold before it produces a value.

    Rounded **up**: the configured fraction is a floor, and rounding to nearest would accept
    a window below it - 63 sessions at 80% is 50.4, and 50 of 63 is 79.4%.
    """
    return max(2, math.ceil(window * MIN_OBS))


def session_zscore(column: str, window: int) -> pl.Expr:
    # 中文说明
    # 按最近 *window* 个交易日标准化；其中实际有报价的日数可不同。
    """Standardize against the trailing *window* sessions, however many are quoted."""
    observations = min_observations(window)
    mean = pl.col(column).rolling_mean(window, min_samples=observations).over(SEGMENT)
    std = pl.col(column).rolling_std(window, min_samples=observations).over(SEGMENT)
    return (pl.col(column) - mean) / std.clip(lower_bound=EPS)


# %% [markdown]
# 最长窗口的 z 分数受这项规则影响最大，故用它比较两种要求下有报价行中实际能算出值的比例。

# %%
LONGEST = WINDOWS["iv_zscore"][-1]
strict_mean = pl.col("iv_atm").rolling_mean(LONGEST, min_samples=LONGEST).over(SEGMENT)
strict_std = pl.col("iv_atm").rolling_std(LONGEST, min_samples=LONGEST).over(SEGMENT)
defined = (
    panel.with_columns(
        ((pl.col("iv_atm") - strict_mean) / strict_std.clip(lower_bound=EPS)).alias("_every"),
        session_zscore("iv_atm", LONGEST).alias("_configured"),
    )
    .filter(QUOTED)
    .select(
        pl.col("_every").is_not_null().mean().alias("every"),
        pl.col("_configured").is_not_null().mean().alias("configured"),
    )
    .row(0, named=True)
)
# 显示文字：`{LONGEST}` 个交易日的 z 分数：若要求窗口每天都有报价，则在 `{defined['every']:.1%}` 的报价行上有定义；若只需 `{min_observations(LONGEST)}` 天有报价，比例为 `{defined['configured']:.1%}`
print(
    f"the {LONGEST}-session z-score is defined on {defined['every']:.1%} of quoted rows when every "
    f"session in the window must carry a quote, and on {defined['configured']:.1%} when "
    f"{min_observations(LONGEST)} of them must"
)


# %%
def dynamics_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 曲面和溢价的回看 z 分数及变动。
    """Trailing z-scores and changes of the surface and the premium."""
    reference = f"vrp_{WINDOWS['vrp_reference']}d"
    implied, cost = pl.col("iv_atm"), pl.col("instr_pct_of_S")
    momentum = WINDOWS["instrument_cost_momentum"]
    return df.with_columns(
        *[session_zscore("iv_atm", w).alias(f"iv_atm_z_{w}") for w in WINDOWS["iv_zscore"]],
        session_zscore(reference, WINDOWS["vrp_zscore"]).alias(
            f"vrp_zscore_{WINDOWS['vrp_zscore']}"
        ),
        *[
            (implied - implied.shift(w).over(SEGMENT)).alias(f"iv_mom_{w}d")
            for w in WINDOWS["iv_momentum"]
        ],
        *[
            (pl.col(reference) - pl.col(reference).shift(w).over(SEGMENT)).alias(f"vrp_mom_{w}d")
            for w in WINDOWS["vrp_momentum"]
        ],
        (cost - cost.shift(momentum).over(SEGMENT)).alias(f"instr_cost_mom_{momentum}d"),
    )


# %% [markdown]
# <a id="c5-quality-controls-the-null-policy-and-cross-sectional-standing"></a>
#
# ### C.5 质量控制、空值策略与截面位置
#
# 两个质量列是根据求解器自己的收敛状态码生成的标记。它们属于控制量；若模型依赖它们，读到的可能是定价引擎的特点而非市场。
#
# 空值规则只在此处统一应用一次，也决定可交易集合：当行有报价、且能在参考期限测出研究假设关注的溢价时便保留，不再附加其他条件。某个特征不可用就在该行留空。否则，若改为整行删除，就会将某个条件特征是否可得变成对标的池的筛选。本例确有这样的特征，下方会测量影响：若一个标的总是间歇报价，每段不到十个交易日，就没有恰好十日以前的历史可比较。若还要求 `iv_mom_10d` 可用，就会将整个标的排除，而不是只将其中一列留空。
#
# 在应用规则**之后**计算百分位，因为排名属于真正进入决策的截面，已剔除的行不在其中。


# %%
def tradable_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 先生成质量标记，统一应用空值规则，再按同一决策日计算相对位置。
    """Quality controls, the one null policy, then standing within the decision date."""
    converged = (pl.col("call_convergence") == "Converged") & (
        pl.col("put_convergence") == "Converged"
    )
    return (
        df.with_columns(converged.cast(pl.Float64).alias("qc_both_converged"))
        .filter(QUOTED)
        .drop_nulls(subset=NULL_POLICY)
        .with_columns(
            cross_sectional_percentile(source, "timestamp").alias(name)
            for source, name in RANKED.items()
        )
    )


# %% [markdown]
# 前述各部分组合为两个函数。`build_grid` 包含在交易日网格上的全部计算，也是 D.2 核查的对象，因为以行计的预热只有在裁剪可交易集合前才等价于交易日数。`build_features` 再加上筛选及百分位计算，D.3 会在截短面板上重新运行它。顺序有一项重要依赖：应先算实现波动率才有溢价，先有溢价才有其动态特征。


# %%
def build_grid(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 每个证券–交易日一行的全部回看特征族。
    """Every trailing family, on one row per security-session."""
    return (
        df.pipe(underlying_features)
        .pipe(instrument_features)
        .pipe(premium_features)
        .pipe(dynamics_features)
    )


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 可交易矩阵：从网格取有报价且已完成预热的行，然后排名。
    """The tradable matrix: the grid, cut to quoted and warmed-up rows, then ranked."""
    return build_grid(df).pipe(tradable_features)


# %%
grid = build_grid(panel)
built = tradable_features(grid)
FEATURE_COLUMNS = [
    # 工具状态
    "instr_rel_spread", "instr_pct_of_S", "instr_dte", "dte_normalized", "instr_delta",
    "abs_net_delta", "instr_gamma", "instr_theta", "instr_vega", "theta_vega_ratio",
    "instr_ret_1d", "instr_ret_5d",
    # 曲面水平与动态
    "iv_atm", "call_iv", "put_iv", "iv_skew_atm", "iv_atm_z_63", "iv_atm_z_252",
    "iv_mom_5d", "iv_mom_10d", "iv_mom_21d",
    # 方差风险溢价
    "vrp_5d", "vrp_10d", "vrp_21d", "vrp_42d", "vrp_63d", "iv_rv_ratio", "vrp_zscore_252",
    "vrp_mom_5d", "vrp_mom_10d", "instr_cost_mom_5d",
    # 实现波动率、截面位置、标的特征、质量
    "rv_5d", "rv_10d", "rv_21d", "rv_42d", "rv_63d",
    "vrp_21d_pctl", "iv_atm_pctl", "spread_pctl", "iv_rv_ratio_pctl",
    "ret_1d", "ret_5d", "ret_10d", "ret_21d", "volume_zscore",
    "qc_both_converged", "qc_any_estimated_iv",
]  # fmt: skip
stricter = grid.filter(QUOTED).drop_nulls(subset=[*NULL_POLICY, "iv_mom_10d"])
# 显示文字：网格含 `{len(grid):,}` 条证券–交易日记录，其中 `{len(built):,}` 条可交易
print(f"{len(grid):,} security-sessions on the grid, {len(built):,} of them tradable")
# 显示文字：登记表 `{len(FAMILIES)}` 个族共声明 `{len(FEATURE_COLUMNS)}` 项特征
print(f"{len(FEATURE_COLUMNS)} features declared across {len(FAMILIES)} register families")
# 显示文字：如果再要求 iv_mom_10d 有值，当前空值策略保留的 `{built['symbol'].n_unique()}` 个标的只会剩下 `{stricter['symbol'].n_unique()}` 个
print(
    f"requiring iv_mom_10d as well would leave {stricter['symbol'].n_unique()} of the "
    f"{built['symbol'].n_unique()} symbols the null policy keeps"
)

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 特征的时间约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 每种构造读取什么
#
# 以上共有四类运算。**滚动窗口**用于实现波动率、相对成交量及两个 z 分数族，在同一证券身份内以当前行为终点，向前读固定数量的**交易日**。**移位**读取同一序列上恰在若干交易日以前的那一行，若当时未报价则为空。**同期关系**包括各期限溢价、比率、偏斜及希腊字母比率，只读一个标的在一个交易日的记录。**截面统计**即四个百分位，使用 `.over("timestamp")`，只读取该日全部可交易标的，不读更早或更晚的日期。
#
# 四类操作都无需拟合。没有任何边界、缩放器或编码器需要先用整列估参再施加到每行。D.2 检查窗口，D.3 同时检查四类操作。
#
# <a id="f4-the-timing-contract-the-register-declares"></a>
#
# ### F4. 登记表声明的时间约定
#
# 每根横条都自决策时点向左延伸至该族读取的最早交易日，长度即回看长度。如果右端未抵达决策线，就表示决策时最新输入也已经滞后。这里所有横条都抵达决策线。

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="NYSE sessions",
    title="Two families reach back a year, and none reads past the decision",
    subtitle="Register lookback per family; a gap at the right edge is a lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision line "
        "by that family's lookback: 252 sessions for surface dynamics and the variance risk "
        "premium, 63 for realized volatility, 21 for the underlying family and for the "
        "cross-sectional percentiles, and five for instrument state. The surface-level and "
        "quality families read only the current session and so are drawn with no bar at all. "
        "Every bar reaches the decision line, so none of them is drawn with a gap at its "
        "right-hand end."
    ),
)

# %% [markdown]
# <a id="d2-warmup"></a>
#
# ### D.2 预热
#
# 核查时，将各列开头的连续空值与其窗口所跨的交易日数对照。如果某列在窗口尚不可能填满时就已经有值，则抛出异常。对 z 分数，检查依据是所需的最少观测数，而非完整窗口长度，因为首次凑足这些观测的交易日，就是配置规则允许产生数值的最早交易日。

# %%
warmup_audit(
    grid,
    {
        "ret_21d": WINDOWS["underlying_return"][-1],
        "rv_63d": WINDOWS["realized_volatility"][-1],
        "volume_zscore": WINDOWS["volume_zscore"],
        "instr_ret_5d": WINDOWS["instrument_return"][-1],
        "iv_mom_21d": WINDOWS["iv_momentum"][-1],
        "vrp_mom_10d": WINDOWS["vrp_momentum"][-1],
        "iv_atm_z_63": min_observations(WINDOWS["iv_zscore"][0]),
        "iv_atm_z_252": min_observations(WINDOWS["iv_zscore"][1]),
        "vrp_zscore_252": min_observations(WINDOWS["vrp_zscore"]),
    },
    entity=SEGMENT,
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 屏蔽留出期后结果不变
#
# 回看统计与同日截面统计共有一个可直接检验的性质：在止于留出期前的面板上重算，两面板共有行的结果应完全一致。如果参数用了整列拟合，截短列就会改变参数以及受其影响的所有行。比较两次构建能一次核查全部输出列，不依赖有人预先标注哪些变换会拟合参数。一侧为数值、另一侧为空也算差异。

# %%
seal = assert_values_agree(
    built.filter(pl.col("timestamp") < HOLDOUT_START),
    build_features(panel.filter(pl.col("timestamp") < HOLDOUT_START)),
    columns=FEATURE_COLUMNS,
    keys=PANEL_KEY,
)
seal.filter(pl.col("column").is_in(["vrp_zscore_252", "vrp_21d_pctl", "rv_63d"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 组装矩阵及检查覆盖
#
# 面板键为 `symbol` + `instrument_id` + `timestamp`。`instrument_id` 标明这是在某标的上构建的哪一种工具，本例每个标的每个交易日只生成一种，即 30 天期平值跨式，所以所有行该字段相同。仍把它纳入键，使同一标的若要生成第二个到期日或另一虚实程度的期权，也能沿用相同模式。
#
# 加载器提供或特征构造临时需要的九列按各自原因排除，见下方清单。随后断言保证清单可信：如果以后新增一列却未在任何地方登记，程序在这里报错，不会让它无声写入 parquet。
#
# 另有四列随矩阵写出，但**不属于模型特征**，已在 `config/setup.yaml::features.metadata` 中声明：标的价格及跨式的中间价、买价、卖价。保留它们使读者可以对照当时报价理解一行特征。`05_evaluation` 及共享建模加载器均按这些准确名称从特征列表剔除它们。

# %%
EXCLUDED = {
    "sec_id": "the segment the windows were counted within, not a model input",
    "close": "the unadjusted quote, superseded by adjusted_close",
    "adjusted_close": "a contemporaneous price beside a label derived from the same series",
    "adj_factor": "the cumulative corporate-action factor, an input to the adjustment",
    "identity_boundary": "a flag on the input series, consumed by the return construction",
    "clean_log_return": "the intermediate the realized-volatility family standardizes",
    "volume": "a raw level across symbols of very different size, shipped as its z-score",
    "call_convergence": "a solver status string, summarized by qc_both_converged",
    "put_convergence": "a solver status string, summarized by qc_both_converged",
}

# %%
accounted = {*PANEL_KEY, *FEATURE_COLUMNS, *METADATA, *EXCLUDED}
assert set(built.columns) == accounted, f"unaccounted columns: {set(built.columns) ^ accounted}"
features = built.select([*PANEL_KEY, *FEATURE_COLUMNS, *METADATA]).sort(PANEL_KEY)
assert features.select(PANEL_KEY).is_duplicated().sum() == 0, "duplicate panel key"
assignment = assign_families(FEATURE_COLUMNS, FAMILIES)
register_frame(FAMILIES, FEATURE_COLUMNS).select(["family", "columns", "role", "representation"])

# %% [markdown] tags=["results"]
# 矩阵从 **2017-02-02** 到 **2021-12-31**，共有 **620 个标的**、**354,265 行**、**47 项特征**。构建所用的交易日网格原有 **635,727** 行，其中 **281,462** 行没有报价或仍在空值规则的预热期。最长预热期截至 **2018-01-03**；其后逐月查看各族，最低月度覆盖为 **0.494**，出现在 **2020 年 4 月**的曲面动态族。252 个交易日窗口至少要有 202 日报价，而当年春季标的池更替剧烈，约半数未满足要求。

# %% [markdown]
# 下方预热边界从面板首个交易日开始，按登记表中最长回看期向后计数。它是事先声明的长度，不是从产生的数值反推的日期。

# %%
SESSIONS = panel["timestamp"].unique().sort()
WARMUP_END = SESSIONS[max(f.lookback for f in FAMILIES)]
coverage = family_coverage(features, assignment, every="1mo")
floor = coverage.filter(pl.col("timestamp") >= WARMUP_END)
thinnest = min(floor[c].min() for c in set(assignment.values()))
# 显示文字：`{len(FEATURE_COLUMNS)}` 项特征，`{len(features):,}` 行，`{features['symbol'].n_unique()}` 个标的
print(
    f"{len(FEATURE_COLUMNS)} features, {len(features):,} rows, {features['symbol'].n_unique()} symbols"
)
# 显示文字：`{features['timestamp'].min()}` 至 `{features['timestamp'].max()}`，预热结束于 `{WARMUP_END}`
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}, warmup ends {WARMUP_END}")
# 显示文字：网格有 `{len(grid) - len(built):,}` 行未报价或处于空值规则的预热期
print(f"{len(grid) - len(built):,} grid rows were unquoted or inside the null policy's warmup")
# 显示文字：预热后覆盖最低的特征族–月份组合：`{thinnest:.3f}`
print(f"thinnest family-month past warmup {thinnest:.3f}")

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 覆盖度随时间的变化
#
# 重点看虚线右侧。左侧是全样本中最长的几个窗口首次积累历史的时期，所以那里的低覆盖不能解读为数据出了问题，画边界正是为了区分这种预热。
#
# 边界之后，四个特征族按构造始终完整，因为它们读取的是稠密的标的数据或报价本身。实现波动率自身窗口填满后也达到完整。仍不完整的三个族都要求跨式在某个特定的较早交易日有报价。它们的覆盖会同步下降，因为同一批报价标的的更替同时影响了三者。

# %%
plot_coverage_through_time(
    coverage,
    warmup_boundary=WARMUP_END,
    title="Past the warmup, April 2020 is the worst month for every family that thins",
    subtitle="Monthly non-null share per feature family",
    alt=(
        "Line chart of non-null share by feature family by month, on a y-axis running from about "
        "0.47 to one, with a dashed vertical line at the start of 2018 marking the end of the "
        "warmup. The cross-sectional, quality, surface-level and underlying families sit flat at "
        "one for the whole sample. Realized volatility starts at about 0.6 and climbs to one "
        "within the first half of 2017, then stays there. To the left of the warmup line the "
        "variance-risk-premium and surface-dynamics families are still filling their longest "
        "windows and run at their lowest values of the whole chart, about 0.57 and 0.48. Past "
        "the warmup line, instrument state runs near 0.97, the variance-risk-premium family near "
        "0.90, and surface dynamics is the lowest line throughout, rising from about 0.73 in "
        "early 2018 to about 0.8 by 2019. All three dip sharply in April 2020 - to 0.945, 0.824 "
        "and 0.494 - which is the lowest each of them reaches after the warmup, and all three "
        "recover over the following year without regaining their 2019 level."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征的实际形态
#
# 四项性质决定这份矩阵是否可用：每项特征的取值尺度、截面差异是否足以对标的排序、整套特征中有多少只是以不同列名表达同一种排序，以及特征取值能持续多久。`05_evaluation` 将逐折检验矩阵中是否有特征具有预测力。
#
# <a id="f2-the-premium-family-in-every-form-it-is-carried"></a>
#
# ### F2. 溢价特征族在矩阵中的全部表示形式

# %%
plot_feature_distributions(
    features,
    ["vrp_21d", "vrp_63d", "iv_rv_ratio", "vrp_zscore_252", "vrp_mom_5d", "vrp_21d_pctl"],
    title="The same premium is peaked, bell-shaped or flat by representation",
    subtitle="Premium family over every row in the matrix, display tails clipped",
    alt=(
        "Six histograms in two rows. The 21-session and 63-session premiums and the five-session "
        "premium change are all very sharply peaked just above zero with a long thin tail to the "
        "left and almost none to the right. The implied-to-realized ratio below them is a broad "
        "asymmetric hump peaking a little above one and running from about 0.4 to 2.6, and the "
        "252-session z-score is a broad bell centred near zero and skewed left, spanning about "
        "minus four to two. The percentile is flat across its whole zero-to-100 range, with a "
        "single narrow notch at the middle."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 截面离散程度随时间的变化
#
# 截面策略需要标的之间有差异。若某天分布带收窄为零，无论平均溢价多高，都没有可用的排序。

# %%
plot_cross_sectional_dispersion(
    features,
    "vrp_21d",
    every="1mo",
    title="April 2020 is the one month the interdecile band sat below zero",
    subtitle="Interdecile band of the 21-session premium, by month",
    alt=(
        "Shaded band of the 10th to 90th percentile of the 21-session premium by month, with the "
        "median drawn through it. The median sits between zero and 0.05 for almost the whole "
        "sample and the band is roughly plus or minus 0.1 wide, never narrowing to nothing. In "
        "April 2020 the median falls to about minus 0.32 and the band drops with it, its upper "
        "edge reaching about minus 0.08 and its lower edge about minus 0.7 - the only month in "
        "which the whole band lies below zero. Both recover by late 2020."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 如果两个特征对面板各行给出的排序几乎相同，二者能为彼此补充的信息就很少。用两者拟合无惩罚线性模型时，模型会把共同贡献分摊给两个系数，导致系数在不同验证折之间不稳定。每个系数都可能大幅变动，而二者的联合效应几乎不变。对系数施加惩罚可以抑制这种波动，树模型遇到的问题也有所不同，但无论采用哪种模型，第二列带来的增量信息都比多出一列所暗示的要少。本笔记本在拟合模型之前先将特征分组，以揭示这种冗余。
#
# 将每列的值替换为秩，两两计算秩之间的相关系数，即 Spearman 秩相关，再按照距离 $1 - |\rho|$ 对特征聚类。因此，强负相关和强正相关都表示两个特征携带高度重复的信息。虚线标出按副标题所列秩相关阈值切树的位置，在虚线右侧已经合并的每个分支各成一组。
#
# 解读这棵树之前，需要了解估计方法的两个性质。首先，计算秩时将各标的、各日期的行合并起来。两个特征被归入同一组，可能因为它们对标的给出的排序相似，也可能因为它们随时间一起变动，或两者兼有。这种估计适合检验矩阵是否重复携带同一列的信息。至于两个特征是否在同一个周五对各标的给出相同排序，则是另一个问题。其次，估计采用从各行中随机抽取的固定样本，因为两两计算相关性的工作量随列数呈平方增长。抽样使用固定种子，因此每次运行都会得到同一棵树。
#
# 本节产出的是这些特征组。`05_evaluation` 随后会针对进入其筛选环节的特征，使用留出期之前的日期，自行计算合并样本的 Spearman 秩相关，统计超过同一阈值的特征对数，再打印其中相关性最强的特征对。

# %%
CUT = 0.7
clusters = plot_redundancy_clusters(
    features,
    FEATURE_COLUMNS,
    cut=CUT,
    title="The premium sits apart from its own two inputs",
    subtitle=r"Average linkage on $1 - |\rho_s|$, cut drawn at $|\rho_s| = 0.7$",
    alt=(
        "Dendrogram of every feature in the matrix. The largest cluster below the cut holds ten "
        "columns and mixes the two things the premium is the difference of: the three implied "
        "volatilities and the implied-volatility percentile join the four longer realized-"
        "volatility windows, together with the straddle's premium as a share of spot and the "
        "theta-vega ratio. The premium columns themselves sit in a separate branch, where the "
        "42-session and 63-session premiums pair off and the 21-session premium joins the ratio, "
        "the z-score and their percentiles. The momentum columns form a third branch. The "
        "straddle's relative spread and its percentile pair off tightly with each other and with "
        "nothing else, and that pair, the two quality controls and the skew all attach to the "
        "rest of the tree only near the root."
    ),
)

# %% [markdown] tags=["results"]
# 在 $|\rho_s| = 0.7$ 处切开冗余树，**47** 列分为 **26 个簇**，其中只有 **8** 个含多个成员。最大簇有 **10** 项：隐含波动率与实现波动率表达相近排序。两者之差即溢价属于另一簇，说明它承载的是波动率水平本身没有完整包含的那部分信息。

# %%
sizes = Counter(clusters.values())
# 显示文字：在阈值 `{CUT}` 下，`{len(FEATURE_COLUMNS)}` 项特征聚成 `{len(sizes)}` 簇
print(f"{len(sizes)} clusters over {len(FEATURE_COLUMNS)} features at cut {CUT}")
# 显示文字：其中 `{sum((1 for n in sizes.values() if n > 1))}` 簇含不止一列，最大簇有 `{max(sizes.values())}` 列
print(
    f"{sum(1 for n in sizes.values() if n > 1)} of them hold more than one column, "
    f"the largest {max(sizes.values())}"
)

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排序稳定性
#
# 右图比较相邻**决策时点**间的标的排序；`config/setup.yaml` 声明每周五收盘决策。左图是特征自身的自相关，并非收益自相关，延伸到两倍持有期。如果仓位还未平仓，特征取值已失去持续性，那么无论计算当日预测力多强，都难以支持这种交易节奏。估计时，先在每个标的内部选恰好相隔规定滞后的日期对，再取各标的估计的中位数，并对标的做自助抽样得到区间。若直接混合所有标的日，只要标的长期处于不同水平就会得到很高相关，无论单个标的自身是否持续。

# %%
DECISION_DATES = (
    features.group_by(pl.col("timestamp").dt.truncate("1w"))
    .agg(pl.col("timestamp").max().alias("decision"))["decision"]
    .sort()
    .to_list()
)

plot_persistence(
    features,
    ["vrp_21d", "vrp_zscore_252", "iv_atm", "rv_21d", "instr_rel_spread"],
    entity="symbol",
    max_lag=2 * HOLD_SESSIONS,
    decision_dates=DECISION_DATES,
    title="The premium decays to zero inside the holding period; the levels do not",
    subtitle=f"Median over symbols to {2 * HOLD_SESSIONS} sessions",
    alt=(
        "Two panels. On the left, autocorrelation against lag. The 21-session premium and its "
        "252-session z-score both start near 0.94 at lag one and fall almost on top of each "
        "other in a near-straight line, crossing zero at lag 20 and lag 18 respectively, reaching "
        "about minus 0.14 near lag 25 and coming back to about minus 0.06 by lag 42. Implied "
        "volatility and "
        "21-session realized volatility start slightly higher, near 0.97, and decay far more "
        "slowly, still at 0.35 and 0.20 at lag 42 and never crossing zero. The relative spread "
        "starts much lower, at about 0.51, and flattens near 0.19. The bootstrap ribbons are "
        "narrow throughout. On the right, the cross-sectional rank correlation between "
        "consecutive weekly decisions puts implied volatility highest at 0.95 and realized "
        "volatility next at 0.90, the premium and its z-score together near 0.69, and the "
        "relative spread lowest at 0.51."
    ),
)

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 写出产物
#
# 写出 parquet，并随附记录内容摘要、行数、键列及输入摘要的文件。本阶段不读取任何上游案例产物，因此随附文件只登记从加载器读取的两个面板，均限定在实际使用的列和时间窗口。由此可回答“哪一版市场数据生成了这些数值”。摘要按数据内容而非文件字节计算，行序及 parquet 元数据不会改变它，而任一特征值变化都会改变摘要。

# %%
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=PANEL_KEY,
    written_by="case_studies/sp500_options/03_financial_features.py",
    inputs={
        "load_sp500_options_straddles": value_digest(quotes),
        "load_sp500_daily_bars": value_digest(
            underlying.select(["timestamp", *SEGMENT, "close", "adj_factor", "volume"])
        ),
    },
)
# 显示文字：已写入 `{display_path(FEATURES_DIR / 'financial.parquet')}`，摘要 `{record['digest']}`
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}, digest {record['digest']}")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含什么，还缺什么
#
# 对刚写好的文件先问两件事。第一，看每列内容：空值、恰等于零的比例、极端值距分布主体多远、有无常量。某项跨越阈值，意味着需要用文字解释，不会自动作出处理决定。
#
# 第二个问题用缺失值计数回答不了。**应按标签声明的键测量覆盖率。** 若某 `(symbol, instrument_id,
# timestamp)` 有标签，却没有对应特征行，任何模型都无法在它上面评分，甚至在拟合之前就已从所有特征族共同丢失。
#
# 导致矩阵合理缺行的两个机制，其实是同一个窗口在标的历史不同时刻出现。只有 `vrp_21d` 与 `rv_21d` 均积累完毕，空值规则才保留记录，因此起初要消耗 21 个交易日的参考窗口。**若标的报价历史中断，还要再次付出同样的代价**：回看窗口不能跨缺口，只能在恢复报价后重新填满，使缺行落在标的自身活跃期间内部。两处预算均是 21 个交易日，这是表格可以检验的事先预期；若内部连续缺失长度超过它，就不只是重新填充造成的。

# %%
# `labels/` 还保存合约往返交易及对冲路径，二者是构建标签所用输入，本身不是标签，因此须按已声明的名称构造总体，不从目录全部文件推断。
DECLARED_LABELS = [setup["labels"]["primary"], *setup["labels"]["variants"]]
LEADING_BUDGET = FEATURES["windows"]["vrp_reference"]
# 显示文字：前端预热预算 `{LEADING_BUDGET}` 个交易日，对应 `{NULL_POLICY}` 空值规则所需的历史
print(f"leading budget {LEADING_BUDGET} sessions = the {NULL_POLICY} null policy filling")

report = quality_report(
    features,
    name="financial features",
    key_columns=PANEL_KEY,
    expected=label_universe(CASE_DIR, labels=DECLARED_LABELS, keys=PANEL_KEY),
    keys=PANEL_KEY,
    entity=["symbol", "instrument_id"],
    session="timestamp",
    expected_missing={
        "leading": (LEADING_BUDGET, f"the {NULL_POLICY} null policy filling"),
        "interior": (LEADING_BUDGET, "the null policy refilling after a break in quoted history"),
        "absent": (None, f"never {LEADING_BUDGET} quoted sessions to fill the null policy on"),
    },
)
render_quality_report(report)

# %% [markdown]
# 对于区段内部缺失，声明假定每个相关键前都有一段中断；`absent` 类则表示该标的根本没有那些交易日。两种原因都无法直接从表中看出，因此在此用矩阵自身记录核验：计算每个键的特征本应读取的窗口内，实际拥有多少行。若历史行数低于规则下限，就无法生成该键的特征。

# %%
sessions = features.select("timestamp").unique().sort("timestamp").with_row_index("i")
rows_behind = (
    report["missing_classified"]
    .filter(pl.col("where") != "leading")
    .join(sessions, on="timestamp")
    .join(
        features.select("symbol", "timestamp").join(sessions, on="timestamp"),
        on="symbol",
        suffix="_b",
    )
    .filter(pl.col("i_b").is_between(pl.col("i") - LEADING_BUDGET, pl.col("i") - 1))
    .group_by(["symbol", "i"])
    .len()
)
outside = (
    report["missing_classified"].filter(pl.col("where") != "leading").join(sessions, on="timestamp")
)
if outside.height:
    starved = outside.join(
        rows_behind.filter(pl.col("len") >= LEADING_BUDGET), on=["symbol", "i"], how="anti"
    )
    # 显示文字：预热期外缺失的 `{outside.height:,}` 个键中，`{starved.height:,}` 个（`{starved.height / outside.height:.2%}`）在此前不足空值规则所需的 `{LEADING_BUDGET}` 行
    print(
        f"of {outside.height:,} missing keys outside the warmup, {starved.height:,} "
        f"({starved.height / outside.height:.2%}) have fewer than the {LEADING_BUDGET} rows the "
        "null policy reads behind them"
    )

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收结论
#
# **特征覆盖了已声明标签所含键的 98.10%，缺口来自同一窗口在两个位置的预热。** 在 6,704 个缺失键中，有 6,560 个位于各标的首个特征行之前。每个标的的前端缺失期中位数为 6 个交易日，预算为 21 个交易日。只有一个标的超出预算，超出部分涉及 18 个键。另有 138 个键位于十个标的各自的时间跨度内部，连续缺失**最长恰为 21 个交易日**。窗口无法跨越缺口，因此在标的报价历史中断后，必须重新积累足够的数据才能满足空值规则。实际核查证实了这一解释：这些键中有 97.83% 的键在此前都凑不齐规则要读取的 21 行。
#
# 内部连续缺失的最大长度恰好等于预算，体现了预先声明预算的价值。如果某段缺失比窗口还长，就另有原因。此次没有这样的缺失段，因此以后运行时若出现，就应检查发生了什么变化。
#
# **另有 7,227 个键有特征行却没有标签**，这是本案例中唯一一个矩阵覆盖范围比标签*更广*的阶段。计算跨式组合收益需要在窗口两端都能给所持合约定价，而计算特征只需截至决策时点的交易日数据，因此，即使某个决策日无法生成标签，矩阵仍能描述该日的状态。只有特征而没有标签的行不会在与标签连接时匹配，矩阵中仍保留这些行。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **按量实际所属的时间网格计算窗口。** 对间歇性挂牌的工具，直接按行调用 `shift(21)` 跳过的是 21 个报价，而非 21 个交易日；在本面板近半数情形二者不同。重新索引到标的交易日历，登记表声明的回看期限才名副其实。
# - **构建特征前先声明时间约定。** 登记表将各族回看长度和滞后固定在配置中；预热断言、时间图及读者可执行的审核都读相同数值。
# - **当列名易令人误解时，明确它实际是什么。** 每日重新选择的 30 天期跨式价格变化，不是任何人持有一笔仓位所赚的收益；这层含义需要正文说明。
# - **通过重建检验是否未动留出集。** 屏蔽较晚日期后重算面板，逐值比较，可捕获任何在全样本上拟合的变换，包括原先无人意识到需要检查的变换。
# - **建模前先阅读矩阵。** 分布、离散、冗余及衰减分别约束可能的用法：截面差异为零就无法排序，排序在持有期内已消失也无法按当前节奏交易。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 溢价比较前瞻报价与历史估计。只有在实现波动率在合约存续期内持续时，差额才真正具有风险溢价的意义。本笔记本采用这一假设，未检验它。
# - 最少观测数规则用可比性换取覆盖。252 个交易日 z 分数若实际用 202 条报价计算，与用满 252 条不完全是同一统计量，下游也不知道拿到哪一种。
# - 每个标的每个交易日只生成一个 30 天期平值跨式，因此看不到期限结构，也看不到波动率曲面的两翼。偏斜列是同一行权价两条腿的残差差异，不是波动率微笑。
# - 此处所有特征都是事先定义的规则。`04_model_based_features` 将加入规则本身从数据估计而来的模型输出特征。
