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
# <a id="cme-futures-feature-engineering"></a>
#
# # CME 期货：特征工程
#
# 期货面板能提供股票面板所没有的信息：同一种商品在多个不同交割日的报价并列可见。这组价格构成**期限结构**，最近到期的合约（**近月合约**）与下一份合约之间的价差体现了**持有收益**。决定头寸时即可知道持有收益，无须根据过去的收益率推断。本笔记本构建持有收益特征，以及解读它时用作参照的动量、波动率和日历特征族，说明各自的窗口和滞后，并验证它们都没有读取日期等于或晚于决策日期的结算价。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 分别用同日有报价的两份和三份合约构建持有收益和曲线形状，理解为什么计算该价差需要交易所的实际结算价，而本笔记本中所有收益率都需要使用经换月调整的价格
# - 在编写计算代码之前，写明每个特征族需要回看多少个交易日，以及需要等待多久才能获得公布的输入数据
# - 在同一决策日期**且**同一合约序位内对品种排名，确保近月持有收益不会与远月持有收益比较
# - 留出后期交易日，重新构建整个矩阵，核对每个值是否一致，以此区分回溯统计量与在全样本上拟合的统计量
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 对应章节、输入与产出
#
# 第 8 章，第 8.1-8.6 节。本笔记本通过 `load_cme_futures()` 读取每个品种三个期限按交易日对齐的日结算行情，并读取 `config/setup.yaml`。输出为 `features/financial.parquet` 及其 `.digest.json` 配套文件。[`05_evaluation`](05_evaluation.ipynb) 读取特征文件，逐折检验其中是否有特征具有预测力；从 [`06_linear`](06_linear.ipynb) 开始的建模笔记本也读取该文件，将特征与标签合并为一个训练矩阵。[`04_model_based_features`](04_model_based_features.ipynb) 直接使用同一批结算行情，无须读取该文件。两组特征在建模阶段汇合。

# %%
# 中文说明
# CME 期货：特征工程。
"""CME Futures: Feature Engineering."""

from datetime import date

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import yaml
from ml4t.engineer.features.momentum import rsi
from ml4t.engineer.features.regime import variance_ratio
from ml4t.engineer.features.volatility import yang_zhang_volatility
from plotly.subplots import make_subplots

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps
from case_studies.utils.feature_engineering import (
    EPS,
    assert_values_agree,
    assign_families,
    cross_sectional_percentile,
    families_from_config,
    family_coverage,
    momentum_volatility_block,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    rolling_zscore,
    trailing_return,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_cme_futures
from data.futures.contracts import annualized_carry, expiry_ordered_curve
from utils.artifact_specs import resolve_label_horizon
from utils.paths import display_path, get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt, style_subplot_titles

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("cme_futures")
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# `START_DATE` 指定构建面板的首个交易日。留空时使用加载器提供的全部历史数据；指定日期则会缩短窗口。若只想快速跑一遍最近几年的数据，而非整个样本，修改此项即可。

# %% tags=["parameters"]
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 所有窗口、参与排名的列及其映射、综合指标的定义、板块映射、决策期限和留出集边界，都在 `config/setup.yaml` 中声明，并在此处绑定到相应变量。这样，特征登记表、预热期断言和时序图就能共用同一组数值。
#
# 其中两项设置决定了如何解读本笔记本的其余内容。**决策周期**是相邻两次再平衡之间的结算交易日数，它决定了 F 节的持续性图需要考察多长的时距：如果一个特征的排序在下次再平衡前就已衰减，那么无论它在计算当天的预测效果有多好，都无法按这一频率交易。**留出集**是一段后期交易日，任何特征选择都不得使用。D 节剔除这段数据后重建整个矩阵，以验证这里的计算均不依赖留出集。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FEATURES = setup["features"]
FAMILIES = families_from_config(setup)
WINDOWS = FEATURES["windows"]
RANKED = FEATURES["ranked"]
LEVEL = FEATURES["thresholds"]
SECTOR = {p: g for g, ps in setup["universe"]["product_groups"].items() for p in ps}
SEASONAL = list(FEATURES["seasonal_sectors"])
PERIODS_PER_YEAR = setup["evaluation"]["periods_per_year"]
DECISION_CYCLE = int(
    resolve_label_horizon("cme_futures", setup["labels"]["primary"], setup).rstrip("Dd")
)
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
HOLDOUT_END = date.fromisoformat(setup["evaluation"]["holdout_end"])
# 有两个交易日只有一家清算机构的结算文件，缺少另一家的文件。`setup.yaml` 列出了具体日期和原因。C.5 中的每个百分位都在同一日期内计算，仅用一家机构的品种算出的百分位与用全部三十个品种算出的百分位不可比，因此剔除这两个交易日。
EXCLUDED_SESSIONS = [
    date.fromisoformat(str(d)) for d in setup["universe"].get("excluded_sessions", [])
]

# 面板键，以及计算各项横截面统计量时使用的分组。
ENTITY = ["product", "position"]
PANEL_KEY = ["product", "position", "timestamp"]
WITHIN_DATE = ["timestamp", "position"]

# 显示文字：已声明 `{len(FAMILIES)}` 个特征族，其中有 `{len(RANKED)}` 个特征除了保留数值外还参与排名
print(f"{len(FAMILIES)} feature families declared, {len(RANKED)} of their levels also ranked")
# 显示文字：决策周期为 `{DECISION_CYCLE}` 个结算交易日，因此策略每周再平衡一次
print(f"Decision cycle {DECISION_CYCLE} settlement sessions, so the strategy rebalances weekly")
# 显示文字：留出集从 `{HOLDOUT_START}` 至 `{HOLDOUT_END}`，本笔记本中的任何特征选择均不得使用这段数据
print(f"Holdout {HOLDOUT_START} to {HOLDOUT_END}, which no selection in this notebook may read")

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 策略假设认为哪些特征包含信息
#
# 这是一个关于曲线形状的横截面假设：30 个 CME 品种横跨股指、利率、能源、金属、货币、谷物和畜牧板块，其中近月合约价格高于远月合约的品种会获得这种曲线形状所隐含的展期收益，并在接下来的一周继续获得这项收益。由此引出三点。
#
# **信号**是持有收益，也是这里唯一不由过去收益率决定的特征族。它直接来自报价，本身无须回看历史。平滑值、z 分数和持有收益的变化用于判断今天的价差*对这个品种而言*是否异常，这与判断价差是否宽是两个问题。
#
# **条件变量**是动量和波动率。期货研究将持有收益和趋势视为两种独立的溢价，因此矩阵包含四个期限的收益率、各自经风险调整后的指标、取得这些收益时的离散程度，以及市场呈现趋势还是均值回归。日历特征族不参与排名，而是指出观测谷物或取暖燃料曲线时正值一年中的哪个时段。登记表的 `role` 列记录的正是这种用途，任何断言都无法单凭数值推知它。
#
# 本案例区别于其他面板案例之处在于**比较范围**。每个品种在每个日期有三个期限的合约交易，近月持有收益和远月持有收益是不同的量，因此下文的每个百分位都在同一日期**且**同一合约序位内计算。跨序位排名会把 ES 近月合约和 ES 第三个月份的合约排在一起，把两者的差异当成信息。
#
# 登记表在 `config/setup.yaml` 中声明，每个特征族占一行。表中所有滞后均为零：结算价在其所属交易日的收盘时公布，而决策在周五收盘时作出，因此这里的各个特征族都无须额外等待输入数据发布。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入数据及其可观测性
#
# 每一行对应一个品种、一个合约序位和一个交易日。序位 0 对应近月合约，1 对应第二份合约，2 对应第三份合约。每行包含两个价格序列的观测值，分别回答不同的问题。`adj_close` 经过换月调整，因此可以计算跨越换月日的收益率，避免更换合约造成的价格跳变。`raw_close` 是交易所的实际结算价，因此用它计算两个期限的价差，衡量的是当天的曲线形状，不会混入各个调整后序列中累积的换月历史。
#
# 结算价为零或负数时，不能用作计算价格比率的基准。WTI 在 2020-04-20 的结算价为负；若不处理，这样一行数据就会影响所有包含它的窗口，导致收益率符号错误、波动率大小失真。在这里统一将这类价格设为空值，笔记本其余部分沿用这一数据处理规则。

# %%
PRICES = ["adj_open", "adj_high", "adj_low", "adj_close", "raw_close"]
bars = (
    load_cme_futures(products=sorted(SECTOR))
    .rename({"session_date": "timestamp", "tenor": "position"})
    .filter(~pl.col("timestamp").is_in(EXCLUDED_SESSIONS))
    .with_columns(pl.when(pl.col(c) > 0).then(pl.col(c)).otherwise(None).alias(c) for c in PRICES)
    .sort([*ENTITY, "timestamp"])
)
if START_DATE is not None:
    bars = bars.filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())

# 显示文字：`{len(bars):,}` 条行情记录，涵盖 `{bars['product'].n_unique()}` 个品种的 3 个合约序位
print(f"{len(bars):,} bars over {bars['product'].n_unique()} products at 3 contract positions")
print(f"{bars['timestamp'].min()} to {bars['timestamp'].max()}")

# %% [markdown]
# 在开始计算之前，值得先看一看品种池，因为下文的横截面特征族每天都要对这三十个品种进行相对排名。板块划分取自 `config/setup.yaml`。表中每行对应一个板块，最后一列汇总该板块内各品种近月合约的单日成交手数，取其中位数。
#
# 其中两点会影响后续分析。七个板块的规模不一，各有三至六个品种，因此 C.5 中板块内排名的粒度较粗。流动性也相差悬殊。美国国债期货和股指期货两个板块的近月合约单日成交量中位数都在数十万手量级，畜牧期货板块则在数万手量级。因此，在排名时把这三十个品种视为同样容易成交，仍是一个有待第 18 章成本分析检验的假设，本阶段尚未证实这一点。

# %%
(
    bars.filter(pl.col("position") == 0)
    .with_columns(pl.col("product").replace_strict(SECTOR, default="unknown").alias("sector"))
    .group_by("sector")
    .agg(
        pl.col("product").unique().sort().str.join(", ").alias("products"),
        pl.col("timestamp").min().alias("first session"),
        pl.col("timestamp").max().alias("last session"),
        pl.col("volume").median().cast(pl.Int64).alias("median front-month volume"),
    )
    .sort("median front-month volume", descending=True)
)

# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 特征构建：按特征族分节说明
#
# <a id="c1-term-structure"></a>
#
# ### C.1 期限结构
#
# 持有收益等于近月合约与下一到期合约的价格之比取自然对数，再除以两者以年计的到期间隔：
#
# $$c_{p,t} = \frac{12}{m^{(1)}_{p,t} - m^{(0)}_{p,t}} \, \ln \frac{F^{(0)}_{p,t}}{F^{(1)}_{p,t}}$$
#
# 其中，上标表示当天有报价的合约按到期时间排列的序位，$F$ 为结算价，$m$ 为合约月份。在**现货溢价**状态下，近月合约比远月合约贵，持有收益为正；在**期货溢价**状态下，近月合约较便宜，持有收益为负。
#
# 本面板的三个合约序位采用 Databento 的成交量排名，并非到期顺序：临近换月时，即将到期的合约已失去成交量领先地位，落到序位 1，排在接替它的合约之后。因此，构建曲线时使用第 2 章汇总数据中每行保留的 `contract_month`，也用这些合约月份确定间隔：能源曲线相隔一个月，金融期货曲线相隔三个月，谷物和畜牧期货的间隔则不规则。除以这个间隔，各品种的持有收益就统一到了相同的年化尺度，供 C.5 进行横截面排名。
#
# 曲率等于第一份与第二份合约之间的持有收益减去第二份与第三份合约之间的持有收益，两项均按上述尺度年化。一条曲线可以既呈现现货溢价，又带有弯曲；两者从不同角度反映压力位于曲线的哪一段。持有收益和曲率都是每个品种在每个日期各有一个值，由三个合约序位共享。出于 B 节所述的原因，两者都使用 `raw_close`。
#
# 以下平滑值、z 分数和变化量的窗口只计入曲线实际有报价的交易日，并不涵盖面板中的每个交易日。某品种的第二份合约当天没有成交，就没有当天的持有收益。若在窗口中保留这个缺口，随后三周的平滑值都会为空。`build_features` 中的左连接会恢复这些日期，并将其持有收益保留为空值。z 分数截断在正负五个标准差以内。矩阵保留其数值，不对它排名，因此在单个结算价使比值大幅偏离的那些周，截断限制的是模型读入的数值，也是 C.5 中计算交互得分时用作乘数的数值。
#
# 这两个量都没有现成的库函数可直接计算。`ml4t.engineer.features` 提供的是单一价格序列的统计量，而期限结构描述的是多个同期序列之间的关系。因此，本小节是笔记本中唯一就地实现特征构建而非导入实现的地方。


# %%
def term_structure(bars: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 按品种和日期计算持有收益、曲率，以及两者对该品种而言各有多异常。
    """Carry, curvature, and how unusual each is for this product, per product-date."""
    smoothing = WINDOWS["carry_smoothing"]
    near = annualized_carry(pl.col("f0"), pl.col("f1"), pl.col("m0"), pl.col("m1"))
    far = annualized_carry(pl.col("f1"), pl.col("f2"), pl.col("m1"), pl.col("m2"))
    curve = (
        expiry_ordered_curve(bars.filter(pl.col("position") <= 2))
        .with_columns(near.alias("carry_pct"), (near - far).alias("curve_curvature_norm"))
        .drop_nulls("carry_pct")
    )
    band = LEVEL["carry_regime_band"]
    curve = curve.with_columns(
        pl.col("carry_pct").rolling_mean(smoothing).over("product").alias("carry_21d"),
        pl.col("curve_curvature_norm")
        .rolling_mean(smoothing)
        .over("product")
        .alias(f"curvature_{smoothing}d"),
        pl.when(pl.col("carry_pct") > band)
        .then(1)
        .when(pl.col("carry_pct") < -band)
        .then(-1)
        .otherwise(0)
        .cast(pl.Int32)
        .alias("carry_regime_num"),
    )
    return curve.with_columns(
        *[
            (pl.col("carry_21d") - pl.col("carry_21d").shift(w).over("product")).alias(
                f"carry_momentum_{w}d"
            )
            for w in WINDOWS["carry_momentum"]
        ],
        *[
            rolling_zscore("carry_21d", w, "product").clip(-5.0, 5.0).alias(f"carry_zscore_{w}d")
            for w in WINDOWS["carry_zscore"]
        ],
    ).drop("f0", "f1", "f2", "m0", "m1", "m2")


# %% [markdown]
# <a id="c2-momentum-risk-adjusted-momentum-and-volatility"></a>
#
# ### C.2 动量、风险调整后动量与波动率
#
# 历史窗口收益率、波动率和夏普比率由共用模块计算。此处调用时传入本面板的实体键，使位移操作取到的是“该品种在该合约序位的上一交易日”，绝不会取成“文件中的上一行”。共用实现保证 `sharpe_126d` 在各个案例中含义一致：用平均对数收益率除以这些对数收益率自身的标准差，再做年化，而非用一个窗口的收益率除以另一个窗口的波动率。
#
# 在本笔记本中单独计算的是期货特有的特征。跳过最近一个月的动量从 $t-252$ 算至 $t-21$，使用两个端点的价格相除，而非将收益率相减，因为收益率按复利累积。除了基于相邻收盘价的波动率估计量，这里还保留 Yang-Zhang 估计量，因为期货合约的隔夜跳空是真实的价格变动，仅凭相邻收盘价无法辨认。方差比表明近期价格走势呈现趋势还是均值回归，描述的是市场状态，而非风险水平。
#
# 两项不同窗口的波动率比值上限均为十。行情平静时，分母窗口的波动率可能接近零。设置上限即可限制由此产生的比值，无须丢弃该行。


# %%
def price_features(bars: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 根据单份合约自身的历史价格计算的所有特征。
    """Everything computed from one contract's own price history."""
    vol = WINDOWS["volatility"]
    horizons = WINDOWS["momentum"]
    vr = WINDOWS["variance_ratio"]
    df = momentum_volatility_block(
        bars,
        entity=ENTITY,
        price="adj_close",
        return_windows=horizons,
        volatility_windows=vol,
        periods_per_year=PERIODS_PER_YEAR,
    )
    held = pl.col("adj_close").shift(WINDOWS["skip_recent"]).over(ENTITY)
    start = pl.col("adj_close").shift(WINDOWS["skip_start"]).over(ENTITY)
    return df.with_columns(
        trailing_return("adj_close", WINDOWS["short_return"], ENTITY).alias("ret_5d"),
        (held / start.clip(lower_bound=EPS) - 1).alias("skip_month_mom"),
        (pl.col(f"vol_{vol[0]}d") / pl.col(f"vol_{vol[1]}d").clip(lower_bound=EPS))
        .clip(upper_bound=10.0)
        .alias("vol_ratio_short"),
        (pl.col(f"vol_{vol[1]}d") / pl.col(f"vol_{vol[2]}d").clip(lower_bound=EPS))
        .clip(upper_bound=10.0)
        .alias("vol_ratio_medium"),
        yang_zhang_volatility(
            "adj_open",
            "adj_high",
            "adj_low",
            "adj_close",
            period=WINDOWS["yang_zhang"],
            annualize=True,
        )
        .over(ENTITY)
        .alias(f"vol_yz_{WINDOWS['yang_zhang']}d"),
        variance_ratio("adj_close", periods=[vr["horizon"]], window=vr["window"])[
            f"vr_{vr['horizon']}"
        ]
        .over(ENTITY)
        .alias(f"vr_{vr['window']}d"),
        *[
            pl.col(f"ret_{h}d").sign().cast(pl.Int32).alias(f"ts_mom_{h}d")
            for h in WINDOWS["trend_sign"]
        ],
    ).with_columns(
        (pl.col(f"ret_{a}d") - pl.col(f"ret_{b}d")).alias(f"mom_accel_{name}")
        for name, a, b in zip(("short", "medium", "long"), horizons[:-1], horizons[1:], strict=True)
    )


# %% [markdown]
# <a id="c3-trend-and-range"></a>
#
# ### C.3 趋势与区间
#
# 这些特征描述合约价格相对于自身移动平均线和 52 周极值的位置。`rsi_14` 来自 `ml4t.engineer.features.momentum`，它对价格应用 Wilder 递归平滑法。若对同样的涨跌幅使用简单移动平均，得到的便是同名却不同的振荡指标。跨章节沿用一个列名，也就意味着沿用它所代表的计算定义。
#
# 窗口尚未填满时，库函数返回 NaN，而 polars 将 NaN 视为一个值，因此对这样的列排名会把所有预热期行都排在横截面顶端。这里将 NaN 转为空值，使 D.2 的审计和 C.5 的百分位计算都能按矩阵其余部分的方式识别缺失值。


# %%
LIBRARY_NAN = ["rsi_14", "vol_yz_21d", "vr_63d"]


def trend_and_range(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 价格相对于自身移动平均线和极值的位置，以及一个有界振荡指标。
    """Price against its own moving averages, its extremes, and a bounded oscillator."""
    close = pl.col("adj_close")
    return df.with_columns(
        *[
            (close / close.rolling_mean(p).over(ENTITY)).alias(f"ma_ratio_{p}")
            for p in WINDOWS["moving_average"]
        ],
        (close / close.rolling_max(WINDOWS["high"]).over(ENTITY)).alias("dist_from_52w_high"),
        (close / close.rolling_min(WINDOWS["low"]).over(ENTITY)).alias("dist_from_6m_low"),
        rsi("adj_close", period=WINDOWS["rsi"]).over(ENTITY).alias(f"rsi_{WINDOWS['rsi']}"),
    ).with_columns(pl.col(LIBRARY_NAN).fill_nan(None))


# %% [markdown]
# <a id="c4-calendar-and-season"></a>
#
# ### C.4 日历与季节性
#
# 月份编码为圆上的点，而非整数，因此十二月与一月相邻，不会相距十一个单位。季节性标志和板块映射均取自配置中的品种分组，品种池也在此定义。换月周标志标记每月最后一个日历周，此时 CME 按月换月的合约正在移仓，近月合约的交易逐渐减少。


# %%
def calendar_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 每个交易日在一年中以及在换月周期中所处的位置。
    """Where in the year, and in the roll cycle, each session sits."""
    angle = 2 * np.pi * pl.col("timestamp").dt.month().cast(pl.Float64) / 12
    sector = pl.col("product").replace_strict(SECTOR, default="unknown")
    return df.with_columns(
        angle.sin().alias("month_sin"),
        angle.cos().alias("month_cos"),
        (pl.col("timestamp").dt.ordinal_day().cast(pl.Float64) / 365.25).alias("day_of_year_norm"),
        pl.col("timestamp").dt.quarter().cast(pl.Float64).alias("quarter"),
        sector.is_in(SEASONAL).cast(pl.Float64).alias("is_seasonal_sector"),
        (pl.col("timestamp").dt.day() >= LEVEL["roll_proximity_day"])
        .cast(pl.Float64)
        .alias("roll_proximity"),
    )


# %% [markdown]
# <a id="c5-cross-sectional-position-and-composites"></a>
#
# ### C.5 横截面排名与综合指标
#
# 多空策略只能依据相对排名交易，因此上述特征中有十一项除保留数值外，还保留在同一决策日期、同一合约序位内的百分位。计算时用名次除以品种数加一，使排名最高的品种也不会落在边界上。这样得到的是落在 $(0, 100)$ 内的百分位，而非名次与最大名次之比。
#
# 持有收益还要在各自板块内排名：黄金与天然气的持有收益之差，大于两者各自与所属板块中位数的差距，因此不分板块的排名主要取决于品种属于哪个板块。
#
# 综合指标对已处在同一尺度上的百分位取平均。`carry_mom_composite` 体现了策略假设：当曲线与趋势方向一致时，品种就具有吸引力。`ls_signal` 将该得分分档，得分为空时也取空值，而非零。中性信号与缺少信号是两种情况，若一律赋零，模型便无法区分。
#
# 另外两项评分从不同角度解读该综合指标。`risk_adj_score` 用综合得分除以波动率百分位，因此排名相同时，以较低波动达到该排名的品种得分较高。分母加十限制了得分的放大幅度：当天最平稳品种的波动率百分位接近零，仅用该百分位作除数，会让一个低波动品种主导整个排序。
#
# `carry_mom_interaction` 将持有收益的 z 分数与动量百分位相乘。百分位始终为正，因此乘积保留 z 分数的符号，只改变其大小：当品种的动量排名也较高时，异常的持有收益读数权重更大，排名较低时权重更小。这里用一个信号缩放另一个信号；判断两个信号是否同向，则是上面 `carry_mom_composite` 的作用。


# %%
def cross_sectional(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在同一决策日期和同一合约序位内计算的百分位。
    """Percentiles within the decision date and the contract position."""
    ranked = df.with_columns(
        cross_sectional_percentile(source, WITHIN_DATE).alias(name)
        for source, name in RANKED.items()
    )
    sector = pl.col("product").replace_strict(SECTOR, default="unknown").alias("_sector")
    return (
        ranked.with_columns(sector)
        .with_columns(
            cross_sectional_percentile("carry_pct", [*WITHIN_DATE, "_sector"]).alias(
                "carry_rank_sector"
            )
        )
        .drop("_sector")
    )


# %%
def composite_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 由百分位构建、与百分位采用同一尺度的得分。
    """Scores built from the percentiles, on the same scale as them."""
    df = df.with_columns(
        (pl.sum_horizontal(cols, ignore_nulls=False) / len(cols)).alias(name)
        for name, cols in FEATURES["composites"].items()
    )
    score = pl.col("carry_mom_composite")
    return df.with_columns(
        ((pl.col("carry_rank") + pl.col("momentum_composite")) / 2).alias("carry_mom_composite")
    ).with_columns(
        (score / (pl.col("vol_rank") + 10)).alias("risk_adj_score"),
        (pl.col("carry_zscore_63d") * pl.col("momentum_composite")).alias("carry_mom_interaction"),
        pl.when(score.is_null())
        .then(None)
        .when(score > LEVEL["signal_long"])
        .then(1)
        .when(score < LEVEL["signal_short"])
        .then(-1)
        .otherwise(0)
        .cast(pl.Int32)
        .alias("ls_signal"),
    )


# %% [markdown]
# 以上五个小节的计算合成一个函数，使 D.3 可以在较短的面板上重新执行整个构建过程并比较结果。在进行任何排名之前，先将持有收益关联到全部三个合约序位，因为百分位取决于计算它的横截面，而哪些品种进入该横截面由连接操作决定。


# %%
def build_features(bars: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 按依赖顺序构建持有收益、价格、日历、百分位和综合指标特征族。
    """Carry, price, calendar, percentile and composite families, in dependency order."""
    return (
        bars.pipe(price_features)
        .pipe(trend_and_range)
        .pipe(calendar_features)
        .join(term_structure(bars), on=["product", "timestamp"], how="left")
        .pipe(cross_sectional)
        .pipe(composite_features)
    )


built = build_features(bars)
EXCLUDED = {*bars.columns, "log_return"}
feature_cols = sorted(c for c in built.columns if c not in EXCLUDED)
# 显示文字：`{len(built):,}` 行，包含 `{len(feature_cols)}` 个特征
print(f"{len(built):,} rows carrying {len(feature_cols)} features")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时序约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各种构建方法读取哪些数据
#
# 上文共有四类操作。**滚动**窗口用于计算各项收益率、波动率、移动平均值、极值、振荡指标和持有收益 z 分数。窗口截至当前行，在同一品种和合约序位内向前回看固定数量的交易日。**位移**操作只读取同一序列中指定的一行历史数据。**同期**关系用于计算持有收益和曲率，只读取同一品种在同一天有报价的两个或三个期限，不涉及其他日期。十二个百分位属于**横截面**统计量，用 `.over(["timestamp", "position"])` 计算，因此只读取当天在该序位有报价的全部品种，不读取更早或更晚的数据。
#
# 这四类操作均无须拟合：这里没有任何边界、缩放器或编码器先估计一次参数，再将其应用于所有行。D.2 检查窗口，D.3 同时检查全部四类操作。
#
# <a id="d2-warmup"></a>
#
# ### D.2 预热期
#
# 回溯窗口必须积累足够的交易日才能产生数值。审计会实际核验这一长度：如果某列在窗口尚不可能填满时就已有数值，说明计算使用了并不存在的交易日，审计遇到这种情况就会报错。
#
# 面板键决定了两项审计必须在不同的范围内计数。收益率是单份合约的统计量，按该合约自身的交易日计数。持有收益是品种曲线的统计量，只计入该品种曲线有报价的日期。如果某个品种的第二份合约晚于近月合约开始交易，那么在此之前便没有持有收益。若从近月合约的首个交易日开始计算持有收益 z 分数的预热期，就可能在尚无价差可供平滑时，便报告预热已经完成。

# %%
warmup_audit(
    built,
    {
        "ret_252d": 252,
        "skip_month_mom": 252,
        "sharpe_252d": 252,
        "dist_from_52w_high": 252,
        "ma_ratio_200": 200,
        "vol_126d": 126,
        "vr_63d": 63,
        "vol_yz_21d": 21,
        "rsi_14": 14,
    },
    entity=ENTITY,
)

# %%
warmup_audit(
    term_structure(bars),
    {"carry_zscore_126d": 146, "carry_zscore_63d": 83, "carry_momentum_21d": 42, "carry_21d": 21},
    entity="product",
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 剔除留出集不改变计算结果
#
# 回溯统计量、同期统计量和同一日期内的统计量有一个值得直接验证的共同性质：将面板截在留出集开始之前再重新计算，两个面板共有的行应当得到相同的值。在整列上拟合的参数没有这一性质，因为截短该列会改变参数，进而改变应用该参数的每一行结果。比较两次构建的结果即可一次检验所有输出列，无须事先有人标出哪些变换涉及拟合。一侧有值而另一侧为空也算作差异。

# %%
seal = assert_values_agree(
    built.filter(pl.col("timestamp") < HOLDOUT_START),
    build_features(bars.filter(pl.col("timestamp") < HOLDOUT_START)),
    columns=feature_cols,
    keys=PANEL_KEY,
)
seal.filter(pl.col("column").is_in(["carry_zscore_126d", "mom_rank_252d", "carry_rank_sector"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖率
#
# 面板键为 `product` + `position` + `timestamp`。加载器提供的数据均不作为特征，包括两组 OHLC 价格、成交量、换月调整乘数和交易日元数据。原因是，如果把同期结算价与同一序列导出的标签一起交给模型，就等于让模型读取自己的答案。`log_return` 也一并排除，因为它是波动率特征族进行标准化的中间量，本身并非特征。
#
# 这里统一执行一次空值处理：当窗口最短的两项特征，即一个月收益率和一个月波动率，都已完成预热时，才保留该行。窗口较长的特征族在此之后逐渐有值，如 F1 所示。
#
# 这里还单独取出近月合约切片。每个品种在每个日期只有一个持有收益值，因此展示持有收益横截面的图使用该切片，而非整个矩阵。原因如 A 节所述：跨合约序位排名会排入九十份合约，而每次决策针对的只有三十份。

# %%
features = (
    built.select([*PANEL_KEY, *feature_cols])
    .drop_nulls(subset=["ret_21d", "vol_21d"])
    .sort(PANEL_KEY)
)
assert features.select(PANEL_KEY).is_duplicated().sum() == 0, "duplicate panel key"
front = features.filter(pl.col("position") == 0)
assignment = assign_families(feature_cols, FAMILIES)
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %% [markdown] tags=["results"]
# 矩阵包含 **62 个特征**、**310,866 行**，涵盖 **30 个品种**的三个合约序位，日期从 **2011-02-01** 至 **2025-12-31**。空值处理规则剔除了 **1,912 行**。越过 **2011-12-21** 的预热期边界后，各月份、各特征族中的最低覆盖率为 **0.910**，出现在期限结构特征族。持有收益需要第二份已挂牌合约，曲率还需要第三份，因此当某个品种只有近月及下一到期合约有报价时，面板就无法给出曲率。

# %% [markdown]
# 下图的预热期边界由登记表中最长的回看期确定：从面板的首个交易日起向后数，到该日期，每个已声明的窗口都已经历了所需的交易日数。这一边界说明的是窗口长度，并不保证覆盖率。如果某个品种的第二份或第三份合约晚于近月合约挂牌，那么即使过了这条边界，它仍可能没有持有收益或曲率。这就是下图中覆盖率最低的特征族未达到一的原因。

# %%
sessions = bars["timestamp"].unique().sort()
WARMUP_END = sessions[max(f.lookback for f in FAMILIES)]
coverage = family_coverage(features, assignment, every="1mo")
floor = coverage.filter(pl.col("timestamp") >= WARMUP_END)
thinnest = min(((floor[c].min(), c) for c in set(assignment.values())), key=lambda t: t[0])
# 显示文字：`{len(feature_cols)}` 个特征，`{len(features):,}` 行，`{features['product'].n_unique()}` 个品种
print(
    f"{len(feature_cols)} features, {len(features):,} rows, {features['product'].n_unique()} products"
)
# 显示文字：`{features['timestamp'].min()}` 至 `{features['timestamp'].max()}`，预热期结束于 `{WARMUP_END}`
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}, warmup ends {WARMUP_END}")
# 显示文字：按空值处理规则剔除了 `{len(built) - len(features):,}` 行
print(f"{len(built) - len(features):,} rows dropped by the null policy")
# 显示文字：预热期后各特征族的最低月度覆盖率为 `{thinnest[0]:.3f}`，对应特征族为 `{thinnest[1]}`
print(f"thinnest family-month past warmup {thinnest[0]:.3f}, which is {thinnest[1]}")

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 覆盖率随时间的变化
#
# 在预热期边界之前，综合指标因其构建方式而为空：只有先得到一年期收益率，才可能根据其百分位计算得分。纵轴完整覆盖从零到一的范围，图中标出的边界表示已声明的最长窗口积累够了所需的交易日数。边界之后仍有缺失，原因在于面板本身：某个期限的合约当天若未挂牌，就没有相应的价差可供测量。因此，期限结构是唯一一个覆盖率始终明显低于一的特征族。

# %%
plot_coverage_through_time(
    coverage,
    warmup_boundary=WARMUP_END,
    title="Long-window families fill in over the first year",
    subtitle="Monthly non-null share per feature family",
    alt=(
        "Line chart of non-null share by feature family by month, on a y-axis running from "
        "zero to one. The composite and cross-sectional families sit at zero until the end of "
        "2011 and then jump to near one at the marked warmup boundary. Every other family "
        "rises through 2011 and all of them then sit between about 0.9 and one for the rest of "
        "the sample. Term structure is the lowest and the only visibly ragged one, running "
        "around 0.94; the calendar family sits flat at one and the rest are close to it."
    ),
)

# %% [markdown]
# <a id="f4-the-timing-contract"></a>
#
# ### F4. 时序约定

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="settlement sessions",
    title="Every family reads prices that have already settled",
    subtitle="Register lookback per family; a gap at the right edge is a lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision "
        "line by that family's lookback: 252 sessions for momentum, risk-adjusted momentum, "
        "trend and range, the cross-sectional percentiles and the composites, 146 for term "
        "structure, 126 for volatility and one for the calendar family. Every bar reaches the "
        "decision line, so none of them is drawn with a gap at its right-hand end."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征呈现出什么形态
#
# 这个矩阵能否使用，取决于四点：每个特征采用什么尺度，横截面上各品种的差异是否足以排序，有多少特征只是名称不同却给出同一种排序，以及特征值能保持多久。`05_evaluation` 会逐折检验矩阵中是否有特征具备预测能力。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布
#
# 图中从读者判断持有收益时会用到的几个角度展示这一特征族：原始价差、平滑后的水平、该水平的变化、相对自身历史的偏离程度，以及两种排名。同一个量按数值水平和按百分位展示时，分布形态截然不同，这正是同时保留两种形式的意义。
#
# 百分位分布呈梳齿状，并不平滑，这种形态本身就值得解读。对三十个品种排名，百分位只能取三十个值，所以横截面较小时，直方图看起来像一排梳齿。板块内排名只涉及三到六个品种，因此图上只有寥寥几个齿峰，中间全是空白。

# %%
plot_feature_distributions(
    features,
    [
        "carry_pct",
        "carry_21d",
        "carry_momentum_21d",
        "carry_zscore_63d",
        "carry_rank",
        "carry_rank_sector",
    ],
    title="The same carry is a spike in level and a spread in percentile",
    subtitle="Carry family across all product-sessions, display tails clipped",
    alt=(
        "Six histograms in two rows. The three level features - the raw carry spread, its "
        "smoothed version and its one-month change - are all sharply peaked at zero with long "
        "thin tails to either side. The 63-session z-score below them is a broad bell with two "
        "shallow humps, spanning about minus three to three. The two percentiles spread across "
        "their whole range instead, both of them combed into discrete teeth: the unconditional "
        "ranking has teeth across the full zero-to-one-hundred axis with the tallest at either "
        "end, and the within-sector one is reduced to about a dozen tall spikes because a sector holds "
        "only three to six products to rank within."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 横截面离散程度随时间的变化
#
# 横截面策略需要品种之间存在差异。如果某天分位数区间收窄到零，无论平均持有收益处于什么水平，都无从排序。这里使用 E 节截取的近月合约切片。

# %%
plot_cross_sectional_dispersion(
    front,
    "carry_pct",
    every="1mo",
    title="The cross-section of carry never collapses to one view",
    subtitle="Interdecile band of front-month carry, by month",
    alt=(
        "Shaded band of the 10th to 90th percentile of front-month carry by month, with the "
        "median drawn through it. The median stays close to zero throughout. The band spans "
        "roughly minus 0.1 to plus 0.05 in calm periods and never narrows to nothing; it "
        "reaches below minus 0.7 in 2020 and above plus 0.5 in 2022."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 先对特征值排名，再计算相关性，得到的是 Spearman 秩相关系数 $\rho_s$。它衡量的是两列是否给出相同的*排序*，而非数值是否相同。因此，以 $1 - |\rho_s|$ 为距离进行聚类，会将品种排序相似的列归在一起，无论相关性为正还是为负。切分阈值只用于筛查，不能作为证明。在阈值以下形成的簇中，可以查找这样的列：线性模型估计其中一列的系数时，会受到其他列的影响，无法独立估计。平均连接法按平均距离合并簇，因此同一簇中也可能有两列单独计算时的相关程度低于阈值。
#
# 这里只描述冗余结构，矩阵中所有特征都予以保留。`05_evaluation` 单独检验每一列与标签的关系，并另外列出相关程度超过同一阈值的列对。两份清单都会在那里输出，对照阅读，就能判断通过筛查的多列究竟代表多项发现，还是同一项发现的不同名称。

# %%
CUT = 0.7
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=CUT,
    title="One horizon is one ordering under several names",
    subtitle=r"Average linkage on $1 - |\rho_s|$, cut drawn at $|\rho_s| = 0.7$",
    alt=(
        "Dendrogram of every feature in the matrix. The clusters below the cut are horizon "
        "blocks that mix levels with their percentiles: the three-month return, its Sharpe, its "
        "sign and both of their percentiles join at very small distances, and the same happens "
        "at the six-month horizon, at the one-year horizon, and again for the carry level with "
        "its rank, its regime indicator and the long-short signal. The volatility windows form "
        "one cluster with the volatility percentile. The calendar features and the variance "
        "ratio attach only near the root, sharing an ordering with nothing else."
    ),
)

# %% [markdown] tags=["results"]
# 在 $|\rho_s| = 0.7$ 处切分冗余聚类树，**62** 列可分为 **23 个簇**，因此矩阵中重复了其他列已有排序的列远超半数。

# %%
# 显示文字：在阈值 `{CUT}` 处切分，`{len(feature_cols)}` 个特征形成 `{len(set(clusters.values()))}` 个簇
print(f"{len(set(clusters.values()))} clusters over {len(feature_cols)} features at cut {CUT}")

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排名稳定性
#
# 左图展示特征本身的自相关，而非收益率的自相关。滞后期最长为四个决策周期，对这项在周五收盘时调仓的策略来说就是四周。如果特征值的持续性在下次调仓前就已消退，那么无论它在计算当天的预测能力有多强，都无法支持这一调仓频率。对于每个给定的滞后期，先为每个品种选取间隔恰好等于该滞后期的日期对，估计自相关，再取各品种的中位数，并按品种进行自助抽样来估计区间。如果把所有品种和日期的数据合并起来计算相关性，只要各品种的特征水平不同，得到的相关性就会偏高，无论单个品种的特征值是否具有持续性。
#
# 右图考察的是排序的持续性，将一次调仓时的横截面排名与下次调仓时的排名作比较。两幅图都使用近月合约切片，原因见 E 节。

# %% [markdown]
# 调仓日期由回测使用的同一个解析函数确定，依据是本案例设定的调仓频率和面板实际包含的交易日，因此下图反映的是策略实际采取行动的日期。
#
# 解析函数按调仓频率确定实际日期，并非简单地向前数若干天。具体来看，`weekly_friday_close` 对应每周的最后一个交易日：几乎每周都是周五，如果周五交易所休市则为周四，样本末尾不足一周时则取样本截至的最后一个交易日。这就是下方按星期几分别输出调仓次数的原因。

# %%
CADENCE = setup["decision"]["cadence"]
DECISION_DATES = resolve_rebalance_timestamps(
    features["timestamp"], CADENCE, calendar=setup["evaluation"]["calendar"]
).to_list()
by_weekday = (
    pl.Series(DECISION_DATES).dt.to_string("%A").value_counts().sort("count", descending=True)
)
# 显示文字：按 `{CADENCE}` 调仓 `{len(DECISION_DATES):,}` 次，从 `{DECISION_DATES[0]}` 至 `{DECISION_DATES[-1]}`
print(f"{len(DECISION_DATES):,} {CADENCE} rebalances, {DECISION_DATES[0]} to {DECISION_DATES[-1]}")
print(", ".join(f"{r['']} {r['count']}" for r in by_weekday.iter_rows(named=True)))

plot_persistence(
    front,
    ["carry_pct", "carry_zscore_63d", "ret_63d", "vol_21d", "rsi_14"],
    entity="product",
    max_lag=4 * DECISION_CYCLE,
    decision_dates=DECISION_DATES,
    title="Feature autocorrelation and rank stability across rebalances",
    subtitle=f"Front month; median over products to {4 * DECISION_CYCLE} sessions",
    alt=(
        "Two panels. On the left, autocorrelation against lag: all five start between 0.9 and "
        "one and decay over twenty sessions. The raw carry, the three-month return and the "
        "one-month volatility fall slowest, to between roughly 0.55 and 0.65; the carry z-score "
        "falls to about 0.35, and the oscillator falls fastest, to about 0.2. The bootstrap "
        "ribbon is widest around the carry z-score and narrow elsewhere. On the right, the "
        "cross-sectional rank correlation between consecutive weekly rebalances puts the "
        "one-month volatility highest at nearly one, the raw carry, the carry z-score and the "
        "three-month return close behind at about 0.88, and the oscillator lowest at about 0.68."
    ),
)

# %% [markdown]
# <a id="f7-two-signals-through-time"></a>
#
# ### F7. 两种信号随时间的变化
#
# 下图并列展示两个特征族，只在调仓日采样，因为策略无法依据它从不读取的值采取行动。选用原油和标普 500 E-mini 期货，是因为两者的展期周期分处两端：前者按月展期，后者按季展期。再选一对品种，只会在相同的形态上叠加更多曲线。
#
# 持有收益的 z 分数衡量一个品种相对自身近期历史的偏离程度，因此取值有界，并趋于回归零值。综合动量衡量该品种相对于其他 29 个品种的排名，因此可能在取值区间的一端停留数年。振荡信号与呈现趋势的信号需要不同的持有期，这正是矩阵同时保留两者的原因。

# %%
KEY_PRODUCTS = {"CL": COLORS["blue"], "ES": COLORS["amber"]}
decisions = front.filter(pl.col("timestamp").is_in(DECISION_DATES)).sort("timestamp")
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Carry z-score against 63 sessions", "Momentum composite percentile"],
    vertical_spacing=0.1,
)
for product, color in KEY_PRODUCTS.items():
    series = decisions.filter(pl.col("product") == product)
    for row, column in ((1, "carry_zscore_63d"), (2, "momentum_composite")):
        fig.add_trace(
            go.Scatter(
                x=series["timestamp"].to_list(),
                y=series[column].to_list(),
                name=product,
                line=dict(width=1, color=color),
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)
fig.add_hline(y=50, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
# 显示文字：持有收益的 z 分数来回振荡，动量百分位则呈现趋势
fig.update_layout(
    height=600, title_text="The carry z-score oscillates where the momentum percentile trends"
)
style_subplot_titles(fig)
# 显示文字：上下两幅时间序列图展示了 2011 至 2025 年的原油和标普 500 E-mini 期货。上图绘制以 63 个交易日为基准的持有收益 z 分数：两条序列都频繁穿越零线，短促的尖峰可达正负 4 左右，但都未持续偏离零线。下图以 0 至 100 为刻度绘制综合动量百分位，在 50 处以虚线作参照。两条序列都沿着长而平缓的弧线变化，一次可在区间顶部或底部附近停留数月。两幅图要展示的正是这种差异。
show_plotly_with_alt(
    fig,
    "Two stacked time-series panels for crude oil and the E-mini S&P 500 from 2011 to 2025. The "
    "upper panel plots the carry z-score against 63 sessions: both series cross zero constantly, "
    "in rapid spikes reaching roughly plus or minus 4, with no sustained excursion. The lower "
    "panel plots the momentum composite percentile on a 0 to 100 scale against a dashed rule at "
    "50: both series move in long slow arcs that hold near the top or the bottom of the range "
    "for months at a time. The contrast between the two panels is the point.",
)

# %% [markdown]
# <a id="f8-the-curve-on-one-date"></a>
#
# ### F8. 单日的期限结构
#
# 下图展示一次决策时整个品种池的持有收益分布，这正是策略实际排序的对象。所选日期是满足以下条件的最近一个**调仓日**：全部 30 个品种用于计算持有收益的两份合约均有报价。因此，图中展示的是实际决策所依据的完整横截面，而非任意选取的交易日或不完整的品种池。
#
# 颜色依据配置中设定的市场状态判定区间确定。只有当持有收益超过正阈值时，才将品种归为现货溢价；只有低于对应的负阈值时，才归为期货溢价。两者之间一律视为平坦，这样，两份合约的报价仅相差一个最小变动价位时，就不会被归入上述两类。下方随快照一同输出判定区间，尺度与纵轴一致。一次排名必须涵盖的差异有多大，从纵轴的跨度就能看出。

# %%
REGIME = {1: "backwardation", 0: "flat", -1: "contango"}
quoted = (
    front.filter(pl.col("timestamp").is_in(DECISION_DATES))
    .group_by("timestamp")
    .agg(pl.col("carry_pct").is_not_null().sum().alias("n"))
)
snapshot_date = quoted.filter(pl.col("n") == front["product"].n_unique())["timestamp"].max()
snapshot = front.filter(pl.col("timestamp") == snapshot_date).with_columns(
    pl.col("carry_regime_num").replace_strict(REGIME).alias("Regime")
)
counts = snapshot["Regime"].value_counts().sort("count", descending=True)
# 显示文字：`{snapshot_date:%A %Y-%m-%d}`，按持有收益衡量的市场状态判定区间为 +/-`{LEVEL['carry_regime_band']}`
print(
    f"{snapshot_date:%A %Y-%m-%d}, regime band +/-{LEVEL['carry_regime_band']} on the carry scale"
)
print(", ".join(f"{r['Regime']} {r['count']}" for r in counts.iter_rows(named=True)))

# 显示文字：大多数期限结构接近平坦，两个极端各有一个品种
fig = px.bar(
    snapshot.sort("carry_pct").to_pandas(),
    x="product",
    y="carry_pct",
    color="Regime",
    color_discrete_map={
        "backwardation": COLORS["positive"],
        "flat": COLORS["neutral"],
        "contango": COLORS["negative"],
    },
    title="Most curves sit close to flat, with one product at each extreme",
    labels={"carry_pct": "Carry", "product": "Product"},
)
fig.update_layout(height=400)
# 显示文字：柱状图展示某一天的持有收益，每个品种一根柱，从最负值到最正值排列，并按市场状态着色。最右侧的天然气现货溢价最深，柱高约为相邻一根的九倍；最左侧的瘦肉猪期货溢价最深，柱长约为相邻一根的两倍。两端之间的柱逐渐缩短至几乎为零，表明品种池中大多数品种的期限结构接近平坦，整体跨度主要来自这两个极端品种。
show_plotly_with_alt(
    fig,
    "Bar chart of carry on one date, one bar per product, sorted from most negative to most "
    "positive and coloured by regime. Natural gas sits furthest into backwardation at the right, "
    "about nine times the next bar, and lean hogs furthest into contango at the left, about "
    "twice the next. Between them the bars shrink to almost nothing, so most of the universe is "
    "close to flat and the two extremes carry the spread.",
)

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 输出
#
# 写入 Parquet 文件时，同时写入一个配套文件，记录特征值的摘要、行数、键列，以及构建该文件所用输入数据的摘要。本阶段不读取案例研究的任何上游产物，因此配套文件只记录所加载的结算价面板，且仅限于实际使用的列和时间窗口。据此就能回答“这些值来自哪个版本的市场数据”。摘要按数据内容而非文件字节计算，因此行序和 Parquet 元数据不会影响摘要，而任何一个特征值的变化都会改变摘要。注册表自身的哈希不具备这一性质：注册表记录特征集的*名称*，不记录特征集的*数值*。
#
# [`05_evaluation`](05_evaluation.ipynb) 直接打开该文件，逐折筛查这些列，检验其中是否有列能预测标签。从 [`06_linear`](06_linear.ipynb) 开始，各建模笔记本通过 `load_modeling_dataset` 读取文件。该函数将其与标签 Parquet 文件及基于模型的特征合并，把同一个训练矩阵交给各个估计器，使它们都在相同的行上拟合。
# [`12_model_analysis`](12_model_analysis.ipynb) 也会在一种情况下直接打开该文件：如果梯度提升运行没有保存可供读取特征重要性的提升模型，就改按各列与线性模型预测值的相关性排序。

# %%
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=PANEL_KEY,
    written_by="case_studies/cme_futures/03_financial_features.py",
    inputs={"load_cme_futures": value_digest(bars.select([*PANEL_KEY, *PRICES, "volume"]))},
)
# 显示文字：已写入 `{display_path(FEATURES_DIR / 'financial.parquet')}`，摘要为 `{record['digest']}`
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}, digest {record['digest']}")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含哪些值，应覆盖哪些键
#
# 对于本阶段刚写入的文件，需要回答两个问题。第一个是每列的取值情况：有多少空值，恰好为零的值占多大比例，极端值离主体分布有多远，是否有列取值恒定。某项指标越过阈值时，需要用一句话说明原因，仅凭越过阈值还不能下结论。
#
# 第二个问题仅靠统计空值无法回答。**衡量覆盖率的基准是标签声明的键，而非矩阵中恰好已有的行。** 标签描述的是近月合约，因此用于比对的是 `front`，而非整个矩阵。远月合约是构建曲线特征的输入，本身没有标签。如果将它们纳入比较，就会把一个正确矩阵中三分之二的行误报为多余行。
#
# 相对于这一基准存在缺口，本身并不代表缺陷，因此矩阵先声明哪些位置允许缺失。空值处理规则按 `(product, position)` 分组，以该合约自身的结算记录计数，待 21 个交易日的收益率和波动率窗口都填满后才保留该行。验收时需要核实的是剩余缺口：哪些键位于合约自身的时间跨度之内，却无法用任何窗口解释其缺失。

# %%
LEADING_BUDGET = WINDOWS["volatility"][0]
# 显示文字：起始允许缺失 `{LEADING_BUDGET}` 个结算日 = ret_21d 和 vol_21d 的空值处理规则
print(f"leading budget {LEADING_BUDGET} settlements = the ret_21d and vol_21d null policy")

report = quality_report(
    front,
    name="financial features (front contract)",
    key_columns=PANEL_KEY,
    expected=label_universe(CASE_DIR, keys=PANEL_KEY),
    keys=PANEL_KEY,
    entity=["product", "position"],
    session="timestamp",
    expected_missing={
        "leading": (LEADING_BUDGET, "the 21-settlement return and volatility warming up")
    },
)
render_quality_report(report)

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收结论
#
# **矩阵覆盖标签所声明键的 99.44%，全部缺口均符合空值处理规则预期的时间范围。** 缺失的 630 个键全部位于相应合约的首行特征之前，30 个品种各自都恰好少了 21 个结算日，没有任何品种缺失更多。这段时间正是 `ret_21d` 和 `vol_21d` 填满窗口所需的时间，上述空值处理规则也规定此后才保留相应行。合约自身的时间跨度内及其之后均无缺失键：**剩余缺口为零。**
#
# **165 个键有特征行但没有标签。** 这是与上述情况相对应的另一面：在每个品种历史末尾的若干结算日，远期收益率因缺少未来价格而无法计算，回溯特征却都有明确定义。没有标签的特征行不会参与连接，因此可以保留。核对这些行的数量是否与标签在样本末尾缺失的数量一致，是检查两个阶段对样本终点的界定是否一致的最简便方法。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **编写特征前，先明确其时序约定。** 特征登记表在配置中固定每个特征族的回溯窗口和滞后期。预热期断言、时序图以及读者可以自行运行的复核程序都直接读取这些数值，无需从代码中重新推导。
# - **按问题选择价格序列。** 计算两个期限的价差需要使用结算价，计算收益率则需要使用经展期调整的价格。两者使用同一序列，会把展期历史当作曲线形状来衡量。
# - **在决策所依据的范围内排名。** 对于期限结构，需要同时限定日期*和*合约顺位。跨合约顺位计算百分位，会把两种不同的交易工具放在一起比较。
# - **通过重建来检验留出集是否隔离，不能只靠检查代码。** 剔除较晚日期后重建面板，再比较数值，就能发现任何在整个样本上拟合的变换，包括原本无人想到要标记的变换。
# - **先了解矩阵，再用它建模。** 分布、离散程度、冗余和衰减分别限制了特征的用途。没有横截面差异的特征无法用于排序，而排序在一个调仓周期内就已衰减的特征，也无法用于按该频率交易。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 计算持有收益时，期限间隔按挂牌代码中的合约月份取整月数，不按两份合约最后交易日之间的实际天数计算。因此，即使两份合约的到期日在各自月份中的日期不同，也会被视为恰好相隔一个、两个或三个月。
# - 展期周标志按日历近似确定，不能反映合约自身的到期日。按季展期的品种并非每月都展期，但该标志会为这些品种标记每个月的最后一周。
# - 计算曲率需要第三个期限，因此面板中只有两个期限时，曲率为空值。
# - 这里的每项特征都按预先写好的规则计算。`04_model_based_features` 加入的特征本身是模型输出，其计算规则由数据估计得出。
