# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     kernelspec:
#       display_name: Python 3 (ipykernel)
#       language: python
#       name: python3
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
# ---

# %% [markdown]
# <a id="sp-500-equity--option-analytics-feature-engineering"></a>
#
# # 标普 500 股票与期权分析：特征工程
#
# 本书的大多数特征矩阵都取自单一市场的历史数据，这里的矩阵则取自两个市场。每个交易日，同一只股票的上市期权都有多个行权价和到期日的报价。每份期权的**隐含波动率**，就是能使其理论价格与成交价相符的波动率。把不同行权价和到期日的隐含波动率汇总起来，就得到了这只股票的**隐含波动率曲面**：它反映期权市场今天如何为未来几周的预期股价波动幅度定价。股价则反映股票市场愿意为同一只股票支付的价格。这里要检验的观点是，可以根据两个市场的定价分歧对股票进行相对排序。
#
# 这两类数据可获取的时点不同，因此，确定各自*何时*可用，与确定用它们计算什么同样重要。本笔记本构建各个特征族，按族统一声明数据可用的延迟，验证剔除较晚日期的数据后，此前的每个值都保持不变，最后写出供阶段 04 和阶段 05 读取的矩阵。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 公用事业股的隐含波动率报价为百分之二十，半导体股为百分之五十，两者不能直接比较。以各只股票自身的近期历史为基准，将隐含波动率转换为可跨股票比较的 z 分数和百分位排名
# - 当日的期权报价要过一个交易日才可用，因此将所有期权衍生列滞后一个交易日，股价衍生列则不滞后。延迟由一个统一声明的数值决定，无须人工维护列清单
# - 当输入仅在部分交易日有报价时，先将稀疏输入对齐到该证券自身的交易日历，再读取数据，使延迟和窗口都按交易日计数
# - 剔除较晚日期的数据后重建矩阵，逐值比较两次构建共有的行，从而发现使用整个样本拟合的变换，即使事先无人将其标出
# - 在建模前读懂特征矩阵：各列采用什么尺度，同一天不同股票的特征值相差多大，有多少特征只是在不同名称下重复同一排序，以及特征值能持续多久
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 本书对应章节、前置条件与产物
#
# 对应第 8 章第 8.1-8.6 节。本笔记本通过 `load_sp500_daily_bars()` 和 `load_sp500_options_surface()` 读取股票日线和每日期权曲面摘要，其覆盖情况见 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb)。它还读取 `config/setup.yaml`，其中声明了特征登记表、各个窗口、需要排序的列和留出集边界。本笔记本写出 `features/financial.parquet` 及其 `.digest.json` 伴随文件。[`04_model_based_features`](04_model_based_features.ipynb) 读取这一产物，在这些列之外加入拟合得到的条件波动率。[`05_evaluation`](05_evaluation.ipynb) 也读取该产物，逐折检验其中是否有任何特征具备预测能力。这里不按预测能力筛选特征，这项工作由 `05_evaluation` 按折执行。

# %%
# 中文说明
# 标普 500 股票与期权分析：特征工程。
"""S&P 500 Equity + Option Analytics: Feature Engineering."""

from datetime import date

import numpy as np
import polars as pl
import yaml

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.coverage import absent_calendar_sessions
from case_studies.utils.feature_engineering import (
    assert_values_agree,
    assign_families,
    contiguous_run,
    families_from_config,
    family_coverage,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_surface
from utils.paths import display_path, get_case_study_dir

apply_notebook_warning_policy()

CASE_STUDY_ID = "sp500_equity_option_analytics"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# 这两个参数分别限定样本的起点和终点，下文会用到两者。股票日线和曲面摘要都是经授权提取的数据，覆盖这五年，因此默认日期范围涵盖全部数据。截短任意一端都能缩短运行时间，代价是 C 节回溯窗口可用的历史也会缩短。每个横截面排名又都只针对当日有报价的股票计算，因此缩短区间后，算出的量本身会有所不同，并非只是结果变少。

# %% tags=["parameters"]
START_DATE = "2017-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 特征登记表、各个窗口、排序列的映射关系、合约选择规则和留出集边界都在 `config/setup.yaml` 中声明，并在这里绑定到变量。登记表、预热期断言和时序图必须采用同一窗口设置。如果在代码单元里重新输入窗口长度，同一项设置就有了两个来源，第一次单独修改其中一处时，两者便会不一致。
#
# 下文打印每项设置时，会说明它决定了什么，而不只列出数值。各窗口的具体长度随使用它们的特征族一同展示。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FEATURES = setup["features"]
FAMILIES = families_from_config(setup)
W = FEATURES["windows"]
RANKED = FEATURES["ranked"]
SURFACE = FEATURES["surface"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
IV_LAG = int(setup["decision"]["iv_feature_lag"].split("_")[0])
DECISION_CYCLE = int(setup["labels"]["horizons"][setup["labels"]["primary"]].rstrip("Dd"))

# 面板的键、限定每个回溯窗口的实体，以及计算各项横截面统计量时使用的分组。
PANEL_KEY = ["symbol", "timestamp"]
SECURITY = "sec_id"
# 每个回溯窗口都限定在同一只证券的一段连续交易日内。
SERIES = [SECURITY, "_run"]
WITHIN_DATE = "timestamp"

# 显示文字：共声明 `{len(FAMILIES)}` 个特征族，并为每个族指定所需的回溯长度和可用前的延迟。
print(
    f"{len(FAMILIES)} feature families are declared, each with the history it reads and the "
    "delay it waits."
)
# 显示文字：期权衍生列在其所概括的行情收盘后 `{IV_LAG}` 个交易日才可读取，股价衍生列在当日收盘时即可读取。
print(
    f"An option-derived column is read {IV_LAG} session after the close it summarizes; a "
    "share-price column is read at that close."
)
# 显示文字：期权报价缺失时，最多用上次报价向前填充 `{W['iv_forward_fill']}` 个交易日，超过后该列留空。
print(
    f"A missing option quote is carried forward across at most {W['iv_forward_fill']} trading "
    "sessions before the column is left empty."
)
# 显示文字：计算风险调整动量时，分母是年化波动率，下限为 `{W['risk_adjusted_vol_floor']:.0%}`，这样即使某只股票整个季度几乎没有波动，也不会以无界的比值参与当日排名。
print(
    f"Risk-adjusted momentum divides by an annualized volatility floored at "
    f"{W['risk_adjusted_vol_floor']:.0%}, so a share that barely moved over the quarter cannot "
    "take an unbounded ratio into the within-date ranking."
)
# 显示文字：为 `{len(RANKED)}` 列各保留一个排名版本，表示该列的值在当日有报价的股票中所处的位置。
print(
    f"{len(RANKED)} columns are carried a second time as their standing among the names quoted "
    "that session."
)
# 显示文字：组合每 `{DECISION_CYCLE}` 个交易日调仓一次，因此特征的排序必须维持 `{DECISION_CYCLE}` 个交易日才能用于交易，这正是 F6 要检验的。
print(
    f"The book rebalances every {DECISION_CYCLE} sessions, so a feature has to hold its ordering "
    f"for {DECISION_CYCLE} sessions to be tradable; that is what F6 looks for."
)
# 显示文字：自 `{HOLDOUT_START}` 起的全部数据都属于留出集。这里的任何选择都不使用这些数据，D.3 节会剔除留出集后重建矩阵来验证这一点。
print(
    f"Everything from {HOLDOUT_START} onward is the holdout: no choice here reads it, and D.3 "
    "rebuilds the matrix without it to prove that."
)
# 显示文字：在本笔记本的上游步骤中，按距到期天数 `{SURFACE['dte_buckets']}` 和 delta `{SURFACE['delta_targets']}` 选择期权合约。
print(
    f"Option contracts are selected by days to expiry {SURFACE['dte_buckets']} and by delta "
    f"{SURFACE['delta_targets']}, upstream of this notebook."
)

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 按研究假设，哪些特征应当含有信息
#
# 这是一个关于两个市场定价分歧的横截面假设。期权市场为个股未来一个月各种可能结果的分布定价，股价则体现股票市场今天愿意为它支付的价格。该假设认为，可以根据期权定价相对标的股票随后实际波动的昂贵程度对股票排序，并据此在接下来的一周获得收益。
#
# 这一假设依托的特征族是**方差风险溢价**：用波动率点数表示隐含波动率与股票已实现波动率之差。这是这里唯一同时取自两个市场的数值，`config/setup.yaml` 将其指定为因果分析阶段要估计效应的处理变量。围绕它的特征族描述了溢价的来源：隐含波动率水平本身、这一水平如何变化，以及曲面沿行权价和期限两个维度的形状。
#
# **条件变量**是已实现波动率。它是状态变量，而非信号：它描述的是排序要在怎样的波动背景下取得收益，并不预期它能独立给股票排序。矩阵纳入股票动量另有原因。期权衍生特征若要取代现有信号，需要取代的就是股票动量，因此保留它，后续比较才有意义。
#
# 统计量的**计算范围**取决于类型：各项横截面统计量限于单个决策日，各项回溯统计量限于单只证券。公用事业股与半导体股的隐含波动率水平不能直接比较，因此另为其中八列保留了当日的百分位排名。
#
# 登记表在 `config/setup.yaml` 中声明，每个特征族占一行，并按**可观测性**划分：凡是取自期权曲面的特征都滞后一个交易日，凡是取自股价的都不滞后，原因见 B 节。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入数据及其可观测性
#
# 每行对应一只证券的一个交易日。输入有两张数据表，两者可观测的时点不同。
#
# **股票日线**提供行情记录中的原始价格，以及累计复权因子 `adj_factor`。这个因子使各日价格与该证券其余历史价格具有可比性。直接用未复权收盘价算不出真实收益率：一股拆成四股会被算成亏损四分之三。将价格乘以复权因子，就得到下文各窗口使用的价格序列。收盘价在收盘时确定，因此用截至交易日 $t$ 的收盘价计算的统计量，在 $t$ 即可得知，无须滞后。
#
# 每个回溯窗口都以**证券** `sec_id` 为界，而非以股票代码为界。合并或分拆后，股票代码可能重新分配，`adj_factor` 也会随新证券重新起算。如果窗口跨过这一变更，就会拿一家公司的价格与另一家公司的价格比较。`02_labels` 统计了这份数据中的此类变更，并按同样的证券边界构建标签，这样特征和用来评价它的标签才是口径一致的量。
#
# **曲面摘要**将期权链压缩为每只股票每个交易日一行：在每个固定期限分组内，为每个目标 delta 选择最接近它的合约。按 delta 而非行权价选择，才能让同一列对行权价间隔较大和较小的股票具有相同含义。这些期限分组和目标值在 `config/setup.yaml` 中声明，已在上文打印。实际选择合约的步骤在本笔记本上游的 `data/equities/market/sp500/materialize_options.py` 中执行。
#
# **只有在期权有报价的交易日，个股才有对应的曲面行，即便有行，其中的值也可能缺失。** 隐含波动率是*求解得到*的，并非直接报价：先观察期权价格，再用数值方法求出能复现该价格的波动率。如果买卖价差太大，或合约偏离平值太远，无法确定波动率，求解就会失败。此时加载器返回空值，而非数据供应商的占位符。凡是根据求解失败的点计算的指标，也一律置空。因此，30 天和 90 天期限中只要有一个缺失，两者之间的斜率就会缺失。下表列出了这样处理后的结果，首先应看覆盖率一列。
#
# **曲面上的日期并不表示该交易日决策时就能得知曲面。** 日终隐含波动率要在收盘后才求解并发布，因此，在利用曲面做任何计算之前，先按 `setup.yaml::decision.iv_feature_lag` 声明的交易日数将曲面各列滞后。C.1 节直接在滞后序列上构建动态特征，而非算好后再滞后，这样 z 分数就不会混用已滞后的水平值和未滞后的历史值。
#
# **滞后按交易日计数，因此读取曲面前要先重建索引。** 个股期权并非每个交易日都有报价。如果沿曲面自身的行移位，就会回到该股期权上次有报价的日期，模型拿到的可能是两周前的水平，却被当成昨天的水平。把曲面对齐到该证券实际交易的日期，缺报价的日期就会显式呈现为空值。此后，滞后、填充、动量、z 分数和回溯百分位的窗口都按交易日计数，与登记表中的定义一致。向前填充最多将已有水平沿用 `features.windows.iv_forward_fill` 声明的交易日数。这个上限规定了对报价稀疏的容忍程度，并不表示沿用的数值仍是当前水平。
#
# **同样的道理也适用于证券自身的交易日历。** 市场开市时，个别证券偶尔没有日线记录，因此上一行未必就是上一个交易日，252 行的窗口可能因此跨越 253 个交易日。`with_runs` 为面板的交易日编号，并在每个缺失的交易日处切分该证券的历史。下文每个回溯窗口都限定在 `SERIES` 内，即同一证券的同一段连续交易日内：原本会跨越缺失交易日的窗口不返回值，而是从缺口之后重新预热。交易日列表取自面板自身的日期，因此下面的代码单元先检查它是否包含区间内交易所的每个交易日。
#
# **在读取任一数据表前，先按 `setup.yaml::universe` 声明的范围限定股票池。** `eligibility_rule` 的取值是 `sp500_with_options`。股票须有期权曲面才能入选，因为排名依据取自曲面。股票日线数据的覆盖范围更广，加载器也接受 `symbols=` 参数，只是此前没有调用方传入该参数。多出的股票本来就会在 C 节筛选行时从矩阵中剔除，因此在这里限定范围不会改变任何输出值，但股票池由此有了明确的边界，不再是后续筛选的副产物。股票名单从曲面数据中提取，无须手工录入，并且会逐一核对名单中的股票是否有日线数据。
#
# 名单取自**整份**提取数据，而非本次请求的时间窗口，因为哪些股票有上市期权取决于数据集，与单次运行无关。股票总数只作报告，不设断言：`n_assets` 描述的是生产用数据，而持续集成（CI）按设计使用的精简数据仅含少数股票。`tests/test_eoa_universe_roster.py` 负责核对声明与生产数据是否一致。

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
surface_raw = full_surface.filter(window)
SURFACE_COLS = [c for c in surface_raw.columns if c not in PANEL_KEY]

daily = (
    full_bars.filter(window & pl.col("symbol").is_in(ROSTER))
    .with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))
    .sort([SECURITY, "timestamp"])
)

# 显示文字：股票日线共 `{daily.height:,}` 条个股交易日记录，涉及 `{daily['symbol'].n_unique()}` 个股票代码
print(f"{daily.height:,} name-sessions of share bars, {daily['symbol'].n_unique()} tickers")
# 显示文字：这些股票代码对应 `{daily[SECURITY].n_unique()}` 只证券
print(f"{daily[SECURITY].n_unique()} securities behind those tickers")
# 显示文字：曲面数据有 `{surface_raw.height:,}` 行，含 `{len(SURFACE_COLS)}` 列
print(f"{surface_raw.height:,} surface rows carrying {len(SURFACE_COLS)} columns")
print(f"{daily['timestamp'].min()} to {daily['timestamp'].max()}")
DECLARED = setup["universe"]["n_assets"]
# 显示文字：股票池包含 `{len(ROSTER)}` 只有期权曲面的股票
# 显示文字：（此为精简数据，n_assets 声明的数量为 `{DECLARED}`）
# 显示文字：；另有 `{len(outside)}` 只股票虽有股价数据，但没有期权曲面，已剔除（`{', '.join(outside)}`）
print(
    f"Universe {len(ROSTER)} names with an option surface"
    + ("" if len(ROSTER) == DECLARED else f" (a reduced extract; n_assets declares {DECLARED})")
    + f"; {len(outside)} priced names carry none and are excluded ({', '.join(outside)})"
)

# %%
SURFACE_DESCRIPTIONS = {
    "iv_30_atm": "at-the-money implied volatility, 30-day maturity, call and put averaged",
    "iv_7_atm": "at-the-money implied volatility, 7-day maturity",
    "iv_90_atm": "at-the-money implied volatility, 90-day maturity",
    "iv_30_put_25d": "25-delta put implied volatility, 30-day maturity",
    "iv_30_call_25d": "25-delta call implied volatility, 30-day maturity",
    "skew_rr_30_25d": "risk reversal: the 25-delta put less the 25-delta call",
    "skew_to_atm_ratio": "that risk reversal divided by the at-the-money level",
    "term_slope_near_atm": "the 30-day at-the-money level less the 7-day",
    "term_slope_far_atm": "the 90-day at-the-money level less the 30-day",
    "term_ratio_atm": "the 90-day at-the-money level over the 7-day",
    "term_convexity": "the 7-day and 90-day levels averaged, less the 30-day",
    "spread_atm_30": "bid-ask spread of the selected 30-day at-the-money call, over its mid",
    "qc_converged_share": "share of the two 30-day at-the-money legs whose solve converged",
}
# 对于较长的数据表，Polars 只显示十行，其余省略。这是本笔记本展示的最长的一张表，读者需要查看全部内容，因此必须完整显示。
pl.Config.set_tbl_rows(max(len(SURFACE_COLS), 12))

pl.DataFrame(
    {
        "column": SURFACE_COLS,
        "what it is": [
            SURFACE_DESCRIPTIONS.get(c, "see data/equities/market/sp500/materialize_options.py")
            for c in SURFACE_COLS
        ],
        "coverage": [1 - surface_raw[c].null_count() / surface_raw.height for c in SURFACE_COLS],
        "median": [surface_raw[c].median() for c in SURFACE_COLS],
    }
).sort("coverage", descending=True)

# %% [markdown]
# 期限越偏离 30 天，覆盖率就越低：中盘股的 90 天期权常因报价过于稀疏而根本无法定价。用两个期限计算指标时，只要任一期限缺失，指标就会缺失，因此跨越曲线区间最宽的列排在表底。除了 C.1 节的短期向前填充，后续步骤不会再填补这些缺口。基于这些列构建的特征族也会有相应缺口，F1 按族展示了这一点。


# %%
def with_runs(bars: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 为面板中的交易日编号，并为各只证券的连续交易日区段编号。
    """Number the panel's sessions, and each security's unbroken stretches of them."""
    sessions = (
        bars.select("timestamp")
        .unique()
        .sort("timestamp")
        .with_row_index("_session")
        .with_columns(pl.col("_session").cast(pl.Int64))
    )
    return (
        bars.join(sessions, on="timestamp")
        .with_columns(contiguous_run("_session", SECURITY).alias("_run"))
        .sort([SECURITY, "timestamp"])
    )


def on_session_grid(bars: pl.DataFrame, surface: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 按各只证券实际交易的日期重新索引后的曲面。
    """The surface, reindexed onto the sessions each security actually traded."""
    grid = bars.select(["symbol", *SERIES, "timestamp"])
    return grid.join(surface, on=PANEL_KEY, how="left").sort([SECURITY, "timestamp"])


def lag_surface(surface: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 按声明的滞后期移动曲面各列，再在报价稀疏时沿用先前的值。
    """Shift every surface column by the declared lag, then carry it over a thin quote."""
    lagged = surface.with_columns(
        pl.col(c).shift(IV_LAG).over(SERIES).alias(c) for c in SURFACE_COLS
    )
    return lagged.with_columns(
        pl.col(c).forward_fill(limit=W["iv_forward_fill"]).over(SERIES).alias(c)
        for c in SURFACE_COLS
    )


assert not absent_calendar_sessions(daily["timestamp"].unique().to_list(), calendar="NYSE"), (
    "the share bars miss an exchange session, so their dates cannot number the sessions"
)
_stretches = with_runs(daily).select(SERIES).n_unique()
# 显示文字：证券历史在 `{_stretches - daily[SECURITY].n_unique()}` 处因交易日缺失而中断，窗口分别在 `{_stretches:,}` 个连续区段内计算，涉及 `{daily[SECURITY].n_unique()}` 只证券
print(
    f"{_stretches - daily[SECURITY].n_unique()} skipped sessions split a security's history; "
    f"the windows run over {_stretches:,} unbroken stretches of {daily[SECURITY].n_unique()} "
    "securities"
)


# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 按特征族分节构建特征
#
# <a id="c1-implied-volatility-level-dynamics-skew-and-term-structure"></a>
#
# ### C.1 隐含波动率水平、动态、偏斜与期限结构
#
# 水平值各列直接来自曲面摘要，无须另外构建。由于不同股票的水平值不能直接比较，这里构建的是衡量当前水平相对自身近期历史的特征：与上一交易日之差、两个动量窗口内的变化量、滚动 z 分数，以及当前水平在自身回溯区间中的位置。最后一项是期权市场的惯用指标，有时称为隐含波动率排名：零表示当前水平为窗口内最低值，一表示最高值。这些都是基于单只证券自身序列计算的回溯统计量，所有窗口均取自 `features.windows`。
#
# 上文在这些计算读取水平值之前，就已完成滞后和向前填充，因此 z 分数不会混用已滞后的值和未滞后的历史。向前填充处理两种缺口：一种是该股期权当日完全没有报价，另一种是有报价但波动率求解失败。两种情况采用相同处理，因为对特征而言，缺少的是同一个值。填充所用的面板遵循证券自身的交易日历，因此填充上限按交易日数计。沿用值的最大年龄是这么多个交易日，而非这么多次报价。
#
# 计算 z 分数时，分母是回溯窗口内的标准差。如果一只股票的隐含波动率几乎不变，该标准差就会趋近于零。因此给分母设定下限，使接近常数的序列也能得到有界的数值。该下限是固定常数，并非用样本拟合出的量。

# %%
ZERO_FLOOR = 0.001


def _zscore(column: str, window: int) -> pl.Expr:
    # 中文说明
    # 在同一证券的一段连续交易日内，计算 *column* 在过去 *window* 个交易日的 z 分数。
    """Trailing z-score of *column* over *window* sessions within one stretch of a security."""
    mean = pl.col(column).rolling_mean(window).over(SERIES)
    std = pl.col(column).rolling_std(window).over(SERIES).clip(lower_bound=ZERO_FLOOR)
    return (pl.col(column) - mean) / std


def surface_dynamics(surface: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 滞后曲面的变化量、动量、z 分数和回溯百分位。
    """Changes, momentum, z-scores and the trailing percentile of the lagged surface."""
    pct_window = W["iv_percentile"]
    low = pl.col("iv_30_atm").rolling_min(pct_window).over(SERIES)
    high = pl.col("iv_30_atm").rolling_max(pct_window).over(SERIES)
    return surface.with_columns(
        *[
            (pl.col(c) - pl.col(c).shift(1).over(SERIES)).alias(f"d_{c}")
            for c in ("iv_30_atm", "skew_rr_30_25d", "term_ratio_atm")
        ],
        *[
            (pl.col("iv_30_atm") - pl.col("iv_30_atm").shift(w).over(SERIES)).alias(f"iv_mom_{w}d")
            for w in W["iv_momentum"]
        ],
        *[_zscore("iv_30_atm", w).alias(f"iv_30_atm_z_{w}") for w in W["iv_zscore"]],
        _zscore("skew_rr_30_25d", W["skew_zscore"]).alias(f"skew_rr_z_{W['skew_zscore']}"),
        _zscore("term_ratio_atm", W["term_zscore"]).alias(f"term_ratio_z_{W['term_zscore']}"),
        ((pl.col("iv_30_atm") - low) / (high - low).clip(lower_bound=ZERO_FLOOR)).alias(
            f"iv_30_atm_pct_{pct_window}"
        ),
    )


# %% [markdown]
# <a id="c2-realized-volatility"></a>
#
# ### C.2 已实现波动率
#
# 这里用四种估计量刻画股价的实际波动。它们从不同角度衡量波动，这些差异值得保留。出于 B 节所述的原因，每种估计量都在单只证券内计算。
#
# 最基本的是**收盘到收盘**收益率的标准差，用复权收盘价分别在两个窗口内计算。它每个交易日只取一个价格，舍弃日线中的其他信息，因此需要较长窗口才能稳定下来。按其构造，它涵盖从一次收盘到下一次收盘之间的价格变动。
#
# **Garman-Klass** 每个交易日取四个价格：将最高价与最低价相比，将收盘价与开盘价相比。因此，它比只取一个价格能提取更多日内变动信息，在短得多的窗口内就能稳定下来。它看不到的恰是收盘到收盘估计量所涵盖的隔夜变动，因为它的各项都是用同一交易日内的价格比计算的。使用日内价格比也是这里直接用原始价格而不复权的原因：同一交易日只有一个复权因子，在两个比值中都会约掉，先复权不会改变结果。如果日内高低价区间较窄，而开盘价与收盘价在该区间内相距较远，单日计算项就可能为负，因此要先将均值的下限设为零，再开平方。
#
# **波动率的波动率**衡量短窗口收盘到收盘波动率估计值本身的离散程度。**不对称性**一列的计算方法是，将每期收益率除以截至该期的回溯收益率标准差，再对所得比值的立方取平均。它反映波动是否主要来自某一方向的价格变动。这里有意采用了两处不同于教材中样本偏度的做法。其一，用各期收益率自身回溯窗口的标准差进行标准化，不对整个窗口统一估计一个标准差，这样每一项都能在其对应的时点算出。其二，不预先对收益率去均值，因为仅用二十个观测值估计的日均收益率主要是噪声，在这一时间尺度上，减去均值所引入的误差超过它所消除的偏差。当窗口内的波动率平稳、平均收益率接近零时，两种算法的结果一致，而股票日收益率序列通常就处于这种情形。

# %%
ANNUALIZE = setup["evaluation"]["periods_per_year"] ** 0.5
GK_COEFFICIENT = 2 * np.log(2) - 1


def realized_volatility(bars: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 从股票日线计算收盘到收盘、基于日内价格区间及基于高阶矩的波动指标。
    """Close-to-close, range-based and higher-moment volatility from the share bars."""
    short, long_ = W["realized_vol"]
    gk_window, vv_window, skew_window = W["garman_klass"], W["vol_of_vol"], W["realized_skew"]
    df = bars.with_columns(
        pl.col("adj_close").pct_change().over(SERIES).alias("_ret")
    ).with_columns(
        (
            0.5 * (pl.col("high") / pl.col("low")).log().pow(2)
            - GK_COEFFICIENT * (pl.col("close") / pl.col("open")).log().pow(2)
        ).alias("_gk_session")
    )
    df = df.with_columns(
        *[
            (pl.col("_ret").rolling_std(w).over(SERIES) * ANNUALIZE).alias(f"rv_{w}")
            for w in (short, long_)
        ],
        (
            pl.col("_gk_session").rolling_mean(gk_window).over(SERIES).clip(lower_bound=0.0)
            * setup["evaluation"]["periods_per_year"]
        )
        .sqrt()
        .alias(f"gk_vol_{gk_window}"),
    )
    standardized = pl.col("_ret") / pl.col("_ret").rolling_std(skew_window).over(SERIES).clip(
        lower_bound=ZERO_FLOOR / 10
    )
    return df.with_columns(
        pl.col(f"rv_{short}").rolling_std(vv_window).over(SERIES).alias(f"vol_of_vol_{vv_window}"),
        standardized.pow(3)
        .rolling_mean(skew_window)
        .over(SERIES)
        .alias(f"realized_skew_{skew_window}"),
    ).select(
        [
            *PANEL_KEY,
            f"rv_{short}",
            f"rv_{long_}",
            f"gk_vol_{gk_window}",
            f"vol_of_vol_{vv_window}",
            f"realized_skew_{skew_window}",
        ]
    )


# %% [markdown]
# <a id="c3-equity-momentum"></a>
#
# ### C.3 股票动量
#
# 这里计算五种期限的简单收益率，以及跳过最近一个月的动量和按波动率调整的动量，全部使用同一证券的复权收盘价。跳月动量衡量从较远的起始时点到较近的截止时点之间的收益率，用两端价格相除来计算，而不能将两个窗口的收益率相减，因为收益率按复利累积，两个窗口收益率之差并不等于两个时点之间的收益率（Jegadeesh and Titman, 1993）。风险调整动量用中期收益率除以同一期间的年化已实现波动率。分母的下限取 `features.windows.risk_adjusted_vol_floor` 声明的数值，以免股价几乎未动时算出无界的比值。

# %%
PRICE_FLOOR = 1e-8


def equity_momentum(bars: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 多期限收益率、跳月动量及按波动率调整的动量。
    """Multi-horizon returns, skip-month momentum and its volatility-scaled form."""
    ra_window = W["risk_adjusted"]
    df = bars.select([*PANEL_KEY, *SERIES, "adj_close"]).with_columns(
        pl.col("adj_close").pct_change().over(SERIES).alias("_ret")
    )
    df = df.with_columns(
        *[
            (
                pl.col("adj_close")
                / pl.col("adj_close").shift(w).over(SERIES).clip(lower_bound=PRICE_FLOOR)
                - 1
            ).alias(f"mom_{w}d")
            for w in W["momentum"]
        ],
        (
            pl.col("adj_close").shift(W["skip_recent"]).over(SERIES)
            / pl.col("adj_close").shift(W["skip_start"]).over(SERIES).clip(lower_bound=PRICE_FLOOR)
            - 1
        ).alias("mom_skip_recent"),
        (pl.col("_ret").rolling_std(ra_window).over(SERIES) * ANNUALIZE).alias("_rv_ra"),
    )
    return df.with_columns(
        (
            pl.col(f"mom_{ra_window}d")
            / pl.col("_rv_ra").clip(lower_bound=W["risk_adjusted_vol_floor"])
        ).alias(f"mom_risk_adj_{ra_window}")
    ).select(
        [
            *PANEL_KEY,
            *[f"mom_{w}d" for w in W["momentum"]],
            "mom_skip_recent",
            f"mom_risk_adj_{ra_window}",
        ]
    )


# %% [markdown]
# <a id="c4-the-variance-risk-premium"></a>
#
# ### C.4 方差风险溢价
#
# 这是研究假设所指的量：将期权市场对未来一个月波动的定价，与股票在过去一个月的实际波动相比较。它是两个同单位波动率之差，无须缩放。其回溯 z 分数衡量的是当日差值对这只股票而言是否异常，而非差值的绝对水平是否很高。
#
# 这是唯一同时读取两张数据表的特征族，因此要在两表连接之后构建，而不能在任一输入数据各自的小节内构建。
#
# <a id="c5-cross-sectional-position"></a>
#
# ### C.5 横截面位置
#
# 多空组合依据相对排名交易，因此为 `features.ranked` 指定的八列另外保留各自在决策日的百分位排名。计算范围仅限于当日有报价的股票，因为这正是作出决策所依据的横截面。如果将不同日期的数据合在一起排名，就会把横截面假设与时间序列假设混为一谈。


# %%
def variance_premium(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 隐含波动率减去已实现波动率，以及这一差值对该股而言有多异常。
    """Implied minus realized volatility, and how unusual that spread is for this name."""
    short = W["realized_vol"][0]
    with_spread = df.with_columns(
        (pl.col("iv_30_atm") - pl.col(f"rv_{short}")).alias("ivrv_spread")
    )
    window = W["vrp_zscore"]
    return with_spread.sort([SECURITY, "timestamp"]).with_columns(
        _zscore("ivrv_spread", window).alias(f"vrp_z_{window}")
    )


def cross_sectional_position(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算登记表中各待排序列在决策日横截面上的百分位排名。
    """Percentile within the decision date for each column the register ranks."""
    return df.with_columns(
        (
            pl.col(source).rank().over(WITHIN_DATE) / pl.col(source).count().over(WITHIN_DATE) * 100
        ).alias(name)
        for source, name in RANKED.items()
    )


# %% [markdown]
# 这五个小节的构造步骤合并成一个函数，因此 D.3 可以在较短的面板上重新构建整个矩阵，并比较结果。先将期权曲面对齐到交易日网格并作滞后处理，再读取曲面数据，同时将由股价构造的特征族连接到同一网格上。这样，即使某只股票的期权在某个交易日没有报价，当天仍保留该股票的动量和已实现波动率。
#
# 只有当假设涉及的两个量都有值时，才保留该行。这两个量是未来一个月的隐含波动率和股票的已实现波动率。缺少其中任何一个，就无法计算策略用来排名的溢价，围绕这一溢价构建的各个特征族也只会描述一只无法参与排名的股票。
#
# **这一步筛选放在哪里，有两方面的影响。** 它要放在所有回看窗口计算之后，因为如果只用保留下来的行计算窗口，计数的就是保留行数，不再是交易日数，窗口还会在不易察觉的情况下跨过被删除的交易日。筛选也要放在所有同日百分位排名计算之前，因为先算百分位会把最终未进入矩阵的股票也纳入比较，这样模型读到的排序就与实际可据以交易的排序不同。


# %%
KEEP_IF_PRESENT = ["iv_30_atm", f"rv_{W['realized_vol'][0]}"]


def assemble(bars: pl.DataFrame, surface: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在每只证券的交易日网格上构建所有回看特征族和同期特征族。
    """Every trailing and contemporaneous family, on the security's session grid."""
    bars = with_runs(bars)
    lagged = surface_dynamics(lag_surface(on_session_grid(bars, surface)))
    return (
        lagged.join(realized_volatility(bars), on=PANEL_KEY, how="left")
        .join(equity_momentum(bars), on=PANEL_KEY, how="left")
        .pipe(variance_premium)
        .drop("_run")
    )


def build_features(bars: pl.DataFrame, surface: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 从两个输入面板出发，按依赖顺序构建完整矩阵。
    """The whole matrix, from the two input panels, in dependency order."""
    return (
        assemble(bars, surface)
        .drop_nulls(subset=KEEP_IF_PRESENT)
        .pipe(cross_sectional_position)
        .sort(PANEL_KEY)
    )


built = build_features(daily, surface_raw)
NOT_FEATURES = {*PANEL_KEY, SECURITY}
feature_cols = sorted(c for c in built.columns if c not in NOT_FEATURES)
assignment = assign_families(feature_cols, FAMILIES)
# 显示文字：`{built.height:,}` 行，包含 `{len(feature_cols)}` 个特征，分属 `{len(FAMILIES)}` 个特征族
print(f"{built.height:,} rows carrying {len(feature_cols)} features in {len(FAMILIES)} families")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时序约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各种构造方法读取哪些数据
#
# 上文用到了四类操作。**移位**读取同一证券序列中较早的一行，期权曲面的滞后处理就用这一操作。各个 z 分数、已实现波动率、回看区间和收益率都使用**滚动**窗口。窗口以当前行为终点，在该证券一段连续的交易日内回看固定数量的行，因此行数就是交易日数。**同期**差值（即方差风险溢价）读取同一行的两列。八个百分位排名是用 `.over("timestamp")` 计算的**横截面**统计量，只读取当天有报价的所有股票，不涉及更早或更晚的数据。
#
# 这四类操作都无须拟合。这里没有任何界限、缩放器或编码器先用整个样本估计一次参数，再把参数应用到每一行。C 节的两个下限都是固定常数，无须估计。D.2 检查窗口，D.3 则同时检查这四类操作。
#
# <a id="d2-warmup"></a>
#
# ### D.2 预热期
#
# 回看窗口只有积累了足够多的交易日才能产生数值。审计会实际核查这段预热期的长度。如果窗口尚不可能填满，列中就已经出现了数值，那就意味着它读取了并不存在的行，审计遇到这种情况便会报错。较晚才出现数值的列仍能通过，因此声明的长度过短也会轻易过关。只有每项声明都给出真正的最低要求，这项审计才有意义。
#
# **如果一列基于另一列构建，就必须满足两个窗口的要求，因此声明的长度是两者之和减去共用的那一行。** 这里有三列属于这种情况。方差风险溢价的 z 分数使用 63 个交易日的波动率差，而计算这个差值所用的已实现波动率本身就需要 20 个交易日。波动率的波动率衡量的是 20 日已实现波动率在 21 个交易日内的离散程度。按本段原文的表述，不对称性一列将每期收益率除以此前 21 个交易日收益率的标准差，再对所得比值取 21 个交易日的均值。（译注：C.2 的实际计算中，用于标准化的 21 日窗口包含当期收益率，所得比值先取立方，再取 21 日均值。）对这三列中的任何一列，如果只声明外层窗口，即使提前二十个交易日就出现了数值，也能通过审计。
#
# 审计使用组装好的面板，因为 C 节的筛选会从序列中间删除一些行，若在最终输出的矩阵上数交易日，就会低估各列实际用到的历史长度。一次审计就能覆盖矩阵的两个部分，原因在于 B 节先把期权曲面对齐到各证券实际交易的日期，之后才读取曲面。因此，期权曲面窗口和股价窗口都以交易日为单位。

# %%
warmup_audit(
    assemble(daily, surface_raw),
    {
        f"iv_30_atm_z_{W['iv_zscore'][1]}": W["iv_zscore"][1],
        f"iv_30_atm_pct_{W['iv_percentile']}": W["iv_percentile"],
        f"iv_mom_{W['iv_momentum'][1]}d": W["iv_momentum"][1],
        f"skew_rr_z_{W['skew_zscore']}": W["skew_zscore"],
        f"term_ratio_z_{W['term_zscore']}": W["term_zscore"],
        f"vrp_z_{W['vrp_zscore']}": W["vrp_zscore"] + W["realized_vol"][0] - 1,
        f"rv_{W['realized_vol'][1]}": W["realized_vol"][1],
        f"gk_vol_{W['garman_klass']}": W["garman_klass"],
        f"vol_of_vol_{W['vol_of_vol']}": W["realized_vol"][0] + W["vol_of_vol"] - 1,
        f"realized_skew_{W['realized_skew']}": 2 * W["realized_skew"] - 1,
        f"mom_{W['momentum'][-1]}d": W["momentum"][-1],
        "mom_skip_recent": W["skip_start"],
    },
    entity=SECURITY,
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 排除留出集后，结果不变
#
# 回看统计量、同期统计量和同日统计量有一个值得直接检验的共同性质：把输入截断在留出集开始之前，再重新计算，两次构建共有的行应得到相同的值。用整列数据拟合的参数没有这个性质，因为截短该列会改变参数，也会随之改变使用过该参数的每一行。比较两次构建的结果，可以一次检验所有输出列，无须事先有人指出哪个变换涉及拟合。一边有值、另一边为空也算作差异。

# %%
before = pl.col("timestamp") < HOLDOUT_START
seal = assert_values_agree(
    built.filter(before),
    build_features(daily.filter(before), surface_raw.filter(before)),
    columns=feature_cols,
    keys=PANEL_KEY,
)
seal.filter(pl.col("column").is_in([f"iv_30_atm_z_{W['iv_zscore'][1]}", "iv_rank", "vrp_z_63"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖率
#
# 面板键是 `symbol` + `timestamp`。股票数据加载器提供的原始行情字段都没有进入这张表。C.2 和 C.3 分别从日线面板中选出各自计算的列，只连接这些列，因此价格、成交量和复权因子都留在了原面板中，模型也就不可能同时收到当期收盘价和由同一价格序列构造的标签。这里恰好删除一列，即 `sec_id`。它标识每个回看窗口所属的证券，而下游阶段用股票代码和交易日作为连接键。下面的断言核实这一点，以免上游新增的列在无人察觉的情况下进入矩阵。
#
# 只有 C 节所述的筛选会删除行。除 C.1 中有期限的向前填充外，不再做任何插补，因此，如果某个特征族在某日数据稀少，缺失值就会如实保留，不会被填入虚构的数值。凡是比筛选所检查的两列需要更长历史的窗口，都要随着预热期推进才逐渐填满，F1 展示了这一过程。

# %%
features = built.select([*PANEL_KEY, *feature_cols]).sort(PANEL_KEY)
assert set(built.columns) - set(features.columns) == {SECURITY}, "unexpected column dropped"
assert features.select(PANEL_KEY).is_duplicated().sum() == 0, "duplicate panel key"

# %%
coverage = family_coverage(features, assignment, every="1mo")
WARMUP_END = features["timestamp"].unique().sort()[max(f.lookback for f in FAMILIES)]
dropped = daily.height - features.height
# 显示文字：`{len(feature_cols)}` 个特征，`{features.height:,}` 行，`{features['symbol'].n_unique()}` 只股票
print(
    f"{len(feature_cols)} features, {features.height:,} rows, {features['symbol'].n_unique()} names"
)
# 显示文字：`{features['timestamp'].min()}` 至 `{features['timestamp'].max()}`，预热期于 `{WARMUP_END}` 结束
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}, warmup ends {WARMUP_END}")
# 显示文字：因缺少隐含波动率或已实现波动率，剔除了 `{dropped:,}` 条个股交易日记录（占个股实际交易日记录的 `{dropped / daily.height:.1%}`）
print(
    f"{dropped:,} name-sessions dropped for a missing implied or realized volatility "
    f"({dropped / daily.height:.1%} of the sessions the shares traded)"
)
floor = coverage.filter(pl.col("timestamp") >= WARMUP_END)
# 显示文字：预热期后，各特征族月度覆盖率的最低值为 `{min((floor[c].min() for c in set(assignment.values()))):.3f}`，出现在 `{min(set(assignment.values()), key=lambda f: floor[f].min())}` 特征族
print(
    f"thinnest family-month past warmup {min(floor[c].min() for c in set(assignment.values())):.3f}"
    f", in {min(set(assignment.values()), key=lambda f: floor[f].min())}"
)
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %% [markdown] tags=["results"]
# 矩阵包含 **45 个特征**、**481,087 行**，覆盖 **626 只股票**，日期从 **2017-02-01** 到 **2021-12-31**。只保留隐含波动率和已实现波动率都有值的行后，共剔除 **151,515 条个股交易日记录**，占个股实际交易日记录的 **24.0%**。其中既包括滞后一个交易日并最多向前填充五个交易日后仍无可用隐含波动率的记录，也包括每只证券序列开头用于已实现波动率窗口预热的一个月。过了 **2018-02-01** 的预热期边界，各特征族在所有月份中的最低覆盖率为 **0.570**，出现在偏斜与期限结构特征族。跨两个期限的指标需要这两个期限在同一交易日都有报价，因此，如果某只股票的 90 天期期权无法定价，它当天失去的是整个特征族，而不只是其中一列。

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 覆盖率随时间的变化
#
# 图中可以看到两个现象，成因各不相同。在标出的边界之前，长窗口特征族按其构造方式起初为空：需要回看一年的统计量，必须有了一年的历史数据才能计算。因此，随着各族最长的窗口逐渐填满，其覆盖率随之上升，最后一个特征族在边界处趋于平稳。
#
# 边界之后仍然存在的覆盖率缺口需要仔细解读。没有可用的 30 天期平值隐含波动率的行根本不在图中，因为在计算覆盖率之前，这些行就已经被筛除，所以图中每一行都有这个波动率。两个股价特征族的覆盖率都保持为一，道理相同：只有股票当天发生过交易，该行才会进入矩阵。
#
# 覆盖率低于一，是因为各特征族的*其他*成员存在缺失值。一个特征族的覆盖率是各列覆盖率的平均值，因此，30 天期波动率以外的任何一列出现缺失，都会拉低全族的覆盖率。7 天期和 90 天期波动率能够成功求解的个股交易日远少于 30 天期，而较长的滚动窗口则要等到个股积累了足够长的报价历史才有值。偏斜与期限结构特征族的覆盖率最低，因为它受这两种因素的影响最大：只要两个期限中有一个缺失，跨这两个期限的指标就会缺失。

# %%
plot_coverage_through_time(
    coverage,
    warmup_boundary=WARMUP_END,
    title="The option families stay thinner than the price families throughout",
    subtitle="Monthly share of rows carrying a value, per feature family",
    alt=(
        "Line chart of the share of rows carrying a value, by feature family, by month, on an "
        "axis running from about 0.27 to one. Equity momentum starts lowest at roughly 0.28 and "
        "climbs through 2017, stepping up to one at the marked warmup boundary at the start of "
        "2018. Realized volatility climbs from about 0.4 to one within the first two months and "
        "stays flat there. Surface quality and the cross-sectional ranks run just under one for "
        "the rest of the sample and the implied volatility level a little below them, between "
        "about 0.84 and 0.93. The implied volatility dynamics and the variance risk premium sit "
        "lower again, between roughly 0.68 and 0.82, and skew and term structure is lowest and "
        "the most ragged throughout, swinging between about 0.55 and 0.75. Every option-derived "
        "family is ragged month to month where the two price families are smooth."
    ),
)

# %% [markdown]
# <a id="f4-the-timing-contract"></a>
#
# ### F4. 时序约定
#
# 图中每个特征族对应一个条形，表示登记表为整个特征族声明的统一界限，并未逐列声明。八个特征族中，有六个的界限就是族内成员所需的最长回看期。横截面排名特征族则不同：它声明回看一年、滞后一个交易日，但参与排名的八列中，回看最远的是 63 个交易日收益率，而且有三列来自股价，完全没有滞后。声明在回看期和滞后期两方面都留出了余量，因此条形比实际读取的区间更宽，标示的可用时间也更晚，不会造成信息泄露。正因如此，D.2 的审计按列声明预热期，不过它检查的是输出的原始特征值，而非据此计算的百分位排名。百分位排名继承来源列的预热期，因为来源值为空，排名也为空。
#
# 滞后期是时序约定的另一部分，但在这张图的尺度上分辨不出来。相对于最长一年的回看期，一个交易日的间隔比条形的边线还细，所以八个条形中有六个看起来碰到了决策线，实际上只有两个碰到。各族的滞后期可以在 A 节打印的登记表中看清。

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="trading sessions",
    title="Three families read a year of history and two read only today",
    subtitle="Register lookback per family; a gap at the right edge is a lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision "
        "line at zero by that family's lookback. The cross-sectional ranks, the implied "
        "volatility dynamics and equity momentum run the full width of the axis to minus 252 "
        "sessions. Skew and term structure, the variance risk premium and realized volatility "
        "reach about minus 63. The implied volatility level and the surface quality family have "
        "a lookback of one session and are drawn as a sliver at the right edge, the second of "
        "them behind the legend. The one-session delay the register carries for the six "
        "option-derived families is too narrow to be visible at this scale."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征的表现形态
#
# 矩阵能否使用，取决于四个性质：各特征采用什么尺度，同一天各只股票的取值是否有足够差异可供排名，有多少特征虽名称不同却给出同一种排序，以及一个特征值能持续多久。至于这些特征是否具有预测能力，则由 `05_evaluation` 逐折检验，不在这里用整个样本检验。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布
#
# 图中从几个角度展示隐含波动率特征族，供读者判断：波动率水平、相邻交易日的变化量、两个 z 分数、当前水平在自身回看区间中的位置，以及它在当日有报价的股票中的排名。同一个量用原始水平、z 分数和百分位排名表示时，分布形态截然不同，这正是保留三种表示形式的用意。

# %%
plot_feature_distributions(
    features,
    [
        "iv_30_atm",
        "d_iv_30_atm",
        f"iv_30_atm_z_{W['iv_zscore'][0]}",
        f"iv_30_atm_z_{W['iv_zscore'][1]}",
        f"iv_30_atm_pct_{W['iv_percentile']}",
        "iv_rank",
    ],
    title="The cross-sectional rank is flat where the level it ranks is skewed",
    subtitle="Implied volatility family across all name-sessions, display tails clipped",
    alt=(
        "Six histograms in two rows. The level is a right-skewed hump peaking near 0.22 with a "
        "long upper tail reaching one. Its session-over-session change is a narrow spike at "
        "zero. The two z-scores are broad and themselves right-skewed, the 63-session one "
        "spanning about minus two to four and the 252-session one reaching six. The position "
        "within the trailing range is right-skewed across its zero-to-one span with a spike at "
        "each end, and the percentile among the names quoted that session is close to uniform "
        "across zero to a hundred."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 横截面离散程度随时间的变化
#
# 横截面策略依赖个股之间的差异。如果某一天区间收窄到宽度为零，那么无论平均隐含波动率是多少，都无从排名。这里先用每个交易日有报价的股票计算当日区间，图中只绘出这些日度区间的月度汇总。因此，区间宽度衡量的是同一交易日各只股票之间相差多大，而评估排名模型时，比较的也仅是同一交易日内的个股。图中展示的是方差风险溢价，因为研究假设正是按这个量对股票排序。

# %%
plot_cross_sectional_dispersion(
    features,
    "ivrv_spread",
    every="1mo",
    title="The spread between implied and realized never closes across names",
    subtitle="Interdecile band of implied minus realized volatility, by month",
    alt=(
        "Shaded band of the 10th to 90th percentile of implied minus realized volatility by "
        "month, with the median drawn through it. The median sits a little above zero for most "
        "of the sample and the band runs roughly minus 0.05 to plus 0.1. In the first quarter of "
        "2020 the median drops to about minus 0.32 and the lower edge of the band to about minus "
        "0.6 as realized volatility overtakes implied. Through the rest of 2020 the median "
        "recovers above zero and the band stays wider than before, narrowing again during 2021. "
        "The band is never a single line."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 特征冗余结构
#
# 按距离 $1 - |\rho|$ 聚类，会将反映同一排序关系的特征归为一组，无论相关性是正是负。两个特征的相关程度超过阈值时，两者足够接近，线性模型无法区分各自的贡献。这里仅给出聚类结果。`05_evaluation` 在报告逐折筛选结果时，也列出超过同一阈值的特征对。**下游各阶段都不会从这些特征对中删去一列**：建模笔记本读取整个矩阵，相关列会一同进入估计器。聚类有助于读者解读拟合后的模型：如果一个线性系数的作用分摊到反映同一排序的四列上，单个系数的大小就不足以说明这一排序的作用，树模型的特征重要性也会以同样的方式分摊。

# %%
CUT = 0.7
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=CUT,
    title="The surface points are one ordering under several names",
    subtitle=r"Average linkage on $1 - |\rho_s|$, cut drawn at $|\rho_s| = 0.7$",
    alt=(
        "Dendrogram of every feature in the matrix, distance running from one on the left to "
        "zero on the right with the cut drawn as a dashed vertical line. The tightest cluster is "
        "the three at-the-money implied volatility maturities with the two 25-delta wings, which "
        "join at almost zero distance. The two realized volatility windows and the Garman-Klass "
        "estimator form a second tight cluster, and the implied volatility and realized "
        "volatility ranks attach to that combined block. The variance risk premium, its z-score "
        "and its rank form a third. The 252-session z-score joins the position within the "
        "trailing range, and each momentum horizon sits with its own percentile. The term "
        "structure columns form their own block apart from the far slope, which sits among the "
        "implied volatility dynamics instead, and the skew columns form another block. The two "
        "surface quality columns branch off at the root, sharing an ordering with nothing else."
    ),
)

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排名稳定性
#
# 右图比较相邻两次**调仓**时的排序，`config/setup.yaml` 将调仓决策时点定在周五收盘。左图给出特征本身的自相关，而非收益率的自相关，最长滞后四个决策周期。即使某个特征在计算当日预测得很好，只要其数值在下次调仓前就已衰减，它就无法支持这样的调仓频率。对每个滞后长度，先用恰好相隔这么多个交易日的日期对逐只证券估计自相关，再取所有证券的中位数，并对证券做自助抽样以估计区间。这样衡量的是每只股票自身的特征值能否延续，而非不同股票的特征值是否处于不同水平。
#
# 出于 B 节所述的原因，这里的计算单位是证券，而非股票代码。因此，绘图使用的是删除 `sec_id` 之前的面板，而非最终输出的矩阵。否则，一旦股票代码被重新分配给另一家公司，这项度量就会拿两家公司的数值做比较，并把结果当作持续性。

# %%
DECISION_DATES = (
    features.group_by(pl.col("timestamp").dt.truncate("1w"))
    .agg(pl.col("timestamp").max().alias("decision"))["decision"]
    .sort()
    .to_list()
)

plot_persistence(
    built,
    [
        "iv_30_atm",
        f"iv_30_atm_z_{W['iv_zscore'][0]}",
        "ivrv_spread",
        f"rv_{W['realized_vol'][0]}",
        f"mom_{W['momentum'][2]}d",
    ],
    entity=SECURITY,
    max_lag=4 * DECISION_CYCLE,
    decision_dates=DECISION_DATES,
    title="The premium's memory is gone in four rebalances; its inputs keep half",
    subtitle=f"Median over securities to {4 * DECISION_CYCLE} sessions",
    alt=(
        "Two panels. On the left, autocorrelation against lag in sessions: all five series start "
        "near one. The quarterly return decays slowest and is still near 0.57 at twenty "
        "sessions; the realized volatility and the implied volatility level are both near 0.46 "
        "there. The implied volatility z-score and the implied-minus-realized spread fall much "
        "faster and are close to zero by twenty sessions, the spread the lower of the two at the "
        "end. The bootstrap ribbon is narrow enough to be hard to see except around the implied "
        "volatility level. On the right, the cross-sectional rank correlation between "
        "consecutive weekly rebalances: the implied volatility level and the quarterly return "
        "are highest at about 0.9, the realized volatility just below them, the "
        "implied-minus-realized spread about 0.65 and the z-score lowest at about 0.55."
    ),
)

# %% [markdown] tags=["results"]
# 在 $|\rho_s| = 0.7$ 处切分冗余聚类树，**45** 列共分为 **24 个簇**，因此矩阵中近半数列给出的排序已由其他列体现。

# %%
# 显示文字：`{len(set(clusters.values()))}` 个簇，涵盖 `{len(feature_cols)}` 个特征，切分阈值为 `{CUT}`
print(f"{len(set(clusters.values()))} clusters over {len(feature_cols)} features at cut {CUT}")

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 输出矩阵
#
# 矩阵写入 `features/financial.parquet`，随后有两个阶段会读取它。[`04_model_based_features`](04_model_based_features.ipynb) 从中读取隐含波动率，再减去根据价格估计的条件波动率，从而得到本节所构造溢价的另一个版本。它还会读取本笔记本的溢价列，以便比较这两个版本。[`05_evaluation`](05_evaluation.ipynb) 读取整个矩阵，逐折检验其中是否有特征具有预测能力。
#
# 与 Parquet 文件一同写出的还有一个小型 JSON 文件，称为**摘要附属文件**。它记录矩阵数值的哈希值、矩阵行数、键列，以及用于构建矩阵的每个输入面板的哈希值。哈希针对数据内容计算，而非针对文件字节计算，因此，以不同的行顺序重新写入相同的数值，哈希值不会改变，但改动任意一个数值就会使它改变。这样，下游阶段只要记录了训练时使用的矩阵，就能判断矩阵此后是否有过变化，仅凭文件名和修改时间无法做到这一点。本阶段不读取案例研究的任何上游产物，因此记录的是直接加载的两个面板，且各自只计入实际使用的列和时间窗口。

# %%
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=PANEL_KEY,
    written_by=f"case_studies/{CASE_STUDY_ID}/03_financial_features.py",
    inputs={
        "load_sp500_daily_bars": value_digest(
            daily.select([*PANEL_KEY, SECURITY, "open", "high", "low", "close", "adj_factor"])
        ),
        "load_sp500_options_surface": value_digest(surface_raw.select([*PANEL_KEY, *SURFACE_COLS])),
    },
)
# 显示文字：已写入 `{display_path(FEATURES_DIR / 'financial.parquet')}`，摘要为 `{record['digest']}`
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}, digest {record['digest']}")
# 显示文字：04_model_based_features.py 和 05_evaluation.py 读取此矩阵，使用的键为 `{PANEL_KEY}`
print(f"Read by 04_model_based_features.py and 05_evaluation.py, on {PANEL_KEY}")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵实际包含什么，应当覆盖什么
#
# 上文介绍了构建过程。最后一节检查实际产出，需要回答两个问题。
#
# 第一个是常规问题：每列包含什么？空值占多少，恰好为零的值占多少，极端值离主体分布有多远，整列是否为常数。指标越过阈值，意味着需要用一句话解释原因，尚不能据此下结论。收盘价有 45% 的空值是缺陷，但跨两个到期日计算的指标出现同样的空值比例则在预期之内。一半的行取值为零，对收益率来说是缺陷，对方向指标来说却可以完全正确。判断取决于列本身的含义，因此检查程序负责报告结果，本笔记本负责给出验收结论。
#
# 第二个问题单靠统计空值无法回答。**覆盖率以标签声明的键为基准衡量，不能只看矩阵实际包含的行。** 一个本应输出一百万行却只输出一千行的矩阵，即使一个空值也没有，仍然是错的。只看矩阵内部发现不了这个问题，因为缺失的行根本不在其中，无从计数。标签之所以适合作为基准，是因为如果某个 `(symbol, timestamp)` 有标签却没有特征行，任何模型都无法为它打分。在拟合开始之前，所有模型族就已经同时失去了这条记录。
#
#
# 相对于这个基准有缺口，本身并不意味着存在缺陷，所以在打印数字前，先声明矩阵在哪些地方允许有缺口。缺口由两种机制决定，上文已说明，无须到这里再另找理由。`KEEP_IF_PRESENT` 只保留滞后的平值隐含波动率与回看的已实现波动率都存在的键。因此，只有 `realized_vol` 窗口已填满，而且在 `IV_LAG` 个交易日之前已有曲面报价，才要求该证券有特征行。此外，数据摘录中最早的报价日本就晚于价格面板的起始日，因此每只证券的首个可用行都会相应推迟同样长的时间。下文允许的期初缺失天数就是上述要求的合计，由窗口和输入数据推得，无须手工填写。验收要解释的是仍然剩下的缺口：位于证券自身记录区间内的缺失键，以及期初缺失天数超过这一合计值的证券。

# %%
LEADING_BUDGET = W["realized_vol"][0] + IV_LAG
# 显示文字：期初允许缺失 `{LEADING_BUDGET}` 个交易日 = 已实现波动率回看 `{W['realized_vol'][0]}` 个交易日 + 曲面滞后 `{IV_LAG}` 个交易日
print(
    f"leading budget {LEADING_BUDGET} sessions = {W['realized_vol'][0]} of trailing realized "
    f"volatility + {IV_LAG} of surface lag"
)

report = quality_report(
    features,
    name="financial features",
    key_columns=PANEL_KEY,
    expected=label_universe(CASE_DIR, keys=PANEL_KEY),
    keys=PANEL_KEY,
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (LEADING_BUDGET, "trailing realized volatility, then the surface lag"),
        "interior": (None, f"the surface carries no usable lagged {KEEP_IF_PRESENT[0]}"),
    },
)
render_quality_report(report)

# %% [markdown]
# 这四行中有两行声明了预期缺失的原因，只有笔记本随后能验证这些原因，声明才有意义。下面两项检查用同样的方法回答同一个问题：对于某种机制应能解释的那些键，是输入中原本有相应的行却在本阶段被删除了，还是输入中从来就没有？检查要按矩阵实际读取的滞后期进行。如果特征需要的是前一个交易日的曲面行，那么缺口当天是否有曲面行就无关紧要。

# %%
sessions = daily.select("timestamp").unique().sort("timestamp").with_row_index("i")
usable = surface_raw.filter(pl.col(KEEP_IF_PRESENT[0]).is_not_null()).select(PANEL_KEY).unique()


def carried_at_lag(keys: pl.DataFrame) -> int:
    # 中文说明
    # 统计 ``keys`` 中有多少个键在回溯一个滞后期后有可用于构建特征的曲面数据。
    """How many of ``keys`` the surface could have been built from, one lag earlier."""
    return (
        keys.join(sessions, on="timestamp")
        .with_columns((pl.col("i") - IV_LAG).alias("i"))
        .join(sessions, on="i", suffix="_src")
        .select("symbol", pl.col("timestamp_src").alias("timestamp"))
        .join(usable, on=PANEL_KEY, how="semi")
        .height
    )


classified = report["missing_classified"]
interior = classified.filter(pl.col("where") == "interior")
if interior.height:
    recoverable = carried_at_lag(interior.select(PANEL_KEY))
    # 显示文字：区间内部：在 `{interior.height:,}` 个缺口中，按矩阵实际读取的滞后期回溯，曲面上的 `{KEEP_IF_PRESENT[0]}` 有值的共 `{recoverable:,}` 个（`{recoverable / interior.height:.2%}`），其余缺口均无可用于构建特征的源数据行
    print(
        f"interior: of {interior.height:,} holes the surface carries a usable "
        f"{KEEP_IF_PRESENT[0]} at the lag the matrix reads for {recoverable:,} "
        f"({recoverable / interior.height:.2%}); the rest have no source row to build from"
    )

over = (
    report["missing_per_entity"]
    .filter((pl.col("where") == "leading") & (pl.col("sessions") > LEADING_BUDGET))
    .with_columns((pl.col("sessions") - LEADING_BUDGET).alias("excess"))
)
if over.height:
    first_quote = usable.group_by("symbol").agg(pl.col("timestamp").min().alias("first_quote"))
    opens = (
        label_universe(CASE_DIR, keys=PANEL_KEY)
        .group_by("symbol")
        .agg(pl.col("timestamp").min().alias("panel_open"))
    )
    late = (
        over.join(first_quote, on="symbol", how="left")
        .join(opens, on="symbol", how="left")
        .filter(pl.col("first_quote").is_null() | (pl.col("first_quote") > pl.col("panel_open")))
    )
    # 显示文字：期初：`{over.height}` 只证券的缺失天数超过允许的 `{LEADING_BUDGET}` 个交易日，合计超出 `{int(over['excess'].sum()):,}` 个交易日。其中 `{late.height}` 只证券的首次曲面报价晚于其面板起始日，这一缺口无法用任何窗口长度解释
    print(
        f"leading: {over.height} securities spend more than the {LEADING_BUDGET}-session budget, "
        f"{int(over['excess'].sum()):,} sessions between them; the surface's first quote arrives "
        f"after the panel opens for {late.height} of them, which no window length covers"
    )

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收结论
#
# **覆盖率为 76.0%：五个标签声明的 629,444 个键中，矩阵覆盖了 481,087 个。正是为了解释这个数字，才需要事先声明预期缺失的原因。** 样本总体中约四分之一缺失，可能源于数据摘录本身，也可能是处理缺陷，单看百分比无法区分。按缺失位置分类就能作出判断。在 151,303 个缺失键中，136,472 个位于证券自身的报价区间内部，任何窗口长度都无法解释这类缺失。因此，上面的检查针对唯一能判明原因的问题，核查矩阵按滞后期实际读取的数据，而非缺口当日的数据。**在这 136,472 个键中，有 150 个在前一个交易日的曲面上有可用的 `iv_30_atm`。** 其余内部缺失键都没有可用于构建特征的源数据行。
#
# 因此，缺口来自获授权使用的数据摘录，而非本阶段的处理。远期收益率需要价格，只要证券当天有交易，就能保留该交易日的记录。这里的每一列则都要求期权曲面有报价且成功求解，而个股有曲面报价的交易日远少于有股票成交记录的交易日。如果不在这里说明，读者到了下游阶段，只会在模型排行榜上看到一个原因不明的缺口，无法分辨究竟是股票池覆盖面窄，还是模型表现弱。同样重要的是，所有模型族在拟合开始前就同时失去了这些记录，后续任何建模阶段都无法找回其中任何一条。
#
# **在序列开头，613 只证券用足了允许缺失的 21 个交易日，314 只证券超过这一限额，合计超出 2,180 个交易日。** 这一限额是已实现波动率所需的 20 个交易日，加上曲面滞后的一个交易日。在这 314 只证券中，有 312 只的首次曲面报价晚于该证券价格面板的起始日，任何窗口长度都无法解释这段缺口。**剩余缺口为 139 个键**，其中 16 个所属的证券根本没有特征行，另有 123 个出现在各自证券最后一条特征行之后，合计占样本总体的 0.02%。
#
# **有 2,946 个键有特征行却没有标签**，分布在整个样本期，涉及 588 个股票代码。这是相反的情形：期权曲面在某日有报价，标签文件却没有覆盖该日。这些行占矩阵的 0.6%，予以保留，因为没有标签的特征行在连接时自然不会匹配。
#
# **`term_ratio_z_63` 在 96.2% 的行中为空，实际情况比这个数字看起来还要差。** 即使只看输入 `term_ratio_atm` 有值的 207,526 行，其中仍有 189,398 行没有 z 分数。原因在于窗口：对 63 个交易日做标准化需要 63 个观测值，而输入列本身就有 56.9% 为空，滚动窗口在这么稀疏的序列上几乎从来填不满。保留该列，是因为它一旦能算出值，给出的就是建模阶段需要的标准化指标。不过，读者在解读它获得的任何特征重要性时，都应考虑到平均每二十六行才有一行有值。排在它后面的其他期限结构 z 分数也受同一计算机制影响，只是程度较轻。
#
# **其余触发空值告警的是期权衍生列，这些缺失符合预期。** 跨两个到期日的指标需要两个期限的波动率都成功求解，因此 `term_ratio_atm`、`term_convexity` 和 `term_slope_far_atm` 的空值比例都接近一半。`mom_252d` 和 `mom_skip_recent` 的空值比例为 21.1%，因为如果某只股票在样本中连续交易的历史不足一年，252 个交易日的窗口就无法填满。如何处理缺失值属于建模选择，留到建模阶段决定。
#
# **尾部。** 四个厚尾告警都出现在*变化量*上，分别是 `d_iv_30_atm`、`d_skew_rr_30_25d`、`iv_mom_5d` 和 `iv_mom_21d`。隐含波动率的日变化量大多数时候接近零，偶尔会非常大。因此，第 99.9 百分位数与第 75 百分位数之比达到 30 至 95，符合这种分布的特性，无须把这些值视作异常值而作缩尾处理。与之并列的横截面百分位排名列按构造就有界，建模阶段据以排序的正是这些列。
#
# **没有一列是常数，也没有一列含有非有限值。** 上述检查一旦发现其中任一情况，都会无条件标记，本次两项均未触发。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **先明确时序约定，再编写特征。** 特征登记表在配置中明确了各特征族的回看期和滞后期。
#   预热期断言、时序图以及读者可自行运行的核查都直接读取这些数值，
#   无需再从代码中推导。
# - **先将稀疏输入对齐到完整的交易日历，再做移位。** 沿面板自身的行移位，向前回溯的是一*行*。
#   只有面板在每个交易日都有一行时，这才等于回溯一个交易日。
#   先按每只证券自身的交易日为波动率曲面重建索引，才能确保一个交易日的滞后、
#   向前填充的期限上限以及后续所有窗口都按交易日计数。
# - **在决策所依据的横截面内排名。** 多空组合依据各只股票在同一决策日的百分位排名交易。
#   将不同日期的数据合并排名，计算方法相同，
#   回答的却是另一个问题。
# - **用重建来检验时间边界是否严密，仅靠检查代码不够。** 将输入截断在边界处，
#   重建矩阵并逐值比较，就能发现任何在整个样本上拟合的变换，
#   包括事先无人想到要标记的变换。
# - **先读懂矩阵，再建模。** 分布、离散程度、冗余和衰减分别揭示了特征的使用限制：
#   横截面上毫无差异的特征无法用来排名；如果特征的排序在下次调仓前就已衰减，
#   就无法按这一频率据此交易。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 向前填充用旧值补上缺失值。它只取用过去的数据，因此不会泄露未来信息，
#   但填入的旧值与当日有报价且水平未变的值无法区分，
#   这里的输出也没有记录该值距今多久。两个衡量曲面质量的列同样无法弥补这一点：
#   它们描述的是上一次求解的情况，并未说明距今多久。
# - 波动率求解失败会留下缺口，向前填充只能弥补其中一部分，因此期权衍生特征列的覆盖率
#   始终低于价格特征列，其中需要用到两个到期日的指标覆盖率最低。
#   因此，在这个矩阵上训练模型时，各特征可用的行数并不相同。
#   如何处理缺失值是建模阶段的选择，
#   此处不作决定。
# - Garman-Klass 估计量的计算只用日内价格，因此完全无法捕捉隔夜变动。
#   按相邻收盘价估算的波动率涵盖了这段变动，但每个交易日只取一个价格，需要较长的窗口才能趋于稳定。
#   同时保留两种估计量才能兼顾这两方面，单用任何一种都做不到。
# - 横截面百分位以当天所有有报价的股票为计算范围，未按流动性筛选，
#   因此报价稀疏的股票也占有一个名次，实际却未必能按该名次交易。
#   `setup.yaml` 定义了这项筛选条件，后续阶段会应用它。
#
# **下一步**：`04_model_based_features.py` 将加入由模型直接输出的特征，
# 这些特征的计算规则由数据估计得出，而非预先写定。
