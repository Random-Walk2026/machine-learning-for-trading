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
# <a id="slow-features-and-context-fundamentals-macro-calendar"></a>
#
# # 变化较慢的特征与市场背景：基本面、宏观和日历
#
# **第 8 章：特征工程**
# **对应小节**：8.4，提供背景且变化缓慢的特征
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本笔记本介绍为快速变化的信号提供背景的**慢变量**：
#
# 1. **基本面**：根据财务报表构建价值、质量与成长因子。
# 2. **宏观**：经济指标、收益率曲线、信用利差与风险状态。
# 3. **日历**：对季节性规律进行周期编码。
#
# <a id="key-principle"></a>
#
# ## 核心原则
#
# 慢变量更新不频繁，可能每季、每月或按预定日程更新，却影响每日决策。真正的约束是**数据完整性**：每条观测只能反映决策时能够知道的信息。
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 各示例使用**真实数据**（SEC XBRL、FRED 宏观数据）。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Fama 与 French（1992、1993）：价值、规模和盈利能力因子。
# - Cochrane（2011），“Presidential Address: Discount Rates”（《主席演讲：贴现率》），讨论“因子动物园”。
# - Harvey、Liu 与 Zhu（2016），“...and the Cross-Section of Expected Returns”（《……与预期收益的横截面》）。
#
# <a id="case-study-mapping"></a>
#
# ## 与案例的对应关系
#
# | 案例 | 相关特征 |
# |------------|-------------------|
# | ETF（`etfs`） | 日历编码、宏观状态 |
# | 美国公司特征（`us_firm_characteristics`） | 全部基本面因子 |
# | 标普 500 股票与期权（`sp500_equity_option_analytics`） | 宏观与 VIX 状态 |

# %%
# 中文说明
# 变化缓慢的特征及其背景：用基本面、宏观和日历信息给快速信号设定条件。
"""Slow Features and Context: fundamentals, macro and calendar features that condition faster signals."""

from __future__ import annotations

import logging
import warnings
from datetime import date, datetime, time, timedelta

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_macro as _load_macro_canonical
from data import load_sec_xbrl_fundamentals

# 导入 utils.style 会注册并启用 ML4T 的 Plotly 模板。
from utils.style import COLORS, show_plotly_with_alt

# 给 join_asof 指定 `by` 后，Polars 无法验证各组内部是否已排序，故每次调用都会提示。下方两次都已将表按 [证券代码, 关联键] 排序，满足关联要求。这里只按消息内容筛去该提示，其他 Polars 警告仍然可见。
warnings.filterwarnings(
    "ignore",
    message="Sortedness of columns cannot be checked when 'by' groups provided",
    category=UserWarning,
)

# %% tags=["parameters"]
SEED = 42
CALENDAR_START_DATE = "2015-01-01"

# %% [markdown]
# ---
#
# <a id="part-1-fundamental-factors"></a>
#
# # 第 1 部分：基本面因子
#
# 基本面因子每季度更新，却为每日交易决策提供信息。
#
# **主要难点**：
# - 确保时点正确，使用公告日期，而非报告期末日期。
# - 将数据向前填充至日频。
# - 识别两次披露之间因子值的陈旧程度。

# %% [markdown]
# <a id="load-fundamental-data"></a>
#
# ## 载入基本面数据
#
# <a id="scope-scaffolding-for-the-construction-mechanics-not-a-real-data-value-pipeline"></a>
#
# ### 适用范围：演示构建方法
#
# `load_fundamentals()` 读取 SEC XBRL 申报文件。XBRL 发布账面权益、利润、经营现金流、资本开支等会计数据，**不提供**市值；市值需要结合公告日市场价格求得。为了仅凭 XBRL 输出也能运行下面的价值因子代码，本例使用近似关系 `market_cap = 2 × book_value`。这是一个**教学用占位值**，供下游 `compute_value_factors()` 单元展示账面市值比、盈利收益率和现金流收益率的构建方法。由此算出的数值**不是基于真实市值的因子值**。
#
# `us_firm_characteristics` 案例展示没有前视偏差的真实数据版本：根据公告日期，将 XBRL 基本面与每日复权价格进行时点正确的关联。该案例使用来自 `data/equities/loader.py` 的 `load_firm_characteristics()` 加载器。生产版本见第 11 章的案例流程（`case_studies/us_firm_characteristics/`）及 Chen、Pelger、Zhu（2020）的面板。

# %%
# 保证分母计算安全的常数，用于所有因子计算。
EPSILON = 1e-10


# %% [markdown]
# XBRL 加载器为每个 us-gaap 概念提供一个小写列名。下方映射将它们换成后续代码使用的较短名称。

# %%
_XBRL_RENAMES = {
    "stockholdersequity": "book_value",
    "netincomeloss": "earnings",
    "revenues": "revenue",
    "netcashprovidedbyusedinoperatingactivities": "operating_cf",
    "longtermdebt": "total_debt",
    "paymentstoacquirepropertyplantandequipment": "capex",
}


def load_fundamentals() -> pl.DataFrame:
    # 中文说明
    # 载入 SEC XBRL 基本面，并将列名统一成适合计算因子的形式。
    #
    # 说明：`market_cap` 是教学近似，即 2 倍账面价值，因为 XBRL 不发布市值。生产系统应关联公告日实际价格。
    """Load SEC XBRL fundamentals and normalize to factor-friendly names.

    Note: `market_cap` remains a SCAFFOLDING approximation (2× book value)
    because XBRL does not publish market capitalization. Production systems
    should join with actual price data on the announcement date.
    """
    df = load_sec_xbrl_fundamentals().rename(_XBRL_RENAMES)

    # `assets` 保留其小写概念名，此处设别名供下游使用。
    df = df.with_columns(
        [
            # 市值仅作教学近似：XBRL 不含市值。
            (pl.col("book_value") * 2.0).alias("market_cap"),
            pl.col("assets").alias("total_assets"),
        ]
    )

    # 应计额（利润 − 经营现金流）。
    if "operating_cf" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("operating_cf").is_not_null())
            .then(pl.col("earnings") - pl.col("operating_cf"))
            .otherwise(0.0)
            .alias("accruals")
        )

    return df


fundamentals = load_fundamentals()
# 显示文字：基本面数据：`{len(fundamentals):,}` 行，`{fundamentals['symbol'].n_unique()}` 只证券
print(f"Fundamental data: {len(fundamentals):,} rows, {fundamentals['symbol'].n_unique()} symbols")
fundamentals.head(5)

# %% [markdown]
# <a id="value-factors"></a>
#
# ## 价值因子
#
# 价值因子寻找市场价格相对基本面较低的股票。
#
# > **提醒**：下列每个因子都以 `market_cap` 为分母，而 `market_cap` 是 §1.1 中的教学占位量 `2 × book_value`。本单元演示账面市值比、盈利收益率和现金流收益率的*构建方法*；这里的*数值*不是基于真实市值的因子值。生产版本见 `us_firm_characteristics` 案例。


# %%
def compute_value_factors(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算价值因子，并对分母设置下界以保证数值安全。
    """
    Compute value factors with denominator clipping for safety.
    """
    return df.with_columns(
        [
            # 账面市值比。
            (pl.col("book_value") / pl.col("market_cap").clip(EPSILON, None)).alias(
                "book_to_market"
            ),
            # 盈利收益率。
            (pl.col("earnings") / pl.col("market_cap").clip(EPSILON, None)).alias("earnings_yield"),
            # 现金流收益率。
            (pl.col("operating_cf") / pl.col("market_cap").clip(EPSILON, None)).alias("cf_yield"),
            # 自由现金流收益率。
            (
                (pl.col("operating_cf") - pl.col("capex"))
                / pl.col("market_cap").clip(EPSILON, None)
            ).alias("fcf_yield"),
        ]
    )


value_df = compute_value_factors(fundamentals)
# 显示文字：已计算的价值因子：
print("Value factors computed:")
print(value_df.select(["symbol", "fiscal_quarter_end", "book_to_market", "earnings_yield"]).tail(5))

# 账面市值比由教学设定固定，并非实际测量。下面直接显示这一点，日后替换为真实市值后也能看到结果随之改变。
_btm = value_df["book_to_market"].drop_nulls()
print()
# 显示文字：`{len(_btm)}` 行中的 book_to_market 只有 `{_btm.n_unique()}` 个不同值
print(f"book_to_market takes {_btm.n_unique()} distinct value(s) across {len(_btm)} rows")
# 显示文字：最小值 `{_btm.min():.6f}`，最大值 `{_btm.max():.6f}`
print(f"  min {_btm.min():.6f}, max {_btm.max():.6f}")
# 显示文字：earnings_yield 有 `{value_df['earnings_yield'].drop_nulls().n_unique()}` 个不同值
print(f"earnings_yield takes {value_df['earnings_yield'].drop_nulls().n_unique()} distinct values")

# %% [markdown]
# **解读**：先看上方有多少不同取值，再解读这些比率。每一行的账面市值比都相同，因为教学示例按固定倍数由 `book_value` 推导 `market_cap`，没有读取市场价格。本单元示范公式，没有呈现真正的横截面。常数列无法构建排名。
#
# 使用真实市值时，账面市值比会变化。比值低表示市场估值远高于账面价值，通常被解读为对无形资产或预期成长的溢价。盈利收益率等于利润除以市值，是市盈率的倒数，越高越偏向价值型。这里利润会随季度变化，因此即便账面市值比固定，盈利收益率仍会变化，所以后者不同取值的数量更多。

# %% [markdown]
# <a id="quality-factors"></a>
#
# ## 质量因子
#
# 质量因子用于识别财务状况健康的公司。


# %%
def compute_quality_factors(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算质量因子并保护分母。
    """
    Compute quality factors with denominator safety.
    """
    return df.with_columns(
        [
            # 股东权益回报率（ROE）。
            (pl.col("earnings") / pl.col("book_value").clip(EPSILON, None)).alias("roe"),
            # 资产回报率（ROA）。
            (pl.col("earnings") / pl.col("total_assets").clip(EPSILON, None)).alias("roa"),
            # 应计比率，越低通常表示质量越好。
            (pl.col("accruals") / pl.col("total_assets").clip(EPSILON, None)).alias(
                "accruals_ratio"
            ),
            # 杠杆。
            (pl.col("total_debt") / pl.col("total_assets").clip(EPSILON, None)).alias(
                "debt_to_assets"
            ),
        ]
    )


quality_df = compute_quality_factors(value_df)
# 显示文字：已计算的质量因子：
print("Quality factors computed:")
quality_df.select(["symbol", "fiscal_quarter_end", "roe", "roa", "accruals_ratio"]).tail(10)

# %% [markdown]
# <a id="daily-alignment-with-correct-asof-join"></a>
#
# ## 用正确的 ASOF 关联对齐至日频
#
# **关键要求**：两张数据表都须按关联键排序。
#
# ```python
# # WRONG: Only sorting by date
# daily_df.join_asof(fundamental_df.sort("timestamp"), on="timestamp")
#
# # CORRECT: Sort both by [symbol, date]
# daily_df.sort(["symbol", "timestamp"]).join_asof(
#     fundamental_df.sort(["symbol", "announcement_date"]),
#     left_on="timestamp",
#     right_on="announcement_date",
#     by="symbol",
# )
# ```
#
# <!-- ml4t-zh-fence:4c57cf6ad97d2a94 -->
# **代码注释（中文对照）**
#
# - 第 1 行：错误做法：只按日期排序。
# - 第 4 行：正确做法：两张表都先按标的、再按各自的日期字段排序，即按 [symbol, date] 排序。
# <!-- /ml4t-zh-fence -->


# %%
def align_factors_to_daily(
    factor_df: pl.DataFrame,
    daily_dates: pl.DataFrame,
    announcement_col: str = "announcement_date",
) -> pl.DataFrame:
    # 中文说明
    # 用 ASOF 关联将季度因子对齐至日频。
    #
    # 关键要求：两张表都必须按关联键排序。
    """
    Align quarterly factors to daily frequency using ASOF join.

    CRITICAL: Both frames must be sorted by join keys.
    """
    # 确保两张表均有序，这是 join_asof 的要求。
    factor_sorted = factor_df.sort(["symbol", announcement_col])
    daily_sorted = daily_dates.sort(["symbol", "timestamp"])

    # ASOF 关联：每天取得截至当天最近一次公告的值。
    aligned = daily_sorted.join_asof(
        factor_sorted,
        left_on="timestamp",
        right_on=announcement_col,
        by="symbol",
        strategy="backward",
    )

    return aligned


# 创建每日日期，用于演示对齐。
symbols = quality_df["symbol"].unique().to_list()
daily_dates = (
    pl.DataFrame(
        {"timestamp": pl.date_range(date(2024, 1, 1), date(2024, 12, 31), "1d", eager=True)}
    )
    # Polars 的 weekday() 以周一=1、周日=7 编号，因此 <=5 保留周一至周五（工作日）。
    .filter(pl.col("timestamp").dt.weekday() <= 5)
    .join(pl.DataFrame({"symbol": symbols}), how="cross")
)

aligned = align_factors_to_daily(
    quality_df.select(
        ["symbol", "announcement_date", "fiscal_quarter_end", "roe", "book_to_market"]
    ),
    daily_dates,
)

# 显示文字：对齐至日频后：`{aligned['symbol'].n_unique()}` 只证券，共 `{len(aligned):,}` 行
print(f"Daily aligned: {len(aligned):,} rows across {aligned['symbol'].n_unique()} symbols")

# %% [markdown]
# ASOF 关联让时点约束清晰可见：日频 ROE 是一个阶梯函数，**只在公告日变化**。两次披露之间保持最近报告的数值。选一只证券绘图即可看到阶梯，每条琥珀色竖虚线都是引起跳变的季度公告日。

# %% [markdown]
# `unique()` 不保证顺序稳定，而且这段样本中有些证券因为 XBRL 利润值缺失，ROE 完全为空。因此下方以确定性方式选择证券，选出日频 ROE 缺口最少的一只，使图中能画出一条连贯的阶梯线。

# %%
viz_symbol = (
    aligned.group_by("symbol")
    .agg(pl.col("roe").is_not_null().sum().alias("n_obs"))
    .sort(["n_obs", "symbol"], descending=[True, False])["symbol"][0]
)
viz_aligned = aligned.filter(pl.col("symbol") == viz_symbol).sort("timestamp")
ann_dates = (
    quality_df.filter(pl.col("symbol") == viz_symbol)
    .select("announcement_date")
    .drop_nulls()
    .unique()
    .sort("announcement_date")["announcement_date"]
    .to_list()
)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=viz_aligned["timestamp"].to_list(),
        y=viz_aligned["roe"].to_list(),
        mode="lines",
        line=dict(color=COLORS["blue"], shape="hv"),  # 后阶梯（step-after）：将当前值向前延续。
        name="Daily ROE (ASOF backward-fill)",
    )
)
for ad in ann_dates:
    if date(2024, 1, 1) <= ad <= date(2024, 12, 31):
        fig.add_vline(x=ad, line_dash="dash", line_color=COLORS["amber"])

# 以实际绘制值加少量边距固定纵轴范围，避免季度间的小幅变动被自动缩放压平。
lo, hi = viz_aligned["roe"].min(), viz_aligned["roe"].max()
pad = (hi - lo) * 0.25
# 显示文字：`{viz_symbol}`：ROE 在披露之间保持不变，只在公告日跳变
fig.update_layout(
    height=420,
    title=f"Between filings ROE steps only on announcement dates ({viz_symbol})",
    showlegend=False,
)
# 显示文字：交易日（2024 年）
fig.update_xaxes(title_text="Trading day (2024)")
# 显示文字：股东权益回报率（利润 / 账面权益）
fig.update_yaxes(
    title_text="Return on equity (earnings / book value)",
    range=[lo - pad, hi + pad],
)
# 显示文字：深色阶梯线展示一家公司 2024 年的 ROE，纵轴为利润除以账面权益。披露间完全水平，只在琥珀色竖虚线所示的公告日改变高度。三条线分别位于 5 月初、8 月初和 11 月初。第一次公告使 ROE 下降，第二次使其升至年初之上，第三次再升至全年最高点，此后一直持平至图右端。
show_plotly_with_alt(
    fig,
    (
        "A step chart of return on equity for one company across 2024, drawn as a dark "
        "line against a vertical axis labelled earnings over book value. The line holds "
        "perfectly flat between filings and changes level only where a dashed amber "
        "vertical line marks an announcement date; three such lines sit in early May, "
        "early August and early November. The first announcement steps the level down, "
        "the second steps it up past where it began, and the third steps it up again to "
        "the highest level of the year, which then holds to the right edge."
    ),
)

# %% [markdown]
# <a id="inflated-sample-size-warning"></a>
#
# ### 注意样本量被放大
#
# 把季度数据向前填充到日频，会放大表面上的样本量。每条基本面观测通常重复约一个季度，直至下次公告，所以日频面板把同一份信息反复记录。下方单元报告本例实测的放大倍数。

# %%
# 对比不同基本面观测数与日频总行数。
if len(aligned) > 0:
    n_daily = len(aligned)
    # 按不同的 (symbol, fiscal_quarter_end) 组合数估算去重后的观测数。
    n_unique = (
        aligned.drop_nulls(["fiscal_quarter_end"])
        .select(["symbol", "fiscal_quarter_end"])
        .unique()
        .shape[0]
    )
    inflation_ratio = n_daily / max(n_unique, 1)

    # 显示文字：日频行数：`{n_daily:,}`
    print(f"Daily rows:           {n_daily:,}")
    # 显示文字：不同观测数：`{n_unique:,}`
    print(f"Unique observations:  {n_unique:,}")
    # 显示文字：放大倍数：`{inflation_ratio:.0f}` 倍
    print(f"Inflation ratio:      {inflation_ratio:.0f}x")
    # 显示文字：向前填充使每条基本面观测重复约 `{inflation_ratio:.0f}` 次。
    # 若不加处理，会夸大 t 统计量。
    # 修正方法见第 7.2 节的独特性加权。
    print(
        f"\nEach fundamental observation is repeated ~{inflation_ratio:.0f} times via forward-fill."
        "\nThis inflates t-statistics if not accounted for."
        "\nSee Section 7.2 on uniqueness weighting for the correction."
    )

# %% [markdown]
# ---
#
# <a id="part-2-macro-features"></a>
#
# # 第 2 部分：宏观特征
#
# 宏观数据的频率不一，有日、周、月、季等。
#
# **注意事项**：
# - **发布滞后**：月度数据通常延迟 2–4 周。
# - **修订**：初值常在事后修订。
# - **谨慎向前填充**：设定延续上限，避免使用太陈旧的信息。

# %% [markdown]
# <a id="load-macro-data"></a>
#
# ## 载入宏观数据
#
# > **发布滞后提示**：宏观数据的公布可能有明显延迟。较保守的做法是为月度数据增加 30 天或更长的滞后。


# %%
macro = _load_macro_canonical()
# 显示文字：宏观数据：`{len(macro):,}` 行
print(f"Macro data: {len(macro):,} rows")
print(f"Columns: {[c for c in macro.columns if c != 'timestamp'][:10]}")

# %% [markdown]
# <a id="trend-features-with-publication-lag"></a>
#
# ## 计入发布滞后的趋势特征
#
# > **保守滞后**：月度数据额外滞后 30 天，确保交易日当天确实已可取得。


# %%
def create_macro_trend_features(
    df: pl.DataFrame,
    cols: list[str],
    windows: list[int] = [21, 63, 252],
    conservative_lag: int = 0,  # 为发布延迟预留的滞后天数。
) -> pl.DataFrame:
    # 中文说明
    # 从宏观数据构建趋势特征。
    #
    # 参数：
    #     df：宏观数据。
    #     cols：待处理的列。
    #     windows：滚动窗口大小。
    #     conservative_lag：为防发布滞后而预留的天数。
    """
    Create trend features from macro data.

    Args:
        df: Macro data
        cols: Columns to process
        windows: Rolling window sizes
        conservative_lag: Days to lag for publication delay safety
    """
    # 若有指定，应用保守的滞后。
    if conservative_lag > 0:
        lag_exprs = [
            pl.col(c).shift(conservative_lag).alias(f"{c}_lagged") for c in cols if c in df.columns
        ]
        df = df.with_columns(lag_exprs)
        cols = [f"{c}_lagged" for c in cols if c in df.columns]

    feature_exprs = []
    for col in cols:
        if col not in df.columns:
            continue

        for w in windows:
            # z 分数。
            feature_exprs.append(
                (
                    (pl.col(col) - pl.col(col).rolling_mean(w))
                    / pl.col(col).rolling_std(w).clip(EPSILON, None)
                ).alias(f"{col}_zscore_{w}d")
            )
            # 变化率。
            feature_exprs.append(pl.col(col).pct_change(w).alias(f"{col}_roc_{w}d"))

    return df.with_columns(feature_exprs)


# 应用于 VIX，日度数据，无需添加发布滞后。
daily_cols = ["vixcls", "dgs10", "t10y2y"]
macro_features = create_macro_trend_features(
    macro,
    [c for c in daily_cols if c in macro.columns],
    windows=[21, 63],
)

# 显示文字：宏观特征：`{len(macro_features.columns)}` 列
print(f"Macro features: {len(macro_features.columns)} columns")

# %% [markdown]
# **解读**：宏观指标的 z 分数衡量当下水平与自身近期历史相比是否反常。VIX 的 z 分数若为 +2，表示相对过去 21 或 63 天恐慌情绪较高，可用作动量和持有收益信号表现的条件变量。

# %% [markdown]
# <a id="monthly-features-with-correct-forward-fill"></a>
#
# ## 对月度特征正确进行向前填充
#
# **修正**：计算同比或 3 个月变动时，须使用已向前填充的版本，而非原始月频列。


# %%
def create_monthly_features(
    df: pl.DataFrame,
    monthly_cols: list[str],
    conservative_lag: int = 30,  # 月度数据的发布延迟。
) -> pl.DataFrame:
    # 中文说明
    # 根据月度宏观数据构建特征。
    #
    # 用向前填充后的序列计算变化，并保守地为发布延迟增加滞后。
    """
    Create features from monthly macro data.

    Uses forward-filled version for change calculations.
    Applies conservative lag for publication delay.
    """
    feature_exprs = []

    for col in monthly_cols:
        if col not in df.columns:
            continue

        # 对向前填充设置上限，避免延续过时数据。
        ffill_col = f"{col}_ffill"
        df = df.with_columns(
            pl.col(col).shift(conservative_lag).forward_fill(limit=45).alias(ffill_col)
        )

        # 用已填充、已滞后的版本计算同比变化。
        feature_exprs.append(pl.col(ffill_col).pct_change(252).alias(f"{col}_yoy"))
        # 3 个月变动。
        feature_exprs.append(pl.col(ffill_col).pct_change(63).alias(f"{col}_3m_chg"))

    if feature_exprs:
        df = df.with_columns(feature_exprs)

    return df


# 示例：月度失业率。
if "unrate" in macro.columns:
    macro_features = create_monthly_features(macro_features, ["unrate"], conservative_lag=30)

# %% [markdown]
# <a id="relative-value-features"></a>
#
# ## 相对价值特征
#
# **命名修正**：滚动中位数与百分位排名是两个概念，命名时应准确区分。


# %%
def create_relative_value_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 用准确的名称构建相对价值特征。
    #
    # rolling_median 返回的是窗口中位数。百分位排名应为当前值的秩除以总数，即 rank(current) / count，并换算到 0–100 的尺度。
    """
    Create relative value features with correct naming.

    Note: rolling_median is NOT a percentile rank - it's the median value.
    Percentile rank would be: rank(current) / count (0-100 scale).
    """
    feature_exprs = []

    # 若可用，计算信用利差。
    if "bamlc0a0cm" in df.columns:
        feature_exprs.append(pl.col("bamlc0a0cm").alias("credit_spread"))

    # 若可用，计算期限利差。
    if "t10y2y" in df.columns:
        feature_exprs.append(pl.col("t10y2y").alias("term_spread"))

    if feature_exprs:
        df = df.with_columns(feature_exprs)

    # 这是滚动中位数而非百分位，命名应准确。
    median_cols = ["vixcls", "credit_spread", "term_spread"]
    median_exprs = [
        pl.col(c).rolling_median(252).alias(f"{c}_rolling_median_252d")
        for c in median_cols
        if c in df.columns
    ]

    if median_exprs:
        df = df.with_columns(median_exprs)

    return df


macro_features = create_relative_value_features(macro_features)

# %% [markdown]
# <a id="yield-curve-slope-feature"></a>
#
# ## 收益率曲线斜率
#
# 收益率曲线斜率即十年期减两年期利差，由 `t10y2y` 提供。下面作两种变换，窗口都在下一单元用常量声明：用指数移动平均平滑每日序列，再计算滚动 z 分数，使其表达相对近期范围的位置，无须只看绝对基点值。
#
# 两个窗口都按**日历日**计数。若从处理价格柱线的笔记本照搬窗口长度，应先核对这个口径。这里的宏观面板对每个日期都有一行，包括周末及节假日，因为 FRED 序列向前填充至日历网格。价格柱线中的 250 行约是一交易年，这里的 250 行却只回溯约八个月。下方代码显式检验网格间隔。

# %%
# 宏观面板以日历日为网格，所以常量名明确写出以日历日计数，见上文。
YC_EMA_SPAN_DAYS = 7  # 以一周的窗口平滑每日利差。
YC_ZSCORE_WINDOW_DAYS = 365  # 用一年窗口构造相对于当前状态的 z 分数。

_gaps = macro_features["timestamp"].sort().diff().drop_nulls().dt.total_days().unique().to_list()
# 显示文字：宏观数据相邻两行的间隔（天）：`{sorted(_gaps)}`
print(f"spacing between macro rows, in days: {sorted(_gaps)}")
if sorted(_gaps) != [1]:
    raise ValueError(
        "the macro panel is not on a one-calendar-day grid, so the window constants above "
        f"do not mean what they say; observed gaps: {sorted(_gaps)}"
    )

macro_features = macro_features.with_columns(
    pl.col("t10y2y").ewm_mean(span=YC_EMA_SPAN_DAYS, ignore_nulls=True).alias("yc_slope_ema"),
).with_columns(
    [
        (
            (pl.col("yc_slope_ema") - pl.col("yc_slope_ema").rolling_mean(YC_ZSCORE_WINDOW_DAYS))
            / pl.col("yc_slope_ema").rolling_std(YC_ZSCORE_WINDOW_DAYS).clip(EPSILON, None)
        ).alias("yc_slope_zscore"),
    ]
)
# %% [markdown]
# 下方两幅图展示全部历史。上图将十年期减两年期的原始利差与平滑值叠加，阴影表示利差低于零的倒挂时期，这是经典的衰退先行指标。下图将同一斜率表示为相对近期状态的 z 分数，因此远离零表示相对于这段时期不同寻常，不能简单理解为绝对水平异常。
#
# 图旁打印的倒挂区间数包括数次仅持续一天的倒挂。阴影确实都已绘制，但在这张宽度的图上，一天不足一个像素：二十五年压缩进九百像素，每天约占十分之一像素。应看打印的计数，不必逐条寻找。一日倒挂属于长期图形未必能显示的真实序列特征，这正是把次数写在图旁的理由。

# %%
yc = macro_features.select(["timestamp", "t10y2y", "yc_slope_ema", "yc_slope_zscore"]).drop_nulls(
    "yc_slope_zscore"
)

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=[
        f"10Y-2Y spread and its {YC_EMA_SPAN_DAYS}-calendar-day EMA",
        f"{YC_ZSCORE_WINDOW_DAYS}-calendar-day z-score of the EMA slope",
    ],
)
fig.add_trace(
    go.Scatter(
        x=yc["timestamp"].to_list(),
        y=yc["t10y2y"].to_list(),
        name="Raw spread",
        line=dict(color=COLORS["neutral"], width=1),
        opacity=0.5,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=yc["timestamp"].to_list(),
        y=yc["yc_slope_ema"].to_list(),
        name=f"{YC_EMA_SPAN_DAYS}-day EMA",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["copper"], row=1, col=1)

# 为每段连续利差低于零的倒挂时段填色。依据符号变化编号并按编号分组，这样即使两段倒挂仅隔一个正利差日，也仍分别计为两段。
_inv = yc.with_columns((pl.col("t10y2y") < 0).alias("inverted")).with_columns(
    (pl.col("inverted") != pl.col("inverted").shift(1)).fill_null(True).cum_sum().alias("episode")
)
# 两端各留半天，使只持续一天的事件也有非零宽度，不会画成看不见的矩形。先将端点转为日期时间，因为原类型为 pl.Date，日期运算只保留 timedelta 的整数天部分。
_pad = timedelta(hours=12)
_episodes = (
    _inv.filter("inverted")
    .group_by("episode")
    .agg([pl.col("timestamp").min().alias("start"), pl.col("timestamp").max().alias("end")])
    .sort("start")
    .iter_rows(named=True)
)
_single_day = 0
for _ep in _episodes:
    _x0 = datetime.combine(_ep["start"], time.min) - _pad
    _x1 = datetime.combine(_ep["end"], time.min) + _pad
    if _x0 >= _x1:
        raise ValueError(f"inversion band {_ep['start']}..{_ep['end']} has no width to draw")
    _single_day += _ep["start"] == _ep["end"]
    fig.add_vrect(
        x0=_x0,
        x1=_x1,
        fillcolor=COLORS["copper"],
        opacity=0.12,
        line_width=0,
        row=1,
        col=1,
    )
# 显示文字：已填色的倒挂时段及其中仅一天的次数：`{_single_day}`
print(f"shaded inversion episodes, of which single-day: {_single_day}")

fig.add_trace(
    go.Scatter(
        x=yc["timestamp"].to_list(),
        y=yc["yc_slope_zscore"].to_list(),
        name="z-score",
        line=dict(color=COLORS["blue"], width=1.5),
    ),
    row=2,
    col=1,
)
fig.add_hline(y=2, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
fig.add_hline(y=-2, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
# 显示文字：收益率曲线斜率：EMA 平滑与 z 分数变换
fig.update_layout(
    height=560,
    title="The yield-curve slope, EMA-smoothed and restated as a z-score",
    showlegend=False,
)
# 显示文字：利差（百分点）
fig.update_yaxes(title_text="Spread (pct points)", row=1, col=1)
# 显示文字：z 分数（标准差倍数）
fig.update_yaxes(title_text="z-score (std devs)", row=2, col=1)
# 显示文字：日期
fig.update_xaxes(title_text="Date", row=2, col=1)
# 显示文字：上下两图的日期轴从 2000 年代初延伸至 2020 年代中期。上图表示美国十年期减两年期国债利差（百分点），浅灰线为原始值，深线为平滑值，虚线为零。利差在 2000 年代初达到宽峰，到该年代中段降至零附近，约 2010 年再度见顶，之后阶梯式下降，样本末段落入负区间，至图右端回升。淡铜色竖带标出负利差，2000 年代中期有两条接近的窄带，末段数年则有一条占大部分时期的宽带。下图以滚动 z 分数表示同一斜率，单位为标准差，变化快于上图的水平值，多次越过正二与负二的参考虚线。
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels sharing a date axis running from the early 2000s to the "
        "mid-2020s. The top panel plots the ten-year minus two-year Treasury spread in "
        "percentage points, a faint grey raw series under a darker smoothed line, "
        "against a dashed zero line. The spread rises to a broad peak in the early "
        "2000s, falls to around zero by the middle of that decade, peaks again around "
        "2010, then declines in steps to sit below zero for the last stretch before "
        "recovering at the right edge. Pale copper vertical bands shade the periods "
        "where the spread is below zero: two narrow bands close together in the middle "
        "2000s, and one wide band covering most of the final years. The bottom panel "
        "plots the same slope as a rolling z-score in standard deviations, which swings "
        "much faster than the level above it and crosses outside the dashed reference "
        "lines at plus and minus two repeatedly across the span."
    ),
)

# %% [markdown]
# **解读**：z 分数以斜率的近期历史为中心。按作者的例子，超过 +2 表示曲线异常陡峭，可能对应风险偏好或增长预期上升；低于 -2 则提示异常趋平或倒挂及其衰退信号。倒挂本身要看上图的实际利差是否低于零。EMA 可在不过分增加滞后的情况下去除日频噪声。

# %% [markdown]
# <a id="risk-regime-features"></a>
#
# ## 风险状态特征


# %%
def create_risk_regime_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 构建风险状态指标。
    """Create risk regime indicators."""
    feature_exprs = []

    # VIX 状态阈值：<15 为低，15–25 为正常，>25 为高。
    if "vixcls" in df.columns:
        feature_exprs.append(
            pl.when(pl.col("vixcls") < 15)
            .then(0)
            .when(pl.col("vixcls") < 25)
            .then(1)
            .otherwise(2)
            .alias("vix_regime")
        )
        # VIX 相对 252 日最高值的比率。
        feature_exprs.append(
            (pl.col("vixcls") / pl.col("vixcls").rolling_max(252).clip(EPSILON, None)).alias(
                "vix_relative_to_max"
            )
        )

    # 信用状态。
    if "credit_spread" in df.columns:
        feature_exprs.append(
            pl.when(pl.col("credit_spread") < 1.0)
            .then(0)
            .when(pl.col("credit_spread") < 2.0)
            .then(1)
            .otherwise(2)
            .alias("credit_regime")
        )

    return df.with_columns(feature_exprs) if feature_exprs else df


macro_features = create_risk_regime_features(macro_features)
# 显示文字：风险状态特征：
print("Risk regime features:")
macro_features.select([c for c in macro_features.columns if "regime" in c or "relative" in c]).tail(
    5
)

# %% [markdown]
# ---
#
# <a id="part-3-calendar-and-seasonal-encodings"></a>
#
# # 第 3 部分：日历与季节性编码
#
# 日历特征表达**可提前知道的时间规律**：交易时段、星期、月份以及已排期事件。核心是编码**所处阶段与距离事件的远近**，不能编码事后结果。

# %% [markdown]
# <a id="cyclical-encoding"></a>
#
# ## 周期编码
#
# 用整数 1–12 表示月份会暗含顺序大小关系，好像十二月大于一月。用正弦与余弦编码可消除这种假象：
#
# $$x_{\sin} = \sin\left(\frac{2\pi \cdot m}{12}\right), \quad x_{\cos} = \cos\left(\frac{2\pi \cdot m}{12}\right)$$

# %%
from ml4t.engineer.features.ml import cyclical_encode

from data import load_etfs

etfs = load_etfs()
spy = etfs.filter(pl.col("symbol") == "SPY").sort("timestamp")
calendar_start_dt = datetime.fromisoformat(CALENDAR_START_DATE)
spy = spy.filter(pl.col("timestamp") >= calendar_start_dt)

# cyclical_encode 每次调用都会把自己的日志级别重设为 INFO。要可靠屏蔽反复出现的“开始／结束计算”日志，需使用全局禁用开关，仅调用 setLevel 不够。
logging.disable(logging.INFO)
# 对月份作周期编码。
month_encoded = cyclical_encode(pl.col("timestamp").dt.month(), period=12, name_prefix="month")
cal_df = spy.with_columns(**month_encoded)

# 对星期几编码，周一=1、周五=5。
dow_encoded = cyclical_encode(pl.col("timestamp").dt.weekday(), period=5, name_prefix="dow")
cal_df = cal_df.with_columns(**dow_encoded)
logging.disable(logging.NOTSET)

# 显示文字：已为 `{len(cal_df):,}` 行 SPY 日线数据添加日历编码（month_sin/cos、dow_sin/cos）
print(f"Calendar encodings added to {len(cal_df):,} SPY daily rows (month_sin/cos, dow_sin/cos)")

# %% [markdown]
# 在单位圆上最容易理解这种编码。把各月映射到 $(\cos\theta, \sin\theta)$，十二个月便等距分布，十二月（12）紧挨一月（1）。整数 1–12 编码无法保留这种首尾衔接，圆环上相隔的距离则反映日历中的间隔。

# %%
# 取出上面实际生成的 12 组不同月份编码。
month_circle = (
    cal_df.select(
        month=pl.col("timestamp").dt.month(),
        month_sin="month_sin",
        month_cos="month_cos",
    )
    .unique()
    .sort("month")
)
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# 重复首个点闭合圆环，使连线首尾相接。
xs = month_circle["month_cos"].to_list()
ys = month_circle["month_sin"].to_list()
labels = [month_names[m - 1] for m in month_circle["month"].to_list()]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=xs + xs[:1],
        y=ys + ys[:1],
        mode="lines",
        line=dict(color=COLORS["slate"], width=1, dash="dot"),
        showlegend=False,
    )
)
fig.add_trace(
    go.Scatter(
        x=xs,
        y=ys,
        mode="markers+text",
        marker=dict(color=COLORS["blue"], size=11),
        text=labels,
        textposition="top center",
        showlegend=False,
    )
)
# 显示文字：周期编码让十二月与一月在单位圆上相邻
fig.update_layout(
    height=520,
    title="Cyclical encoding places December and January adjacent on the unit circle",
)
fig.update_xaxes(title_text="month_cos", range=[-1.6, 1.6], zeroline=True)
fig.update_yaxes(title_text="month_sin", range=[-1.6, 1.6], zeroline=True, scaleanchor="x")
# 显示文字：十二个点均匀分布于以原点为中心、半径为一的圆上。细横竖线穿过圆心，虚线依次连结各点。横轴为 month_cos，纵轴为 month_sin。每点标月份缩写：三月在顶，六月在左，九月在底，十二月在右，其余月份按日历顺序分布。十二月与一月相邻，间距与其他连续月份相同。
show_plotly_with_alt(
    fig,
    (
        "A scatter of twelve points arranged evenly around a circle of radius one, "
        "centred on the origin, with faint horizontal and vertical axis lines through "
        "the centre and a dashed line joining consecutive points. The horizontal axis "
        "is labelled month_cos and the vertical month_sin. Each point carries a month "
        "abbreviation: March sits at the top, June at the left, September at the "
        "bottom and December at the right, with the remaining months spaced between "
        "them in calendar order. December and January sit side by side on the ring, "
        "separated by the same gap as any other consecutive pair."
    ),
)

# %% [markdown]
# **用法**：日历特征主要作为设条件的**状态变量**。例如，一月可能因税损卖出的反转而使动量信号有别于其他月份。距事件的时间编码也遵循这一思路，如距下一次财报或 FOMC 会议的天数。
#
# **说明**：波动率状态特征（波动率比、百分位、十分位组）与从价格推导的状态指标（方差比、分形效率）都来自价格数据，见 `01_price_volume_features`。信号与状态的交互、交易可行性约束则见 `06_robustness_sensitivity`。

# %% [markdown]
# <a id="time-to-event-encoding"></a>
#
# ## 距事件时间编码
#
# 距事件时间表示与已知未来事件（财报、FOMC、再平衡）的距离。书中定义为：
#
# $$d_{t,a} = \min(T_{\text{next}} - t, \; H_{\max})$$
#
# 其中 $T_{\text{next}}$ 是下一事件日期，$H_{\max}$ 则给特征设上限，以免距离事件很远时取值过大。

# %% [markdown]
# 下方财报日历是合成的，每次将公告放在季度末之后固定天数。实际系统应从 SEC EDGAR 读取披露日。这里重在演示如何编码。

# %%
earnings_dates = []
for symbol in ["AAPL", "MSFT", "GOOGL"]:
    # 假定季度财报约在季末后 45 天发布。
    for q_end in [
        date(2023, 3, 31),
        date(2023, 6, 30),
        date(2023, 9, 30),
        date(2023, 12, 31),
        date(2024, 3, 31),
        date(2024, 6, 30),
        date(2024, 9, 30),
        date(2024, 12, 31),
    ]:
        ann_date = q_end + timedelta(days=45)
        earnings_dates.append({"symbol": symbol, "earnings_date": ann_date})

earnings_cal = pl.DataFrame(earnings_dates).sort(["symbol", "earnings_date"])

# %%
# 创建每日日期并计算距事件时间特征。
daily = (
    pl.DataFrame(
        {"timestamp": pl.date_range(date(2023, 1, 1), date(2024, 12, 31), "1d", eager=True)}
    )
    # Polars 的 weekday() 以周一=1、周日=7 编号，因此 <=5 保留周一至周五（工作日）。
    .filter(pl.col("timestamp").dt.weekday() <= 5)
    .join(pl.DataFrame({"symbol": ["AAPL", "MSFT", "GOOGL"]}), how="cross")
    .sort(["symbol", "timestamp"])
)

# 向未来作滚动关联，为每个日期寻找下一次财报日。
H_MAX = 63  # 上限为 63 个交易日。

daily_with_events = daily.join_asof(
    earnings_cal.sort(["symbol", "earnings_date"]),
    left_on="timestamp",
    right_on="earnings_date",
    by="symbol",
    strategy="forward",
).with_columns(
    [
        (pl.col("earnings_date") - pl.col("timestamp"))
        .dt.total_days()
        .clip(0, H_MAX)
        .alias("days_to_earnings"),
    ]
)

# %%
# 按事件前后窗口分箱。
daily_with_events = daily_with_events.with_columns(
    pl.when(pl.col("days_to_earnings") <= 2)
    .then(pl.lit("pre_2d"))
    .when(pl.col("days_to_earnings") <= 5)
    .then(pl.lit("pre_5d"))
    .when(pl.col("days_to_earnings") > H_MAX - 1)
    .then(pl.lit("far"))
    .otherwise(pl.lit("normal"))
    .alias("event_proximity")
)

n_dates = daily_with_events["timestamp"].n_unique()
# 显示文字：已为 3 只证券、`{n_dates}` 个交易日计算距事件时间特征
print(f"Time-to-event features computed for 3 symbols across {n_dates} trading days")

# %% [markdown]
# 特征呈锯齿形：随着财报日临近倒数至零，次日若距下一次财报超过 63 天，就重置到 `H_MAX` 上限（铜色虚线），然后再向下一季度公告倒数。图中展示单只证券的两年历史。

# %%
saw = daily_with_events.filter(pl.col("symbol") == "AAPL").sort("timestamp")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=saw["timestamp"].to_list(),
        y=saw["days_to_earnings"].to_list(),
        mode="lines",
        line=dict(color=COLORS["blue"], width=1.5),
        name="Days to earnings",
    )
)
fig.add_hline(y=H_MAX, line_dash="dash", line_color=COLORS["copper"])
# 显示文字：距财报天数在公告日倒数至零，随后重置
fig.update_layout(
    height=420,
    title="Days-to-earnings counts down to zero at each announcement, then resets",
    showlegend=False,
)
# 显示文字：日期
fig.update_xaxes(title_text="Date")
# 显示文字：距下一次财报的交易日数（以 H_max 为上限）
fig.update_yaxes(title_text="Trading days to next earnings (capped at H_max)")
# 显示文字：约两年的锯齿折线图。纵轴为距下次财报的交易日数，接近顶部的琥珀色水平虚线表示上限。序列先沿上限走平，再斜直降至公告日的零值，到达时垂直跳回上限并重新开始。可见约间隔一个季度的八个下降段，最末一段到图的右端仍未走完。
show_plotly_with_alt(
    fig,
    (
        "A sawtooth line chart across roughly two years, with the vertical axis giving "
        "trading days to the next earnings announcement and a dashed amber horizontal "
        "line marking the cap near the top of the axis. The series rides flat along "
        "that cap, then falls in a straight diagonal to zero at each announcement, "
        "where it jumps vertically back to the cap and begins again. Eight such "
        "descents appear, spaced about a quarter apart, and the final one is still "
        "part-way down at the right edge."
    ),
)

# %% [markdown]
# **解读**：距事件时间是一个**状态变量**，可将交易日标注为不同距离区间，例如事件前 2 天、前 5 天、正常或很远。下游以此构造信号与状态的交互（根据状态考察信息系数的做法见 `06_robustness_sensitivity`）；本笔记本只展示编码。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# <a id="fundamentals"></a>
#
# ### 基本面
# - **价值**：账面市值比、盈利收益率、现金流收益率。
# - **质量**：ROE、ROA、应计比率。
# - **对齐**：使用 ASOF 关联，两张表均按 `[symbol, date]` 排序。
# - **教学简化**：市值近似值仅供教学使用。
#
# <a id="macro"></a>
#
# ### 宏观
# - **发布滞后**：为月度数据增加 30 天滞后。
# - **向前填充**：使用填充后的序列计算同比变动和 3 个月变动。
# - **命名**：滚动中位数 $\neq$ 百分位排名，命名时须准确区分。
# - **风险状态**：用 VIX 阈值划分波动率状态，根据信用利差水平判断信用状态。
#
# <a id="calendar"></a>
#
# ### 日历
# - **周期编码**：对月份、星期几和距事件时间使用 sin/cos 编码。（译注：英文小结将三者并列，但前文示例仅对月份和星期几使用 sin/cos 编码。距事件时间采用设有上限的倒计时，并按临近程度分箱。）
# - **阶段而非结果**：编码事件时点，不使用事件后实际发生的价格变动。
#
# <a id="key-patterns"></a>
#
# ### 关键模式
#
# | 特征类型 | 更新频率 | 对齐方式 | 用途 |
# |--------------|-------------|-----------|----------|
# | 基本面 | 每季度 | 按公告日作 ASOF 关联 | 因子信号 |
# | 宏观 | 每日／每月 | 向前填充并计入滞后 | 市场背景与状态 |
# | 日历 | 确定性 | 直接编码 | 季节性 |
#
# <a id="next-notebooks"></a>
#
# ### 后续笔记本
#
# - `05_feature_selection`：特征筛选与去重（§8.6）。
# - `06_robustness_sensitivity`：按市场状态进行条件分析，并考察交互作用（§8.6）。
