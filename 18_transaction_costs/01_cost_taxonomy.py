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
# <a id="cost-taxonomy-and-fee-schedules"></a>
#
# # 交易成本的分类与费率表
#
# **Docker 镜像**：`ml4t`
#
# 交易成本按交易场所采用的单位收取，例如每股几美分、每份合约几美元、以货币对本身报价的点差，或按名义金额的一定比例计费。本笔记本读取六个市场的日线和已公布费率表，先保留每项数据的原始计量单位，仅在有充分依据时进行换算。随后计算策略须赚取多少毛收益才能支付这些成本。
#
# 一个基点（bp）等于一个百分点的百分之一，本章几乎所有成本均以基点报价。例如，金额为 1,000,000 美元的订单，其 10 个基点等于 1,000 美元。
#
# **学习目标：**
# - 根据一个市场的日成交量及手头价格序列的实际含义，判断能否换算成每日美元成交额。
# - 阅读公开费率表，指出将费率换成可从收益中扣除的数字前，还需要哪些交易细节。
# - 分析一笔订单中佣金、点差与价格冲击哪一项最高，以及答案如何随订单规模变化。
# - 根据策略的交易频率和完成一轮交易的成本，计算仅为支付交易成本所需的年度毛收益率。
# - 把卖空股票的借券成本纳入同一盈亏平衡门槛。
#
# **对应章节：** 第 18 章，第 18.1 与 18.2 节。
#
# **前置条件：** 能够访问本例涉及的全部六套 OHLCV 数据以及各案例的 `config/setup.yaml` 文件。

# %%
# 中文说明
# 交易成本的分类与费率表：按正确的计量单位开展情景分析。
"""Cost taxonomy and fee schedules for unit-aware scenario analysis."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import yaml
from _cost_analysis import breakeven_alpha
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from data import (
    load_cme_futures,
    load_crypto_perps,
    load_etfs,
    load_fx_pairs,
    load_sp500_daily_bars,
    load_us_equities,
)
from utils.paths import REPO_ROOT, get_case_study_source_dir
from utils.style import COLORS, add_message_title, ml4t_palette, show_with_alt

# %% tags=["parameters"]
# 0 = all symbols
MAX_SYMBOLS = 0
SOURCE_CHECK_DATE = "2026-07-21"

# %% [markdown]
# <a id="1-liquidity-has-units"></a>
#
# ## 1. 流动性指标有计量单位
#
# 平均日成交量（ADV）指平均每天易手的单位数，计量单位因市场而异。股票按股数计，期货按合约数计，加密资产永续合约按基础资产数量计。本例所用的外汇数据记录的是价格更新次数，不反映实际成交量。只有当价格和成交量采用相符的成交口径时，才能用价格乘以成交量来估算美元成交额。股票和加密资产面板满足这一条件。期货也可以这样估算，但还要乘以合约的价格乘数。ETF 和外汇面板均不满足这一条件，因此分别按各自的原始单位报告，具体原因见下文相应小节。
#
# `MAX_SYMBOLS` 限定从每个面板读取的交易工具数量。工具按代码的字母顺序选取，因此选择不依赖于观测数据。设为 0 时会读取全部工具。若要缩短运行时间，可将其设为较小的正整数。


# %%
def limit_symbols(df: pl.DataFrame, symbol_col: str) -> pl.DataFrame:
    # 中文说明
    # 按字母顺序保留最前面的 MAX_SYMBOLS 个工具；若取值为 0，则全部保留。
    """Keep the alphabetically first MAX_SYMBOLS instruments, or all of them when it is 0."""
    if MAX_SYMBOLS <= 0:
        return df
    symbols = df.select(symbol_col).unique().sort(symbol_col).head(MAX_SYMBOLS)
    return df.join(symbols, on=symbol_col, how="semi")


# %% [markdown]
# <a id="daily-dollar-turnover-summary"></a>
#
# ### 日度美元成交额汇总
#
# 传给此辅助函数的每份输入本身已经是日频，且具有换算依据充分的美元成交额列。结果保留各自的观测窗口，便于读者看出哪些市场并非同期比较。


# %%
def summarize_dollar_turnover(
    df: pl.DataFrame,
    symbol_col: str,
    date_col: str,
    asset_class: str,
) -> pl.DataFrame:
    # 中文说明
    # 按交易工具汇总已计算好的日度美元成交额列。
    """Summarize a precomputed daily dollar-turnover column by instrument."""
    return (
        df.group_by(symbol_col)
        .agg(
            adv_usd=pl.col("daily_turnover_usd").mean(),
            coverage_start=pl.col(date_col).min().cast(pl.Date),
            coverage_end=pl.col(date_col).max().cast(pl.Date),
        )
        .rename({symbol_col: "symbol"})
        .with_columns(asset_class=pl.lit(asset_class))
        .select("symbol", "asset_class", "adv_usd", "coverage_start", "coverage_end")
    )


# %% [markdown]
# <a id="equity-dollar-turnover"></a>
#
# ### 股票美元成交额
#
# 每日成交股数乘以当日实际收盘价，可以近似估算日度美元成交额。这两个面板各自保留来源数据的观测窗口。

# %%
adv_records = []
for asset_class, frame in {
    "US Equities": limit_symbols(load_us_equities(), "symbol"),
    "S&P 500 Equities": limit_symbols(load_sp500_daily_bars(), "symbol"),
}.items():
    daily = frame.with_columns(daily_turnover_usd=pl.col("close") * pl.col("volume"))
    adv_records.append(summarize_dollar_turnover(daily, "symbol", "timestamp", asset_class))

# %% [markdown]
# <a id="crypto-daily-quote-turnover"></a>
#
# ### 加密资产每日计价货币成交额
#
# Binance 的成交量以基础资产数量计。加载器每天返回三根与资金费结算时点对齐的 K 线，因此在计算 ADV 前，先按 UTC 日期汇总以计价货币表示的成交额。

# %%
crypto = limit_symbols(load_crypto_perps(frequency="8h"), "symbol")
crypto_daily = (
    crypto.with_columns(
        activity_date=pl.col("timestamp").dt.date(),
        bar_turnover_usd=pl.col("close") * pl.col("volume"),
    )
    .group_by("symbol", "activity_date")
    .agg(daily_turnover_usd=pl.col("bar_turnover_usd").sum())
)
adv_records.append(
    summarize_dollar_turnover(
        crypto_daily,
        "symbol",
        "activity_date",
        "Crypto Perpetuals",
    )
)

# %% [markdown]
# <a id="cme-contract-notional-turnover"></a>
#
# ### CME 期货的合约名义成交额
#
# 期货成交量按合约份数计。将最小价格变动对应的金额除以最小价格变动幅度，得到价格乘数，口径与回测合约规格一致。

# %%
spec_path = REPO_ROOT / "data" / "futures" / "market" / "futures_specs.yaml"
product_specs = yaml.safe_load(spec_path.read_text())["products"]
multiplier_df = pl.DataFrame(
    [
        {
            "product": product,
            "price_multiplier": float(spec["tick_value"]) / float(spec["tick_size"]),
        }
        for product, spec in product_specs.items()
    ]
)

cme = limit_symbols(load_cme_futures(tenors=[0]), "product").join(
    multiplier_df,
    on="product",
    how="left",
)
missing_multipliers = cme.filter(pl.col("price_multiplier").is_null())["product"].unique().to_list()
if missing_multipliers:
    raise ValueError(f"Missing CME multipliers for: {sorted(missing_multipliers)}")

cme = cme.with_columns(
    daily_turnover_usd=pl.col("volume") * pl.col("raw_close") * pl.col("price_multiplier")
)
adv_records.append(summarize_dollar_turnover(cme, "product", "session_date", "CME Futures"))

all_adv = pl.concat(adv_records)

# %% [markdown]
# <a id="etf-share-activity"></a>
#
# ### ETF 的股份成交活动
#
# Yahoo 提供复权 OHLC 和实际观测到的成交股数。缺少原始历史收盘价或复权因子时，相乘无法还原当时的实际名义成交额。因此 ETF 活跃度仍用每日成交股数表示。

# %%
etfs = limit_symbols(load_etfs(), "symbol")
etf_activity = (
    etfs.group_by("symbol")
    .agg(
        mean_daily_shares=pl.col("volume").mean(),
        coverage_start=pl.col("timestamp").min().cast(pl.Date),
        coverage_end=pl.col("timestamp").max().cast(pl.Date),
    )
    .sort("mean_daily_shares", descending=True)
)
etf_activity

# %% [markdown]
# <a id="fx-tick-activity"></a>
#
# ### 外汇报价更新活动
#
# OANDA 的“日成交量”统计价格更新次数，不是成交的货币金额。它可以描述这份数据中的活跃程度，但不能与美元 ADV 共用一条轴。

# %%
fx = limit_symbols(load_fx_pairs(frequency="daily"), "symbol")
fx_activity = (
    fx.group_by("symbol")
    .agg(
        mean_daily_ticks=pl.col("volume").mean(),
        coverage_start=pl.col("timestamp").min().cast(pl.Date),
        coverage_end=pl.col("timestamp").max().cast(pl.Date),
    )
    .sort("mean_daily_ticks", descending=True)
)
fx_activity

# %% [markdown]
# <a id="comparable-dollar-turnover-summary"></a>
#
# ### 可比的美元成交额汇总

# %%
adv_summary = (
    all_adv.group_by("asset_class")
    .agg(
        n_symbols=pl.col("symbol").n_unique(),
        median_adv_usd=pl.col("adv_usd").median(),
        p25_adv_usd=pl.col("adv_usd").quantile(0.25),
        p75_adv_usd=pl.col("adv_usd").quantile(0.75),
        coverage_start=pl.col("coverage_start").min(),
        coverage_end=pl.col("coverage_end").max(),
    )
    .sort("median_adv_usd", descending=True)
)
adv_summary

# %% [markdown]
# <a id="dollar-turnover-distribution"></a>
#
# ### 美元成交额分布

# %%
adv_pd = all_adv.filter(pl.col("adv_usd") > 0).to_pandas()
adv_pd["log_adv_usd"] = np.log10(adv_pd["adv_usd"])

order = (
    all_adv.group_by("asset_class")
    .agg(pl.col("adv_usd").median())
    .sort("adv_usd", descending=True)["asset_class"]
    .to_list()
)

fig, ax = plt.subplots(figsize=(9, 5.5))
sns.violinplot(
    data=adv_pd,
    x="asset_class",
    y="log_adv_usd",
    order=order,
    ax=ax,
    inner="quartile",
    cut=0,
    color=COLORS["blue"],
)
# 显示文字：平均日美元成交额（美元，取以 10 为底的对数）
ax.set_ylabel("Average daily dollar turnover (log₁₀ USD)")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=15)
for label in ax.get_xticklabels():
    label.set_horizontalalignment("right")

for val, label in [(6, "$1M"), (7, "$10M"), (8, "$100M"), (9, "$1B")]:
    ax.axhline(val, color=COLORS["neutral"], linestyle=":", alpha=0.3)
    ax.text(len(order) - 0.5, val + 0.05, label, fontsize=8, alpha=0.5)

# 显示文字：各市场的平均日美元成交额
# 显示文字：各工具的平均日成交额；分布采用对数刻度
# 显示文字：ML4T 数据集；各市场保留自身来源的覆盖窗口
add_message_title(
    ax,
    "Average daily dollar turnover by market",
    subtitle="Instrument-level mean daily turnover; distributions shown on a log scale",
    source="ML4T datasets; each market retains its source coverage window",
)
# 显示文字：小提琴图按市场展示各工具平均日美元成交额的分布，采用对数刻度。CME 期货分布位置最高且最集中，美国股票位置最低，分布也远比其他市场宽；中间几个市场有大量重叠。
show_with_alt(
    fig,
    "Violin plots of average daily dollar turnover per instrument, one violin per market, on "
    "a log scale. CME futures sit highest and tightest, US equities lowest and by far the "
    "widest; the markets in between overlap heavily.",
)

# %% tags=["results"]
highest_turnover_market = adv_summary.row(0, named=True)
# 显示文字：**读图：** 在本样本中，`{highest_turnover_market['asset_class']}` 的日均美元成交额中位数最高。由于覆盖日期从 `{adv_summary['coverage_start'].min()}` 延伸到 `{adv_summary['coverage_end'].max()}`，这个比较仅用于描述，不能估出策略容量。ETF 单独报告，因为复权价格与观测成交股数配对无法还原历史名义成交额；外汇也单独报告，因为报价更新次数无法换算为美元名义金额。
display(
    Markdown(
        f"**Reading the chart:** {highest_turnover_market['asset_class']} has the highest "
        f"median daily dollar turnover in this sample. The comparison is descriptive, not a "
        f"capacity estimate, because coverage ranges from "
        f"{adv_summary['coverage_start'].min()} to {adv_summary['coverage_end'].max()}. "
        "ETFs remain separate because adjusted prices cannot be paired with observed share "
        "volume for historical notional; FX remains separate because tick volume has no "
        "dollar-notional conversion."
    )
)

# %% [markdown]
# <a id="2-exchange-fee-schedules"></a>
#
# ## 2. 交易所费率表
#
# 费用使用不同的计费基数。股票按股收取，期货和期权按合约收取，外汇通过浮动点差收费，加密资产按名义成交额计费。表格保留这些原始单位，并区分有来源可查的费率与案例研究假设值。

# %% [markdown]
# <a id="one-row-per-published-rate"></a>
#
# ### 每行对应一项公开费率
#
# 每行记录交易场所、费率适用的工具、场所公布的费率原文、该数字的确定程度及来源。费率按文本保存，以免误把每股收费与每合约收费相加。


# %%
def fee_evidence_row(
    venue: str,
    instrument: str,
    rate: str,
    status: str,
    source: str,
) -> dict:
    # 中文说明
    # 生成一条附来源日期的费率记录，保留其收费单位。
    """Create one source-dated fee row without coercing its charging unit."""
    return {
        "venue": venue,
        "instrument": instrument,
        "rate": rate,
        "status": status,
        "source": source,
    }


# %%
fee_source_urls = {
    "IBKR stocks": "https://www.interactivebrokers.com/en/pricing/commissions-stocks.php",
    "IBKR commissions": "https://www.interactivebrokers.com/en/pricing/commissions-home.php?menu=A",
    "NFA assessment FAQ": "https://www.nfa.futures.org/faqs/members/nfa-assessment-fees.html",
    "CME fee finder": "https://www.cmegroup.com/company/clearing-fees/fee-finder.html",
    "OANDA pricing": "https://www.oanda.com/us-en/trading/our-pricing/",
    "crypto setup.yaml": "case_studies/crypto_perps_funding/config/setup.yaml",
}

# %% [markdown]
# 最初几行的数值均可在注明日期的官方费率表中明确查到。

# %%
fee_rows = [
    fee_evidence_row(
        "IBKR", "US stocks, Pro Tiered first tier", "USD 0.0035/share", "official", "IBKR stocks"
    ),
    fee_evidence_row("IBKR", "US stocks, Pro Fixed", "USD 0.005/share", "official", "IBKR stocks"),
    fee_evidence_row(
        "IBKR", "US options, Pro Fixed", "USD 0.65/contract", "official", "IBKR commissions"
    ),
    fee_evidence_row(
        "NFA",
        "Futures assessment",
        "USD 0.01/contract/side",
        "effective 2026-07-01",
        "NFA assessment FAQ",
    ),
]

# %% [markdown]
# 浮动费率保留原有适用条件。Binance 的公开费率页因账户而异，所以此处仍将其列为案例假设。

# %%
fee_rows.extend(
    [
        fee_evidence_row(
            "CME",
            "Futures exchange fee",
            "Product and account specific",
            "official fee finder",
            "CME fee finder",
        ),
        fee_evidence_row(
            "OANDA",
            "Spot FX spread-only plan",
            "Pair- and market-dependent",
            "official description",
            "OANDA pricing",
        ),
        fee_evidence_row(
            "Binance USDT-M",
            "Perpetual taker example",
            "Account-tier dependent; see case-study configuration",
            "case-study assumption",
            "crypto setup.yaml",
        ),
    ]
)
fee_schedule_df = pl.DataFrame(fee_rows).with_columns(
    source_url=pl.col("source").replace_strict(fee_source_urls),
    source_checked=pl.lit(SOURCE_CHECK_DATE),
)
fee_schedule_df

# %% [markdown]
# **解读：** 仅知订单的美元金额，不足以将这些费率放到同一尺度。按股收费必须知道股价，才能换算为名义金额的比例。按合约收费需要知道期货价格或期权权利金，以及合约乘数。外汇方案通过点差收费，所以需要当时实际报价的点差；加密资产的费率则取决于账户的收费等级。这些都是具体交易的细节，下一节通过列出有明确名称的情景补足它们。

# %% [markdown]
# <a id="3-which-cost-component-is-largest"></a>
#
# ## 3. 哪项成本最大？
#
# 订单成本有三部分。**佣金**是经纪商与场所收取的费用。**买卖价差**是当下最高买价与最低卖价之差，立即成交的订单通常付出其中的一半。**价格冲击**是订单消耗挂单流动性、进而使价格发生的变化；与前两项不同，冲击率会随订单规模增加。
#
# 下文的每个市场情景固定五个参数：以基点表示的佣金与半价差、市场日波动率 `sigma`、平均日美元成交额 `adv_usd`，以及为冲击模型定标的系数 `impact_eta`。这里采用整数或便于理解的近似值，以覆盖这些市场可能处于的范围，并非对上文载入数据拟合的估计。本节答案只对列出的参数成立。

# %%
cost_params = {
    "ETFs": {
        "commission_bps": 1.0,
        "spread_bps": 3.0,
        "impact_eta": 0.05,
        "sigma": 0.015,
        "adv_usd": 5e8,
    },
    "Crypto Perps": {
        "commission_bps": 4.0,
        "spread_bps": 2.0,
        "impact_eta": 0.03,
        "sigma": 0.04,
        "adv_usd": 1e9,
    },
    "CME Futures": {
        "commission_bps": 1.5,
        "spread_bps": 1.5,
        "impact_eta": 0.04,
        "sigma": 0.01,
        "adv_usd": 2e9,
    },
    "FX Pairs": {
        "commission_bps": 0.0,
        "spread_bps": 2.0,
        "impact_eta": 0.02,
        "sigma": 0.005,
        "adv_usd": 5e9,
    },
}

# %% [markdown]
# 股票情景沿用同一组演示性参数网格。

# %%
cost_params |= {
    "S&P 500": {
        "commission_bps": 1.0,
        "spread_bps": 2.0,
        "impact_eta": 0.05,
        "sigma": 0.015,
        "adv_usd": 1e8,
    },
    "US Equities": {
        "commission_bps": 1.0,
        "spread_bps": 8.0,
        "impact_eta": 0.10,
        "sigma": 0.025,
        "adv_usd": 5e6,
    },
}

scenario_df = pl.DataFrame(
    [{"asset_class": asset, **params} for asset, params in cost_params.items()]
).sort("asset_class")
scenario_df

# %% [markdown]
# <a id="component-calculator"></a>
#
# ### 成本分项计算器
#
# 在本模型中，单位名义金额的佣金与点差不随下单规模而变，因此直接按列出的费率计算，冲击则与订单规模有关。第 18.4 节推导、并由 `03_market_impact_calibration` 在数据上拟合的平方根规律指出，订单导致的价格变动随该订单占日成交量比例的平方根增加：
#
# $$\text{impact} = \eta \, \sigma \sqrt{\frac{Q}{\text{ADV}}}$$
#
# 其中 $Q$ 为订单美元金额，ADV 为平均日美元成交额，$\sigma$ 为日波动率。将结果乘以 10,000 即可换算为基点。这个平方根正是“哪一项成本最大”的答案会随规模改变的原因：订单规模翻倍，冲击不会翻倍；但规模扩大一百倍，每成交一美元所承受的冲击仍会增加到十倍。


# %%
def cost_components(size: float, params: dict) -> dict:
    # 中文说明
    # 以基点计算佣金、点差与平方根模型的价格冲击。
    """Compute commission, spread, and square-root impact in basis points."""
    participation = size / params["adv_usd"]
    impact = params["impact_eta"] * params["sigma"] * np.sqrt(participation) * 10_000
    return {
        "Commission": params["commission_bps"],
        "Spread": params["spread_bps"],
        "Impact": impact,
    }


# %%
def dominant_component_label(costs: dict[str, float]) -> str:
    # 中文说明
    # 返回最大成本项的名称，若并列则列出全部并列项。
    """Name the largest component or all components tied for largest."""
    largest = max(costs.values())
    leaders = [name for name, value in costs.items() if np.isclose(value, largest)]
    return " + ".join(leaders)


# %% [markdown]
# <a id="map-the-dominant-cost-component-by-trade-size"></a>
#
# ### 按交易规模标出主导成本

# %%
dominance_rows = []
size_labels = ["$10K", "$100K", "$1M", "$10M", "$100M"]
size_values = [1e4, 1e5, 1e6, 1e7, 1e8]

for asset, params in cost_params.items():
    for size, label in zip(size_values, size_labels, strict=False):
        costs = cost_components(size, params)
        dominant = dominant_component_label(costs)
        total = sum(costs.values())

        dominance_rows.append(
            {
                "asset_class": asset,
                "trade_size": label,
                "trade_size_usd": size,
                "dominant": dominant,
                "total_bps": total,
            }
        )

dominance = pl.DataFrame(dominance_rows)

# %% [markdown]
# <a id="dominance-map-and-crossover-sizes"></a>
#
# ### 主导成本分布与临界交易规模
#
# 单元格颜色表示哪项成本最高，或是否恰好并列。标注另给出总单边成本作为参照。如此可将“哪项最高”与“合计有多高”区分开。

# %%
component_codes = {"Commission": 0, "Spread": 1, "Impact": 2, "Commission + Spread": 3}
dominance = dominance.with_columns(
    component_code=pl.col("dominant").replace_strict(component_codes, return_dtype=pl.Int8)
)
dom_pivot = dominance.pivot(on="trade_size", index="asset_class", values="component_code")
col_order = ["asset_class"] + size_labels
dom_pivot = dom_pivot.select([c for c in col_order if c in dom_pivot.columns])

data = dom_pivot.drop("asset_class").to_numpy()
asset_names = dom_pivot["asset_class"].to_list()
total_lookup = {
    (row["asset_class"], row["trade_size"]): row["total_bps"]
    for row in dominance.iter_rows(named=True)
}

# %% [markdown]
# 图表使用 ML4T 共用配色，分别对应三种成本项和并列类别。

# %%
fig, ax = plt.subplots()
dominance_cmap = ListedColormap(
    [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["neutral"]]
)
im = ax.imshow(data, cmap=dominance_cmap, aspect="auto", vmin=-0.5, vmax=3.5)
ax.set_xticks(range(len(size_labels)))
ax.set_xticklabels(size_labels)
ax.set_yticks(range(len(asset_names)))
ax.set_yticklabels(asset_names)
# 显示文字：交易规模
ax.set_xlabel("Trade Size")

for i in range(len(asset_names)):
    for j in range(len(size_labels)):
        total_bps = total_lookup[(asset_names[i], size_labels[j])]
        text_color = "white" if data[i, j] in (0, 2, 3) else COLORS["blue"]
        ax.text(j, i, f"{total_bps:.1f}", ha="center", va="center", color=text_color)

colorbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3])
# 显示文字：买卖价差
# 显示文字：佣金与价差并列
colorbar.ax.set_yticklabels(["Commission", "Spread", "Impact", "Commission + Spread"])
# 显示文字：按市场与交易规模列示的最大成本项与单边成本合计
# 显示文字：颜色表示最大的成本项或并列情况，标签给出单边总成本（基点）
# 显示文字：采用上方演示参数与平方根冲击模型
add_message_title(
    ax,
    "Largest cost component and total one-way cost by market and trade size",
    subtitle="Color shows the largest component or tie; labels show total one-way cost in bps",
    source="Illustrative parameters displayed above; square-root impact model",
)
# 显示文字：网格按市场与交易规模排列，每格按占主导的成本项着色，并标明单边总成本的基点数。所有市场在小额交易下都由佣金或价差主导。三个市场在最大规模时由冲击主导；流动性最弱那一行的合计成本上升最快。
show_with_alt(
    fig,
    "A grid of markets by trade size, each cell colored by whichever cost component is "
    "largest and labelled with the total one-way cost in basis points. Commission or spread "
    "dominates the small sizes everywhere; impact takes the largest sizes in three of the "
    "markets, and the labelled totals climb fastest along the least liquid row.",
)

# %% [markdown]
# 求解模型冲击等于两项固定成本中较大者时的订单规模，可得冲击开始占优的临界值。若临界值位于显示范围之外，便能解释为什么有些行在全图始终保持同一颜色。

# %%
crossover_rows = []
for asset, params in cost_params.items():
    fixed_component = max(params["commission_bps"], params["spread_bps"])
    impact_scale = params["impact_eta"] * params["sigma"] * 10_000
    crossover_usd = params["adv_usd"] * (fixed_component / impact_scale) ** 2
    crossover_rows.append(
        {
            "asset_class": asset,
            "largest_fixed_component_bps": fixed_component,
            "impact_crossover_usd": crossover_usd,
        }
    )

crossover_df = pl.DataFrame(crossover_rows).sort("impact_crossover_usd")
crossover_df

# %% tags=["results"]
million_dominance = dominance.filter(pl.col("trade_size_usd") == 1_000_000).sort("asset_class")
million_reading = ", ".join(
    f"{row['asset_class']}: {row['dominant'].lower()}"
    for row in million_dominance.iter_rows(named=True)
)
# 显示文字：**在所设条件下解读：** 在 1 百万美元的交易规模下，各市场的最大成本项分别为 `{million_reading}`。这些结论由所展示的假设推得，不能作为适用于每个场所或工具的经验结论。
display(
    Markdown(
        f"**Conditional reading:** At the $1 million scenario size, the largest components are "
        f"{million_reading}. These results follow from the displayed assumptions; they are not "
        "empirical claims about every venue or instrument."
    )
)

# %% [markdown]
# <a id="4-case-study-cost-assumptions"></a>
#
# ## 4. 各案例的成本假设
#
# 本书每个案例都在自身的 `config/setup.yaml` 中记录成本假设，且均按相应市场实际收费的单位表示。下文读取全部九份配置，指出哪些已经提供基点费率（本书其他回测直接扣除的单位），哪些还需要价格、乘数或实际点差才能换算。

# %%
CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]

setup_data = {}
for cs_id in CASE_STUDIES:
    setup_path = get_case_study_source_dir(cs_id) / "config" / "setup.yaml"
    if not setup_path.exists():
        continue
    setup_data[cs_id] = yaml.safe_load(setup_path.read_text())

missing_setups = sorted(set(CASE_STUDIES) - set(setup_data))
if missing_setups:
    raise FileNotFoundError(f"Missing case-study setup files: {missing_setups}")
if len(setup_data) != len(CASE_STUDIES):
    raise ValueError("Case-study setup IDs are not unique")

# 显示文字：已加载的成本配置：`{len(setup_data)}`／`{len(CASE_STUDIES)}`
print(f"Loaded cost configurations: {len(setup_data)}/{len(CASE_STUDIES)}")

# %% [markdown]
# <a id="reading-each-configurations-cost-unit"></a>
#
# ### 读取各项配置的成本单位
#
# 下方函数检查一个 `costs:` 配置块，列出其成本单位。如果已经给出基点值，就列出该值；否则说明还缺少哪项交易细节。


# %%
def cost_schema_row(cs_id: str, setup: dict) -> dict:
    # 中文说明
    # 说明一个案例的成本字段结构，避免凭空推定统一单位下的数值。
    """Describe a case-study cost schema without inventing a common-unit value."""
    costs = setup.get("costs", {})
    if "round_trip_cost_bps" in costs:
        classification = (
            "round-trip bps",
            float(costs["round_trip_cost_bps"]),
            "direct configuration value",
        )
    elif "fee_schedule" in costs and "taker_bps" in costs["fee_schedule"]:
        classification = (
            "bps per side",
            float(costs["fee_schedule"]["taker_bps"]),
            "one-way taker scenario",
        )
    elif "per_share" in costs:
        classification = ("USD per share plus spread", None, "needs price and turnover")
    elif "commission_per_contract" in costs:
        classification = ("USD per contract plus ticks", None, "needs contract details")
    elif "spread_bps" in costs:
        classification = ("pair-specific spread range", None, "needs observed spread")
    elif "per_leg_cost_bps_range" in costs:
        classification = ("per-leg bps range", None, "no selected scenario")
    else:
        classification = ("component-specific", None, "needs trade details")

    native_unit, comparable_value, comparison_status = classification
    components = costs.get("components", [])
    component_names = list(components) if isinstance(components, dict) else components
    return {
        "case_study": cs_id,
        "cost_class": costs.get("class", "unspecified"),
        "components": ", ".join(component_names),
        "native_unit": native_unit,
        "configured_bps": comparable_value,
        "comparison_status": comparison_status,
    }


# %%
cost_schema_df = pl.DataFrame([cost_schema_row(cs_id, setup_data[cs_id]) for cs_id in CASE_STUDIES])
cost_schema_df

# %% [markdown]
# **解读：** 只有配置已明确给出基点数时才填写 `configured_bps` 列。其余各行指出缺失信息，本章后续笔记本将加以估计：`02_spread_estimation` 衡量外汇和股票所需的点差，`03_market_impact_calibration` 拟合将订单规模换成成本的价格冲击系数。

# %% [markdown]
# <a id="5-breakeven-alpha-analysis"></a>
#
# ## 5. 盈亏平衡所需的阿尔法
#
# 盈亏平衡阿尔法是抵消成本所需的毛收益率。把年度名义成交额换手倍数定义为年内成交的美元总额除以组合平均资本。对于以每成交一美元表示的单边成本：
#
# $$\alpha_{\text{breakeven}} =
# \text{annual traded-notional turnover}
# \times \frac{\text{one-way cost in bps}}{10{,}000}$$
#
# 下面网格的两个输入均直接取自情景，而非从某个具体策略实测。因此结果是具有对应换手与成本的策略要跨过的门槛，不是对任何特定策略的估计。

# %%
annual_turnover_grid = [1, 3, 6, 12, 24, 60]
one_way_cost_grid = [1, 3, 5, 10, 20]
breakeven_rows = [
    {
        "annual_traded_notional": turnover,
        "one_way_cost_bps": cost_bps,
        "breakeven_alpha_pct": breakeven_alpha(turnover, cost_bps) * 100,
    }
    for turnover in annual_turnover_grid
    for cost_bps in one_way_cost_grid
]
breakeven_df = pl.DataFrame(breakeven_rows)
breakeven_df

# %% [markdown]
# <a id="breakeven-sensitivity-map"></a>
#
# ### 盈亏平衡的敏感性图
#
# 每个单元格的标注都由坐标轴上显示的换手与成本计算得出。

# %%
be_pivot = breakeven_df.pivot(
    on="one_way_cost_bps",
    index="annual_traded_notional",
    values="breakeven_alpha_pct",
).sort("annual_traded_notional")
be_data = be_pivot.drop("annual_traded_notional").to_numpy()
turnover_labels = be_pivot["annual_traded_notional"].to_list()
cost_labels = [int(column) for column in be_pivot.columns[1:]]

fig, ax = plt.subplots()
cost_cmap = LinearSegmentedColormap.from_list(
    "ml4t_cost",
    [COLORS["silver_muted"], COLORS["amber"], COLORS["copper"]],
)
im = ax.imshow(be_data, cmap=cost_cmap, aspect="auto")
ax.set_xticks(range(len(cost_labels)), labels=cost_labels)
ax.set_yticks(range(len(turnover_labels)), labels=turnover_labels)
# 显示文字：每成交一美元的单边成本（基点）
ax.set_xlabel("One-way cost per dollar traded (bps)")
# 显示文字：年度名义成交额／平均资本（倍）
ax.set_ylabel("Annual traded notional / average capital (x)")
for row_idx in range(len(turnover_labels)):
    for col_idx in range(len(cost_labels)):
        ax.text(col_idx, row_idx, f"{be_data[row_idx, col_idx]:.2f}%", ha="center", va="center")

# 显示文字：盈亏平衡的年度阿尔法（%）
fig.colorbar(im, ax=ax, label="Breakeven annual alpha (%)")
# 显示文字：不同换手与单边成本下，盈亏平衡所需的年度毛阿尔法
# 显示文字：在明确的换手与成本情景下，盈亏平衡所需的毛阿尔法
# 显示文字：按上文盈亏平衡公式计算的情景网格
add_message_title(
    ax,
    "Breakeven gross annual alpha by turnover and one-way cost",
    subtitle="Breakeven gross alpha under explicit turnover and cost scenarios",
    source="Scenario grid computed from the breakeven formula above",
)
# 显示文字：网格按年度换手和单边成本展开，每格标出盈亏平衡所需的年度毛收益率。从网格的一端到另一端，门槛从不足百分之一升至两位数百分比。
show_with_alt(
    fig,
    "A grid of annual turnover by one-way cost, each cell labelled with the gross annual return needed to break even. The requirement rises from a fraction of a percent to double digits across the grid.",
)

# %% tags=["results"]
example_turnover = 12
example_cost_bps = 5
example_breakeven = breakeven_df.filter(
    (pl.col("annual_traded_notional") == example_turnover)
    & (pl.col("one_way_cost_bps") == example_cost_bps)
)["breakeven_alpha_pct"].item()
# 显示文字：**敏感性解读：** 如果每年名义成交额为平均资本的 `{example_turnover}` 倍，每成交一美元耗费 `{example_cost_bps}` 个基点，单为抵消交易成本就需要 `{example_breakeven:.2f}`% 的年度毛阿尔法。对于自己的策略，应从实际成交记录读取换手倍数，并用针对相应市场校准过的模型估计成本。
display(
    Markdown(
        f"**Sensitivity reading:** Trading {example_turnover} times average capital per year at "
        f"{example_cost_bps} bps per dollar requires {example_breakeven:.2f}% annual gross alpha "
        "just to cover transaction costs. For your own strategy, read the turnover off its "
        "realized fills and the cost off a model calibrated to the market it trades."
    )
)

# %% [markdown]
# <a id="6-borrow-costs-for-long-short-strategies"></a>
#
# ## 6. 多空策略的借券成本
#
# 卖空股票前需要先借入，出借方会在持仓未平期间持续收费。费用按借入证券市值的年费率报价，因此是一项随持有时间累积的费用，只对组合的空头部分收取。易于借入的大盘股每年可能只需几十个基点，难以取得券源的股票可达几个百分点。费率也会随需求变化，所以下方曲线覆盖一组情景，并不估计单一费率。
#
# 每条曲线都保持组合设定固定，只改变借券费率。横轴毛阿尔法表示扣除任何成本之前的收益，纵轴表示扣除交易成本和借券成本后剩余多少。下方参数分别说明每个固定量决定了什么。

# %%
borrow_rate_scenarios = [40, 100, 200, 500, 1000]
short_allocation = 0.50
annual_traded_notional = 3.6
one_way_trading_cost_bps = 20
trading_cost_drag_bps = annual_traded_notional * one_way_trading_cost_bps
gross_alphas = np.linspace(0, 700, 120)

# 显示文字：空头占资本的 `{short_allocation:.0%}`，借券费只对这一部分收取。
# 年度名义成交额为资本的 `{annual_traded_notional}` 倍，单边成本 `{one_way_trading_cost_bps}` 个基点，对应全年交易成本 `{trading_cost_drag_bps:.0f}` 个基点。
# 借券情景费率：按借入金额每年 `{borrow_rate_scenarios}` 个基点
print(
    f"Short side {short_allocation:.0%} of capital - borrow is charged on this half only\n"
    f"Trades {annual_traded_notional}x capital per year at {one_way_trading_cost_bps} bps "
    f"one way, so trading costs {trading_cost_drag_bps:.0f} bps per year\n"
    f"Borrow rates spanned: {borrow_rate_scenarios} bps per year on the amount borrowed"
)

fig, ax = plt.subplots()
for borrow_bps, color in zip(
    borrow_rate_scenarios,
    ml4t_palette(len(borrow_rate_scenarios), categorical=True),
    strict=True,
):
    net_alpha = gross_alphas - trading_cost_drag_bps - borrow_bps * short_allocation
    # 显示文字：借券费率：每年 `{borrow_bps}` 个基点
    ax.plot(gross_alphas, net_alpha, color=color, label=f"Borrow: {borrow_bps} bps/year")

ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
# 显示文字：毛阿尔法（基点／年）
ax.set_xlabel("Gross Alpha (bps/year)")
# 显示文字：净阿尔法（基点／年）
ax.set_ylabel("Net Alpha (bps/year)")
ax.legend(loc="upper left")
# 显示文字：净阿尔法与毛阿尔法的关系，每条线对应一种借券费率
# 显示文字：已扣除交易成本及组合空头部分产生的借券费
# 显示文字：借券费率情景与组合假设见上文，未使用市场抽样值
add_message_title(
    ax,
    "Net alpha against gross alpha, one line per borrow rate",
    subtitle="Net of trading-cost drag and of borrow charged on the short half of the book",
    source="Borrow-rate scenarios and portfolio assumptions stated above; not a market sample",
)

# 显示文字：五条线展示毛阿尔法与净阿尔法的关系，每种借券费率一条。所有线平行并向下平移；借券费率越高，净阿尔法越过零时所需的毛阿尔法越高。
show_with_alt(
    fig,
    "Five lines of net alpha against gross alpha, one per borrow rate. All are parallel and shifted down; higher borrow rates cross zero at higher gross alpha.",
)

# %% tags=["results"]
example_gross_alpha_bps = 200
low_borrow_bps = borrow_rate_scenarios[0]
high_borrow_bps = borrow_rate_scenarios[2]
low_borrow_net = example_gross_alpha_bps - trading_cost_drag_bps - low_borrow_bps * short_allocation
high_borrow_net = (
    example_gross_alpha_bps - trading_cost_drag_bps - high_borrow_bps * short_allocation
)
# 显示文字：**情景解读：** 若毛阿尔法为 `{example_gross_alpha_bps}` 个基点，借券费率为 `{low_borrow_bps}` 个基点时，模型给出的净阿尔法为 `{low_borrow_net:.0f}` 个基点；借券费率为 `{high_borrow_bps}` 个基点时，净阿尔法为 `{high_borrow_net:.0f}` 个基点。借券费按证券逐日收取，在获得具体卖空标的实际借券报价之前，此类组合层面费率仅为占位假设。
display(
    Markdown(
        f"**Scenario reading:** At {example_gross_alpha_bps} bps gross alpha, the modeled net "
        f"alpha is {low_borrow_net:.0f} bps with a {low_borrow_bps} bps borrow rate and "
        f"{high_borrow_net:.0f} bps with a {high_borrow_bps} bps rate. Borrow is charged per "
        "security and per day, so a portfolio-level rate like these is a placeholder until the "
        "actual borrow quotes for the names being shorted are in hand."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **先确认计费基数，再换算。** 每股费用必须知道股价，才可换算为名义金额的比例；每合约费用需要价格与合约乘数。应把实际交易细节写明，而非默认一个典型值，因为整个成本估计都会建立在这个值上。
#
# 2. **只有价格和成交量对应同一交易口径时才能相乘。** 成交股数乘以实际收盘价可估算美元成交额。用股数乘经拆股和股息调整的收盘价不能还原当时成交额，更不能将价格更新次数换成美元。在把成交额当作可比较的数字之前，应先核对手头的价格序列究竟衡量什么。
#
# 3. **按实际打算交易的规模判断哪项成本主导。** 每成交一美元的佣金与点差在模型中保持不变，冲击率却随规模上升，因此主导项会发生转换。求出冲击超过较大固定成本项时的订单规模，再看自己的订单位于临界点哪一侧。
#
# 4. **单笔成本乘以换手倍数，得到年度毛收益门槛。** 如果资本每年周转多次，单笔看似很小的费率也会累积成策略在获取任何净收益前必须先赚到的回报。
#
# 5. **借券与交易成本分别计费。** 借券费按持仓时间累积且只针对空头，并不随换手同比例变化，不能简单折成每笔交易的固定费率。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 六个面板的覆盖日期不同，因此美元成交额比较混合了不同观测窗口。看似更活跃的市场也可能只是恰好观察在更繁忙的时期。
# - 费率表记载的是某一日期公布的费率，收费方案会变化，具体账户达到的费率等级也会改变实际收费。
# - 第 3、5、6 节的情景参数均为方便说明的近似值，并非对这些数据集拟合的结果。它们规定答案的变化形式，不能确定实际幅度。
# - 冲击模型假定在大约一天内以恒定速率执行订单。更快执行时，成本会高于平方根规律所示，`05_almgren_chriss_optimal_execution` 明确展示这一点。
#
# **下一步**：`02_spread_estimation` 根据日线估计点差，`03_market_impact_calibration` 拟合上方使用的冲击系数。
#
# **教材**：第 18 章，第 18.1 与 18.2 节。
