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
# <a id="market-impact-scenarios-and-capacity-analysis"></a>
#
# # 市场冲击情景与策略容量分析
#
# **Docker 镜像**：`ml4t`
#
# **市场冲击**是订单自身造成的交易成本。买单消耗订单簿上已有的卖单，最后一股的成交价就可能劣于第一股。与佣金和价差不同，单位成交金额的冲击随订单规模增加，这决定策略在自身交易吃掉优势之前能管理多少资金，即策略的**容量**。
#
# 标准模型认为，冲击随**参与率**的平方根增加，参与率指订单占日成交量的比例。本笔记本列出模型，说明校准其系数究竟需要什么，再考察市场分钟数据能让我们接近校准到什么程度。然后分析日内哪些时段有足够的交易量可供执行，最后对具备足够数据的市场用模型计算容量。
#
# **学习目标：**
# - 写出平方根冲击模型，解释各输入，并区分哪些可以从市场数据读取、哪些需要自己的成交记录。
# - 衡量一分钟内价格相对于交易方向如何变化，说明为何这种测量不足以确定价格变动由交易造成。
# - 解读横截面估计的斜率时，同时考虑点估计与不确定性。
# - 阅读日内成交量分布，解释它对固定规模订单的含义。
# - 计算在市场冲击耗尽给定毛收益前策略能管理多少资本，并列出该容量所依赖的全部假设。
#
# **对应章节：** 第 18 章，第 18.3、18.4 与 18.8 节。
#
# **前置条件：** 能够访问六个市场面板、VIX 及含逐笔价格方向分类成交量字段的授权纳斯达克 100 分钟线。

# %%
# 中文说明
# 使用一致的计量单位分析市场冲击情景与策略容量。
"""Unit-aware market-impact scenarios and capacity analysis."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from _cost_analysis import (
    compute_adv,
    estimate_kyle_lambda,
)
from IPython.display import Markdown, display

from data import (
    load_cme_futures,
    load_crypto_perps,
    load_etfs,
    load_fx_pairs,
    load_macro,
    load_nasdaq100_bars,
    load_sp500_daily_bars,
)
from utils.paths import REPO_ROOT
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 50
SEED = 42
NQ100_SYMBOLS = 100
NQ100_START_DATE = "2021-10-01"
NQ100_END_DATE = "2021-12-31"
VOL_WINDOW = 20
ADV_WINDOW = 20
GROSS_ALPHA_BPS = 50
TURNOVER_PER_REBALANCE = 0.30
MAX_FEASIBLE_PARTICIPATION = 0.20
MODEL_REFERENCE_PARTICIPATION = 0.01
PLOT_CLIP_QUANTILE = 0.005

# %%
set_global_seeds(SEED)


# %% [markdown]
# 各项设置的作用如下：
#
# - `MAX_SYMBOLS` 限定各描述性面板纳入的工具数量，`NQ100_SYMBOLS` 限定分钟样本的证券数。`NQ100_START_DATE` 与 `NQ100_END_DATE` 将分钟数据限定为一个季度，使这份授权数据可以在合理时间内读完。
# - `VOL_WINDOW` 与 `ADV_WINDOW` 均取 20 个交易日，因此波动率和平均日成交量均按约一个交易月衡量。这两个窗口决定冲击模型的输入多快响应市场环境变化。
# - `GROSS_ALPHA_BPS` 是每次调仓扣除成本前赚得的收益，`TURNOVER_PER_REBALANCE` 是为此交易的资本比例。两者共同决定策略能承受多少冲击：若毛收益为 50 个基点，订单的冲击同为 50 个基点，就没有剩余。
# - `MAX_FEASIBLE_PARTICIPATION` 是绘制容量曲线时采用的最高日成交量占比。这是人为声明的模型适用范围，并非测得此处再也无法交易；最初拟合平方根规律所用的订单要小得多。
# - `MODEL_REFERENCE_PARTICIPATION` 指定两种模型对齐的参考参与率，从而隔离线性与平方根这两种曲线形状的差异。
# - `PLOT_CLIP_QUANTILE` 隐去单证券散点图两轴两端最极端的观测，使点云主体可见。每次拟合仍使用全部观测。

# %% [markdown]
# <a id="1-descriptive-market-panels"></a>
#
# ## 1. 用于描述的市场面板
#
# 冲击以价格比例表示，跨市场比较前需要先将各市场的成交量化为共同单位，但这不一定可行。股数乘实际成交价格得到美元成交额；合约数乘价格后还需乘合约乘数；外汇数据把价格更新次数当作成交量，这根本不能转换成美元成交额。下方先按各自的原始单位建立面板，在本节末尾的表中指出哪些面板能够支持以美元计的容量估算。
#
# 各面板按整个样本期间的成交量保留最活跃的工具，相当于使用窗口结束时的信息来决定窗口开始时纳入什么。描述一组流动性好的标的时这样做合理，在回测中则不合适。


# %%
def keep_top_symbols(df: pl.DataFrame, entity_col: str) -> pl.DataFrame:
    # 中文说明
    # 将描述性面板限制为最活跃的标的。
    """Restrict a descriptive panel to its most active entities."""
    if MAX_SYMBOLS <= 0:
        return df
    top = df.group_by(entity_col).agg(pl.col("volume").mean()).sort("volume", descending=True)
    top_entities = top.head(MAX_SYMBOLS)[entity_col].to_list()
    return df.filter(pl.col(entity_col).is_in(top_entities))


# %% [markdown]
# <a id="rolling-descriptive-features"></a>
#
# ### 滚动描述性特征
#
# 冲击模型对每项工具每天需要两个量：价格波动有多大，交易有多活跃。二者均用向后回看的 20 个交易日窗口计算，且窗口止于当日。这适合用来描述样本。若策略在某天早上决定如何交易，则必须使用截至上一交易日收盘的窗口，因为当天的成交量和高低价范围要到当日结束才知道。


# %%
def add_impact_features(
    df: pl.DataFrame,
    entity_col: str,
    time_col: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 在各实体内部加入收益、以原始单位计的 ADV 及波动率。
    """Add returns, native-unit ADV, and volatility within each entity."""
    return df.sort([entity_col, time_col]).with_columns(
        ret=pl.col("close").pct_change().over(entity_col),
        adv_native=compute_adv(pl.col("volume"), ADV_WINDOW).over(entity_col),
        sigma=pl.col("close")
        .pct_change()
        .over(entity_col)
        .rolling_std(VOL_WINDOW)
        .over(entity_col),
    )


# %% [markdown]
# <a id="etf-and-crypto-panels"></a>
#
# ### ETF 与加密资产面板
#
# 用 ETF 的复权价格和实际观测到的成交股数，无法还原历史美元成交额。加密资产的计价货币成交额只有在逐根 K 线以价格乘基础资产成交量、然后求和时，计算才成立。

# %%
daily_stats = {}
entity_cols = {}
time_cols = {}
volume_units = {}

etfs = keep_top_symbols(load_etfs(), "symbol")
daily_stats["ETFs"] = add_impact_features(etfs, "symbol")
entity_cols["ETFs"], time_cols["ETFs"] = "symbol", "timestamp"
volume_units["ETFs"] = "shares with adjusted price; no historical USD notional"

crypto = keep_top_symbols(load_crypto_perps(frequency="8h"), "symbol")
crypto_daily = (
    crypto.sort(["symbol", "timestamp"])
    .with_columns(
        activity_date=pl.col("timestamp").dt.date(),
        bar_turnover_usd=pl.col("close") * pl.col("volume"),
    )
    .group_by(["symbol", "activity_date"])
    .agg(
        close=pl.col("close").last(),
        volume=pl.col("volume").sum(),
        daily_turnover_usd=pl.col("bar_turnover_usd").sum(),
    )
    .rename({"activity_date": "timestamp"})
)
daily_stats["Crypto Perps"] = add_impact_features(crypto_daily, "symbol")
entity_cols["Crypto Perps"], time_cols["Crypto Perps"] = "symbol", "timestamp"
volume_units["Crypto Perps"] = "base asset; bar-level conversion to USDT turnover"

# %% [markdown]
# <a id="cme-futures-panel"></a>
#
# ### CME 期货面板
#
# 期货成交量按合约份数计。计算美元成交额需要相应产品的乘数，可由每跳的货币价值除以最小价格变动单位得到。计算收益采用换月调整价格；计算名义金额采用未经调整的实际交易价格。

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

futures = load_cme_futures(tenors=[0]).rename({"session_date": "timestamp"})
futures = keep_top_symbols(futures, "product").join(
    multiplier_df,
    on="product",
    how="left",
)
missing_multipliers = futures.filter(pl.col("price_multiplier").is_null())["product"].unique()
if len(missing_multipliers) > 0:
    raise ValueError(f"Missing CME multipliers for: {sorted(missing_multipliers.to_list())}")

# %%
cme_daily = futures.select(
    "product",
    "timestamp",
    pl.col("adj_close").alias("close"),
    "raw_close",
    "volume",
    "price_multiplier",
).with_columns(
    daily_turnover_usd=pl.col("volume") * pl.col("raw_close") * pl.col("price_multiplier")
)
daily_stats["CME Futures"] = add_impact_features(cme_daily, "product")
entity_cols["CME Futures"], time_cols["CME Futures"] = "product", "timestamp"
volume_units["CME Futures"] = "contracts; multiplier-adjusted USD notional"

# %% [markdown]
# <a id="fx-and-sp-500-panels"></a>
#
# ### 外汇与标普 500 面板
#
# OANDA 的成交量记录报价更新活动，所以外汇不参加美元容量比较。标普 500 日线提供实际交易价格与成交股数，可逐行计算美元成交额。

# %%
fx = keep_top_symbols(load_fx_pairs(frequency="daily"), "symbol")
daily_stats["FX Pairs"] = add_impact_features(fx, "symbol")
entity_cols["FX Pairs"], time_cols["FX Pairs"] = "symbol", "timestamp"
volume_units["FX Pairs"] = "OANDA ticks; no traded notional"

sp500 = keep_top_symbols(load_sp500_daily_bars(), "symbol").with_columns(
    daily_turnover_usd=pl.col("close") * pl.col("volume")
)
daily_stats["S&P 500 Equities"] = add_impact_features(sp500, "symbol")
entity_cols["S&P 500 Equities"], time_cols["S&P 500 Equities"] = "symbol", "timestamp"
volume_units["S&P 500 Equities"] = "shares; traded-price USD notional"

# %% [markdown]
# <a id="nasdaq-100-daily-panel"></a>
#
# ### 纳斯达克 100 日度面板
#
# 加载器的默认路径保留正常交易时段的 K 线。调用 `last()` 前先排序，以明确得到每日收盘价，避免依赖输入数据原有顺序。

# %%
nq_daily = (
    load_nasdaq100_bars(
        start_date=NQ100_START_DATE,
        end_date=NQ100_END_DATE,
        lazy=True,
    )
    .select("timestamp", "symbol", "close", "volume")
    .sort(["symbol", "timestamp"])
    .with_columns(activity_date=pl.col("timestamp").dt.date())
    .group_by(["symbol", "activity_date"])
    .agg(close=pl.col("close").last(), volume=pl.col("volume").sum())
    .rename({"activity_date": "timestamp"})
    .collect()
    .sort(["symbol", "timestamp"])
)
nq_daily = keep_top_symbols(nq_daily, "symbol").with_columns(
    daily_turnover_usd=pl.col("close") * pl.col("volume")
)
daily_stats["NASDAQ-100"] = add_impact_features(nq_daily, "symbol")
entity_cols["NASDAQ-100"], time_cols["NASDAQ-100"] = "symbol", "timestamp"
volume_units["NASDAQ-100"] = "shares; traded-price USD notional"

# %% [markdown]
# <a id="panel-contract"></a>
#
# ### 面板的使用约定
#
# 观测历史和原始单位各不相同，不能直接给所有市场排名。绘制任何情景前，此表先写明样本范围。

# %%
panel_summary = pl.DataFrame(
    [
        {
            "market": name,
            "rows": len(df),
            "entities": df[entity_cols[name]].n_unique(),
            "start": df[time_cols[name]].min(),
            "end": df[time_cols[name]].max(),
            "volume_contract": volume_units[name],
            "supports_usd_capacity": "daily_turnover_usd" in df.columns,
        }
        for name, df in daily_stats.items()
    ]
)
panel_summary

# %% [markdown]
# **解读**：`supports_usd_capacity` 列决定后续容量分析纳入哪些市场。加密资产、乘上合约乘数的 CME 期货以及两个美国股票面板都能换算成美元。ETF 与外汇不能，原因见其各自的 `volume_contract` 字段。

# %% [markdown]
# <a id="2-square-root-impact-scenarios"></a>
#
# ## 2. 平方根冲击情景
#
# 多数机构的成本估计从这个模型开始：
#
# $$\text{Impact} = \sigma \cdot \eta \cdot \sqrt{\frac{Q}{V}}$$
#
# 其中 $\sigma$ 是交易工具的日波动率，$Q$ 是订单规模，$V$ 是平均日成交量，$\eta$ 则是必须另行取得的系数。
#
# 前三项都可根据市场数据衡量。$\eta$ 无法单靠市场数据得出：它描述在给定参与率下，冲击占波动率的多大份额。要实际观察这一点，需要将自己的订单成交价格与决定发单时的价格对比。Almgren, R.、Thum, C.、Hauptmann, E. 与 Li, H. 在《Direct Estimation of Equity Market Impact》（直接估计股票市场冲击），*Risk* 18(7)，58–62 中介绍了具体步骤与数据要求。
#
# 这里没有执行记录，因此下面的系数直接声明为假设。为了演示，采用便于理解的近似值，并按各市场通常预期的冲击程度排序。本节关注模型如何使用它们，而非认定具体数值本身正确。

# %%
ETA_SCENARIO = {
    "ETFs": 0.10,
    "S&P 500 Equities": 0.15,
    "NASDAQ-100": 0.12,
    "CME Futures": 0.08,
    "Crypto Perps": 0.30,
    "FX Pairs": 0.05,
}

scenario_rows = []
for name, df in daily_stats.items():
    valid = df.filter(pl.col("sigma").is_not_null() & (pl.col("sigma") > 0))
    med_sigma = valid["sigma"].median()
    if med_sigma is None:
        continue
    eta = ETA_SCENARIO[name]
    scenario_rows.append(
        {
            "market": name,
            "eta_assumption": eta,
            "median_daily_sigma": med_sigma,
            "impact_ref_bps": (med_sigma * eta * np.sqrt(MODEL_REFERENCE_PARTICIPATION) * 10_000),
            "observations": len(valid),
        }
    )

scenario_df = pl.DataFrame(scenario_rows).sort("impact_ref_bps")
scenario_df

# %% [markdown]
# **解读**：表中各行的差异来自两件事，其中只有一项经过测量。`median_daily_sigma` 来自各面板自身的价格历史，`eta_assumption` 是上文直接输入的假设。某市场在此看来昂贵，指它在所选假设下昂贵。表格把两列分开，以便读者看清这个区别。

# %% [markdown]
# <a id="scenario-curves"></a>
#
# ### 情景曲线
#
# 在一系列参与率上绘制同一个模型，以观察平方根关系如何影响形状。订单最小时，曲线最陡，因此最初增加一点参与率的边际代价，高于较高参与率下再增加同等幅度的代价。订单规模翻倍只会使单位成交额的冲击大致增加四成，并不会翻倍。

# %%
participation_rates = np.linspace(0.001, 0.10, 100)
market_colors = {
    "ETFs": COLORS["blue"],
    "Crypto Perps": COLORS["amber"],
    "CME Futures": COLORS["copper"],
    "FX Pairs": COLORS["recede"],
    "S&P 500 Equities": COLORS["positive"],
    "NASDAQ-100": COLORS["negative"],
}

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
for row in scenario_df.iter_rows(named=True):
    name = row["market"]
    eta = row["eta_assumption"]
    med_sigma = row["median_daily_sigma"]
    impact_bps = med_sigma * eta * np.sqrt(participation_rates) * 10_000
    ax.plot(
        participation_rates * 100,
        impact_bps,
        color=market_colors[name],
        label=f"{name} (eta={eta:.2f})",
    )

# 显示文字：参与率（%）
ax.set_xlabel("Participation Rate (%)")
# 显示文字：模型冲击（基点）
ax.set_ylabel("Modeled Impact (bps)")
# 显示文字：模型冲击随参与率的变化，每个市场一条曲线
# 显示文字：使用回顾性日波动率中位数的平方根模型
add_message_title(
    ax,
    "Modeled impact against participation rate, one curve per market",
    subtitle="Square-root model with retrospective median daily volatility",
)
ax.legend(loc="upper left", fontsize=9)
ax.set_xlim(0, 10)

# 显示文字：每个市场一条关于参与率的凹形冲击曲线，六条曲线从共同原点扇形展开。加密资产曲线上升最陡，占据纵轴的主要范围；成本最低的三个市场在整个范围内都贴近底部，低于加密资产一个数量级以上，其中外汇最低。
show_with_alt(
    fig,
    "Six concave impact curves against participation rate, one per market, fanning out from a "
    "common origin. The crypto curve climbs steeply and dominates the vertical range; the three "
    "cheapest markets stay flat against the bottom of the plot across the whole range, more than "
    "an order of magnitude below it, with FX lowest.",
)

# %% tags=["results"]
lowest_scenario = scenario_df.row(0, named=True)
highest_scenario = scenario_df.row(-1, named=True)
# 显示文字：**情景解读：** 在 `{MODEL_REFERENCE_PARTICIPATION:.0%}` 的参与率下，模型冲击从 `{lowest_scenario['market']}` 的 `{lowest_scenario['impact_ref_bps']:.2f}` 个基点，到 `{highest_scenario['market']}` 的 `{highest_scenario['impact_ref_bps']:.2f}` 个基点，相差 `{highest_scenario['impact_ref_bps'] / lowest_scenario['impact_ref_bps']:.0f}` 倍。波动率和假设系数都对这一差距有贡献。
display(
    Markdown(
        f"**Scenario reading:** At {MODEL_REFERENCE_PARTICIPATION:.0%} participation, modeled "
        f"impact spans {lowest_scenario['impact_ref_bps']:.2f} bps for "
        f"{lowest_scenario['market']} to {highest_scenario['impact_ref_bps']:.2f} bps for "
        f"{highest_scenario['market']}, a factor of "
        f"{highest_scenario['impact_ref_bps'] / lowest_scenario['impact_ref_bps']:.0f}. Both the "
        "volatility and the stated coefficient contribute to that spread."
    )
)

# %% [markdown]
# <a id="3-how-far-market-data-gets-you-toward-a-coefficient"></a>
#
# ## 3. 仅用市场数据能在多大程度上接近冲击系数？
#
# 第 2 节指出，估计 $\eta$ 需要自己的执行记录。本节使用公开行情中最接近的线索，考察没有这些记录时能衡量什么：交易集中于某一方向时，价格是否同时朝该方向变化？
#
# 成交记录没有直接标明由哪一方发起，所以需要推断。**逐笔价格规则**将高于上一笔的成交归为买方发起，低于上一笔的归为卖方发起，依据是急于成交的买方会吃掉卖价，卖方会主动击中买价。分钟线中已经包含这样分类的向上跳价成交量和向下跳价成交量。二者之差就是该分钟的**带符号订单流**：向上跳价的成交量较多时为正。
#
# 将分钟收益对该分钟的带符号订单流进行回归，可得到按模型单位衡量的斜率：
#
# $$r_t^{bps} = \lambda_{part}\left(10^4\frac{Q_t}{ADV}\right) + \varepsilon_t.$$
#
# 先将订单流除以平均日成交量，再将等式两边都换成基点，才能跨股票比较斜率：同样的百分比涨跌，百元股与十元股对应不同的美分数，一千股在两只股票里的含义也不一样。
#
# 这个斜率并不能直接估计冲击。两项数据在同一分钟内测量，无法断定订单流先发生。某分钟若出现利好消息，买盘与上涨会一起出现，因为两者都有共同原因。第 18.4 节区分了这些数据无法分开的两部分：**暂时性冲击**会在订单停止后衰减；**永久性冲击**反映交易揭示的信息。


# %% [markdown]
# <a id="restore-the-regular-session"></a>
#
# ### 恢复正常交易时段
#
# 微观结构数据特意绕过加载器的交易时钟过滤，因此在为证券排序或拟合斜率前，先恢复美东时间 09:30 至 16:00 的正常时段。时段外成交量小、价差宽，保留它们会把一天中噪声最大的分钟混入每项回归。


# %%
def regular_session_mask(timestamp_col: str = "timestamp") -> pl.Expr:
    # 中文说明
    # 返回按数据说明定义的美国股票正常交易时段掩码。
    """Return the documented US-equity regular-session mask."""
    hour = pl.col(timestamp_col).dt.hour()
    minute = pl.col(timestamp_col).dt.minute()
    return ((hour > 9) | ((hour == 9) & (minute >= 30))) & (hour < 16)


# %% [markdown]
# <a id="load-and-reconcile-the-signed-flow-sample"></a>
#
# ### 加载并核对带符号订单流样本


# %%
def session_integrity_ledger(
    raw: pl.DataFrame,
    regular: pl.DataFrame,
    selected: pl.DataFrame,
) -> pl.DataFrame:
    # 中文说明
    # 核对原始记录、按交易时段筛选后的记录与最终入选的分钟记录。
    """Reconcile raw, session-filtered, and selected minute rows."""
    unique_keys = selected.select(pl.struct("symbol", "timestamp").n_unique()).item()
    return pl.DataFrame(
        {
            "population": [
                "Raw rows",
                "Outside regular session",
                "Regular rows",
                "Selected rows",
                "Duplicate keys",
            ],
            "rows": [
                len(raw),
                len(raw) - len(regular),
                len(regular),
                len(selected),
                len(selected) - unique_keys,
            ],
        }
    )


# %%
def load_nq_signed_flow_sample() -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 加载正常交易时段的高流动性样本，以及用于核对各阶段行数的明细。
    """Load a regular-session liquid sample and its row-conservation ledger."""
    raw = load_nasdaq100_bars(
        start_date=NQ100_START_DATE,
        end_date=NQ100_END_DATE,
        include_microstructure=True,
    ).select(
        "timestamp",
        "symbol",
        "volume",
        "last_trade_price",
        "uptick_volume",
        "downtick_volume",
    )
    regular = raw.filter(regular_session_mask())
    n_symbols = NQ100_SYMBOLS if NQ100_SYMBOLS > 0 else regular["symbol"].n_unique()
    top_symbols = (
        regular.group_by("symbol")
        .agg(pl.col("volume").sum())
        .sort("volume", descending=True)
        .head(n_symbols)["symbol"]
        .to_list()
    )
    selected = regular.filter(pl.col("symbol").is_in(top_symbols))
    return selected, session_integrity_ledger(raw, regular, selected)


# %%
nq_micro, nq_integrity = load_nq_signed_flow_sample()
if nq_micro.is_empty():
    raise ValueError("No regular-session NASDAQ-100 microstructure rows in the selected window.")
nq_integrity

# %% [markdown]
# 这些证券按整个季度的成交量排名，因此，这组证券描述的是 2021 年后期的一个高流动性样本。任何人都无法在季度开始前按这一规则确定入选的证券范围。

# %% [markdown]
# <a id="build-tick-rule-signed-flow"></a>
#
# ### 根据逐笔价格规则构建带符号订单流
#
# 收益必须与配对的订单流在同一分钟内衡量，因此计算收益所用的前一价格必须取自**同一交易时段**的前一分钟。若跨越交易时段边界，就会把首分钟的订单流与隔夜价格变动配对。隔夜变动与分钟变动约相差一个数量级，因为隔夜变动累积了市场关闭、无人能够交易的十五个小时里的消息。因此，每个交易日的第一分钟都没有可用的前一价格，须从样本中剔除。

# %%
nq_flow = (
    nq_micro.sort(["symbol", "timestamp"])
    .filter(
        pl.col("last_trade_price").is_not_null()
        & (pl.col("last_trade_price") > 0)
        & pl.col("uptick_volume").is_not_null()
        & pl.col("downtick_volume").is_not_null()
    )
    .with_columns(session_date=pl.col("timestamp").dt.date())
    .with_columns(prior_price=pl.col("last_trade_price").shift(1).over(["symbol", "session_date"]))
    .with_columns(
        signed_volume=(pl.col("uptick_volume") - pl.col("downtick_volume")).cast(pl.Float64),
        price_return_bps=(pl.col("last_trade_price") / pl.col("prior_price") - 1) * 10_000,
    )
    .filter(
        pl.col("price_return_bps").is_not_null()
        & pl.col("price_return_bps").is_finite()
        & pl.col("signed_volume").is_not_null()
        & (pl.col("signed_volume") != 0)
    )
)

flow_summary = pl.DataFrame(
    {
        "regular_rows": [len(nq_micro)],
        "signed_flow_rows": [len(nq_flow)],
        "sessions": [nq_flow["session_date"].n_unique()],
        "symbols": [nq_flow["symbol"].n_unique()],
    }
)
flow_summary

# %% [markdown]
# <a id="estimate-a-price-normalized-coefficient"></a>
#
# ### 估计经价格尺度归一化的系数
#
# 每只证券单独回归。将其带符号订单流除以它自身的日均成交股数，这样斜率两侧均采用冲击模型可比的单位。
#
# 拟合采用 **Huber 回归**。普通最小二乘会将每项残差平方，少数因无关原因发生价格跳跃的分钟就可能决定整个季度的斜率。Huber 对较小残差用平方损失，对大残差只按绝对值线性增加损失，限制单一分钟对回归线的拉力。代价是拟合线不再使平方误差最小，而旁边报告的 R² 恰按平方误差定义，因而可能为负。这并非拟合失败，而是稳健回归有意不去追逐平方误差准则高度重视的离群点。


# %%
def estimate_normalized_lambda(symbol: str, flow: pl.DataFrame) -> dict | None:
    # 中文说明
    # 对一只证券估计每增加一个基点的带符号参与率，收益相应变化多少个基点。
    """Estimate return bps per signed-participation bps for one symbol."""
    sym_data = flow.filter(pl.col("symbol") == symbol)
    if len(sym_data) < 100:
        return None
    daily = (
        sym_data.with_columns(
            activity_date=pl.col("timestamp").dt.date(),
            dollar_turnover=pl.col("last_trade_price") * pl.col("volume"),
        )
        .group_by("activity_date")
        .agg(volume=pl.col("volume").sum(), dollar_turnover=pl.col("dollar_turnover").sum())
    )
    adv_shares = float(daily["volume"].mean())
    adv_usd = float(daily["dollar_turnover"].mean())
    scaled = sym_data.with_columns(
        signed_participation_bps=pl.col("signed_volume") / adv_shares * 10_000
    )
    fit = estimate_kyle_lambda(
        price_changes=scaled["price_return_bps"].to_numpy(),
        signed_volume=scaled["signed_participation_bps"].to_numpy(),
    )
    return {
        "symbol": symbol,
        "lambda_participation": fit["lambda_"],
        "r_squared": fit["r_squared"],
        "std_err": fit["std_err"],
        "n_obs": fit["n_obs"],
        "adv_shares": adv_shares,
        "adv_usd": adv_usd,
    }


# %%
lambda_results = []
for symbol in nq_flow["symbol"].unique().sort().to_list():
    result = estimate_normalized_lambda(symbol, nq_flow)
    if result is not None:
        lambda_results.append(result)
lambda_df = pl.DataFrame(lambda_results).filter(
    pl.col("lambda_participation").is_not_null()
    & pl.col("lambda_participation").is_finite()
    & (pl.col("adv_usd") > 0)
)
if lambda_df.is_empty():
    raise ValueError("No valid normalized signed-flow regressions were estimated.")

lambda_df.select(
    "symbol",
    "lambda_participation",
    "r_squared",
    "n_obs",
    "adv_usd",
).sort("lambda_participation")

# %% tags=["results"]
median_lambda = float(lambda_df["lambda_participation"].median())
median_r2 = float(lambda_df["r_squared"].median())
negative_lambda_count = lambda_df.filter(pl.col("lambda_participation") <= 0).height
# 显示文字：**关联汇总：** 对 `{len(lambda_df)}` 只证券拟合，其中 `{negative_lambda_count}` 只出现负斜率，表示该季度价格变动方向与自身订单流方向相反，不符合冲击模型描述的方向。斜率中位数为每一个基点的带符号参与率对应 `{median_lambda:.3f}` 个收益基点。R² 中位数为 `{median_r2:.4f}`，表示无论斜率多大，带符号订单流几乎不能解释逐分钟收益波动。
display(
    Markdown(
        f"**Association summary:** {len(lambda_df)} symbols were fitted, of which "
        f"{negative_lambda_count} produced a negative slope - a name whose price moved against "
        "the direction of its own order flow over the quarter, which is the opposite of what the "
        f"impact model describes. The median slope is {median_lambda:.3f} return bps per basis "
        f"point of signed participation. The median R-squared is {median_r2:.4f}: essentially "
        "none of the minute-by-minute variation in returns is explained by signed flow, whatever "
        "the slope."
    )
)

# %% [markdown]
# <a id="normalized-association-versus-dollar-liquidity"></a>
#
# ### 归一化关联与美元流动性
#
# 如果订单流按模型所述推动价格，那么在相同参与率下，流动性更好的股票应该变动得更少，即美元成交额越大，斜率应越小。两项数值均跨越多个数量级，因此对两者的常用对数（底为 10）进行回归。在双对数坐标中，直线表示幂律，而斜率就是其指数。
#
# 读结果前要说明两点。首先，负斜率没有实数对数，因此将拟合出负斜率的证券排除，并在下方报告数量。按被解释变量的符号筛选会改变余下样本的构成。其次，本节主要看回归根据自身协方差估计给出的置信区间。如果区间宽到很容易包含零，即使斜率符号符合预期，也不足以提供证据。

# %%
lambda_cross = lambda_df.filter(pl.col("lambda_participation") > 0).to_pandas()
dropped_for_log = len(lambda_df) - len(lambda_cross)
if len(lambda_cross) < 4:
    raise ValueError("Too few positive normalized coefficients for cross-sectional inference.")

log_adv = np.log10(lambda_cross["adv_usd"].to_numpy())
log_lambda = np.log10(lambda_cross["lambda_participation"].to_numpy())
coefficients, covariance = np.polyfit(log_adv, log_lambda, 1, cov=True)
slope, intercept = coefficients
slope_se = float(np.sqrt(covariance[0, 0]))
slope_low, slope_high = slope - 1.96 * slope_se, slope + 1.96 * slope_se
fitted = intercept + slope * log_adv
r_squared_cross = 1 - np.sum((log_lambda - fitted) ** 2) / np.sum(
    (log_lambda - log_lambda.mean()) ** 2
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.scatter(log_adv, log_lambda, color=COLORS["blue"], alpha=0.65, s=30)
x_line = np.linspace(log_adv.min(), log_adv.max(), 100)
ax.plot(x_line, intercept + slope * x_line, color=COLORS["amber"], linestyle="--")
# 显示文字：log10（平均日美元成交额）
ax.set_xlabel("log10(Average Daily Dollar Turnover)")
# 显示文字：log10（每个带符号参与率基点对应的收益基点）
ax.set_ylabel("log10(Return bps per Signed-Participation bp)")
if slope_low <= 0 <= slope_high:
    slope_message = "Normalized flow does not resolve a liquidity gradient"
else:
    direction = "falls" if slope < 0 else "rises"
    slope_message = f"Normalized flow association {direction} with dollar liquidity"
# 显示文字：每只证券一个点；虚线是这些点的最小二乘拟合线
add_message_title(
    ax,
    slope_message,
    subtitle="One point per symbol; dashed line is the least-squares fit through them",
)
# 显示文字：散点图的横轴为平均日美元成交额的对数，纵轴为斜率的对数，每只证券一个点，虚线为最小二乘拟合线。点云分布较宽，没有可见的倾斜趋势，拟合线也接近平坦。
show_with_alt(
    fig,
    "A scatter of the log slope against log average daily dollar turnover, one point per symbol, "
    "with a dashed least-squares line through it. The points form a wide cloud with no visible "
    "gradient, and the line is close to flat.",
)

# %% tags=["results"]
interval_reading = "excludes zero" if slope_low * slope_high > 0 else "includes zero"
# 显示文字：**横截面解读：** 取对数时，`{len(lambda_df)}` 只证券中因斜率非正排除了 `{dropped_for_log}` 只，剩余 `{len(lambda_cross)}` 只。在余下样本中，双对数斜率为 `{slope:.2f}`，95% 区间为 `{slope_low:.2f}` 至 `{slope_high:.2f}`（`{interval_reading}`），回归 R² 为 `{r_squared_cross:.3f}`。在本样本中，流动性较高的股票对带符号订单流的反应并不比低流动性股票更小。
display(
    Markdown(
        f"**Cross-sectional reading:** Taking logs drops {dropped_for_log} of the "
        f"{len(lambda_df)} symbols for a non-positive slope, leaving {len(lambda_cross)}. Across "
        f"those, the log-log slope is {slope:.2f} with a 95% interval from {slope_low:.2f} to "
        f"{slope_high:.2f}, which {interval_reading}, and the regression R-squared is "
        f"{r_squared_cross:.3f}. On this sample the more liquid stocks show no smaller response "
        "to signed flow than the less liquid ones."
    )
)

# %% [markdown]
# <a id="4-a-representative-symbol"></a>
#
# ## 4. 一只具有代表性的证券
#
# 上方汇总的是一百次回归的中位数，仅看中位数看不出单个回归的形状。下方选取斜率最接近中位数的证券作图，每分钟一个点，直接展示关联有多强。为让点云主体充满图框，两轴两端最极端的观测在图上被隐藏；上方所有拟合均使用了这些观测。

# %%
rep_symbol = (
    lambda_df.with_columns(distance=(pl.col("lambda_participation") - median_lambda).abs())
    .sort("distance")
    .item(0, "symbol")
)
rep_row = lambda_df.filter(pl.col("symbol") == rep_symbol).row(0, named=True)
rep_data = nq_flow.filter(pl.col("symbol") == rep_symbol).with_columns(
    signed_participation_bps=pl.col("signed_volume") / rep_row["adv_shares"] * 10_000
)
x = rep_data["signed_participation_bps"].to_numpy()
y = rep_data["price_return_bps"].to_numpy()
clip = [PLOT_CLIP_QUANTILE, 1 - PLOT_CLIP_QUANTILE]
x_low, x_high = np.quantile(x, clip)
y_low, y_high = np.quantile(y, clip)
central = np.flatnonzero((x >= x_low) & (x <= x_high) & (y >= y_low) & (y <= y_high))
if len(central) == 0:
    raise ValueError(f"No finite central observations available for {rep_symbol}.")
plot_idx = np.random.choice(central, min(5_000, len(central)), replace=False)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.scatter(x[plot_idx], y[plot_idx], color=COLORS["blue"], alpha=0.15, s=8)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.7)
# 显示文字：按逐笔价格规则判定的带符号参与率（占 ADV 的基点）
ax.set_xlabel("Tick-Rule Signed Participation (bps of ADV)")
# 显示文字：同一分钟收益（基点）
ax.set_ylabel("Same-Minute Return (bps)")
# 显示文字：`{rep_symbol}` 的分钟收益在带符号订单流周围分布很散
# 显示文字：每分钟一个点；两轴最外侧的观测在图中隐藏
add_message_title(
    ax,
    f"{rep_symbol} minute returns scatter widely around its signed flow",
    subtitle="One point per minute; the outermost observations on each axis are hidden",
)
# 显示文字：密集散点展示单只股票的分钟收益与带符号参与率，中心在原点附近。点云大致呈圆形，略微向上倾斜，因此即使知道当分钟的订单流，对可能收益范围的压缩也很有限。
show_with_alt(
    fig,
    "A dense scatter of one stock's minute returns against its signed participation, centred on "
    "the origin. The cloud is roughly circular with a faint upward tilt, so knowing the minute's "
    "flow narrows the range of plausible returns very little.",
)

# %% [markdown]
# **解读**：这片点云就是 R² 中位数接近零的直观表现。无论拟合线斜率如何，知道一分钟的带符号订单流几乎不能缩小该分钟可能的收益范围，所以这个系数不能作为逐根 K 线的预测器。它仍可能用于冲击模型所需的任务，即估计许多订单上的平均成本；但即使为此使用，订单流和收益在同一分钟观测、先后顺序不明的问题仍在。

# %% [markdown]
# <a id="5-intraday-volume-profile"></a>
#
# ## 5. 日内成交量分布
#
# 参与率为订单规模除以可用成交量，成交量在一天内并不均匀。下方分布是安排订单执行时必须面对的实际约束。在清淡时段交易同样股数，占该时段成交量的比例更大，按模型也会更贵。
#
# 仅凭成交量分布不能决定何时交易。开盘时价差也最宽，遭遇知情对手的风险也随时间变化。这种**逆向选择**指对手知道你不知道的信息，你成交后价格继续朝不利方向移动。成交量只告诉我们参与率的分母，其他成本来源须另行检查。

# %%
nq_volume_profile = (
    nq_micro.filter(pl.col("volume") > 0)
    .with_columns(
        minute_of_day=(
            pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
            + pl.col("timestamp").dt.minute().cast(pl.Int32)
        ),
    )
    .group_by("minute_of_day")
    .agg(
        mean_volume=pl.col("volume").mean(),
        median_volume=pl.col("volume").median(),
    )
    .sort("minute_of_day")
)

trading_hours = nq_volume_profile.filter(
    (pl.col("minute_of_day") >= 570) & (pl.col("minute_of_day") < 960)
)
if trading_hours.is_empty():
    raise ValueError("No intraday volume profile available for the selected NASDAQ-100 sample.")

total_vol = trading_hours["mean_volume"].sum()
trading_hours = trading_hours.with_columns(
    vol_fraction=pl.col("mean_volume") / total_vol,
    time_label=(
        (pl.col("minute_of_day") // 60).cast(pl.String)
        + ":"
        + (pl.col("minute_of_day") % 60).cast(pl.String).str.zfill(2)
    ),
)

open_share = float(
    trading_hours.filter(pl.col("minute_of_day").is_between(570, 599))["vol_fraction"].sum()
)
close_share = float(
    trading_hours.filter(pl.col("minute_of_day").is_between(930, 959))["vol_fraction"].sum()
)
boundary_share = open_share + close_share

# %%
th_pd = trading_hours.to_pandas()

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.fill_between(th_pd["minute_of_day"], th_pd["vol_fraction"], color=COLORS["blue"], alpha=0.15)
ax.plot(th_pd["minute_of_day"], th_pd["vol_fraction"], color=COLORS["blue"], linewidth=1.5)
ax.axvspan(570, 600, color=COLORS["amber"], alpha=0.12)
ax.axvspan(930, 960, color=COLORS["amber"], alpha=0.12)
# 显示文字：日内时刻
# 显示文字：占正常时段成交量的比例
ax.set(xlabel="Time of Day", ylabel="Fraction of Regular-Session Volume")
# 显示文字：成交量集中在交易时段的两端
# 显示文字：分钟成交量占全天正常时段的比例，在整个样本内求平均
add_message_title(
    ax,
    "Volume concentrates at both ends of the session",
    subtitle="Mean minute volume as a share of the session, averaged over the sample",
)

tick_times = [570, 600, 660, 720, 780, 840, 900, 960]
ax.set_xticks(tick_times, [f"{minute // 60}:{minute % 60:02d}" for minute in tick_times])

midday_idx = th_pd.loc[th_pd["minute_of_day"].between(700, 840), "vol_fraction"]
if len(midday_idx) > 0:
    # 显示文字：同样规模的订单
    # 在清淡时段占比更大
    ax.annotate(
        "A fixed order is a larger\nshare of a quieter hour",
        xy=(780, midday_idx.min()),
        xytext=(780, th_pd["vol_fraction"].max() * 0.22),
        arrowprops={"arrowstyle": "->", "color": COLORS["neutral"]},
        fontsize=9,
        ha="center",
    )

# 显示文字：从开盘到收盘，逐分钟显示成交量占全时段的比例。曲线在最初几分钟最高，上午逐步下降，午间进入较平坦的低谷，临近收盘又陡峭上升，呈常见的 U 形。
show_with_alt(
    fig,
    "The share of the session's volume traded in each minute, from the open to the close. The "
    "curve is highest in the first minutes, falls through the morning to a flat midday trough, "
    "and climbs steeply into the close, giving the familiar U shape.",
)

# %% tags=["results"]
# 显示文字：**成交量解读：** 开盘后前三十分钟占全天成交量的 `{open_share:.1%}`，收盘前最后三十分钟占 `{close_share:.1%}`。两段合起来，只占约六分之一的交易分钟，却完成全天 `{boundary_share:.1%}` 的交易。若全天匀速执行，订单占午间成交量的比例就会明显高于两端。这一观察构成下一本执行调度笔记本的基础。
display(
    Markdown(
        f"**Volume reading:** The first thirty minutes of the session carry {open_share:.1%} of "
        f"its volume and the last thirty carry {close_share:.1%}, so {boundary_share:.1%} of the "
        "day's trading happens in a sixth of its minutes. An order worked evenly through the day "
        "therefore takes a much larger share of the midday volume than of the volume at either "
        "end, which is the observation the next notebook's execution schedules are built on."
    )
)

# %% [markdown]
# <a id="6-bounded-capacity-scenarios"></a>
#
# ## 6. 带参与率边界的容量情景
#
# 容量是策略自身的交易成本恰好等于其收益时的资本规模。管理的资本越多，每个工具需要交易的数量越大，参与率和冲击随之上升，直到冲击吃掉毛收益。现在计算所需的要素均已给定：上文声明了每次调仓毛收益及为此需要的换手，冲击模型及其假设系数也已确定。
#
# 只考察成交量可换算成美元的四个市场，并假定策略按各工具成交额占比分散交易。因此所有工具的参与率相同，分母是整个资产范围的日美元成交额。

# %%
capacity_markets = ["Crypto Perps", "CME Futures", "S&P 500 Equities", "NASDAQ-100"]
capacity_rows = []
for name in capacity_markets:
    df = daily_stats[name]
    entity_col = entity_cols[name]
    per_entity = (
        df.filter(pl.col("daily_turnover_usd").is_not_null())
        .group_by(entity_col)
        .agg(mean_daily_turnover_usd=pl.col("daily_turnover_usd").mean())
    )
    capacity_rows.append(
        {
            "market": name,
            "entities": len(per_entity),
            "total_addv_usd": float(per_entity["mean_daily_turnover_usd"].sum()),
            "median_daily_sigma": float(df["sigma"].drop_nulls().median()),
            "eta_assumption": ETA_SCENARIO[name],
        }
    )

capacity_df = pl.DataFrame(capacity_rows)
capacity_df

# %%
unsupported_capacity = pl.DataFrame(
    {
        "market": ["ETFs", "FX Pairs"],
        "reason_excluded": [
            "Adjusted prices cannot be paired with observed shares for historical USD turnover",
            "OANDA volume is tick activity, not traded currency or dollar notional",
        ],
    }
)
unsupported_capacity

# %% [markdown]
# <a id="scenario-bounds"></a>
#
# ### 情景边界
#
# 本练习产生两个回答不同问题的容量数字。第一项是策略参与率刚好达到设置中声明的上限时的资本。再往上，就会把平方根模型外推到远超其建模样本的订单规模，因此曲线到此结束。第二项是冲击恰好等于毛收益、净收益归零的资本；仅当这一点落在参与率上限以内时，才报告该值。

# %%
capacity_summary_rows = []
for row in capacity_df.iter_rows(named=True):
    max_aum = row["total_addv_usd"] * MAX_FEASIBLE_PARTICIPATION / TURNOVER_PER_REBALANCE
    breakeven_participation = (
        GROSS_ALPHA_BPS / (row["median_daily_sigma"] * row["eta_assumption"] * 10_000)
    ) ** 2
    break_even_aum = (
        breakeven_participation * row["total_addv_usd"] / TURNOVER_PER_REBALANCE
        if breakeven_participation <= MAX_FEASIBLE_PARTICIPATION
        else None
    )
    capacity_summary_rows.append(
        {
            **row,
            "max_aum_at_participation_bound": max_aum,
            "break_even_aum_within_bound": break_even_aum,
        }
    )

capacity_summary = pl.DataFrame(capacity_summary_rows)
capacity_summary

# %% [markdown]
# <a id="capacity-curve-helper"></a>
#
# ### 容量曲线辅助函数


# %%
def capacity_curve(row: dict, aum_grid: np.ndarray) -> np.ndarray:
    # 中文说明
    # 计算一组管理规模（AUM）下每次调仓后的净阿尔法，超出参与率上限的位置留空。
    """Return net alpha per rebalance across an AUM grid, blank beyond the participation ceiling."""
    participation = aum_grid * TURNOVER_PER_REBALANCE / row["total_addv_usd"]
    feasible = participation <= MAX_FEASIBLE_PARTICIPATION
    impact_bps = row["median_daily_sigma"] * row["eta_assumption"] * np.sqrt(participation) * 10_000
    return np.where(feasible, GROSS_ALPHA_BPS - impact_bps, np.nan)


# %%
max_scenario_aum = float(capacity_summary["max_aum_at_participation_bound"].max())
aum_range = np.logspace(5, np.log10(max_scenario_aum * 1.15), 160)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
for row in capacity_summary.iter_rows(named=True):
    net_alpha = capacity_curve(row, aum_range)
    color = market_colors[row["market"]]
    ax.plot(aum_range / 1e6, net_alpha, color=color, label=row["market"])
    endpoint_net = GROSS_ALPHA_BPS - (
        row["median_daily_sigma"]
        * row["eta_assumption"]
        * np.sqrt(MAX_FEASIBLE_PARTICIPATION)
        * 10_000
    )
    ax.scatter(
        row["max_aum_at_participation_bound"] / 1e6,
        endpoint_net,
        color=color,
        s=25,
    )

ax.axhline(0, color=COLORS["neutral"], linewidth=0.7)
ax.set_xscale("log")
# 显示文字：情景资产管理规模（百万美元）
ax.set_xlabel("Scenario AUM ($M)")
# 显示文字：净阿尔法（每次调仓的基点数）
ax.set_ylabel("Net Alpha (bps per rebalance)")
# 显示文字：资本越大，净收益越低；深度更好的市场下降较慢
# 显示文字：毛收益、换手和参与率上限如上所设，圆点标出各曲线终点
add_message_title(
    ax,
    "Net return falls with capital, and the deeper market falls slower",
    subtitle="Gross return, turnover and participation ceiling as declared above; dots end each curve",
)
ax.legend(loc="lower left", fontsize=9)
# 显示文字：四条向下倾斜的曲线分别表示各市场随情景资本变化的每次调仓净收益，横轴为资本的对数刻度，每条线都以参与率上限处的圆点结束。各线覆盖的资本规模相差数个数量级，CME 期货位于最右侧。
show_with_alt(
    fig,
    "Four downward-sloping curves of net return per rebalance against scenario capital on a log "
    "axis, one per market, each ending in a dot at the participation ceiling. The curves are "
    "separated by orders of magnitude of capital, with CME futures furthest right.",
)

# %% tags=["results"]
capacity_reading = ", ".join(
    f"{row['market']} {row['max_aum_at_participation_bound'] / 1e9:,.1f}bn"
    for row in capacity_summary.sort("max_aum_at_participation_bound").iter_rows(named=True)
)
# 显示文字：**容量解读：** 到达声明的参与率上限时，四条曲线结束在以下情景资本水平：`{capacity_reading}`。排序遵循整体日美元成交额，而各水平值又会随假设而非实测的系数按比例变化，因此排序比绝对水平更有依据。
display(
    Markdown(
        f"**Capacity reading:** At the declared participation ceiling the four curves end at "
        f"{capacity_reading} of scenario capital. The ordering follows total daily dollar volume, "
        "and every level moves proportionally with the coefficient that was assumed rather than "
        "measured, so the ranking is better founded than the levels."
    )
)

# %% [markdown]
# <a id="7-normalize-before-comparing-model-shapes"></a>
#
# ## 7. 比较模型形状前先统一尺度
#
# 回测若直接将平方根冲击模型换成线性模型，会同时改变成本曲线的形状及决定尺度的系数。此时比较结果，不能说明究竟哪种形状合理。
#
# 使两种模型在某一参考参与率下具有相同冲击值，可以去除尺度差异，剩下的才是形状影响。形状决定模型对规模区间的哪一端估得较悲观：参考点之下，平方根模型比线性模型收费高；参考点之上则较低。如果在常见订单规模校准回测，再拿它运行大得多的订单，这项差异就格外重要。

# %%
etf_scenario = scenario_df.filter(pl.col("market") == "ETFs").row(0, named=True)
participation_grid = np.logspace(-3, -1, 120)
sqrt_impact = (
    etf_scenario["median_daily_sigma"]
    * etf_scenario["eta_assumption"]
    * np.sqrt(participation_grid)
)
reference_impact = (
    etf_scenario["median_daily_sigma"]
    * etf_scenario["eta_assumption"]
    * np.sqrt(MODEL_REFERENCE_PARTICIPATION)
)
linear_coefficient = reference_impact / MODEL_REFERENCE_PARTICIPATION
linear_impact = linear_coefficient * participation_grid

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.axhline(0, color=COLORS["neutral"], linewidth=1.0, label="NoImpact")
ax.plot(
    participation_grid * 100,
    linear_impact * 10_000,
    color=COLORS["amber"],
    label="Linear",
)
ax.plot(
    participation_grid * 100,
    sqrt_impact * 10_000,
    color=COLORS["blue"],
    label="Square-root",
)
ax.axvline(
    MODEL_REFERENCE_PARTICIPATION * 100, color=COLORS["silver_muted"], linestyle="--", linewidth=1
)
ax.set_xscale("log")
# 显示文字：参与率（%）
ax.set_xlabel("Participation Rate (%)")
# 显示文字：模型冲击（基点）
ax.set_ylabel("Modeled Impact (bps)")
# 显示文字：两种模型在对齐点的两侧逐渐分离
# 显示文字：ETF 情景；虚线标记两种模型取相同数值的参考参与率
add_message_title(
    ax,
    "The two models diverge on both sides of the point where they agree",
    subtitle="ETF scenario; the dashed line marks the reference participation they are matched at",
)
ax.legend()
# 显示文字：两条冲击曲线对参与率作图，采用对数横轴，在虚线标出的参考点相交。其左侧平方根曲线高于线性曲线，右侧低于线性曲线，向两侧远离交点时差距均扩大。
show_with_alt(
    fig,
    "Two impact curves against participation on a log axis, crossing at the dashed reference line. "
    "The square-root curve is above the linear one to the left of it and below it to the right, "
    "and the gap widens in both directions.",
)

# %% tags=["results"]
# 显示文字：**曲线形状解读：** 在 `{MODEL_REFERENCE_PARTICIPATION:.0%}` 的参考参与率，两种模型的成本均为 `{reference_impact * 10000:.2f}` 个基点。参与率为 `{participation_grid[0]:.1%}` 时，线性模型为 `{linear_impact[0] * 10000:.2f}` 个基点，平方根模型为 `{sqrt_impact[0] * 10000:.2f}` 个基点；参与率为 `{participation_grid[-1]:.0%}` 时，二者分别为 `{linear_impact[-1] * 10000:.2f}` 与 `{sqrt_impact[-1] * 10000:.2f}` 个基点。选择线性模型会低估小订单成本，高估大订单成本。
display(
    Markdown(
        f"**Shape reading:** Both models charge {reference_impact * 10_000:.2f} bps at the "
        f"{MODEL_REFERENCE_PARTICIPATION:.0%} reference. At {participation_grid[0]:.1%} "
        f"participation the linear model charges {linear_impact[0] * 10_000:.2f} bps against the "
        f"square root's {sqrt_impact[0] * 10_000:.2f}; at {participation_grid[-1]:.0%} it charges "
        f"{linear_impact[-1] * 10_000:.2f} against {sqrt_impact[-1] * 10_000:.2f}. Choosing the "
        "linear model understates the cost of small orders and overstates the cost of large ones."
    )
)

# %% [markdown]
# <a id="8-where-market-stress-enters-the-model"></a>
#
# ## 8. 市场压力通过哪一项进入模型？
#
# 在 $I = \sigma \cdot \eta \cdot \sqrt{Q/V}$ 中，只有 $\sigma$ 是反映市场状态的变量。策略以相同参与率在承压市场交易时，因为模型所缩放的波动率提高，成本也较高。即使市场深度和系数完全没有变化，模型也会给出这一结果。
#
# 本节单独观察这个渠道：系数固定为第 2 节设定的 ETF 数值，参与率固定在参考水平，因此四根柱唯一变化的是各组交易日的波动率中位数。分组采用 VIX 完整历史的四分位数，描述的是已经发生的情况，不能视作策略在当日已能使用的规则。

# %%
macro = load_macro(series=["vixcls"])
vix = (
    macro.select(
        pl.col("timestamp").cast(pl.Date),
        pl.col("vixcls").alias("vix"),
    )
    .filter(pl.col("vix").is_not_null())
    .sort("timestamp")
)

vix_q25, vix_q50, vix_q75 = (
    vix["vix"].quantile(0.25),
    vix["vix"].quantile(0.5),
    vix["vix"].quantile(0.75),
)

# %%
etf_vix = (
    daily_stats["ETFs"]
    .join(vix, on="timestamp", how="inner")
    .with_columns(
        vix_regime=pl.when(pl.col("vix") < vix_q25)
        .then(pl.lit("Q1 (Low)"))
        .when(pl.col("vix") < vix_q50)
        .then(pl.lit("Q2"))
        .when(pl.col("vix") < vix_q75)
        .then(pl.lit("Q3"))
        .otherwise(pl.lit("Q4 (High)")),
    )
)

eta_base = ETA_SCENARIO["ETFs"]

# %% [markdown]
# <a id="regime-specific-impact-helper"></a>
#
# ### 按市场状态估计冲击的辅助函数


# %%
def regime_impact_row(regime: str) -> dict:
    # 中文说明
    # 根据一个 VIX 分组的波动率中位数，计算参考参与率下的模型冲击。
    """Model impact at the reference participation from one VIX bucket's median volatility."""
    subset = etf_vix.filter(
        (pl.col("vix_regime") == regime)
        & pl.col("ret").is_not_null()
        & pl.col("sigma").is_not_null()
        & (pl.col("sigma") > 0)
    )
    med_sigma = subset["sigma"].median()
    if med_sigma is None:
        return {
            "regime": regime,
            "median_daily_sigma": np.nan,
            "impact_ref_bps": np.nan,
            "observations": len(subset),
        }
    impact_ref = med_sigma * eta_base * np.sqrt(MODEL_REFERENCE_PARTICIPATION) * 10_000
    return {
        "regime": regime,
        "median_daily_sigma": med_sigma,
        "impact_ref_bps": impact_ref,
        "observations": len(subset),
    }


# %%
regimes = ["Q1 (Low)", "Q2", "Q3", "Q4 (High)"]
regime_df = pl.DataFrame([regime_impact_row(regime) for regime in regimes])
if (
    regime_df["impact_ref_bps"].null_count()
    or not np.isfinite(regime_df["impact_ref_bps"].to_numpy()).all()
):
    raise ValueError("Every VIX bucket needs a finite modeled impact estimate")

regime_df

# %% [markdown]
# 读图时注意，柱高是模型输出，未直接测量在相应市场状态下的实际交易成本。它回答“如果只有波动率改变，同一笔订单会贵多少”；要知道实际贵了多少，仍需要那些交易日的执行记录，这正是第 2 节指出的缺失信息。

# %%
impacts = regime_df["impact_ref_bps"].to_numpy()
impact_ratio = impacts[-1] / impacts[0]

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
colors = [COLORS["blue"], COLORS["slate"], COLORS["amber"], COLORS["copper"]]
ax.bar(regimes, impacts, color=colors)
# 显示文字：参考参与率下的模型冲击（基点）
ax.set_ylabel("Modeled impact at the reference participation (bps)")
# 显示文字：VIX 四分位组，分界值用完整历史确定
ax.set_xlabel("VIX quartile, boundaries set on the whole history")
# 显示文字：仅波动率上升就足以使模型冲击明显增加
# 显示文字：系数和参与率固定，只有波动率中位数不同
add_message_title(
    ax,
    "Rising volatility alone raises modeled impact substantially",
    subtitle="Coefficient and participation held fixed, so only median volatility differs",
)

# 显示文字：四根柱给出 VIX 各四分位组的模型冲击，从最平静到最承压的组依次上升。最高压力组的柱高约为最平静组的两倍。
show_with_alt(
    fig,
    "Four bars of modeled impact, one per VIX quartile, rising from the calmest to the most "
    "stressed. The most stressed bar is roughly twice the height of the calmest.",
)

# %% tags=["results"]
# 显示文字：**回顾性解读：** 系数固定为 `{eta_base:.2f}` 时，参考参与率下的模型冲击从最平静 VIX 四分位组的 `{impacts[0]:.2f}` 个基点，升至压力最大组的 `{impacts[-1]:.2f}` 个基点，是前者的 `{impact_ratio:.2f}` 倍。全部差异来自波动率项。
display(
    Markdown(
        f"**Retrospective reading:** With the coefficient fixed at {eta_base:.2f}, modeled impact "
        f"at the reference participation rises from {impacts[0]:.2f} bps in the calmest VIX "
        f"quartile to {impacts[-1]:.2f} bps in the most stressed, a factor of "
        f"{impact_ratio:.2f}. Every part of that comes from the volatility term."
    )
)

# %% tags=["results"]
low_scenario = scenario_df.sort("impact_ref_bps").row(0, named=True)
high_scenario = scenario_df.sort("impact_ref_bps").row(-1, named=True)
# 显示文字：在参考参与率下，六种情景的冲击从 `{low_scenario['market']}` 的 `{low_scenario['impact_ref_bps']:.2f}` 个基点到 `{high_scenario['market']}` 的 `{high_scenario['impact_ref_bps']:.2f}` 个基点。在 `{len(lambda_df)}` 个分钟级回归中，斜率中位数为每一个基点的带符号参与率对应 `{median_lambda:.3f}` 个收益基点，R² 中位数为 `{median_r2:.4f}`。相对于美元成交额的横截面斜率为 `{slope:.2f}`，95% 区间为 `{slope_low:.2f}` 至 `{slope_high:.2f}`。开盘后与收盘前各三十分钟合计占全时段成交量的 `{boundary_share:.1%}`。
display(
    Markdown(
        f"At the reference participation the six scenarios span "
        f"{low_scenario['impact_ref_bps']:.2f} bps for {low_scenario['market']} to "
        f"{high_scenario['impact_ref_bps']:.2f} bps for {high_scenario['market']}. Across "
        f"{len(lambda_df)} minute-level regressions the median slope is {median_lambda:.3f} "
        f"return bps per basis point of signed participation at a median R-squared of "
        f"{median_r2:.4f}, and the cross-sectional slope against dollar turnover is {slope:.2f} "
        f"with a 95% interval from {slope_low:.2f} to {slope_high:.2f}. The first and last thirty "
        f"minutes of the session carry {boundary_share:.1%} of its volume."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **使用成本模型前，先确定哪些输入可以测量。** 波动率、成交量和订单规模可从市场数据中取得。冲击系数则不同：它是订单实际成交价与决定发单时价格的比值。没有自己的执行记录，无论把系数报得多精确，它都仍是一项假设。
#
# 2. **在同一时段内测得的两个量，无法证明其中一个导致了另一个。** 同一分钟内，带符号订单流与收益会一起变动，而在这一分钟到来的消息可以同时引起两者变动。要区分暂时性冲击与永久性冲击，需要知道订单执行结束后发生了什么，分钟线不提供这类信息。
#
# 3. **解读横截面斜率时，要结合其区间，并检查拟合时剔除了哪些标的。** 如果区间包含零，即使斜率符号符合理论预测，也不足以作为证据。对系数取对数会自动排除所有系数估计为负的标的。报告斜率时应同时列出被排除的标的数量。
#
# 4. **稳健拟合与 R² 采用不同的准则。** Huber 回归限制极端观测的影响，因此其拟合直线不以平方误差最小为目标，相应的 R² 可以为负。这是估计器本身的性质，不能据此判定拟合失败，也不应为了让数字更好看而改用最小二乘法。
#
# 5. **用实际执行时段内的成交量计算参与率。** 成交量集中在开盘和收盘，因此同一笔订单占午间一小时成交量的比例，远高于按全天平均成交量推算的比例。用日成交量估算成本，会低估在清淡时段执行订单所付出的成本。
#
# 6. **先让成本模型在同一参考点给出相同成本，再比较曲线形状。** 系数不同的线性模型和平方根模型同时存在尺度与形状两种差异。让两者在某一点相等，剩下的差异就来自曲线形状。正是形状决定了按常规订单规模校准的模型对大额订单成本估计得偏乐观还是偏悲观。
#
# 7. **报告容量时，要说明所依据的资本规模、换手率和参与率上限。** 容量并非市场的固有属性，而是给定毛收益与模型估算成本相等时的资本规模。三个输入中任何一项改变，容量都会变化。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 冲击系数是预先设定的，未经估计。本笔记本中所有冲击和容量水平都随相应系数按比例变化，因此相对排序比绝对水平更有依据。
# - 分钟级回归只覆盖一个市场的一个季度。波动率因时期而异，订单流与收益的关系也随之变化。
# - 交易方向通过逐笔价格规则推断，该规则会误判在买卖价差内或恰好在最优买卖报价上成交的交易方向。某一分钟的方向一旦判错，其订单流就会带着错误的符号进入回归。
# - 波动率和成交量的计算窗口均止于所描述的交易日，因此它们概括的是样本情况，无法代表策略在当天早晨已经掌握的信息。
# - 容量分析假设，在每个标的集合内，交易量按各标的美元成交额的比例分配，所有标的采用同一参与率。集中交易少数标的的策略会比这些曲线所显示的早得多就触及容量上限。
# - 给定的参与率上限将平方根模型外推到远超其建模依据的订单规模。曲线终点代表预设的上限，未经实测。
#
# **下一步：** `04_vwap_twap_execution` 将根据这里展示的成交量分布构建执行计划，把一笔订单分散到各时段执行。
#
# **教材：** 第 18 章，第 18.3、18.4 和 18.8 节。
