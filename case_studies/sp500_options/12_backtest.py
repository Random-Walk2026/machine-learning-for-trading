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
# <a id="sp-500-options-equal-weight-baseline-backtests"></a>
#
# # 标普 500 期权：等权基准回测
#
# 从 `06_linear` 到 `09b_patchtst` 拟合的每个模型都产生了一组决策日收益预测。本笔记本将每个预测集转为可交易策略，测量实际赚取的收益，让各模型族能按盈亏而非只按秩相关比较。
#
# 所有模型沿用同一策略。每周决策日按预测收益排序，在流动性期权标的池内保留评分最高的标的，以相同权重分别卖出一个平值跨式组合，即相同行权价、相同到期日的一份看涨期权和一份看跌期权。跨式组合持有到期，按内在价值现金结算。每个交易日收盘测量对标的的 delta，超出阈值时才对冲。不同请求之间只改变持有标的数量。
#
# 本次运行发布一个具名、成员不可变的回测集合。`13_portfolio_management` 和 `15_costs` 按名称解析这一集合并在其基础上继续处理，`18_strategy_analysis` 才对结果作排序和解释。
#
# **学习目标**
#
# - 将已登记预测集解析为具体要交易的期权合约，检查实际交易区间与给预测评分的区间是否一致。
# - 从案例配置读取集中度网格，不在笔记本中临时选择。
# - 将回测作为具名集合发布，在执行第一项回测以前固定所有成员，后续比较不能悄悄增减成员。
#
# **书中对应内容**：第 16 章。
#
# **前置条件**：`06_linear`、`07_gbm`、`08_tabular_dl` 及三份序列模型笔记本发布的完整正式预测集合。

# %%
# 中文说明
# 执行标普 500 期权案例完整的等权基准回测集合。
"""Execute the complete S&P 500 options equal-weight baseline population."""

import plotly.express as px
import polars as pl

from case_studies.research import supersedes_for_run
from case_studies.sp500_options.research_workflow import (
    ALL_LABELS,
    official_prediction_catalog,
    open_study,
    option_decision_dates,
    option_trade_calendar,
    preview_prediction_candidates,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.sweep_config import get_top_k_values_for, get_universe_filters_for
from utils.style import COLORS, show_plotly_with_alt

CASE_STUDY = "sp500_options"
PRIMARY_LABEL = "ret_to_expiry"
BASELINE_POPULATION = "sp500-options-baseline-validation-v1"
MODEL_POPULATIONS = (
    "sp500-options-linear-validation-v1",
    "sp500-options-gbm-validation-v1",
    "sp500-options-tabular-dl-validation-v1",
    "sp500-options-sequence-validation-v1",
)

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_LABELS: list[str] = []
PREVIEW_MAX_PREDICTIONS = 0

# 基准集合在同一名称下不可任意改变，若本次运行的成员发生变化，必须声明取代哪一代。上游凡改变回测标识，成员标识都会跟着变。本例是 `02_labels` 修正了结算逻辑，引起所有训练标识乃至下方请求所解析的全部预测都随之改变。首次建立快照时留空。
SUPERSEDES_BASELINE_POPULATION: str = ""

# %% [markdown]
# <a id="which-predictions-are-traded"></a>
#
# ## 交易哪些预测
#
# 集合是一份具名预测集清单，由执行拟合的笔记本写入登记库，此后成员不可改变。按名称解析四个集合，而非查询登记库里碰巧有什么，才能复现这次运行：后来加入的预测集不能混进比较，预期成员缺失则会报错，不会在无人察觉时缩小集合。
#
# 预览结果不进入任何正式集合，所以预览运行没有集合可解析。预览声明交易哪个标签、取该标签多少个配置，再由 `preview_prediction_candidates` 从同一工作区预览建模阶段登记的内容中选取。若以哈希指定，就会绑定到生成这些结果的机器，因为哈希是实际运行的属性，无法事先声明。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_PREDICTIONS:
        raise ValueError("canonical execution cannot declare preview reductions")
    predictions = official_prediction_catalog(study, MODEL_POPULATIONS)
elif EXECUTION_TIER == "preview":
    if not WORKSPACE or not PREVIEW_LABELS or PREVIEW_MAX_PREDICTIONS < 1:
        raise ValueError(
            "preview execution requires WORKSPACE, PREVIEW_LABELS and PREVIEW_MAX_PREDICTIONS"
        )
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    predictions = preview_prediction_candidates(
        study, labels=PREVIEW_LABELS, limit=PREVIEW_MAX_PREDICTIONS
    )
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
if predictions.filter(~pl.col("complete")).height:
    raise RuntimeError("baseline requests contain incomplete predictions")

# %% [markdown]
# 每个模型族为其每一配置、每一保存的检查点提供一个预测集。因此下表统计四个集合的成员数，并未逐个列出成员。

# %% tags=["results"]
population_summary = (
    predictions.group_by("family")
    .agg(
        configurations=pl.col("config_name").n_unique(),
        checkpoints_per_configuration=(pl.len() / pl.col("config_name").n_unique()).round(1),
        prediction_sets=pl.len(),
    )
    .sort("family")
)
population_summary

# %% [markdown]
# <a id="the-interval-the-strategy-trades"></a>
#
# ## 策略实际交易的区间
#
# 只有当实际交易区间与预测评分所覆盖的区间一致时，回测才有意义。本例在构造时就将两者绑定，下表中的日期遵循以下约定：
#
# - **决策日**：预测集每周覆盖的最后一个交易日。该日收盘提供模型获准使用的最后一项信息。如果预测集覆盖周五，决策日就是周五，否则为此前最后一个有数据的交易日。预测在决策日评分。
# - **入场日**：下一交易日收盘，届时实际卖出跨式组合。任何交易都不会以生成信号时的价格成交。
#
# 采用下一交易日收盘价成交，是因为这套期权链数据没有开盘价。AlgoSeek 期权数据每天为每份合约提供一条收盘报价，包括 `LastBidPrice`、`LastAskPrice`、`LastMidPrice`，不含开盘价、最高价或最低价。因此，下一交易日开盘成交所需的价格在数据中根本不存在。这一点值得说明，因为延迟一个交易日到收盘才成交，表面上也像是出于保守考虑。读者若以为这是主动采取的保守假设，就可能误以为可以放宽它。这里没有放宽的余地。`config/setup.yaml` 中的 `execution_delay: next_session_close` 为引擎记录了同一约束，引擎将其解析为 `next_bar` 执行模式。
#
# - **到期日**：按两条期权腿的内在价值现金结算，仓位随之结束。现金结算不涉及交易，所以持有至到期的合约不承担平仓端的期权价差。若报价历史在合约到期日前终止，仓位就无法持有到期。引擎会按最后一次卖方报价买回仓位，并计入平仓价差和佣金，因为这与一笔往返交易的平仓操作及其成交价格相同。
#
# 在入场至到期之间，每个交易日收盘时都会测量跨式组合的净 delta。只有当净 delta 突破阈值时，才交易标的资产进行对冲。因此，回测盯市使用的是恰好覆盖入场至到期区间的标的资产每日收盘价。
#
# 交易日程取自实际用于交易的预测集，因为引擎从该预测集读取日程。`weekly_friday` 指预测集每周实际覆盖的最后一个交易日，因此，未覆盖周五的预测集会在该周周四入场。合约产物包含每个交易日，任何预测集都未覆盖的交易日不会有仓位入场。（译注：本段原文写作“周四入场”。按前文的日期约定，若周四是该周最后一个有预测的交易日，周四应为决策日，实际成交在下一交易日收盘。两处对入场时点的表述不一致。）
#
# 出于同样的原因，应先应用下方的标的池筛选。该筛选与价格记录做半连接。如果某个决策日的记录被全部筛除，引擎当天就不会排序，这也可能使一周内最后一个可用交易日提前。

# %%
prices = load_backtest_prices_for(CASE_STUDY, PRIMARY_LABEL, split="validation")
universe_filters = get_universe_filters_for(CASE_STUDY)
if universe_filters != ["liquid"]:
    raise ValueError(f"the canonical option universe must be liquid alone, got {universe_filters}")
decision_dates = option_decision_dates(
    study,
    predictions.get_column("prediction_hash"),
    prices=prices,
    signal={"universe_filter": universe_filters[0]},
)
trade_calendar = option_trade_calendar(decision_dates)
sessions = prices.get_column("timestamp").cast(pl.Date).unique().sort().to_frame("session")
# 窗口接近结束时建立的跨式组合会在最后一个有价格的交易日之后到期。因此持有期仅基于在窗口内既入场又到期的候选计算。
holding = (
    trade_calendar.join(
        sessions.with_row_index("entry_session").rename({"session": "entry_date"}),
        on="entry_date",
        how="inner",
    )
    .join(
        sessions.with_row_index("exit_session").rename({"session": "expiration"}),
        on="expiration",
        how="inner",
    )
    .with_columns((pl.col("exit_session") - pl.col("entry_session") + 1).alias("sessions_held"))
)
if holding.is_empty():
    raise RuntimeError("no candidate straddle resolves to sessions in the validation calendar")
if holding.filter(pl.col("sessions_held") < 2).height:
    raise RuntimeError("a candidate straddle expires on the session it is entered")

# %% [markdown]
# 这幅图应重点看分布跨度。策略的持有期取决于到期日历，不能自行指定固定期限，因此某些交易区间远长于另一些区间；在各区间的每一天里，都要承担一天的 gamma 敞口成本。

# %%
holding_figure = px.histogram(
    holding.select("sessions_held"),
    x="sessions_held",
    nbins=int(holding.get_column("sessions_held").max()),
    color_discrete_sequence=[COLORS["blue"]],
)
# 显示文字：候选跨式组合从入场至到期的交易日数分布
holding_figure.update_layout(
    title="Sessions from entry to expiration across candidate straddles",
    height=420,
    width=900,
    bargap=0.05,
    margin=dict(t=70),
)
# 显示文字：持有交易日数
holding_figure.update_xaxes(title_text="Trading sessions held")
# 显示文字：候选跨式组合数
holding_figure.update_yaxes(title_text="Candidate straddles")
# 显示文字：直方图展示验证期内各候选跨式组合从入场到到期持有了多少个交易日。
show_plotly_with_alt(
    holding_figure,
    "Histogram of the number of trading sessions each candidate straddle is held from entry "
    "to expiration, over the validation period.",
)

# %% [markdown]
# <a id="how-many-symbols-to-hold"></a>
#
# ## 持有多少个标的
#
# `top_k` 指一个决策日对多少个标的卖出跨式组合，是下方请求之间唯一改变的字段，在分散程度与流动性之间作取舍。`top_k` 较小，组合集中于模型评分最高的标的；较大，则信号分散到模型排序不太有把握的标的。网格来自 `config/setup.yaml`，这里只演示遍历。
#
# 标的池筛选是单独约束，这里不遍历。`setup.yaml` 将正式策略限定于流动性子集，即每个决策日报价半价差最窄的五分之一标的，因为完整截面上的往返交易成本会吞噬策略收取的权利金。完整截面与流动性子集的成本比较见 `15_costs`。

# %%
n_symbols = prices.get_column("symbol").n_unique()
top_k_values = get_top_k_values_for(CASE_STUDY, PRIMARY_LABEL, n_symbols)
if not top_k_values:
    raise ValueError(
        f"backtest.sweep.top_k_grid[{PRIMARY_LABEL!r}] declares no value below the "
        f"{n_symbols} symbols quoted in the validation universe"
    )
# 显示文字：标的池：`{n_symbols}` 个有报价标的，每个日期仅保留流动性子集
print(f"Universe: {n_symbols} symbols quoted, restricted to the liquid subset each date")
# 显示文字：集中度网格：每个决策日持有 `{top_k_values}` 个标的
print(f"Concentration grid: {top_k_values} symbols held per decision date")

# %% [markdown]
# <a id="the-requests"></a>
#
# ## 构造请求
#
# 每个预测集与集中度的组合对应一项请求。请求完整携带信号，包括排名方式、保留标的数量和标的池约束。由请求本身确定实际运行的策略，不能依赖外部默认值。下游强制持有到期：如果请求声明提前退出，会被拒绝执行。

# %%
request_rows = []
for row in predictions.iter_rows(named=True):
    for top_k in top_k_values:
        request_rows.append(
            {
                "request_name": f"{row['prediction_hash']}-top{top_k}-liquid",
                "prediction_hash": row["prediction_hash"],
                "label": row["label"],
                "top_k": top_k,
                "signal": {
                    "method": "equal_weight_top_k",
                    "top_k": top_k,
                    "direction": "long_only",
                    "long_short": False,
                    "universe_filter": "liquid",
                },
                "allocation": None,
                "risk": None,
                "costs": None,
                "chapter": "ch16",
            }
        )
requests = strategy_request_frame(request_rows)
# 显示文字：`{requests.height}` 项请求：`{predictions.height}` 个预测集 × `{len(top_k_values)}` 个 k 值
print(f"{requests.height} requests: {predictions.height} prediction sets x {len(top_k_values)} k")

# %% [markdown]
# <a id="execute"></a>
#
# ## 执行
#
# 每项请求先把预测解析为具体期权合约，并在任何核算发生前将这一解析发布成独立的决策产物，从而把交易什么与交易赚多少分开记录。随后引擎按每日中间价盯市两条期权腿，到期按内在价值结算，跨交易日保留对冲仓位，并收取开仓期权价差以及每次实际交易对冲标的时的价差。
#
# 正式运行会在第一项回测开始以前计算并写入集合成员。因此中断后恢复仍对同一集合继续，不会把缩短的集合冒充完整集合发布。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=BASELINE_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=BASELINE_POPULATION,
        declared=SUPERSEDES_BASELINE_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
catalog = execution.catalog_rows.sort("request_name")
if catalog.height != requests.height or catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("baseline execution did not publish every declared request")

# %% [markdown]
# <a id="what-the-run-produced"></a>
#
# ## 运行结果
#
# 下方夏普比率是网格遍历的原始结果。这里不排序，也不偏好任何配置。选择必须考虑各估计的不确定性和搜索过的配置数量，两者由 `18_strategy_analysis` 计算。

# %%
published = (
    study.backtests.table(include_preview=EXECUTION_TIER == "preview")
    .filter(pl.col("backtest_hash").is_in(catalog.get_column("backtest_hash").to_list()))
    .select("family", "config_name", "sharpe", "backtest_hash")
    .join(catalog.select("request_name", "backtest_hash"), on="backtest_hash", how="inner")
    .join(requests.select("request_name", "top_k"), on="request_name", how="inner")
    .drop("request_name")
)
if published.height != catalog.height or published.get_column("sharpe").null_count():
    raise RuntimeError("the published baseline population is missing rows or Sharpe metrics")

# %% tags=["results"]
baseline_spread = (
    published.group_by("family", "top_k")
    .agg(
        backtests=pl.len(),
        sharpe_median=pl.col("sharpe").median(),
        sharpe_min=pl.col("sharpe").min(),
        sharpe_max=pl.col("sharpe").max(),
    )
    .sort("family", "top_k")
)
baseline_spread

# %%
sharpe_figure = px.strip(
    published.with_columns(concentration=pl.col("top_k").cast(pl.String)).sort("family", "top_k"),
    x="sharpe",
    y="family",
    color="concentration",
    hover_data=["config_name", "backtest_hash"],
    color_discrete_sequence=[COLORS["blue"], COLORS["amber"], COLORS["copper"]],
)
sharpe_figure.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：按模型族和集中度比较等权基准的验证集夏普比率
# 显示文字：持有标的数
sharpe_figure.update_layout(
    title="Validation Sharpe of the equal-weight baseline, by family and concentration",
    height=520,
    width=1000,
    margin=dict(t=70),
    legend_title_text="symbols held",
)
# 显示文字：验证期夏普比率
sharpe_figure.update_xaxes(title_text="Validation Sharpe")
# 显示文字：模型族
sharpe_figure.update_yaxes(title_text="Model family")
# 显示文字：条带散点图展示各项等权基准回测的验证集夏普比率，每行代表一个模型族，颜色区分每个决策日持有的标的数量。
show_plotly_with_alt(
    sharpe_figure,
    "Strip plot of validation Sharpe for every equal-weight baseline backtest, one row per "
    "model family, coloured by the number of symbols held per decision date.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 预测集只有落实到具体日期和具体合约才成为策略；单独发布解析结果，便于分别查验交易与收益。
# - 在执行前固定集合，后续笔记本才能确认自己比较了全部成员。零散的重跑不能增添成员，运行失败也不能缩小集合。
# - 此处只改变集中度网格。配置权重、成本假设及风险叠加分别在相应笔记本里检验，使两项结果的差异能归因于单个字段。
#
# **已知局限**：每项结果都是无区间的验证期估计，不能据此宣称某模型族或集中度更好。流动性标的池是从配置继承的建模假设，其成本由 `15_costs` 量化。
