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
# <a id="sp-500-options-cost-sensitivity"></a>
#
# # 标普 500 期权：成本敏感性
#
# 卖出一个平值跨式组合所收权利金仅为标的价值的几个百分点，而对应合约的买卖报价价差占权利金的比例相当大。因此，相比使用哪种模型，交易者实际支付了报价价差的多少，往往更能左右策略结果。本笔记本为每个模型族取一个策略，在两种期权标的池上分别按声明的各档价差比例重跑，测量这种依赖。
#
# 期权成本与书中其他地方的股票惯例有两处不同。一是以成本占期权权利金的比例计量，不能按名义本金的基点数计量，因为权利金与名义本金相差一个数量级以上。二是在持有到期的构造中，几乎每个仓位都只在入场时支付价差：合约到期按内在价值现金结算，现金结算并不构成交易，所以没有需要跨越的平仓报价。例外是报价链在到期日前终止的合约，引擎会按最后的卖价买回，并计入平仓价差和佣金。这只占少数，所以该成本维度几乎全部摩擦仍来自开仓成交，但下方曲线不只反映开仓成本。网格会同时调整两项费用，平仓同样使用 `option_spread_fraction` 字段。
#
# 成本变体属于诊断，不会加入用来选择策略的候选集合。事后调整成本假设再保留最有利的答案，相当于挑结果。相关解读见 `18_strategy_analysis`。
#
# **学习目标**
#
# - 用工具自身报价所对应的单位表达交易成本，并说明在哪一侧交易中承担该成本。
# - 让固定策略在预先声明的成本网格上重跑，通过配对收益序列测量敏感性。
# - 将敏感性遍历与用于策略选择的候选集合分开。
#
# **书中对应内容**：第 18 章。
#
# **前置步骤**：[`14_risk_management`](14_risk_management.ipynb) 是最后一个可能向候选池添加运行的阶段，实际没有新增；其上游是 [`13_portfolio_management`](13_portfolio_management.ipynb) 和 [`12_backtest`](12_backtest.ipynb)。本笔记本在四个回测阶段中最后运行，所有选择均已完成，因此后续阶段不能再给这里报告成本敏感性的策略重新排名。输入是 `12_backtest` 发布的完整基准集合。

# %%
# 中文说明
# 执行预先声明的标普 500 期权成本敏感性回测集合。
"""Execute the declared S&P 500 options cost-sensitivity population."""

import plotly.express as px
import polars as pl

from case_studies.research import OfficialPopulation, Result, supersedes_for_run
from case_studies.sp500_options.research_workflow import (
    ALL_LABELS,
    open_study,
    preview_baseline_candidates,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.utils.sweep_config import get_htm_cost_cascade
from utils.style import COLORS, show_plotly_with_alt

CASE_STUDY = "sp500_options"
BASELINE_POPULATION = "sp500-options-baseline-validation-v1"
COST_POPULATION = "sp500-options-cost-sensitivity-validation-v1"

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_LABELS: list[str] = []
PREVIEW_MAX_BASELINE_CONFIGS = 0
PREVIEW_COST_FRACTIONS: tuple[float, ...] = (0.203,)
PREVIEW_UNIVERSES: tuple[str, ...] = ("liquid",)
# 本次运行将取代的版本。同一名称下的集合不可任意改变，若重跑时成员已变，必须说明替换哪一代；拒绝消息会给出当前哈希。只有登记库从未使用过此名称时，空值才正确。笔记本过去发布集合时完全不声明 supersedes，因而上游首次改动造成基准标识改变时，刚算好的结果便无法登记；修正标签缓冲期时确实发生过。与 `12_backtest` 和 `13_portfolio_management` 携带的声明一样，一旦被授权的运行成功，这项授权当即成为旧版本的声明。
SUPERSEDES_COST_POPULATION: str = ""

# %% [markdown]
# <a id="one-strategy-per-model-family"></a>
#
# ## 每个模型族选一个代表策略
#
# 遍历只对每族的一个代表执行，不使用整个基准集合；这里要问的是成本假设怎样影响结果，不是哪个模型回答得最好。每族选择基准夏普比率最高的成员，完全相同则由回测标识打破平局，因而只凭候选集合就能复现选择。
#
# 每族保留一个，而非所有模型共选一个代表，才可把各条曲线放在一起解读：如果成本敏感性主要由模型而非工具决定，四条曲线就会分开。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_BASELINE_CONFIGS:
        raise ValueError("canonical execution cannot declare preview reductions")
    population = OfficialPopulation.one(study, name=BASELINE_POPULATION)
    baseline_hashes = population.require_complete()
    baseline = study.backtests.table().filter(pl.col("backtest_hash").is_in(baseline_hashes))
elif EXECUTION_TIER == "preview":
    if not WORKSPACE or not PREVIEW_LABELS or PREVIEW_MAX_BASELINE_CONFIGS < 1:
        raise ValueError(
            "preview execution requires WORKSPACE, PREVIEW_LABELS and PREVIEW_MAX_BASELINE_CONFIGS"
        )
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    baseline = preview_baseline_candidates(
        study, labels=PREVIEW_LABELS, limit=PREVIEW_MAX_BASELINE_CONFIGS
    )
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
if baseline.is_empty() or baseline.filter(~pl.col("complete")).height:
    raise RuntimeError("cost sensitivity requires complete baseline results")
if baseline.get_column("sharpe").null_count():
    raise RuntimeError("a baseline result carries no Sharpe ratio")

representatives = (
    baseline.sort("sharpe", "backtest_hash", descending=[True, False])
    .group_by("family", maintain_order=True)
    .head(1)
    .sort("family")
)

# %% tags=["results"]
representatives.select(
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "sharpe",
    "backtest_hash",
)

# %% [markdown]
# <a id="the-cost-grid"></a>
#
# ## 成本网格
#
# **价差比例**指假设开仓交易支付报价半价差的比例。网格最高档按完整报价成交，最低档接近中间价；最低档大致对应平值股票期权算法执行中测得的有效价差与报价价差之比。下方打印网格两端及各中间值。其他成本，即按张收取的期权佣金、按股收取的股票佣金，以及每次 delta 对冲交易标的证券时支付的半价差，均固定在配置值。沿同一条曲线只改变价差比例。
#
# **标的池**是同一问题的第二个考察层次。`full` 在整个平值跨式合约截面上核算；`liquid` 仅保留每个决策日报价半价差最窄的五分之一。`12_backtest` 的正式策略限定为 `liquid`；这里实际测量这一限制的代价与收益。
#
# 所有请求都使用成本阶梯自身固定的集中度，以便横向比较曲线。各曲线不能与其代表策略原本来自的基准作配对比较，因为两者持有标的数量不同。

# %%
cascade = get_htm_cost_cascade(CASE_STUDY)
cost_fractions = tuple(float(value) for value in cascade["cost_fractions"])
universes = tuple(str(value) for value in cascade["universes"])
cost_top_k = int(cascade["top_k"])
if EXECUTION_TIER == "preview":
    cost_fractions = PREVIEW_COST_FRACTIONS
    universes = PREVIEW_UNIVERSES
if not cost_fractions or not universes:
    raise ValueError("cost-sensitivity request axes cannot be empty")
# 显示文字：支付报价半价差的比例：`{list(cost_fractions)}`
print(f"Spread fractions of the quoted half-spread: {list(cost_fractions)}")
# 显示文字：标的池：`{list(universes)}`；每个决策日持有标的数：`{cost_top_k}`
print(f"Universes: {list(universes)}; symbols held per decision date: {cost_top_k}")

# %% [markdown]
# <a id="the-requests"></a>
#
# ## 构造请求
#
# 每种代表策略、标的池、价差比例的组合对应一项请求。从代表策略的信号出发，覆盖三个字段：标的池限制、集中度和价差比例。对于同一代表及同一标的池，只有比例变化，这才构成一条曲线。
#
# **为何采用这四个比例。** 它们是具有明确执行含义的锚点。`1.0` 表示支付完整报价价差，即可立即成交的订单没有得到任何价格改善时的成本。`0.75` 接近总体平均的有效价差与报价价差比，代表普通执行。`0.203` 是平值股票期权算法执行研究中报告的最佳情况，对策略是否可行尤为关键：如果只有这一档能存活，交易台的执行必须达到观测到的最佳水平。`0.5` 插在中间两种情形之间，避免只靠三个点解读曲线。
#
# **标的池轴提出的是第二个问题。** `full` 对策略选中的所有标的核算成本；`liquid` 则在每次调仓时只保留报价半价差最低的五分之一。如果策略仅在流动性子集上能覆盖成本，它已是一项规模更小、与上游所选策略不同的策略。将两种结果并列，可以避免把它描述成“同一策略只需更优惠的成本假设”。

# %%
request_rows = []
for row in representatives.iter_rows(named=True):
    baseline_result = Result.open(
        study,
        row["backtest_hash"],
        include_preview=EXECUTION_TIER == "preview",
    )
    base_signal = baseline_result.spec()["strategy"]["signal"]
    for universe in universes:
        if universe not in {"full", "liquid"}:
            raise ValueError(f"unsupported option cost universe {universe!r}")
        for fraction in cost_fractions:
            signal = dict(base_signal)
            if universe == "liquid":
                signal["universe_filter"] = "liquid"
            else:
                signal.pop("universe_filter", None)
            signal["top_k"] = cost_top_k
            signal["option_spread_fraction"] = fraction
            request_rows.append(
                {
                    "request_name": f"{row['family']}-{universe}-spread-{fraction:g}",
                    "prediction_hash": row["prediction_hash"],
                    "label": row["label"],
                    "family": row["family"],
                    "universe": universe,
                    "spread_fraction": fraction,
                    "signal": signal,
                    "allocation": None,
                    "risk": None,
                    "costs": None,
                    "chapter": "ch18",
                }
            )
requests = strategy_request_frame(request_rows)
# 显示文字：`{requests.height}` 项请求：`{representatives.height}` 个模型族 × `{len(universes)}` 个标的池 × `{len(cost_fractions)}` 档比例
print(
    f"{requests.height} requests: {representatives.height} families x "
    f"{len(universes)} universes x {len(cost_fractions)} fractions"
)

# %% [markdown]
# <a id="execute"></a>
#
# ## 执行
#
# 每项请求都单独解析合约，因为标的池限制会改变哪些标的合格，集中度则改变持有数量。发布前，引擎会检验配对期权的完整生命周期，核实每一份入选合约最后要么现金结算、要么平仓，并检查保留下来的对冲及全部成本输入。
#
# **每项请求都重新解析合约，才能如实比较，这也是执行较慢的原因。** 如果只解析一次再按不同假设重新计价，回答的仅是同一批合约在不同成本下如何表现。这里的问题更广：一旦限定流动性，策略实际持有的期权就变了，并不是用较低的成本持有原来的期权。请求间共用同一合约集会掩盖这种替换，最终报告一个策略本就不会持有的组合的成本。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=COST_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=COST_POPULATION,
        declared=SUPERSEDES_COST_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
catalog = execution.catalog_rows.sort("request_name")
if catalog.height != requests.height or catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("cost execution did not publish every declared request")

# %% [markdown]
# <a id="what-the-run-produced"></a>
#
# ## 运行结果
#
# 重点看各条曲线的斜率。斜率体现结果在多大程度上取决于执行质量；在同一比例下，两个标的池之间的差距体现引入流动性筛选的效果。每个点都有引擎为每次回测登记的分块自助法夏普比率区间，下方以 `ci95_lo` 和 `ci95_hi` 报告。因此应根据误差棒判断其区间是否完全高于零，不要仅凭点的位置猜测。相邻价差比例下的区间共用收益序列，所以沿同一条线的区间不独立：区间说明每个点各自有多确定，不能检验同一条线上的两点是否存在差异。

# %%
cost_curve = (
    study.backtests.table(include_preview=EXECUTION_TIER == "preview")
    .select("backtest_hash", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi")
    .join(catalog.select("request_name", "backtest_hash"), on="backtest_hash", how="inner")
    .join(
        requests.select("request_name", "family", "universe", "spread_fraction"),
        on="request_name",
        how="inner",
    )
    .sort("family", "universe", "spread_fraction")
)
interval_columns = ["sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"]
if (
    cost_curve.height != catalog.height
    or cost_curve.select(interval_columns).null_count().sum_horizontal().sum()
):
    raise RuntimeError("the published cost population is missing rows or Sharpe metrics")

# %% tags=["results"]
cost_curve.select(
    "family",
    "universe",
    "spread_fraction",
    "sharpe",
    pl.col("sharpe_ci95_lo").alias("ci95_lo"),
    pl.col("sharpe_ci95_hi").alias("ci95_hi"),
    (pl.col("sharpe_ci95_lo") > 0).alias("clears_zero"),
).sort("family", "universe", "spread_fraction")

# %%
cost_figure = px.line(
    cost_curve.with_columns(
        ci95_upper=pl.col("sharpe_ci95_hi") - pl.col("sharpe"),
        ci95_lower=pl.col("sharpe") - pl.col("sharpe_ci95_lo"),
    ),
    x="spread_fraction",
    y="sharpe",
    color="family",
    line_dash="universe",
    markers=True,
    error_y="ci95_upper",
    error_y_minus="ci95_lower",
    hover_data=["backtest_hash", "sharpe_ci95_lo", "sharpe_ci95_hi"],
)
cost_figure.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：验证集夏普比率与开仓支付的报价价差比例
# 显示文字：模型族／标的池
cost_figure.update_layout(
    title="Validation Sharpe against the share of the quoted spread paid on entry",
    height=520,
    width=1000,
    margin=dict(t=70),
    legend_title_text="family / universe",
)
# 显示文字：开仓支付的期权报价半价差比例
cost_figure.update_xaxes(title_text="Fraction of the quoted option half-spread paid on entry")
# 显示文字：验证期夏普比率
cost_figure.update_yaxes(title_text="Validation Sharpe")
# 显示文字：折线图展示验证集夏普比率如何随开仓支付的期权报价半价差比例变化。每个模型族与期权标的池的组合对应一条线，每个点的误差棒为分块自助法夏普比率区间。
show_plotly_with_alt(
    cost_figure,
    "Line chart of validation Sharpe against the fraction of the quoted option half-spread paid "
    "on entry, one line per model family and option universe, each point carrying its "
    "block-bootstrap Sharpe interval as an error bar.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 成本须用相应工具报价所依据的单位表达。若将名义本金基点惯例直接用于期权权利金，摩擦就会因权利金与名义本金之比而被错误计量；平值跨式组合中，两种基数相差很大。
# - 凡是持有至到期并结算的仓位都不支付平仓侧价差，因此执行质量几乎全体现在开仓成交中。这取决于策略构造，也取决于合约确实走到到期日；若报价链提前结束，仍要买回合约，和其他平仓交易一样支付该侧价差。
# - 只要敏感性网格不参与策略选择，就能用它评估稳健性。一旦观察结果后仍允许挑选成本假设，网格就变成了参数搜索。
#
# **已知局限**：价差比例是参考已发表的执行研究校准后设定的假设，并非本策略真实取得的成交结果。曲线给出各假设下的结果，无法决定哪一档在现实中成立。对冲价差和两种佣金固定不变，均已包含在每个点中，无法沿某条轴单独识别其贡献。
