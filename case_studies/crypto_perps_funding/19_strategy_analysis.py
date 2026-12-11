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
# <a id="crypto-perpetuals-what-the-search-actually-found"></a>
#
# # 加密货币永续合约：策略搜索究竟发现了什么
#
# 前四个笔记本逐步缩小了候选范围。[`13_backtest`](13_backtest.ipynb) 对每个预测集都按等权配置回测，[`14_portfolio_management`](14_portfolio_management.ipynb) 对入围配置尝试了六种仓位分配方法，[`15_risk_management`](15_risk_management.ipynb) 尝试了十四种提前平仓的方法，[`16_costs`](16_costs.ipynb) 则考察了最终入围的配置能承受多大的交易摩擦。本笔记本做出整个案例研究要做的那个选择，然后说明这个选择究竟有多可信。
#
# **后半部分才是重点。** 在同一个验证期内给数百次回测排序，总能找出一个最高值。这个数值能否作为证据，取决于它是从多少个候选中选出的、它自身的置信区间有多宽，以及校正选择偏差后还剩多少。只报告选中的那一行，却不交代这三点，正是本笔记本要避免的错误。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 跨标签选出一个配置，并说明为什么标签是配置的一部分，而不是单独的选择维度。
# - 用区间而非点估计来解读夏普比率，并说明该区间涵盖哪种不确定性。
# - 校正选择偏差，并说明当原始值已经为负时，校正后的数值意味着什么。
# - 区分永续合约策略从价格变动和资金费中分别获得的收益。
#
# **对应章节**：第 20 章（策略综合分析）。
#
# **前置条件**：[`15_risk_management`](15_risk_management.ipynb) 已为每个标签冻结了一个涵盖全部三个筛选阶段的候选集。
#
# **写入内容**：一个包含整个筛选池的候选集。不运行回测，不训练模型，也不在留出集上评估。

# %%
# 中文说明
# 从已冻结的验证候选池中选出并评估一个加密货币永续合约策略配置。
"""Select and assess one crypto perpetuals configuration from the frozen validation pool."""

import sqlite3
from contextlib import closing

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
)
from case_studies.research import (
    HORIZON_DEPENDENT_PROTOCOL_FIELDS,
    CandidateSet,
    Result,
    candidate_set_supersedes,
    open_study,
)
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from case_studies.utils.uncertainty import (
    annualize_per_period_sharpe_fields,
    compute_backtest_uncertainty,
    compute_cohort_metrics,
    load_daily_returns_with_timestamp,
    periods_per_year_from_setup,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 此处指定本次运行要替换 `crypto-final-selection` 的哪一代。该候选池的成员是四个最终验证候选集的并集。在 `15_risk_management` 中，各标签的入选规则所考察的候选网格不再涵盖注册表中该标签的所有记录，因此这四个集合的成员发生了变化，候选池也随之变化。替换声明写在这里，而不在运行时传入，因为 `supersedes` 参与确定代际标识。如果重跑时漏掉了原有声明，算出的哈希值就会与已登记记录的哈希值不同，重跑也会被拒绝。
# 此处已留空，并保持为空。为在阶段 04 重新构建留出集结果，注册表已经重置，因此下列各名称均从第一代开始发布，没有旧代需要替换。只有重跑改变了某个已有名称对应的成员集合时，才需要作出替换声明。重跑被拒绝时会打印该名称和哈希值。声明由共享解析器处理，而不直接传入，因为读者新克隆的仓库中没有可供替换的旧代。
SUPERSEDES: str = ""

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)
labels = list(LABELS) if LABELS else list(ALL_LABELS)
# 本次运行写入并读回自身结果的位置：正式运行使用已发布的案例目录，其他运行使用隔离的预览目录。两个执行层级的 `study.root` 都指向已发布的目录，因此预览运行若从这里读取，就会读到别的运行的注册表。
STORAGE_ROOT = study.storage_root(study.execution_tier)
periods_per_year = periods_per_year_from_setup("crypto_perps_funding")

# %% [markdown]
# <a id="1-one-pool-four-labels"></a>
#
# ## 1. 一个候选池，四个标签
#
# 每个标签都有自己的冻结候选集，涵盖基准、仓位分配和风险叠加三个阶段。筛选的目的是**为整个案例研究选出一个配置**，而非为每个标签各选一个。因此，四个候选集合并为一个池来比较，标签由选中的那一行决定。
#
# 这四个标签并不是同一实验中可以互换的输入。`fwd_ret_8h` 和 `fwd_ret_24h` 是不同期限的连续收益率；`fwd_dir_8h` 和 `fwd_dir_8h_3c` 则把 8 小时价格变动分别编码为两个和三个类别。协议中只有三项随期限变化：标签产物、交叉验证划分中的清除间隔，以及特征产物。特征产物也会变化，是因为基于模型的特征按标签分别拟合。横跨四个标签的候选集必须声明，这三项就是比较所跨越的维度。下面的 `comparable_fields` 正是用来作此声明的，`HORIZON_DEPENDENT_PROTOCOL_FIELDS` 则是这份清单的唯一定义，而非它的副本。其他各项仍须一致：数据划分或执行层级不符的成员都会被候选集拒绝。

# %%
pool_members = []
for label in labels:
    candidates = CandidateSet.one(study, name=f"crypto-final-validation-{label}")
    pool_members.extend(Result.open(study, member) for member in candidates.members)
POOL_NAME = "crypto-final-selection"
pool = CandidateSet.create(
    study,
    POOL_NAME,
    pool_members,
    comparison_contract={"comparable_fields": list(HORIZON_DEPENDENT_PROTOCOL_FIELDS)},
    # 这里通过解析器处理声明，而不直接传入，原因已在 `14` 和 `16` 中说明：声明已经提交到源码中，而读者新克隆的仓库中没有可供替换的代次。
    supersedes=candidate_set_supersedes(study, name=POOL_NAME, declared=SUPERSEDES),
)
# 显示文字：共 `{len(pool.members)}` 个候选，涵盖 `{len(labels)}` 个标签
print(f"{len(pool.members)} candidates across {len(labels)} labels")

# %% [markdown]
# <a id="2-the-selection"></a>
#
# ## 2. 选出配置
#
# 选取候选池中验证期夏普比率最高的配置。这条规则贯穿此前的每个筛选阶段，这里首次将它用于跨标签筛选。

# %%
selected = pool.best_validation_sharpe()
catalog = study.backtests.table().filter(pl.col("backtest_hash").is_in(pool.members))
if catalog.height != len(pool.members):
    raise RuntimeError("the backtest catalog does not describe every candidate")

# %% [markdown]
# 下面列出选中的配置及其来源候选池。阶段列说明选中的配置来自哪一层筛选。如果选中的是基准行，就说明在这次按验证期夏普比率进行的排名中，调整仓位和采用叠加规则都未能胜过等权配置。

# %% tags=["results"]
keyed = catalog.with_columns(
    pl.col("allocation_method").fill_null("equal_weight").alias("allocator"),
    pl.col("risk_method").fill_null("none").alias("overlay"),
)
keyed.filter(pl.col("backtest_hash") == selected.hash).select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "stage",
    "signal_method",
    "allocator",
    "overlay",
    "sharpe",
    "max_drawdown",
    "total_return",
    "num_trades",
)

# %% [markdown]
# 下面按阶段汇总选中配置所在候选池的情况。比起单个候选配置的夏普比率，各阶段内候选配置的夏普比率相差多大更有参考价值。这种差距表明，筛选时即使只是碰巧选中了高值，选出的配置也可能显得领先多少。

# %% tags=["results"]
keyed.group_by("stage").agg(
    candidates=pl.len(),
    labels=pl.col("label").n_unique(),
    best_sharpe=pl.col("sharpe").max(),
    median_sharpe=pl.col("sharpe").median(),
    worst_sharpe=pl.col("sharpe").min(),
    above_zero=(pl.col("sharpe") > 0).sum(),
).sort("stage")

# %% [markdown]
# <a id="3-how-much-confidence-the-selection-supports"></a>
#
# ## 3. 筛选结果有多可信
#
# 这里有三个不同的问题，答案也各不相同。
#
# **这个数值本身有多精确？** 对选中配置自身的日收益率序列使用平稳分块自助法，可以得到 95% 置信区间。块长度取自该标签的调仓步长，以便重采样时兼顾持仓期。这个区间描述的是单条序列的抽样变异，并不反映搜索的影响。
#
# **这个数值有多少来自筛选？** 选中配置的夏普比率是整个候选池的最大值。即使每次抽取的候选都没有预测能力，多次抽取的最大值也会偏高。**折减夏普比率**扣除了在策略没有预测能力的原假设下预期会出现的最大值。这里计算三个版本：原始计数把每个候选都视为一次独立试验，另外两个版本则对彼此相关的候选折减计数。这一点很重要，因为基于二十个预测集做的一百次回测远非彼此独立。
#
# **需要观察多久才能判断？** `min_trl` 表示选中策略需要运行多少期，其夏普比率才能达到常用的 5% 显著性水平。如果所需期数超过现有数据的长度，就只能说验证期不足以得出结论。
#
# 下面按时间戳取各候选的交集来对齐序列。之所以可以这样做，是因为此前两个阶段都是依据**实际发生交易的验证折**来确定候选集成员，而不是依据有观测记录的期数。如果某个配置在一整折都没有交易，它的时间戳仍可能完全对齐，但实际评分对应的交易时段却不同。这正是逐层筛选要避免的比较。

# %%
selected_returns = load_daily_returns_with_timestamp("crypto_perps_funding", selected.hash)
if selected_returns is None:
    raise RuntimeError("the selected result has no registered return series")
selected_label = keyed.filter(pl.col("backtest_hash") == selected.hash).item(0, "label")
interval = compute_backtest_uncertainty(
    selected_returns,
    periods_per_year=periods_per_year,
    case_study="crypto_perps_funding",
    label=selected_label,
)

# %%
returns_by_hash = {}
for member in pool.members:
    frame = load_daily_returns_with_timestamp("crypto_perps_funding", member)
    if frame is None:
        raise RuntimeError(f"pool member {member} has no registered return series")
    returns_by_hash[member] = frame
cohort = compute_cohort_metrics(returns_by_hash, periods_per_year=periods_per_year)
if not cohort:
    raise RuntimeError("cohort alignment failed across the selection pool")

# %% [markdown]
# 对齐时按时间戳取整个候选池的交集，而且交集必须覆盖最短成员序列的全部日期。如果交集更短，说明成员之间的差异不仅在于覆盖多少个日期，还在于覆盖的是*哪些*日期。这样一来，下面的校正所依据的时段与任何成员原先的评估时段都不相同。这项检查要求精确匹配，不设容差。
#
# 即使交集通过检查，按共同区间得到的名次仍可能与注册表中的名次相差一位，因为登记的夏普比率是按各个结果自身的序列计算的，而这里使用的是共同区间内的序列。这是实质性差异；一旦首位发生变化，本笔记本就会停止运行，而不是把差异附在结果旁一起报告。
#
# 原因在于，`compute_cohort_metrics` 为共同区间内排名第一的成员计算夏普比率、Rademacher 界和全部三个折减夏普比率，而下面的区间和概率夏普比率（PSR）则针对注册表中选定的配置计算。两者一致时，表中各项指标确实如标题所示，都属于同一个策略。两者不一致时，同一个标题下就会混入两个策略的数值，表中却没有任何提示。

# %%
aligned_periods = int(cohort["n_periods"]) if "n_periods" in cohort else None
shortest = min(frame.height for frame in returns_by_hash.values())
longest = max(frame.height for frame in returns_by_hash.values())
if aligned_periods is not None and aligned_periods < shortest:
    raise RuntimeError(
        f"the pool intersects to {aligned_periods} periods but its shortest member has "
        f"{shortest}, so members cover different dates rather than different amounts"
    )
# 显示文字：各成员覆盖 `{shortest}` 至 `{longest}` 期，共同覆盖 `{(aligned_periods if aligned_periods is not None else shortest)}` 期
print(
    f"members span {shortest} to {longest} periods and intersect on "
    f"{aligned_periods if aligned_periods is not None else shortest}"
)
if cohort["leader_hash"] != selected.hash:
    raise RuntimeError(
        f"on the common period the highest Sharpe is {cohort['leader_hash']}, not the "
        f"registered selection {selected.hash}. The cohort statistics below describe the "
        "common-period leader and the interval describes the selection, so publishing them "
        "together would report two strategies as one. Re-select on the aligned period."
    )

# %% [markdown]
# 可以从三个角度解读选中的配置。选中配置的夏普比率是它的实际得分；经 Rademacher 调整的夏普比率是在整个搜索范围内都成立的下界；三行折减夏普比率则对候选之间的独立程度采用不同假设，从选中配置的夏普比率中扣除 K 个无预测能力的候选中表现最好者预期能达到的夏普比率。K 统计的是互不相同的收益率序列：产生相同序列的多个配置只算一次试验。折减计算以单期为单位；表中将折减结果和预期最大值一并年化，使所有夏普比率都采用同一尺度。

# %% tags=["results"]
annualizer = float(cohort["periods_per_year"]) ** 0.5
statistics = annualize_per_period_sharpe_fields({**interval, **cohort}, cohort["periods_per_year"])
correction_table = pl.DataFrame(
    [
        {
            "metric": name,
            "value": statistics.get(key),
        }
        for name, key in [
            ("candidates (K)", "k_variants"),
            ("selected Sharpe", "leader_sharpe"),
            ("Sharpe, 95% interval low", "sharpe_ci95_lo"),
            ("Sharpe, 95% interval high", "sharpe_ci95_hi"),
            ("probabilistic Sharpe p-value", "psr_pvalue"),
            ("bootstrap block length", "bootstrap_block_length"),
            ("expected max Sharpe under the null, raw K", "expected_max_sharpe_raw"),
            ("deflated Sharpe, raw K", "dsr_raw"),
            ("deflated Sharpe, Marchenko-Pastur K", "dsr_mp"),
            ("deflated Sharpe, effective-rank K", "dsr_er"),
            ("Rademacher-adjusted Sharpe", "ras_leader"),
            ("periods needed for significance, effective-rank K", "min_trl_periods_er"),
        ]
        if key in statistics
    ]
)
with pl.Config(tbl_rows=correction_table.height, fmt_str_lengths=60):
    display(correction_table)

# %% [markdown]
# 下面用文字解读表中的这些数值。计算 Rademacher 下界时，从选中配置的夏普比率中扣除两部分：候选池 Rademacher 复杂度的两倍，以及仅取决于候选数量和序列长度的两个估计项。指标结果中已给出复杂度项，因此从原始值与下界的差额中减去复杂度扣减额，余下的就是两个估计项的合计值。

# %% tags=["results"]
data_snooping = 2.0 * statistics["ras_complexity"] * annualizer
estimation = statistics["leader_sharpe"] - statistics["ras_leader"] - data_snooping
common_periods = aligned_periods if aligned_periods is not None else shortest
# 显示文字：选中配置的验证期夏普比率为 `{statistics['leader_sharpe']:.2f}`。其自助法置信区间为 [`{statistics['sharpe_ci95_lo']:.2f}`, `{statistics['sharpe_ci95_hi']:.2f}`]，概率夏普比率检验的 p 值为 `{statistics['psr_pvalue']:.3f}`，达到显著性需要 `{statistics['min_trl_periods_er']:.0f}` 期，实际有 `{common_periods}` 期。在夏普比率如此分散的情况下，即使 `{statistics['k_variants']:,}` 个候选都没有预测能力，其中的最高值预计也能达到 `{statistics['expected_max_sharpe_raw']:.2f}`。因此，按原始试验次数计算，折减夏普比率为 `{statistics['dsr_raw']:.2f}`；按两种收缩后的试验次数计算，则分别为 `{statistics['dsr_mp']:.2f}` 和 `{statistics['dsr_er']:.2f}`。经 Rademacher 调整的夏普比率为 `{statistics['ras_leader']:.2f}`，其中复杂度扣减额为 `{data_snooping:.2f}`，基于 `{common_periods}` 个观测值的估计扣减额为 `{estimation:.2f}`。
display(
    Markdown(
        f"The selected configuration posts a validation Sharpe of {statistics['leader_sharpe']:.2f}. "
        f"Its bootstrap interval is [{statistics['sharpe_ci95_lo']:.2f}, "
        f"{statistics['sharpe_ci95_hi']:.2f}], its probabilistic Sharpe p-value is "
        f"{statistics['psr_pvalue']:.3f}, and it needs "
        f"{statistics['min_trl_periods_er']:.0f} periods to reach significance and has "
        f"{common_periods}. The best of {statistics['k_variants']:,} worthless candidates with "
        f"Sharpe ratios this dispersed would be expected to reach "
        f"{statistics['expected_max_sharpe_raw']:.2f}, so the deflated Sharpe is "
        f"{statistics['dsr_raw']:.2f} under the raw count, and {statistics['dsr_mp']:.2f} and "
        f"{statistics['dsr_er']:.2f} under the two shrunk counts. The Rademacher-adjusted Sharpe "
        f"is {statistics['ras_leader']:.2f}: {data_snooping:.2f} for complexity and "
        f"{estimation:.2f} for estimation on {common_periods} observations."
    )
)

# %% [markdown]
# <a id="4-what-the-selected-strategy-did"></a>
#
# ## 4. 选中策略的实际表现
#
# 下图以零线为参照，展示选中配置跨验证折的累计收益率。回测引擎每 8 小时结算一次资金费，按该时间戳成交前的持仓计算，因此曲线已经计入资金费。

# %%
returns = returns_by_hash[selected.hash].sort("timestamp")
column = next(name for name in returns.columns if name != "timestamp")
equity = returns.with_columns(cumulative=(1.0 + pl.col(column)).cum_prod() - 1.0)
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=equity.get_column("timestamp").to_list(),
        y=equity.get_column("cumulative").to_list(),
        mode="lines",
        name="selected configuration",
        line={"color": COLORS["blue"]},
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：日期
# 显示文字：累计收益率
fig.update_layout(
    title={
        "text": "Cumulative validation return of the selected configuration"
        "<br><sup>Net of the declared cost schedule and of settled funding</sup>",
        "x": 0.02,
        "xanchor": "left",
    },
    xaxis_title="Date",
    yaxis_title="Cumulative return",
    height=480,
    width=1000,
)
# 显示文字：折线图展示选中配置在两个验证折上的累计收益率，已扣除设定的成本并计入已结算的资金费。水平虚线表示零收益率。
show_plotly_with_alt(
    fig,
    "Line chart of the cumulative validation return of the selected configuration over the two "
    "validation folds, with a dashed horizontal line at zero, net of declared costs and settled "
    "funding.",
)

# %% [markdown]
# <a id="where-the-money-came-from"></a>
#
# ### 收益来自哪里
#
# 永续合约策略有两种性质不同的收益来源，只看总收益无法分辨策略靠哪一种获利。价格盈亏来自合约价格的变动；资金费则是多空双方之间的定期支付，每八小时按当时持有的头寸结算一次。如果策略的收益主要来自资金费，那么无论设计初衷如何，它都是一种套息策略；当资金费率变号时，它的表现也会截然不同。
#
# 共享回测目录只列出各案例研究共有的指标，其中不包括资金费，因为只有设有资金费结算机制的工具才有这一项。直接从注册表读取，就可以使用这一列，无须为了某个案例特有的收益机制而扩充共享目录。

# %% tags=["results"]
with closing(
    sqlite3.connect(f"file:{STORAGE_ROOT / 'run_log' / 'registry.db'}?mode=ro", uri=True)
) as db:
    funding_row = db.execute(
        "SELECT funding_pnl, funding_events, funding_settlements FROM backtest_metrics "
        "WHERE backtest_hash = ?",
        (selected.hash,),
    ).fetchone()
if funding_row is None:
    raise RuntimeError("the selected result has no registered metrics row")
record = keyed.filter(pl.col("backtest_hash") == selected.hash)
pl.DataFrame(
    [
        {
            "funding_pnl": funding_row[0],
            "funding_events": funding_row[1],
            "funding_settlements": funding_row[2],
            "total_commission": record.item(0, "total_commission"),
            "total_slippage": record.item(0, "total_slippage"),
            "total_return": record.item(0, "total_return"),
        }
    ]
)

# %% [markdown]
# <a id="5-the-holdout-and-what-it-does-to-section-3"></a>
#
# ## 5. 留出集及其对第 3 节结论的影响
#
# `config/setup.yaml` 将 2024 年和 2025 年保留为留出集。上文的拟合、筛选和度量均未使用留出集：候选池已经冻结，无法更改，因此看过留出集结果后也不能重选配置。逐层筛选的每个阶段都是为了确保这一点。
#
# 评估留出集表现须依次完成三步：合并训练集和验证集，重新拟合选中的配置；对留出窗口作出预测；再按相同的回测规范，仅对这一配置重放交易。[`17_holdout_predictions`](17_holdout_predictions.ipynb) 和 [`18_holdout_backtest`](18_holdout_backtest.ipynb) 负责这些步骤，现在两者都已运行。
#
# 这个窗口并非永远只能评估一次。规则禁止的是根据留出集选择配置，允许重新计算：如果发现结果有误，就删除后重新生成。这两个笔记本确保任何时刻都只能读取一代结果，后续使用者便无法挑选自己偏好的数值来引用。

# %% tags=["results"]
holdout_predictions = study.predictions.table().filter(pl.col("split") == "holdout")
# 要将留出集数值与本分析并列报告，必须满足两个不同的条件。仅凭阶段字段，两者都无法确认。
#
# 首先，用于留出集的配置必须与这里分析的配置相同。`17` 和 `18` 通过 `resolve_solvent_carrier` 确定该配置，它按注册表中所有候选共同覆盖的时段排名；第 2 节则按冻结池中各成员自身覆盖的时段排名。两者选中了同一个配置，第 3 节的候选组检查也确保后一种排名选出的配置不会偏离前者，但结果一致并不意味着两种筛选过程相同。
#
# 其次，注册表中的结果必须确实来自该配置的回测重放。`stage` 只能说明这一行来自留出集预测，因此仅按该字段查询，还可能返回其他仓位分配方法在同一窗口的运行结果，或已被替换的旧配置留下的结果。解析器依据策略规范将留出集回测与选中的配置匹配起来，这层对应关系才真正确定了结果的来源，因此下面只读取解析器所返回哈希值对应的指标。
carrier_lineage = resolve_solvent_carrier("crypto_perps_funding")
if carrier_lineage["val_backtest_hash"] != selected.hash:
    raise RuntimeError(
        f"the holdout was carried by {carrier_lineage['val_backtest_hash']} but this notebook "
        f"analyses {selected.hash}. The sections above and the holdout below would describe "
        "different strategies."
    )
# 由于本单元格下方的文字会陈述留出集结果，单元格必须先确认确有其结果。如果查询返回空结果却不报错，就会出现这样的情况：没有报告任何数值，文字读起来却像已经核验过数值。这比直接中止更糟，因为结论仍会显示出来。
holdout_backtest_hash = carrier_lineage["holdout_backtest_hash"]
if holdout_backtest_hash is None:
    raise RuntimeError(
        f"no registered holdout backtest replays {selected.hash}. Run "
        "17_holdout_predictions and 18_holdout_backtest before this notebook; the section "
        "below reports a holdout result and there is none to report."
    )
with closing(
    sqlite3.connect(f"file:{STORAGE_ROOT / 'run_log' / 'registry.db'}?mode=ro", uri=True)
) as db:
    holdout_metrics = db.execute(
        "SELECT m.sharpe, m.cagr, m.max_drawdown, m.n_periods "
        "FROM backtest_metrics m JOIN backtest_runs r ON r.backtest_hash = m.backtest_hash "
        "WHERE r.stage = 'holdout' AND m.backtest_hash = ?",
        (holdout_backtest_hash,),
    ).fetchall()
if len(holdout_metrics) != 1:
    raise RuntimeError(
        f"{len(holdout_metrics)} metrics rows for holdout backtest {holdout_backtest_hash}, "
        "expected exactly one. The window carries one backtest at a time by construction, so "
        "this is a registry that has been written to by something other than 18."
    )
# 显示文字：注册表中有 `{holdout_predictions.height}` 个留出集预测集；筛选池 `{pool.hash}` 已冻结，共有 `{len(pool.members)}` 个成员
print(
    f"{holdout_predictions.height} holdout prediction set(s) in the registry; "
    f"selection pool {pool.hash} is frozen at {len(pool.members)} members"
)
for sharpe, cagr, max_drawdown, n_periods in holdout_metrics:
    # 显示文字：留出集 `{holdout_backtest_hash}`：夏普比率为 `{sharpe:.3f}`，覆盖 `{int(n_periods):,}` 期，复合年增长率为 `{cagr:.1%}`，最大回撤为 `{max_drawdown:.2%}`
    print(
        f"  holdout {holdout_backtest_hash}: Sharpe {sharpe:.3f} over {int(n_periods):,} "
        f"periods, CAGR {cagr:.1%}, max drawdown {max_drawdown:.2%}"
    )

# %% [markdown]
# 第 3 节中，选中配置的自助法置信区间不含零，概率夏普比率检验也拒绝了夏普比率为零的原假设，但这一配置在留出集上的夏普比率为负。那里的每项未校正统计量都表明策略有效，折减夏普比率却表明策略无效，而留出集结果与折减后的判断一致。
#
# 这只是一次观测，不能证明折减校正在一般情况下都是正确的。它确实说明，第 3 节中的分歧具有实际后果：如果读者只看到置信区间和 p 值就止步，即使两者都计算无误，也会在进入 2024 年时采用一个在随后两年里亏损的策略。只有校正后的数值预示了这一点。
#
# 这里值得关注的是正负号，而非幅度。十九个永续合约在两年间出现如此深的回撤，也反映了仓位分配方法所采用的杠杆，以及除了选定的定时退出规则外，并无针对单个头寸的止损措施。因此，留出集结果应当用来判断策略优势的方向，不能视为对这一配置实盘收益的经校准预测。

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 值得注意的几点
#
# **逐层筛选缩小了搜索范围，却没有消除搜索本身。** 第 2 节的筛选表显示，每个阶段运行的配置都比上一阶段少，但各阶段运行过的每个配置仍然都在候选池中。这仍是一次搜索，第 3 节的校正就是进行这次搜索所要付出的代价。如果案例只报告最高夏普比率，就相当于把数千次抽取中的最大值当成一次测量的结果。
#
# **这里每项未经校正的统计量都表明选中的策略确有优势，校正后的结果却表明并非如此。** 第 3 节中，选中配置的自助法置信区间不含零，概率夏普比率检验拒绝了夏普比率为零的原假设，而且实际观测期数超过达到显著性所需的期数。单看这四项指标，它们都表明策略有效。但无论采用哪种试验次数，三种折减夏普比率都低于零。两种判断并不矛盾：置信区间和 p 值是针对单条序列计算的，回答的是*这条*收益率序列的收益是否有别于零；折减校正问的则是，K 个不同结果中的最佳表现，是否有别于 K 个无预测能力的策略中表现最好者所能达到的水平。在夏普比率如此分散的情况下，预期最大值高于选中配置的夏普比率。也就是说，即使没有任何策略有效，这次搜索预期找到的最高值也会超过实际选中的结果。
#
# 这正是先冻结候选池、再读取结果的原因。如果可以在看到置信区间时就停止分析，这个案例就会报告一个显著的夏普比率，而且支持该结论的每个数值都计算无误。
#
# **区间与校正回答的是不同的问题。** 序列越短，自助法置信区间越宽；候选越多，折减幅度越大。对一个策略做长期回测，区间较窄，也没有筛选带来的折减。对五百个策略做短期回测，则会同时面临这两个问题。这里用 8 小时频率的加密货币数据构成两个验证折，更接近后一种情况。
#
# 经 Rademacher 调整的夏普比率采用另一种校正方法。它给出选中策略真实夏普比率的下界，而且在该界的置信水平下，这种下界对所有候选同时成立。计算时扣除候选池 Rademacher 复杂度的两倍，以及两个估计项。复杂度衡量最佳候选对标准化收益率随机翻转符号后的拟合程度；两个估计项随候选数量的对数增大而增大，随序列长度的平方根增大而减小。第 3 节显示，仅用两年的日度观测数据时，光是两个估计项的合计值就超过了池中任何一个夏普比率。因此，在这么短的序列上，这个下界无法证实任何策略有效。折减校正则根据候选结果本身的离散程度估计纯噪声下的最大值，这才是本阶段所要回答的问题。
#
# **资金费是独立的收益来源，不是成本项。** 上文将资金费与佣金、滑点并列报告，因为三者都影响同一个收益总额。但只有资金费取决于持仓而非交易，也只有资金费可能对收益作出正贡献。
#
# **已知局限。** 上述验证指标都基于横跨 2022 年和 2023 年的两个验证折，涵盖十九个永续合约，并采用同一套设定的成本标准。候选池只包含在两折都进行过交易的配置，因此这里无法判断选择性交易的策略与它们相比表现如何；按筛选设计，这类策略本来就无法与这些配置一起排名。第 5 节的留出集只对选中的配置作样本外检验。除此之外，上述结论都只针对验证期。
