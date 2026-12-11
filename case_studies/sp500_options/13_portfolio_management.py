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
# <a id="sp-500-options-portfolio-construction"></a>
#
# # 标普 500 期权：投资组合构建
#
# `12_backtest` 对卖出的跨式组合等权配置：在一个决策日持有的每个标的分到同样多的资本。这是刻意设置的参照，只用模型决定*交易哪些标的*，不用模型决定*每个交易多少*。这里保留相同标的，只改变赋权规则，所以结果差异可以归因于配置器。
#
# 规则分为两类。一类读取预测本身，信号分数越强就投入越多资金。另一类不看预测，依据标的收益协方差决定仓位，目标是让各仓位承担相近的风险，而非投入相同资本。两类都常见于实务，失效方式却不同，这正是并排运行的目的。
#
# 结果将扩展 `18_strategy_analysis` 据以选择策略的不可变候选集合。
#
# **学习目标**
#
# - 在选择前冻结已完成的回测，发布为成员不可事后改变的具名候选集合；用该集合解读选择规则。
# - 将固定数量的不同模型配置送入下一阶段，按配置而非回测行数计数，避免一个模型包办整个入围名单。
# - 对整份入围名单只改变一个策略字段，其余一致，使比较具有配对关系。
#
# **书中对应内容**：第 17 章。
#
# **前置条件**：`12_backtest` 发布的完整基准集合。

# %%
# 中文说明
# 执行标普 500 期权案例预先声明的资产配置回测集合。
"""Execute the declared S&P 500 options allocation population."""

import plotly.express as px
import polars as pl

from case_studies.research import (
    CandidateSet,
    OfficialPopulation,
    Result,
    candidate_set_supersedes,
    supersedes_for_run,
)
from case_studies.sp500_options.research_workflow import (
    ALL_LABELS,
    open_study,
    paired_sharpe_on_common_support,
    preview_baseline_candidates,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_top_n_predictions,
    top_n_cap,
)
from utils.style import COLORS, show_plotly_with_alt

CASE_STUDY = "sp500_options"
BASELINE_POPULATION = "sp500-options-baseline-validation-v1"
BASELINE_CANDIDATES = "sp500-options-baseline-candidates-v1"
STRATEGY_CANDIDATES = "sp500-options-strategy-candidates-v1"
ALLOCATION_POPULATION = "sp500-options-allocation-validation-v1"

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_LABELS: list[str] = []
PREVIEW_MAX_BASELINE_CONFIGS = 0
PREVIEW_ALLOCATORS: tuple[str, ...] = ("score_weighted",)
# 各具名集合在本次运行中将取代的版本。候选集和回测集合在同一名称下不可任意改变，所以重跑时若成员变了，必须指明替换哪一代；拒绝消息中会给出当前哈希。只有登记库从未用过该名称时才应留空。任一声明在它授权的运行成功后便已过时，因为下次运行必须指明的新一代正是这次生成的版本。
SUPERSEDES_BASELINE_CANDIDATES: str = ""
SUPERSEDES_ALLOCATION_POPULATION: str = ""
SUPERSEDES_STRATEGY_CANDIDATES: str = ""
# None 表示使用 `setup.yaml` 声明的宽度，传入整数则覆盖它。这里必须在参数单元声明变量名，否则 papermill 不会绑定它：对未声明 TOP_N_PREDICTIONS 的笔记本传入这个参数，它仍按原宽度遍历，并以状态码 0 退出。
TOP_N_PREDICTIONS = None

# %% [markdown]
# <a id="freeze-what-is-being-selected-from"></a>
#
# ## 冻结可供选择的结果
#
# 候选集是准许某项选择考察的结果清单，在选择前写入并计算哈希。选择规则只有在作用域固定之后才有确定答案：若登记库新增一行，再用同一规则可能返回不同结果，而单凭结果无法知道它来自哪个集合。
#
# 预览运行按标签选基准，不冻结任何集合；由缩减结果建立的候选集会为这些结果无力支持的选择提供授权。按标签而非哈希声明，是为了让读者可以事先写出要运行什么：回测哈希属于实际产生过的运行，以哈希指定的预览只能在刚生成该哈希的机器上启动。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
baseline_candidates: CandidateSet | None
if EXECUTION_TIER == "canonical" and (PREVIEW_LABELS or PREVIEW_MAX_BASELINE_CONFIGS):
    raise ValueError("canonical execution cannot declare preview reductions")
if EXECUTION_TIER == "canonical":
    baseline_population = OfficialPopulation.one(study, name=BASELINE_POPULATION)
    baseline_hashes = baseline_population.require_complete()
    baseline_table = study.backtests.table().filter(pl.col("backtest_hash").is_in(baseline_hashes))
    if baseline_table.height != len(baseline_hashes):
        raise RuntimeError("the baseline backtest catalog is incomplete")
    baseline_candidates = study.backtests.freeze(
        baseline_table,
        name=BASELINE_CANDIDATES,
        supersedes=candidate_set_supersedes(
            study,
            name=BASELINE_CANDIDATES,
            declared=SUPERSEDES_BASELINE_CANDIDATES or None,
        ),
    )
elif EXECUTION_TIER == "preview":
    if not WORKSPACE or not PREVIEW_LABELS or PREVIEW_MAX_BASELINE_CONFIGS < 1:
        raise ValueError(
            "preview execution requires WORKSPACE, PREVIEW_LABELS and PREVIEW_MAX_BASELINE_CONFIGS"
        )
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    baseline_table = preview_baseline_candidates(
        study, labels=PREVIEW_LABELS, limit=PREVIEW_MAX_BASELINE_CONFIGS
    )
    baseline_candidates = None
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
if baseline_table.get_column("sharpe").null_count():
    raise RuntimeError("a baseline candidate carries no Sharpe ratio")

# %% [markdown]
# <a id="which-baselines-advance"></a>
#
# ## 哪些基准进入下一阶段
#
# 按验证回测夏普比率排列入围名单，以回测标识打破数值完全相同的平局，使先后不依赖登记库的行顺序。下列两点容易混淆。
#
# **计数单位是模型配置。** 同一配置在这里为不同保存检查点及集中度生成多项回测，各行高度相似。因此每个配置只提供夏普比率最高的一行，名额按不同配置计数，从而给多个模型族留下位置。
#
# **夏普比率是唯一标准。** 上游的信息系数测量预测与结果之间的秩相关，只用于诊断。这一阶段根据策略扣除成本后赚到了什么作选择，不按 IC 选。

# %%
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY, "allocation")
top_n_configs = TOP_N_PREDICTIONS
# 宽度为 0 表示要求全部配置，这是本案例 setup.yaml 中 `top_n_predictions.signal` 的约定。若当成行数传给 `.head(0)`，就什么也选不到；下方计数检查只会比较 0 和 `min(0, available)`，从而可能完全未登记资产配置回测却以状态码 0 成功退出。
config_cap = top_n_cap(top_n_configs)
checkpoints_per_config = get_checkpoints_per_config(CASE_STUDY)
ranked = baseline_table.sort("sharpe", "backtest_hash", descending=[True, False])
shortlist = ranked.group_by("family", "config_name", maintain_order=True).head(
    checkpoints_per_config
)
if config_cap is not None:
    shortlist = shortlist.head(config_cap * checkpoints_per_config)
if baseline_candidates is not None:
    best = baseline_candidates.best_validation_sharpe()
    if shortlist.item(0, "backtest_hash") != best.hash:
        raise RuntimeError("the displayed shortlist disagrees with the candidate-set ranking rule")
available_configs = ranked.select("family", "config_name").n_unique()
expected_configs = available_configs if config_cap is None else min(config_cap, available_configs)
if shortlist.select("family", "config_name").n_unique() != expected_configs:
    raise RuntimeError("the allocation shortlist does not hold the declared configuration count")

# %% tags=["results"]
shortlist.select(
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "signal_method",
    "sharpe",
    "backtest_hash",
)

# %% [markdown]
# <a id="the-weighting-rules"></a>
#
# ## 赋权规则
#
# 每个配置器把选出的标的转为组合权重。参数来自 `config/setup.yaml`，笔记本演示事先确定的比较。
#
# - **score_weighted** 按预测收益比例分配资本，使模型排序既决定成员也影响仓位。它把风险集中在模型最有把握的位置：若分数含有信息，这正合所需；若不含信息，则这些位置受损也最大。
# - **inverse_vol** 按标的近期收益波动率的倒数分配，波动较小的标的分得更多资本。
# - **risk_parity** 更进一步，使用标的间协方差求解各仓位风险贡献相等的权重，不只考虑各自的波动率。
# - **hrp** 按标的收益的共同变动进行聚类，沿所形成的树逐级分配，避免对短样本估计的协方差矩阵求逆。
# - **mvo_ledoit_wolf** 采用均值–方差优化，将协方差矩阵向结构化目标收缩，使短窗口估计仍可用。
# - **conformal_weighted** 依据保形预测区间的宽度决定仓位，资本随预测精确程度分配，不依据历史收益的矩。它是这里唯一读取模型自身不确定性的规则，也是唯一比基准交易历史更短的规则。第一次校准窗口之前的入场日没有仅用过往信息估出的区间，因此对应批次会被剔除，不会悄悄改成等权。
#
# 波动率和协方差都采用相同窗口长度，在案例层面只设置一次，没有配置器因看到了更长历史而占优。菜单中没有等权，因为它正是各规则要比较的基准。

# %%
allocators = get_allocators(CASE_STUDY)
if any(allocation["method"] == "equal_weight" for allocation in allocators):
    raise ValueError(
        "the allocator menu lists equal_weight, which is the signal stage's own weighting; "
        "the comparison would enter the baseline against itself"
    )
if EXECUTION_TIER == "preview":
    allocators = [row for row in allocators if row["method"] in PREVIEW_ALLOCATORS]
if not allocators:
    raise ValueError("allocation request set is empty")
print(f"{len(allocators)} allocators: {sorted(row['method'] for row in allocators)}")

# %% [markdown]
# <a id="the-requests"></a>
#
# ## 构造请求
#
# 每个入围基准与配置器的组合对应一项请求。完整复制基准的信号，包括相同的预测集、集中度和流动性标的池，然后增加配置区块。请求与基准间唯一不同的是赋权规则，后续才能作配对比较。

# %%
request_rows = []
for row in shortlist.iter_rows(named=True):
    baseline = Result.open(
        study,
        row["backtest_hash"],
        include_preview=EXECUTION_TIER == "preview",
    )
    signal = baseline.spec()["strategy"]["signal"]
    for allocation in allocators:
        request_rows.append(
            {
                "request_name": f"{baseline.hash}-{allocation['method']}",
                "prediction_hash": row["prediction_hash"],
                "label": row["label"],
                "baseline_hash": baseline.hash,
                "allocation_method": allocation["method"],
                "signal": signal,
                "allocation": allocation,
                "risk": None,
                "costs": None,
                "chapter": "ch17",
            }
        )
requests = strategy_request_frame(request_rows)
# 显示文字：`{requests.height}` 项请求：`{shortlist.height}` 个基准 × `{len(allocators)}` 个配置器
print(f"{requests.height} requests: {shortlist.height} baselines x {len(allocators)} allocators")

# %% [markdown]
# <a id="execute-and-extend-the-candidate-set"></a>
#
# ## 执行并扩展候选集
#
# 每项请求都重新发布自己的决策产物，因为配置器改变了持有合约的权重，也就改变了实际交易。发布结果前，引擎会验证配对期权的生命周期，确认每份入选合约最终要么现金结算、要么平仓，同时验证持有期间的对冲和成本核算。
#
# 将已完成结果与冻结的基准集合合并，生成第二个具名集合，容纳选择环节可考虑的全部结果。扩展会创建新集合，原集合仍与最初写入时完全一致。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=ALLOCATION_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=ALLOCATION_POPULATION,
        declared=SUPERSEDES_ALLOCATION_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
catalog = execution.catalog_rows.sort("request_name")
if catalog.height != requests.height or catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("allocation execution did not publish every declared request")
strategy_candidates = (
    baseline_candidates.extend(
        STRATEGY_CANDIDATES,
        execution.results,
        supersedes=candidate_set_supersedes(
            study,
            name=STRATEGY_CANDIDATES,
            declared=SUPERSEDES_STRATEGY_CANDIDATES or None,
        ),
    )
    if baseline_candidates is not None
    else None
)

# %% [markdown]
# <a id="what-the-run-produced"></a>
#
# ## 运行结果
#
# 图中每个点把一项资产配置结果与它所源自的等权基准配对。点在对角线上方，说明配置器在这批数据上改善了基准表现；同一颜色的纵向跨度反映答案有多依赖传给配置器的模型。这里均不据此选择，因为选择还须考虑各估计的区间，见 `18_strategy_analysis`。
#
# 每对结果的两个夏普比率都按双方共有日期重算，不能直接读取登记库按各自完整序列给出的数字。`conformal_weighted` 的交易历史较短，与基准的登记夏普比率覆盖不同市场时期；直接相减会混入时期差异。摘要对每一行报告其最短共同覆盖长度，并同时报告同一对中基准的长度，指明该行证据最薄的一项比较实际涵盖多少历史。

# %%
pairs = (
    catalog.select("request_name", "backtest_hash")
    .join(
        requests.select("request_name", "baseline_hash", "allocation_method"),
        on="request_name",
        how="inner",
    )
    .join(
        baseline_table.select(pl.col("backtest_hash").alias("baseline_hash"), "family"),
        on="baseline_hash",
        how="inner",
    )
)
if pairs.height != catalog.height:
    raise RuntimeError("an allocation result did not pair with its baseline")
# 双方均按共同日期重算。`conformal_weighted` 对没有过往校准窗口的入场日无法给出权重，因此比对应基准晚开始交易；两者已登记的夏普比率覆盖不同的市场时期。
allocation_sharpe = pairs.join(
    paired_sharpe_on_common_support(study, pairs, include_preview=EXECUTION_TIER == "preview"),
    on=["backtest_hash", "baseline_hash"],
    how="inner",
)
if allocation_sharpe.height != pairs.height:
    raise RuntimeError("a pair did not resolve a Sharpe on common support")

# %% tags=["results"]
allocation_summary = (
    allocation_sharpe.group_by("allocation_method")
    .agg(
        backtests=pl.len(),
        sharpe_median=pl.col("allocation_sharpe").median(),
        improved_on_baseline=(pl.col("allocation_sharpe") > pl.col("baseline_sharpe")).sum(),
        # 两个长度必须来自同一对结果。组内不同基准的序列长短不一，若取一对的最短重叠和另一对的最长基准来比较，表中就没有这项真实比较。
        shortest_common_support=pl.col("n_periods").min(),
        its_baseline_sessions=pl.col("baseline_periods").sort_by("n_periods").first(),
    )
    .sort("allocation_method")
)
allocation_summary

# %%
pairing = px.scatter(
    allocation_sharpe,
    x="baseline_sharpe",
    y="allocation_sharpe",
    color="allocation_method",
    symbol="family",
    hover_data=["baseline_hash", "backtest_hash"],
)
_axis_lo = min(
    allocation_sharpe.get_column("baseline_sharpe").min(),
    allocation_sharpe.get_column("allocation_sharpe").min(),
)
_axis_hi = max(
    allocation_sharpe.get_column("baseline_sharpe").max(),
    allocation_sharpe.get_column("allocation_sharpe").max(),
)
pairing.add_shape(
    type="line",
    x0=_axis_lo,
    y0=_axis_lo,
    x1=_axis_hi,
    y1=_axis_hi,
    line=dict(color=COLORS["neutral"], width=1, dash="dash"),
)
# 显示文字：配置后夏普比率与其所替代的等权基准比较
pairing.update_layout(
    title="Allocated Sharpe against the equal-weight baseline it replaces",
    height=560,
    width=1000,
    margin=dict(t=70),
    legend_title_text="allocator",
)
# 显示文字：等权基准夏普比率
pairing.update_xaxes(title_text="Equal-weight baseline Sharpe")
# 显示文字：配置后夏普比率
pairing.update_yaxes(title_text="Allocated Sharpe")
# 显示文字：散点图将各配置回测的验证期夏普比率与其对应等权基准的夏普比率作比较，颜色区分配置器，对角线表示没有变化。
show_plotly_with_alt(
    pairing,
    "Scatter plot of each allocation backtest's validation Sharpe against the equal-weight "
    "baseline it was built from, coloured by allocator, with the diagonal marking no change.",
)

# %% tags=["results"]
pl.DataFrame(
    {
        "candidate_set": [BASELINE_CANDIDATES, STRATEGY_CANDIDATES],
        "member_count": [
            len(baseline_candidates.members) if baseline_candidates else 0,
            len(strategy_candidates.members) if strategy_candidates else 0,
        ],
        "set_hash": [
            baseline_candidates.hash if baseline_candidates else "",
            strategy_candidates.hash if strategy_candidates else "",
        ],
    }
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 只有记录了候选集，选择结果才可复现。先冻结候选集再排名，其他人才能核查“夏普比率最高”这一说法。
# - 按模型配置计数才能保持入围名单的多样性。如果按行计数，单个模型的一轮检查点遍历就可能在不违反任何规则的情况下挤掉其他所有模型族。
# - 固定信号、只改变赋权规则，才能把表现差异归因于配置器。如果比较时还改变了集中度或标的池，这三项因素的影响就会混在一起。
#
# **已知局限**：基于协方差的配置器使用标的股票的收益历史，而非跨式组合的收益历史，因此能较好地确定对冲敞口的大小，对期权敞口的大小却只能间接调节。这里的数字都是验证期的点估计，未附区间。基准阶段的选择噪声也会传递到入围名单中。
