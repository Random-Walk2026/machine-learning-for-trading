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
# <a id="cme-futures-strategy-analysis"></a>
#
# # CME 期货：策略分析
#
# 前四个笔记本各自生成并登记了一组完整的验证回测。四组回测分别覆盖所有模型配置及其检查点的等权信号基准、入围信号的备选配置方法、交易成本网格，以及头寸风险叠加规则。本笔记本读取这些已登记的结果，从中选出一个案例配置。
#
# 一个案例配置包括模型配置及其所用的信号、头寸规模和风险规则。模型配置由模型族、参数设置以及生成预测所用的训练检查点确定。在信号、配置和风险叠加三个阶段中，验证集夏普比率最高的配置入选。成本敏感性回测针对已经选定的配置改变交易摩擦假设，用来描述该配置的表现，因此不参与竞争，也不进入候选池。
#
# 两个收益期限的候选配置一起参与筛选。收益期限本身就是配置的一部分，因此要从胜出配置所在的行读取，而不在查看结果前固定。
#
# 留出期是较晚的一段日期范围，此前的笔记本都未使用过这段数据。只在留出集上评估选定的配置，评估一次，结果可能与验证结果不一致。这种差异应如实报告，不能作为重新选择的理由。
#
# 前置笔记本：`13_backtest`、`14_portfolio_management`、`15_risk_management` 和 `16_costs`。

# %%
# 中文说明
# 选择并描述一个 CME 期货案例配置。
"""Select and describe one CME futures case-study configuration."""

import plotly.express as px
import polars as pl

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    final_selection_candidate_set,
    final_validation_candidate_set,
    final_validation_results,
    open_study,
    product_universe_table,
    selection_catalog,
)
from case_studies.research import OfficialPopulation, Result
from case_studies.utils.cohort_metrics import compute_and_register
from case_studies.utils.paired_metrics import populate_paired_metrics
from case_studies.utils.strategy_analysis import (
    resolve_solvent_carrier,
    select_holdout_self_backtest,
)
from case_studies.utils.uncertainty import ENTIRE_REGISTRY
from utils.style import COLORS

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_LABELS: list[str] = []

# 本笔记本按标签冻结候选集，同一名称下的候选集也不可变，原因与上面的回测总体相同：如果名称已经存在，`CandidateSet.create` 就不接受变更后的成员列表。此前没有向这个参数传值，因此，只要一次运行的成员发生变化（扩大搜索范围自然会导致这种变化），运行就会在拟合后的冻结步骤停下，也没有可用的参数来处理这种情况。
#
# 每个名称都映射到本次运行要替换的那一代。`"live"` 指定版本谱系，再据此查找当前代。这种写法始终有效；如果直接指定谱系的当前版本，就只在下次发布前有效，因为 `create` 只接受当前版本。这项声明由 `candidate_set_supersedes` 解析后传入，因此读者在全新克隆的仓库中运行时，即使没有可替换的旧版本，甚至连 `candidate_sets` 表都没有，也能发布第一代，不会遭到拒绝。原样重跑时根本不会读取这项声明：集合的哈希值由其成员和约定计算得出，已有的名称绑定就足以确定该集合。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "cme_futures-pre-overlay-fwd_ret_5d-v1": "live",
    "cme_futures-pre-overlay-fwd_ret_21d-v1": "live",
    "cme_futures-final-validation-fwd_ret_5d-v1": "live",
    "cme_futures-final-validation-fwd_ret_21d-v1": "live",
    "cme_futures-final-selection-v1": "live",
}

# %% [markdown]
# <a id="the-pool-the-configuration-is-selected-from"></a>
#
# ## 选择配置所用的候选池
#
# 构建每个标签的候选池时，会打开三个阶段的回测总体。只要有一个成员缺失、不完整或以预览运行的标识生成，构建就会失败。将两个收益期限的结果合并为一个不可变集合，就能准确记录参与比较的结果。这样，以后可以用相同的成员重复筛选，无须依赖届时注册表中恰好存有哪些结果。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS:
        raise ValueError("canonical execution cannot declare preview reductions")
    labels = ALL_LABELS
elif EXECUTION_TIER == "preview":
    if WORKSPACE is None or not PREVIEW_LABELS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_LABELS")
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    labels = tuple(PREVIEW_LABELS)
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
universe = product_universe_table()
universe

# %% [markdown]
# 只有正式运行的候选池才是不可变集合。候选集不能包含预览成员，因此预览运行不发布候选集。它的候选池由这次缩小范围的运行所生成的记录组成，下方的 `candidate_set_hash` 列为空值。两种运行方式的后续步骤完全相同，包括排名规则；区别在于以后能否按名称重新打开候选池。

# %%
if EXECUTION_TIER == "canonical":
    per_label = {
        label: final_validation_candidate_set(
            study, label=label, supersedes_by_set=SUPERSEDES_CANDIDATE_SETS
        )
        for label in labels
    }
    per_label_results = {
        label: tuple(Result.open(study, value) for value in pool_set.members)
        for label, pool_set in per_label.items()
    }
    candidates = final_selection_candidate_set(study, supersedes_by_set=SUPERSEDES_CANDIDATE_SETS)
    pool_results = tuple(Result.open(study, value) for value in candidates.members)
    pool_identity = candidates.hash
    per_label_identity = {label: pool_set.hash for label, pool_set in per_label.items()}
else:
    per_label_results = {
        label: final_validation_results(study, label=label, execution_tier=EXECUTION_TIER)
        for label in labels
    }
    pool_results = tuple(result for results in per_label_results.values() for result in results)
    pool_identity = None
    per_label_identity = dict.fromkeys(labels)
pool = selection_catalog(study, (result.hash for result in pool_results))
pool_size = pl.DataFrame(
    [
        {
            "label": label,
            "candidates": len(results),
            "candidate_set_hash": per_label_identity[label],
        }
        for label, results in per_label_results.items()
    ],
    schema={"label": pl.String, "candidates": pl.Int64, "candidate_set_hash": pl.String},
).sort("label")

# %% [markdown]
# <a id="the-selection-correction-and-the-paired-comparisons"></a>
#
# ## 选择偏差校正与配对比较
#
# 本笔记本报告的统计量保存在注册表的两个表中，报告时不再重新计算。`cohort_metrics` 保存各组第一名经选择偏差校正的夏普比率，`backtest_paired_metrics` 保存已登记收益率序列之间的自助法比较结果。直到 2026-08-31，这两个表一直为空，因此早期版本的 README 引用的校正数值没有相应的计算结果作为依据。原因并非计算有误，而是本笔记本从未调用过相应的计算过程，而 `etfs`、`fx_pairs` 和 `us_firm_characteristics` 都有这一调用。
#
# `compute_and_register` 会刷新整张表，而非只刷新一行，因此不会报告已经过时的第一名。`populate_paired_metrics` 为每类比较写入一行，其中包括 `val_rank1_self`，即将选定配置的验证集收益率序列与其自身在留出集上的回测重放结果作比较。这是以配对方式考察表现从验证集到留出集有何变化，也是唯一如实考察这一问题的方式。比较两个点估计并不能回答这个问题：留出期较短，两者的差值带有点估计无法体现的抽样误差。
#
# 这里就确定选定配置，没有等到下文，因为 `populate_paired_metrics` 需要这个配置。省略它不会报错，程序会转而按原始夏普比率对注册表中的记录排名。在本注册表中，这样选出的是标签 `fwd_ret_21d` 下的 `latent_factors`/`sdf`，正式解析器选出的则是标签 `fwd_ret_5d` 下的 `gbm`/`leaves_31_mse`。这样一来，配对记录的标题指向本章报告的策略，实际比较的却是本章未报告的策略。下文查找留出集回测时还会说明同一种分歧，只是这里受影响的是另一张表。
#
# 设置 `replace_all=True` 后，本次调用会写入一份完整快照，而非仅插入记录。登记操作以配对为键，已有记录就更新，没有就插入，因此无法移除上一次筛选写入的行。如果不清理，按原始夏普比率选出的配对就会与本次选定配置的配对并存。
#
# `prediction_hashes` 将各组的取值范围限定在本笔记本自己的候选池内。在当前注册表中，这不会改变结果：注册表是从空表重建的，没有保留已退役的版本，所以各组本来就是候选池的真子集。这取决于注册表当前的内容，调用本身并不保证这一点。如果不传这个参数，注册表中遗留的旧版本会使 K 偏大，甚至可能直接成为某组的第一名。这样，本笔记本发布的校正结果就会把候选池已排除的变体计入。结果碰巧正确，并不意味着做法正确。

# %%
carrier = resolve_solvent_carrier("cme_futures")
cohort_counts = compute_and_register(
    "cme_futures",
    prediction_hashes=pool.get_column("prediction_hash").unique().to_list(),
    verbose=False,
)
# 上面的分组统计调用仅限于报告中的候选池，本次调用的范围则涵盖所有已登记的预测集，配对从中选取。这里显式指定了范围，没有依赖默认值；是否缩小范围，需要另行决定。
paired_rows = populate_paired_metrics(
    "cme_futures",
    carrier=carrier,
    replace_all=True,
    prediction_hashes=ENTIRE_REGISTRY,
    verbose=False,
)
print(f"cohort_metrics: {sum(cohort_counts[k] for k in ('family', 'stagelabel', 'label'))} rows")
print(f"backtest_paired_metrics: {sum(1 for r in paired_rows if 'skip' not in r)} pairs")

# %% tags=["results"]
pool_size

# %% [markdown]
# <a id="what-each-selection-stage-contributed"></a>
#
# ## 各筛选阶段的贡献
#
# 三个阶段依次运行，每个后续阶段只处理上一阶段入围的候选项。基准阶段对每个配置及其各个检查点都采用等权配置。资产配置阶段选取基准阶段表现最强的若干个不同配置，风险叠加阶段则针对每个收益期限截至该阶段表现最好的结果进行回测。因此，后续阶段的候选项远少于第一阶段。模型固定后，同一阶段内结果的差距反映了头寸规模和风险规则对表现的影响程度。
#
# **不能跨阶段比较中位数。** 每个后续阶段的候选项都根据上一阶段的验证集夏普比率选出，而表中汇总的正是这个指标。候选池由此从 496 项缩减到 60 项，再到 14 项。对于 `fwd_ret_21d`，随着候选池缩小，中位数从 -0.392 升至 0.192，再升至 1.010。这一变化几乎全部来自筛选本身，而非头寸规模设定方法或风险规则。各阶段的数据真正支持的是同一行内的比较：十四种风险叠加方案使用相同的模型、信号和头寸规模规则，夏普比率却仍从 0.322 到 1.274。这一差距完全由头寸风险规则造成。

# %%
stage_summary = (
    pool.group_by("label", "stage")
    .agg(
        pl.len().alias("candidates"),
        pl.col("sharpe").min().alias("min_sharpe"),
        pl.col("sharpe").median().alias("median_sharpe"),
        pl.col("sharpe").max().alias("max_sharpe"),
    )
    .sort("label", "stage")
)

# %% tags=["results"]
stage_summary

# %% tags=["results"]
fig = px.strip(
    pool.to_pandas(),
    x="stage",
    y="sharpe",
    color="label",
    stripmode="overlay",
    category_orders={"stage": ["signal", "allocation", "risk_overlay"]},
    color_discrete_sequence=[COLORS["blue"], COLORS["amber"]],
    labels={"stage": "Selection stage", "sharpe": "Validation Sharpe", "label": "Return horizon"},
)
# 显示文字：不同筛选阶段和收益期限的验证集夏普比率
fig.update_layout(
    title="Validation Sharpe by selection stage and return horizon",
    height=420,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.show()

# %% [markdown]
# <a id="the-selected-configuration"></a>
#
# ## 选定的配置
#
# 配置由共享解析器 `resolve_solvent_carrier` 选定，而非直接对候选池的夏普比率列排名。两种方法在这里得到的结果不同。直接按该列排名，胜出的是标签 `fwd_ret_21d` 下的 `latent_factors` / `sdf`，夏普比率为 1.274。解析器选出的则是标签 `fwd_ret_5d` 下的 `gbm` / `leaves_31_mse`。它的原始夏普比率为 1.236，改用所有候选项都有估值的 1,270 个交易日进行比较后，该值为 1.294。同一个注册表，两种方法选出的模型族和收益期限都不同。
#
# 优先使用解析器，原因就在于它会重新排名。各配置若覆盖不同的估值时段，根据各自可用历史计算的夏普比率就不具可比性。直接按原始值排名，会在无形中偏向恰好遇上更有利时段的候选项。如果选定配置出现资不抵债，解析器也会拒绝该配置，不将其作为结果报告。
#
# 这里受影响的不只是排名是否正确。`17_holdout_predictions` 和 `18_holdout_backtest` 也用同样的方法确定配置。因此，如果本笔记本另用一套筛选规则，就会要求 `select_holdout_self_backtest` 查找某个配置的留出集回测重放结果，而那两个笔记本根本没有运行过这个配置。返回值将是 `None`，本笔记本就会报告尚未生成留出集结果，尽管实际结果已经存入注册表。
#
# 无论采用哪种方式，生成预测所用的检查点都是配置标识的一部分：同一个已训练模型的两行记录如果来自不同检查点，就属于不同配置。若只按已训练模型匹配留出集回测，匹配到的检查点可能与选定的检查点不同。

# %%
selected = next(
    (result for result in pool_results if result.hash == carrier["val_backtest_hash"]), None
)
if selected is None:
    raise RuntimeError(
        f"the resolved configuration {carrier['val_backtest_hash']} ({carrier['family']}/"
        f"{carrier['config_name']}, {carrier['label']}, stage {carrier['val_stage']}) is not in "
        "this notebook's pool. The pool and the shared resolver are reading the same registry, so "
        "they disagree about which stages are selected from, and the holdout notebooks followed "
        "the resolver."
    )
selected_row = pool.filter(pl.col("backtest_hash") == selected.hash)
selected_label = selected_row.item(0, "label")
selected_strategy = selected.spec()["strategy"]

# %% tags=["results"]
selected_row

# %% tags=["results"]
pl.DataFrame(
    [
        {
            "candidate_set_hash": pool_identity,
            "candidates_compared": len(pool_results),
            "label": selected_label,
            "signal": str(selected_strategy["signal"]),
            "allocation": str(selected_strategy.get("allocation")),
            "risk": str(selected_strategy.get("risk")),
        }
    ]
)

# %% [markdown]
# <a id="what-friction-costs-this-configuration"></a>
#
# ## 交易摩擦给该配置带来的成本
#
# 成本网格回测只针对本案例最终采用的配置，即上文跨标签选出的配置，并在启用其风险叠加规则的情况下估值。回测保持模型、头寸规模、风险规则和合约规格不变，只改变对总交易成本的假设。佣金和滑点各占给定成本的一半。这里只有一条曲线，并非每个收益期限各有一条：策略只有一个，因此选定配置未采用的那个标签没有任何成本记录。

# %%
if EXECUTION_TIER == "canonical":
    cost_population = OfficialPopulation.one(study, name="cme_futures-cost-validation-v1")
    cost_members = list(cost_population.require_complete())
else:
    cost_members = (
        study.backtests.table(include_preview=True)
        .filter(
            (pl.col("execution_tier") == "preview")
            & (pl.col("stage") == "cost_sensitivity")
            & pl.col("complete")
        )
        .get_column("backtest_hash")
        .to_list()
    )
cost_curve = (
    study.backtests.table(include_preview=True)
    .filter(pl.col("backtest_hash").is_in(cost_members) & (pl.col("label") == selected_label))
    .with_columns(
        (
            pl.col("spec_json")
            .str.json_path_match("$.decision_artifact.parameters.costs.commission_bps")
            .cast(pl.Float64)
            + pl.col("spec_json")
            .str.json_path_match("$.decision_artifact.parameters.costs.slippage_bps")
            .cast(pl.Float64)
        ).alias("total_cost_bps")
    )
    .select("total_cost_bps", "sharpe", "total_return", "num_trades", "backtest_hash")
    .sort("total_cost_bps")
)
if cost_curve.is_empty():
    raise RuntimeError(f"the cost population contains no member for {selected_label!r}")
# 如果文档中不存在指定路径，`json_path_match` 会返回 null，不会抛出异常。由于 null + null 的结果仍是 null，从错误的位置读取网格值，会得到一个行数齐全、成本轴数据却全部缺失的数据框。这样的数据框能通过上面的空表检查，下面绘制曲线时却没有横坐标。因此在这里就拒绝这种结果。
if cost_curve.get_column("total_cost_bps").null_count():
    raise RuntimeError(
        "cost members record no all-in cost at "
        "$.decision_artifact.parameters.costs; the cost curve has no axis"
    )

# %% tags=["results"]
cost_curve

# %% tags=["results"]
fig = px.line(
    cost_curve.to_pandas(),
    x="total_cost_bps",
    y="sharpe",
    markers=True,
    labels={"total_cost_bps": "All-in cost (bps per trade)", "sharpe": "Validation Sharpe"},
    color_discrete_sequence=[COLORS["copper"]],
)
# 显示文字：交易总成本网格中各成本水平对应的验证集夏普比率
fig.update_layout(
    title="Validation Sharpe across the all-in transaction-cost grid",
    height=380,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.show()

# %% [markdown]
# <a id="the-holdout"></a>
#
# ## 留出集
#
# 留出集只用于评估验证回测选出的那一个配置。该配置在基准、头寸规模设定、资产配置和风险管理各阶段的所有候选项中，验证回测夏普比率最高，而且在任何留出集产物生成之前就已确定。
#
# 防止留出集成为搜索维度，靠的是这条规则规定的选择方向，而非一道关卡。排名只读取验证记录，下方的留出集记录通过匹配选定的策略规格找到，绝不按留出集回测得分择优。因此，留出集上的数值无法改变这里报告的配置。
#
# 这一过程并非只能执行一次。如果发现留出集结果有误，就删除后重新生成。真正会让这个数值失去解释意义的，是在留出期评估多个配置后只报告最好的一个，而筛选规则恰好排除了这种做法。留出集笔记本生成这条记录，本笔记本负责读取。如果那些笔记本尚未运行，表就为空，上文的验证结果仍可单独报告。

# %% tags=["results"]
# `select_holdout_self_backtest` 是各策略分析笔记本共用的解析器。它根据本笔记本已经选定的结果查找留出集回测：该回测须在相同配置和检查点上重放同一策略规格，且对应训练运行的交叉验证设置须明确声明留出折。如果没有这样的运行，它会返回 None；如果找到两个，它会抛出异常，不会自行从中挑选。
#
# 这里特意调用共享解析器，避免重新推导各次运行之间的承继关系。如果在原有实现旁再写一套，两者在编写时所用的注册表上会得出一致结果，换到下一个注册表就会出现分歧。对于这里的查找操作，一旦出现分歧，留出集数值就会被归到错误的配置上。
holdout_backtest_hash = select_holdout_self_backtest("cme_futures", selected.hash)
# 显示文字：选定的验证回测：`{selected.hash}`  (`{selected_label}`)
# 留出集回测重放：`{holdout_backtest_hash or 'not produced yet'}`
print(
    f"Selected validation backtest: {selected.hash}  ({selected_label})\n"
    f"Holdout replay: {holdout_backtest_hash or 'not produced yet'}"
)

# %% tags=["results"]
if holdout_backtest_hash is None:
    comparison = pl.DataFrame()
else:
    evaluated = study.backtests.table(include_preview=True).filter(
        pl.col("backtest_hash") == holdout_backtest_hash
    )
    comparison = pl.concat(
        [
            selected_row.select("label", "sharpe", "max_drawdown", "num_trades").with_columns(
                pl.lit("validation").alias("split")
            ),
            evaluated.select("label", "sharpe", "max_drawdown", "num_trades").with_columns(
                pl.lit("holdout").alias("split")
            ),
        ]
    ).select("split", "label", "sharpe", "max_drawdown", "num_trades")
comparison
