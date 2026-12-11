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
# <a id="crypto-perpetuals-six-ways-to-size-a-position-the-ranking-already-chose"></a>
#
# # 加密资产永续合约：为排名已选出的头寸确定规模的六种方法
#
# [`13_backtest`](13_backtest.ipynb) 为每个头寸分配了相同的权重。这正是当时采用等权的用意：等权不会引入额外信息，因此两条基线的差异反映的就是两种排名的差异。本笔记本沿用原有的排名和入场规则，只改变一件事：每个入选头寸分到多少资金。
#
# `config/setup.yaml` 声明了六种备选方案，它们使用三类输入。一种读取模型自身的评分，因此模型对哪个合约更有把握，哪个合约就分到更多资金。四种读取历史收益率，利用各合约自身的波动率或合约间的协方差，使各头寸贡献的风险相近，而不要求投入的资金相近。还有一种考察模型过去对该合约的预测有多不确定。
#
# **本阶段有意限定了范围。** 这里只考察通过基线筛选的配置，因为如果按某个排名等权持仓已经亏损，就没有必要再问某种头寸规模规则用在这个排名上表现如何。此外，搜索中每增加一种配置，最高成绩就更容易靠运气取得。下文会介绍决定哪些基线晋级的筛选流程；本笔记本沿用这一流程，不自行决定筛选规则。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 从已完成的基线阶段选出表现最好的模型配置，按不同配置而非不同预测集计数，并说明两种计数为何不同。
# - 说明已声明的各分配器读取哪些数据，以及哪些分配器必须先取得历史收益率才能分配权重。
# - 运行一种头寸规模方案，使它与自身基线仅有一个字段不同，并解读配对差值，而非比较两个阶段各自的第一名。
# - 识别分配器与比较对象的实际交易日期不一致的情况，并说明为什么此时的比较不成对。
#
# **书中对应章节**：第 17 章（投资组合构建）。
#
# **先决条件**：[`13_backtest`](13_backtest.ipynb) 已为每个声明的预测集登记了一条完整的 `stage='signal'` 基线。
#
# **写入内容**：为每个入选预测集、入场规则和分配器的组合写入一次 `stage='allocation'` 回测，并为每个标签写入一个候选集，其中同时收录基线结果和资金分配结果。[`15_risk_management`](15_risk_management.ipynb) 和 [`16_costs`](16_costs.ipynb) 会读取这些结果。

# %%
# 中文说明
# 在通过筛选的加密资产永续合约基线上运行已声明的分配器网格。
"""Run the declared allocator grid on the surviving crypto perpetuals baselines."""

import plotly.graph_objects as go
import polars as pl

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
)
from case_studies.research import (
    CandidateSet,
    Result,
    candidate_set_supersedes,
    open_study,
    population_supersedes,
    run_backtests,
)
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.registry.queries import resolve_best_predictions
from case_studies.utils.sweep_config import (
    get_allocator_lookback,
    get_allocators,
    get_entry_schemes_for,
    get_top_n_predictions,
)
from utils.artifact_specs import load_setup_config
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
POPULATION_SUFFIX = "v1"
# None 表示采用 `setup.yaml` 声明的筛选名额，传入整数可覆盖该值。在这里声明此参数，是因为
# papermill 只会绑定参数单元格中已有的名称。如果向未声明该参数的笔记本传入
# TOP_N_PREDICTIONS，运行仍会按原先声明的名额遍历，并以状态码 0 退出。
TOP_N_PREDICTIONS = None
# 此处留空，并保持为空。为重建阶段 04 的留出集，注册表已重置，因此下列每个名称都是首次发布，没有需要替代的旧版本。只有重新运行改变了已有名称对应的成员时，才需要声明替代关系。操作被拒绝时会打印名称和哈希值。实际使用的替代关系由共享解析器确定，不直接传入声明值，因为读者全新克隆的仓库中没有可供替代的旧版本。
SUPERSEDES: dict[str, str] = {}
# 记录各资金分配候选池的版本沿革，以候选池自身的名称为键。上面的 `SUPERSEDES` 以标签为键，对应最后为每个标签冻结的那个集合。本阶段为每个 (label, scheme, allocator) 组合声明一个候选池，因此仅用标签作为键无法区分它们。如果某个名称对应的成员没有变化，其条目就会被忽略，所以可以一次传入当前这一代的全部条目，无需等到每次操作被拒绝后才逐一查明。
# 此处留空，并保持为空。为重建阶段 04 的留出集，注册表已重置，因此下列每个名称都是首次发布，没有需要替代的旧版本。只有重新运行改变了已有名称对应的成员时，才需要声明替代关系。操作被拒绝时会打印名称和哈希值。实际使用的替代关系由共享解析器确定，不直接传入声明值，因为读者全新克隆的仓库中没有可供替代的旧版本。
SUPERSEDES_ALLOCATION: dict[str, str] = {}

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)
setup = load_setup_config("crypto_perps_funding")
labels = list(LABELS) if LABELS else list(ALL_LABELS)
# 本次运行在同一位置写入并读回自己的结果：正式运行使用已发布的案例目录，预览运行使用独立的预览目录。在两种运行级别下，`study.root` 都指向已发布的目录，因此预览运行若从中读取，读到的就是其他运行的注册表。
STORAGE_ROOT = study.storage_root(study.execution_tier)
n_assets = int(setup["universe"]["n_assets"])
# 正式运行会发布筛选流程中已命名的候选池；预览运行只读写自己的结果，不为它们命名。两种运行遍历的网格相同，运行级别只决定声明哪些内容，不影响实际计算。
#
# 判断条件仅取决于运行级别。过去还加了 `and not WORKSPACE`，这会把写入独立注册表的正式运行误判为预览运行，使其进入下方的分支，试图从该工作区从未保存过的预览回测中重建信号阶段的成员。工作区只决定结果存放在哪里，不决定结果的性质：无论存在哪里，候选集都属于正式运行，`CandidateSet.create` 会拒绝预览成员，而用正式注册表初始化的工作区恰好包含正式分支要打开的那些冻结候选池。
CANONICAL_RUN = EXECUTION_TIER == "canonical"

# %% [markdown]
# <a id="1-which-baselines-advance"></a>
#
# ## 1. 哪些基线可以晋级
#
# 筛选流程逐级进行：每个阶段只处理上一阶段入选的配置，晋级依据是**验证期回测的夏普比率**，从不依据信息系数。信息系数衡量模型能否正确地对合约排序，却不能说明按该排名交易的策略在扣除成本并计入资金费收支后能获得多少收益。
#
# `config/setup.yaml` 通过 `backtest.sweep.top_n_predictions` 设置各阶段的入选名额。基线阶段遍历了全部配置，资金分配阶段只考察前十名。这里需要说清楚**前十名按什么计数**：取十个不同的 `(family, config_name)` 组合，而非十个预测集。提升模型的每个检查点都会产生一个预测集，如果按预测集计数，同一配置就可能凭自身的十个检查点占满整个入围名单，把案例中的其他模型全部挤出去。`checkpoints_per_config` 随后规定每个晋级配置带入多少个检查点。这里取一个，即基线阶段得分最高的检查点，因为检查点属于配置的一部分，本阶段不会重新调选。
#
# 本案例采用 `resolve_best_predictions` 实现这条规则，但实现方式不止一种。九个案例中有五个调用它，另外四个各自实现了同一规则：`cme_futures` 在 `research_workflow.shortlist_signal_configurations` 中实现，`fx_pairs` 在自己的资金分配笔记本中定义函数实现，`sp500_options` 和 `us_equities_panel` 则直接对排好序的数据框执行筛选。它们遵循相同的规则：按验证期夏普比率排名，每个 `(family, config_name)` 保留最佳的一行，再取足声明的名额。它们的区别在于参与排名的候选池，以及池中候选不足时如何处理。这四种实现之间没有相互核对，因此不运行笔记本就推断哪些配置会晋级，只能选定一种实现为依据，对其他实现的推断就会出错。
#
# **查询范围限定为一个候选池，而非整个注册表。** `13_backtest` 已将每个标签传给下一阶段的基线冻结为 `crypto-signal-{label}`，只有这个集合的成员才有资格晋级。如果排名时不指定这个集合，就会读入注册表中的每一次信号回测，包括修正后重新运行时已淘汰的整批回测。这些记录不可更改，其对应的预测仍然有效，因此预测端的任何筛选条件都无法排除它们。此时对某个配置取 `MAX(sharpe)`，就可能依据一个没有任何现行结果与之对应的数值为该配置排名。集合成员是回测标识，应传给 `backtest_hashes`。

# %%
if CANONICAL_RUN:
    signal_members = {
        label: set(CandidateSet.one(study, name=f"crypto-signal-{label}").members)
        for label in labels
    }
else:
    # 预览运行没有可打开的冻结集合，因为候选集属于正式运行。预览运行使用自身的 13_backtest 写入本工作区的信号回测，作用与冻结集合相同。
    preview_signal = study.backtests.table(include_preview=True).filter(
        (pl.col("stage") == "signal")
        & (pl.col("split") == "validation")
        & (pl.col("execution_tier") == "preview")
        & pl.col("label").is_in(labels)
    )
    if preview_signal.is_empty():
        raise RuntimeError(
            "no preview signal backtests in this workspace; 13_backtest has to run in the "
            "same workspace before this notebook"
        )
    signal_members = {
        label: set(
            preview_signal.filter(pl.col("label") == label).get_column("backtest_hash").to_list()
        )
        for label in labels
    }

if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions("crypto_perps_funding", "allocation")
top_n = TOP_N_PREDICTIONS
# 使用 `vertical_relaxed`，因为如果某个标签下的入选模型都采用最终检查点，`checkpoint_value` 的类型就是 Null；如果某个标签下有提升模型凭带编号的检查点晋级，该列的类型就是 Int64。两者是含义完全相同的一列，但严格拼接会拒绝合并这两种类型，且只有同时处理多个标签时才会遇到这个问题。
survivors = pl.concat(
    [
        resolve_best_predictions(
            "crypto_perps_funding",
            label,
            split="validation",
            stage="signal",
            top_n=top_n,
            checkpoints_per_config=1,
            # 使用本次运行写入的注册表，预览运行对应预览注册表。
            # 在两种运行级别下，`study.root` 都指向已发布的案例目录，因此先前传入它时，预览运行会去正式注册表查询自己从未写入其中的回测。
            case_dir=study.storage_root(study.execution_tier),
            backtest_hashes=signal_members[label],
        )
        for label in labels
    ],
    how="vertical_relaxed",
)
if survivors.is_empty():
    raise RuntimeError("no baseline survivors: run 13_backtest before this notebook")

# %% [markdown]
# 每个晋级配置占一行。`sharpe` 是该配置赖以晋级的基线夏普比率。列出这个值，便于对照原候选池解读入围名单，避免孤立地看待入选配置。

# %% tags=["results"]
catalog = study.predictions.table(include_preview=not CANONICAL_RUN).filter(
    pl.col("prediction_hash").is_in(survivors.get_column("prediction_hash").implode())
)
if catalog.height != survivors.height:
    raise RuntimeError("a surviving prediction is absent from the prediction catalog")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a surviving prediction set is incomplete")

survivors.select("label", "family", "config_name", "checkpoint_value", "sharpe").sort(
    "label", "sharpe", descending=[False, True]
)

# %% [markdown]
# <a id="2-what-each-allocator-reads"></a>
#
# ## 2. 各分配器读取哪些数据
#
# 六种分配器从入场规则接收同一组入选头寸，只决定每个头寸的规模。它们的区别在于确定规模时所依据的数据。
#
# - **`score_weighted`** 是唯一读取预测值的分配器。权重与模型评分成正比，因此排名顺序体现为头寸规模的差异，各头寸不再等大。
# - **`inverse_vol`** 按每个合约自身近期收益率波动率的倒数分配权重。波动幅度为另一合约两倍的合约只分到后者一半的资金，从而使各头寸的风险贡献相近。它单独考察每个合约，不考虑合约间的联动。
# - **`risk_parity`** 使各头寸对整个投资组合波动率的贡献相等，因此需要合约间的协方差，仅有协方差矩阵的对角线还不够。对于一组大多同涨同跌的永续合约，它与 `inverse_vol` 的差别就来自对相关性的考虑。
# - **`hrp`** 即层次风险平价，先按相关程度对合约分组，在组间分配资金，再在各组内分配。它无需求协方差矩阵的逆，因此即使估计值含有噪声也能使用。
# - **`mvo_ledoit_wolf`** 则需要求逆：它先将协方差矩阵向结构更简单的估计值拉近一部分，再用它进行均值–方差优化。这种拉近就是**收缩**。之所以需要收缩，是因为用几百个观测估计的十九行十九列协方差矩阵含有相当大的噪声，直接据此优化，会使持仓集中到样本中碰巧看起来相关性最低的那一对合约上。
# - **`conformal_weighted`** 考察模型过去的预测误差有多大。它针对每个合约，取模型自身在该合约上的历史绝对误差的一个分位数；分位数越大，分配的资金就越少。这是按不确定性的倒数确定头寸规模，用共形分位数代替波动率估计。这里没有把它当作区间来使用：在每个时间戳，多头和空头各自对 `1/width` 做归一化，得到权重。因此，所有合约共有的因子都会抵消，只有合约间的差异会影响投资组合。
#
# 读取历史收益率的四种分配器使用相同的窗口，因此它们的差别来自方法本身，而非各自使用的历史数据量。

# %%
allocators = get_allocators("crypto_perps_funding")
lookback = get_allocator_lookback("crypto_perps_funding")
bar_hours = int(setup["features"]["bar_hours"])
# 显示文字：基于统计矩的分配器使用的滚动窗口：`{lookback}` 根 `{bar_hours}` 小时价格 K 线，即各分配器首次能够给出权重的决策之前约 `{lookback * bar_hours / 24:.0f}` 天的历史数据。
print(
    f"Rolling window for the moment-based allocators: {lookback} bars of "
    f"{bar_hours}-hourly prices, about {lookback * bar_hours / 24:.0f} days of history before "
    "the first decision each can weight."
)
pl.DataFrame(
    [
        {
            "allocator": allocator["method"],
            "reads": "prediction score"
            if allocator["method"] == "score_weighted"
            else "prediction error history"
            if allocator["method"] == "conformal_weighted"
            else "return history",
            "warmup_bars": strategy_warmup_periods({"allocation": allocator}),
        }
        for allocator in allocators
    ]
)

# %% [markdown]
# <a id="what-an-allocator-that-calibrates-costs-and-what-it-does-not"></a>
#
# ### 分配器为校准必须付出哪些代价，哪些可以避免
#
# `conformal_weighted` 需要先取得残差才能确定头寸规模，而只有对应的收益率已经实现，残差才可使用。因此，每次决策时的区间宽度取决于模型在该合约上已产生的全部误差，截止点是从决策时刻向前推一个标签预测期。这些误差既来自更早的折，也来自当前折中已经过去的时段。代价是需要一段**预热期**：验证期最初几次决策时还没有可用的宽度，分配器在此期间保持空仓。在本案例的 8 小时时间网格上，预热期为三个决策时点。
#
# 如果校准只用此前已经结束的完整折，代价就大得多：最早的一折之前没有其他折，分配器会在整个第一年都保持空仓。解读由此得到的数值时，需要记住这一点。**即使策略在某个期间没有入场，该期间仍计入观测期数。** 空仓一天，账面收益率恰好为零。因此，全年空仓的组合与全年每天都交易的组合报告的期数相同，所有基于这个期数的汇总都会将两者视为可比。一个在 2022 年始终空仓的策略，只因避开了一个亏损年份，就会录得本阶段最高的夏普比率。
#
# 因此，第 4 节根据已登记的收益率序列，确定每条结果实际**交易过**哪些折，只在交易折集合相同时才配对。这项检验适用于所有分配器：无论出于什么原因，只覆盖部分时段的结果与覆盖整个时段的结果都基于不同样本，直接相减会把样本差异归因于头寸规模规则。
#
# <a id="3-running-the-grid"></a>
#
# ## 3. 运行网格回测
#
# 入场规则沿用基线阶段已证实适用于十九个合约的规则，因为如果同时改变头寸规模和合约选择，就无法单独衡量其中任何一个的效果。对于每个入选预测集、每条可行入场规则和每种分配器的组合，`run_backtests` 解析出一个策略，它与自身基线仅在 `allocation` 字段上有别。
#
# 每个标签与预热长度的组合只加载一次价格数据。基于统计矩的分配器在首次决策前需要一个滚动窗口的价格数据，另两种则不需要，因此每个标签对应两个价格数据框，而非一个。这两个数据框正是回测接口原本会自行加载的数据框，因此将它们传入只改变读取次数。

# %%
warmups = sorted({strategy_warmup_periods({"allocation": item}) for item in allocators})
prices_by_key = {
    (label, warmup): load_backtest_prices_for(
        "crypto_perps_funding", label, split="validation", warmup_periods=warmup
    )
    for label in labels
    for warmup in warmups
}
schemes_by_label = {
    label: get_entry_schemes_for("crypto_perps_funding", label, n_assets=n_assets, long_short=True)
    for label in labels
}

# %%
allocations = []
for label in labels:
    label_rows = catalog.filter(pl.col("label") == label)
    for scheme in schemes_by_label[label]:
        signal = {key: value for key, value in scheme.items() if key != "name"}
        for allocator in allocators:
            warmup = strategy_warmup_periods({"allocation": allocator})
            allocation_population = (
                f"crypto-allocation-{label}-{scheme['name']}-"
                f"{allocator['method']}-{POPULATION_SUFFIX}"
            )
            execution = run_backtests(
                study,
                predictions=label_rows,
                signal=signal,
                allocation=allocator,
                prices=prices_by_key[(label, warmup)],
                chapter="ch17",
                population_name=allocation_population if CANONICAL_RUN else None,
                # 替代关系须经解析，不能直接传入声明值。下面的声明已提交到源代码库，对读者全新克隆的仓库并不适用：其中的注册表没有可供替代的旧版本，而 `create` 会拒绝一个声称要替代旧版本的初始版本。
                supersedes=population_supersedes(
                    study,
                    name=allocation_population,
                    declared=SUPERSEDES_ALLOCATION.get(allocation_population),
                )
                if CANONICAL_RUN
                else None,
            )
            allocations.append((label, scheme["name"], allocator["method"], execution))
            # 显示文字：`{label}` / `{scheme['name']}` / `{allocator['method']}`：已登记 `{len(execution.results)}` 次回测
            #   本次运行：`{execution.disclosure()}`
            print(
                f"{label} / {scheme['name']} / {allocator['method']}: "
                f"{len(execution.results)} backtests registered\n"
                f"  this execution: {execution.disclosure()}"
            )

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 回测结果
#
# 从注册表读回结果，每个分配器占一行。`traded_folds` 列出每条结果实际持有头寸的验证折。下文根据已登记的收益率序列确定这些折，不根据分配器名称推断。折的编号只用于标识，不代表时间顺序：前向滚动划分在创建每一折时为其编号，因此这里按日期从早到晚列出各折。

# %%
# 要读取的行已明确指定：冻结的信号候选集收录的基线，加上本次运行刚登记的资金分配回测。若改为按 `stage IN (signal, allocation)` 从注册表读取，就会把这两个阶段已淘汰的历代结果全部重新纳入网格，而已被替代的结果不具备候选资格。
allocation_hashes = {
    result.hash for _, _, _, execution in allocations for result in execution.results
}
in_play = set().union(*signal_members.values()) | allocation_hashes
results = study.backtests.table(include_preview=not CANONICAL_RUN).filter(
    pl.col("backtest_hash").is_in(list(in_play))
)
if results.filter(~pl.col("complete")).height:
    raise RuntimeError("the backtest catalog contains incomplete members")

entry_rule = (
    pl.col("signal_method")
    + pl.when(pl.col("spec_json").str.json_path_match("$.strategy.signal.top_k").is_not_null())
    .then(pl.lit("_top") + pl.col("spec_json").str.json_path_match("$.strategy.signal.top_k"))
    .otherwise(pl.lit(""))
).alias("entry_rule")
keyed = results.with_columns(
    entry_rule,
    pl.col("allocation_method").fill_null("equal_weight").alias("allocator"),
)

# %% [markdown]
# 预测集标明了每次决策所属的折，而每条结果实际持仓的日期可以从其登记的收益率序列中确定：策略空仓当天的收益率恰好为零。将持仓日期与各折的日期窗口取交集，就能确定每条结果交易过哪些折。只有两条结果交易过的折相同，才能计算它们的差值。由于折的编号不按日期排列，这里按日期对窗口排序。


# %%
def fold_windows(label: str) -> pl.DataFrame:
    # 中文说明
    # 给定标签各验证折的首个和末个决策日期。
    #
    # 13_backtest 已确认，同一标签的所有配置都对相同的键进行预测，因此只需一个预测集即可取得所有配置共用的验证折日历。
    """First and last decision date of each validation fold, for one label.

    Every configuration for a label predicts the same keys, which 13_backtest established, so
    one prediction set carries the fold calendar for all of them.
    """
    reference = catalog.filter(pl.col("label") == label).sort("prediction_hash")
    return (
        Result.open(study, reference.item(0, "prediction_hash"), include_preview=not CANONICAL_RUN)
        .load()
        .group_by("fold")
        .agg(
            fold_start=pl.col("timestamp").min().dt.date(),
            fold_end=pl.col("timestamp").max().dt.date(),
        )
        .sort("fold_start")
    )


# %%
def traded_folds(backtest_hash: str, windows: pl.DataFrame) -> tuple[int, ...]:
    # 中文说明
    # 确定一条已登记的结果实际在哪些验证折中持有过头寸。
    """Which validation folds one registered result actually held a position in."""
    returns = pl.read_parquet(
        STORAGE_ROOT / "run_log" / "backtest" / backtest_hash / "daily_returns.parquet"
    )
    column = next(name for name in returns.columns if name != "timestamp")
    active = returns.filter(pl.col(column) != 0).select(pl.col("timestamp").dt.date().alias("day"))
    if active.is_empty():
        return ()
    return tuple(
        int(row["fold"])
        for row in windows.iter_rows(named=True)
        if active.filter(pl.col("day").is_between(row["fold_start"], row["fold_end"])).height
    )


# %%
windows_by_label = {label: fold_windows(label) for label in labels}
keyed = keyed.with_columns(
    pl.Series(
        "traded_folds",
        [
            "+".join(
                str(fold)
                for fold in traded_folds(row["backtest_hash"], windows_by_label[row["label"]])
            )
            for row in keyed.iter_rows(named=True)
        ],
    )
)

# %% tags=["results"]
allocation_grid = (
    keyed.filter(pl.col("stage") == "allocation")
    .group_by("allocator")
    .agg(
        backtests=pl.len(),
        labels=pl.col("label").n_unique(),
        median_sharpe=pl.col("sharpe").median(),
        above_zero=(pl.col("sharpe") > 0).sum(),
        traded_folds=pl.col("traded_folds").unique().sort().str.join(", "),
        median_turnover=pl.col("avg_turnover").median(),
    )
    .sort("allocator")
)
allocation_grid

# %% [markdown]
# <a id="the-paired-difference-one-field-at-a-time"></a>
#
# ### 配对差值：每次只改变一个字段
#
# 比较两个阶段各自的第一名，并不能证明调整头寸规模有所帮助：资金分配阶段和基线阶段的第一名可能采用不同的模型和不同的检查点，此时两者的差距既包含头寸规模的影响，也包含搜索的影响。下面的连接操作将每条资金分配结果与采用**相同预测集和相同入场规则**的基线配对，使两者唯一不同的字段就是分配器，再报告配对差值。
#
# 只有双方交易过的折相同，才纳入配对比较。共形分配器的记录正是因此被排除。其他结果无论出于什么原因，只要有部分时段未入场而使交易折不一致，也同样会被排除。检验依据是回测中实际发生的交易，而非产生结果的分配器。

# %% tags=["results"]
baseline = keyed.filter(pl.col("stage") == "signal").select(
    "prediction_hash",
    "entry_rule",
    pl.col("sharpe").alias("baseline_sharpe"),
    pl.col("traded_folds").alias("baseline_traded_folds"),
)
allocation = keyed.filter(pl.col("stage") == "allocation")
paired = (
    allocation.join(baseline, on=["prediction_hash", "entry_rule"], how="inner")
    .filter(pl.col("traded_folds") == pl.col("baseline_traded_folds"))
    .with_columns((pl.col("sharpe") - pl.col("baseline_sharpe")).alias("sharpe_change"))
)
unpaired = (
    allocation.join(baseline, on=["prediction_hash", "entry_rule"], how="inner")
    .filter(pl.col("traded_folds") != pl.col("baseline_traded_folds"))
    .group_by("allocator")
    .agg(left_unpaired=pl.len(), traded_folds=pl.col("traded_folds").unique().sort().str.join(", "))
    .sort("allocator")
)
# 显示文字：`{paired.height}` 次配对比较
print(f"{paired.height} paired comparisons")
print(unpaired)

paired.group_by("allocator").agg(
    pairs=pl.len(),
    median_change=pl.col("sharpe_change").median(),
    improved=(pl.col("sharpe_change") > 0).sum(),
    best_change=pl.col("sharpe_change").max(),
    worst_change=pl.col("sharpe_change").min(),
).sort("allocator")

# %% [markdown]
# 每个分配器对应一个分布，涵盖它的全部配对结果。零线代表等权基线。零线上方的每个点都表示，对应配置在调整头寸规模后表现有所改善。解读每个分布时，零线上方的点所占的比例比其中任何一个点都更有参考价值。

# %%
order = sorted(set(paired.get_column("allocator")))
fig = go.Figure()
for allocator in order:
    panel = paired.filter(pl.col("allocator") == allocator)
    fig.add_trace(
        go.Box(
            y=panel.get_column("sharpe_change").to_list(),
            name=allocator,
            marker_color=COLORS["blue"],
            boxpoints="all",
            jitter=0.4,
            pointpos=0,
            marker={"size": 3, "opacity": 0.5},
            showlegend=False,
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：夏普比率减去自身等权基线的夏普比率
fig.update_layout(
    title={
        "text": "Change in validation Sharpe from the equal-weight baseline"
        "<br><sup>One point per prediction set and entry rule; the pair differs only in the "
        "allocator</sup>",
        "x": 0.02,
        "xanchor": "left",
    },
    xaxis_title="Allocator",
    yaxis_title="Sharpe minus its own equal-weight baseline",
    height=520,
    width=1000,
)
# 显示文字：箱线图展示验证期年化夏普比率相对于等权基线的变化，每个分配器对应一个箱体，每组配对以一个点叠加显示。配对的等权基线采用相同的预测集和入场规则。水平虚线标出零值，表示相对于等权没有变化。每个分配器的分布都跨过零线，各箱体也彼此重叠，因此没有哪个分配器的表现与等权或其他分配器明显区分开来。
show_plotly_with_alt(
    fig,
    "Box plots with every pair overlaid as a point, one box per allocator, of the change in "
    "annualized validation Sharpe against the equal-weight baseline built on the same prediction "
    "set and entry rule. A dashed horizontal line marks zero, meaning no change from equal "
    "weight. Every allocator's distribution straddles that line, and the boxes overlap one "
    "another, so no allocator separates from equal weight or from the others.",
)

# %% [markdown]
# <a id="5-the-candidate-set-each-label-hands-on"></a>
#
# ## 5. 每个标签传给下一阶段的候选集
#
# 接下来的两个阶段将基线结果与资金分配结果**放在一起**筛选，这正是筛选流程的规定：风险管理阶段要考察的是，叠加风险控制能否改善迄今找到的夏普比率最高的配置，而等权配置仍有资格成为这一配置。每个标签对应一个集合，收录两个阶段的结果。
#
# **候选集只收录在每个验证折都交易过的结果**，这项排除规则有实质作用，并非只是整理数据。后续筛选依据验证期夏普比率，而在一折上得到的夏普比率与在两折上得到的夏普比率，不能简单比较大小，因为它们衡量的是不同的时期。因此，如果其他策略都在某一折交易且表现不佳，一个在该折始终空仓的策略并不会因此成为更强的候选者，而是与它们缺乏可比性。如果把它也纳入筛选，最终选中哪种配置就会取决于每个候选策略碰巧在哪些时期承担了风险敞口。
#
# 对 `conformal_weighted` 来说，这是由方法本身决定的，并非偶然：其区间需要用更早的一折来校准，因此它始终无法在最早的一折交易，而在两折划分中，这就占了整个时期的一半。这些结果仍登记在册，也仍可在上面的网格中看到。它们不参与后续评选，否则就会把风险敞口的差异误当作策略能力。
#
# 集合由其成员标识，因此重新运行时如果收录的结果相同，就会返回已有的集合。如果因为上游做了修正或收录规则发生变化，重新运行时收录了不同的结果，就会产生第二代集合，并且必须在 `SUPERSEDES` 中指明它替代的是哪一代。这一步有实际作用：`15_risk_management` 和 `19_strategy_analysis` 都按名称查找该集合，如果同一名称下有两代集合同時有效，它们就无法判断某条结果来自哪一次比较。集合发生变化时，报错信息会指明应传入的上一代集合的哈希值。

# %%
admitted_by_label: dict[str, list[str]] = {}
for label in labels:
    label_rows = keyed.filter(pl.col("label") == label)
    # 按日期顺序取该标签声明的所有折。不能用观测中出现次数最多的值，否则，多数结果碰巧覆盖了哪些折，哪些折就会被当作完整的风险敞口。
    full = "+".join(str(fold) for fold in windows_by_label[label].get_column("fold").to_list())
    admitted = label_rows.filter(pl.col("traded_folds") == full)
    excluded = label_rows.height - admitted.height
    set_name = f"crypto-signal-allocation-{label}"
    if CANONICAL_RUN:
        members = study.backtests.freeze(
            results.filter(
                pl.col("backtest_hash").is_in(admitted.get_column("backtest_hash").implode())
            ),
            name=set_name,
            # 既可以用标签作键，也可以用集合全名作键，操作被拒绝时打印的就是集合全名。
            # 最自然的做法是把报错给出的名称原样粘贴回来，但过去这样做会匹配不到。
            # 这里使用解析器的原因与上面处理资金分配候选池版本沿革时相同。
            supersedes=candidate_set_supersedes(
                study, name=set_name, declared=SUPERSEDES.get(set_name) or SUPERSEDES.get(label)
            ),
        )
        admitted_by_label[label] = list(members.members)
        # 显示文字：`{members.name}`：`{len(members.members)}` 个成员在验证折 `{full}` 中交易过；另有 `{excluded}` 个因交易过的折较少而被排除
        print(
            f"{members.name}: {len(members.members)} members traded folds {full}; "
            f"{excluded} excluded for trading fewer"
        )
    else:
        admitted_by_label[label] = admitted.get_column("backtest_hash").to_list()
        # 显示文字：`{set_name}`（预览）：`{len(admitted_by_label[label])}` 个成员在验证折 `{full}` 中交易过；另有 `{excluded}` 个因交易过的折较少而被排除，集合未冻结
        print(
            f"{set_name} (preview): {len(admitted_by_label[label])} members traded folds "
            f"{full}; {excluded} excluded for trading fewer, not frozen"
        )

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 要关注什么
#
# **仓位分配规则只能在排名选出的合约之间重新分配资金。** 六种方法都只改变各合约的持仓量，持有的合约完全相同。因此，入场规则决定了这一阶段所能带来的改进上限。如果排名选错了合约，再怎么调整仓位也无法让它成为好策略。正因如此，筛选流程先选合约，再分配仓位，而不把两者放在一起搜索。
#
# **只有配对差值才能如实反映这一阶段带来的改进。** 上表中的每条配置结果都有一条对应的基线结果，两者采用相同的预测集、检查点、入场规则、成本和资金费，两者夏普比率的差值反映了配置方法的影响。本阶段与上一阶段最高夏普比率之差却不能这样解读：两个最高值来自不同的配置，两者的差距大多源于选出它们的搜索过程。
#
# **两种看似相近的配置方法，需要估计的参数数量可能不同。** `inverse_vol` 对每份合约只需要估计一个数值，而 `risk_parity`、`hrp` 和 `mvo_ledoit_wolf` 都需要用同一窗口的数据估计整个协方差矩阵。在给定的一段历史数据上，配置方法估计的参数越多，得到的权重中噪声所占的比重就越大。对于十九份合约和几百个观测值，这一点不可忽视。这也是 `mvo_ledoit_wolf` 采用收缩估计、`hrp` 采用聚类的原因：两者都让同样的数据只需支撑更少的参数估计。
#
# **未能配对的结果也会报告，不会被悄悄删去。** 即使某项结果实际参与交易的验证折少于其基线，它仍然是真实的回测结果，也会照常登记。只是当策略空仓而基线持有头寸时，两者就不具可比性。因此，这类记录会保留在网格结果表中，但不纳入配对数据表。配对数量旁列出的未配对数据表会注明涉及哪些配置方法，以及这些记录实际在哪些验证折交易过。如今每种配置方法都在每个验证折上进行校准，因此预计未配对数据表为空。这正是检查正常运行时应有的结果，不能据此取消检查。
#
# **观测期数不等于实际持仓期数。** 空仓日仍会记入零收益，因此，无论策略在某个验证折中参与了交易还是全程空仓，记录的期数以及基于期数的任何检查结果都完全相同。这样的比较会掩盖实际持仓的差异。要发现它，必须查看收益率序列，单看汇总行是不够的。
#
# **已知局限。** 所有基于统计矩的配置方法都使用相同长度的滚动窗口，因此这里无法判断某种方法是否更适合使用更长或更短的历史数据。窗口长度会成为另一个搜索维度，扩大筛选流程原本要缩小的搜索范围。交易成本采用预设的固定费率，仓位分配会直接影响成本，因为资金分配得越均匀，每次再平衡时组合中需要换手的资金占比就越大。[`16_costs`](16_costs.ipynb) 会在筛选流程的最后阶段改变这一成本假设。这里的所有数值都在验证折上测得。
#
# **下一步**：[`15_risk_management`](15_risk_management.ipynb) 固定入选的配置，检验对单个头寸实施风险控制能否改善其表现。随后，[`16_costs`](16_costs.ipynb) 测算胜出配置的交易成本，这是整个流程中唯一不做筛选的阶段。
