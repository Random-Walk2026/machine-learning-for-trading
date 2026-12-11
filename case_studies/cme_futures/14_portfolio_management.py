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
# <a id="cme-futures-portfolio-allocation"></a>
#
# # CME 期货：投资组合配置
#
# 基线阶段按等权组合在验证期回测中的夏普比率，对完整配置进行排名。对于每个标签，本笔记本按预设数量选取不同的模型配置，为每种配置保留表现最佳的检查点与信号集中度组合，再评估预先声明的其他头寸规模确定方法。等权法本身就是基线，因此不在这些方法之列。由于 `stage` 不参与 `backtest_hash` 的计算，在此重新运行等权法会生成一条与原基线记录哈希值相同的记录，其中一条会在没有提示的情况下丢失。检查本案例重建前的存储记录可见，48 条记录标记为 `stage='signal'`，同时带有 `allocation.method='equal_weight'`，而配置阶段一条等权记录也没有。
#
# 所有配置方法的回溯窗口均取自本案例的配置文件。正式运行的方法集合在执行前就已确定，机器快慢和运行中捕获的故障都不会改变要运行哪些方法。

# %% [markdown]
# <a id="what-allocation-decides-and-why-it-is-not-a-detail"></a>
#
# ## 组合配置决定什么，为什么它如此重要
#
# 基线策略为每个入选品种分配了相同规模的头寸。这本身就是一项选择，而且含义明确：信号排名只提供应持有*哪些品种*的信息，并未说明每个品种应*持有多少*。
#
# 其他配置方法对这一假设提出了质疑。它们依据排名未体现的特征确定头寸规模，例如品种过去的波动率、它与其他品种如何联动，或模型对预测有多大把握。其依据是，即使信号给两个品种相同的排名，也未必值得为二者承担相同金额的风险。
#
# 由于合约本身的特性，头寸配置对期货的影响比对股票更大。即使名义敞口相同，黄金合约和天然气合约的风险也截然不同，因为两者的波动率相差很大，价格走势也不同步。因此，等权配置的期货组合在风险分配上有明显偏重：波动最大的那些合约会主导组合的实际风险。无论信号给出怎样的排名，三十个头寸中只需两三个就可能主导组合的整体表现。
#
# <a id="what-the-alternatives-are-actually-doing"></a>
#
# ### 各种备选方法具体如何配置头寸
#
# 这些预先声明的方法区别在于需要估计多少个量，理解它们时应从这一点入手。按品种自身波动率的倒数确定头寸规模，每个品种只需估计一个数值，无需考虑品种间的关系。在品种相互独立的假设下，这种做法能使各品种的风险贡献相等。尽管实际中各品种并不独立，但用少量数据就能较准确地估计单个品种的波动率，因此这种方法较为稳健。利用品种间协方差的方法原则上可能做得更好，因为分散风险的效果取决于各序列之间的关系，单看任何一个序列都无法判断。实际应用中，这些方法必须用同一段历史数据估计多得多的量。用短窗口估计的协方差矩阵主要反映噪声，优化器却会把噪声当作信号。因此，更复杂的方法并不总是表现更好，这里需要实际比较，不能预设优劣。
#
# <a id="why-the-lookbacks-are-declared-in-configuration"></a>
#
# ### 为什么要在配置文件中声明回溯窗口
#
# 每种配置方法都依据历史数据进行估计。历史窗口的长度是一个自由参数，对结果有实质影响：短窗口能迅速跟上市场状态的变化，但噪声较多；长窗口的估计更稳定，但反应滞后。如果按验证期夏普比率选择窗口，就等于用同一段市场走势拟合并评估配置方法，由此产生的改善将无法与真正的改善区分开来。回溯窗口与风险叠加措施的参数都取自 `config/setup.yaml`，原因相同。
#
# <a id="why-equal-weight-is-excluded-here-rather-than-re-run"></a>
#
# ### 为什么此处排除等权法，不再重跑
#
# 等权法就是基线。参数单元格上方的段落记录了在本阶段重跑等权法的后果：由于 `stage` 不参与 `backtest_hash` 的计算，新记录与原基线记录的哈希值相同，其中一条会在没有提示的情况下丢失。检查本案例重建前的存储记录可见，48 条记录带有 `stage='signal'`，同时声明了 `allocation.method='equal_weight'`，而配置阶段一条等权记录也没有。读者关心的是各配置方法与等权法相比表现如何，直接与已有的基线结果集比较即可，无需在此重新计算。
#
# <a id="these-candidates-stay-eligible"></a>
#
# ### 这些候选方案仍可参与最终遴选
#
# 配置结果会进入最终候选池，因此，如果某种配置方法确实提高了验证期夏普比率，本案例最终就可能采用它。后续分析还要考虑一点：除等权法外，每种配置方法都会随估计值变化调整头寸规模，由此产生基线策略原本没有的换手。`16_costs` 会计入这部分成本，此处看到的配置优势尚未扣除成本。

# %%
# 中文说明
# 运行预先声明的 CME 期货组合配置方案集。
"""Run the declared CME futures allocation population."""

from case_studies.cme_futures.research_workflow import (
    ALL_LABELS,
    create_label_candidate_sets,
    open_study,
    product_universe_table,
    run_official_backtest_requests,
    shortlist_signal_configurations,
    strategy_request_frame,
)
from case_studies.research.population import SUPERSEDES_LIVE, supersedes_for_run
from case_studies.utils.sweep_config import get_allocators, get_top_n_predictions

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str | None = None
PREVIEW_LABELS: list[str] = []
PREVIEW_MAX_BASELINE_ROWS = 0
# None 表示采用 `setup.yaml` 声明的入围数量，传入整数则覆盖该值。
# 在此声明是因为 papermill 只能绑定参数单元格中已有的名称。如果向未声明该参数的笔记本传入
# TOP_N_PREDICTIONS，运行仍会按原先声明的数量扫描，并以退出码 0 结束。
TOP_N_PREDICTIONS = None

# 已命名的配置方案集不可就地修改，因此，如果本次运行的成员发生变化，就必须指明要替代哪一代。
# 上游任何改变回测标识的操作都会改变集合成员，例如修正标签、更改核算字段，或在重置注册表后重新运行。
# `OfficialPopulation.create` 会拒绝以已有名称写入不同的成员列表。
# `"live"` 指运行开始时生效的那一代，因此即使某次运行发布了新一代，提交到代码库中的这个值也不会过时。
# 在新检出的代码库中，尚无可替代的代次，因此不会传入任何代次，运行会写入首份快照。
ALLOCATION_POPULATION = "cme_futures-allocation-validation-v1"
SUPERSEDES_ALLOCATION_POPULATION: str = SUPERSEDES_LIVE

# 本笔记本为各标签冻结的候选集也不能在原名称下就地修改，原因与上述配置方案集相同：
# `CandidateSet.create` 会拒绝以已有名称写入变更后的成员列表。
# 此前没有任何值传入指定替代代次的参数，因此，只要集合成员发生变化，运行就会在拟合后的冻结步骤停止，
# 而且没有参数可用来指明应替代哪一代。扩大扫描范围必然会改变集合成员。
#
# 每个名称都映射到本次运行要替代的代次。`"live"` 指定版本谱系，并据此查找当前代次，因此这种写法不会过时。
# 如果直接指定最新一代，只在下次发布前有效，因为 `create` 只接受最新一代。
# 这项声明先经 `candidate_set_supersedes` 解析，再传入。因此，在读者全新克隆的代码库中，
# 即使没有可替代的代次，甚至连 `candidate_sets` 表通常都不存在，也能成功发布第一代。
# 原样重跑时根本不会读取这项声明：集合的哈希值由成员及其契约计算得出，已有的名称绑定即可确定对应集合。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "cme_futures-allocation-fwd_ret_5d-v1": "live",
    "cme_futures-allocation-fwd_ret_21d-v1": "live",
}

# %% [markdown]
# <a id="select-signal-configurations-by-validation-sharpe"></a>
#
# ## 按验证期夏普比率选择信号配置
#
# 入围名单由确定性规则生成。程序按夏普比率从高到低扫描不可变的信号候选集，比率相同时按回测标识排序，并为每个不同的 `(family, config_name)` 组合保留一个具体的检查点及其对应策略。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_BASELINE_ROWS:
        raise ValueError("canonical execution cannot declare preview reductions")
    labels = ALL_LABELS
elif EXECUTION_TIER == "preview":
    if WORKSPACE is None or not PREVIEW_LABELS or PREVIEW_MAX_BASELINE_ROWS < 1:
        raise ValueError(
            "preview execution requires WORKSPACE, PREVIEW_LABELS and PREVIEW_MAX_BASELINE_ROWS"
        )
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    labels = tuple(PREVIEW_LABELS)
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
universe = product_universe_table()
universe

# %% [markdown]
# <a id="how-many-baseline-configurations-the-position-sizing-methods-run-on"></a>
#
# ## 在多少种基线配置上运行头寸规模确定方法
#
# **为什么只选入围配置，而不使用每一条基线记录。** 只对表现最好的配置应用头寸配置方法，因为要考察的是配置方法本身，底层策略配置并非考察对象。如果在每条基线记录上都运行每种方法，候选总数就会变为原来的方法数倍，回答的却是一个无人提出的问题。这样还会大幅增加有效试验次数，而后续计算折减夏普比率时还得除以这个数。为每种配置保留表现最佳的检查点与信号集中度组合，就能在原本会被采用的策略上考察配置方法的作用。
#
# 正式运行从 `setup.yaml` 读取入围数量，这是为配置阶段声明的数量。预览运行不能沿用它：预览只对基线阶段的有限子集进行回测，候选池中不同配置的数量达不到正式运行的要求，因此 `shortlist_signal_configurations` 会拒绝执行。这正是严格检查的目的，以免在没有提示的情况下返回过少的配置。因此，预览运行单独声明入围数量，并同样严格地执行这一要求。
#
# `TOP_N_PREDICTIONS` 可覆盖上述两种设置，使扫描范围超出随代码发布的默认声明。覆盖后的数量也须严格满足：如果候选池凑不齐指定数量，此处就会抛出异常，不会悄悄缩减。要扫描所有配置，应传入 `0`；在被覆盖的声明上一行，`top_n_predictions.signal` 也是用这个值表示全部配置。为了确保全部纳入而传入一个足够大的数，表达的并非同一请求：若请求 999 个配置而集合中只有 50 个，程序就无法判断集合是否已意外缩减至 50 个，因此仍会拒绝执行。

# %%
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = (
        get_top_n_predictions("cme_futures", "allocation")
        if EXECUTION_TIER == "canonical"
        else PREVIEW_MAX_BASELINE_ROWS
    )
shortlist_size = TOP_N_PREDICTIONS
allocators = get_allocators("cme_futures")
if not allocators:
    raise ValueError("the configured allocator population is empty")
if any(allocation.get("method") == "equal_weight" for allocation in allocators):
    raise ValueError(
        "equal_weight is the baseline stage, not an allocator: `stage` is not part of "
        "`backtest_hash`, so an equal-weight reweight hashes identically to its baseline "
        "parent and one of the two rows is lost. Remove it from the configured menu."
    )

request_rows = []
for label in labels:
    for baseline in shortlist_signal_configurations(
        study,
        label=label,
        limit=shortlist_size,
        execution_tier=EXECUTION_TIER,
    ):
        prediction_hash = baseline.registry_record()["prediction_hash"]
        signal = baseline.spec()["strategy"]["signal"]
        for allocation in allocators:
            method = allocation["method"]
            request_rows.append(
                {
                    "request_name": f"{baseline.hash}-{method}",
                    "prediction_hash": prediction_hash,
                    "label": label,
                    "signal": signal,
                    "allocation": allocation,
                    "risk": None,
                    "costs": None,
                    "chapter": "ch17",
                }
            )
requests = strategy_request_frame(request_rows)
requests.select("request_name", "prediction_hash", "label", "signal", "allocation")

# %% [markdown]
# <a id="execute-and-freeze-allocation-candidates"></a>
#
# ## 运行并冻结候选配置方案
#
# 基于统计矩的配置方法只能使用每次决策前的价格历史。以品种为键、具有明确类型的决策记录保留了所选预测、移仓审计记录、到期信息引用和配置设置。
#
# “只使用每次决策前的价格历史”是本阶段的因果性要求，配置方法很容易违反这一要求。如果用全样本估计协方差或波动率，就会依据市场当时尚未显现的离散程度来确定每个头寸的规模。由此构建的组合看似风险均衡，依据的却是当时无法获得的信息。每次决策时都要重新估计，而且只使用严格早于决策时点的历史数据。
#
# 结果会冻结为具名集合，参数单元格中的 `SUPERSEDES_ALLOCATION_POPULATION` 指明重跑时要替代哪一代。被替代的快照仍保存在注册表中，因此，从中引用的夏普比率仍可追溯到计算该比率时所用的集合。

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
candidate_sets = (
    create_label_candidate_sets(
        study, execution, stage="allocation", supersedes_by_set=SUPERSEDES_CANDIDATE_SETS
    )
    if EXECUTION_TIER == "canonical"
    else {}
)

# %% [markdown]
# `source` 标明每个成员是本次运行计算得到的，还是因注册表中已有相同标识的记录而直接取自注册表。重跑已登记的扫描时，所有成员都标记为 `reused`，几秒钟即可完成。没有这一列，就无法区分本次运行是复用了所有结果，还是重新计算了每一行。

# %% tags=["results"]
execution.catalog_rows.sort("label", "request_name")

# %% [markdown]
# 接下来的两个执行笔记本会针对每个标签合并信号阶段与配置阶段的结果，从中选出验证期夏普比率最高的方案。成本敏感性分析用于诊断，风险叠加方案仍可参与最终遴选。
