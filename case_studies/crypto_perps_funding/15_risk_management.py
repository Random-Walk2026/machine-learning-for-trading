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
# <a id="crypto-perpetuals-fourteen-ways-to-leave-a-position-early"></a>
#
# # 加密货币永续合约：十四种提前平仓的方法
#
# 前两个阶段决定了持有哪些合约，以及每种合约持有多少。两个阶段都没有决定何时平仓。到目前为止，每个头寸都持有到入场规则不再选中它。每 8 小时调仓一次，单次入选最多覆盖一个资金费结算周期，连续入选则可以持有多个周期。本笔记本每次加入一条规则，让头寸在入场规则不再选中它之前平仓。
#
# `config/setup.yaml` 声明了三类规则。**止损**在头寸亏损达到入场价格的固定比例时平仓。**跟踪止损**在价格从持仓以来的最高价回落固定比例时平仓，因此触发价随新高上移，且不会下移。**定时退出**在持仓达到固定的 K 线根数后平仓，无论价格如何变化。
#
# **叠加风控能做什么，不能做什么。** 它不会增加头寸，因此无法改善排名。它只能削减排名已选头寸收益分布的左尾，为此要付出两种代价：平仓是一笔交易，会产生佣金和滑点；提前平仓也意味着停止收取或支付资金费。对于永续合约，后一项影响不可忽略，因为获取资金费正是这类持有收益策略建仓的理由。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 区分头寸级与组合级风控，并说明单策略组合能够体现哪一类风控。
# - 运行叠加风控，使其与对应的无叠加风控结果仅有一个字段不同，并解读配对差值。
# - 说明为什么在某一数据划分上校准的阈值不能再参与同一划分上的筛选，即使校准看似只反映数据本身的特征，而非收益特征。
# - 识别对结算资金费的工具提前平仓所付出的两种不同代价。
#
# **对应章节**：第 19 章（风险管理）。
#
# **前置条件**：[`14_portfolio_management`](14_portfolio_management.ipynb) 已为每个标签冻结一个候选集。
#
# **写入内容**：为每个标签与每项已声明风控的组合写入一次 `stage='risk_overlay'` 回测，并为每个标签写入一个涵盖全部三个阶段的候选集，供 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 从中选择最终配置。

# %%
# 中文说明
# 对筛选后保留的加密货币永续合约配置运行已声明的叠加风控网格。
"""Run the declared risk-overlay grid on the surviving crypto perpetuals configuration."""

import json

import plotly.graph_objects as go
import polars as pl

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
    allocation_pool,
    selected_allocation_results,
)
from case_studies.research import (
    Result,
    candidate_set_supersedes,
    open_study,
    population_supersedes,
    run_backtests,
)
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.strategy_analysis import rank_returns_on_common_support
from case_studies.utils.sweep_config import (
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from case_studies.utils.uncertainty import periods_per_year_from_setup
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
POPULATION_SUFFIX = "v2"
# 此处留空，并保持为空。为重建阶段 04 的留出集，注册表已重置，因此下列每个名称都以第一代发布，没有前代需要替换。只有重新运行改变了某个已有名称对应的成员时，才需要声明替换关系。操作被拒绝时会打印名称和哈希值。替换关系须通过共享解析器确定，不能直接传入声明值，因为读者全新克隆的仓库中没有可供替换的前代。
SUPERSEDES: dict[str, str] = {}
# 指定叠加风控网格对每个标签使用多少个父配置。设为 `None` 时读取 `backtest.sweep.top_n_predictions.risk_overlay`，本案例将其声明为 1，原因见下文。在 2026-09-20 之前，这个 1 是写死在 `selected_allocation_result` 中的常量，因此无法读取配置声明的搜索宽度，启动运行时也无法扩大搜索范围。如果运行时超过声明的宽度，就要为每个父配置与风控的组合发布一个结果集，而不再按标签与风控的组合发布，因为此时仅凭标签已无法确定成员列表。
TOP_N_COMBOS = None

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)
labels = list(LABELS) if LABELS else list(ALL_LABELS)
# 本次运行写入和读回自身结果的位置：正式运行使用已发布的案例目录，其他运行使用独立的预览目录。两个层级的 `study.root` 都指向发布目录，因此预览运行若从中读取，就会读到其他运行的注册表。
STORAGE_ROOT = study.storage_root(study.execution_tier)
# 正式运行读取筛选流程已冻结的集合，并发布自己的集合。预览运行只读写自身产生的结果。这由运行级别决定，与工作区无关。为正式运行指定工作区，整套计算仍会照常执行，只是结果写到另一个位置，因此它会读取正式级别的记录，并将结果发布到指定的注册表。过去在这里判断 WORKSPACE，会把这样的正式运行误判为预览运行，使它读不到自己的笔记本 14 刚写入的正式资金分配记录，并报错停止：'no preview baseline or allocation backtest ... traded in this workspace'。
CANONICAL_RUN = EXECUTION_TIER == "canonical"
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions("crypto_perps_funding", "risk_overlay")
if TOP_N_COMBOS < 1:
    raise ValueError("the risk overlay needs at least one parent per label")

# %% [markdown]
# <a id="1-what-the-overlay-is-applied-to"></a>
#
# ## 1. 叠加风控应用于哪些配置
#
# 根据 `backtest.sweep.top_n_predictions.risk_overlay`，筛选流程只将每个标签排名第一的配置交给本阶段。只选一个是有意为之：叠加风控是在相同的验证折上再次搜索，对十个配置分别应用十四项风控，就相当于对同一年的数据评估一百四十次。我们要问的是，风控能否改善本案例已经选出的配置，而非哪项风控在网格中的某处看起来最好。
#
# 读取配置分配结果集的是本阶段。[`16_costs`](16_costs.ipynb) 位于本阶段下游，并非与之并行。成本敏感性分析要测算通过整个筛选流程的配置所承担的成本，因此读取的是本笔记本末尾冻结的集合，而非此处读入的集合。

# %%
chosen_by_label = {
    label: selected_allocation_results(
        study, label=label, canonical=CANONICAL_RUN, top_n=TOP_N_COMBOS
    )
    for label in labels
}
chosen_pairs = [(label, chosen) for label, results in chosen_by_label.items() for chosen in results]
chosen_hashes = [chosen.hash for _, chosen in chosen_pairs]
# 各优胜配置所来自的候选池。保留候选池，是因为下文的配对差值必须以同一代中未加风控的结果为基准，不能随意使用注册表中该标签下的其他结果。
allocation_pool_hashes = [
    member
    for label in labels
    for member in allocation_pool(study, label=label, canonical=CANONICAL_RUN)
]

# %% [markdown]
# 每个标签一行，列出评估各项叠加风控时作为参照的配置，以及计算配对差值所用的无风控基准数值。

# %% tags=["results"]
backtests = study.backtests.table(include_preview=not CANONICAL_RUN)
baseline = backtests.filter(pl.col("backtest_hash").is_in(chosen_hashes)).select(
    "label",
    "stage",
    "family",
    "config_name",
    pl.col("allocation_method").fill_null("equal_weight").alias("allocator"),
    "sharpe",
    "max_drawdown",
    "num_trades",
    "backtest_hash",
)
if baseline.height != len(chosen_hashes):
    raise RuntimeError("a selected result is absent from the backtest catalog")
baseline.drop("backtest_hash").sort("label")

# %% [markdown]
# <a id="2-the-declared-controls"></a>
#
# ## 2. 已声明的风控规则
#
# 共有十四条头寸级规则：四条止损、七条跟踪止损和三条定时退出。**头寸级**风控根据单个头寸自身的价格轨迹，对该头寸作出决策。**组合级**风控考察整个组合的回撤、已实现波动率或市场状态估计，并统一调整所有头寸的规模或全面停止交易。本案例的 `config/setup.yaml` 没有声明组合级风控，下面的代码单元会读取并报告这一事实，而不把它当作假设。一个由十九种合约构成、每八小时调仓一次的多空组合，并没有独立于这些头寸的市场状态，因此在这里添加组合级风控，只会重复头寸级风控的作用，触发却更慢。
#
# <a id="why-no-calibrated-threshold-is-in-the-grid"></a>
#
# ### 为什么网格中没有经过校准的阈值
#
# 还有一种颇具吸引力的第十五种做法，即直接从数据中确定阈值。例如，取最大不利变动的第十百分位数，把止损位设在价格实际发生反转的位置。本案例没有采用这种做法。由于这种校准看起来无伤大雅，有必要准确说明原因。
#
# 这种做法会先用验证期价格拟合阈值，再按验证期夏普比率选择叠加风控。这样一来，阈值就成了搜索的一部分，而非预先给定的输入。所得夏普比率衡量的并非风控本身的效果，而是风控对用于评分的同一年数据拟合得有多好。正因如此，声明的网格固定在 `config/setup.yaml` 中，使搜索范围成为案例预先明确的设定，笔记本无法在运行中将其扩大。

# %%
position_controls = get_position_risk_controls("crypto_perps_funding")
portfolio_controls = get_portfolio_risk_controls("crypto_perps_funding")
if not position_controls:
    raise RuntimeError("crypto_perps_funding declares no backtest.sweep.risk_controls.position")
# 显示文字：`{len(position_controls)}` 项头寸级风控，`{len(portfolio_controls)}` 项组合级风控
print(
    f"{len(position_controls)} position-level controls, "
    f"{len(portfolio_controls)} portfolio-level controls"
)
pl.DataFrame(
    [
        {
            "control": control["name"],
            "type": control["type"],
            "reads": "price against entry"
            if control["type"] == "stop_loss"
            else "price against running best"
            if control["type"] == "trailing_stop"
            else "bars held",
            "setting": control.get("threshold", control.get("bars")),
        }
        for control in position_controls
    ]
)

# %% [markdown]
# <a id="3-running-the-grid"></a>
#
# ## 3. 运行风控网格
#
# 对每个标签，从已注册的规格中读回所选配置自身的策略，再针对每项风控各运行一次，仅添加 `risk` 字段，其余设置不变。价格数据包含与配置分配阶段相同的预热期，因此基于统计矩的权重分配器会根据与先前相同的历史数据计算权重。
#
# 风控规则嵌套在 `position_rules` 下，这是引擎读取的键。如果直接按 `setup.yaml` 中声明的扁平映射传入，引擎不会加载任何规则，运行的将是未加保护的组合，而且不会报错：映射仍会写入 `strategy.risk`，因此规格会得到不同的哈希值，并以该风控的名称注册为一项独立结果。


# %%
def as_risk_spec(control: dict) -> dict:
    # 中文说明
    # 以引擎能读取的结构表示已声明的风控规则。
    """The declared control in the shape the engine reads it."""
    setting = (
        {"bars": control["bars"]}
        if control["type"] == "time_exit"
        else {"threshold": control["threshold"]}
    )
    return {
        "name": control["name"],
        "position_rules": [{"type": control["type"], **setting}],
    }


# %%
overlays = []
for label, chosen in chosen_pairs:
    strategy = chosen.spec()["strategy"]
    allocation = strategy.get("allocation")
    warmup = strategy_warmup_periods({"allocation": allocation} if allocation else {})
    prices = load_backtest_prices_for(
        "crypto_perps_funding", label, split="validation", warmup_periods=warmup
    )
    predictions = study.predictions.table(include_preview=not CANONICAL_RUN).filter(
        pl.col("prediction_hash") == chosen.spec()["backtest_config"]["metadata"]["prediction_hash"]
    )
    if predictions.height != 1:
        raise RuntimeError(f"{label}: the selected prediction set is not uniquely resolvable")
    for control in position_controls:
        execution = run_backtests(
            study,
            predictions=predictions,
            signal=strategy["signal"],
            allocation=allocation,
            risk=as_risk_spec(control),
            prices=prices,
            chapter="ch19",
            population_name=(
                (
                    risk_population := (
                        f"crypto-risk-{label}-{control['name']}-{POPULATION_SUFFIX}"
                        if TOP_N_COMBOS == 1
                        else f"crypto-risk-{label}-{chosen.hash[:12]}-{control['name']}"
                        f"-{POPULATION_SUFFIX}"
                    )
                )
                if CANONICAL_RUN
                else None
            ),
            # 目前这些结果集都没有替换声明，但这里仍执行解析，以便将来添加声明后，无论在新克隆的仓库中还是在当前注册表上，这一调用都能正确工作。
            supersedes=population_supersedes(
                study, name=risk_population, declared=SUPERSEDES.get(risk_population)
            )
            if CANONICAL_RUN
            else None,
        )
        overlays.extend(result.hash for result in execution.results)
        # 显示文字：`{label}` / `{control['name']}`：已注册 `{len(execution.results)}` 次回测
        #   本次执行：`{execution.disclosure()}`
        print(
            f"{label} / {control['name']}: {len(execution.results)} backtests registered\n"
            f"  this execution: {execution.disclosure()}"
        )

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 回测结果
#
# 从注册表读回结果，并从每项已注册的规格中提取风控规则。`traded_folds` 的计算方法与 [`14_portfolio_management`](14_portfolio_management.ipynb) 相同，依据的是已注册的收益序列，而非风控名称。否则，一项将全部头寸平仓后便再也不入场的风控，看起来也会是可供比较、且夏普比率更高的结果。


# %%
def fold_windows(prediction_hash: str) -> pl.DataFrame:
    # 中文说明
    # 每个验证折的首个和末个决策日期，按日期排序。
    """First and last decision date of each validation fold, in date order."""
    return (
        Result.open(study, prediction_hash, include_preview=not CANONICAL_RUN)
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
    # 一项已注册结果在哪些验证折中实际持有过头寸。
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
# 每个标签一项，涵盖该标签下的所有父配置。按声明的宽度，每个标签只有一个父配置，此时使用的就是该父配置自身的时间窗口。宽度更大时，同一标签下的两个父配置在同一折中可能有不同的决策日期，例如序列模型需要预热，而树模型不需要。因此，每折的窗口从所有入选父配置在该折最早的决策日期延伸至最晚的决策日期。下文的 `traded_folds` 检查一项结果在这段时间内是否曾经持仓。
windows_by_label = {
    label: pl.concat(
        [
            fold_windows(chosen.spec()["backtest_config"]["metadata"]["prediction_hash"])
            for chosen in results_for_label
        ]
    )
    .group_by("fold")
    .agg(fold_start=pl.col("fold_start").min(), fold_end=pl.col("fold_end").max())
    .sort("fold_start")
    for label, results_for_label in chosen_by_label.items()
}
# 合并前序集合的成员和本次运行产生的叠加风控结果，均以哈希值标识。如果改为按 `stage IN (signal, allocation, risk_overlay)` 读取注册表，就会把三个阶段中所有已停用的历代结果重新纳入网格。已被替换的结果没有候选资格，否则下文冻结的最终集合就会包含并非由任何当前有效的比较产生的结果。
in_play = list(set(chosen_hashes) | set(allocation_pool_hashes) | set(overlays))
results = study.backtests.table(include_preview=not CANONICAL_RUN).filter(
    pl.col("backtest_hash").is_in(in_play)
)
# 如果一条 risk_overlay 记录的规格不含头寸规则，说明实际运行时并未应用其注册名称所指的风控。引擎读取 `strategy.risk.position_rules`，缺少这个键时不会加载任何规则，但风控名称仍会写入 `strategy.risk`，使结果获得不同的哈希值。因此，这样的记录以叠加风控的名义报告了未加保护的组合表现。本笔记本所替换的那一代注册了五十六条这样的记录。
overlay_without_rule = results.filter(
    (pl.col("stage") == "risk_overlay")
    & pl.col("spec_json").str.json_path_match("$.strategy.risk.position_rules[0].type").is_null()
)
if overlay_without_rule.height:
    # 显示文字：排除 `{overlay_without_rule.height}` 条未注册头寸规则的 risk_overlay 记录：它们衡量的是未加保护的组合表现
    print(
        f"excluding {overlay_without_rule.height} risk_overlay rows that registered no position "
        "rule: they measure the unprotected book"
    )
    results = results.filter(
        ~pl.col("backtest_hash").is_in(overlay_without_rule.get_column("backtest_hash").implode())
    )
if results.filter(~pl.col("complete")).height:
    raise RuntimeError("the backtest catalog contains incomplete members")
keyed = results.with_columns(
    pl.col("spec_json").str.json_path_match("$.strategy.risk.name").alias("control"),
    pl.col("spec_json")
    .str.json_path_match("$.strategy.risk.position_rules[0].type")
    .alias("control_type"),
    pl.Series(
        "traded_folds",
        [
            "+".join(
                str(fold)
                for fold in traded_folds(row["backtest_hash"], windows_by_label[row["label"]])
            )
            for row in results.iter_rows(named=True)
        ],
    ),
)

# %% [markdown]
# 每个标签与风控的组合各占一行。`sharpe_change` 和 `drawdown_change` 都以该标签未叠加风控的结果为基准。这是本阶段唯一支持的比较：叠加风控的记录与基准记录只有 `risk` 字段不同。
#
# 最后这个条件必须强制检验，不能想当然。如果仅按标签将叠加风控与基准连接，两者只要标签相同就会配对。而注册表保留着历次运行的每一代结果，因此，即使计算时用的是已被替换的基准，报告时也会把差值当作相对于当前基准的变化，数值看起来却很正常。下面使用去掉风控后的完整规格作为连接键，这恰好体现了配对差值的含义。`chapter` 和 `preset_path` 也一并去掉：前者会变化，因为叠加风控是在后续章节中运行的；后者指向运行机器上的一个目录。两者都不属于策略本身。


# %%
def baseline_key(spec_json: str) -> str:
    # 中文说明
    # 叠加风控结果与其对照结果共有的规格。
    """The specification an overlay shares with the result it is measured against."""
    spec = json.loads(spec_json)
    spec.pop("chapter", None)
    metadata = spec.get("backtest_config", {}).get("metadata", {})
    metadata.pop("chapter", None)
    metadata.pop("preset_path", None)
    spec.get("strategy", {}).pop("risk", None)
    return json.dumps(spec, sort_keys=True)


# %% tags=["results"]
keyed = keyed.with_columns(
    pl.col("spec_json").map_elements(baseline_key, return_dtype=pl.String).alias("baseline_key")
)
no_overlay = keyed.filter(pl.col("backtest_hash").is_in(chosen_hashes)).select(
    "baseline_key",
    pl.col("sharpe").alias("baseline_sharpe"),
    pl.col("max_drawdown").alias("baseline_drawdown"),
    pl.col("num_trades").alias("baseline_trades"),
    pl.col("traded_folds").alias("baseline_traded_folds"),
    pl.col("backtest_hash").alias("baseline_backtest_hash"),
)
if no_overlay.get_column("baseline_key").n_unique() != no_overlay.height:
    raise RuntimeError("two selected baselines share one specification")
overlay = (
    keyed.filter(pl.col("stage") == "risk_overlay")
    .join(no_overlay, on="baseline_key", how="inner")
    .with_columns(
        (pl.col("sharpe") - pl.col("baseline_sharpe")).alias("sharpe_change"),
        (pl.col("max_drawdown") - pl.col("baseline_drawdown")).alias("drawdown_change"),
        (pl.col("num_trades") - pl.col("baseline_trades")).alias("extra_trades"),
    )
)
# 每项叠加风控都参与比较，每对结果只在双方都计算了收益的交易时段内比较。
#
# 原先的做法只保留 `traded_folds` 与基准相同的叠加风控。确保可比性的出发点是对的，但检验条件错了。配对差值应基于同一样本计算，原来的筛选条件却要求叠加风控的风险敞口与基准相同；只要风控发挥作用，这就是两件不同的事。这里的十四项风控包括止损、跟踪止损和定时退出：风控一旦触发就会平仓，该折剩余时间内便不再持有已平掉的头寸。因此，筛选条件恰好排除了本阶段要评估的风控，而且约束最强的最先被排除。在已发布的那次运行中，这一条件没有排除任何结果，56 项中有 56 项可比较，因此仅凭输出根本发现不了这个问题。
#
# 两个夏普比率都由 `rank_returns_on_common_support` 在两条已注册收益序列的共同交易时段上计算。风控使组合消除敞口的时段数以 `sessions_flattened` 列在结果旁，不再作为剔除记录的理由。该数量直接根据收益计算，统计的是基准收益非零而叠加风控后的收益恰好为零的时段，不能用行数之差代替：回测会对覆盖的每个交易时段估值，空仓时段的收益记为零，不会缺行，因此提前平仓的叠加风控仍保留基准的全部日期。若统计缺失行数，每项风控都会得到零，却会被当作敞口的度量。
PERIODS_PER_YEAR = int(periods_per_year_from_setup("crypto_perps_funding"))


def paired_on_common_support(overlay_hash: str, baseline_hash: str) -> dict[str, float]:
    # 中文说明
    # 计算双方在共同估值时段内各自的夏普比率，以及风控使组合消除敞口的时段数。
    #
    # 两个计数回答不同的问题。``shared_sessions`` 是用于计算两个夏普比率的共同交易时段数。``sessions_flattened`` 衡量敞口的变化，统计基准收益非零而叠加风控后的收益恰好为零的时段，这是风控触发后对组合产生的影响。
    #
    # 第二个计数不能通过从某个总数中减去第一个计数得到。回测对覆盖的每个交易时段估值，空仓时段的收益记为零，不会被省略。因此，提前平仓的叠加风控与基准保留相同的行，两者的样本范围始终相同。若把缺失一行当作触发了一次风控，这里的每项风控都会得到零，却会被当作测得的敞口。
    """Each side's Sharpe on the sessions both priced, and what the control took off the book.

    Two counts, and they answer different questions. ``shared_sessions`` is the support the two
    Sharpes are computed on. ``sessions_flattened`` is exposure: the sessions where the baseline
    booked a return and the overlay booked exactly zero, which is what a control that fires does
    to the book.

    The second is not the first subtracted from anything. A backtest prices every session it was
    run over, and a flat session is priced as a return of zero rather than left out, so an
    overlay that exits early keeps the same rows as its baseline and the supports stay equal.
    Reading a missing row as a fired control would report zero for every control here and say it
    had measured exposure.
    """
    frames = {
        result_hash: pl.read_parquet(
            STORAGE_ROOT / "run_log" / "backtest" / result_hash / "daily_returns.parquet"
        )
        for result_hash in (overlay_hash, baseline_hash)
    }
    ranked = rank_returns_on_common_support(frames, periods_per_year=PERIODS_PER_YEAR)
    by_hash = {row["backtest_hash"]: row for row in ranked.iter_rows(named=True)}
    shared = int(ranked.get_column("n_periods")[0])

    def _returns(frame: pl.DataFrame) -> pl.DataFrame:
        column = next(name for name in frame.columns if name != "timestamp")
        return frame.select("timestamp", pl.col(column).alias("value"))

    paired = _returns(frames[overlay_hash]).join(
        _returns(frames[baseline_hash]), on="timestamp", how="inner", suffix="_baseline"
    )
    flattened = paired.filter((pl.col("value") == 0.0) & (pl.col("value_baseline") != 0.0)).height
    return {
        "backtest_hash": overlay_hash,
        "paired_sharpe": float(by_hash[overlay_hash]["sharpe"]),
        "paired_baseline_sharpe": float(by_hash[baseline_hash]["sharpe"]),
        "shared_sessions": shared,
        "sessions_flattened": int(flattened),
    }


comparable = overlay.join(
    pl.DataFrame(
        [
            paired_on_common_support(row["backtest_hash"], row["baseline_backtest_hash"])
            for row in overlay.iter_rows(named=True)
        ]
    ),
    on="backtest_hash",
    how="inner",
).with_columns((pl.col("paired_sharpe") - pl.col("paired_baseline_sharpe")).alias("sharpe_change"))
if comparable.height != overlay.height:
    raise RuntimeError("an overlay lost its pair on the common-support join")
flattening = comparable.filter(pl.col("sessions_flattened") > 0)
# 显示文字：共 `{comparable.height}` 项叠加风控结果，每项均与其基准在双方共同估值的交易时段内比较；其中 `{flattening.height}` 项使组合在基准有敞口的至少一个时段内空仓
print(
    f"{comparable.height} overlay results, each compared to its baseline on the sessions both "
    f"priced; {flattening.height} took the book flat on at least one session their baseline "
    "was exposed on"
)
if comparable.filter(pl.col("control_type").is_null()).height:
    raise RuntimeError(
        "an overlay result registered no control type: the rule never reached the engine"
    )
inert = comparable.filter(
    (pl.col("sharpe_change") == 0.0)
    & (pl.col("drawdown_change") == 0.0)
    & (pl.col("extra_trades") == 0.0)
)
if inert.height == comparable.height:
    raise RuntimeError(
        "every control left the book identical in Sharpe, drawdown and trade count. The tightest "
        "declared stop is 3% and the shortest time exit is 10 bars, against a baseline that draws "
        "down tens of percent, so a control that binds on nothing is not a result about risk "
        "management - it is a control the engine never installed."
    )
# 显示文字：有 `{inert.height}` 项风控未对组合产生影响，共 `{comparable.height}` 项
print(f"{inert.height} of {comparable.height} controls left the book untouched")
comparable.select(
    "label",
    "control",
    "control_type",
    "sharpe",
    "sharpe_change",
    "max_drawdown",
    "drawdown_change",
    "extra_trades",
    "shared_sessions",
    "sessions_flattened",
).sort("label", "sharpe_change", descending=[False, True])

# %% [markdown]
# 两个坐标轴展示叠加风控需要权衡的两项指标。有帮助的风控位于右上方：回撤减小，夏普比率不降低。解读时应看整个点群相对原点的位置，而非其中的某个点。用一年的验证数据比较十四项风控，无论是否有任何一项有效，总会有一项表现最好。

# %%
fig = go.Figure()
palette = {
    "stop_loss": COLORS["blue"],
    "trailing_stop": COLORS["amber"],
    "time_exit": COLORS["copper"],
}
for control_type in sorted(set(comparable.get_column("control_type"))):
    panel = comparable.filter(pl.col("control_type") == control_type)
    fig.add_trace(
        go.Scatter(
            x=panel.get_column("drawdown_change").to_list(),
            y=panel.get_column("sharpe_change").to_list(),
            mode="markers",
            name=control_type,
            text=panel.get_column("control").to_list(),
            marker={"size": 9, "color": palette.get(control_type, COLORS["slate"]), "opacity": 0.7},
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：最大回撤变化
# 显示文字：验证期年化夏普比率变化
fig.update_layout(
    title={
        "text": "What each overlay changed, against its own no-overlay result"
        "<br><sup>One point per label and control; the origin is no overlay</sup>",
        "x": 0.02,
        "xanchor": "left",
    },
    xaxis_title="Change in maximum drawdown",
    yaxis_title="Change in annualized validation Sharpe",
    height=520,
    width=1000,
)
# 显示文字：散点图以最大回撤变化为横轴，以验证期年化夏普比率变化为纵轴。每个点代表一个标签与一项已声明风控的组合，颜色表示风控类型，穿过原点的虚线标示未叠加风控的基准。散点分布在水平线两侧，说明从夏普比率看，这些风控与未叠加风控的基准没有明显区分。
show_plotly_with_alt(
    fig,
    "Scatter plot of the change in annualized validation Sharpe against the change in maximum "
    "drawdown, one point per label and declared risk control coloured by control type, with "
    "dashed lines through the origin marking the no-overlay result. Points spread on both sides of the horizontal line, "
    "so the controls do not separate from no overlay on Sharpe.",
)

# %% [markdown]
# <a id="5-the-set-the-final-choice-is-made-from"></a>
#
# ## 5. 供最终选择的候选集
#
# 每个标签有一个候选集，涵盖全部三个阶段的结果：等权基准、配置分配结果和叠加风控结果。[`19_strategy_analysis`](19_strategy_analysis.ipynb) 从中选择一个配置。叠加风控的配置并不会仅凭加了风控就获得入选资格；如果某个标签下没有任何风控带来改善，就选择该标签原有的配置。
#
# 这里沿用上一阶段的准入规则，理由也一样：如果一个结果没有在每个验证折中都发生交易，其衡量区间就与每折都交易的结果不同，两者不能放在一起排名。这里该规则能发现的问题与配置分配阶段不同：止损条件如果严格到提前平掉全部头寸，组合就会在余下的时间里空仓。若无这条规则，仅按实际交易时段算出的夏普比率也会参与最终评选。
#
# `SUPERSEDES` 指明本次运行要替换每个集合的哪一代，冻结操作不允许隐式替换。`19_strategy_analysis` 按名称解析这四个集合，因此，如果同一名称有两代同时有效，它就无法确定某项结果出自哪次比较。替换声明默认为空，因为首次运行没有需要替换的集合，而成员未变时会直接返回已有集合，无须查阅声明。只有在重新运行且接纳了不同成员时才传入替换声明；届时的错误消息会给出应提供的前代哈希值。

# %%
for label in labels:
    label_rows = keyed.filter(pl.col("label") == label)
    full = "+".join(str(fold) for fold in windows_by_label[label].get_column("fold").to_list())
    admitted = label_rows.filter(pl.col("traded_folds") == full)
    excluded = label_rows.height - admitted.height
    set_name = f"crypto-final-validation-{label}"
    if CANONICAL_RUN:
        members = study.backtests.freeze(
            results.filter(
                pl.col("backtest_hash").is_in(admitted.get_column("backtest_hash").implode())
            ),
            name=set_name,
            # 既可按标签查找，也可按完整集合名称查找；后者正是操作被拒绝时打印的名称。
            # 直接粘贴提示给出的名称是很自然的做法，但以前这样查不到。
            # 替换关系须经解析后再传入：读者新克隆的仓库中没有可替换的前代，而 `create` 会拒绝创建一个声称要替换已有版本的初始版本。
            supersedes=candidate_set_supersedes(
                study, name=set_name, declared=SUPERSEDES.get(set_name) or SUPERSEDES.get(label)
            ),
        )
        # 显示文字：`{members.name}`：`{len(members.members)}` 个成员在验证折 `{full}` 中均有交易；`{excluded}` 个成员因交易覆盖的折数较少而被排除
        print(
            f"{members.name}: {len(members.members)} members traded folds {full}; "
            f"{excluded} excluded for trading fewer"
        )
    else:
        # 显示文字：`{set_name}`（预览）：`{admitted.height}` 个成员在验证折 `{full}` 中均有交易；`{excluded}` 个成员因交易覆盖的折数较少而被排除，集合未冻结
        print(
            f"{set_name} (preview): {admitted.height} members traded folds {full}; "
            f"{excluded} excluded for trading fewer, not frozen"
        )

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 值得注意的问题
#
# **叠加风控是第二次搜索，因此筛选流程会在此之前收窄范围。** 对一个配置测试十四项风控，就是对同一年的验证数据评估十四次。如果本阶段对配置分配阶段最初的十个配置都进行测试，网格中的最高夏普比率就会是一百四十次取值中的最大值。无论是否有任何风控真正有效，这个最大值与真实值之间的距离都会随取值次数增加而扩大。
#
# **对结算资金费的工具执行止损，要付出两种代价。** 平仓是一笔交易，要按声明的费率和滑点设置承担佣金与滑点成本。平仓后，该头寸也不再结算资金费；对永续合约而言，这项现金流占策略所谋求收益的很大一部分。即使风控改善了价格变动带来的盈亏，如果同时放弃了持仓所得的资金费，整体表现也未必有所改善。
#
# **回撤和夏普比率并不总是同步改善。** 风控可以缩小最严重的峰谷跌幅，却仍可能降低夏普比率，因为避开下跌的同时也错过了反弹。上图将两项指标分别放在两个坐标轴上，没有合并成一个数值，因为哪项更重要取决于投资任务的要求，而非数据本身。
#
# **校准过的阈值就是拟合出来的参数。** 如果用同一组价格先确定止损位，再给叠加风控评分，止损位就成了搜索的一部分。预先声明网格，是为了在配置中固定搜索范围，而不在笔记本运行期间选择范围。如果在这里拟合阈值，本阶段首先失去的就是这一特性。
#
# **已知局限。** 每项风控都统一应用于全部十九种合约，因此这些结果无法说明按各合约自身波动率调整止损距离是否会更好。这会引入另一个参数，拟合它就会遇到上一段所述的问题。本案例没有在任何地方声明组合级风控，因此基于市场状态的整类风控在此均未得到检验。此外，所有数值都是在验证折上按声明的成本标准测得的。
#
# **下一步**：[`16_costs`](16_costs.ipynb) 测算本阶段选出的优胜配置的成本，随后 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 从本笔记本冻结的集合中选择一个配置，并报告其表现。
