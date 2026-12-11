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
# <a id="aggregate-synthesis"></a>
#
# # 案例汇总分析
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本通过 `BacktestExplorer` 查询全部 9 个案例的注册库，
# 并构建跨数据集比较用的 DataFrame，供第 20 章其余笔记本使用。
#
# **数据来源**：各案例的 `registry.db`（无需 JSON 文件）。
#
# **学习目标**：
# - 查询各案例的回测注册库，获取信号、配置、成本和风险指标
# - 构建跨数据集比较表
# - 导出汇总 DataFrame，供下游笔记本（02–06）使用
#
# **对应书中章节**：第 20 章第 20.1 节（九个案例的初步结果）
#
# **先决条件**：各案例必须已完成第 16–19 章的回测。

# %%
# 中文说明
# 第 20 章案例汇总分析——查询注册库，比较全部 9 个案例。
"""Ch20 Aggregate Synthesis — query registries and compare all 9 case studies."""

import json
import sqlite3
from functools import cache
from pathlib import Path

import polars as pl
import yaml
from IPython.display import Markdown, display

from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.benchmark import load_benchmark_returns
from case_studies.utils.strategy_analysis import (
    allocation_method_of,
    compute_cost_bps,
    rank_one,
    training_run_fitted_for_the_holdout,
)
from utils.paths import REPO_ROOT, get_case_study_dir, get_chapter_dir

# %% tags=["parameters"]
MAX_SYMBOLS = 0
# 非空时，只遍历指定子集中的案例。
# 单案例流水线驱动程序使用此设置，在该案例的留出集结果就绪后，
# 为其填充 `backtest_paired_metrics`，无需重新运行
# 全部 9 个案例的汇总流程。
CASE_STUDIES: list[str] = []
# 仅用于测试：隔离的测试注册库中没有 nasdaq 在常规流程之外选出的、成本可行的配置，
# 因此无法确定其主线配置。生产环境保留 False
# （缺少所选配置时明确报错）。测试框架将其设为 True，这样，此类案例的成本和风险
# 会标记为不适用，而不会引发异常。
ALLOW_MISSING_SPINE = False
# 完整模式会覆盖九个案例的汇总文件，所有下游笔记本和本章图表都要读取这些文件。
# 只有九个注册库全部存在且含有回测记录时，才允许启动完整模式，
# 以免将部分汇总结果当作完整结果发布。测试框架
# 将此项设为 False，因为隔离的测试注册库并非生产数据库。子集运行
# （`CASE_STUDIES` 非空）走单案例驱动流程，不属于完整模式。
REQUIRE_ALL_REGISTRIES = True

# %%
OUTPUT_DIR = get_chapter_dir(20) / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

ALL_CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    # 外汇案例排名第 1 的配置是以 fwd_ret_21d 为标签的 linear/ridge_a100.0（验证集夏普比率 +0.048，
    # 留出集 +0.194），这是在 2026-06-01 修复深度学习回看窗口问题后确定的。
    # 先前选中 deep_learning/tcn（验证集 +0.108 / 留出集 -1.59），
    # 是验证折存在缺口造成的假象（lookback=60 的预热期占用了每个
    # 验证折的开头）。清除那些预测集后，已重新确定无此问题的配置谱系。
    # 参见 backtest_audit.md 和 project_registry_hash_collisions。
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]
if CASE_STUDIES:
    ALL_CASE_STUDIES = [cs for cs in ALL_CASE_STUDIES if cs in set(CASE_STUDIES)]

DISPLAY_NAMES = {
    "etfs": "ETFs",
    "crypto_perps_funding": "Crypto",
    "nasdaq100_microstructure": "NASDAQ-100",
    "sp500_equity_option_analytics": "S&P 500 Eq+Opt",
    "us_firm_characteristics": "US Firms",
    "fx_pairs": "FX Pairs",
    "cme_futures": "CME Futures",
    "sp500_options": "S&P 500 Options",
    "us_equities_panel": "US Equities",
}

# %%
ASSET_CLASS_MAP = {
    "etfs": "equity_etf",
    "crypto_perps_funding": "crypto",
    "nasdaq100_microstructure": "equity_micro",
    "sp500_equity_option_analytics": "equity_options",
    "us_firm_characteristics": "equity_firm",
    "fx_pairs": "fx",
    "cme_futures": "futures",
    "sp500_options": "options",
    "us_equities_panel": "equity_panel",
}

FREQ_MAP = {
    "etfs": "daily",
    "crypto_perps_funding": "8h",
    "nasdaq100_microstructure": "15min",
    "sp500_equity_option_analytics": "daily",
    "us_firm_characteristics": "monthly",
    "fx_pairs": "daily",
    "cme_futures": "daily",
    "sp500_options": "daily",
    "us_equities_panel": "daily",
}

# %% [markdown]
# <a id="load-registries"></a>
#
# ## 加载注册库
#
# 为每个有注册库的案例创建一个 `BacktestExplorer`。

# %%
explorers: dict[str, BacktestExplorer] = {}
configs: dict[str, dict] = {}
unreadable_registries: list[str] = []
empty_registries: list[str] = []

for cs in ALL_CASE_STUDIES:
    try:
        explorers[cs] = BacktestExplorer(cs)
        setup_path = get_case_study_dir(cs) / "config" / "setup.yaml"
        if setup_path.exists():
            configs[cs] = yaml.safe_load(setup_path.read_text())
        else:
            configs[cs] = {}
        summary = explorers[cs].summary()
        total = sum(summary.values())
        if total == 0:
            empty_registries.append(cs)
            # 显示文字：[空] `{cs}`：registry.db 存在，但没有回测记录
            print(f"  [EMPTY] {cs}: registry.db present, zero backtest runs")
        else:
            # 显示文字：[正常] `{cs}`：`{total}` 次回测（`{summary}`）
            print(f"  [OK] {cs}: {total} backtests ({summary})")
    except FileNotFoundError:
        unreadable_registries.append(cs)
        # 显示文字：[缺失] `{cs}`：未找到 registry.db
        print(f"  [MISSING] {cs}: no registry.db")

# 显示文字：已加载：`{len(explorers)}`/`{len(ALL_CASE_STUDIES)}` 个案例
print(f"\nLoaded: {len(explorers)}/{len(ALL_CASE_STUDIES)} case studies")

# %% [markdown]
# <a id="the-full-mode-precondition"></a>
#
# ### 完整模式的先决条件
#
# 本笔记本会覆盖九个案例的汇总文件，笔记本 02 至 08 和本章图表都要读取这些文件。
# 即使只找到九个注册库中的一部分，输出看起来也与完整结果无异。
# 2026-08-28 就发生过这种情况：一次汇总任务从仅有三个注册库的工作树启动，
# 将结果标记为生产结果，并在描述九个案例的正文下
# 发布了一个留出集夏普比率。推送前的检查发现了这个问题，
# 笔记本本身却没有发现。
#
# 因此，只有上面列出的每个案例都有可读的注册库，且其中含有回测记录，完整模式才会继续运行。
# 子集运行时，`CASE_STUDIES` 非空，驱动程序在某个案例的留出集结果就绪后
# 重新填充该案例的配对指标。这不属于完整模式，
# 因此不受此项检查约束。


# %%
def refuse_partial_full_mode(
    *,
    expected: list[str],
    subset: list[str],
    unreadable: list[str],
    empty: list[str],
    enforce: bool = True,
) -> None:
    # 中文说明
    # 如果完整模式无法访问它声称要汇总的全部注册库，就引发异常。
    #
    # 子集运行时，``subset`` 非空，程序走单案例驱动流程，不属于
    # 完整模式，因此总能通过此项检查。``enforce`` 允许预填了数据的测试注册库跳过检查，
    # 仅在 ``tests/overrides.yaml`` 中设为 False。
    """Raise unless a full-mode run can see every registry it claims to aggregate.

    A subset run - ``subset`` non-empty - is the per-case-study driver path and is not
    full mode, so it is never refused. ``enforce`` is the seeded-test-registry escape and
    is False in exactly one place, ``tests/overrides.yaml``.
    """
    if not enforce or subset or not (unreadable or empty):
        return
    raise RuntimeError(
        f"Full-mode synthesis needs all {len(expected)} registries present and holding "
        "backtests, and this checkout does not have them. Refusing before anything is "
        "written, because the artifacts this notebook overwrites are read as a complete "
        "set covering every case study.\n"
        f"  no registry.db:      {unreadable or 'none'}\n"
        f"  zero backtest runs:  {empty or 'none'}\n"
        "Run this once every case study has registered its backtests and the fleet has "
        "stopped writing to them. Passing CASE_STUDIES is not a way round this: a subset "
        "run repopulates one case study's paired metrics in its own registry and writes "
        "none of the chapter-wide artifacts."
    )


refuse_partial_full_mode(
    expected=ALL_CASE_STUDIES,
    subset=CASE_STUDIES,
    unreadable=unreadable_registries,
    empty=empty_registries,
    enforce=REQUIRE_ALL_REGISTRIES,
)

# %% [markdown]
# <a id="top-cluster-diagnostics"></a>
#
# ## 领先配置群诊断
#
# 我们不预先为每个案例认定一个配置，而是考察验证集上排名靠前的
# *一组配置*。如果信号确有预测规律，分布的高值端就会聚集许多配置：
# 它们的夏普比率与第一名相差不超过一个按折估算的标准误，
# 选择规则略有变动也不易改变选择结果。
# 如果领先配置稀疏，即第一名与第十名相差很大，
# 则表明最高值更像是偶然抽到的尾部观测值，
# 而非稳定的最优值。
#
# 对每个案例，我们报告排名第一的夏普比率、排名第十的夏普比率（若有十个配置）、
# 两者的差值、第一名在各折的平均夏普比率，以及该配置
# 夏普比率为正的折数。这些测量结果是后续分析的依据。
#
# <a id="the-selection-rule"></a>
#
# ### 选择规则
#
# **回测的完整策略规格由信号方法、资产配置方法和风险叠加规则
# 共同确定。** 明确这三项，才能固定包括信号在内的每个阶段，
# 使验证集结果与留出集结果具有可比性。
#
# 每个案例都从这三个流水线阶段的验证回测中，选出夏普比率最高的配置。
# 留出集上部署的配置沿用同一规格，并在留出集数据上重新训练。
# 如果重新训练后无法按该规格得到可用的回测结果，例如预测退化、
# 波动率窗口与可用历史数据不匹配、样本被交易标的筛选条件排除，
# 或因其他原因生成失败，就按验证集夏普比率从高到低依次尝试后续配置，
# 直到找到有可用留出集回测的配置。
# 执行这一查找过程的辅助函数将结果提供给留出集查询和谱系解析器，
# 两者据此将每一对验证集与留出集结果固定在同一规格上。

# %% [markdown]
# <a id="two-restrictions-and-why-the-selection-needs-both"></a>
#
# ### 两项限制，以及选择配置为何需要两者
#
# **标签限制**使配置群诊断与第 20 章的留出集重训练按同一目标排名。
# sp500_options 既使用按期权交易方式核算成本的持有至到期标签，
# 也使用四个固定期限的跨式策略标签训练模型。后四个标签通过向量化流程定价，
# 按通用的基点费率计入成本。第 20 章以持有至到期标签作为
# 期权策略的参照，因此将配置群诊断限制在同一标签上，
# 就能让 §20.1 的领先配置群数据与 §20.5 和 §20.6 的讨论保持一致。
#
# 这两个节号都是正确的，特意在此说明，是因为它们看起来像是错的。
# 本章曾有十一处引用指向确实存在、却没有所述内容的章节。现在搜索第 20 章笔记本中的 §20.5，
# 也会找到这一处，看起来像是同样的问题。
# 但此处的引用确有依据：§20.5 的表 20.6 有一行是 sp500_options 的资产配置方法，
# 具体选中哪一行取决于此处固定的标签。§20.6 给出的期权成本模型采用
# 持有至到期的核算方式，有别于其他四个标签使用的基点成本扫描。
# 这两处引用的内容都取决于这项限制。请勿更改引用目标。
#
# **交易执行方式限制**源于 sp500_options 采用 O'Donovan-Yu (2025) 的
# 三级成本缓解方案进行评估。三个层级依次为简单往返交易、全标的范围持有至到期，
# 以及仅在买卖价差最低的五分位流动性子集中持有至到期。
# 注册的策略属于第三级，第二级是 §18.8 讨论的已降级变体。
# 前两级采用相同的交易标的筛选条件，所以如果只按这一列筛选，
# `ORDER BY sharpe DESC LIMIT 1` 就会在两者之中选取恰好在当前数据上得分较高的那一个。
# 只有同时固定交易标的筛选条件*和*退出规则，才能唯一确定所选记录，
# 并保证它符合持有至到期的要求。此处未列出的案例完全跳过这项筛选。

# %%
# 各层级的固定条件直接导入，无需在此重新定义。以前，本文件逐字复制了两个谓词
# 及包含它们的字典，`paired_metrics.populate_paired_metrics` 中还有另一份副本。
# 两处都写入 `backtest_paired_metrics`，所以如果只修正一处条件，
# 一方就可能用按不同规则选出的谱系覆盖另一方的记录。
# 这种偏差正是由重复定义造成的。每个谓词旁的对应键
# （`universe_filter`、`exit_at_max_days`、`label`）供无法接收 Polars 表达式的 SQL 查询流程和 `progression(...)` 调用使用。
from case_studies.utils.paired_metrics import RUNG_PINS as _CLUSTER_RUNG_RESTRICTIONS  # noqa: E402
from case_studies.utils.strategy_analysis import (  # noqa: E402
    LABEL_RESTRICTIONS as _CLUSTER_LABEL_RESTRICTIONS,
)
from case_studies.utils.strategy_analysis import (  # noqa: E402
    NoSelectableCandidates,
    resolve_solvent_carrier,
    selectable_validation_candidates,
)


@cache
def _canonical_carrier(cs: str) -> dict | None:
    # 中文说明
    # 从负责选择配置的解析器获取本案例报告的配置。
    #
    # 本笔记本过去在四处手动计算同一个跨阶段第一名：合并
    # `explorer.best` 在信号、资产配置和 risk_overlay 阶段的结果，排除基准模型族，
    # 应用 `LABEL_RESTRICTIONS` 和 `RUNG_PINS`，然后取夏普比率最高者。其中三处
    # 只需要第一名，现在从这里读取。第四处 `_val_rank1_carrier` 要遍历
    # 全部候选项，因此从 `selectable_validation_candidates` 获取前一步生成的同一排名。
    # 这种手工排名与各案例报告的排名不同。只要候选项中有保形配置，`resolve_canonical_rank1_lineage` 就会
    # 仅按所有候选项共有的时间戳重新排名，因为保形资产配置方法在校准完成前不交易，
    # 并将这段时间的收益记为零。解析器还会应用
    # `UNIVERSE_RESTRICTIONS` 和 `CARRIER_PINS`。2026-09-18 对九个正式注册库的核查显示，
    # 两种排名在两个案例中选出了不同配置：
    # `fx_pairs`（`linear/ridge_a1000000.0` 的夏普比率为 0.4121，
    # 对照配置 `deep_learning/lstm_h64` 按共同时间戳计算的夏普比率为 0.3091）和
    # `nasdaq100_microstructure`（`deep_learning/nlinear` 在 fwd_ret_15m 上为 2.3001，
    # `gbm/default_multiclass` 在 fwd_dir_15m 上为 2.4159）。`spine_prediction_hash` 是
    # `05_portfolio_allocation` 和图 20.7 比较资产配置方法时固定的预测标识，
    # 因此在 `fx_pairs` 中，本章曾基于该案例并未报告的配置
    # 比较资产配置方法。
    #
    # 解析器找不到可选配置时返回 None。手工排名原先用空数据框表示这一状态。
    # 如果选中的策略已资不抵债或校准有误，仍会引发异常：
    # 此时需要修复参数扫描，不能跳过整个案例。
    """The configuration this case study reports, from the resolver that decides it.

    This notebook built the same cross-stage rank-1 by hand in four places - concatenating
    `explorer.best` over signal, allocation and risk_overlay, dropping benchmark families,
    applying `LABEL_RESTRICTIONS` and `RUNG_PINS`, and taking the highest Sharpe. Three of
    them wanted the winner and read it from here; the fourth, `_val_rank1_carrier`, walks the
    whole field and takes it from `selectable_validation_candidates`, which is the same
    ranking one step earlier. That is not the ranking the case studies report. `resolve_canonical_rank1_lineage` re-ranks the field
    on exact common timestamp support whenever a conformal candidate is in it, because a
    conformal allocator abstains until it is calibrated and books zeros over the abstention,
    and it applies `UNIVERSE_RESTRICTIONS` and `CARRIER_PINS` besides. Measured 2026-09-18
    against the nine canonical registries, the two rankings named different configurations on
    two case studies: `fx_pairs` (`linear/ridge_a1000000.0` at Sharpe 0.4121
    against `deep_learning/lstm_h64` at comparison Sharpe 0.3091) and
    `nasdaq100_microstructure` (`deep_learning/nlinear` on fwd_ret_15m at 2.3001 against
    `gbm/default_multiclass` on fwd_dir_15m at 2.4159). `spine_prediction_hash` is what
    `05_portfolio_allocation` and Figure 20.7 pin their allocator comparison to, so on
    `fx_pairs` the chapter compared allocators on a configuration the case study does not
    report.

    Returns None where the resolver finds nothing selectable, which is the state the
    hand-built rankings reported as an empty frame. An insolvent or mis-calibrated carrier
    still raises: it is a sweep to fix, not a case study to skip.
    """
    try:
        return resolve_solvent_carrier(cs)
    except NoSelectableCandidates:
        return None


def _retired(cs: str) -> frozenset[str]:
    # 中文说明
    # 从 `populate_paired_metrics` 使用的同一辅助函数获取后续批次已停用的预测标识。
    # 两处都写入 `backtest_paired_metrics`，所以如果此处的判断不同，第 20 章的
    # 一次运行就可能用已停用的谱系覆盖修正后的配对记录。
    """Identities a later generation retired, from the same helper `populate_paired_metrics`
    uses. Both write `backtest_paired_metrics`, so a disagreement here would let a Chapter 20
    run overwrite the corrected pairs with a retired lineage."""
    from case_studies.utils.paired_metrics import _retired_prediction_hashes

    return _retired_prediction_hashes(cs)


@cache
def _live_predictions(cs: str) -> list[str] | None:
    # 中文说明
    # 返回本案例当前发布的预测标识；如果没有声明任何集合，则返回 None。
    #
    # 筛选依据是当前集合的成员资格，并非已停用标识的补集。从未被任何集合列出的预测
    # 也不会被任何集合停用，因此对“所有未停用的预测”排名会纳入案例从未发布的
    # 实验结果。只对当前有效的成员排名就能排除这些结果。
    #
    # 筛选在查询内部执行，因为 `best()` 会先执行 SQL 的
    # `LIMIT top_n`。若在取得结果后才筛选，被剔除的行已经占用了名额，可能让截断位置之后的
    # 有效候选项无法入选。
    """What this case study currently publishes, or None when it declares no populations.

    Membership, not the complement of retirement. A prediction no population ever listed has
    not been retired by anyone, so ranking over "everything not retired" admits experimental
    results the case study never published; ranking over the members in force does not.

    Applied inside the query rather than to its result, because `best()` applies its SQL
    `LIMIT top_n` first - a row filtered afterwards has already consumed a slot and can hide a
    live candidate below the cut.
    """
    from case_studies.research.population import published_members_at

    published = published_members_at(get_case_study_dir(cs), member_kind="prediction")
    if published is None:
        return None
    if not published:
        # `best()` 按此参数的真值判断是否筛选，因此空列表会被视为“无筛选条件”，
        # 导致所有结果都参与排名。如果案例声明了集合却没有发布任何预测，
        # 就没有可报告的结果，此时应拒绝执行排名。
        raise RuntimeError(f"{cs} declares populations but publishes no prediction identities")
    return sorted(published)


def _best_live(explorer: "BacktestExplorer", cs: str, stage: str, top_n: int) -> pl.DataFrame:
    # 中文说明
    # 将 `explorer.best` 的查询范围限定为案例当前仍在发布的预测。
    """`explorer.best` narrowed to what the case study still publishes."""
    return explorer.best(stage=stage, top_n=top_n, prediction_hashes=_live_predictions(cs))


def _best_pinned(explorer: "BacktestExplorer", cs: str, stage: str, top_n: int) -> pl.DataFrame:
    # 中文说明
    # 对指定阶段调用 `explorer.best`，取出足够多的行，确保在随后应用谓词筛选时，
    # 仍能保留指定层级的候选项。
    #
    # `best()` 先执行 SQL 的 `LIMIT top_n`，然后在 Python 中
    # 从 `spec_json` 提取 `universe_filter`。在 nasdaq 案例中，固定选用的成本可行配置
    # 排名低于全标的范围内样本内表现最好的配置，所以 `top_n` 太小就会在
    # `_apply_rung_restriction` 运行前将其截掉。对有层级限制的案例，取出所有行。
    """`explorer.best` for a stage, fetching enough rows that a rung-restricted
    cohort survives the post-hoc predicate filter.

    `best()` extracts `universe_filter` from `spec_json` in Python, after the
    SQL `LIMIT top_n`. For nasdaq the pinned cost-feasible carrier sits below
    the full-universe in-sample maxima, so a small `top_n` truncates it before
    `_apply_rung_restriction` runs. Pull all rows for restricted case studies."""
    live = _live_predictions(cs)
    if cs in _CLUSTER_RUNG_RESTRICTIONS:
        return explorer.best(stage=stage, top_n=1_000_000, prediction_hashes=live)
    return explorer.best(stage=stage, top_n=top_n, prediction_hashes=live)


def _apply_rung_restriction(df: pl.DataFrame, cs: str) -> pl.DataFrame:
    # 中文说明
    # 如果案例指定了层级，就筛选 `df`，只保留该层级。
    #
    # 没有适用的限制时，原样返回输入。此辅助函数要求
    # `BacktestExplorer.best()` 始终输出
    # `universe_filter` 和 `exit_at_max_days` 两列。如果将来的表结构变更
    # 导致这些列缺失，Polars 的 `filter` 会引发
    # 找不到列的错误，以免第一名的选择在没有任何提示的情况下
    # 又变成取所有层级中的最大值。
    """Filter `df` to the case study's pinned rung, if one is configured.

    Returns the input untouched if no restriction applies. The helper
    relies on `BacktestExplorer.best()` always emitting both
    `universe_filter` and `exit_at_max_days` columns; if a future
    schema regression drops them, the polars `filter` will raise a
    column-not-found error rather than silently allowing the rank-1
    selection to drift back to the cross-rung max."""
    rung = _CLUSTER_RUNG_RESTRICTIONS.get(cs)
    if rung is None or df.is_empty():
        return df
    return df.filter(rung["predicate"])


# 这里既没有固定所选配置的条件，也没有实现这种固定的机制。
# 直到 2026-08-25，`_CARRIER_PIN_PREDICATES` 中还保存着 `"us_firm_characteristics": pl.col("config_name") ==
# "default_huber"`。它复制自 `case_studies.utils.strategy_analysis.CARRIER_PINS`，
# 并被改写为按配置名称筛选的谓词。原本应由同步机制完成的工作，
# 当时只靠一条“保持同步”的注释提醒。
#
# 一次重建后，这个条件就已失去同步。在当前注册库中，`default_huber` 是
# 进入资产配置阶段的十个配置中最弱的一个（48 次验证回测，最高
# 夏普比率 2.128，平均 2.075，十个中排第十），而按文档所述规则选出的是 `leaves_63_mse`
# （59 次回测，夏普比率 3.116）。因此，此处将一个案例限定在已晋级配置中表现最差的一个，
# 而该案例内部的每个笔记本报告的都是表现最好的配置。
#
# 这比同一天从 `CARRIER_PINS` 中移除的哈希固定条件更糟，因为哈希条件失效时会明确报错：
# 重新运行参数扫描后，所有哈希值都会改变，旧条件找不到匹配项，程序就会停止。
# 按配置名称筛选的谓词在重建后依然有效，会继续选错配置，却不给出任何提示。
#
# 映射表一直为空，使用它的 `_apply_carrier_pin` 已无法触发，相当于为一条没有任何地方使用的规则
# 保留了第二套实现。如果这里再次需要限定所选配置，
# 应使用 `carrier_pins.carrier_config_name(cs)`，它通过注册库将案例维护者指定的标识解析为对应配置。
# 当初保留副本正是为了省去这次查询，而这次查询本可以在匹配失败时明确报错，
# 避免筛出错误的配置。


def _progression_for(
    explorer: "BacktestExplorer",
    pred_hash: str,
    cs: str,
) -> pl.DataFrame:
    # 中文说明
    # 调用 `progression()`，并在案例指定了层级时传入相应的范围限制。
    """Call `progression()` with the case study's rung scope, if any."""
    rung = _CLUSTER_RUNG_RESTRICTIONS.get(cs)
    if rung is None:
        return explorer.progression(pred_hash)
    return explorer.progression(
        pred_hash,
        universe_filter=rung["universe_filter"],
        exit_at_max_days=rung["exit_at_max_days"],
    )


# 针对特定案例，列出绝不应报告注册库数值的阶段。
# 原因可能是策略本身使该阶段失去意义（持有至到期的
# 卖出跨式策略无需选择资产配置方法，也不按基点扫描成本），也可能是
# 旧注册库仍含有策略重新设计之前的
# 废弃记录。`build_backtest_rows` 和下方的 `synthesis_dict`
# 清理逻辑都使用这份清单，确保笔记本中的阶段淘汰漏斗和 JSON 输出文件
# 对同一案例的处理一致。
_STAGES_NOT_APPLICABLE: dict[str, set[str]] = {
    "sp500_options": {"costs", "risk"},
    "us_firm_characteristics": {"risk"},
    "nasdaq100_microstructure": {"allocation", "costs", "risk"},
}

# 为各案例写入 `synthesis_dict` 的 `not_applicable_reason` 字段提供原因说明。
# 以 (cs, stage) 为键，这样两个案例即使跳过同一阶段，
# 也能分别说明各自不同的结构性原因。
_STAGE_NA_REASONS: dict[tuple[str, str], str] = {
    ("sp500_options", "allocation"): ("HTM short-straddle has fixed 1/n_roll cohort weighting"),
    ("sp500_options", "costs"): ("option costs use §18.8 bid-ask accounting, not bps sweep"),
    ("sp500_options", "risk"): ("HTM expiration structure sets risk profile"),
    ("us_firm_characteristics", "risk"): (
        "vectorized-engine path; portfolio overlays purged 2026-05-17"
    ),
    ("nasdaq100_microstructure", "allocation"): (
        "carrier is a signal-stage slot strategy; the slot mechanism is the sizing rule"
    ),
    ("nasdaq100_microstructure", "costs"): (
        "timing-corrected broad carrier cost grid deferred to v3.1"
    ),
    ("nasdaq100_microstructure", "risk"): (
        "timing-corrected broad carrier risk grid deferred to v3.1"
    ),
}


def _stage_applicable(cs: str, stage: str) -> bool:
    # 中文说明
    # 如果 `cs` 将阶段 `stage` 声明为不适用，则返回 False。
    #
    # `stage` 必须是 ``_STAGES_NOT_APPLICABLE`` 本身使用的
    # 标准标签之一（`allocation`、`costs`、`risk`）。
    # 本笔记本中的调用方始终传入这些标准字面值。
    """Return False if `cs` has stage `stage` declared not applicable.

    `stage` must be one of the canonical labels used by
    ``_STAGES_NOT_APPLICABLE`` itself (`allocation`, `costs`, `risk`).
    Callers in this notebook always pass canonical literals."""
    return stage not in _STAGES_NOT_APPLICABLE.get(cs, set())


# %%
cluster_rows = []
for cs, explorer in explorers.items():
    top = _best_pinned(explorer, cs, "signal", 200)
    if top.is_empty() or top["sharpe"][0] is None:
        continue
    if "family" in top.columns:
        top = top.filter(pl.col("family") != "benchmark")
    label_restriction = _CLUSTER_LABEL_RESTRICTIONS.get(cs)
    if label_restriction and "label" in top.columns:
        top = top.filter(pl.col("label").is_in(list(label_restriction)))
    top = _apply_rung_restriction(top, cs)
    if top.is_empty() or top["sharpe"][0] is None:
        continue
    rank1 = top["sharpe"][0]
    rank10 = top["sharpe"][9] if top.height >= 10 else None
    spread = (rank1 - rank10) if rank10 is not None else None
    # 排名第 1 的回测在各验证折上的稳定性
    try:
        bt_hash = top["backtest_hash"][0]
        fold_df = explorer.fold_performance(bt_hash)
        if not fold_df.is_empty():
            mean_fold_sh = float(fold_df["sharpe"].mean())
            se_fold_sh = (
                float(fold_df["sharpe"].std(ddof=1) / (fold_df.height**0.5))
                if fold_df.height > 1
                else None
            )
            n_folds_pos = int(fold_df.filter(pl.col("sharpe") > 0).height)
            n_folds = fold_df.height
        else:
            mean_fold_sh, se_fold_sh, n_folds_pos, n_folds = None, None, 0, 0
    except Exception:
        mean_fold_sh, se_fold_sh, n_folds_pos, n_folds = None, None, 0, 0

    cluster_rows.append(
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "cs_id": cs,
            "rank1_sharpe": rank1,
            "rank10_sharpe": rank10,
            "rank1_rank10_spread": spread,
            "mean_per_fold_sharpe": mean_fold_sh,
            "fold_sharpe_se": se_fold_sh,
            "n_folds_pos": n_folds_pos,
            "n_folds": n_folds,
            "n_configs": int(top.height),
        }
    )

cluster_df = pl.DataFrame(cluster_rows)
if not cluster_df.is_empty():
    # 显示文字：=== 第 1 名及其领先配置群诊断（验证集）===
    print("\n=== Rank-1 Cluster Diagnostics (validation) ===")
    print(
        cluster_df.select(
            "case_study",
            "rank1_sharpe",
            "rank10_sharpe",
            "rank1_rank10_spread",
            "mean_per_fold_sharpe",
            "fold_sharpe_se",
            "n_folds_pos",
            "n_folds",
            "n_configs",
        )
    )

# %% [markdown]
# 可将表中各项按元组读取：（第 1 名夏普比率，第 10 名夏普比率，两者差值，按折估算的标准误，
# 夏普比率为正的折数）。如果第 1 名→第 10 名的差值相对标准误很小，
# 说明许多配置聚集在分布的高值端。如果夏普比率为正的折数接近总折数，
# 则说明表现随时间较为稳定。每个案例都可以直接从表中读出这两点，
# 无需把这些证据压缩成一个标签。

# %% [markdown]
# <a id="overview-table"></a>
#
# ## 案例概览表
#
# 九个案例在资产类别、再平衡频率、交易标的数量
# 和成本假设上各不相同。表中记录这四项特征，
# 以便结合实际测量条件解释后续结果，
# 避免把由这些条件造成的差异归因于模型。

# %%
overview_rows = []
for cs, explorer in explorers.items():
    setup = configs.get(cs, {})
    cost_bps = compute_cost_bps(setup)
    universe = setup.get("universe", {})
    # 期货标的范围按品种数衡量，而其他案例按资产数衡量，因此
    # cme_futures 声明的是 `n_products`，其他案例声明的是 `n_assets`。
    # 以前只读取后者，导致该案例的标的范围被误报为空。
    n_assets = (
        universe.get("n_assets")
        or universe.get("n_products")
        or len(universe.get("symbols", []))
        or 0
    )
    primary_label = setup.get("labels", {}).get("primary", "")

    families = explorer.compare_families(stage="signal")

    overview_rows.append(
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "cs_id": cs,
            "asset_class": ASSET_CLASS_MAP.get(cs, "unknown"),
            "frequency": FREQ_MAP.get(cs, "daily"),
            "universe": n_assets,
            "primary_label": primary_label,
            "cost_bps": cost_bps,
            "n_model_families": len(families) if not families.is_empty() else 0,
        }
    )

overview_df = pl.DataFrame(overview_rows)
overview_df.select("case_study", "asset_class", "frequency", "universe", "cost_bps")

# %% [markdown]
# 这些案例涵盖股票 ETF、加密货币永续合约、日内市场微观结构、股票与期权、
# 公司特征、外汇、期货、纯期权策略，以及覆盖面广的股票面板数据。
# 上表的 `cost_bps` 列记录各案例采用的交易成本假设，
# 以便结合测量时的成本条件解读后续结果。

# %% [markdown]
# <a id="model-ic-comparison"></a>
#
# ## 模型 IC 比较
#
# 从 `prediction_metrics` 查询各案例中每个模型族的平均 IC。
# 每个单元格只保留该案例主标签对应的配置，
# 显示该模型族所有此类配置的平均 IC。

# %%
ic_rows = []
for cs, explorer in explorers.items():
    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        continue

    # 按主标签筛选，使 IC 数值与书中正文一致
    primary_label = configs.get(cs, {}).get("labels", {}).get("primary", "")

    db = sqlite3.connect(str(db_path))
    # 仅针对主标签，取每个模型族的最高 IC
    # 排除 causal_dml：它估计的是处理效应，不是预测 IC。
    # 注意：best_ic 和 best_ic_daily 是在每个模型族内独立计算的最大值，可能
    # 来自*不同的*预测。这是有意为之：取的是“模型族内最高的日度 IC”，
    # 而非“按折评估时表现最好的模型的日度 IC”。
    query = """
        SELECT t.family, MAX(pm.ic_mean) AS best_ic,
               MAX(pm.ic_mean_daily) AS best_ic_daily,
               AVG(pm.ic_mean) AS mean_ic, COUNT(*) AS n_preds
        FROM training_runs t
        JOIN prediction_sets p ON t.training_hash = p.training_hash
        JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
        WHERE p.split != 'holdout'
          AND pm.ic_mean IS NOT NULL
          AND t.family != 'causal_dml'
    """
    params: tuple = ()
    if primary_label:
        query += "      AND t.label = ?\n"
        params = (primary_label,)
    query += "    GROUP BY t.family"

    rows = db.execute(query, params).fetchall()
    db.close()

    for family, best_ic, best_ic_daily, mean_ic, n_preds in rows:
        ic_rows.append(
            {
                "case_study": DISPLAY_NAMES.get(cs, cs),
                "family": family,
                "ic_mean": mean_ic,
                "ic_best": best_ic,
                "ic_best_daily": best_ic_daily,
                "n_predictions": n_preds,
            }
        )

ic_df = pl.DataFrame(ic_rows)

# %%
if not ic_df.is_empty():
    ic_pivot = ic_df.pivot(on="family", index="case_study", values="ic_mean").sort("case_study")
else:
    ic_pivot = pl.DataFrame()

# %% [markdown]
# <a id="mean-ic-by-model-family"></a>
#
# ### 各模型族的平均 IC

# %%
ic_pivot

# %% [markdown]
# 每个单元格给出该模型族在非留出集预测集上的 `ic_mean` 均值，
# 仅使用该案例在 `setup.yaml` 中声明的主标签，并排除 `causal_dml`，
# 因为其拟合目的并非预测。同一行使用相同标签，因此可以比较不同模型族。
# 不同行之间不能这样比较，因为各案例声明的主标签不同，
# 预测期限从未来十五分钟收益率到未来二十一天收益率不等，
# 定价的交易工具也不同。平均 IC 为负，表明在该案例中使用这一标签预测较难，
# 不能据此认定模型族本身有缺陷。本表列于 §20.3 的
# 表 20.4。§20.6 以一个期权案例说明，计入单一标的的执行成本后，
# 原始 IC 如何体现为夏普比率。

# %% [markdown]
# <a id="backtest-comparison"></a>
#
# ## 回测比较
#
# 跨数据集比较流水线的结果。每一行都在各个阶段**独立**选取夏普比率最高的结果，
# 因此，一列中排名第一的信号与下一列中排名第一的资产配置
# 可能来自不同的模型。


# %%
def build_backtest_rows():
    # 中文说明
    # 通过所有案例的回测查询器构建回测比较表的各行。
    """Build backtest comparison rows from all case study explorers."""
    bt_rows = []
    for cs, explorer in explorers.items():
        summary = explorer.summary()

        # 选取信号阶段的最佳结果时，排除基准模型族（equal_weight
        # 等），因为 §20.4 比较的是经过训练的模型，
        # 不包括被动基准。同时应用各案例的标签限制和交易标的筛选条件，
        # 使 sp500_options 在第 20 章排名第 1 的配置符合持有至到期（HTM）的设定，
        # 并限定在第 3 级的流动性子集内。这正是
        # `strategy_analysis.UNIVERSE_RESTRICTIONS` 保存的限制（{"sp500_options":
        # "liquid"}）。第 2 级的全标的范围仅用于 §18.8 的
        # 逐级比较，从不作为实际部署配置的依据。
        label_restriction = _CLUSTER_LABEL_RESTRICTIONS.get(cs)
        signal_candidates = _best_pinned(explorer, cs, "signal", 200)
        if not signal_candidates.is_empty() and "family" in signal_candidates.columns:
            signal_candidates = signal_candidates.filter(pl.col("family") != "benchmark")
        if (
            label_restriction
            and "label" in signal_candidates.columns
            and not signal_candidates.is_empty()
        ):
            signal_candidates = signal_candidates.filter(
                pl.col("label").is_in(list(label_restriction))
            )
        signal_candidates = _apply_rung_restriction(signal_candidates, cs)
        best_signal = signal_candidates.head(1)
        signal_sharpe = best_signal["sharpe"][0] if not best_signal.is_empty() else None
        best_source = best_signal["source"][0] if not best_signal.is_empty() else ""

        # 将成本和风险指标固定到主策略所用的预测。对于有层级限制的案例
        # （nasdaq 中成本可行的集成模型），主要成本和风险指标仅取自
        # 所选预测。全标的范围的参数扫描记录用于
        # 第 18 章和第 19 章演示交易成本如何抵消策略优势，不得并入
        # 跨案例比较。其他案例传入 None（不固定预测），继续
        # 在整个注册库范围内汇总。
        carrier_pred = (
            best_signal["prediction_hash"][0]
            if cs in _CLUSTER_RUNG_RESTRICTIONS and not best_signal.is_empty()
            else None
        )

        # 资产配置阶段的最佳结果（使用相同的筛选条件）。如果案例
        # 声明资产配置阶段不适用（例如 sp500_options 的持有至到期策略），
        # 注册库中的数值便来自已废弃的运行，因此报告 None，
        # 与下方 synthesis_dict 的清理逻辑保持一致。
        if _stage_applicable(cs, "allocation"):
            alloc_candidates = _best_live(explorer, cs, "allocation", 200)
            if not alloc_candidates.is_empty() and "family" in alloc_candidates.columns:
                alloc_candidates = alloc_candidates.filter(pl.col("family") != "benchmark")
            if (
                label_restriction
                and "label" in alloc_candidates.columns
                and not alloc_candidates.is_empty()
            ):
                alloc_candidates = alloc_candidates.filter(
                    pl.col("label").is_in(list(label_restriction))
                )
            alloc_candidates = _apply_rung_restriction(alloc_candidates, cs)
            best_alloc = alloc_candidates.head(1)
            alloc_sharpe = best_alloc["sharpe"][0] if not best_alloc.is_empty() else None
            # 从该行自身的策略规格中读取产生 `alloc_sharpe` 的资产配置方法，
            # 确保方法名称与数值对应同一个配置。参见
            # `strategy_analysis.allocation_method_of`。
            best_allocator = allocation_method_of(
                cs, best_alloc["backtest_hash"][0] if not best_alloc.is_empty() else None
            )
        else:
            alloc_sharpe = None
            best_allocator = ""

        # 成本敏感性（仅在该阶段适用时评估）
        survives_costs = None
        if _stage_applicable(cs, "costs"):
            cost_df = explorer.cost_sensitivity(prediction_hash=carrier_pred)
            if not cost_df.is_empty():
                zero_cost = cost_df.filter(pl.col("cost_bps") == 0)
                survives_costs = not zero_cost.is_empty() and zero_cost["sharpe"].max() > 0

        # 风险叠加（仅在该阶段适用时评估）
        best_overlay = ""
        managed_sharpe = None
        if _stage_applicable(cs, "risk"):
            risk_df = explorer.risk_impact(prediction_hash=carrier_pred)
            if not risk_df.is_empty():
                # 使用 rank_one，不采用单键排序。从未触发的风险叠加规则会得到与基准完全相同的
                # 夏普比率，因此这里经常出现并列第一。若只按一个键排序，
                # 下方报告哪条规则就会由数据框的行序决定。
                best_risk_row = rank_one(risk_df, by="sharpe", name="risk_name")
                best_overlay = best_risk_row["risk_name"][0]
                managed_sharpe = best_risk_row["sharpe"][0]

        # 主线中排名第 1 的 prediction_hash 对应案例报告的配置，直接取自
        # `_canonical_carrier`，无需在这里重新排名。图 20.7 和
        # `05_portfolio_allocation` 都读取此值，第 20 章正文的表 20.5-20.7
        # 则引用解析器的结果，因此两者必须一致。
        _carrier = _canonical_carrier(cs)
        spine_pred_hash = _carrier["val_prediction_hash"] if _carrier else None

        bt_rows.append(
            {
                "case_study": DISPLAY_NAMES.get(cs, cs),
                "case_study_id": cs,
                "spine_prediction_hash": spine_pred_hash,
                "n_signal": summary.get("signal", 0),
                "n_allocation": summary.get("allocation", 0),
                "n_cost": summary.get("cost_sensitivity", 0),
                "n_risk": summary.get("risk_overlay", 0),
                "best_source": best_source,
                "signal_sharpe": signal_sharpe,
                "best_allocator": best_allocator,
                "alloc_sharpe": alloc_sharpe,
                "survives_costs": survives_costs,
                "best_overlay": best_overlay,
                "managed_sharpe": managed_sharpe,
            }
        )
    return bt_rows


# %%
bt_rows = build_backtest_rows()

# %%
bt_df = pl.DataFrame(bt_rows)
# 显示文字：流水线比较：
print("\nPipeline Comparison:")
print(
    bt_df.select(
        "case_study",
        "signal_sharpe",
        "alloc_sharpe",
        "survives_costs",
        "managed_sharpe",
    )
)

# %% [markdown]
# 查看上表的基准列，可以知道进入流水线时有多少个案例的基准阶段夏普比率为正，
# 以及哪些案例未达到这一条件。每次重建注册库，计数都可能改变，
# 因此具体数字列在表中，不在此处写死。
#
# 下方的谱系表按回测的执行顺序，追踪每个所选预测在各阶段的表现：
# 先是基准，再是资产配置和风险叠加，最后对保留下来的配置按不同成本水平回测。
# 只有后一个阶段沿用前一个阶段的配置时，相邻两列间夏普比率的上升才能归因于该阶段。
# 上面的配对记录指出了哪些阶段转换满足这一条件。
# v3.0 的比较不含 NASDAQ-100，因为其修正时序后的大范围成本与风险网格测试
# 推迟到了 v3.1。

# %% [markdown]
# <a id="paired-bootstrap-comparison-vs-equal-weight-benchmark"></a>
#
# ## 用配对自助法与等权基准比较
#
# 对每个案例，采用与领先配置簇诊断相同的标签、标的池筛选和阶梯层级限制，将选定的基线阶段回测与其等权基准进行比较。
# 比较采用**针对策略日收益率的配对平稳分块自助法**。区块长度根据
# ``setup.yaml.labels.{label}.rebalance_step`` 确定（必要时回退到最优区块长度，但不低于标签的预测期限）。报告以下指标：
#
# - ``sharpe_diff`` 及其自助法置信区间
# - ``ret_diff``，即年化收益率之差，及其置信区间
# - 日收益率之差的 ``info_ratio``
# - ``prob_challenger_wins`` — 在自助重采样中，候选策略的夏普比率
#   超过基准的比例
# - ``p_value`` — 检验 ``sharpe_diff = 0`` 的双侧自助法 p 值
#
# 结果写入各案例的 ``backtest_paired_metrics``，并汇总到下方的跨数据集比较表中。
# 区间采用自助法调用中设置的常规置信水平。判断所选配置的主要结论有多大不确定性，应看夏普比率**相对于经历了相同市场条件的被动基线的差值**，而不能只看策略自身的夏普比率。


# %%
def _benchmark_returns_from_artifact(
    cs: str, label: str, period: str = "overall"
) -> tuple[str, pl.DataFrame, str] | None:
    # 中文说明
    # 从独立文件中确定 ``(cs, label)`` 对应的等权基准。
    #
    # 该基准是逐日盯市的等权参考序列，由
    # ``scripts/compute_vectorized_ew_benchmark.py`` 保存至
    # ``case_studies/{cs}/benchmark/{label}.parquet``。每个 (cs, label) 组合都对应唯一且明确的计算方法，无需像在登记库中按 ``family='benchmark'`` 查询时那样，辨别标的池、阶梯层级或调仓频率。
    #
    # ``period`` 选择 ``load_benchmark_returns`` 使用的时间窗口（``"overall"`` 或 ``"holdout"``）。
    # 在这两个时段内，分类标签均可回退到匹配的 ``fwd_ret_*`` 文件。
    #
    # 返回 ``(synthetic_hash, returns_df, resolved_label)``，其中
    # ``synthetic_hash`` 是确定性标识符，可安全用作 ``backtest_paired_metrics`` 中的主键列（该表未在 ``benchmark_hash`` 上设置外键）。``resolved_label`` 是实际加载的文件所对应的标签，通常等于 ``label``，若触发分类标签回退，则为匹配的 ``fwd_ret_*`` 标签。
    # 若文件缺失，返回 ``None``。
    """Resolve the side-artifact equal-weight benchmark for ``(cs, label)``.

    The benchmark is the daily-MTM EW reference series persisted by
    ``scripts/compute_vectorized_ew_benchmark.py`` at
    ``case_studies/{cs}/benchmark/{label}.parquet``. Single, well-defined
    methodology per (cs, label) — no universe/rung/cadence ambiguity that
    a registry-side ``family='benchmark'`` lookup would have to disambiguate.

    ``period`` selects the time window slice (``"overall"`` or ``"holdout"``)
    applied by ``load_benchmark_returns``. Classification-label fallback to
    the matching ``fwd_ret_*`` artifact applies in both periods.

    Returns ``(synthetic_hash, returns_df, resolved_label)`` where
    ``synthetic_hash`` is a deterministic identifier safe to use as the PK
    column in ``backtest_paired_metrics`` (which has no FK on
    ``benchmark_hash``) and ``resolved_label`` is the actual label whose
    artifact was loaded — equal to ``label`` unless the classification
    fallback fired, in which case it's the matching ``fwd_ret_*`` label.
    Returns ``None`` if the artifact is missing.
    """
    df = load_benchmark_returns(cs, label, period=period)
    bench_label = label
    if df.is_empty() or "ew_return" not in df.columns:
        # 回退规则：分类标签（``fwd_class_*``、``fwd_dir_*``、
        # ``fwd_tb_*``、``fwd_carry_*``）与对应的连续标签（``fwd_ret_*``）具有相同的预测窗口。
        # 无论预测哪个标签，同一窗口内等权基准的标的池都相同，因此可以将 ``fwd_class_1m`` 映射到 ``fwd_ret_1m``。
        fallback = None
        for prefix in ("fwd_class_", "fwd_dir_", "fwd_tb_", "fwd_carry_"):
            if label.startswith(prefix):
                fallback = "fwd_ret_" + label[len(prefix) :]
                break
        if fallback is None:
            return None
        df = load_benchmark_returns(cs, fallback, period=period)
        if df.is_empty() or "ew_return" not in df.columns:
            return None
        bench_label = fallback
    suffix = "" if period == "overall" else f":{period}"
    bench_hash = f"side_ew:{cs}:{bench_label}{suffix}"
    return (
        bench_hash,
        df.select(
            pl.col("timestamp").cast(pl.Date).alias("timestamp"),
            pl.col("ew_return").cast(pl.Float64).alias("ret"),
        ),
        bench_label,
    )


def _aligned_returns(cs: str, h: str) -> pl.DataFrame | None:
    # 中文说明
    # 加载回测的日收益率并统一格式，列为 ``[timestamp, ret]``。
    """Load and normalize a backtest's daily returns; columns ``[timestamp, ret]``."""
    parquet = get_case_study_dir(cs) / "run_log" / "backtest" / h / "daily_returns.parquet"
    if not parquet.exists():
        return None
    df = pl.read_parquet(parquet)
    ret_col = next(
        (c for c in ("daily_return", "ret", "return", "value") if c in df.columns),
        df.columns[-1],
    )
    ts_col = next(
        (c for c in ("timestamp", "date", "datetime") if c in df.columns),
        df.columns[0],
    )
    return df.select(
        pl.col(ts_col).cast(pl.Date).alias("timestamp"),
        pl.col(ret_col).cast(pl.Float64).alias("ret"),
    )


# %%
import numpy as np

from case_studies.utils.uncertainty import (
    SIGNAL_BASELINE_BY_CASE_STUDY,
    STAGE_SEQUENCE,
    compute_independent_diff_uncertainty,
    compute_paired_uncertainty,
    descends_from,
    joint_returns,
)


def _min_paired_n(ppy: int) -> int:
    # 中文说明
    # 按观测频率确定配对自助法获得稳定结果所需的最短序列长度。
    #
    # ~21 的下限是为日频数据设定的（约一个月的观测值）。
    # 月频案例（如 ``us_firm_characteristics``）按设计在留出集中只有 ~12 个观测值，而 ``compute_paired_uncertainty`` 在 n=12 时可以正常运行。
    # 按 ``ppy`` 调整下限，以免为日频设定的检查阻断月频或周频案例。
    """Minimum series length for paired-bootstrap stability, frequency-aware.

    The ~21 floor was written for daily cadences (about a month of obs).
    Monthly case studies (e.g. ``us_firm_characteristics``) have ~12 holdout
    observations by design, and ``compute_paired_uncertainty`` runs cleanly
    on n=12. Scale the floor with ``ppy`` so monthly/weekly CSs aren't
    blocked by a daily-tuned guard.
    """
    if ppy <= 12:  # 月频
        return 6
    if ppy <= 52:  # 周频
        return 12
    return 21  # 日频 / 8h / 日内


# 区分跳过的案例与真正的运行失败，以便在跨数据集汇总为空时，能判断程序是否在没有报错的情况下崩溃。
paired_rows: list[dict] = []
paired_skips: list[dict] = []

for cs, explorer in explorers.items():
    # 排名第一的配置取自案例报告，不在此处重新排名。
    # `_canonical_carrier` 说明了两种排序不同的原因。
    carrier = _canonical_carrier(cs)
    if carrier is None:
        paired_skips.append({"case_study": cs, "reason": "no_selectable_candidates"})
        continue
    leader_hash = carrier["val_backtest_hash"]
    leader_label = carrier["label"]
    if not leader_label:
        paired_skips.append({"case_study": cs, "reason": "no_label_on_leader"})
        continue
    bench_resolution = _benchmark_returns_from_artifact(cs, leader_label)
    if not bench_resolution:
        paired_skips.append(
            {"case_study": cs, "reason": f"no_benchmark_artifact_for_label:{leader_label}"}
        )
        continue
    benchmark_hash, base, resolved_bench_label = bench_resolution

    chal = _aligned_returns(cs, leader_hash)
    if chal is None:
        paired_skips.append({"case_study": cs, "reason": "no_challenger_returns_parquet"})
        continue

    ppy = {"daily": 252, "weekly": 52, "monthly": 12, "8h": 1095}.get(
        FREQ_MAP.get(cs, "daily"), 252
    )
    min_n = _min_paired_n(ppy)
    aligned = chal.join(base, on="timestamp", how="inner", suffix="_b")
    if aligned.height < min_n:
        paired_skips.append(
            {"case_study": cs, "reason": f"insufficient_overlap:n={aligned.height}"}
        )
        continue
    # 将策略与基准比较时，排名第一的策略开头连续零收益的区间是首个信号出现前的预热期，并不代表实际持仓，因此样本从双方都已开始交易时算起。
    c_arr, b_arr = joint_returns(aligned["ret"].to_numpy(), aligned["ret_b"].to_numpy())
    if c_arr.size < min_n:
        paired_skips.append(
            {"case_study": cs, "reason": f"insufficient_after_coerce:n={c_arr.size}"}
        )
        continue
    paired = compute_paired_uncertainty(
        c_arr,
        b_arr,
        periods_per_year=ppy,
        case_study=cs,
        label=leader_label,
        n_boot=2000,
        seed=42,
    )
    if not paired:
        paired_skips.append({"case_study": cs, "reason": "paired_uncertainty_empty"})
        continue

    # 独立文件中的基准由 (cs, label) 唯一确定，标的池和阶梯层级均无歧义，也不会回退到最近的记录。
    benchmark_kind = f"{SIGNAL_BASELINE_BY_CASE_STUDY.get(cs, 'equal_weight')}_side_artifact"
    paired_rows.append(
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "label": leader_label,
            "benchmark_label": resolved_bench_label,  # 触发分类标签回退时，可能与 leader_label 不同
            "sharpe_diff": paired.get("sharpe_diff"),
            "sharpe_diff_ci_lo": paired.get("sharpe_diff_ci95_lo"),
            "sharpe_diff_ci_hi": paired.get("sharpe_diff_ci95_hi"),
            "ret_diff": paired.get("ret_diff"),
            "info_ratio": paired.get("info_ratio"),
            "p_value": paired.get("p_value"),
            "prob_wins": paired.get("prob_challenger_wins"),
            "block": paired.get("bootstrap_block_length"),
            "n_boot": paired.get("bootstrap_n"),
        }
    )

paired_df = pl.DataFrame(paired_rows)
if not paired_df.is_empty():
    # 显示文字：=== 配对自助法：第 1 名与等权基准比较 ===
    print("\n=== Paired Bootstrap: rank-1 vs equal-weight ===")
    print(
        paired_df.select(
            "case_study",
            "label",
            "benchmark_label",
            "sharpe_diff",
            "sharpe_diff_ci_lo",
            "sharpe_diff_ci_hi",
            "info_ratio",
            "prob_wins",
            "p_value",
        )
    )
else:
    print("\n=== Paired Bootstrap: rank-1 vs equal-weight ===")
    # 显示文字：未生成配对自助法结果行，原因见下方的跳过记录表。
    print("No paired-bootstrap rows produced — see skip table below for reasons.")

if paired_skips:
    # 显示文字：已跳过的案例：
    print("\nSkipped case studies:")
    for s in paired_skips:
        print(f"  - {s['case_study']:<32}  {s['reason']}")

# 显式报告配对计数：现在可以直接从笔记本输出看出配对数为 0/N 或所有案例均已跳过，不必从“未生成配对自助法结果行”这条消息中推断。
# 显示文字：已配对=`{len(paired_rows)}`/`{len(explorers)}`, 已跳过=`{len(paired_skips)}`/`{len(explorers)}`
print(f"\npaired={len(paired_rows)}/{len(explorers)}, skipped={len(paired_skips)}/{len(explorers)}")

# %% [markdown]
# 每一行给出所选候选策略的年化夏普比率**减去**等权基准的年化夏普比率，置信区间通过对日收益率之差应用配对平稳分块自助法得到。信息比率衡量超额收益率与跟踪误差之比。``prob_wins`` 是候选策略胜过基准的自助重采样次数占比。``p_value`` 检验 ``H0: sharpe_diff = 0``。要有把握地声称“相较于被动基线，模型提供了额外的投资能力”，需要满足 (i) 置信区间不包含零，(ii) ``prob_wins`` 接近 1，以及 (iii) ``p_value`` 较小。置信区间跨越零并不意味着失败，而是表明观察到的夏普比率差距处于分块自助法的抽样误差范围内，报告时应如实说明。

# %% [markdown]
# <a id="paired-metrics--full-coverage-for-strategy-analysis-notebook"></a>
#
# ## 配对指标 — 涵盖策略分析笔记本所需的全部配对
#
# 上方代码已生成第一类配对，即在整个窗口内比较所选基线信号与等权基准。各案例的策略分析笔记本还需要各自生成另外五类配对，才能直接展示 §2（阶段转换瀑布图）、§6（留出集衰减 + 留出集与基准的比较）和 §7（考虑基准的诊断），无需在展示时重新运行自助法。
#
# 配对如下：
#
# 1. 所选信号（整个窗口）↔ 等权基准（整个窗口）— 已在上方生成
# 2. 所选信号（留出集）↔ 等权基准（留出集窗口）
# 3. 所选配置在留出集上的表现 ↔ 同一配置在验证集上的表现
#    （衡量同一谱系的衰减，由于两个窗口不相交，按较短序列的长度截断）
# 4-6. 对该预测实际经历的每次相邻阶段转换各生成一对，
#    按 ``STAGE_SEQUENCE`` 的顺序依次为：配置 ↔ 信号、风险叠加 ↔
#    配置、成本敏感性 ↔ 风险叠加。未运行某个阶段的案例生成的配对较少。如果后一阶段没有沿用前一阶段的配置，就不为这次转换生成配对，因为两者是独立选出的，其差异不能归因于阶段转换。
#
# 配对 #3 将两个序列都截断至 ``min(len(val), len(ho))``，以满足 ``compute_paired_uncertainty`` 对等长序列的要求。置信区间应理解为在每个窗口内独立进行自助重采样、计算夏普比率后再求差所得的区间。``benchmark_kind`` 的取值保留了截断信息（``val_rank1_self`` 始终附带这一截断说明）。所有配对均使用同一个配对平稳分块自助法辅助函数。


# %%
def _full_strategy_spec_from_backtest(db: sqlite3.Connection, bt_hash: str) -> dict | None:
    # 中文说明
    # 从 `bt_hash` 的 spec_json 中提取完整的策略规格字典（信号 + 配置 + 风险）。若记录缺失或信号没有 `method` 字段，返回 None。
    #
    # 一次回测的完整规格是（信号、配置、风险）这一元组。用完整规格锁定验证集→留出集配对，可以在相同条件下比较。若只锁定信号，MAX(sharpe) 可能选出一条留出集记录，其配置方法（如 conformal_weighted）或风险叠加规则与验证集第 1 名策略不同。
    """Pull the full strategy spec dict (signal + allocation + risk) from
    `bt_hash`'s spec_json. Returns None if the row is missing or signal has
    no `method` field.

    A backtest's full specification is the tuple (signal, allocation, risk). Pinning
    the val→holdout pair on this full spec keeps the comparison apples-to-
    apples; pinning on signal alone allows MAX(sharpe) to surface a holdout
    row with a different allocation (e.g. conformal_weighted) or risk overlay
    than the validation rank-1 carrier.
    """
    row = db.execute(
        "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?",
        (bt_hash,),
    ).fetchone()
    if not row:
        return None
    strat = json.loads(row[0]).get("strategy", {})
    sig = strat.get("signal", {})
    if not sig.get("method"):
        return None
    alloc = strat.get("allocation") or {}
    risk = strat.get("risk") or {}
    return {
        "signal": {
            "method": sig.get("method"),
            "top_k": sig.get("top_k"),
            "percentile": sig.get("percentile"),
        },
        "allocation": {
            "method": alloc.get("method"),
            "top_k": alloc.get("top_k"),
            "long_short": alloc.get("long_short"),
        },
        "risk": {
            "name": risk.get("name"),
        },
    }


def _val_rank1_carrier(cs: str) -> dict | None:
    # 中文说明
    # 返回 ``cs`` 在验证集排名第 1 的策略所对应的 ``{'spec', 'prediction_hash'}``。
    #
    # 返回策略规格时一并返回预测哈希，因为留出集解析器需要它：指定三个阶段并提供该哈希，可以同时锁定配置和检查点。缺少哈希时，如果一个案例为同一策略登记了多个检查点，解析器就无法消除歧义，会拒绝解析。这个值本来就可以确定，以前的遍历过程已经取得它，却又将它丢弃。若因此拒绝解析，就会仅仅因为缺少上一行已经取得的值，而从读者看到的留出集结果表中漏掉整个案例。
    #
    # ``cs`` 在验证集排名第 1 的*完整策略*规格，取自（信号、配置、risk_overlay）各阶段中验证集夏普比率最高且有匹配结果的回测。按验证集夏普比率降序遍历候选项，直到找到在完全相同的完整规格下有匹配留出集回测的候选项。
    #
    # 这里实现 §20.1 记载的选择规则：每个案例在留出集上部署的策略，取自管线三个阶段中验证集排名第 1 的配置，并在留出集数据上重新训练。如果按该完整规格重新训练后没有可用的留出集结果（预测退化、波动率窗口不匹配、样本未通过标的池筛选等），则按验证集夏普比率顺次尝试下一个候选项。第一个在相同（信号、配置、风险）元组下有已登记留出集回测的验证集候选项，确定了可直接比较的一对策略结果。
    #
    # 在该案例的标签和阶梯层级限制下，若验证集排名前 ~200 的候选项均无匹配的留出集结果，则返回 None。
    """Return ``{'spec', 'prediction_hash'}`` for ``cs``'s validation rank-1 carrier.

    The prediction hash is carried out alongside the spec because the holdout resolver
    needs it: naming all three stages pins the configuration AND the checkpoint, and without
    it a case study that registered several checkpoints against one strategy is ambiguous
    and the resolver refuses. It was determinable all along - this walk had it in hand and
    threw it away - so refusing there would have dropped a case study out of the
    reader-facing holdout table for want of a value one line above.

    The val rank-1 *full strategy* spec for ``cs`` — the
    highest-Sharpe validation backtest across (signal, allocation,
    risk_overlay) stages — walking candidates by val Sharpe descending until
    one with a matching holdout backtest at the SAME full spec is found.

    Implements the selection rule documented in §20.1: the deployed
    holdout for each case study is the val rank-1 across all three pipeline
    stages, retrained on holdout data; when retrain produces no usable
    holdout at that full spec (degenerate predictions, vol-window mismatch,
    universe filter rejection, etc.) the walk falls through to the next
    candidate by val Sharpe. The first val candidate with a registered
    holdout backtest at the same (signal, allocation, risk) tuple defines
    the apples-to-apples carrier pair.

    Returns None when no val candidate up to rank ~200 has a matching
    holdout under the case study's label / rung restrictions.
    """
    explorer = explorers.get(cs)
    if explorer is None:
        return None
    # 直接使用解析器参与排名的候选集及其排序，无需在此拼接 `explorer.best` 的结果后再筛选。遍历从 `_canonical_carrier` 指定的策略开始，按解析器的顺序依次尝试后续候选项。保留每一行，不按 prediction_hash 去重：如果第 1 名配置没有匹配的留出集重训结果，但同一预测下夏普比率较低的变体（采用不同的配置方法或风险叠加规则）有匹配结果，去重就会跳到另一个预测，错过这个可在相同条件下比较的同预测变体。
    try:
        candidates = selectable_validation_candidates(cs)
    except NoSelectableCandidates:
        # 候选集为空时，辅助函数会抛出异常，而不会返回空集合。调用此遍历过程的代码将 `None` 解释为“此案例没有留出集配对”，此前手工构建的排名用空数据框表示同一状态。候选集中没有合格项就属于这种情况，仍应继续汇总其余八个案例。
        return None
    label_restriction = _CLUSTER_LABEL_RESTRICTIONS.get(cs)

    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    rung = _CLUSTER_RUNG_RESTRICTIONS.get(cs)
    db = sqlite3.connect(str(db_path))
    try:
        for candidate in candidates[:200]:
            bt_hash = candidate["backtest_hash"]
            spec = _full_strategy_spec_from_backtest(db, bt_hash)
            if spec is None:
                continue
            # 下方查询要检查的是当前候选项是否有留出集结果，因此除了策略规格，还要匹配该候选项自身的配置和检查点。
            #
            # 以前只匹配策略规格时，只要同一策略的另一个检查点在相同规格下有留出集结果，遍历就会停在自身检查点没有留出集结果的候选项上。解析器收到该配置后找不到对应结果，而遍历已经停止。于是，即使后面的候选项有留出集结果，案例也会报告没有结果。在此继续遍历，解析器才确实无需再尝试后续候选项，而不只是被禁止这样做。
            carrier_row = db.execute(
                """
                SELECT t.family, t.config_name, t.label,
                       p.checkpoint_value, p.checkpoint_kind
                FROM prediction_sets p
                JOIN training_runs t ON t.training_hash = p.training_hash
                WHERE p.prediction_hash = ?
                """,
                (candidate["prediction_hash"],),
            ).fetchone()
            if carrier_row is None:
                continue
            spec_clauses, spec_params = _full_strategy_clauses(spec)
            ho_clauses = ["p.split = 'holdout'"] + spec_clauses
            if _retired(cs):
                ho_clauses.append("p.prediction_hash NOT IN (SELECT value FROM json_each(?))")
            ho_params: list[object] = list(spec_params)
            if _retired(cs):
                ho_params.append(json.dumps(sorted(_retired(cs))))
            if label_restriction:
                placeholders = ",".join("?" for _ in label_restriction)
                ho_clauses.append(f"t.label IN ({placeholders})")
                ho_params.extend(sorted(label_restriction))
            if rung is not None:
                ho_clauses.append(
                    "COALESCE(json_extract(b.spec_json, '$.strategy.signal.universe_filter'), 'full') = ?"
                )
                ho_params.append(rung["universe_filter"])
                if rung["exit_at_max_days"] is None:
                    ho_clauses.append(
                        "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') IS NULL"
                    )
                else:
                    ho_clauses.append(
                        "json_extract(b.spec_json, '$.strategy.signal.exit_at_max_days') = ?"
                    )
                    ho_params.append(rung["exit_at_max_days"])
            # 查询 `t.spec_json` 而非 `1`，并且不设 LIMIT：这里必须执行与解析器相同的资格检查，而这项检查无法用 SQL 表达。
            #
            # 在验证折上拟合的模型也可以发布留出集窗口内的预测，因此即使满足 `p.split = 'holdout'` 且夏普比率非空，也不足以认定该记录为留出集结果。解析器通过 `training_run_fitted_for_the_holdout` 排除这类记录。若查询接纳了它们，遍历就可能停在某个候选项上，而它唯一的留出集结果来自在验证折上拟合的模型。随后解析器找不到合格结果，案例就会报告没有留出集结果，即使后面的候选项有真正的留出集结果。
            probe_rows = db.execute(
                f"""
                SELECT t.spec_json FROM prediction_sets p
                JOIN training_runs t ON p.training_hash = t.training_hash
                JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                     AND b.stage IN ('signal','allocation','risk_overlay','holdout')
                JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
                WHERE {" AND ".join(ho_clauses)}
                  AND t.family = ?
                  AND t.config_name = ?
                  AND t.label = ?
                  AND p.checkpoint_value IS ?
                  AND p.checkpoint_kind IS ?
                  AND bm.sharpe IS NOT NULL
                """,
                ho_params + list(carrier_row),
            ).fetchall()
            row = any(training_run_fitted_for_the_holdout(probe[0]) for probe in probe_rows)
            if row:
                return {"spec": spec, "prediction_hash": candidate["prediction_hash"]}
    finally:
        db.close()
    return None


def _full_strategy_clauses(spec: dict | None) -> tuple[list[str], list[object]]:
    # 中文说明
    # 构建 SQL WHERE 子句及其参数，将回测记录限定为匹配完整策略规格（信号 + 配置 + 风险）的记录。规格为 None 时返回空列表（无限制）。
    #
    # 锁定完整规格后，在候选留出集回测中取 `MAX(sharpe)` 时，就不会选出与验证集所选策略采用不同配置方法（例如，验证集第 1 名用 score_weighted，却选出了 conformal_weighted）或不同风险叠加规则的记录。这样，验证集→留出集配对在整条管线的配置上都可直接比较，而不只是信号相同。
    """Build SQL WHERE clauses + params that pin a backtest row to the full
    strategy spec (signal + allocation + risk). Empty list returned when
    spec is None (no constraint).

    Pinning on the full spec ensures `MAX(sharpe)` over candidate holdout
    backtests cannot surface a different allocator (e.g. conformal_weighted
    when val rank-1 was score_weighted) or a different risk overlay than
    the validation carrier — the val→holdout pair stays apples-to-apples
    on the full pipeline configuration, not just the signal.
    """
    if not spec:
        return [], []
    clauses: list[str] = []
    params: list[object] = []

    sig = spec.get("signal") or {}
    method = sig.get("method")
    if method is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.method') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.method') = ?")
        params.append(method)
    top_k = sig.get("top_k")
    if top_k is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.top_k') IS NULL")
    else:
        clauses.append("CAST(json_extract(b.spec_json, '$.strategy.signal.top_k') AS INTEGER) = ?")
        params.append(int(top_k))
    pct = sig.get("percentile")
    if pct is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.signal.percentile') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.signal.percentile') AS REAL) = ?"
        )
        params.append(float(pct))

    alloc = spec.get("allocation") or {}
    am = alloc.get("method")
    if am is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.method') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.method') = ?")
        params.append(am)
    ak = alloc.get("top_k")
    if ak is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.top_k') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.allocation.top_k') AS INTEGER) = ?"
        )
        params.append(int(ak))
    als = alloc.get("long_short")
    if als is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.allocation.long_short') IS NULL")
    else:
        clauses.append(
            "CAST(json_extract(b.spec_json, '$.strategy.allocation.long_short') AS INTEGER) = ?"
        )
        params.append(int(bool(als)))

    risk = spec.get("risk") or {}
    risk_name = risk.get("name")
    if risk_name is None:
        clauses.append("json_extract(b.spec_json, '$.strategy.risk.name') IS NULL")
    else:
        clauses.append("json_extract(b.spec_json, '$.strategy.risk.name') = ?")
        params.append(risk_name)

    return clauses, params


def _holdout_lineage_for(
    cs: str,
    leader_label: str,
    strategy_spec: dict | None = None,
    *,
    prefer_prediction_hash: str | None = None,
) -> dict | None:
    # 中文说明
    # 从共享解析器返回该案例留出集对应的 ``{backtest_hash, prediction_hash, family, config_name, label}``。
    #
    # 此处曾单独实现同一查询，与 `populate_paired_metrics` 中的实现有三处偏差，且都偏向同一个方向。首先，它没有检查候选项对应的训练是否确实针对留出集重新拟合过，导致在验证折上拟合、仅在留出集窗口内评分的模型也能入选。其次，当多个候选项符合条件时，它采用 `ORDER BY b.backtest_hash LIMIT 1`，其选择依据与配置无关。最后，它优先匹配验证集的 `training_hash`，而正确的留出集重新拟合会登记独立的训练标识，涵盖留出集交叉验证区间，不会共用这一标识。因此，这项优先条件只可能匹配到由验证集拟合模型产生的留出集评分，恰好是应当排除的结果。
    #
    # 本笔记本和 `populate_paired_metrics` 都会写入 `backtest_paired_metrics`。同一规则存在两份实现，可能导致第 20 章的运行用另一条谱系的配对覆盖案例自身的配对。交由共享解析器处理，除了消除重复，还能避免这种覆盖。
    #
    # 策略规格用预测哈希标识，而不用训练哈希，因为预测哈希可以同时锁定检查点和配置：一个训练好的模型会为每个已声明的检查点登记一组预测，而这些预测集共用同一策略规格。
    #
    # ``leader_label`` 和以前一样未被使用。函数返回留出集自身的标签，以便调用方将它与相应基准配对。若限定为排名第一的策略所用的标签，回退到其他标签的留出集结果就会被悄然漏掉。
    """Return ``{backtest_hash, prediction_hash, family, config_name, label}`` for this
    case study's holdout, from the shared resolver.

    This used to be a second implementation of the query, and it drifted from the one in
    `populate_paired_metrics` in three ways that all pointed the same direction. It did not
    check that the training run behind a candidate was actually refitted for the holdout, so
    a model fitted on the validation folds and scored over the holdout window was eligible.
    It took `ORDER BY b.backtest_hash LIMIT 1` where several candidates survived, which
    decides on nothing the configuration determines. And it preferred the validation
    `training_hash`, which a correct holdout refit does not share - the refit registers its
    own identity covering the holdout CV interval - so the preference could only ever match a
    holdout scored from the validation-fitted model, which is the thing to exclude.

    Both this notebook and `populate_paired_metrics` write `backtest_paired_metrics`. Two
    copies of the rule let a Chapter 20 run overwrite the case study's pairs with a different
    lineage, which is the reason the delegation matters beyond the duplication.

    The specification is named by its PREDICTION hash rather than its training hash, because
    pins the checkpoint as well as the configuration: one trained model registers one
    prediction set per declared checkpoint and they share a strategy spec.

    ``leader_label`` is unused, as it was before: the holdout's own label is returned so
    callers can pair it against matching benchmarks, and restricting on the leader's label
    would silently miss a holdout that fell through to another one.
    """
    from case_studies.utils.paired_metrics import _holdout_lineage_for as _shared_lineage_for

    retired = _retired(cs)
    return _shared_lineage_for(
        cs,
        leader_label,
        strategy_spec,
        label_restriction=_CLUSTER_LABEL_RESTRICTIONS.get(cs),
        rung=_CLUSTER_RUNG_RESTRICTIONS.get(cs),
        prefer_prediction_hash=prefer_prediction_hash,
        retired_hashes=retired or None,
    )


def _val_backtest_for_lineage(cs: str, family: str, config_name: str, label: str) -> str | None:
    # 中文说明
    # 对给定的 (family, config_name, label) 谱系，返回其验证集信号阶段夏普比率最高的回测所对应的 backtest_hash。若不存在则返回 None。
    #
    # 构建 ``val_rank1_self`` 配对时使用此函数。这样，即使留出集重训采用的是回退候选项（排名 2+），而非验证集第 1 名，比较仍在同一谱系*内部*进行。
    """Return the highest-Sharpe validation signal-stage backtest_hash for
    the given (family, config_name, label) lineage, or None if absent.

    Used by ``val_rank1_self`` pair construction so the comparison stays
    *within* a lineage when the holdout retrain came from a fallback
    candidate (ranks 2+) rather than the validation rank-1.
    """
    case_dir = get_case_study_dir(cs)
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return None
    db = sqlite3.connect(str(db_path))
    try:
        row = db.execute(
            """
            SELECT b.backtest_hash
            FROM prediction_sets p
            JOIN training_runs t ON p.training_hash = t.training_hash
            JOIN backtest_runs b ON p.prediction_hash = b.prediction_hash
                                 AND b.stage = 'signal'
            JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
            WHERE p.split = 'validation'
              AND t.family = ?
              AND t.config_name = ?
              AND t.label = ?
              {scope}
            ORDER BY bm.sharpe DESC NULLS LAST
            LIMIT 1
            """.format(
                scope=(
                    " AND p.prediction_hash NOT IN (SELECT value FROM json_each(?))"
                    if _retired(cs)
                    else ""
                )
            ),
            (family, config_name, label)
            + ((json.dumps(sorted(_retired(cs))),) if _retired(cs) else ()),
        ).fetchone()
    finally:
        db.close()
    return row[0] if row else None


# %%
def _populate_pair(
    cs,
    challenger_hash,
    benchmark_hash,
    benchmark_kind,
    challenger_returns,
    benchmark_returns,
    ppy,
    label,
    *,
    disjoint_windows: bool = False,
    challenger_overlays_baseline: bool = False,
    benchmark_label: str | None = None,
):
    # 中文说明
    # 计算一行配对指标，不修改案例登记库。
    #
    # 当 ``disjoint_windows=True``（验证集→留出集衰减）时，两个窗口没有共同的时间戳，无法构造配对差值序列。因此，对双方分别在各自的完整窗口内进行自助重采样，再用抽样结果构建差值分布。
    # 出于同一原因，``info_ratio`` 列的值为 NaN。该区间涵盖的范围及其局限见 :func:`case_studies.utils.uncertainty.compute_independent_diff_uncertainty`。
    #
    # 其他情况下，按时间戳对两个序列做内连接，再对对齐后的差值序列应用配对平稳自助法。
    #
    # ``challenger_overlays_baseline`` 指明候选策略开头连续零收益的含义，这只有调用方知道。策略与基准比较时，这段时间是候选策略发出首个信号前的预热期，样本从双方都已开始交易时算起。比较风险叠加策略与其基础策略时，这段时间反映了叠加规则主动选择的持仓状态，本身就是要衡量的效果，因此样本从任意一方首次交易时算起。本笔记本构建的每一对都属于第一种情况，调用时会显式指定，而不依赖默认值，见 :func:`case_studies.utils.uncertainty.joint_returns`。
    """Compute one paired-metric row without mutating a case-study registry.

    With ``disjoint_windows=True`` (val→holdout decay), each side is bootstrapped
    over its full window and the difference distribution is built from those draws,
    because two windows sharing no timestamps leave no difference series to pair on.
    ``info_ratio`` columns will be NaN for the same reason. See
    :func:`case_studies.utils.uncertainty.compute_independent_diff_uncertainty` for
    what that interval does and does not cover.

    Otherwise, the streams are inner-joined on timestamp and a paired stationary
    bootstrap runs on the aligned diff series.

    ``challenger_overlays_baseline`` says what a leading flat run on the challenger
    means, and only the caller knows. Against a benchmark it is warmup before the
    challenger's first signal and the sample starts where both are trading; for a risk
    overlay against its own carrier it is a position the overlay chose to hold and is
    the effect being measured, so the sample starts where either has traded. Every pair
    this notebook builds is the first kind, and it says so rather than relying on a
    default: see :func:`case_studies.utils.uncertainty.joint_returns`.
    """
    min_n = _min_paired_n(ppy)
    if disjoint_windows:
        c_arr = challenger_returns.sort("timestamp")["ret"].to_numpy()
        b_arr = benchmark_returns.sort("timestamp")["ret"].to_numpy()
        finite_c = np.isfinite(c_arr)
        finite_b = np.isfinite(b_arr)
        c_arr, b_arr = c_arr[finite_c], b_arr[finite_b]
        if c_arr.size < min_n or b_arr.size < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_disjoint:n_c={c_arr.size},n_b={b_arr.size}",
            }
        n_overlap = min(c_arr.size, b_arr.size)
        paired = compute_independent_diff_uncertainty(
            c_arr,
            b_arr,
            periods_per_year=ppy,
            case_study=cs,
            label=label,
            n_boot=2000,
            seed=42,
        )
    else:
        aligned = challenger_returns.join(
            benchmark_returns, on="timestamp", how="inner", suffix="_b"
        )
        if aligned.height < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_overlap:n={aligned.height}",
            }
        c_arr = aligned["ret"].to_numpy()
        b_arr = aligned["ret_b"].to_numpy()
        # 在此计算裁剪后的长度，实际裁剪只在 `compute_paired_uncertainty` 内执行一次，该函数会裁剪传入的序列。若传入已经裁剪过的配对，风险叠加规则就会悄然失效：第二次裁剪会采用函数自身的默认值，导致风险叠加配对被裁成与基准配对相同的形状，且不会报错。`paired_metrics._populate_pair` 也采用相同的处理方式，因为两者都写入此表。
        n_overlap = joint_returns(
            c_arr, b_arr, challenger_overlays_baseline=challenger_overlays_baseline
        )[0].size
        if n_overlap < min_n:
            return {
                "cs": cs,
                "kind": benchmark_kind,
                "label": label,
                "benchmark_label": benchmark_label if benchmark_label is not None else label,
                "skip": f"insufficient_after_coerce:n={n_overlap}",
            }
        paired = compute_paired_uncertainty(
            c_arr,
            b_arr,
            periods_per_year=ppy,
            case_study=cs,
            label=label,
            n_boot=2000,
            seed=42,
            challenger_overlays_baseline=challenger_overlays_baseline,
        )

    if not paired:
        return {
            "cs": cs,
            "kind": benchmark_kind,
            "label": label,
            "benchmark_label": benchmark_label if benchmark_label is not None else label,
            "skip": "uncertainty_empty",
        }
    # 对于窗口不相交的分支，paired 包含 n_c/n_b（数据转换后两侧各自的长度）。使用 min(n_c, n_b)，使 n_overlap 反映自助法实际使用的样本量，而非填充函数在转换前得到的最小长度。对于配对分支，paired 不包含 n_c/n_b，n_overlap 已经是经过 `joint_returns` 处理后的长度。
    n_actual = n_overlap
    n_c = paired.get("n_c")
    n_b = paired.get("n_b")
    if n_c is not None and n_b is not None:
        n_actual = int(min(float(n_c), float(n_b)))
    return {
        "cs": cs,
        "kind": benchmark_kind,
        "label": label,
        "benchmark_label": benchmark_label if benchmark_label is not None else label,
        "n_overlap": n_actual,
        "sharpe_diff": paired.get("sharpe_diff"),
        "sharpe_diff_ci_lo": paired.get("sharpe_diff_ci95_lo"),
        "sharpe_diff_ci_hi": paired.get("sharpe_diff_ci95_hi"),
        "info_ratio": paired.get("info_ratio"),
        "p_value": paired.get("p_value"),
    }


# %%
extra_paired_rows: list[dict] = []
_PAIRED_STAGES = ("signal", "allocation", "risk_overlay")
for cs, explorer in explorers.items():
    # 这里使用的策略与主线以及上方配对自助法比较中排名第一的策略相同。留出集重训会复用第 1 名的完整策略规格，因此这里读取跨阶段选出的策略，而非只取信号阶段第 1 名。在加密资产案例中，信号阶段第 1 名是 `quintile_long_short`，而跨阶段所选策略是在 `equal_weight_top_k` 上应用 `score_weighted`，因此 `_val_rank1_signal_spec` 会找不到匹配的留出集结果。
    carrier = _canonical_carrier(cs)
    if carrier is None:
        continue
    leader_hash = carrier["val_backtest_hash"]
    leader_phash = carrier["val_prediction_hash"]
    leader_label = carrier["label"]
    if not leader_label:
        continue
    ppy = {"daily": 252, "weekly": 52, "monthly": 12, "8h": 1095}.get(
        FREQ_MAP.get(cs, "daily"), 252
    )

    chal_full = _aligned_returns(cs, leader_hash)
    if chal_full is None:
        continue

    # 配对 #2：跨阶段第 1 名的留出集回测 ↔ 等权基准（留出集窗口）。用留出集*自身*的标签确定基准。若 generate_holdout 因预测退化而触发回退，留出集谱系的模型族和标签都可能与验证集第 1 名不同（例如，加密资产案例在 signal/allocation/risk_overlay 中的跨阶段第 1 名使用 fwd_ret_24h，而下一个回退候选项使用 fwd_ret_8h）。用验证集第 1 名的完整规格（信号、配置、风险）加以限定，以免跨配置方法（例如 score_weighted 与 conformal_weighted）、跨头寸规模参数或跨风险叠加规则衡量验证集→留出集衰减。
    # 所选配置由遍历最终确定，包括策略规格及其预测哈希，不能用 `leader_phash` 代替。如果排名第一的候选项没有自己的留出集结果，遍历会继续。因此，将第一名的哈希与后续候选项的规格一起传入，会要求匹配一个与两者都不符的留出集结果。严格匹配会返回 None，而不会自动尝试下一项，案例就会因此漏掉原本可用的回退配置。
    #
    # 传入的是预测哈希，而非训练哈希，因为预测哈希同时锁定检查点和配置。正确的留出集重新拟合会登记新的训练标识，涵盖留出集交叉验证区间。因此，优先使用验证集训练哈希，只可能匹配到由验证集拟合模型产生的留出集评分。原先在这里从预测哈希查询训练哈希的代码，连同其单独的数据库连接和错误处理分支，都已移除。现在由解析器直接读取所选配置。
    #
    # 此处捕获拒绝解析的异常，原因与 `query_holdout_rows` 相同：异常只涉及一个案例，若继续向外传播，就会终止循环并漏掉其余八个案例。此时笔记本会报告该案例没有留出集配对，然后继续处理。没有证据表明选出了配对时，这就是正确的结果。
    val_rank1 = _val_rank1_carrier(cs)
    val_spec = val_rank1["spec"] if val_rank1 else None
    try:
        ho_lineage = _holdout_lineage_for(
            cs,
            leader_label,
            strategy_spec=val_spec,
            prefer_prediction_hash=val_rank1["prediction_hash"] if val_rank1 else leader_phash,
        )
    except ValueError as exc:
        # 显示文字：[warn] `{cs}`：没有留出集配对，无法解析留出集结果：`{exc}`
        print(f"[warn] {cs}: no holdout pair, holdout not resolvable: {exc}")
        ho_lineage = None
    ho_hash = ho_lineage["backtest_hash"] if ho_lineage else None
    ho_label = ho_lineage["label"] if ho_lineage else leader_label
    chal_ho = _aligned_returns(cs, ho_hash) if ho_hash else None
    bench_ho_resolved = _benchmark_returns_from_artifact(cs, ho_label, period="holdout")

    if bench_ho_resolved is not None and chal_ho is not None:
        bench_ho_hash, bench_ho_norm, bench_ho_label = bench_ho_resolved
        extra_paired_rows.append(
            _populate_pair(
                cs,
                ho_hash,
                bench_ho_hash,
                f"{SIGNAL_BASELINE_BY_CASE_STUDY.get(cs, 'equal_weight')}_holdout_side_artifact",
                chal_ho,
                bench_ho_norm,
                ppy,
                ho_label,
                # 这里比较策略与基准，因此候选策略在留出集开头连续零收益的区间是首个信号出现前的预热期，并不代表实际持仓。
                challenger_overlays_baseline=False,
                benchmark_label=bench_ho_label,
            )
        )
    else:
        # 显式记录原本会被悄然跳过的情况，以免下游汇总混淆“没有留出集等权基准配对”和“回退成功但自助法结果为空”。
        # 对于 us_firm_characteristics 的 fwd_class_1m，如果分类标签及其 fwd_ret_* 回退标签都缺少留出集窗口的等权基准文件，就会出现这种情况。
        # 按多个维度记录原因：若两个输入均缺失，则合并缺失原因，以便审核者看到全部缺项，而不仅是第一项。
        skip_parts: list[str] = []
        if chal_ho is None:
            skip_parts.append("no_holdout_challenger_returns")
        if bench_ho_resolved is None:
            skip_parts.append("no_holdout_benchmark_artifact")
        extra_paired_rows.append(
            {
                "cs": cs,
                "kind": f"{SIGNAL_BASELINE_BY_CASE_STUDY.get(cs, 'equal_weight')}_holdout_side_artifact",
                "label": ho_label,
                "benchmark_label": None,
                "skip": "+".join(skip_parts),
            }
        )

    # 配对 #3：留出集第 1 名 ↔ 同一谱系的验证集回测。
    # 若排名第 1 的配置重新训练后产生退化预测，案例的留出集笔记本可能从验证集第 1 名回退到第 K 名。此时，若将留出集结果与*另一条*谱系的验证集第 1 名比较，测得的就是谱系之间的差异，而非衰减。始终与留出集谱系自身的验证集回测配对，使 val_rank1_self 保持“同一谱系内的衰减”这一含义。
    if chal_ho is not None and ho_lineage is not None:
        ho_family = ho_lineage["family"]
        ho_config = ho_lineage["config_name"]
        same_lineage = (
            ho_family == carrier["family"]
            and ho_config == carrier["config_name"]
            and ho_label == leader_label
        )
        if same_lineage:
            val_self_hash = leader_hash
            val_self_returns = chal_full
        else:
            val_self_hash = _val_backtest_for_lineage(cs, ho_family, ho_config, ho_label)
            val_self_returns = _aligned_returns(cs, val_self_hash) if val_self_hash else None
        if val_self_hash is not None and val_self_returns is not None:
            extra_paired_rows.append(
                _populate_pair(
                    cs,
                    ho_hash,
                    val_self_hash,
                    "val_rank1_self",
                    chal_ho,
                    val_self_returns,
                    ppy,
                    ho_label,
                    disjoint_windows=True,
                )
            )

    # 考察验证集第 1 名所在谱系的阶段转换。在 STAGE_SEQUENCE 中，仅配对*实际存在*且顺次相邻的阶段，并要求后一阶段确实建立在前一阶段之上。`populate_paired_metrics` 也应用相同的规则，因为两者都写入此表。
    lineage = explorer.champion_lineage(leader_phash)
    present = [s for s in STAGE_SEQUENCE if lineage.get(s)]
    for prev_stage, this_stage in zip(present, present[1:]):
        kind = f"{prev_stage}_leader"
        prev_entry = lineage[prev_stage]
        this_entry = lineage[this_stage]
        if not descends_from(
            this_entry.get("_strategy", {}), prev_entry.get("_strategy", {}), prev_stage
        ):
            # 显示文字：跳过 `{prev_stage}` -> `{this_stage}`：`{this_stage}` 阶段排名第一的策略并非建立在 `{prev_stage}` 阶段排名第一的策略之上
            print(
                f"  skip {prev_stage} -> {this_stage}: the {this_stage} leader is not "
                f"built on the {prev_stage} leader"
            )
            continue
        prev_hash = prev_entry["backtest_hash"]
        this_hash = this_entry["backtest_hash"]
        prev_returns = _aligned_returns(cs, prev_hash)
        this_returns = _aligned_returns(cs, this_hash)
        if prev_returns is None or this_returns is None:
            continue
        extra_paired_rows.append(
            _populate_pair(
                cs,
                this_hash,
                prev_hash,
                kind,
                this_returns,
                prev_returns,
                ppy,
                leader_label,
                # `champion_lineage` 独立选取各阶段的最佳回测，因此无法断定相邻的两条记录有直接派生关系，后一条记录也可能确实包含预热期。`populate_paired_metrics` 对相同的阶段转换作同样处理，因为两者都写入此表。
                challenger_overlays_baseline=False,
            )
        )

# %%
extra_paired_df = pl.DataFrame(extra_paired_rows)
if extra_paired_df.is_empty():
    # 显示文字：=== 配对自助法的扩展覆盖范围 ===
    print("\n=== Extended Paired-Bootstrap Coverage ===")
    # 显示文字：未生成扩展配对记录。
    print("No extended paired rows produced.")
else:
    # 显示文字：extra_paired=`{len(extra_paired_rows)}` 行，涵盖 `{extra_paired_df['cs'].n_unique()}` 个案例
    print(
        f"\nextra_paired={len(extra_paired_rows)} rows across "
        f"{extra_paired_df['cs'].n_unique()} case studies"
    )

# %% [markdown]
# <a id="extended-paired-bootstrap-coverage"></a>
#
# ### 配对自助法的扩展覆盖范围

# %%
extra_paired_df

# %% [markdown]
# 按 `benchmark_kind` 汇总可看出各案例实际生成了哪些扩展配对。只要留出集可用，所有案例都有 ``equal_weight_holdout_side_artifact`` 和 ``val_rank1_self``。阶段转换配对则取决于各案例管线覆盖的阶段（在 ``STAGE_SEQUENCE`` 中，每个有后续阶段的阶段对应一个 ``<stage>_leader``：``signal_leader``、``allocation_leader``、``risk_overlay_leader``）。锁定在信号阶段的案例（如 ``sp500_options`` 的第 2 级）不会产生任何阶段转换记录。

# %% [markdown]
# <a id="sharpe-progression"></a>
#
# ## 夏普比率的逐阶段变化
#
# 对每个案例，跟踪**最佳信号**的夏普比率在管线各阶段如何变化。沿配置、成本和风险阶段始终跟踪同一个 `prediction_hash`。如果某个案例在后续阶段显示 `null`，说明尚未针对这个特定信号运行这些阶段。

# %%
prog_rows = []
for cs, explorer in explorers.items():
    # 采用与第 1 名附近配置簇诊断相同的模型族、标签和标的池筛选范围，使夏普比率变化图跟踪按全章统一规则排名第 1 的信号，而非在任意执行条件下碰巧取得最高夏普比率的信号。
    label_restriction = _CLUSTER_LABEL_RESTRICTIONS.get(cs)
    candidates = _best_live(explorer, cs, "signal", 200)
    if not candidates.is_empty() and "family" in candidates.columns:
        candidates = candidates.filter(pl.col("family") != "benchmark")
    if label_restriction and "label" in candidates.columns and not candidates.is_empty():
        candidates = candidates.filter(pl.col("label").is_in(list(label_restriction)))
    candidates = _apply_rung_restriction(candidates, cs)
    best_signal = candidates.head(1)
    if best_signal.is_empty():
        continue
    pred_hash = best_signal["prediction_hash"][0]
    # 将 progression() 锁定在同一阶梯层级，使 sp500_options 的配置、成本和风险记录跟踪第 2 级谱系，而非 prediction_hash 相同但夏普比率更高的第 3 级回测。
    prog = _progression_for(explorer, pred_hash, cs)
    if prog.is_empty():
        continue
    # 将按指定范围筛选后的 best_signal 用作信号阶段的记录，使第 1 名的夏普比率与领先配置簇诊断表一致。
    _bs = best_signal.row(0, named=True)
    prog_rows.append(
        {
            "case_study": DISPLAY_NAMES.get(cs, cs),
            "stage": "signal",
            "sharpe": _bs["sharpe"],
            "cagr": _bs.get("cagr"),
            "max_drawdown": _bs.get("max_drawdown"),
        }
    )
    for row in prog.filter(pl.col("stage") != "signal").iter_rows(named=True):
        prog_rows.append(
            {
                "case_study": DISPLAY_NAMES.get(cs, cs),
                "stage": row["stage"],
                "sharpe": row["sharpe"],
                "cagr": row.get("cagr"),
                "max_drawdown": row.get("max_drawdown"),
            }
        )

prog_df = pl.DataFrame(prog_rows)
if not prog_df.is_empty():
    prog_pivot = prog_df.pivot(on="stage", index="case_study", values="sharpe").sort("case_study")
else:
    prog_pivot = pl.DataFrame()

# %% [markdown]
# <a id="sharpe-progression-best-prediction-per-cs"></a>
#
# ### 夏普比率的逐阶段变化（各案例的最佳预测）

# %%
prog_pivot

# %% [markdown]
# 从左到右阅读各列，可以看出所选预测哈希被沿用到了哪个阶段，以及跟踪在哪里中止。某一项为 `null`，只表示该阶段没有测试过这个哈希，并不表示该案例缺少这个阶段。

# %% [markdown]
# <a id="selected-configuration-lineage"></a>
#
# ## 所选配置的策略谱系
#
# 对每个案例，沿验证阶段所选信号在流程中的*锁定*路径，追踪同一组预测依次进入配置、成本和风险阶段时，夏普比率如何变化。锁定预测后，相邻阶段间的差异便可归因：如果夏普比率从配置阶段到成本阶段发生变化，改变的是成本，上游信号并未悄然更换。
#
# 这条路径从所选信号开始，接着是该信号下夏普比率最高的配置方案，然后是经过成本测试的版本，最后是实施风险管理后的版本。

# %%
lineage_rows = []
for cs, explorer in explorers.items():
    # 应用各案例的筛选条件：排除被动基准（如 equal_weight），
    # 将 sp500_options 限定在 ret_to_expiry / 持有至到期（HTM）执行路径上，
    # 并将 sp500_options 锁定到第 2 档的全标的池基线，
    # 使谱系追踪的信号与跨案例领先配置簇诊断所用的信号一致。
    label_restriction = _CLUSTER_LABEL_RESTRICTIONS.get(cs)
    candidates = _best_live(explorer, cs, "signal", 200)
    if not candidates.is_empty() and "family" in candidates.columns:
        candidates = candidates.filter(pl.col("family") != "benchmark")
    if label_restriction and "label" in candidates.columns and not candidates.is_empty():
        candidates = candidates.filter(pl.col("label").is_in(list(label_restriction)))
    candidates = _apply_rung_restriction(candidates, cs)
    if candidates.is_empty():
        continue
    best_signal = candidates.head(1)
    pred_hash = best_signal["prediction_hash"][0]
    signal_source = best_signal["source"][0] if "source" in best_signal.columns else ""

    prog = _progression_for(explorer, pred_hash, cs)
    if prog.is_empty():
        continue

    row = {
        "case_study": DISPLAY_NAMES.get(cs, cs),
        "cs_id": cs,
        "pred_hash": pred_hash,
        "signal_source": signal_source,
    }
    stage_order = list(STAGE_SEQUENCE)
    for stage in stage_order:
        if stage == "signal":
            # 直接使用按指定范围筛选后的 best_signal。progression() 不应用
            # universe_filter，因此对于 sp500_options，如果同一预测在第 2 档（全标的池）
            # 和第 3 档（流动性子集）都做过回测，
            # 否则就会返回夏普比率更高的第 3 档回测结果。
            r = best_signal.row(0, named=True)
            row["signal_sharpe"] = round(r["sharpe"], 3)
            row["signal_max_dd"] = round(r.get("max_drawdown") or 0, 3)
            row["signal_hash"] = r.get("backtest_hash", "")
            continue
        stage_data = prog.filter(pl.col("stage") == stage)
        if not stage_data.is_empty():
            r = stage_data.row(0, named=True)
            row[f"{stage}_sharpe"] = round(r["sharpe"], 3)
            row[f"{stage}_max_dd"] = round(r.get("max_drawdown") or 0, 3)
            row[f"{stage}_hash"] = r.get("backtest_hash", "")
        else:
            row[f"{stage}_sharpe"] = None
            row[f"{stage}_max_dd"] = None
            row[f"{stage}_hash"] = None

    lineage_rows.append(row)

# %%
lineage_df = pl.DataFrame(lineage_rows)
if not lineage_df.is_empty():
    # 显示文字：=== 第 1 名配置的谱系（各案例锁定的阶段路径）===
    print("\n=== Rank-1 Lineage (locked stage path per CS) ===")
    print(
        lineage_df.select(
            "case_study",
            "signal_source",
            *[f"{stage}_sharpe" for stage in STAGE_SEQUENCE],
        )
    )

# %% [markdown]
# 谱系表展示了所选信号的夏普比率在各阶段如何变化。后续阶段的空白表示尚未针对该预测哈希值运行相应的下游回测。仅凭空白无法判断流程中是否存在该阶段，只能知道自该哈希值被选中后，这一阶段没有重新运行。§20.3 详细说明如何解读这一模式。

# %% [markdown]
# <a id="holdout-integration"></a>
#
# ## 整合留出集结果
#
# 从各案例的注册库加载留出集回测结果。
# 这些冻结的样本外验证结果由各案例通过配套的 `NN_holdout_predictions` 和 `NN_holdout_backtest` 生成，
# 并以 `split='holdout'` 为标记登记在 `prediction_sets` 中。
# 本章仅读取这些结果，不生成它们。


# %%
def _optional_metric(db: sqlite3.Connection, table: str, column: str, alias: str) -> str:
    # 中文说明
    # 若注册库中存在 `table.column`，则选取该列，否则返回使用同一别名的 NULL。
    #
    # 在某项指标引入之前写入的注册库没有对应的列。查询若引用该列，就会因 `no such column` 而中止，连带其他所有案例一起失败。先检查表结构，旧版注册库就只会产生一行含缺失值的结果，不会导致整次运行失败。
    """Select `table.column` when the registry has it, otherwise a NULL of the same alias.

    Registries written before a metric existed simply lack its column, and a query naming one
    aborts with `no such column` - taking every other case study down with it. Probing the schema
    keeps a stale registry a row of missing values rather than a failed run.
    """
    columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    prefix = {"backtest_metrics": "bm", "prediction_metrics": "pm"}[table]
    return f"{prefix}.{column} AS {alias}" if column in columns else f"NULL AS {alias}"


def query_holdout_rows():
    # 中文说明
    # 从各案例的注册库查询留出集回测结果。
    #
    # 采用与领先配置簇诊断选取第 1 名时相同的标签和标的池筛选条件，使报告的留出集结果对应于该案例的标准信号。对 sp500_options 而言，这对应第 3 档重训方案：在半买卖价差处于最低五分位的高流动性子集中持有至到期。原因是 ``strategy_analysis.UNIVERSE_RESTRICTIONS`` 将该案例锁定为 ``liquid``，从第 1 名的候选范围中排除了全标的池记录。第 2 档的全标的池变体已降为次要方案，保留它是为了在 §18.8 中逐档分析降低成本的效果，并非此处的主要结果。
    """Query holdout backtest results from each case study registry.

    Applies the same label / universe-filter restrictions as the
    cluster-diagnostics rank-1 selection so the reported holdout follows
    the canonical signal. For sp500_options that is the Rung-3 retrain -
    hold to maturity on the liquid bottom-quintile-half-spread subset -
    because ``strategy_analysis.UNIVERSE_RESTRICTIONS`` pins the case study
    to ``liquid`` and excludes full-universe rows from rank-1 selection.
    The Rung-2 full-universe variant is the demoted one, kept for the
    cost-mitigation cascade §18.8 works through rung by rung, and it is not
    the headline here.
    """
    holdout_rows = []
    for cs in ALL_CASE_STUDIES:
        case_dir = get_case_study_dir(cs)
        db_path = case_dir / "run_log" / "registry.db"
        if not db_path.exists():
            continue

        # 具体采用哪项留出集回测由唯一的解析器决定，这里仅读取指标。
        #
        # 这段代码过去自行构造 WHERE 子句，并使用 `ORDER BY b.backtest_hash LIMIT 1` 选取记录。
        # 这种选法没有依据任何由配置决定的条件，连从未针对留出集重新拟合的训练记录也能入选。
        # 它还重复实现了 `_holdout_lineage_for` 已经应用的规则。
        # 两处代码共同写入面向读者的同一项比较，因此一旦选择不一致，
        # 发布的留出集记录就会与根据另一次评估计算的配对指标并列展示。
        #
        # 解析器拒绝选择只影响当前案例，不会导致整章运行失败：如果筛选后仍有多个候选项，它会抛出异常，其余八个案例仍有结果可报告。代码会打印原因，因为如果某个案例无声无息地从留出集表中消失，读者会以为它还没有运行过。
        # 没有选出配置本身就是一个明确的结果，表中应当没有对应行。
        #
        # 验证阶段的选择本身就决定了答案：只有验证排名第 1 的配置才能指定对应的留出集回测。解析器要保证的是，绝不根据留出集回测自身的结果来选择它。缺少所选配置时，若退回到未锁定配置的查询，就恰好破坏了这一原则：只要注册库碰巧只有一条合格的留出集记录，它就会被发布，等于这条记录选中了自己。这张表直接面向读者，因此只接受锁定配置对应的结果，否则就不列出记录。
        #
        # 这与上面回退到 `leader_phash` 的配对指标调用方不同：
        # 那里已经确定了领先配置，锁定条件只是在已知谱系内缩小范围。这里的标签
        # 没有限制（`""`），所以不锁定配置的查询会采用最宽松的条件。
        carrier = _val_rank1_carrier(cs)
        if carrier is None:
            # 显示文字：[warn] `{cs}`：没有验证排名第 1 的策略配置，因此没有留出集记录。没有配置指定留出集回测，若查询不锁定配置，留出集回测就会选中自己
            print(
                f"[warn] {cs}: no rank-1 validation carrier, so no holdout row - "
                "nothing selected a holdout, and an unpinned query would let one select itself"
            )
            continue
        try:
            lineage = _holdout_lineage_for(
                cs,
                "",
                carrier["spec"],
                prefer_prediction_hash=carrier["prediction_hash"],
            )
        except ValueError as exc:
            # 显示文字：[warn] `{cs}`：无法确定对应的留出集回测，因此没有留出集记录：`{exc}`
            print(f"[warn] {cs}: holdout not resolvable, so no holdout row: {exc}")
            continue
        if lineage is None:
            continue
        clauses = ["b.backtest_hash = ?"]
        params: list[object] = [lineage["backtest_hash"]]
        db = sqlite3.connect(str(db_path))
        where_sql = " AND ".join(clauses)

        db.row_factory = sqlite3.Row
        optional = ", ".join(
            [
                _optional_metric(db, "prediction_metrics", "ic_mean_daily", "holdout_ic_daily"),
                _optional_metric(db, "prediction_metrics", "ic_se_hac", "holdout_ic_se_hac"),
                _optional_metric(db, "prediction_metrics", "ic_p_hac", "holdout_ic_p_hac"),
                _optional_metric(db, "prediction_metrics", "ic_ci_lo", "holdout_ic_ci_lo"),
                _optional_metric(db, "prediction_metrics", "ic_ci_hi", "holdout_ic_ci_hi"),
                _optional_metric(db, "backtest_metrics", "sharpe_ci95_lo", "holdout_sharpe_ci_lo"),
                _optional_metric(db, "backtest_metrics", "sharpe_ci95_hi", "holdout_sharpe_ci_hi"),
                _optional_metric(db, "backtest_metrics", "psr_pvalue", "holdout_psr_p"),
            ]
        )
        rows = db.execute(
            f"""
            SELECT t.family, t.config_name, t.label,
                   b.backtest_hash AS holdout_backtest_hash,
                   p.prediction_hash AS holdout_prediction_hash,
                   pm.ic_mean AS holdout_ic,
                   {optional},
                   bm.sharpe AS holdout_sharpe,
                   bm.max_drawdown AS holdout_max_dd,
                   bm.cagr AS holdout_cagr,
                   bm.num_trades AS holdout_num_trades
            FROM prediction_sets p
            JOIN training_runs t ON p.training_hash = t.training_hash
            LEFT JOIN prediction_metrics pm
                ON p.prediction_hash = pm.prediction_hash
            LEFT JOIN backtest_runs b
                ON p.prediction_hash = b.prediction_hash AND b.stage IN ('signal','allocation','risk_overlay','holdout')
            LEFT JOIN backtest_metrics bm
                ON b.backtest_hash = bm.backtest_hash
            WHERE {where_sql}
            ORDER BY b.backtest_hash
            LIMIT 1
            """,
            params,
        ).fetchall()
        db.close()

        for row in rows:
            holdout_rows.append(
                {
                    "case_study": DISPLAY_NAMES.get(cs, cs),
                    "cs_id": cs,
                    "family": row["family"],
                    "config": row["config_name"],
                    "label": row["label"],
                    "holdout_backtest_hash": row["holdout_backtest_hash"],
                    "holdout_prediction_hash": row["holdout_prediction_hash"],
                    "holdout_ic": row["holdout_ic"],
                    "holdout_ic_daily": row["holdout_ic_daily"],
                    "holdout_ic_se_hac": row["holdout_ic_se_hac"],
                    "holdout_ic_p_hac": row["holdout_ic_p_hac"],
                    "holdout_ic_ci_lo": row["holdout_ic_ci_lo"],
                    "holdout_ic_ci_hi": row["holdout_ic_ci_hi"],
                    "holdout_sharpe": row["holdout_sharpe"],
                    "holdout_sharpe_ci_lo": row["holdout_sharpe_ci_lo"],
                    "holdout_sharpe_ci_hi": row["holdout_sharpe_ci_hi"],
                    "holdout_max_dd": row["holdout_max_dd"],
                    "holdout_cagr": row["holdout_cagr"],
                    "holdout_num_trades": row["holdout_num_trades"],
                    "holdout_psr_p": row["holdout_psr_p"],
                }
            )
    return holdout_rows


# 显式声明 query_holdout_rows 输出的各列，使空结果仍有明确的表结构。
# `pl.DataFrame([])` 的形状是 0x0，没有任何列，而下游笔记本要按这些列名选取数据和连接表。如果数据框没有预定义结构，“各案例暂时都没有留出集结果”就会在下一个笔记本中变成缺列错误，比原来的情况更糟。有数据时的处理方式不变，Polars 仍按原方式根据各行推断类型。
HOLDOUT_SCHEMA = {
    "case_study": pl.String,
    "cs_id": pl.String,
    "family": pl.String,
    "config": pl.String,
    "label": pl.String,
    "holdout_backtest_hash": pl.String,
    "holdout_prediction_hash": pl.String,
    "holdout_ic": pl.Float64,
    "holdout_ic_daily": pl.Float64,
    "holdout_ic_se_hac": pl.Float64,
    "holdout_ic_p_hac": pl.Float64,
    "holdout_ic_ci_lo": pl.Float64,
    "holdout_ic_ci_hi": pl.Float64,
    "holdout_sharpe": pl.Float64,
    "holdout_sharpe_ci_lo": pl.Float64,
    "holdout_sharpe_ci_hi": pl.Float64,
    "holdout_max_dd": pl.Float64,
    "holdout_cagr": pl.Float64,
    "holdout_num_trades": pl.Float64,
    "holdout_psr_p": pl.Float64,
}


# %%
holdout_rows = query_holdout_rows()

# %%
holdout_df = pl.DataFrame(holdout_rows) if holdout_rows else pl.DataFrame(schema=HOLDOUT_SCHEMA)
if not holdout_df.is_empty():
    # 显示文字：=== 留出集结果（`{len(holdout_df)}` 条记录）===
    print(f"\n=== Holdout Results ({len(holdout_df)} entries) ===")
    print(
        holdout_df.select("case_study", "family", "holdout_ic", "holdout_sharpe", "holdout_max_dd")
    )

# %% [markdown]
# 上表列出了完整的留出集结果，可直接查看哪些案例的夏普比率为正，哪些案例的 IC 为正。对同一案例，两列的符号未必一致，因此表中同时列出两项指标。排序准确性与投资组合构建是两回事，一个案例可能只在其中一方面表现良好：组合构建本身会引入方差，而样本外排序准确性无法反映这部分方差。
#
# **如何解读优势未能延续的案例。** 如果一个案例在验证集上的夏普比率显著为正，而在留出集上的夏普比率和 IC 均为负，说明模型给出的排序在留出集窗口内发生了反转。设置留出集正是为了能如实报告这种结果，上表也列出了重新训练所用的配置。
#
# 每当重建注册库，两列中结果为正的案例数都可能随之变化，因此本节只说明结果的模式，具体数量见表。

# %% [markdown]
# <a id="stage-attrition-funnel"></a>
#
# ## 各阶段淘汰漏斗
#
# 有多少案例能通过流程中的各个阶段？
# “预测良好”指 IC 为正。“可交易”指策略扣除成本前的夏普比率为正。“能承受成本”指按假设成本计算的夏普比率为正。“风险可接受”指实施风险管理后的夏普比率为正。“留出集验证通过”指留出集夏普比率为正。
#
# 每一行都依据 `bt_df` 和 `holdout_df` *独立*计数。一个案例可能计入 `cost_surviving`，却没有计入 `tradable_gross`，因为流程中的这两个阶段都从选定的已训练模型出发。NB08 报告同一漏斗的*累计*版本（每一关只保留通过此前所有关卡的案例）。要查看严格意义上仍然过关的案例数，请查阅 NB08。要了解本章正文讨论的逐阶段淘汰情况，请参阅本节。

# %%
attrition = {
    "good_predictor": 0,  # IC 为正
    "tradable_gross": 0,  # 信号阶段的夏普比率为正
    "cost_surviving": 0,  # 扣除成本后的夏普比率为正
    "risk_tolerable": 0,  # 实施风险管理后的夏普比率为正
    "holdout_valid": 0,  # 留出集夏普比率为正
}

for cs in ALL_CASE_STUDIES:
    display_name = DISPLAY_NAMES.get(cs, cs)

    # 检查 IC
    cs_ic = ic_df.filter(pl.col("case_study") == display_name)
    if not cs_ic.is_empty() and cs_ic["ic_best"].max() > 0:
        attrition["good_predictor"] += 1

    # 检查信号阶段的夏普比率
    cs_bt = bt_df.filter(pl.col("case_study") == display_name)
    if not cs_bt.is_empty():
        sig_sr = cs_bt["signal_sharpe"][0]
        if sig_sr is not None and sig_sr > 0:
            attrition["tradable_gross"] += 1

        # 检查成本（取自 bt_df 的 survives_costs）
        surv = cs_bt["survives_costs"][0] if cs_bt["survives_costs"][0] is not None else False
        if surv:
            attrition["cost_surviving"] += 1

        # 检查风险（取自 bt_df 的 managed_sharpe）
        mgd = cs_bt["managed_sharpe"][0]
        if mgd is not None and mgd > 0:
            attrition["risk_tolerable"] += 1

    # 检查留出集结果
    cs_ho = (
        holdout_df.filter(pl.col("cs_id") == cs) if not holdout_df.is_empty() else pl.DataFrame()
    )
    if not cs_ho.is_empty():
        ho_sr = cs_ho["holdout_sharpe"][0]
        if ho_sr is not None and ho_sr > 0:
            attrition["holdout_valid"] += 1

# 显示文字：=== 各阶段淘汰漏斗 ===
print("\n=== Stage Attrition Funnel ===")
total = len(ALL_CASE_STUDIES)
for stage, count in attrition.items():
    bar = "█" * count + "░" * (total - count)
    print(f"  {stage:20s}  {bar}  {count}/{total}")

# %% [markdown]
# 每一行都独立统计九个案例中有多少通过了该关。检验直接依据 `bt_df` 和 `holdout_df`，范围并不限于上一关通过的案例。用九减去该行的通过数，即为该关未通过的案例数。相邻两行计数之差不能表示某一关淘汰的案例数，因为两关可能通过的数量相同，淘汰的却是不同案例，而且一个案例可能计入下方某行，却未计入上方某行。累计漏斗见 NB08，其中每一关只检验上一关通过的案例，并在每次筛选时列出被淘汰的案例。无论根据这些计数算出的留出集通过率是多少，它都没有考虑证据质量，这一点将在下一节讨论。

# %% [markdown]
# <a id="measurement-quality-disclosures"></a>
#
# ## 测量质量披露
#
# 我们不为每个案例只贴一个可信度标签，而是列出判断所选配置的数值有多可信所需的测量特征：各折的夏普比率波动有多大，有多少折的夏普比率为正，领先配置与排名第十的配置相差多少，以及从验证集到留出集的表现衰减有多严重。这些维度彼此独立。一个案例可能各折之间的差异很小，到了留出集却大幅衰减（信号在验证期内随时间表现稳定，却无法泛化到后续时段），反之亦然。把这些维度合并成“高可信度 / 暂定 / 不可靠”的标签，会掩盖读者需要权衡的不同表现。

# %%
measurement_rows = []
for cs in ALL_CASE_STUDIES:
    display_name = DISPLAY_NAMES.get(cs, cs)
    cluster_row = (
        cluster_df.filter(pl.col("cs_id") == cs) if not cluster_df.is_empty() else pl.DataFrame()
    )
    ho_row = (
        holdout_df.filter(pl.col("cs_id") == cs) if not holdout_df.is_empty() else pl.DataFrame()
    )
    cs_assessment_cluster = cluster_row.to_dicts()[0] if not cluster_row.is_empty() else {}
    cs_assessment_ho = ho_row.to_dicts()[0] if not ho_row.is_empty() else {}

    rank1 = cs_assessment_cluster.get("rank1_sharpe")
    rank10_spread = cs_assessment_cluster.get("rank1_rank10_spread")
    fold_se = cs_assessment_cluster.get("fold_sharpe_se")
    n_folds_pos = cs_assessment_cluster.get("n_folds_pos") or 0
    n_folds = cs_assessment_cluster.get("n_folds") or 0
    ho_sharpe = cs_assessment_ho.get("holdout_sharpe")
    decay = (rank1 - ho_sharpe) if (rank1 is not None and ho_sharpe is not None) else None

    measurement_rows.append(
        {
            "case_study": display_name,
            "cs_id": cs,
            "rank1_val_sharpe": rank1,
            "rank1_rank10_spread": rank10_spread,
            "fold_sharpe_se": fold_se,
            "n_folds_positive": n_folds_pos,
            "n_folds": n_folds,
            "holdout_sharpe": ho_sharpe,
            "validation_holdout_decay": decay,
        }
    )

measurement_df = pl.DataFrame(measurement_rows)
# 显示文字：=== 测量质量披露 ===
print("\n=== Measurement Quality Disclosures ===")
print(
    measurement_df.select(
        "case_study",
        "rank1_val_sharpe",
        "rank1_rank10_spread",
        "fold_sharpe_se",
        "n_folds_positive",
        "n_folds",
        "holdout_sharpe",
        "validation_holdout_decay",
    )
)

# %% [markdown]
# <a id="variant-analysis"></a>
#
# ## 模型变体分析
#
# 汇总各案例在信号阶段的所有模型变体，列出其 IC、夏普比率，以及夏普比率为正的变体占比。NB03 使用这些数据详细比较不同变体。


# %%
def build_variant_rows():
    # 中文说明
    # 收集各案例在信号阶段的所有模型变体。
    """Collect all signal-stage model variants across case studies."""
    variant_rows = []
    for cs, explorer in explorers.items():
        case_dir = get_case_study_dir(cs)
        db_path = case_dir / "run_log" / "registry.db"
        if not db_path.exists():
            continue

        primary_label = configs.get(cs, {}).get("labels", {}).get("primary", "")
        db = sqlite3.connect(str(db_path))
        var_query = """
            SELECT t.family || '/' || t.config_name AS source, t.family,
                   MAX(pm.ic_mean) AS ic,
                   MAX(bm_s.sharpe) AS sharpe
            FROM training_runs t
            JOIN prediction_sets p ON t.training_hash = p.training_hash
            LEFT JOIN prediction_metrics pm
                ON p.prediction_hash = pm.prediction_hash
            LEFT JOIN backtest_runs b
                ON p.prediction_hash = b.prediction_hash AND b.stage = 'signal'
            LEFT JOIN backtest_metrics bm_s
                ON b.backtest_hash = bm_s.backtest_hash
            WHERE p.split != 'holdout'
              AND (pm.ic_mean IS NOT NULL OR bm_s.sharpe IS NOT NULL)
              AND t.family != 'causal_dml'
        """
        var_params: tuple = ()
        if primary_label:
            var_query += "      AND t.label = ?\n"
            var_params = (primary_label,)
        var_query += "    GROUP BY t.family, t.config_name"
        rows = db.execute(var_query, var_params).fetchall()
        db.close()

        for source, family, ic_val, sharpe_val in rows:
            variant_rows.append(
                {
                    "case_study": DISPLAY_NAMES.get(cs, cs),
                    "cs_id": cs,
                    "cadence": FREQ_MAP.get(cs, "unknown"),
                    "source": source or "",
                    "family": family or "",
                    "ic": ic_val,
                    "sharpe": sharpe_val,
                    "positive_sharpe": sharpe_val is not None and sharpe_val > 0,
                }
            )
    return variant_rows


# %% [markdown]
# 这里显式声明表结构，不依赖类型推断。Polars 读取开头若干行来推断列类型，而尚无指标的注册库提供的行中，`ic` 和 `sharpe` 均为空值。如果这样的行足够多，列就会被推断为空值类型，随后遇到第一个实际的浮点数时便无法接收。显式声明类型后，空注册库只会贡献缺失值，不会导致数据框构建失败。

# %%
variant_rows = build_variant_rows()

# %%
variant_df = pl.DataFrame(
    variant_rows,
    schema={
        "case_study": pl.String,
        "cs_id": pl.String,
        "cadence": pl.String,
        "source": pl.String,
        "family": pl.String,
        "ic": pl.Float64,
        "sharpe": pl.Float64,
        "positive_sharpe": pl.Boolean,
    },
)
# 显示文字：=== 模型变体分析：`{len(variant_df)}` 个变体 ===
print(f"\n=== Variant Analysis: {len(variant_df)} variants ===")
if not variant_df.is_empty():
    print(
        variant_df.group_by("case_study")
        .agg(n=pl.len(), pct_positive=((pl.col("positive_sharpe").sum()) / pl.len() * 100))
        .sort("case_study")
    )

# %% [markdown]
# `pct_positive` 列给出各案例在信号阶段基线夏普比率为正的模型变体占比。该比例描述的是整个变体空间，而非单个所选配置：一个案例的所选配置可能表现出色，但夏普比率为正的变体占比却很低，反之亦然。
#
# 解读期权案例时，有一个重要限制。这里统计的是**计入执行成本前**夏普比率为正的比例。§20.6 中持有至到期的卖出跨式策略回测计入完整的期权买卖价差和佣金，并报告扣除这些成本后夏普比率仍为正的比例。

# %% [markdown]
# <a id="synthesis-json"></a>
#
# ## 汇总 JSON
#
# 构建 `all_synthesis.json`，按案例汇总结果，供笔记本 02–06 和 `generate_figures.py` 使用。所有数值均从 `registry.db` 和 `setup.yaml` 查询获得，没有硬编码。

# %% [markdown]
# 当所选策略只在受限的标的子集上运行时，将案例锁定到其主线预测，可以防止把全标的池记录的成本和风险数据混入汇总。遇到这种情况，`build_all_synthesis` 会抛出异常，不会悄然合并数据。这项检查针对的是记录确实存在、锁定条件却匹配不到的情况，这意味着锁定条件已经过时。如果一个案例的注册库完全没有回测记录，就既没有数据可汇总，也没有记录可用来判断锁定条件是否过时。此时仍然锁定预测，会让一个空注册库中断九个案例的汇总。因此，对这类案例不锁定预测，其成本和风险条目均报告为不适用。

# %%
_PINNED_WITH_EVIDENCE = frozenset(
    row["case_study_id"]
    for row in bt_rows
    if row["case_study_id"] in _CLUSTER_RUNG_RESTRICTIONS
    and (row["n_signal"] + row["n_allocation"] + row["n_risk"]) > 0
)

from case_studies.utils.strategy_analysis import build_all_synthesis

synthesis_dict = build_all_synthesis(
    case_studies=ALL_CASE_STUDIES,
    explorers=explorers,
    configs=configs,
    ic_df=ic_df,
    bt_df=bt_df,
    holdout_df=holdout_df,
    assessments={},
    display_names=DISPLAY_NAMES,
    asset_class_map=ASSET_CLASS_MAP,
    freq_map=FREQ_MAP,
    pin_cost_risk_to_spine=_PINNED_WITH_EVIDENCE,
    allow_missing_spine=ALLOW_MISSING_SPINE,
)

# 移除不适用于案例标准策略的流程阶段。sp500_options 采用持有至到期（HTM）的卖出跨式策略，没有通用的配置阶段（按策略设计，资金以 1/n_roll 的权重均分给持仓期重叠的各批头寸），没有通用的 cost_sensitivity 阶段（§18.8 的分档比较按期权实际买卖报价核算成本，不按基点遍历成本假设），也没有通用的 risk_overlay 阶段（策略的到期结构决定了其风险特征）。us_firm_characteristics 跳过 risk_overlay，因为月频多空面板使用的向量化引擎代码路径不使用头寸层面的风险叠加规则，而在查明永久停交易导致标准差为零、夏普比率失真之后，组合层面的风险叠加规则也已于 2026-05-17（`f3d7fa8f`）移除。原因说明保存在 `_STAGE_NA_REASONS` 中，因此两个案例因不同原因跳过同一阶段时，会分别显示相应说明。`_STAGES_NOT_APPLICABLE` 仅在笔记本开头附近定义一次，此处生成 `synthesis_dict` JSON 和 `build_backtest_rows` 内部生成 `bt_df` 时都使用它，以确保两份输出对同一案例的处理一致。
for _cs, _stages in _STAGES_NOT_APPLICABLE.items():
    if _cs not in synthesis_dict:
        continue
    _ps = synthesis_dict[_cs].get("pipeline_summary", {})
    if "allocation" in _stages:
        _ps["allocation"] = {
            "best_allocator": None,
            "best_sharpe": None,
            "allocator_comparison": {},
            "not_applicable_reason": _STAGE_NA_REASONS[(_cs, "allocation")],
        }
    if "costs" in _stages:
        _ps["costs"] = {
            "actual_bps": None,
            "breakeven_bps": None,
            "survives_costs": None,
            "gross_sharpe_at_zero": None,
            "net_sharpe_at_actual": None,
            "capacity_usd_10pct": None,
            "not_applicable_reason": _STAGE_NA_REASONS[(_cs, "costs")],
        }
    if "risk" in _stages:
        _ps["risk"] = {
            "best_overlay": None,
            "baseline_sharpe": None,
            "managed_sharpe": None,
            "managed_max_dd": None,
            "overlay_sharpe_delta": None,
            "overlay_count": 0,
            "not_applicable_reason": _STAGE_NA_REASONS[(_cs, "risk")],
        }

# 显示文字：已生成 `{len(synthesis_dict)}` 个案例的汇总 JSON
print(f"\nBuilt synthesis JSON for {len(synthesis_dict)} case studies")
for cs_id, cs_data in synthesis_dict.items():
    models = cs_data["pipeline_summary"]["models"]
    best_fam = max(models.items(), key=lambda x: x[1].get("ic_mean") or 0) if models else ("", {})
    best_ic = best_fam[1].get("ic_mean", 0) if best_fam[1] else 0
    # 显示文字：`{cs_id}`：`{len(models)}` 个模型族，最高 IC=`{best_ic}`
    print(f"  {cs_id}: {len(models)} families, best IC={best_ic}")

# %% [markdown]
# <a id="save-aggregated-dataframes"></a>
#
# ## 保存汇总数据框
#
# 导出数据，供下游笔记本（02–06）使用。
#
# **仅运行案例子集时，不写入以下任何文件。** 下游笔记本和本章图表都将以下每个路径中的数据作为覆盖全部九个案例的完整数据来读取，因此，如果只运行一个案例并写入文件，就会用单个案例的表替换九个案例的汇总表。子集运行的任务是计算配对指标，这些指标已经写入该案例自己的注册库，因此运行到此结束。


# %%
def write_chapter_artifacts(
    output_dir: Path,
    frames: dict[str, pl.DataFrame | None],
    documents: dict[str, object],
    *,
    subset: list[str],
) -> list[str]:
    # 中文说明
    # 写入全章输出文件并返回文件名；仅运行案例子集时，不写入任何文件。
    #
    # 值为 ``None`` 的数据框表示没有内容可写入。哪些表允许缺省、哪些表即使为空也必须存在，由调用方决定。
    """Write the chapter-wide artifacts and return their names, or write none for a subset run.

    A ``None`` frame is one there is nothing to write; the caller decides which tables are
    allowed to be absent and which have to exist even when empty.
    """
    if subset:
        # 显示文字：本次仅运行子集 `{subset}`，全章输出文件保持原样。这些文件涵盖所有案例，无法通过仅运行子集生成。
        print(
            "Subset run over "
            f"{subset}: chapter-wide artifacts left as they are. They cover every case "
            "study, and a subset cannot produce them."
        )
        return []
    written: list[str] = []
    for name, frame in frames.items():
        if frame is None:
            continue
        frame.write_parquet(output_dir / name)
        written.append(name)
    for name, payload in documents.items():
        (output_dir / name).write_text(json.dumps(payload, indent=2))
        written.append(name)
    return written


# 与相邻的其他文件不同，`holdout_results.parquet` 和 `measurement_quality.parquet` 即使为空也会写入。04_signal_to_strategy 和 08_recommendations 都直接调用 `pl.read_parquet` 读取这两个文件，而且 08 已经区分“此案例没有留出集记录”和“未通过某一关”。因此，空表是它可以报告的一种状态，而文件缺失会在第五个单元格触发 FileNotFoundError。持续集成测试夹具没有为任何案例预置留出集记录，覆盖的正是全部为空的情况。
saved = write_chapter_artifacts(
    OUTPUT_DIR,
    {
        "overview.parquet": overview_df,
        "ic_comparison.parquet": None if ic_df.is_empty() else ic_df,
        "backtest_comparison.parquet": bt_df,
        "sharpe_progression.parquet": None if prog_df.is_empty() else prog_df,
        "lineage.parquet": None if lineage_df.is_empty() else lineage_df,
        "holdout_results.parquet": holdout_df,
        "rank1_cluster_diagnostics.parquet": None if cluster_df.is_empty() else cluster_df,
        "measurement_quality.parquet": measurement_df,
        "variant_analysis.parquet": None if variant_df.is_empty() else variant_df,
    },
    {
        "stage_attrition.json": {"total": total, "stages": attrition},
        "all_synthesis.json": synthesis_dict,
    },
    subset=CASE_STUDIES,
)

# 使用相对于仓库根目录的路径：绝对路径只适用于运行该笔记本的机器，对读者没有参考价值。
if saved:
    # 显示文字：汇总数据已保存至 `{OUTPUT_DIR.relative_to(REPO_ROOT)}`
    print(f"\nSaved aggregated data to {OUTPUT_DIR.relative_to(REPO_ROOT)}")
    for name in saved:
        print(f"  {name}: {(OUTPUT_DIR / name).stat().st_size / 1024:.1f} KB")

# %% [markdown]
# <a id="what-the-empty-cells-mean"></a>
#
# ## 空单元格的含义
#
# 在上面的几张表中，有些案例的各项数值全部为空。这里的空值表示缺少测量结果，并不表示策略失败：这些案例正在重建，其注册库中尚无回测记录，因此汇总时没有数据可读。预测及其 IC 存在单独的 `prediction_metrics` 表中，在重建过程中得以保留。因此，一个案例可以在模型族比较中有 IC，但后续所有阶段的结果都为空。下面的单元格直接列出这些案例，无需读者根据空白的分布自行推断。

# %% tags=["results"]
_empty = [
    row["case_study"]
    for row in bt_rows
    if (row["n_signal"] + row["n_allocation"] + row["n_cost"] + row["n_risk"]) == 0
]
# 显示文字：**没有已登记回测的案例有 `{len(_empty)}` 个，共 `{len(bt_rows)}` 个案例**：
# 显示文字：。这些案例中，所有根据回测计算的列均为空值，上述各阶段淘汰统计将其计为未达到可交易阶段。
display(
    Markdown(
        f"**{len(_empty)} of {len(bt_rows)} case studies have no registered backtests**: "
        + (", ".join(_empty) if _empty else "none")
        + ". Every backtest-derived column is null for these, and the stage "
        "attrition counts above treat them as not reaching the tradable stage."
    )
)

# %% [markdown]
# <a id="artifacts-produced"></a>
#
# ## 生成的文件
#
# 本笔记本汇总全部 9 个案例的注册库状态，生成比较表，供笔记本 02–06 和第 20 章的图表生成程序使用。所有定量数据均来自各案例的 `registry.db` 和 `setup.yaml`，没有硬编码。
#
# - `overview.parquet`：案例元数据（资产类别、频率、标的池规模、成本假设、主标签、模型族数量）。
# - `ic_comparison.parquet`：各案例中每个模型族排名第一的 IC，用于 §20.3 表 20.4 的模型族比较，由笔记本 03 和 04 读取。
# - `backtest_comparison.parquet`：按案例和流程阶段列出各阶段所选配置的夏普比率、复合年增长率（CAGR）和回撤。
# - `sharpe_progression.parquet`：各案例所选配置在每个阶段的夏普比率。
# - `lineage.parquet`：各案例所选配置从信号 → 配置 → 成本 → 风险的阶段路径。
# - `holdout_results.parquet`：所选配置在验证集和留出集上的夏普比率，用于 §20.1 的验证集→留出集表现衰减分析。
# - `rank1_cluster_diagnostics.parquet`：各案例排名第一和第十的夏普比率、两者之差、根据各折计算的标准误，以及夏普比率为正的折数。读者可据此判断各案例的选择有多稳定。文件名早于现用术语，由于下游笔记本按名称读取该文件，因此保留原名。
# - `measurement_quality.parquet`：各案例分别披露的指标（根据各折计算的标准误、第一名与第十名的差距、夏普比率为正的折数占比、留出集表现衰减）。这些证据逐项列出，供读者权衡，不合并为单一的可信度标签。
# - `variant_analysis.parquet`：各案例的所有模型变体及其 IC、夏普比率和夏普比率是否为正的标记，为 §20.3 关于变体空间密度的讨论提供依据。
# - `stage_attrition.json`：流程漏斗各阶段的通过数。
# - `all_synthesis.json`：按案例整理的综合摘要，供下游笔记本使用。
#
# 全文以测量为先：每个数值都读取自注册库，并有已知的不确定性（根据各折计算的标准误、领先配置簇的宽度）。下游笔记本对这些测量结果进行解读，不将它们简化为类别标签。
#
# **下一步**：参阅 [`02_feature_evaluation`](02_feature_evaluation.ipynb)，了解跨案例的特征评估，然后参阅 [`03_signal_quality`](03_signal_quality.ipynb)，了解 IC 的整体分布以及各模型族的比较结果。
