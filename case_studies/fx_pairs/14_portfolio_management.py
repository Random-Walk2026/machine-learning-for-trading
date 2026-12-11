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
# <a id="portfolio-allocation---fx-pairs"></a>
#
# # 投资组合配置：外汇货币对
#
# 基准回测对每个入选货币对持有等额头寸，用来回答模型排名是否值得交易。这种做法刻意把两个决定放在一起：持有哪些货币对来自模型，每个应持有多少则没有另行建模，因为等权相当于不作差别化选择。本笔记本拆开这两个决定，沿用基准已选定的持仓，只改变确定仓位大小的规则。
#
# 这样才有可能解释差异。如果一次运行同时改变资产配置器与信号，哪怕夏普改善，也无法知道功劳归谁。因此，预测、`top_k` 映射、成本模型和执行假设都从获胜基准直接沿用。本笔记本逐项验证：每个配置结果算出后，将其策略规格与对应基准逐个末端字段比较；配置字段以外的任何差异都是错误。如果不检查，“配置改善了夏普”的说法还会掺入其他碰巧随之变化的因素。
#
# 正式运行针对每个标签，晋级验证回测夏普最高的十个模型配置，每个配置带上其最佳检查点和信号映射。预览模式按确定性规则在缩减后的目录中选择，不会写入正式总体或候选集，以免缩减运行以正式名称发布不完整的网格。
#
# **学习目标**
#
# - 从不可变的等权候选集中选择配置。
# - 配置晋级到资产配置阶段时，保留已选检查点和信号映射。
# - 固定预测、信号、成本与执行条件，只改变资产配置。
# - 理解为什么参数扫描需要先声明预期结果集合，再计算其中任何一项。
#
# **书中位置**：第 17 章
#
# **先修条件**：`13_backtest`。

# %%
# 中文说明
# 从冻结的等权总体出发，运行外汇资产配置扫描。
"""Run the FX allocation sweep from the frozen equal-weight population."""

from collections.abc import Iterable
from copy import deepcopy
from typing import Any

import polars as pl
import yaml

from case_studies.research import (
    BacktestResult,
    CandidateSet,
    OfficialPopulation,
    Result,
    candidate_set_supersedes,
    open_study,
    plan_backtests,
    population_supersedes,
    research_name,
    reuse_disclosure,
    run_backtests,
    strategy_warmup_periods,
    superseded_members,
)
from case_studies.utils.backtest_presets import EngineBacktestConfig
from case_studies.utils.sweep_config import (
    get_allocators,
    get_top_n_predictions,
    top_n_cap,
)
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
SPLIT = "validation"
TOP_N_CONFIGS = 0
TOP_K = 0
TOP_N_PREDICTIONS = None
SEED = 42
RUN_SWEEP = True
FORCE_REBACKTEST = False
POPULATION_NAME = ""
BASELINE_POPULATION_NAME = None
# 登记表中的任何来源链都不包含 `e487eb0d75db`，而本笔记本用 `research_name` 构建发布名称，所以无法查询并判断该值已经失效，还是仍在等待首次发布。`"live"` 改为指定来源链，在运行时按该名称查询。
SUPERSEDES_ALLOCATION_BACKTESTS: str = "live"

# 候选集写入后即封存，如运行成员与已登记批次不同，就必须明确新批次替代哪个集合。15_risk_management 和 16_costs 已采用同样做法，并以拒绝写入消息给出的完整集合名为键。先通过 `candidate_set_supersedes` 解析，而不直接传给 `create`，因为干净克隆没有待替代的旧批次，`create` 会拒绝声称要替代旧批次的首版。
#
# `"live"` 指向来源链而非链中某一批次，因此不会再次过期。它所替换的 `77b9631c7f13`、`1c6a3826af9f`、`db7b24f2a58b` 三个哈希，并不存在于登记表当前保有的任何来源链中。三条链都是重置后从头开始，并非用新版本承接旧版本：每个当前链头的 `supersedes_hash` 均为 NULL，表明它是该名称下的第一代。先前记录曾提到成员变动：10a_dl_lstm 登记 lstm_h64 检查点后，等权基准由 1,452 个增至 1,572 个。如果只是这种变动，旧哈希应保存在链头的 `supersedes_hash` 中。那里没有它，可见这些哈希经历的是另一件事，旧值已经无法恢复。
#
# 若直接指定当前链头，只有在下一次负责冻结这些集合的笔记本运行之前才有效，因为 `create` 只接受链头，而每次发布链头都会变化。见 `case_studies.research.population.SUPERSEDES_LIVE`。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "fx_pairs:fwd_ret_1d:equal-weight-candidates": "live",
    "fx_pairs:fwd_ret_5d:equal-weight-candidates": "live",
    "fx_pairs:fwd_ret_21d:equal-weight-candidates": "live",
}

# %% [markdown]
# <a id="resolve-the-equal-weight-inputs"></a>
#
# ## 确定等权基准输入
#
# 正式执行读取基准笔记本冻结的那个确切总体。这里仅按其分标签候选集给出的表现排序。选择的单位是模型配置，配置晋级时会携带它的最佳检查点与信号映射。
#
# 这一步要读取冻结的总体，不要重建目录。看似省事的替代写法是自行从登记表查询完整验证预测，所得名单可能看上去完全正常，却不一定是当初计算基准所用的名单。若上游运行缩减过，实际涵盖的标签会少于目录。因此在本地重建输入，就只能按约定重现另一本笔记本的缩减过程；一旦约定发生偏差，比较的两侧就可能根本没有在同一集合上测量。
#
# 下方有一个过滤条件可能悄然出错，光看输出表完全发现不了。`identity_status ==
# "current"` 表示某行写入时的模式版本，无法说明生成这行的笔记本现在是否仍然发布它。模型笔记本重训后，被替代的批次依然完整保存在登记表中，并标记为当前有效。仅按那三列筛选，就会把旧批次带进扫描。每项回测都正常运行，每个夏普都计算正确，最后的表也看似完好，然而网格的一部分已经基于基准总体不再包含的预测。`superseded_members` 改为读取来源链，只有在那里才能查出退役批次。

# %%
set_global_seeds(SEED)
universe_symbols = yaml.safe_load(
    (get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text()
)["universe"]["symbols"]
n_assets = len(universe_symbols)
max_sleeve = n_assets // 2
if SPLIT != "validation":
    raise ValueError("allocation selection uses validation backtests")
if FORCE_REBACKTEST:
    raise ValueError("identical complete backtests are reused by identity")
if not RUN_SWEEP:
    raise ValueError("set RUN_SWEEP=True to execute the visible allocation request")

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
# 执行层级决定本次运行读写注册表中的哪个命名空间，缩减参数只决定本次运行覆盖该命名空间中的多大范围。此前，代码根据缩减参数推断执行层级，混淆了两者的作用，导致所有缩小范围的运行都去查找预览层级的预测。因此，当上游采用正式执行层级时，下游缩小范围后就一条记录也查不到。测试套件覆盖的正是这种情况。
include_preview = EXECUTION_TIER == "preview"


def _resolve_baseline_scope(output_scope: str, input_scope: str | None) -> str:
    return output_scope if input_scope is None else input_scope


def _scope_baseline_labels(
    baseline_labels: list[str], catalog_labels: list[str], population_name: str
) -> list[str]:
    # 中文说明
    # 将基准标签限定为本次运行目录中实际存在的标签。
    #
    # 局部运行可能只保留一个标签，这是单标签局部重跑的常见方式，但它仍读取包含所有标签的正式基准总体。正式路径上的集合相等检查刻意不适用于限定范围的运行。如果不在此筛选，调用者就会遍历目录里不存在的标签，先为它们各写一个候选集，再因查不到目录项而报基准错误，掩盖实际的标签不匹配。
    #
    # 未限定范围的运行按原样返回，因为相等检查已经确认两边的标签集合一致；再在这里缩减只会掩盖本应报告的分歧。
    """Restrict the baseline's labels to the ones this run's catalog actually holds.

    A scoped run may narrow the catalog to one label - the ordinary shape of a
    single-label partial re-run - while still reading the canonical baseline
    population, which carries every label. The equality guard on the canonical path
    deliberately does not apply to a scoped run, so without this the caller iterates
    labels the catalog does not hold: it writes a candidate set for each of them, and
    then the catalog lookup fails naming the baseline rather than the label mismatch
    that caused it.

    An unscoped run is returned unchanged, because there the equality guard has
    already established that the two label sets agree and narrowing here would hide a
    disagreement rather than report it.
    """
    if not population_name:
        return baseline_labels
    held = set(catalog_labels)
    scoped = [label for label in baseline_labels if label in held]
    if not scoped:
        raise RuntimeError(
            "the equal-weight baselines carry none of the catalog's labels: "
            f"baselines {baseline_labels}, catalog {sorted(held)}"
        )
    return scoped


baseline_population_name = _resolve_baseline_scope(POPULATION_NAME, BASELINE_POPULATION_NAME)

# 执行层级决定命名空间，正式运行可以合法地缩小覆盖范围。但缩减后的成员集合不同于完整正式总体，后者一经写入便不可变。此类运行必须用自己的名称发布，不能在正式名称下登记一份不完整的配置扫描快照。
if (
    (TOP_K or TOP_N_PREDICTIONS is not None or TOP_N_CONFIGS or LABEL)
    and not include_preview
    and not POPULATION_NAME
):
    raise ValueError(
        "this run narrows the allocation sweep, so it cannot publish the canonical "
        "population; pass POPULATION_NAME to give it its own"
    )
catalog = study.predictions.table(include_preview=include_preview).filter(
    (pl.col("identity_status") == "current")
    & (pl.col("split") == SPLIT)
    & pl.col("complete")
    & (pl.col("execution_tier") == ("preview" if include_preview else "canonical"))
)
# `identity_status` 只表示行写入时的模式版本，无法说明其生成者目前发布的是哪个批次。模型笔记本重训后，被取代的上一批次仍完整保留在登记表中，标记当前有效，所以仅按此项过滤会把已退役预测集带进扫描。`superseded_members` 查询来源链，参见 `13_backtest`，它在冻结基准总体前会剔除同一集合。`SUPERSEDES_ALLOCATION_BACKTESTS` 指明这次运行在当前发布名称下替代的快照，并按相同规则通过 `population_supersedes` 提供。在该名称首次发布之前，它为空；此后，上游重训若改变成员名单，登记表就会拒绝未指明旧快照的写入。原因统一见 `13_backtest`。
retired = superseded_members(study, member_kind="prediction")
if retired:
    catalog = catalog.filter(~pl.col("prediction_hash").is_in(list(retired)))
if LABEL:
    catalog = catalog.filter(pl.col("label") == LABEL)
if catalog.is_empty():
    raise RuntimeError("allocation resolved no complete prediction rows")


def _result_config(result: BacktestResult) -> tuple[str, str, str]:
    training = result.lineage()["training_spec"]
    return str(training["label"]), str(training["family"]), str(training["config_name"])


def _select_configuration_survivors(
    ranked_results: Iterable[BacktestResult], limit: int | None
) -> list[BacktestResult]:
    # 中文说明
    # 对每个不同的模型配置，保留其最佳基准结果。
    #
    # ``limit`` 是 ``sweep_config.top_n_cap`` 返回的上限，因此 ``None`` 表示保留所有不同配置。
    """Keep the best baseline result for each distinct model configuration.

    ``limit`` is the cap ``sweep_config.top_n_cap`` returns, so ``None`` keeps every distinct
    configuration.
    """
    survivors = []
    seen: set[tuple[str, str]] = set()
    for result in ranked_results:
        config = _result_config(result)[1:]
        if config in seen:
            continue
        survivors.append(result)
        seen.add(config)
        if len(survivors) == limit:
            break
    return survivors


def _baseline_top_k(result: BacktestResult) -> int:
    signal = result.spec()["strategy"]["signal"]
    if signal.get("method") != "equal_weight_top_k" or not isinstance(signal.get("top_k"), int):
        raise RuntimeError(f"baseline {result.hash} does not carry a valid top-k signal mapping")
    return int(signal["top_k"])


def _open_backtests(hashes: Iterable[str]) -> list[BacktestResult]:
    results = [Result.open(study, value, include_preview=include_preview) for value in hashes]
    if any(not isinstance(result, BacktestResult) for result in results):
        raise TypeError("the equal-weight population contains a non-backtest result")
    return [result for result in results if isinstance(result, BacktestResult)]


def _preview_baselines(rows: pl.DataFrame) -> list[BacktestResult]:
    # 中文说明
    # 读取 13_backtest 已登记的基准。
    #
    # 在这里重建标识，就意味着重新填写上游运行的 `top_k`。但两本笔记本可独立缩减：预览会为 13_backtest 提供自身的 `TOP_K`，却不会将其传给本笔记本，因此重建相当于猜别人的参数。猜错不会明确报告参数不一致，只会计算出一个从未写入的哈希并在查找时报错，甚至可能更糟，查到一条无关运行。下方正式分支已经从已发布总体读取成员；这里对预览登记表作同样的读取。
    """The baselines 13_backtest registered, read rather than reconstructed.

    Rebuilding the identity here meant restating the upstream run's `top_k`, and the two
    notebooks reduce independently: a preview gives 13_backtest its own `TOP_K` and says
    nothing to this one, so the reconstruction was a guess about someone else's
    parameters. A wrong guess does not report a disagreement - it computes a hash that
    was never written and fails looking for it, or worse, finds an unrelated run. The
    canonical branch below already reads its members from the published population; this
    is the same read against the preview registry.
    """
    registered = study.backtests.table(include_preview=True).filter(
        (pl.col("stage") == "signal")
        & (pl.col("execution_tier") == "preview")
        & pl.col("prediction_hash").is_in(rows.get_column("prediction_hash").implode())
        & (pl.col("identity_status") == "current")
        & pl.col("complete")
    )
    if registered.is_empty():
        raise RuntimeError(
            "no preview equal-weight baselines are registered for this prediction "
            "catalog; run 13_backtest at the same reduction before this notebook"
        )
    return _open_backtests(registered.get_column("backtest_hash").unique().sort())


if include_preview:
    baseline_results = _preview_baselines(catalog)
else:
    baseline_population = OfficialPopulation.one(
        study,
        name=research_name(
            CASE_STUDY_ID,
            "equal-weight-baselines",
            scope=baseline_population_name,
        ),
    )
    baseline_population.require_complete()
    baseline_results = _open_backtests(baseline_population.members)

if any(result.registry_record()["stage"] != "signal" for result in baseline_results):
    raise RuntimeError("the allocation input contains a non-baseline backtest")

# %% [markdown]
# <a id="advance-one-checkpoint-and-mapping-per-configuration"></a>
#
# ## 每个配置仅晋级一个检查点和一种映射
#
# 正式运行在每个标签内对全部基准结果排名。某个模型配置首次出现的结果，就是它按验证夏普选出的最佳检查点与信号映射。这项结果占用一个预设名额，也是该配置唯一晋级的成员。
#
# 去重后，十个名额在不同模型族之间才有可比性。每个配置的各个检查点、各种 `top_k` 映射都需接受回测，所以保存十个检查点的族会带十份相应结果参赛，保存两个检查点的族则只有两份。如果不去重就直接取前十名，大部分网格位置可能被最常保存检查点的模型族占去，资产配置比较实际衡量的是训练记录方式的差异。`_select_configuration_survivors` 对每个不同的 `(family, config_name)` 只保留最佳结果，删除其余项，使每个配置恰好占一个名额，并带着为它赢得名额的检查点晋级。
#
# 随配置传递的 `top_k` 一律从获胜结果自身的规格读取。正因如此，`TOP_K` 是检查项而非设置项：若缩减运行传入不同的值，就会报错，不能悄悄重做仓位映射。静默地改映射可能使持有的货币对也随之改变，而持仓对象正是本笔记本要固定的变量；即便做错，输出表仍会像一份有效回测。
#
# 候选集一经写入便封存。因此成员变化时，运行必须声明取代哪个批次，不能覆盖旧集合。选出这十个配置的排名本身就是已经发布的对象，后来的读者应能查到作出选择时的集合，而不只是现在的集合。

# %% tags=["results"]
# 有两个参数名都可以设置这个宽度。`TOP_N_CONFIGS` 是本笔记本早已有的参数；`TOP_N_PREDICTIONS` 是后来其他配置笔记本统一接受的覆盖参数。此前这里仅在上方缩减检查中读取后者，导致启动器即便传入它，运行虽然用自己的总体名发布，却仍按声明的原始宽度扫描，连 `Passed unknown parameter` 这样的未知参数提示也没有。现在两个名称都能设置宽度；若两者同时传入不同值，直接报错。
if TOP_N_CONFIGS and TOP_N_PREDICTIONS is not None and TOP_N_CONFIGS != TOP_N_PREDICTIONS:
    raise ValueError(
        f"TOP_N_CONFIGS={TOP_N_CONFIGS} and TOP_N_PREDICTIONS={TOP_N_PREDICTIONS} both set the "
        "allocation width and disagree; pass one"
    )
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = TOP_N_CONFIGS or get_top_n_predictions(CASE_STUDY_ID, "allocation")
top_n = TOP_N_PREDICTIONS
# 0 表示请求全部配置，也是本案例 setup.yaml 中 `top_n_predictions.signal` 的写法。`_select_configuration_survivors` 在 0 时本来就会取全部，因为追加成员后 `len(survivors) == limit` 不可能成立。下方的计数检查此前拿实际数与 `min(0, ...)` 比较，错误地报告选择不完整。
config_cap = top_n_cap(top_n)
selected_baselines: dict[str, list[BacktestResult]] = {}
candidate_sets: dict[str, CandidateSet] = {}

# 标签来自本次运行实际解析到的基准，不来自本笔记本自己的目录。缩减后的上游涵盖的标签比目录少，在这里重建标签清单意味着靠约定复制 13_backtest 的缩减方式，而直接读取登记总体本就是为了避免猜测。未限定范围时会发布正式名称，两侧必须精确一致。
baseline_labels = sorted({_result_config(result)[0] for result in baseline_results})
if not baseline_labels:
    raise RuntimeError("the equal-weight baselines carry no labels")
if not POPULATION_NAME and baseline_labels != sorted(catalog.get_column("label").unique()):
    raise RuntimeError(
        "the canonical baseline population does not cover every label in the catalog: "
        f"baselines {baseline_labels}, catalog {sorted(catalog.get_column('label').unique())}"
    )
baseline_labels = _scope_baseline_labels(
    baseline_labels, sorted(catalog.get_column("label").unique()), POPULATION_NAME
)

for label in baseline_labels:
    label_results = [result for result in baseline_results if _result_config(result)[0] == label]
    if include_preview:
        ranked_results = sorted(
            label_results,
            key=lambda result: (*_result_config(result)[1:], result.hash),
        )
    else:
        _set_name = research_name(
            CASE_STUDY_ID, f"{label}:equal-weight-candidates", scope=POPULATION_NAME
        )
        candidates = CandidateSet.create(
            study,
            name=_set_name,
            members=label_results,
            supersedes=candidate_set_supersedes(
                study, name=_set_name, declared=SUPERSEDES_CANDIDATE_SETS.get(_set_name)
            ),
        )
        candidate_sets[label] = candidates
        ranked_results = list(candidates.ranked_validation_sharpe())
        if any(not isinstance(result, BacktestResult) for result in ranked_results):
            raise TypeError("validation-Sharpe ranking returned a non-backtest result")
    selected_baselines[label] = _select_configuration_survivors(ranked_results, config_cap)
    available_configs = {_result_config(result)[1:] for result in label_results}
    expected_configs = (
        len(available_configs) if config_cap is None else min(config_cap, len(available_configs))
    )
    if len(selected_baselines[label]) != expected_configs:
        raise RuntimeError(f"configuration selection for {label} is incomplete")

baseline_predictions = {result.registry_record()["prediction_hash"] for result in baseline_results}
if not POPULATION_NAME:
    missing = set(catalog.get_column("prediction_hash")) - baseline_predictions
    if missing:
        raise RuntimeError(
            "the canonical baseline population does not cover every prediction in the "
            f"catalog: {len(missing)} uncovered"
        )
selected_rows = []
for label, survivors in selected_baselines.items():
    for baseline in survivors:
        prediction_hash = baseline.registry_record()["prediction_hash"]
        member = catalog.filter(pl.col("prediction_hash") == prediction_hash)
        if member.height != 1:
            raise RuntimeError(
                f"selected baseline {baseline.hash} resolved to {member.height} prediction rows"
            )
        selected_rows.append(member.with_columns(pl.lit(_baseline_top_k(baseline)).alias("top_k")))

selected = pl.concat(selected_rows).unique(subset=["prediction_hash"], maintain_order=True)
if selected.get_column("prediction_hash").n_unique() != selected.height:
    raise RuntimeError("allocation input contains duplicate prediction identities")
selected.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "top_k",
    "prediction_hash",
).sort("label", "family", "config_name", "checkpoint_value")

# %% [markdown]
# <a id="plan-and-freeze-the-allocation-grid"></a>
#
# ## 规划并冻结资产配置网格
#
# 每项请求只改变配置器。选中的预测和 `top_k` 映射从获胜基准直接传到统一的回测入口。正式运行在写入第一项配置结果之前，先冻结所有预期标识。
#
# 先冻结使发布的总体成为事先可检验的声明。没有一项回测启动前，所有预期标识就已算好并记录，因而成员由请求决定。如果某配置执行失败，它的名额会空着，`require_complete` 也会拒绝这个总体；它不会悄然消失，留下一个虽然较小却看似完整的网格。如果先收集所有恰好完成的运行再发布，成员资格就会取决于哪些运行碰巧成功。这也是一种选择，却既无人有意作出，事后也无从看见。
#
# 对 `planned_hashes` 的重复检查用于防范同一问题更隐蔽的版本。若两项资产配置请求只在标识以外的字段不同，就会归并成同一哈希，网格中独立回测的数量少于上方计划表列出的数量。此时不会报错：第二次请求会发现第一次的结果已经登记且完整，便直接返回，并被摘要再次计数。把计划中的哈希列表与其去重集合对照，才能将这种自我重复变成明确错误。
#
# 多空账户有特定的单侧持仓上限。当 `top_k` 为 *k* 时，需要做多 *k* 个货币对、做空 *k* 个货币对，总计需要 `2k` 个互不相同的货币对，所以单侧不能超过投资范围的一半。超出上限，策略请求的组合就不可能实际持有，但回测仍可能生成一条收益序列，描述的是策略从未有机会持有的仓位组合。

# %%
allocators = get_allocators(CASE_STUDY_ID)
if not allocators or any(config.get("method") == "equal_weight" for config in allocators):
    raise RuntimeError("allocation methods must be non-empty and exclude the equal-weight baseline")

jobs: list[dict[str, Any]] = []
if TOP_K and selected.filter(pl.col("top_k") != TOP_K).height:
    raise RuntimeError("TOP_K differs from the mapping selected by the upstream baseline")
for label, top_k in selected.select("label", "top_k").unique().sort("label", "top_k").iter_rows():
    rows = selected.filter((pl.col("label") == label) & (pl.col("top_k") == top_k)).drop("top_k")
    if top_k > max_sleeve:
        raise RuntimeError(
            f"selected top_k {top_k} exceeds the {max_sleeve}-pair sleeve ceiling for a "
            f"long-short account on {n_assets} pairs"
        )
    for allocation in allocators:
        jobs.append(
            {
                "label": label,
                "top_k": top_k,
                "allocation": allocation,
                "predictions": rows,
                "expected": rows.height,
            }
        )

pl.DataFrame(
    [
        {
            "label": job["label"],
            "top_k": job["top_k"],
            "allocator": job["allocation"]["method"],
            "prediction_sets": job["expected"],
        }
        for job in jobs
    ]
)

# %% tags=["results"]
planned_hashes = []
for job in jobs:
    plan = plan_backtests(
        study,
        predictions=job["predictions"],
        signal={"method": "equal_weight_top_k", "top_k": job["top_k"]},
        allocation=job["allocation"],
        chapter="17",
    )
    if len(plan.members) != job["expected"]:
        raise RuntimeError("an allocation plan omitted a selected prediction")
    planned_hashes.extend(plan.expected_hashes)
if len(planned_hashes) != len(set(planned_hashes)):
    raise RuntimeError("two planned allocation requests collapse to the same identity")

allocation_population = None
if not include_preview:
    allocations_name = research_name(CASE_STUDY_ID, "allocation-backtests", scope=POPULATION_NAME)
    allocation_population = OfficialPopulation.create(
        study,
        name=allocations_name,
        member_kind="backtest",
        members=planned_hashes,
        supersedes=population_supersedes(
            study, name=allocations_name, declared=SUPERSEDES_ALLOCATION_BACKTESTS
        ),
    )
    # 显示文字：已冻结的预期资产配置总体：`{allocation_population.hash}`
    print(f"Frozen expected allocation population: {allocation_population.hash}")

# %% [markdown]
# <a id="execute-the-frozen-allocation-grid-then-validate-what-was-frozen"></a>
#
# ## 执行冻结的配置网格，随后核验冻结内容
#
# 在填充总体的单元中直接核验，两者本是一件事的两个部分。首个成员运行前就已记录预期集合，`require_complete` 将这份声明变为正式发布的结果。
#
# 当标识已登记且结果完整，执行器会直接返回已有结果而不重复计算。因此重跑成本较低，但如果不分开统计，摘要也会产生歧义。全部重算与全部复用最终会得到同一总体和相同总数，所以下方区分实际运行与从登记表直接返回的数量。
#
# 每项配置结果都要与同源基准对照，核实比较条件确实受控。按同一方法提取两边的策略规格，逐个末端字段比较。只要差异出现在非配置字段的路径上，就有配置器之外的条件发生了变化。错误信息会给出差异路径及双方数值，既告诉读者比较失效，也指出失效之处。收益、夏普、换手本身不会揭示这个问题：若在改配置器的同时也改了信号，仍会得到一份计算正确、行数据看似正常的回测，只不过回测的是另一项策略。

# %% tags=["results"]
# 除非分别计数，全部重算与完全复用两种扫描会打印同样的摘要。对于标识已登记且完整的成员，`run_backtests` 会直接返回结果以避免重复运行，重跑因而负担得起。但只看总体成员数，无法知道本次到底做了多少计算。
#
# 运行器知道各成员的结果从何而来，会在 `execution.diagnostics` 中逐项以 `status` 记录为“reused”（已复用）或“completed”（已完成）。改用登记哈希比对会双向出错：已登记但不完整的回测也在哈希集合内，重算后会误报复用；而预览重跑所读的表默认排除预览行，又会把所有复用的成员都报成重新计算。
run_status: list[str] = []
allocation_results = []
for job in jobs:
    execution = run_backtests(
        study,
        predictions=job["predictions"],
        signal={"method": "equal_weight_top_k", "top_k": job["top_k"]},
        allocation=job["allocation"],
        chapter="17",
    )
    if len(execution.results) != job["expected"]:
        raise RuntimeError("an allocation member disappeared during execution")
    allocation_results.extend(execution.results)
    run_status.extend(entry["status"] for entry in execution.diagnostics)

expected_count = sum(job["expected"] for job in jobs)
if len(allocation_results) != expected_count:
    raise RuntimeError(
        f"expected {expected_count} allocation runs, found {len(allocation_results)}"
    )
if {result.hash for result in allocation_results} != set(planned_hashes):
    raise RuntimeError("completed allocation identities differ from the frozen plan")
if any(
    not result.complete or result.registry_record()["stage"] != "allocation"
    for result in allocation_results
):
    raise RuntimeError("the allocation population is incomplete or misclassified")

served = run_status.count("reused")
# 显示文字：资产配置回测：`{reuse_disclosure(len(allocation_results) - served, served)}`，总体中共 `{len(allocation_results)}` 项
print(
    f"Allocation backtests: {reuse_disclosure(len(allocation_results) - served, served)}, "
    f"{len(allocation_results)} in the population"
)


def _leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    # 中文说明
    # 将嵌套规格展开为以点号分隔的路径，便于在不匹配时指出具体字段。
    """Flatten a nested spec to dotted paths so a mismatch can name what moved."""
    if isinstance(value, dict):
        flat: dict[str, Any] = {}
        for key, item in value.items():
            flat.update(_leaves(item, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    return {prefix: value}


def _non_allocation_projection(spec: dict[str, Any], *, drop_prices: bool) -> dict[str, Any]:
    projected = deepcopy(spec)
    projected.pop("chapter", None)
    projected.pop("_runtime_backtest_config", None)
    projected.get("strategy", {}).pop("allocation", None)
    metadata = projected.get("backtest_config", {}).get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("chapter", None)
        # 这是绝对文件路径，`_HASH_EXCLUDED_METADATA` 已因此将它排除在标识哈希之外。在此比较它，会导致笔记本拒绝所有在其他检出目录中生成的同源变体，即使实际配置与父策略一致。
        metadata.pop("preset_path", None)
    if drop_prices:
        projected.get("input_identity", {}).pop("prices", None)
    # 基准由登记它时的引擎版本序列化，配置结果则由当前安装的版本序列化。因此 `BacktestConfig` 后来增添的字段可能一侧有而另一侧没有，双方描述的仍是同一策略。`ml4t-backtest` 从 0.1.3 到 0.1.6 新增 `account.lock_notional_update_mode` 和 `position_sizing.share_rounding`，将两个原先隐含的默认值显式写入模式。2026-09-14 核查九份登记表后发现，排行榜上唯一出现差异的那对运行，恰好只差这两个字段，夏普比率则相同。所有 fx_pairs 信号行均早于字段新增，所以 2026-09-12 以后计算的所有配置行都被此检查误报为策略字段发生了变化。
    #
    # 将双方都通过当前安装的模式反序列化后再序列化，就能使用统一字段体系，判断本笔记本实际构造了什么，不必受参照行的写入引擎版本影响；下次增加字段也无需点名。`16_costs.py` 与 `19_strategy_analysis.py` 已针对同样两个字段这样处理，唯独这里提取比较字段时曾有遗漏。`ensure_backtest_spec` 有意不做往返转换，因为那里的结果用于计算哈希，丢弃未知键就会改变标识；这里的结果只用于比较，随后即丢弃。还需将元数据合并回序列化视图，因为数据类使用固定模式，会丢掉不认识的键。
    config = projected.get("backtest_config", {})
    if EngineBacktestConfig is not None and config:
        original_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        rebuilt = EngineBacktestConfig.from_dict(config).to_dict()
        rebuilt_metadata = dict(rebuilt.get("metadata") or {})
        rebuilt_metadata.update(original_metadata)
        rebuilt["metadata"] = rebuilt_metadata
        projected["backtest_config"] = rebuilt
    return projected


for result in allocation_results:
    prediction_hash = result.registry_record()["prediction_hash"]
    signal = result.spec()["strategy"]["signal"]
    siblings = [
        baseline
        for baseline in baseline_results
        if baseline.registry_record()["prediction_hash"] == prediction_hash
        and baseline.spec()["strategy"]["signal"] == signal
    ]
    if len(siblings) != 1:
        raise RuntimeError(
            f"allocation {result.hash} resolved to {len(siblings)} equal-weight siblings"
        )
    # input_identity.prices 取决于配置方式。基于矩估计的配置器会声明预热期，load_backtest_prices_for 允许多读取相应期数的前置数据，因此返回价格表的摘要与等权基准不同。这是设计使然：额外的前置数据只供滚动窗口使用，不纳入收益汇总。
    #
    # 根据资产配置只作一次决定，再将同一决定应用于双方。若分别按各自规格中的配置来处理，就可能从配置侧提取结果中删除该键，却在基准侧保留。这样双方会因键是否存在而不匹配，与键值无关；原本为了公平的步骤反而制造了不一致。
    #
    # 如果配置器未声明预热期，两边读取相同窗口。这时摘要能真正检查配置器是否改变了价格输入。
    drop_prices = bool(
        strategy_warmup_periods({"allocation": result.spec()["strategy"].get("allocation")})
        if result.spec()["strategy"].get("allocation")
        else 0
    )
    allocation_projection = _non_allocation_projection(result.spec(), drop_prices=drop_prices)
    baseline_projection = _non_allocation_projection(siblings[0].spec(), drop_prices=drop_prices)
    if allocation_projection != baseline_projection:
        # 列出字段名，才能从检查进一步做到诊断。提取出的内容带有嵌套结构，所以先展开，再比较末端字段；只报告实际不一致的路径。
        divergent = sorted(
            path
            for path in set(_leaves(allocation_projection)) | set(_leaves(baseline_projection))
            if _leaves(allocation_projection).get(path) != _leaves(baseline_projection).get(path)
        )
        raise RuntimeError(
            f"allocation {result.hash} changed a non-allocation strategy field against "
            f"baseline {siblings[0].hash}: "
            + "; ".join(
                f"{path}: baseline={_leaves(baseline_projection).get(path)!r} "
                f"allocation={_leaves(allocation_projection).get(path)!r}"
                for path in divergent
            )
        )

if not include_preview:
    if allocation_population is None:
        raise RuntimeError("the canonical allocation population was not frozen before execution")
    allocation_population.require_complete()
    # 显示文字：正式资产配置总体：`{allocation_population.hash}`
    print(f"Official allocation population: {allocation_population.hash}")
else:
    # 显示文字：预览资产配置结果排除在正式总体和候选集之外。
    print("Preview allocation results remain outside official populations and candidate sets.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 对每个标签，在固定的等权候选集中按验证夏普排名。
# - 每个晋级配置保留其最佳基准检查点与信号映射。
# - 缩减预览仍使用同一回测引擎，却不会进入正式总体。
# - 每个配置占一个名额，避免检查点较多的模型族挤占其他族的名额。否则比较的是保存检查点的习惯。
# - 任何成员运行之前便写下预期总体，所以配置若失败，会留下缺口，不会让整个网格悄然缩小。
# - 每项资产配置结果都与其同源基准逐字段核查。同时改变配置器和其他条件，仍会生成对另一项策略有效的回测，本笔记本的数值输出看起来不会有错。
#
# 这一阶段无法说明看起来更好的配置器在样本外是否依然更好。所有结果都在验证期测量，而上面的排名恰好使用同一批数据。因此，以微弱优势胜出的配置器，部分原因可能只是恰好适应该时期的协方差结构。这要留到流程后面，用一次留出评估来检验。
