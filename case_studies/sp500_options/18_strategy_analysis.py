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
# <a id="sp-500-options---strategy-analysis"></a>
#
# # 标普 500 期权：策略分析
#
# 本笔记本根据标普 500 期权持有到期（HTM）跨式策略的案例回测登记库，对策略作出案例层面的评估。§1 会从登记库解析并打印承担该策略的配置。候选网格每次重建，选中的配置都可能改变；写死在正文中的名字只能保证在下次重建之前有效。固定下来的是选择规则：先限定在流动性标的池，再按验证表现为候选排序，整个过程不查阅留出集。所有 `ret_to_expiry` 回测都经由按批次逐日盯市的 HTM 引擎（`_run_htm_daily_mtm`）：在每个以周五为周末的交易周最后一个可交易日入场，标的 delta 突破阈值时对冲，到期按内在价值结算。各腿成本均计入，包括入场期权价差、实际调整对冲的各交易日的标的价差；只有合约报价链在到期前结束时，才产生平仓期权交易。各指标均随附分块自助法 95% 置信区间。留出集配对比较必须由 `backtest_paired_metrics` 产生，之后才能报告。跨案例比较留到第 20 章。
#
# **学习目标**
#
# - 解读计及不确定性的期权回测指标：在 HTM 框架下逐腿计入全部摩擦后，夏普比率和 IC 的区间都跨零，信号在统计上与零效应相容。
# - 给出留出期衰减的读数，以及同一窗口内与等权（EW）基准的比较，避免把比较写成冠军、胜者或最终裁决。
#
# **书中对应内容**：第 20 章 §20.1。在跨案例综合分析中，sp500_options 用于说明“成本模型是否有效”。
#
# **前置步骤**：完成案例流水线直至 [`17_holdout_backtest`](17_holdout_backtest.ipynb)，该笔记本登记本分析最后要检视的留出结果。
#
# **范围**：不训练模型，也不重新回测。这里会写入随后要读取的两张派生表，即 `backtest_paired_metrics` 与 `cohort_metrics`。案例自身应能产生其笔记本报告的全部内容，过去这两张表却只由第 20 章的综合分析生成。两表都基于本笔记本提名的候选集合和已登记回测计算，以替换方式更新；若所选配置改变，旧记录就不会仍像当前结果那样留在表中。

# %%
# 中文说明
# 标普 500 期权：策略分析。
"""S&P 500 Options - Strategy Analysis."""

# ruff: noqa: E402, I001

import json
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# ml4t.diagnostic 会加载 cudart；必须先导入 torch，才能优先用它随附的运行时解析符号。导入仅为触发此副作用，ruff 无法识别；没有 noqa，清理未用导入时便会将它删除，随后笔记本会在加载 cudart 时失败。
import torch  # noqa: F401
import yaml


from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.integration import (
    BacktestReportMetadata,
    generate_tearsheet_from_run_artifacts,
)

# %% [markdown]
# 载入本笔记本需要的登记库读取及报告辅助函数。

# %%
from case_studies.research import CandidateSet, OfficialPopulation, Study
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.benchmark import load_benchmark_metrics, load_benchmark_returns
from case_studies.utils.cohort_metrics import compute_and_register
from case_studies.utils.cohort_reporting import cohort_metric_attribution, reportable_pbo
from case_studies.utils.paired_metrics import populate_paired_metrics, rung_for
from case_studies.utils.uncertainty import (
    ENTIRE_REGISTRY,
    annualize_per_period_sharpe_fields,
    cohort_member_digest,
)
from case_studies.utils.factor_attribution import (
    compute_bootstrap_ci,
    load_factor_data,
    plot_attribution_waterfall,
    run_factor_regression,
)
from case_studies.utils.registry import (
    load_backtest_fold_metrics,
    load_backtest_metrics,
    load_paired_metrics,
)
from case_studies.utils.strategy_analysis import (
    ci_status,
    compute_operating_profile,
    fmt_gate,
    gate1_validation_sharpe_geq_zero,
    gate2_holdout_diff_not_excludes_zero_negatively,
    gate_passes,
    plot_equity_drawdown,
    resolve_solvent_carrier,
    write_strategy_assessment,
)
from utils.paths import get_case_study_dir, get_output_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %%
CASE_STUDY = "sp500_options"
# `12_backtest` 发布的不可变网格；下方 DSR 按网格中的成员调整选择偏差。
BASELINE_POPULATION = "sp500-options-baseline-validation-v1"
# `13_portfolio_management` 发布的提名集合；最终选定的配置必须来自其中。
STRATEGY_CANDIDATES = "sp500-options-strategy-candidates-v1"
PRIMARY_LABEL = "ret_to_expiry"  # 已登记的 HTM 策略标签（附录 A）
PERIODS_PER_YEAR = 252
CASE_DIR = get_case_study_dir(CASE_STUDY)
OUTPUT_DIR = get_output_dir(20, CASE_STUDY)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

explorer = BacktestExplorer(CASE_STUDY)
_selection_study = Study.open(CASE_STUDY)
print(explorer)

# %% [markdown]
# 统一整本笔记本中点估计和置信区间的显示格式。


# %%
def _fmt_ci(point: float | None, lo: float | None, hi: float | None, fmt: str = ".3f") -> str:
    if point is None:
        return "-"
    p = format(point, fmt)
    if lo is None or hi is None:
        return f"{p} [-, -]"
    return f"{p} [{format(lo, fmt)}, {format(hi, fmt)}]"


# %% [markdown]
# 设置标量指标的显示格式，同时保留缺失值。


# %%
def _fmt(val: float | None, fmt: str = ".4f") -> str:
    return "-" if val is None else format(val, fmt)


# %% [markdown]
# <a id="1-handoff-from-model-analysis"></a>
#
# ## §1 承接模型分析
#
# 策略阶段沿用卖出跨式组合并持有到期的流程：每周按 `ret_to_expiry` 的截面排名取前 k 个入场，每日用标的资产对冲 delta，持有到期。逐腿计入开仓期权价差和每日对冲标的价差；仅当合约报价链在到期日前结束时产生期权平仓交易。下方从登记库解析相应模型族、配置和配置器，并连同其标识一起打印。流动性标的池限制（`UNIVERSE_RESTRICTIONS`）将夏普比率较高的完整标的池记录排除在第 1 名配置之外；实际部署始终使用流动性子集，可与其留出回放在可比范围内合并分析。在唯一一次留出评估之前就已固定选定配置。上游预测 IC 和下游策略夏普比率在统计上都与零相容，两项指标并未背离：验证窗口未能在 `ret_to_expiry` 上识别出优势。`LABEL_RESTRICTIONS` 排除了四种诊断用 `fwd_ret_*` 变体，使它们不参与第 1 名配置的排名；在 2026-05-17 的网格清理中，相应记录也已从登记库中完全移除。这里能作为已登记第 1 名策略依据的唯一标签，是在 HTM 成本核算下使用的 `ret_to_expiry`。

# %%
# 排名第一的是在 ret_to_expiry 上登记的 HTM 策略。读取登记库时动态应用 LABEL_RESTRICTIONS，剔除残存的诊断标签变体（fwd_ret_5d/_10d/_dh_*），再跨阶段查找首选记录。这些标签采用按名义本金基点核算成本时会夸大夏普比率，不能作为正式 HTM 策略的依据。验证和留出记录共用一个 training_hash；笔记本读取这些行，不会重算。
#
# 先确定并传入被提名的候选，再进行排名。对于采用保形分支的情形，事前限定候选与事后检查排名第一者属于候选集是两种不同的检验。按共同时间支撑集重新排名时，只保留所有序列共有的时间戳。因此即使某条记录不可能胜出，它也会决定时间交集延伸多远，从而影响哪个合格候选居首。事后成员检查虽然能通过，答案却可能已被本来没有资格的记录改变。
_candidate_hashes = frozenset(CandidateSet.one(_selection_study, name=STRATEGY_CANDIDATES).members)
# 调用 `resolve_solvent_carrier`，不只解析谱系。该函数使用相同的选择规则，并额外拒绝组合权益曾降为零的配置，因为此后计算的夏普比率基于已经不存在的余额。
_lineage = resolve_solvent_carrier(CASE_STUDY, admitted=_candidate_hashes)
TOP_HASH = _lineage["val_backtest_hash"]
TOP_PHASH = _lineage["val_prediction_hash"]
HO_HASH = _lineage["holdout_backtest_hash"]
HO_PHASH = _lineage["holdout_prediction_hash"]
RANK1_FAMILY = _lineage["family"]
RANK1_CONFIG = _lineage["config_name"]
assert _lineage["label"] == PRIMARY_LABEL, (
    f"Canonical rank-1 label {_lineage['label']!r} != PRIMARY_LABEL "
    f"{PRIMARY_LABEL!r} - LABEL_RESTRICTIONS misconfigured?"
)
assert HO_HASH is not None, (
    "No holdout backtest for the canonical val rank-1. Run "
    "16_holdout_predictions and 17_holdout_backtest, which refit the selected configuration over the "
    "holdout interval and register the result under a training identity of its own. Do not "
    "reach for 20_strategy_synthesis/holdout.py::generate_holdout: it registers its "
    "predictions under the VALIDATION training identity, so what it produces is a "
    "validation-fitted model scored on the holdout window, which is the one thing the "
    "holdout exists to rule out."
)
# 排名前就限定了候选范围，因而范围外记录不会导致此检查失败。仍保留检查，是因为代价很小，也明确告诉读者下方发布的配置确实属于 `13_portfolio_management` 冻结的提名集合，而非登记库中碰巧排名第一的任意一行。
if TOP_HASH not in _candidate_hashes:
    raise RuntimeError(
        f"Canonical rank-1 {TOP_HASH} is not a member of {STRATEGY_CANDIDATES} "
        f"({len(_candidate_hashes)} nominees), so the selected configuration was ranked from outside the "
        "set this case study nominated"
    )

# 一次解析所有提名回测背后的预测集，下方凡是取候选组或第一名，都使用这些预测集。两个问题针对的都是案例声明的搜索空间，但登记库还包括已经退役的版本、第 18 章成本阶梯为对照保留的完整标的池结果，以及本笔记本不报告的其他标签。只限定标的池，三类额外记录都可能被留下；若将它们混入候选组，其第一名和应做的选择偏差调整都会与当前报告的搜索不同。
_db = CASE_DIR / "run_log" / "registry.db"
with sqlite3.connect(str(_db)) as _con:
    _CANDIDATE_PREDICTIONS = tuple(
        sorted(
            row[0]
            for row in _con.execute(
                "SELECT DISTINCT prediction_hash FROM backtest_runs WHERE backtest_hash IN "
                f"({','.join('?' * len(_candidate_hashes))})",
                sorted(_candidate_hashes),
            )
        )
    )
if not _CANDIDATE_PREDICTIONS:
    raise RuntimeError(
        f"{STRATEGY_CANDIDATES} names {len(_candidate_hashes)} backtests and none of them is "
        "in backtest_runs, so the nominated search cannot be resolved to a prediction "
        "population"
    )
# 显示文字：提名的搜索范围：`{len(_CANDIDATE_PREDICTIONS)}` 个预测集，共 `{len(_candidate_hashes)}` 次回测
print(
    f"Nominated search: {len(_candidate_hashes)} backtests over {len(_CANDIDATE_PREDICTIONS)} prediction sets"
)

# %% [markdown]
# <a id="the-paired-rows-this-notebook-reads-built-here-rather-than-assumed"></a>
#
# ### 在此建立本笔记本要读取的配对记录
#
# §6 读取以留出回测为键的两类 `backtest_paired_metrics` 记录。如果依赖仅由 `20_strategy_synthesis/01_aggregate_synthesis.py` 写入的数据，一旦登记库被重置或所选配置变动，记录就可能不存在，或指向已经失效的留出哈希。届时笔记本只能停止，让读者去其他地方补齐案例。案例自己的流水线应能生成自己的各篇笔记本要报告的所有内容。
#
# `populate_paired_metrics` 也是第 20 章调用的生成函数。这里给它传入本笔记本采用的选择结果，即谱系解析器确定的配置以及案例指定的成本阶梯层级。限定层级很重要：第 1 层（中间价到中间价、以基点计成本）与第 2 层（完整标的池 HTM）都具有 `universe_filter="full"`，如果只按标的池排序，两者都有可能冒充真正部署的流动性配置。
#
# `replace_all` 令调用产生当前快照。登记按 `(challenger_hash,
# benchmark_hash)` 键执行新增或更新，因此能添加当前配置的记录，却不会自动删除被取代的原配置。原记录指向的哈希已不是当前留出回测，但在表中仍会像有效记录一样存在。此案例只选一个标签、一个层级，故本次写入涵盖此处应有的全部记录；只有在这个条件下，按该快照裁剪才正确。

# %%
# 相邻的 `cohort_metrics` 表也有同样问题：本笔记本读取跨模型族基准候选组及据此计算的折减夏普比率，过去只有第 20 章会写入二者。`compute_and_register` 就是其生成函数，会刷新整张表，同时剔除第一名回测已不在库中的候选组。生成时也传入标的池限制：为第 18 章成本阶梯保留的完整标的池记录不能混入用于调整选定配置选择偏差的候选组。
_cohort_counts = compute_and_register(
    CASE_STUDY,
    universe_filter=rung_for(CASE_STUDY)["universe_filter"],
    prediction_hashes=_CANDIDATE_PREDICTIONS,
    verbose=False,
)
# 显示文字：cohort_metrics：共 `{sum((v for (k, v) in _cohort_counts.items() if k not in ('errors', 'dangling_pruned')))}` 行，涵盖 `{sorted((k for k in _cohort_counts if k not in ('errors', 'dangling_pruned')))}`；清除 `{_cohort_counts['dangling_pruned']}` 条悬空记录，`{_cohort_counts['errors']}` 个错误
print(
    f"cohort_metrics: {sum(v for k, v in _cohort_counts.items() if k not in ('errors', 'dangling_pruned'))} "
    f"rows across {sorted(k for k in _cohort_counts if k not in ('errors', 'dangling_pruned'))}"
    f", {_cohort_counts['dangling_pruned']} dangling pruned, {_cohort_counts['errors']} errors"
)

# %%
_paired_rows = populate_paired_metrics(
    CASE_STUDY,
    explorer,
    label_restriction=frozenset({PRIMARY_LABEL}),
    rung=rung_for(CASE_STUDY),
    carrier=_lineage,
    # 上方候选组调用的范围限定为 `_CANDIDATE_PREDICTIONS`，而本次配对从所有已登记预测集中选取。这个不一致早在必须明示范围之前便已存在；缩小范围会改变已发布的数字，因此是否改动是另一项独立决定。
    prediction_hashes=ENTIRE_REGISTRY,
    periods_per_year=PERIODS_PER_YEAR,
    replace_all=True,
    verbose=False,
)
_written = [row for row in _paired_rows if "skip" not in row]
# 显示文字：backtest_paired_metrics：写入 `{len(_written)}` 对，尝试 `{len(_paired_rows)}` 对
print(f"backtest_paired_metrics: {len(_written)} pairs written, {len(_paired_rows)} attempted")
for _row in _paired_rows:
    if "skip" in _row:
        print(f"  skipped {_row.get('benchmark_kind', '?')}: {_row['skip']}")

# %% [markdown]
# 直接从登记库解析选定配置的预测指标及登记的策略规范。

# %%
with sqlite3.connect(str(_db)) as _con:
    _row = _con.execute(
        "SELECT ic_mean_daily, ic_ci_lo, ic_ci_hi, ic_t_hac, ic_p_hac, ic_n_days, "
        "ic_hac_lag, ic_pct_positive "
        "FROM prediction_metrics WHERE prediction_hash = ?",
        (TOP_PHASH,),
    ).fetchone()
    # 从排名第一的回测规范解析 universe_filter 及配置器。universe_filter 编码 O'Donovan 与 Yu（2024）成本缓解阶梯的层级：“full”为第 2 层（整个截面），“liquid”为第 3 层（流动性子集）。筛选条件缺失或为 null 表示首选项使用完整截面、未筛选流动性，即第 2 层，因此这里统一为“full”。第 20 章使用方按 {"full","liquid"} 筛选，切勿输出会被它们默默跳过的 null 或哨兵值。
    _spec_row = _con.execute(
        "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?",
        (TOP_HASH,),
    ).fetchone()
    if _spec_row is None or _spec_row[0] is None:
        raise RuntimeError(
            f"spec_json missing in backtest_runs for rank-1 {TOP_HASH}; "
            "cannot resolve allocator / universe_filter."
        )
    _spec = json.loads(_spec_row[0])
    UNIVERSE_FILTER = _spec.get("strategy", {}).get("signal", {}).get("universe_filter") or "full"
    CASCADE_RUNG = {"full": 2, "liquid": 3}[UNIVERSE_FILTER]
    ALLOCATOR_METHOD = _spec.get("strategy", {}).get("allocation", {}).get("method")
    # 与旁边的配置器一样，从记录中读取入场方案，因为它是选定配置自身定义的一部分。下方三个调用点过去曾将其写成常量，只在当时对照过那一天选中的配置。
    SIGNAL_METHOD = _spec.get("strategy", {}).get("signal", {}).get("method")
    TOP_K = _spec.get("strategy", {}).get("signal", {}).get("top_k")
    if not SIGNAL_METHOD or TOP_K is None:
        raise RuntimeError(
            "rank-1 spec declares no strategy.signal method or top_k; "
            "the selected configuration's entry scheme cannot be reported"
        )

# %% [markdown]
# 分别查询跨模型族的选择候选组以及范围较窄的族内候选组，使 DSR 和 PBO 各自归属正确。

# %%
_cohort_select = (
    "SELECT k_variants, dsr_raw, dsr_raw_pvalue, dsr_mp, dsr_mp_pvalue, "
    "dsr_er, dsr_er_pvalue, expected_max_sharpe_raw, "
    "expected_max_sharpe_mp, expected_max_sharpe_er, min_trl_periods_raw, "
    "min_trl_periods_mp, min_trl_periods_er, cm.pbo, cm.leader_hash, "
    "cm.pbo_n_combinations, cm.pbo_n_folds, t.config_name, cm.member_digest "
    "FROM cohort_metrics cm "
    "JOIN backtest_runs b ON b.backtest_hash = cm.leader_hash "
    "JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash "
    "JOIN training_runs t ON t.training_hash = p.training_hash "
)
with sqlite3.connect(str(_db)) as _con:
    _search_row = _con.execute(
        _cohort_select + "WHERE cm.cohort_type='stagelabel' AND cm.stage=? AND cm.label=? "
        "AND cm.family IS NULL",
        (_lineage["val_stage"], PRIMARY_LABEL),
    ).fetchone()
    _family_row = _con.execute(
        _cohort_select
        + "WHERE cm.cohort_type='family' AND cm.stage=? AND cm.label=? AND cm.family=?",
        (_lineage["val_stage"], PRIMARY_LABEL, RANK1_FAMILY),
    ).fetchone()

# %% [markdown]
# 将一条候选组记录规范化为下方报告单元使用的具名字段。


# %%
def _cohort_payload(row: tuple | None) -> dict | None:
    return (
        {
            "k_variants": row[0],
            "dsr_raw": row[1],
            "dsr_raw_pvalue": row[2],
            "dsr_mp": row[3],
            "dsr_mp_pvalue": row[4],
            "dsr_er": row[5],
            "dsr_er_pvalue": row[6],
            "expected_max_sharpe_raw": row[7],
            "expected_max_sharpe_mp": row[8],
            "expected_max_sharpe_er": row[9],
            "min_trl_periods_raw": row[10],
            "min_trl_periods_mp": row[11],
            "min_trl_periods_er": row[12],
            "pbo": row[13],
            "leader_hash": row[14],
            "pbo_n_combinations": row[15],
            "pbo_n_folds": row[16],
            "leader_config_name": row[17],
            "member_digest": row[18],
        }
        if row is not None
        else None
    )


# %% [markdown]
# 在展示整个搜索范围的不确定性之前，确保指标严格归属相应候选组。

# %%
SEARCH_COHORT = _cohort_payload(_search_row)
FAMILY_COHORT = _cohort_payload(_family_row)
if SEARCH_COHORT is None:
    raise RuntimeError("Missing cross-family baseline cohort metrics")
SEARCH_ATTRIBUTION = cohort_metric_attribution(SEARCH_COHORT, TOP_HASH)
# 候选组取自选定配置所属的阶段，因此它列出的第一名必须是该阶段的第一名。此前，查询第一名时用的是 `stage="signal"`，提取候选组时用的却是 `_lineage["val_stage"]`。只有当选定配置碰巧是基准记录时，这两个阶段才一致。当前配置属于资产配置阶段，两边比较的是不同阶段，因此报出的不一致是检查本身造成的。出于同样的原因，查询第一名也要采用与上方候选组相同的集合。若只指定阶段，`best` 的查询范围就包括登记库中的所有标签和标的池，因而可能返回一条从未进入该候选组的记录。一旦如此，检查失败反映的只是两个集合的差异，无法说明对同一集合的第一名存在分歧。
_stage_leader = explorer.best(
    stage=_lineage["val_stage"],
    top_n=1,
    label=PRIMARY_LABEL,
    prediction_hashes=_CANDIDATE_PREDICTIONS,
).row(0, named=True)
if SEARCH_COHORT["leader_hash"] != _stage_leader["backtest_hash"]:
    raise RuntimeError(
        f"Cross-family DSR leader does not match the {_lineage['val_stage']} leader: "
        f"{SEARCH_COHORT['leader_hash']} != {_stage_leader['backtest_hash']}"
    )
# K 是 DSR 校正的搜索规模，必须等于选择所覆盖网格的大小。此检查以前有两个错误版本。最初硬编码为 342，即重建前 `12_backtest` 同时遍历完整标的池和流动性标的池时的数量，但这种搜索已经不再执行。随后改为用 `explorer.best` 从登记库计数，这比过时的常量更糟：若网格记录丢失，登记的 K 和现场测得的数量会一同变小，校正不足的 DSR 仍能通过，而检查本来正是为了捕获这种情况。
#
# 网格由声明确定，而不是现场数出，且对应选定配置自己的阶段。`13_portfolio_management` 发布的提名横跨选择涉及的两个阶段，即 `12_backtest` 声明的基准网格和在其上构建的配置网格。用于调整选定配置的 DSR 应在它所属阶段内计算。把声明的集合限定在该阶段，才能让三项检查指向同一搜索：候选组、组内第一名，以及计算所覆盖的成员。
#
# 此前无条件读取 `sp500-options-baseline-validation-v1`；若选定的是基准记录，两集合相同，否则就是不同的搜索。两个集合都不可变，且 `require_complete` 会拒绝缺失或不完整的成员，因此不会因 K 已经小了，就相应缩小计数以求匹配。
with sqlite3.connect(str(_db)) as _con:
    _stage_of = dict(
        _con.execute(
            "SELECT backtest_hash, stage FROM backtest_runs WHERE backtest_hash IN "
            f"({','.join('?' * len(_candidate_hashes))})",
            sorted(_candidate_hashes),
        ).fetchall()
    )
_baseline_members = tuple(
    sorted(h for h in _candidate_hashes if _stage_of.get(h) == _lineage["val_stage"])
)
if not _baseline_members:
    raise RuntimeError(
        f"{STRATEGY_CANDIDATES} declares no member at the selected configuration's stage "
        f"{_lineage['val_stage']!r}, so there is no declared grid to deflate against"
    )
OfficialPopulation.one(_selection_study, name=BASELINE_POPULATION).require_complete()
# 只看数量还不够。`cohort_metrics` 保存 `member_digest`，它是实际用于校正的成员哈希构成的、与排列顺序无关的摘要。读者据此才能确认已存 DSR 对应即将报告的那个候选组。若用已退役或无关的回测替换声明中的某个成员，K 不变，摘要却不同；只有摘要能识别这种替换。
_declared_digest = cohort_member_digest(_baseline_members)
if SEARCH_COHORT["member_digest"] is None:
    raise RuntimeError(
        "Cross-family DSR row predates member_digest, so the cohort it was computed over "
        f"cannot be established; recompute the cohort metrics for {STRATEGY_CANDIDATES}"
    )
if SEARCH_COHORT["member_digest"] != _declared_digest:
    raise RuntimeError(
        f"Cross-family DSR was computed over a cohort of {SEARCH_COHORT['k_variants']} "
        f"whose members are not the {len(_baseline_members)} that {STRATEGY_CANDIDATES} "
        f"declares at the {_lineage['val_stage']!r} stage "
        f"(digest {SEARCH_COHORT['member_digest']} != {_declared_digest}); the DSR must "
        "deflate for the complete grid the selection ranged over"
    )
PBO_REPORT = (
    reportable_pbo(FAMILY_COHORT["pbo"], FAMILY_COHORT["pbo_n_combinations"])
    if FAMILY_COHORT
    else {"value": None, "status": "unavailable", "n_combinations": None}
)
if FAMILY_COHORT and FAMILY_COHORT["leader_hash"] != SEARCH_COHORT["leader_hash"]:
    raise RuntimeError("Linear-family PBO and cross-family DSR name different leaders")

ic_mean, ic_lo, ic_hi, ic_t, ic_p, ic_ndays, ic_lag, ic_pct = _row

# 显示文字：排名第一：模型族=`{RANK1_FAMILY}`，配置=`{RANK1_CONFIG}`，标签=`{PRIMARY_LABEL}`
print(f"Rank-1: family={RANK1_FAMILY}, config={RANK1_CONFIG}, label={PRIMARY_LABEL}")
print(f"        prediction_hash={TOP_PHASH}, val_backtest_hash={TOP_HASH}")
print(f"        holdout_backtest_hash={HO_HASH} (pred {HO_PHASH})")
# 显示文字：`{_lineage['val_stage']}` 的 DSR 第一名=`{SEARCH_COHORT['leader_hash']}`（applies_to_carrier=`{SEARCH_ATTRIBUTION['applies_to_carrier']}`）
print(
    f"        {_lineage['val_stage']} DSR leader={SEARCH_COHORT['leader_hash']} "
    f"(applies_to_carrier={SEARCH_ATTRIBUTION['applies_to_carrier']})"
)
print()
# 显示文字：汇总逐日 IC（验证期，预测端）：
print("Daily-pooled IC (validation, prediction-side):")
# 显示文字：IC = `{_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}`（HAC，滞后阶数 = `{int(ic_lag)}`）
print(f"  IC = {_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}  (HAC, lag={int(ic_lag)})")
print(f"  t_HAC = {ic_t:.3f}, p_HAC = {ic_p:.3f}")
print(f"  n_days = {int(ic_ndays)}, pct_positive = {ic_pct:.1%}")
# 显示文字：置信区间状态：`{ci_status(ic_lo, ic_hi)}`
print(f"  CI status: {ci_status(ic_lo, ic_hi)}")

# %% [markdown]
# 首选预测集上汇总的逐日 IC 几乎为零，HAC 区间跨零。p 值和正 IC 日占比同样没有提供秩相关的证据。第 3 节报告的同一预测集对应策略夏普比率，其区间也跨零，两者给出一致的解读：在 `ret_to_expiry` 上按 HTM 计入全部成本后，流水线未识别出优势。
#
# **停止策略的条件**定义在 `setup.yaml` 中：
#
# 1. `vrp_compression`：年化 VRP < 2% 且持续 > 6 个月。本笔记本不检验，因其需要参数化的方差风险溢价（VRP）序列，仅读取回测登记库无法完成。
# 2. `gamma_loss_dominance`：滚动 2 年的 gamma 损益低于滚动 2 年收取的 VRP。出于同样原因，这里不检验。
# 3. `cost_erosion`：期权往返价差吞噬毛 VRP 优势的比例 > 50%。HTM 在到期按内在价值结算，通常消除了平仓腿价差，因此相较基点成本版本，这项条件的约束已明显减弱；但仅开仓腿价差仍是主要摩擦。规范区块列出当前入场及对冲总成本，`15_costs` 的遍历则量化随入场实际支付的报价价差比例上升而产生的斜率。
#
# 此外，§9 评估两项通用条件：（i）验证集夏普比率置信区间下限 ≥ 0；（ii）留出策略相对等权基准的配对区间未完全落在零以下。两者分别报告通过、部分通过或未通过，不据此给出最终裁决。

# %% [markdown]
# <a id="2-search-context-family-comparison-and-lineage"></a>
#
# ## §2 搜索背景、模型族比较及策略谱系
#
# `ret_to_expiry` 的等权基准遍历在 HTM 核算下覆盖四个模型族。第 1 名策略的谱系以训练哈希为标识，贯穿信号、配置和可选风险叠加阶段。§5 说明为什么标准基点成本网格不适合期权权利金收益，并指向 `15_costs` 集合，其中采用支付报价半价差的比例遍历成本。

# %%
ctx = explorer.search_context("signal")
search_table = pl.DataFrame(
    [
        {"metric": "Total signal backtests (all labels)", "value": f"{ctx['total']:,}"},
        {"metric": "Mean Sharpe", "value": f"{ctx['mean_sharpe']:.3f}"},
        {"metric": "Median Sharpe", "value": f"{ctx['median_sharpe']:.3f}"},
        {"metric": "P90 Sharpe", "value": f"{ctx['p90_sharpe']:.3f}"},
        {"metric": "% positive Sharpe (all labels)", "value": f"{ctx['pct_positive']:.1f}%"},
        {"metric": "Top-by-Sharpe across all labels", "value": f"{ctx['champion_sharpe']:.3f}"},
        {"metric": "Top-by-Sharpe label", "value": ctx["champion_source"]},
    ]
)
# 显示文字：等权基准的搜索范围：
print("Equal-weight baseline search context:")
print(search_table)

# %% [markdown]
# 上方基准搜索概括了 `ret_to_expiry` 的跨模型族分布。登记策略采用 HTM 专用成本核算；按名义本金基点计费的框架不适用于期权权利金收益。四个旧诊断标签（`fwd_ret_5d`、`fwd_ret_10d`、`fwd_ret_dh_5d`、`fwd_ret_dh_10d`）已于 2026-05-17 从遍历中移除：它们原先经过向量化回测路径，把 5d/10d 的前瞻收益当作日收益，导致夏普比率被夸大到不可信的程度。

# %%
# 模型族级别的基准夏普比率摘要，只包含 ret_to_expiry；这是首选 HTM 策略唯一使用的标签。
with sqlite3.connect(str(_db)) as _con:
    _famdf = pl.DataFrame(
        _con.execute(
            """
            SELECT
                t.family,
                bm.sharpe,
                bm.sharpe_ci95_lo,
                bm.sharpe_ci95_hi
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t ON p.training_hash = t.training_hash
            WHERE b.stage = 'signal'
              AND p.split = 'validation'
              AND t.label = 'ret_to_expiry'
              AND bm.sharpe IS NOT NULL
            """
        ).fetchall(),
        schema=["family", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"],
        orient="row",
    )

# %% [markdown]
# 按模型族概括完整的基准表现分布。

# %%
family_summary = (
    _famdf.group_by("family")
    .agg(
        n=pl.len(),
        sharpe_median=pl.col("sharpe").median(),
        sharpe_q25=pl.col("sharpe").quantile(0.25),
        sharpe_q75=pl.col("sharpe").quantile(0.75),
        sharpe_max=pl.col("sharpe").max(),
        pct_positive=((pl.col("sharpe") > 0).sum() / pl.len() * 100),
    )
    .sort("sharpe_median", descending=True)
)
# 显示文字：各模型族的基准夏普比率摘要（仅 ret_to_expiry）：
print("Family-level baseline Sharpe summary (ret_to_expiry only):")
print(family_summary)

# %%
fig, ax = plt.subplots(figsize=(9, 4), layout="tight")
fams = family_summary["family"].to_list()
y = np.arange(len(fams))
medians = family_summary["sharpe_median"].to_numpy()
q25 = family_summary["sharpe_q25"].to_numpy()
q75 = family_summary["sharpe_q75"].to_numpy()
maxima = family_summary["sharpe_max"].to_numpy()

# 显示文字：中位数 ± 四分位距
ax.errorbar(
    medians,
    y,
    xerr=[medians - q25, q75 - medians],
    fmt="o",
    color="#1565C0",
    ecolor="#5B9BD5",
    elinewidth=2.0,
    capsize=4,
    label="median ±IQR",
)
ax.scatter(maxima, y, marker="x", color="#C62828", s=60, label="max", zorder=5)
ax.axvline(0, color="#9E9E9E", linewidth=0.8, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels(fams)
# 显示文字：验证期夏普比率
ax.set_xlabel("Validation Sharpe")
# 显示文字：各模型族等权基准的夏普比率（ret_to_expiry）：四分位距与最大值
ax.set_title("Family-level Baseline (equal-weight) Sharpe (ret_to_expiry) - IQR + max")
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False)
# 显示文字：水平森林图中，每行代表一个模型族。实心圆标记该族在验证回测中的夏普比率中位数，横线横跨四分位区间，红色叉号表示其表现最好的单个配置。竖虚线标记零。图中可以同时读出族内不同配置的表现分散程度，以及最佳运行高于该族中位数多少。
show_with_alt(
    fig,
    "Horizontal forest plot with one row per model family. Each row draws the family's median "
    "validation backtest Sharpe as a filled circle, a horizontal bar spanning its interquartile "
    "range, and a red cross at its single best configuration. A dashed vertical line marks zero. "
    "The plot is built to show two things at once: how wide each family's spread of "
    "configurations is, and how far its best run sits above its own median.",
)

# %% [markdown]
# 三个模型族在 `ret_to_expiry` 上均没有夏普比率为正的基准记录。线性模型族在完整基准网格中有两行接近零但非负的结果。完整标的池第一名只作比较，正式配置是流动性标的池内的第一名。两者均未识别出统计上可靠的优势。

# %%
# 正式登记的第 1 名 HTM 策略所经的谱系阶段
# 显示文字：预测 `{TOP_PHASH}`（HTM 第 1 名）登记的谱系阶段：
print(f"Lineage stages registered against prediction {TOP_PHASH} (HTM rank-1):")
with sqlite3.connect(str(_db)) as _con:
    rows = _con.execute(
        """
        SELECT b.stage, COUNT(*) AS n
        FROM backtest_runs b
        WHERE b.prediction_hash = ?
        GROUP BY b.stage
        """,
        (TOP_PHASH,),
    ).fetchall()
    for stage, n in rows:
        print(f"  {stage}: {n} runs")

print()
# 显示文字：所有 ret_to_expiry 回测都经过 HTM 逐日盯市批次引擎（`_run_htm_daily_mtm`）。等权基准选择截面排名前 K 的标的（eq_w_topk）；配置阶段在 HTM 批次核算的基础上调整截面内的权重；risk_overlay 阶段在配置器权重上增加仓位级控制。成本遍历位于 `15_costs`，使用实际支付的报价半价差比例；对期权权利金收益而言，标准的基点成本网格使用了错误的计量单位。
print(
    "All ret_to_expiry backtests route through the HTM daily-MTM cohort "
    "engine (`_run_htm_daily_mtm`). The equal-weight baseline selects the top-K "
    "cross-section (eq_w_topk); the allocation stage overlays a within-"
    "cross-section weighting on the HTM cohort accounting; the risk_overlay "
    "stage layers position-level controls on top of the allocator weights. "
    "The cost sweep lives in `15_costs`, in fractions of the quoted "
    "half-spread (the standard bps cost-grid is the wrong unit for option "
    "premium returns)."
)

# %% [markdown]
# <a id="3-headline-performance-with-uncertainty"></a>
#
# ## §3 主要业绩指标及其不确定性
#
# 锁定配置的业绩指标使用 95% 分块自助法置信区间。根据 `memory/UNCERTAINTY_ARCHITECTURE.md`，选择偏差校正（DSR raw / MP / ER、k_variants、expected_max_sharpe、min_trl_periods）存于 `cohort_metrics`；`backtest_metrics` 已不再保存这些列。这里描述的 DSR 使用完整的跨模型族基准候选组，并标明其完整标的池第一名。该第一名与锁定的流动性配置不同，因此不能把这些统计量当作后者的配置指标。线性族的 PBO 单独展示；由于只有两种 CSCV 组合，不报告数值解读。维护者推荐默认使用 ER，同时保留 raw 和 MP 供参照。

# %%
full = load_backtest_metrics(CASE_STUDY, backtest_hash=TOP_HASH).row(0, named=True)

spec_block = {
    "case_study": CASE_STUDY,
    "family": RANK1_FAMILY,
    "config_name": RANK1_CONFIG,
    "label": PRIMARY_LABEL,
    "stage": _lineage["val_stage"],
    "signal_method": SIGNAL_METHOD,
    "allocator": ALLOCATOR_METHOD,
    "top_k": TOP_K,
    "universe_filter": UNIVERSE_FILTER,
    "cascade_rung": CASCADE_RUNG,
    "rebalance_cadence": setup["decision"]["entry_cadence"],
    "rebalance_step_weeks": setup["labels"]["rebalance_step"][PRIMARY_LABEL],
    "hedge_cadence": setup["decision"]["hedge_cadence"],
    "exit_rule": setup["decision"]["exit_time"],
    "cost_model": "HTM daily-MTM cohort: option entry spread + daily underlying hedge spread + commissions",
    "cumulative_entry_cost_premium_units": full["cumulative_entry_cost"],
    "cumulative_hedge_cost_premium_units": full["cumulative_hedge_cost"],
    "n_rebalance_dates": int(full["n_rebalance_dates"])
    if full["n_rebalance_dates"] is not None
    else None,
    "avg_cohorts_open": full["avg_cohorts_open"],
    "validation_window_periods": int(full["n_periods"]),
    "bootstrap_block_length": int(full["bootstrap_block_length"]),
    "bootstrap_n": int(full["bootstrap_n"]),
}
# 阶段来自选定配置本身的谱系。称其为“等权基准”只在跨阶段排名第一的配置碰巧来自信号阶段时才正确。当前生效的配置来自资产配置阶段，若仍用旧称，读者就会误解这一整块数据的来源。
# 显示文字：锁定配置规范（`{_lineage['val_stage']}` 阶段，`{ALLOCATOR_METHOD or 'equal-weight'}` 配置，验证窗口）：
print(
    f"Pinned-configuration specification ({_lineage['val_stage']} stage, "
    f"{ALLOCATOR_METHOD or 'equal-weight'} allocation, validation window):"
)
for k, v in spec_block.items():
    print(f"  {k}: {v}")


# %% [markdown]
# 统一主要指标表中每一行不确定性指标的格式。


# %%
def _row(metric: str, point: str, lo: str, hi: str, status: str) -> dict:
    return {"metric": metric, "point": point, "ci95_lo": lo, "ci95_hi": hi, "status": status}


# %% [markdown]
# 先收集选定配置的自助法区间，再添加经过选择偏差校正的诊断。

# %%
sharpe_status = ci_status(full["sharpe_ci95_lo"], full["sharpe_ci95_hi"])
sortino_status = ci_status(full["sortino_ci95_lo"], full["sortino_ci95_hi"])
ann_status = ci_status(full["ann_return_ci95_lo"], full["ann_return_ci95_hi"])
mdd_status = ci_status(full["max_dd_ci95_lo"], full["max_dd_ci95_hi"])
calmar_status = ci_status(full["calmar_ci95_lo"], full["calmar_ci95_hi"])
metric_specs = [
    ("Sharpe", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi", sharpe_status),
    ("Sortino", "sortino", "sortino_ci95_lo", "sortino_ci95_hi", sortino_status),
    ("Annualized return", "cagr", "ann_return_ci95_lo", "ann_return_ci95_hi", ann_status),
    ("Max drawdown", "max_drawdown", "max_dd_ci95_lo", "max_dd_ci95_hi", mdd_status),
    ("Calmar", "calmar", "calmar_ci95_lo", "calmar_ci95_hi", calmar_status),
]
performance_rows = [
    _row(label, _fmt(full[point]), _fmt(full[lo]), _fmt(full[hi]), status)
    for label, point, lo, hi, status in metric_specs
]
performance_rows.append(_row("PSR p-value (H0: SR≤0)", _fmt(full["psr_pvalue"]), "-", "-", "n/a"))

# %% [markdown]
# 将每个 DSR 变体归到计算它的跨模型族候选组，并将证据不足的族内 PBO 单独标出。登记库保存的是日度折减夏普比率，表中将其年化，以便与上方的夏普比率采用同一尺度。

# %%
deflation = annualize_per_period_sharpe_fields(SEARCH_COHORT, PERIODS_PER_YEAR)
dsr_rows = []
for suffix, label in [("raw", "DSR_raw"), ("er", "DSR_ER"), ("mp", "DSR_MP")]:
    pvalue = SEARCH_COHORT[f"dsr_{suffix}_pvalue"]
    status = f"{suffix}_p={pvalue:.3f}" if pvalue is not None else "cohort_unavailable"
    dsr_rows.append(
        _row(
            f"{label} ({_lineage['val_stage']} leader {SEARCH_COHORT['leader_hash']})",
            _fmt(deflation[f"dsr_{suffix}"]),
            "-",
            "-",
            status,
        )
    )

diagnostic_rows = [
    _row(
        "PBO (linear-family cohort)",
        _fmt(PBO_REPORT["value"]) if PBO_REPORT["value"] is not None else "insufficient",
        "-",
        "-",
        PBO_REPORT["status"],
    ),
    _row(
        "k_variants (cross-family search cohort)",
        str(int(SEARCH_COHORT["k_variants"])),
        "-",
        "-",
        "n/a",
    ),
]

# %% [markdown]
# 用一张紧凑的表显示业绩及选择诊断。

# %%
headline = pl.DataFrame(performance_rows + dsr_rows + diagnostic_rows)
# 显示文字：选定配置的业绩及准确归属的搜索诊断：
print("Selected-configuration performance and exactly attributed search diagnostics:")
print(headline)

# %% [markdown]
# 跨模型族 DSR 所在行的 K 等于登记的基准数量，指名的是完整基准网格第一名，而非锁定的流动性配置。PBO 单独用于线性族诊断。只有两种 CSCV 组合，因此笔记本显示“组合数不足”，不对 0.50 作解读。

# %%
# 为森林图准备第 1 名配置的指标及参考基准。
ew_val = load_benchmark_metrics(CASE_STUDY, PRIMARY_LABEL, period="validation")
ew_ho = load_benchmark_metrics(CASE_STUDY, PRIMARY_LABEL, period="holdout")
forest_metrics = [
    ("Sharpe", full["sharpe"], full["sharpe_ci95_lo"], full["sharpe_ci95_hi"]),
    ("Sortino", full["sortino"], full["sortino_ci95_lo"], full["sortino_ci95_hi"]),
    ("Calmar", full["calmar"], full["calmar_ci95_lo"], full["calmar_ci95_hi"]),
    ("Ann. return", full["cagr"], full["ann_return_ci95_lo"], full["ann_return_ci95_hi"]),
]

# %% [markdown]
# 绘制所选配置的各项区间，以零和验证期等权基准作参考。

# %%
fig, ax = plt.subplots(figsize=(8, 4), layout="tight")
y = np.arange(len(forest_metrics))
points = np.array([m[1] for m in forest_metrics])
los = np.array([m[2] for m in forest_metrics])
his = np.array([m[3] for m in forest_metrics])
ax.errorbar(
    points,
    y,
    xerr=[points - los, his - points],
    fmt="o",
    color="#1565C0",
    ecolor="#5B9BD5",
    elinewidth=2.0,
    capsize=4,
    markersize=7,
)
ax.axvline(0, color="#9E9E9E", linestyle="--", linewidth=0.8)
# 显示文字：等权基准的验证期夏普比率（`{ew_val['sharpe']:.2f}`）
ax.axvline(
    ew_val["sharpe"],
    color="#43A047",
    linestyle=":",
    linewidth=1.0,
    label=f"EW validation Sharpe ({ew_val['sharpe']:.2f})",
)
ax.set_yticks(y)
ax.set_yticklabels([m[0] for m in forest_metrics])
ax.invert_yaxis()
# 显示文字：数值
ax.set_xlabel("Value")
# 显示文字：第 1 名配置的主要指标及 95% 置信区间（ret_to_expiry，HTM 引擎）
ax.set_title("Rank-1 (ret_to_expiry, HTM dispatch) Headline Metrics with 95% CIs")
ax.legend(loc="lower right", fontsize=8, frameon=False)
# 显示文字：水平森林图按行显示首选配置的四项主要指标：夏普比率、索提诺比率、卡玛比率和年化收益率。每行的圆点是点估计，横线覆盖其百分之 95 置信区间。竖虚线标记零，绿色点线标记等权基准在验证期的夏普比率。四行共用同一条标为“数值”的坐标轴，因此只有夏普比率这一行可与基准线直接比较。
show_with_alt(
    fig,
    "Horizontal forest plot of four headline metrics for the rank-1 configuration, one row each: "
    "Sharpe, Sortino, Calmar and annualized return. Each row draws the point estimate as a circle "
    "with a bar spanning its 95 percent confidence interval. A dashed vertical line marks zero "
    "and a dotted green line marks the equal-weight benchmark's validation Sharpe. All four rows "
    "share one numeric axis labelled Value, so the benchmark line is comparable only to the "
    "Sharpe row.",
)

# %%
# 将权益曲线与验证期等权基准叠加绘制
strat_returns_path = CASE_DIR / "run_log" / "backtest" / TOP_HASH / "daily_returns.parquet"
strat_df = (
    pl.read_parquet(strat_returns_path)
    .sort("timestamp")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select(pl.col("ts"), pl.col("daily_return").alias("strategy"))
)

bench_val = (
    load_benchmark_returns(CASE_STUDY, PRIMARY_LABEL, period="validation")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select(pl.col("ts"), pl.col("ew_return").alias("benchmark"))
)

aligned = strat_df.join(bench_val, on="ts", how="inner").sort("ts")
# 显示文字：验证期曲线的共同窗口：`{aligned['ts'].min()}` → `{aligned['ts'].max()}`，n = `{aligned.height}`
print(
    f"Validation overlay window: {aligned['ts'].min()} → {aligned['ts'].max()}, n={aligned.height}"
)

cum_strat = np.cumprod(1 + aligned["strategy"].to_numpy()) - 1
cum_bench = np.cumprod(1 + aligned["benchmark"].to_numpy()) - 1
fig, ax = plt.subplots(figsize=(10, 4.2), layout="tight")
# 显示文字：排名第一的策略（HTM）
ax.plot(aligned["ts"], cum_strat, color="#1565C0", linewidth=1.2, label="Rank-1 strategy (HTM)")
# 显示文字：投资范围内的等权组合
ax.plot(aligned["ts"], cum_bench, color="#43A047", linewidth=1.2, label="EW universe")
ax.axhline(0, color="#9E9E9E", linewidth=0.6, linestyle="--")
# 显示文字：累计收益率
ax.set_ylabel("Cumulative return")
# 显示文字：验证窗口累计收益：第 1 名 HTM 策略与等权标的池
ax.set_title("Validation-window cumulative return: rank-1 HTM vs EW universe")
ax.legend(loc="best", frameon=False)
# 显示文字：折线图展示排名第一的持有到期策略与等权标的池在共同验证窗口内的累计收益率。两条曲线均从零开始，按逐期收益率复利计算，水平虚线标出零位。在任一日期，用策略曲线的纵坐标减去基准曲线的纵坐标，即得截至该日策略相对基准的累计超额收益率。
show_with_alt(
    fig,
    "Line chart of cumulative return across the validation overlay window, with two series: the "
    "rank-1 hold-to-maturity strategy and the equal-weight universe. Both are compounded from "
    "per-period returns and start at zero, and a dashed horizontal line marks zero, so the "
    "vertical gap between the lines at any date is the strategy's cumulative excess over the "
    "benchmark.",
)

# %% [markdown]
# 验证集夏普比率的区间跨零，从零向两侧大约各延伸 1 个夏普比率单位（约 ±1），该窗口无法确定这项策略的收益优势及其方向。索提诺比率、卡玛比率和年化收益率同样处于 straddles_zero 状态；PSR 也支持这种解读。无论点估计落在零的哪边，验证证据都与零效应相容。§6 用留出策略相对等权基准的配对检验，判断验证阶段与基准的差距能否在样本外维持。选择偏差核算来自上述精确定义的跨模型族基准候选组（DSR raw / MP / ER 及 K 均取自 `cohort_metrics`）；其中具名的第一名与选定配置不同。线性族 PBO 因无法充分识别而单独不予报告。基准中两行接近零且非负的结果，并未改变经选择偏差校正后 DSR_ER 仍无法识别优势的结论。

# %% [markdown]
# <a id="3a-label-scope-and-prior-diagnostic-exhibit"></a>
#
# ## §3a 标签范围与早先的诊断展示
#
# 本案例的等权基准网格现在只使用 `ret_to_expiry` 这一个标签，并按 HTM 核算成本：入场期权腿的价差、每日对冲标的的价差，以及仅当合约报价链早于到期日终止时才产生的平仓期权交易。
#
# 四种旧诊断标签（`fwd_ret_5d`、`fwd_ret_10d`、`fwd_ret_dh_5d`、`fwd_ret_dh_10d`）已于 2026-05-17 从遍历中移除：过去采用的向量化回测路径把 5d/10d 前瞻收益当作日收益，夸大了夏普比率，结果不可信。
#
# 这一结构性诊断仍然成立：与价差实际占权利金的百分比相比，股票式的按名义本金基点计费会将期权价差成本低估 1-2 个数量级，因此将股票式回测器用于期权权利金收益，会产生失真的复合年增长率和回撤数值。正式策略遂在 `ret_to_expiry` 上采用 HTM 成本核算；按此口径，验证窗口未能从截面中识别出统计显著的优势。

# %% [markdown]
# <a id="4-risk-and-drawdown-analysis"></a>
#
# ## §4 风险与回撤分析
#
# 将验证窗口的策略收益和同一窗口的等权基准配对。尾部风险指标直接读取登记库；逐折分解揭示各折之间的离散程度，它也是自助法置信区间较宽的原因。

# %%
strat_arr = aligned["strategy"].to_numpy()
bench_arr = aligned["benchmark"].to_numpy()
ts_arr = aligned["ts"].to_list()

pa = PortfolioAnalysis(
    returns=strat_arr,
    benchmark=bench_arr,
    dates=ts_arr,
    periods_per_year=PERIODS_PER_YEAR,
)

dd = pa.compute_drawdown_analysis()
# 显示文字：回撤分析（验证窗口）：
print("Drawdown analysis (validation window):")
print(dd)

# %%
fig = plot_equity_drawdown(strat_returns_path)
# 显示文字：上下两个面板共用日期轴。上方较高的面板绘出回测窗口内策略的累计收益，下方面板用红线及其下方的阴影绘出回撤，即相对于同一条曲线截至当时最高点的跌幅，并标记最深点。上下对照即可从对应的资金曲线读出每次下跌持续多久、跌得多深。
show_with_alt(
    fig,
    "Two stacked panels sharing a date axis. The upper, taller panel plots the strategy's "
    "cumulative return over the backtest window. The lower panel plots drawdown, the fractional "
    "decline from the running peak of that same curve, as a red line over a shaded area, with the "
    "deepest point annotated. The pairing lets the length and depth of each decline be read "
    "against the part of the equity curve that produced it.",
)

# %%
roll = pa.compute_rolling_metrics(windows=[126], metrics=["sharpe", "beta"])
if isinstance(roll, dict):
    # 显示文字：滚动窗口结果中的键：
    print("Rolling-window keys:")
    print({k: type(v).__name__ for k, v in roll.items()})

tail_table = pl.DataFrame(
    [
        {"metric": "Volatility (ann.)", "value": f"{full['volatility']:.4f}"},
        {"metric": "VaR 95% (daily)", "value": f"{full['var_95']:.4f}"},
        {"metric": "CVaR 95% (daily)", "value": f"{full['cvar_95']:.4f}"},
        {"metric": "Tail ratio", "value": f"{full['tail_ratio']:.3f}"},
        {"metric": "Skewness", "value": f"{full['skewness']:.3f}"},
        {"metric": "Kurtosis", "value": f"{full['kurtosis']:.3f}"},
    ]
)
print()
# 显示文字：尾部风险概况：
print("Tail risk profile:")
print(tail_table)

# %%
fold_df = load_backtest_fold_metrics(CASE_STUDY, backtest_hash=TOP_HASH)
# 显示文字：逐折明细（`{fold_df.height}` 个折）：
print(f"Per-fold breakdown ({fold_df.height} folds):")
print(fold_df.select("fold_id", "sharpe", "max_drawdown", "n_days"))
print()
if fold_df.height > 1:
    # 显示文字：各折夏普比率范围：[`{fold_df['sharpe'].min():.3f}`, `{fold_df['sharpe'].max():.3f}`]
    print(f"Fold Sharpe range: [{fold_df['sharpe'].min():.3f}, {fold_df['sharpe'].max():.3f}]")
    # 显示文字：各折夏普比率标准差：`{fold_df['sharpe'].std():.3f}`
    print(f"Fold Sharpe std:   {fold_df['sharpe'].std():.3f}")

# %% [markdown]
# 两个折的夏普比率分居零的两侧，均落在第 3 节较宽的自助法区间内。尾部风险较重：负偏度和高峰度反映了卖出跨式组合的不对称盈亏结构。通常可在较长时期里从权利金的逐步衰减中小幅获利，但当实现波动率超过隐含波动率时，其间会夹杂大额亏损。条件风险价值（CVaR）和最大回撤都很严重，体现这种策略的典型风险：即使持续对冲、持有到期结算，只要遇到一次不利的波动率状态，就可能把累积收取的权利金全部亏掉。

# %% [markdown]
# <a id="5-friction-budget"></a>
#
# ## §5 交易摩擦预算
#
# 标准 `BacktestExplorer.cost_sensitivity()` 曲线按每条腿的基点计量，适用于股票和期货，却不是期权合适的单位：若权利金占名义本金 4%，价差占权利金 10%，折合只是名义本金的 40 个基点。在股票成本遍历中，这通常仍处于“夏普比率为正”的区域，对实际期权损益却足以造成重创。`15_costs` 改为按支付报价半价差的比例遍历成本，经由其他回测所用的同一引擎执行，并将结果发布为具名集合 `sp500-options-cost-sensitivity-validation-v1`。该笔记本报告不同模型族、标的池、价差比例下的夏普比率，每个点都配有分块自助法的夏普区间，因此此处不再重复。

# %% [markdown]
# <a id="6-holdout-closure-with-paired-bootstrap"></a>
#
# ## §6 用配对自助法完成留出评估
#
# 留出期解读基于两项配对检验：（i）留出期的第 1 名配置与验证期的同一第 1 名配置比较，回答“夏普比率维持住了吗”；（ii）留出期第 1 名策略与同一窗口的等权基准比较，回答“策略在留出期表现优于随机选择吗”。数值来自为本案例固定谱系写入的 `backtest_paired_metrics` 行，不能直接用 val_sharpe 减 holdout_sharpe 代替。

# %%
ho_full = load_backtest_metrics(CASE_STUDY, backtest_hash=HO_HASH).row(0, named=True)
val_full = full

# 显示文字：验证期第 1 名哈希：`{TOP_HASH}`（夏普比率 `{val_full['sharpe']:+.4f}`）
print(f"Validation rank-1 hash: {TOP_HASH} (Sharpe {val_full['sharpe']:+.4f})")
# 显示文字：留出期第 1 名哈希：`{HO_HASH}`（夏普比率 `{ho_full['sharpe']:+.4f}`）
print(f"Holdout rank-1 hash:    {HO_HASH} (Sharpe {ho_full['sharpe']:+.4f})")
print()
# 显示文字：留出窗口：`{setup['evaluation']['holdout_start']}` → `{setup['evaluation']['holdout_end']}`
print(
    f"Holdout window: {setup['evaluation']['holdout_start']} → {setup['evaluation']['holdout_end']}"
)
print(f"Holdout n_periods: {int(ho_full['n_periods'])}")

# %%
val_ho_pair = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="val_rank1_self",
)
if val_ho_pair.is_empty():
    raise RuntimeError(
        "Missing required val_rank1_self paired metrics for current holdout "
        f"{HO_HASH}; populate this case before executing notebook 16"
    )
vh = val_ho_pair.row(0, named=True)

# %% [markdown]
# 设置一项验证至留出配对指标的格式，保留可获得的自助法区间与 p 值。


# %%
def _diff_row(
    label: str,
    v: float,
    h: float,
    diff: float | None,
    lo: float | None,
    hi: float | None,
    p: float | None,
) -> dict:
    return {
        "metric": label,
        "validation": _fmt(v, ".4f"),
        "holdout": _fmt(h, ".4f"),
        "diff (h−v)": _fmt(diff, ".4f") if diff is not None else "-",
        "diff CI95": f"[{_fmt(lo, '.4f')}, {_fmt(hi, '.4f')}]" if lo is not None else "-",
        "p-value": _fmt(p, ".4f") if p is not None else "-",
    }


# %% [markdown]
# 从存档的配对自助法记录构建不相交窗口的比较，避免直接相减主要指标。

# %%
pair_specs = [
    ("Sharpe", "sharpe", "sharpe_diff", "sharpe_diff_ci95", "p_value"),
    ("Annualized return", "cagr", "ret_diff", "ret_diff_ci95", None),
    ("Max drawdown", "max_drawdown", "max_dd_diff", "max_dd_diff_ci95", None),
]
pair_rows = [
    _diff_row(
        label,
        val_full[metric],
        ho_full[metric],
        vh[diff],
        vh[f"{ci_prefix}_lo"],
        vh[f"{ci_prefix}_hi"],
        vh[pvalue] if pvalue else None,
    )
    for label, metric, diff, ci_prefix, pvalue in pair_specs
]
pair_rows.append(
    _diff_row(
        "Information ratio",
        None,
        None,
        vh["info_ratio"],
        vh["info_ratio_ci95_lo"],
        vh["info_ratio_ci95_hi"],
        None,
    )
)
val_ho_table = pl.DataFrame(pair_rows)

# %% [markdown]
# 显示配对衰减统计量，并说明对不相交窗口如何构造自助抽样。

# %%
# 显示文字：验证期 → 留出期的配对自助法衰减（第 1 名配置自身）：
print("val → holdout paired-bootstrap decay (rank-1 self):")
print(val_ho_table)
print(
    "prob_challenger_wins: "
    + (f"{vh['prob_challenger_wins']:.3f}" if vh["prob_challenger_wins"] is not None else "-")
)
# 显示文字：置信区间状态（夏普比率之差）：`{ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}`
print(f"CI status (Sharpe diff): {ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}")
print()
# 显示文字：注意：验证和留出窗口不相交。因此配对指标生成程序分别对两个窗口进行独立的平稳分块自助抽样，不按日历日期对齐。
print(
    "Note: validation and holdout windows are disjoint. The paired-metrics "
    "producer therefore uses independent stationary block-bootstrap draws "
    "for the two windows rather than calendar alignment."
)

# %%
ho_vs_ew = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="equal_weight_holdout_side_artifact",
)
if ho_vs_ew.is_empty():
    raise RuntimeError(
        "Missing required equal_weight_holdout_side_artifact paired metrics for "
        f"current holdout {HO_HASH}; populate this case before executing notebook 16"
    )
he = ho_vs_ew.row(0, named=True)

# 显示文字：留出期策略与同窗口等权标的池：
print("Holdout strategy vs holdout-window EW universe:")
# 显示文字：策略夏普比率：`{ho_full['sharpe']:+.4f}`
print(f"  strategy Sharpe:  {ho_full['sharpe']:+.4f}")
# 显示文字：等权基准夏普比率：`{ew_ho['sharpe']:+.4f}`
print(f"  EW Sharpe:        {ew_ho['sharpe']:+.4f}")
# 显示文字：夏普比率之差：`{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'], '.4f')}`
print(
    "  diff Sharpe: "
    f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'], '.4f')}"
)
print("  p_value:                " + (f"{he['p_value']:.4f}" if he["p_value"] is not None else "-"))
print(
    "  prob_challenger_wins:   "
    + (f"{he['prob_challenger_wins']:.3f}" if he["prob_challenger_wins"] is not None else "-")
)
# 显示文字：info_ratio（策略相对于等权基准）：`{_fmt_ci(he['info_ratio'], he['info_ratio_ci95_lo'], he['info_ratio_ci95_hi'])}`
print(
    f"  info_ratio (strategy vs EW): "
    f"{_fmt_ci(he['info_ratio'], he['info_ratio_ci95_lo'], he['info_ratio_ci95_hi'])}"
)
# 显示文字：置信区间状态：`{ci_status(he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}`
print(f"  CI status: {ci_status(he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}")

# %% [markdown]
# **解读。** 上方两张配对表提供当前固定配置的正式留出证据。只按点估计排序，不能证明表现具有持续性或优于基准；必须查看配对置信区间和 p 值，判断这两种差异是否可识别。2021 年窗口只报告一次，不再用于选择模型或策略。

# %% [markdown]
# <a id="7-benchmark-aware-diagnostics"></a>
#
# ## §7 相对基准的诊断
#
# 第一层通过 `PortfolioAnalysis`，相对于等权标普 500 期权标的池报告通用的 α、β 和信息比率。按股票类案例的范围差异表，第二层还包括股票因子归因（FF5+MOM）。但把这套模型用于期权有结构性缺陷：FF5+MOM 捕捉线性股票因子敞口，期权权利金收益却主要受 vega、gamma 和 theta 驱动；这些非线性收益并不能由线性因子载荷表示。为完整起见仍提供回归，并在解读中说明模型错配。

# %%
metrics = pa.compute_summary_stats()
attr_df = pl.DataFrame(
    [
        {"metric": "alpha (annualized)", "value": _fmt(getattr(metrics, "alpha", None))},
        {"metric": "beta", "value": _fmt(getattr(metrics, "beta", None), ".3f")},
        {"metric": "information ratio", "value": _fmt(getattr(metrics, "information_ratio", None))},
        {"metric": "tracking error", "value": _fmt(getattr(metrics, "tracking_error", None))},
        {"metric": "up capture", "value": _fmt(getattr(metrics, "up_capture", None))},
        {"metric": "down capture", "value": _fmt(getattr(metrics, "down_capture", None))},
    ]
)
# 显示文字：第 1 层：排名第 1 的策略与验证期等权基准的比较（PortfolioAnalysis）：
print("Layer 1: rank-1 vs validation EW universe (PortfolioAnalysis):")
print(attr_df)

# %%
# 对照回归：仅以等权标的池作解释变量，报告残差 α 和 HAC t 统计量。
import statsmodels.api as sm
from case_studies.utils.warning_policy import apply_notebook_warning_policy

apply_notebook_warning_policy()

X = sm.add_constant(bench_arr)
ols = sm.OLS(strat_arr, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
alpha_daily = ols.params[0]
alpha_t = ols.tvalues[0]
alpha_p = ols.pvalues[0]
beta_ew = ols.params[1]
beta_t = ols.tvalues[1]
print()
# 显示文字：相对于等权基准的安慰剂回归（HAC，maxlags=5）：
print("Placebo regression vs EW universe (HAC, maxlags=5):")
# 显示文字：α（日度）= `{alpha_daily:.6f}`，α（年化）= `{alpha_daily * PERIODS_PER_YEAR:.4f}`
print(f"  α (daily) = {alpha_daily:.6f}, α (annualized) = {alpha_daily * PERIODS_PER_YEAR:.4f}")
# 显示文字：α 的 t 统计量 = `{alpha_t:.3f}`，p = `{alpha_p:.3f}`
print(f"  α t-stat = {alpha_t:.3f}, p = {alpha_p:.3f}")
print(f"  β        = {beta_ew:.3f}, β t-stat = {beta_t:.3f}")
# 显示文字：置信区间状态（α）：`{('excludes_zero_strong' if alpha_p < 0.05 else 'straddles_zero')}`
print(f"  CI status (α): {'excludes_zero_strong' if alpha_p < 0.05 else 'straddles_zero'}")

# %%
# 第二层：使用 HAC 标准误的 FF5+MOM 因子回归。
strategy_rets_pd = pd.Series(
    strat_arr,
    index=pd.to_datetime(aligned["ts"].to_list()),
    name="strategy",
)
_period_start = str(strategy_rets_pd.index.min().date())
_period_end = str(strategy_rets_pd.index.max().date())

_factors = load_factor_data(start=_period_start, end=_period_end)
_reg = run_factor_regression(
    strategy_rets_pd,
    _factors,
    model="ff5_mom",
    hac_lags=5,
    dollar_neutral=False,
)

print()
# 显示文字：第二层：FF5+MOM 因子归因（HAC，日频）：
print("Layer 2: FF5+MOM factor attribution (HAC, daily):")
print(f"  n_obs:           {_reg['n_obs']}")
print(f"  R²:              {_reg['r_squared']:.3f}")
# 显示文字：α（年化）：`{_reg['alpha_annualized']:+.4f}`（t=`{_reg['alpha_t_stat']:.2f}`，p=`{_reg['alpha_p_value']:.3f}`）
print(
    f"  α (annualized):  {_reg['alpha_annualized']:+.4f}  "
    f"(t={_reg['alpha_t_stat']:.2f}, p={_reg['alpha_p_value']:.3f})"
)
# 显示文字：策略夏普比率：`{_reg['strategy_sharpe']:+.3f}`
print(f"  Strategy Sharpe: {_reg['strategy_sharpe']:+.3f}")
# 显示文字：残差夏普比率：`{_reg['residual_sharpe']:+.3f}`
print(f"  Residual Sharpe: {_reg['residual_sharpe']:+.3f}")
print()
# 显示文字：因子 β（HAC）：
print("Factor betas (HAC):")
for factor, beta in _reg["betas"].items():
    t = _reg["t_stats"][factor]
    sig = "*" if _reg["p_values"][factor] < 0.05 else ""
    print(f"  {factor:8s}: {beta:+.4f}  (t={t:+.2f}){sig}")

# %%
# 用分块自助法计算 α 和因子 β 的置信区间
_boot = compute_bootstrap_ci(
    strategy_rets_pd,
    _factors,
    model="ff5_mom",
    n_boot=500,
    block_size=20,
    dollar_neutral=False,
    seed=42,
)

if _boot.get("n_boot", 0) > 0:
    # 显示文字：自助法置信区间（n=`{_boot['n_boot']}`，区块长度=20 天）：
    print(f"\nBootstrap CIs (n={_boot['n_boot']}, block=20 days):")
    # 显示文字：α（年化）：[`{_boot['alpha_ann_lo']:+.4f}`, `{_boot['alpha_ann_hi']:+.4f}`]（95% 置信区间）
    print(
        f"  α (annualized): [{_boot['alpha_ann_lo']:+.4f}, {_boot['alpha_ann_hi']:+.4f}] (95% CI)"
    )
    for factor in _reg["factor_columns"]:
        key_lo = f"{factor}_lo"
        key_hi = f"{factor}_hi"
        if key_lo in _boot:
            print(f"  {factor:8s}: [{_boot[key_lo]:+.4f}, {_boot[key_hi]:+.4f}]")

# %%
fig_attr = plot_attribution_waterfall(
    _reg, title="S&P 500 Options HTM: FF5+MOM Attribution (diagnostic)"
)
# 显示文字：柱状图为 FF5 五个因子及动量因子各画一根柱，最后一根灰柱表示残差。纵轴为“夏普比率贡献”，各柱标明自身数值，水平虚线标记策略总夏普比率。每个因子柱先取该因子系数绝对值占系数绝对值总和的比例，再按夏普比率中可由因子解释的部分缩放，因此展示的是相对敞口，并非精确的收益分解。
show_with_alt(
    fig_attr,
    "Bar chart with one bar per FF5 factor plus momentum and a final gray Residual bar, against a "
    "y axis labelled Sharpe Contribution, each bar annotated with its value and a dashed "
    "horizontal line marking the strategy's total Sharpe. The factor bars are each coefficient's "
    "absolute value as a share of the total, rescaled to the factor-explained part of Sharpe, so "
    "they show relative exposure and not an exact return decomposition.",
)

# %% [markdown]
# 第一层以等权标的池为解释变量的对照回归，其年化 α 和 HAC t 统计量可直接从上方打印结果读取。第二层 FF5+MOM 的 R² 按结构预计很低：线性因子模型能捕捉每日 delta 对冲后剩余的股票方向敞口，但主要收益驱动项（gamma、vega、theta）位于 FF5+MOM 的线性张成空间之外。因此，此处 α 点估计不能按股票组合的口径解读为期权策略“经因子调整后的优势”；它只是结构不完整的因子模型留下的残差。诊断价值在于 *β*：若 Mkt-RF 载荷显著，可能表明 delta 对冲不完全，因为用 0.10 的净 delta 容忍区间逐日再对冲仍会留下少量方向敞口。若 MOM 载荷显著，则可能意味着模型选中了期权市场反应滞后于股票动量的标的跨式组合，反映的是市场微观结构效应。
#
# 针对该策略，更合适的是以波动率为核心的归因模型，包括 VIX、VVIX、期限结构斜率和方差风险溢价因子。构建这套模型属于第 20 章的延伸内容，可参考离散度交易文献；本笔记本依策略分析惯例报告已有归因，不在此现场合成新因子模型。

# %% [markdown]
# <a id="8-strategy-tear-sheet"></a>
#
# ## §8 策略业绩报告
#
# 诊断库直接从磁盘产物渲染排名第一谱系的业绩报告。HTM 调度会写出 `daily_returns.parquet`、`weights.parquet`，却不产生 `trades.parquet`。衔接层会在条件允许时重建交易层面的分析；否则，报告中关于能否重建的标记也会反映在文字说明中。按案例范围的特殊约定，sp500_options 使用 `template="full"`。

# %%
backtest_dir = CASE_DIR / "run_log" / "backtest" / TOP_HASH
trades_present = (backtest_dir / "trades.parquet").exists()
# 显示文字：验证期 backtest_dir：`{backtest_dir}`
print(f"Validation backtest_dir: {backtest_dir}")
print(f"  trades.parquet present:   {trades_present}")
print(f"  daily_returns.parquet:    {(backtest_dir / 'daily_returns.parquet').exists()}")
print(f"  weights.parquet:          {(backtest_dir / 'weights.parquet').exists()}")
print()
# 显示文字：HTM 逐日盯市引擎不输出逐笔成交；衔接层只在能够重建时补出相应交易分析。是否可重建的标记会传递到渲染后的业绩报告。
print(
    "HTM daily-MTM dispatch does not emit per-trade fills; tear sheet trade "
    "surfaces are reconstructed by the bridge layer where it can do so. "
    "Reconstructed-availability flags propagate to the rendered tear sheet."
)

# %%
# 仅当 HTM 产物包含成交记录时，才渲染完整业绩报告。
if trades_present:
    bench_series = bench_val.rename({"benchmark": "ew_return"})["ew_return"].to_numpy()
    meta = BacktestReportMetadata(
        title="S&P 500 Options - Rank-1 Lineage (HTM dispatch)",
        strategy_name=f"{RANK1_FAMILY}/{RANK1_CONFIG} - {PRIMARY_LABEL} (HTM, allocator={ALLOCATOR_METHOD})",
        universe="S&P 500 constituents - ATM straddles, final session of each Friday week",
        benchmark_name="EW universe (validation)",
        evaluation_window=f"{aligned['ts'].min()} to {aligned['ts'].max()}",
        calendar=setup["evaluation"]["calendar"],
    )
    tear_path = OUTPUT_DIR / f"{CASE_STUDY}_tearsheet.html"
    html = generate_tearsheet_from_run_artifacts(
        backtest_dir,
        template="full",
        benchmark=bench_series,
        benchmark_name="EW universe (validation)",
        calendar=setup["evaluation"]["calendar"],
        report_metadata=meta,
        output_path=str(tear_path),
    )
    # 显示文字：绩效报告已写入：`{tear_path}`
    print(f"Tear sheet written to: {tear_path}")
    # 显示文字：HTML 大小：`{len(html):,}` 字节
    print(f"HTML size: {len(html):,} bytes")
    tear_status = "rendered"
else:
    # 显示文字：跳过业绩报告：HTM 引擎不输出逐笔成交，衔接层重建报告的交易分析需要 trades.parquet。这里不合成任何交易。相应分析已在 §3 森林图、§4 回撤面板、§6 配对留出检验及 §7 因子归因中展示。
    print(
        "Tear sheet skipped - HTM dispatch does not emit per-trade fills, and "
        "the bridge layer requires trades.parquet to reconstruct the tear "
        "sheet's trade surfaces. No trades are synthesized. Equivalent surfaces are covered by "
        "the rendered §3 forest plot, §4 drawdown panel, §6 paired holdout "
        "test, and §7 factor attribution."
    )
    tear_status = "skipped_no_trades"

# %% [markdown]
# <a id="9-pre-ch20-judgment--handoff"></a>
#
# ## §9 进入第 20 章前的判断与交接
#
# 本节是向第 20 章交付结果的位置。下方数值严格限于 sp500_options 案例；跨案例比较由第 20 章负责。

# %%
# 由谱系得到的运行特征（只考虑信号）。
lineage = {
    "signal": {
        "sharpe": full["sharpe"],
        "cagr": full["cagr"],
        "max_drawdown": full["max_drawdown"],
        "volatility": full["volatility"],
        "total_return": full["total_return"],
        "backtest_hash": TOP_HASH,
        "signal_method": SIGNAL_METHOD,
        "top_k": TOP_K,
    }
}
op_profile = compute_operating_profile(lineage, setup)
op_profile = op_profile.with_columns(
    pl.when(pl.col("property") == "Trading cadence")
    .then(pl.lit(setup["decision"]["entry_cadence"]))
    .otherwise(pl.col("value"))
    .alias("value")
)
# 显示文字：运行特征（sp500_options，HTM，验证窗口）：
print("Operating profile (sp500_options HTM, validation window):")
print(op_profile)
print()
# 显示文字：夏普比率：`{_fmt_ci(val_full['sharpe'], val_full['sharpe_ci95_lo'], val_full['sharpe_ci95_hi'])}`
print(
    f"Sharpe: {_fmt_ci(val_full['sharpe'], val_full['sharpe_ci95_lo'], val_full['sharpe_ci95_hi'])}"
)
# 显示文字：信息比率（相对验证期等权基准）：`{_fmt_ci(getattr(metrics, 'information_ratio', None), None, None)}`
print(f"Info ratio (vs EW val): {_fmt_ci(getattr(metrics, 'information_ratio', None), None, None)}")
# 显示文字：最大回撤：`{val_full['max_drawdown']:.3f}`
print(f"Max drawdown: {val_full['max_drawdown']:.3f}")

# %%
# 停止策略的条件检查（通用，见 §1）
gate1_lo = val_full["sharpe_ci95_lo"]
gate1_status = gate1_validation_sharpe_geq_zero(gate1_lo)
_gate1_phrase = {
    "pass": "≥ 0 (passes)",
    "fail": "< 0 (fails)",
    "no_data": "CI unavailable",
}[gate1_status]
gate1_evidence = f"Sharpe CI lower bound = {_fmt(gate1_lo, '.3f')} ({_gate1_phrase})"
gate2_ci_status = ci_status(he["sharpe_diff_ci95_lo"], he["sharpe_diff_ci95_hi"])
gate2_status = gate2_holdout_diff_not_excludes_zero_negatively(gate2_ci_status, he["sharpe_diff"])
gate2_evidence = (
    f"Holdout strategy vs EW diff-Sharpe = "
    f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])} "
    f"({gate2_ci_status})"
)

# 显示文字：策略终止条件的判定：
print("Kill-condition gates:")
# 显示文字：[`{fmt_gate(gate1_status)}`] 验证期夏普比率置信区间下界 ≥ 0：
print(f"  [{fmt_gate(gate1_status)}] Validation Sharpe CI lower bound ≥ 0:")
print(f"      {gate1_evidence}")
# 显示文字：[`{fmt_gate(gate2_status)}`] 留出期策略差值的置信区间没有完全落在零以下：
print(f"  [{fmt_gate(gate2_status)}] Holdout strategy CI does not exclude zero negatively:")
print(f"      {gate2_evidence}")

# %% [markdown]
# **本分析无法回答的问题。** sp500_options 的留出窗口仅覆盖 2021 这一个日历年，当年的市场环境可能对等权跨式组合标的池异常有利。留出期太短，又局限于特定市场状态，无法据此判断长期表现。验证期与留出期之差的置信区间很宽，这更多反映了该市场状态下样本量小，而非长期表现的不确定性。根据 `memory/UNCERTAINTY_ARCHITECTURE.md`，选择偏差核算记录在 `cohort_metrics` 中。DSR raw / MP / ER、PBO、k_variants、expected_max_sharpe 和 min_trl_periods 均取自精确定义的跨模型族候选组（等权基准，ret_to_expiry），第 3 节以该组自身排名第一的配置标识报告这些指标。线性模型族单独计算 PBO 时只有两种 CSCV 组合，因此不报告该项指标。两行接近零且非负的结果仍与候选组层面的 DSR_ER 未能确认优势这一判断相符。第二层因子归因采用 FF5+MOM，该模型在结构上无法完整解释做空波动率策略的收益：gamma、vega 和 theta 敞口均不在这些因子的线性张成空间内。适合该策略的是以波动率为核心的归因模型（VIX/VVIX/期限结构/VRP），其构建见第 20 章。仅读取登记库无法评估 `setup.yaml` 中定义的策略终止条件（vrp_compression / gamma_loss_dominance / cost_erosion），因此本笔记本采用通用的置信区间判定条件代替。

# %% [markdown]
# **衔接第 20 章。** 本案例向第 20 章笔记本 04 的“计入成本后能否存续”比较提供股票期权 HTM 数据点。待案例记录冻结后，§6 的留出策略与等权基准比较将用于第 20 章笔记本 05 的衰减分类表。

# %% [markdown]
# 编码获选配置的标识及其运行规范。

# %%
rank1_assessment = {
    "family": RANK1_FAMILY,
    "config_name": RANK1_CONFIG,
    "label": PRIMARY_LABEL,
    "stage": _lineage["val_stage"],
    "prediction_hash": TOP_PHASH,
    "validation_backtest_hash": TOP_HASH,
    "holdout_backtest_hash": HO_HASH,
    "signal_method": SIGNAL_METHOD,
    "allocator": ALLOCATOR_METHOD,
    "top_k": TOP_K,
    "universe_filter": UNIVERSE_FILTER,
    "cascade_rung": CASCADE_RUNG,
    "rebalance_cadence": setup["decision"]["entry_cadence"],
    "rebalance_step_weeks": setup["labels"]["rebalance_step"][PRIMARY_LABEL],
    "hedge_cadence": setup["decision"]["hedge_cadence"],
    "exit_rule": setup["decision"]["exit_time"],
}

# %% [markdown]
# 保留选定配置的主要指标和相应不确定性。

# %%
headline_assessment = {
    "sharpe": {
        "point": val_full["sharpe"],
        "ci95_lo": val_full["sharpe_ci95_lo"],
        "ci95_hi": val_full["sharpe_ci95_hi"],
        "ci_status": sharpe_status,
    },
    "sortino": {
        "point": val_full["sortino"],
        "ci95_lo": val_full["sortino_ci95_lo"],
        "ci95_hi": val_full["sortino_ci95_hi"],
        "ci_status": sortino_status,
    },
    "ann_return": {
        "point": val_full["cagr"],
        "ci95_lo": val_full["ann_return_ci95_lo"],
        "ci95_hi": val_full["ann_return_ci95_hi"],
        "ci_status": ann_status,
    },
    "max_drawdown": {
        "point": val_full["max_drawdown"],
        "ci95_lo": val_full["max_dd_ci95_lo"],
        "ci95_hi": val_full["max_dd_ci95_hi"],
        "ci_status": mdd_status,
    },
    "psr_pvalue": val_full["psr_pvalue"],
    "bootstrap_block_length": int(val_full["bootstrap_block_length"]),
    "bootstrap_n": int(val_full["bootstrap_n"]),
    "validation_window_periods": int(val_full["n_periods"]),
    "cumulative_entry_cost_premium_units": val_full["cumulative_entry_cost"],
    "cumulative_hedge_cost_premium_units": val_full["cumulative_hedge_cost"],
    "n_rebalance_dates": int(val_full["n_rebalance_dates"]),
}

# %% [markdown]
# 记录准确的搜索候选组，以及正确归属于它的 DSR 和 PBO 诊断。

# %%
selection_assessment = {
    "architecture": "cohort_metrics",
    # 两项都从上方实际取得的记录推导。过去此处常量写成了信号阶段及主标签，但候选组是按选定配置的实际阶段提取的，导致序列化的评估把配置阶段候选组归到了基准阶段。
    "cohort_layer": f"stagelabel/({_lineage['val_stage']}, {PRIMARY_LABEL})",
    "metric_subject": (
        f"cross-family {_lineage['val_stage']} leader "
        f"{SEARCH_COHORT['leader_config_name']} ({SEARCH_COHORT['leader_hash']})"
    ),
    "carrier_hash": TOP_HASH,
    "applies_to_current_carrier": SEARCH_ATTRIBUTION["applies_to_carrier"],
    "k_variants": int(SEARCH_COHORT["k_variants"]),
    "dsr_raw": SEARCH_COHORT["dsr_raw"],
    "dsr_raw_pvalue": SEARCH_COHORT["dsr_raw_pvalue"],
    "dsr_mp": SEARCH_COHORT["dsr_mp"],
    "dsr_mp_pvalue": SEARCH_COHORT["dsr_mp_pvalue"],
    "dsr_er": SEARCH_COHORT["dsr_er"],
    "dsr_er_pvalue": SEARCH_COHORT["dsr_er_pvalue"],
    "expected_max_sharpe_raw": SEARCH_COHORT["expected_max_sharpe_raw"],
    "expected_max_sharpe_mp": SEARCH_COHORT["expected_max_sharpe_mp"],
    "expected_max_sharpe_er": SEARCH_COHORT["expected_max_sharpe_er"],
    "min_trl_periods_raw": SEARCH_COHORT["min_trl_periods_raw"],
    "min_trl_periods_mp": SEARCH_COHORT["min_trl_periods_mp"],
    "min_trl_periods_er": SEARCH_COHORT["min_trl_periods_er"],
    "family_pbo": PBO_REPORT["value"],
    "family_pbo_status": PBO_REPORT["status"],
    "family_pbo_n_combinations": PBO_REPORT["n_combinations"],
    "family_pbo_n_folds": FAMILY_COHORT["pbo_n_folds"] if FAMILY_COHORT else None,
    "leader_hash": SEARCH_COHORT["leader_hash"],
    "leader_config_name": SEARCH_COHORT["leader_config_name"],
    "reading": (
        f"The exact cross-family search has K={int(SEARCH_COHORT['k_variants'])} and "
        f"DSR_ER={SEARCH_COHORT['dsr_er']:+.3f} "
        f"(p={SEARCH_COHORT['dsr_er_pvalue']:.3f}); its leader is "
        f"{SEARCH_COHORT['leader_hash']}, not the selected configuration {TOP_HASH}. "
        f"Linear-family PBO is not interpreted because its CSCV count is "
        f"{PBO_REPORT['n_combinations']}, below the reporting minimum."
    ),
}

# %% [markdown]
# FF5+MOM 遗漏期权特有波动率敞口，因此将其归因标为诊断用途。

# %%
factor_assessment = {
    "status": "diagnostic_only",
    "model": "ff5_mom_hac",
    "n_obs": int(_reg["n_obs"]),
    "r_squared": float(_reg["r_squared"]),
    "alpha_annualized": float(_reg["alpha_annualized"]),
    "alpha_t_stat": float(_reg["alpha_t_stat"]),
    "alpha_p_value": float(_reg["alpha_p_value"]),
    "betas": {k: float(v) for k, v in _reg["betas"].items()},
    "reason": (
        "FF5+MOM is structurally incomplete for a short-vol options strategy: "
        "gamma, vega, theta drive option premium returns and are orthogonal to "
        "linear equity factor loadings. The alpha point estimate is not "
        "interpretable as factor-adjusted edge. A volatility-native attribution "
        "(VIX, VVIX, term-structure, VRP) is the appropriate model and lives in Ch20."
    ),
}

# %% [markdown]
# 将等权基准比较与诊断性的因子归因合并。

# %%
benchmark_assessment = {
    "benchmark_name": "equal_weight_universe",
    "benchmark_validation_sharpe": ew_val["sharpe"],
    "benchmark_validation_cagr": ew_val["cagr"],
    "benchmark_validation_n_periods": int(ew_val["n_periods"]),
    "benchmark_holdout_sharpe": ew_ho["sharpe"],
    "benchmark_holdout_cagr": ew_ho["cagr"],
    "benchmark_holdout_n_periods": int(ew_ho["n_periods"]),
    "placebo_alpha_annualized": float(alpha_daily * PERIODS_PER_YEAR),
    "placebo_alpha_t_hac": float(alpha_t),
    "placebo_alpha_p_hac": float(alpha_p),
    "placebo_beta_ew": float(beta_ew),
    "factor_attribution": factor_assessment,
}

# %% [markdown]
# 记录正式采用的唯一一次留出结果，连同两项已存配对比较。

# %%
holdout_assessment = {
    "val_hash": TOP_HASH,
    "holdout_hash": HO_HASH,
    "pair_kind": "val_rank1_self",
    "sharpe_diff": vh["sharpe_diff"],
    "sharpe_diff_ci95_lo": vh["sharpe_diff_ci95_lo"],
    "sharpe_diff_ci95_hi": vh["sharpe_diff_ci95_hi"],
    "sharpe_diff_p_value": vh["p_value"],
    "info_ratio": vh["info_ratio"],
    "decay_classification": ci_status(vh["sharpe_diff_ci95_lo"], vh["sharpe_diff_ci95_hi"]),
    "paired_metrics_status": (
        "populated" if vh["sharpe_diff"] is not None else "empty_post_purge_2026_05_17"
    ),
    "vs_ew_holdout": {
        "sharpe_diff": he["sharpe_diff"],
        "sharpe_diff_ci95_lo": he["sharpe_diff_ci95_lo"],
        "sharpe_diff_ci95_hi": he["sharpe_diff_ci95_hi"],
        "p_value": he["p_value"],
        "info_ratio": he["info_ratio"],
        "ci_status": ci_status(he["sharpe_diff_ci95_lo"], he["sharpe_diff_ci95_hi"]),
        "paired_metrics_status": (
            "populated" if he["sharpe_diff_ci95_lo"] is not None else "empty_post_purge_2026_05_17"
        ),
    },
}

# %% [markdown]
# 保留案例评估实际使用的完整搜索范围及其背景。

# %%
search_ctx = ctx
search_assessment = {
    "total_signal_backtests_all_labels": int(search_ctx["total"]),
    "median_sharpe_all_labels": search_ctx["median_sharpe"],
    "p90_sharpe_all_labels": search_ctx["p90_sharpe"],
    "pct_positive_all_labels": search_ctx["pct_positive"],
    "ret_to_expiry_only": {
        "n_backtests": int(family_summary["n"].sum()),
        "n_families_with_any_positive_sharpe": int((family_summary["sharpe_max"] > 0).sum()),
    },
}

# %% [markdown]
# 序列化通用条件检查结果，不将其提升为跨案例结论。

# %%
gate_assessment = {
    "validation_sharpe_ci_lower_bound_geq_zero": gate_passes(gate1_status),
    "holdout_vs_ew_ci_does_not_exclude_zero_negatively": gate_passes(gate2_status),
}

# %% [markdown]
# 向下游使用者指出可采用的、已经冻结的案例级结果。

# %%
ch20_handoff = {
    "contributes_to": [
        "Ch20 nb04 - cost-survival comparison (equity-options HTM datapoint)",
        "Ch20 nb05 - decay-classification table ('strategy below universe' entry)",
    ],
    "asset_class_label": "equity_options",
    "rebalance_step_weeks": setup["labels"]["rebalance_step"][PRIMARY_LABEL],
}

# %% [markdown]
# 汇总并写入最终的案例级策略评估。

# %%
assessment = {
    "case_study": CASE_STUDY,
    "primary_label": PRIMARY_LABEL,
    "spine_version": "v1",
    "rank1": rank1_assessment,
    "headline_performance": headline_assessment,
    "selection_bias": selection_assessment,
    "benchmark_relative": benchmark_assessment,
    "holdout_decay": holdout_assessment,
    "search_context": search_assessment,
    "kill_gates": gate_assessment,
    "ch20_handoff": ch20_handoff,
}
assessment_path = write_strategy_assessment(CASE_STUDY, assessment)
# 显示文字：strategy_assessment.json 已写入：`{assessment_path}`
print(f"strategy_assessment.json written to: {assessment_path}")
