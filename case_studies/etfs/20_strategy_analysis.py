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
# <a id="etfs---strategy-analysis"></a>
#
# # ETF 策略分析
#
# 本篇读取 ETF 案例登记的整条流程，从信号扫描一直到叠加风险控制的每一项回测，汇总为一份策略评估。每个指标都带有分块自助法（block bootstrap）置信区间；比较两种策略时，采用配对自助法，而非直接将两个点估计相减。对留出期的最终核验也按同一思路解读。跨案例的比较留到第 20 章。
#
# **学习目标**
#
# - 直接从登记库读取包含不确定性的回测指标，包括夏普比率及其区间、概率夏普比率（PSR）和折减夏普比率（DSR），避免只抄点估计。
# - 跟踪同一策略配置的四个阶段（信号、配置、成本和风险），使用配对自助法比较阶段间的变化。
# - 将等权 ETF 基准分别截取到验证期和留出期，既用于叠加绘制权益曲线，也用于留出期内策略与基准的配对检验。
# - 做两层相对基准诊断：第 1 层通过 PortfolioAnalysis 测量相对于等权 ETF 基准的 alpha、beta 和信息比率（IR）；第 2 层使用 FF5+MOM 作因子归因，并以安慰剂组合为对照。候选 ETF 横跨股票、债券、商品、货币，因此这组因子的 R² 在结构上就受到限制。安慰剂基准有助于区分由投资范围本身带来的因子敞口与筛选带来的敞口。
#
# **对应书中章节**：第 20 章 §20.1（本篇 §9 的交接结果供第 20 章作跨案例汇总）。
#
# **前置条件**：案例流程已运行到 `19_holdout_backtest`，并具备锁定的登记库（`case_studies/etfs/run_log/registry.db`）。
#
# **范围**：不训练模型，也不重新做回测。但本篇会写入两张派生表 `cohort_metrics` 和 `backtest_paired_metrics`；这是有意设计的，因此它并非只读分析。
#
# 两张表均从已有回测推导：一张记录各候选组的选择偏差统计量，一张记录已登记收益序列的配对自助比较。不会重新拟合任何模型，也不会增加任何回测。如果改在第 20 章遍历所有案例的笔记本中生成这些表，按顺序学习的人就得先运行后面的章节才能理解本案例的策略分析，两张表在此之前都会是空的。一道必须先运行后续章节才读得懂的步骤，不能算作独立的一步。因此由本篇这个能看到全部阶段的笔记本来生成它们，重复运行时只补算缺少的内容。

# %%
# 中文说明
# ETF 策略分析。
"""ETFs - Strategy Analysis."""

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

from case_studies.research import open_study, split_unpublished_members
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.benchmark import load_benchmark_metrics, load_benchmark_returns
from case_studies.utils.cohort_metrics import compute_and_register
from case_studies.utils.factor_attribution import (
    compute_bootstrap_ci,
    compute_rolling_exposures,
    format_attribution_summary,
    load_factor_data,
    plot_attribution_waterfall,
    plot_rolling_exposures,
    run_factor_regression,
    run_placebo_benchmark,
)
from case_studies.utils.paired_metrics import populate_paired_metrics
from case_studies.utils.registry import (
    load_backtest_fold_metrics,
    load_backtest_metrics,
    load_paired_metrics,
    load_prediction_index,
)
from case_studies.utils.strategy_analysis import (
    ci_status,
    compute_operating_profile,
    fmt_gate,
    gate1_validation_sharpe_geq_zero,
    gate2_holdout_diff_not_excludes_zero_negatively,
    gate_passes,
    plot_concentration_curve,
    plot_equity_drawdown,
    plot_sharpe_waterfall,
    resolve_holdout_self_backtest,
    resolve_solvent_carrier,
    write_strategy_assessment,
)
from case_studies.utils.uncertainty import STAGE_SEQUENCE, descends_from
from utils.paths import get_case_study_dir, get_output_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
# MAX_SYMBOLS 已删除，下方从未读取它。声明了实际上不生效的上限比没有上限更糟：读者设置上限后，程序仍会完整运行，也不会提示。保留的两个名称会被测试框架读取——tests/pm_helpers.py 中的 `_declares_tier_and_workspace` 明确查找这两个名称——所以下文即使没有直接引用，也要保留它们的绑定。缺少二者，正式数据分支就会原地重新生成文件，但 CI 检出的仓库没有所需的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析任何路径或读取登记库之前，先打开研究实例。预览模式下，这会激活工作区，并在整个进程内重设 `ML4T_OUTPUT_DIR`。若先创建 `CASE_DIR` 或 `BacktestExplorer`，它们会指向发布版登记库，而之后的代码却读取预览版登记库。

# %%
CASE_STUDY = "etfs"
PRIMARY_LABEL = "fwd_ret_21d"
PERIODS_PER_YEAR = 252  # 纽约证券交易所日历，日频 K 线
study = open_study(CASE_STUDY, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY)
OUTPUT_DIR = get_output_dir(20, CASE_STUDY)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

explorer = BacktestExplorer(CASE_STUDY)
print(explorer)

# %% [markdown]
# **哪些预测集仍是发布者当前认可的版本？** 重新拟合会以同一个候选集合名称发布第二代结果，而被替代的旧一代仍留在登记库中：记录完整，在未改变的模式版本下也依旧有效，并保留此前扫描为它登记的一切回测。本篇描述的配置是在这个池中按回测夏普比率选出的；如果不查版本沿革，分析对象就可能是本案例已经停止发布的策略。

# %%
LIVE_PREDICTIONS = (
    split_unpublished_members(
        study,
        load_prediction_index(CASE_STUDY, split="validation"),
    )
    .live["prediction_hash"]
    .to_list()
)
if not LIVE_PREDICTIONS:
    raise RuntimeError(
        f"no live prediction sets for {CASE_STUDY}/validation; run the model stage and "
        "14_backtest first"
    )
# 显示文字：当前有效的预测集数量：`{len(LIVE_PREDICTIONS):,}`
print(f"Live prediction sets: {len(LIVE_PREDICTIONS):,}")

# 两张派生表都分两批填入：资产配置、成本和风险阶段完成后才有阶段间比较，留出期评估完成后才有留出期的各类比较。因此，判断条件是本篇读取的所有类型是否都已齐备，而非表中是否存在任意一行。
PAIRED_KINDS = (
    "signal_leader",
    "allocation_leader",
    "cost_sensitivity_leader",
    "val_rank1_self",
    "equal_weight_holdout_side_artifact",
)
COHORT_TYPES = ("family", "stagelabel", "label")


def _derived_table_state() -> tuple[set[str], set[str]]:
    # 中文说明
    # 列出登记库中已经存在的配对比较类型和候选组统计粒度。
    """Which paired kinds and cohort granularities the registry already holds."""
    with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        kinds = (
            {
                r[0]
                for r in db.execute("SELECT DISTINCT benchmark_kind FROM backtest_paired_metrics")
            }
            if "backtest_paired_metrics" in tables
            else set()
        )
        cohorts = (
            {r[0] for r in db.execute("SELECT DISTINCT cohort_type FROM cohort_metrics")}
            if "cohort_metrics" in tables
            else set()
        )
    return kinds, cohorts


def _stale_derived_rows(live: list[str]) -> tuple[int, int]:
    # 中文说明
    # 查找以本篇未列为当前有效的对象为基础构建的派生记录。
    #
    # 每个枚举类型都有记录，只能证明这些表构建过，不能证明它们基于本篇当前报告的候选总体。重新拟合会使上一轮的领先配置所属版本退役，但它对应的候选组与配对记录会保留在原来的枚举类型下。
    #
    # 领先者和挑战者只是直接可见的两端。即使候选组的领先者仍有效，只要参与校正的任一变体来自已退役的预测集，试验次数和折减夏普比率就可能不再有效，整组结果也已过期。配对比较中，如果作差的基准一侧已经退役，这对结果同样过期。`member_digest` 保存候选组成员的摘要；如果缺少摘要，也就无法证明全组仍然有效，应重新计算，不能径直采用。
    #
    # 这里无法直接查询组内成员：`backtest_runs` 既不存标签，也不存模型族。因此，实际检验的是该候选组所在阶段是否仍有任何已退役回测。`compute_and_register` 会刷新整张表，而非只更新一行；触发条件过于保守最多多算一次，却不会发布过期数字。
    """Derived rows built over anything this notebook does not report as live.

    Presence of every enum value says the tables were built; it does not say they were built
    over the population this notebook reports. A refit retires the generation a previous run
    led with, and its cohort and paired rows survive intact under those same enum values.

    A leader and a challenger are the visible halves. A cohort is also stale when a retired
    prediction is one of the variants the correction was computed over - the leader can be
    live while the trial count and the deflated Sharpe are not - and a pair is also stale
    when its benchmark side is retired, which is the side the difference is measured
    against. `member_digest` records the cohort's members, so a cohort whose digest is
    absent cannot be shown to be live either and is recomputed rather than trusted.

    Cohort membership is not queryable here - `backtest_runs` carries neither label nor
    family - so the membership test is that the cohort's stage still holds a retired
    backtest at all. `compute_and_register` refreshes the whole table rather than one row,
    so triggering it too readily costs a recompute and can never report a stale number.
    """
    with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        payload = json.dumps(live)
        stale_cohort = (
            db.execute(
                """
                SELECT COUNT(*) FROM cohort_metrics cm
                WHERE cm.member_digest IS NULL
                   OR cm.leader_hash IN (
                          SELECT backtest_hash FROM backtest_runs
                          WHERE prediction_hash NOT IN (SELECT value FROM json_each(?1))
                      )
                   OR EXISTS (
                          SELECT 1 FROM backtest_runs r
                          WHERE r.stage IS cm.stage
                            AND r.prediction_hash NOT IN (SELECT value FROM json_each(?1))
                      )
                """,
                (payload,),
            ).fetchone()[0]
            if "cohort_metrics" in tables
            else 0
        )
        stale_paired = (
            db.execute(
                """
                SELECT COUNT(*) FROM backtest_paired_metrics pm
                WHERE pm.challenger_hash IN (
                          SELECT backtest_hash FROM backtest_runs
                          WHERE prediction_hash NOT IN (SELECT value FROM json_each(?1))
                      )
                   OR pm.benchmark_hash IN (
                          SELECT backtest_hash FROM backtest_runs
                          WHERE prediction_hash NOT IN (SELECT value FROM json_each(?1))
                      )
                """,
                (payload,),
            ).fetchone()[0]
            if "backtest_paired_metrics" in tables
            else 0
        )
    return stale_cohort, stale_paired


# §1 报告验证各阶段排名第一的配置，下方生成配对指标的程序也必须明确获知该配置。否则它会自行按原始夏普比率对登记库排序，相当于另设一套选择器；既不会在有共形候选时按共同时间戳重新排名，也不会施加解析器规定的限制。两种排序当前在这个登记库上恰好一致，因此已发布的行是正确的；但 etfs 现在已有第二个完成所有回测的标签，排序一致只是当前登记库的事实，并非任一规则所保证。因此这里先解析选择结果，再写出任何数据，并明确要求两个排名一致，而不是假定一致。

# %%
_HOLDOUT_STAGES = ("signal", "allocation", "risk_overlay")
_FIELD = (
    pl.concat(
        [
            explorer.best(stage=s, top_n=2000, prediction_hashes=LIVE_PREDICTIONS)
            for s in _HOLDOUT_STAGES
        ],
        how="diagonal_relaxed",
    )
    .filter(pl.col("family") != "benchmark")
    .sort("sharpe", descending=True)
    .unique(subset=["prediction_hash"], keep="first", maintain_order=True)
)
ADMITTED = frozenset(_FIELD["backtest_hash"].to_list())
top_signal = _FIELD.head(1)
TOP_HASH = top_signal.row(0, named=True)["backtest_hash"]
TOP_PHASH = top_signal.row(0, named=True)["prediction_hash"]
RANK1_FAMILY = top_signal.row(0, named=True)["family"]
RANK1_CONFIG = top_signal.row(0, named=True)["config_name"]
# 本案例声明的各个标签都进行了等权回测，并在同一处竞争；胜出的标签决定下方所有结果按哪个标签索引。过去直接读取 `labels.primary` 只是恰好读对了，etfs 现在的第二个标签也已完成回测，不能继续依赖这种巧合。仍保留原先声明的主要标签，以便指出它与实际胜出标签何时不同。
SELECTED_LABEL = top_signal.row(0, named=True)["label"]

# 解析器接收的是与本篇相同的候选范围，而非整座登记库。有共形候选时，它会按各候选共同具有的时间戳重新排名；如果放入本篇根本未接纳的一行，那一行也会决定交集覆盖多长，从而左右已接纳的候选中谁胜出。
#
# 使用 `resolve_solvent_carrier` 而非仅解析版本沿革的函数，以便拒绝账户净值曾降到零的配置，而不将其列为胜出策略。一个没有追加保证金约束的多空账户可能在资金穿零后继续复利计算；从那以后产生的所有指标，包括足以登顶的高夏普比率，都只是对一笔实际上已经不存在的余额进行算术运算。
CARRIER = resolve_solvent_carrier(CASE_STUDY, admitted=ADMITTED)
if CARRIER["val_backtest_hash"] != TOP_HASH:
    raise RuntimeError(
        "this notebook's ranking and the canonical resolver disagree on the selected configuration: "
        f"{TOP_HASH} against {CARRIER['val_backtest_hash']}. Everything below reports the "
        "first and the paired rows would be written against the second, so the decay would "
        "compare the right holdout against a different strategy."
    )

# %%
have_kinds, have_cohorts = _derived_table_state()
stale_cohort, stale_paired = _stale_derived_rows(LIVE_PREDICTIONS)
missing_kinds = sorted(set(PAIRED_KINDS) - have_kinds)
missing_cohorts = sorted(set(COHORT_TYPES) - have_cohorts)
if missing_cohorts or stale_cohort:
    reason = (
        f"{len(missing_cohorts)} granularity(ies) missing"
        if missing_cohorts
        else f"{stale_cohort} row(s) led by a retired prediction"
    )
    counts = compute_and_register(CASE_STUDY, prediction_hashes=LIVE_PREDICTIONS)
    # 显示文字：cohort_metrics：重新计算 `{sum(counts.values())}` 行，涉及 `{sorted(counts)}`（`{reason}`）
    print(
        f"cohort_metrics: recomputed {sum(counts.values())} rows across {sorted(counts)} ({reason})"
    )
else:
    # 显示文字：cohort_metrics：已具备 `{len(have_cohorts)}` 种汇总粒度，且所有领先者均为当前有效版本，无须重新计算
    print(
        f"cohort_metrics: {len(have_cohorts)} granularities present and every leader is live, "
        "nothing recomputed"
    )
if missing_kinds or stale_paired:
    reason = (
        f"missing {', '.join(missing_kinds)}"
        if missing_kinds
        else f"{stale_paired} pair(s) challenged by a retired prediction"
    )
    # `replace_all=False` 表示增量写入：本次调用未产生的配对仍然保留。本篇一直如此处理，这里明确说明，是因为该参数决定读者下方加载的表中究竟含有哪些记录。
    rows = populate_paired_metrics(
        CASE_STUDY,
        prediction_hashes=LIVE_PREDICTIONS,
        carrier=CARRIER,
        replace_all=False,
    )
    written = sum(1 for r in rows if "skip" not in r)
    # 显示文字：backtest_paired_metrics：已写入 `{written}` 对比较（`{reason}`）
    print(f"backtest_paired_metrics: wrote {written} pairs ({reason})")
else:
    # 显示文字：backtest_paired_metrics：本篇读取的所有类型均已存在，且所有挑战者均为当前有效版本，无须重新计算
    print(
        "backtest_paired_metrics: every kind this notebook reads is present and every "
        "challenger is live, nothing recomputed"
    )

# 两套生成程序都采用增量写入：写下本轮候选总体产生的记录，其他行原地保留。因此上面的重建不能移除基于已退役版本生成的候选组或配对数据。若只复查是否具有全部*类型*，仍含旧记录的表也会被判为正常。这里重新执行过期检查，并明确报告还剩多少旧数据。
#
# 两套生成程序都没有被要求清理旧行。`_prune_paired_metrics` 会删除不属于本轮写出集合的所有记录。如果本轮只处理某一个标签的当前有效预测，就没有写出第 20 章为其他标签登记的配对；按这个不完整集合做清理，会误删其他标签的数据。不论是否保留，这些旧行在本篇都不会生效：下方每处读取都根据当前有效策略沿革中明确给出的挑战者哈希值定位配对，绝不会扫描整表寻找，因此不会读到旧行。这里要把这一点说清楚，因为安全性是本笔记本读取方式的性质，并非这张表本身的性质。
residual_cohort, residual_paired = _stale_derived_rows(LIVE_PREDICTIONS)
if residual_cohort or residual_paired:
    # 显示文字：派生表中仍有来自退役版本的 `{residual_cohort}` 条候选组记录和 `{residual_paired}` 对比较；下文不会解析到它们
    print(
        f"derived tables still hold {residual_cohort} cohort row(s) and {residual_paired} "
        "pair(s) from retired generations; no reader below resolves either"
    )
else:
    # 显示文字：派生表中没有来自退役版本的记录
    print("derived tables hold no rows from retired generations")

have_kinds, have_cohorts = _derived_table_state()
STILL_MISSING_KINDS = sorted(set(PAIRED_KINDS) - have_kinds)
if STILL_MISSING_KINDS:
    # 这里直接指出缺少哪些比较类型，以免读者直到八个单元格之后才看到空数据框。只有完成留出期评估后，才会有留出期的比较类型。缺少这些类型说明留出期评估这一步尚未运行，并不表示当前的策略分析失败。
    # 显示文字：仍不可用：`{', '.join(STILL_MISSING_KINDS)}`
    print(f"  still unavailable: {', '.join(STILL_MISSING_KINDS)}")


def _fmt_ci(point: float | None, lo: float | None, hi: float | None, fmt: str = ".3f") -> str:
    # 中文说明
    # 紧凑的 `point [lo, hi]` 格式化函数，能安全处理 NULL。
    """Compact `point [lo, hi]` formatter with NULL-safety."""
    if point is None:
        return "-"
    p = format(point, fmt)
    if lo is None or hi is None:
        return f"{p} [-, -]"
    return f"{p} [{format(lo, fmt)}, {format(hi, fmt)}]"


def _fmt(val: float | None, fmt: str = ".4f") -> str:
    return "-" if val is None else format(val, fmt)


# 下方从 `champion_lineage` 读取各阶段的过渡；该函数在每个阶段独立选取夏普比率最高的回测。因此，两条相邻记录只保证使用同一个预测，其他方面未必相同。`populate_paired_metrics` 在构建记录时就说明了这一点：“该配对是阶段间的比较，并未证明二者具有父子继承关系。” `backtest_paired_metrics` 不记录究竟改变了哪些维度，因此三个维度同时改变产生的差异，与只改变一个维度产生的差异，会以完全相同的格式存储和读取。
#
# 成本阶段提供了一个实际例子。`cost_sensitivity` 是单调变化的成本网格：把同一策略按十七种成本水平重新计价。在本案例和其他所有案例中，它的夏普比率最大值按构造就出现在零成本处。若称之为“成本阶段的领先者”，就会把由配置阶段到成本阶段的比较，变成对同一组收益关闭交易摩擦前后的比较，并将省下来的成本误报成成本模型创造的收益。区间很窄、p 值为零，正因为两条序列几乎相同；这是比较方式的性质，并不是支持成本模型有增益的证据。
#
# 因此，每次阶段过渡都打印实际上不同的维度；如果同时有多个维度变化，解读就必须附加相应条件。
_COST_KEYS = ("commission", "slippage")


def _axes(backtest_hash: str) -> dict:
    # 中文说明
    # 从已存储的策略规范中读取一次已登记回测可供比较的各个维度。
    """The comparable axes of one registered backtest, read from its stored specification."""
    with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as db:
        row = db.execute(
            "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?", (backtest_hash,)
        ).fetchone()
    if row is None or not row[0]:
        return {}
    spec = json.loads(row[0])
    config = spec.get("backtest_config", {})
    strategy = spec.get("strategy", {})
    axes = {
        "allocator": strategy.get("allocation", {}).get("method"),
        "concentration": strategy.get("signal", {}).get("top_k"),
        "risk overlay": (strategy.get("risk") or {}).get("name"),
    }
    for key in _COST_KEYS:
        axes[key] = json.dumps(config.get(key, {}), sort_keys=True)
    return axes


def _priced(axes: dict) -> bool:
    # 中文说明
    # 判断这次回测是否收取了任何交易成本。
    """Whether this backtest charges anything at all to trade."""
    for key in _COST_KEYS:
        model = json.loads(axes.get(key) or "{}")
        if any(type(v) in (int, float) and v > 0 for v in model.values()):
            return True
    return False


def _changed(challenger_hash: str, benchmark_hash: str) -> list[str]:
    # 中文说明
    # 按解读顺序列出阶段过渡两侧存在差异的维度。
    """Which axes differ between a transition's two sides, in reading order."""
    chal, bench = _axes(challenger_hash), _axes(benchmark_hash)
    if not chal or not bench:
        return []
    moved = [name for name in chal if chal[name] != bench[name]]
    # 这里两个成本键总是一起变化，描述的是同一个决策，因此合并视为一个维度。
    if set(_COST_KEYS) <= set(moved):
        moved = [m for m in moved if m not in _COST_KEYS] + ["cost model"]
    return moved


# %% [markdown]
# <a id="1-what-the-strategy-phase-inherits"></a>
#
# ## §1 策略阶段继承了什么？
#
# 策略阶段并不挑选模型，而是接收已选出的一个配置：在具有留出期评估资格的各阶段中，**验证期回测夏普比率最高的完整配置**。配置包含模型、标签、特征集、回测设置及任何叠加的风险控制，检查点也是配置的一部分。下文描述这一个配置，不再比较候选。请留意作出选择的是哪一个指标：不是信息系数，这里没有用它排序；也不是某一章最醒目的指标。[`13_model_analysis`](13_model_analysis.ipynb) 描述候选总体，真正的选择发生在回测阶段。
#
# 下方打印的预测侧信息系数，为后续所有结论提供上游判断依据。如果策略所交易的排序无法与零信号可靠地区分，那么看似出色的策略夏普比率说明的是组合构建和特定时期的表现，不能归功于信号本身。判断属于哪种情况，要看 IC 的区间。

# %%
_db = CASE_DIR / "run_log" / "registry.db"
with sqlite3.connect(str(_db)) as _con:
    _row = _con.execute(
        "SELECT ic_mean_daily, ic_ci_lo, ic_ci_hi, ic_t_hac, ic_p_hac, ic_n_days, "
        "ic_hac_lag, ic_pct_positive "
        "FROM prediction_metrics WHERE prediction_hash = ?",
        (TOP_PHASH,),
    ).fetchone()
ic_mean, ic_lo, ic_hi, ic_t, ic_p, ic_ndays, ic_lag, ic_pct = _row

# 显示文字：排名第 1：模型族 = `{RANK1_FAMILY}`，配置 = `{RANK1_CONFIG}`，标签 = `{SELECTED_LABEL}`
print(f"Rank-1: family={RANK1_FAMILY}, config={RANK1_CONFIG}, label={SELECTED_LABEL}")
print(f"        prediction_hash={TOP_PHASH}, backtest_hash={TOP_HASH}")
print()
# 显示文字：按日汇总的 IC（验证期）：
print("Daily-pooled IC (validation):")
# 显示文字：IC = `{_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}`（HAC，滞后阶数 = `{int(ic_lag)}`）
print(f"  IC = {_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}  (HAC, lag={int(ic_lag)})")
print(f"  t_HAC = {ic_t:.3f}, p_HAC = {ic_p:.3f}")
print(f"  n_days = {int(ic_ndays)}, pct_positive = {ic_pct:.1%}")
# 显示文字：置信区间状态：`{ci_status(ic_lo, ic_hi)}`
print(f"  CI status: {ci_status(ic_lo, ic_hi)}")

# %% [markdown]
# **先读区间，再看点估计。** 按日汇总的 IC，是对标签期限相互重叠时各日横截面秩相关求平均。相邻日期并不独立，只有通过 HAC 校正，区间才有可解释性。要问的是区间是否排除零。本面板上的 IC 幅度无论如何都不大，因为每个工具本身已是分散投资的组合，剩下可排序的特有变动有限。
#
# **不同答案意味着什么？** 若区间位于零以上，就有理由预期 §3 的策略夏普比率也应有可信支持；如果没有，值得追查原因。若区间跨零，则情况相反：§3 无论报告什么，都得不到上游信号的支持，看似不错的夏普比率更需要解释，而非庆祝。
#
# **`setup.yaml` 没有声明终止条件。** §9 检查两道通用门槛：验证期夏普区间的下界与零相比如何；留出期策略相对等权基准的配对区间是否在负值一侧排除了零。两项均报告通过、部分通过或失败，任一结果都不等于对策略整体下定论。

# %% [markdown]
# <a id="2-where-the-leader-sits-in-the-search-that-produced-it"></a>
#
# ## §2 领先者在产生它的这次搜索中处于什么位置？
#
# 领先者是一次搜索的最大值；搜索最大值不同于事先选定某个策略的表现。下表把它放回原来的背景中：信号阶段一共产生多少次回测，它们的夏普比率如何分布，领先者比该分布的中间水平高出多少。
#
# 分布越宽，尝试的配置越多，领先者的优势中归因于多次搜索的部分就越大。§9 中经选择校正的统计量直接衡量这项代价；本节先展示这些统计量要校正的是怎样的分布。

# %%
ctx = explorer.search_context("signal", prediction_hashes=LIVE_PREDICTIONS)
search_table = pl.DataFrame(
    [
        {"metric": "Total signal backtests", "value": f"{ctx['total']:,}"},
        {"metric": "Mean Sharpe", "value": f"{ctx['mean_sharpe']:.3f}"},
        {"metric": "Median Sharpe", "value": f"{ctx['median_sharpe']:.3f}"},
        {"metric": "P90 Sharpe", "value": f"{ctx['p90_sharpe']:.3f}"},
        {"metric": "% positive Sharpe", "value": f"{ctx['pct_positive']:.1f}%"},
        {"metric": "Top-by-Sharpe in this sweep", "value": f"{ctx['champion_sharpe']:.3f}"},
        {"metric": "Top-by-Sharpe percentile", "value": f"{ctx['champion_percentile']:.1f}%"},
    ]
)
# 显示文字：信号阶段的搜索范围与分布：
print("Signal-stage search context:")
print(search_table)

# %%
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
            JOIN training_runs t  ON p.training_hash = t.training_hash
            WHERE b.stage = 'signal'
              AND p.split = 'validation'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              AND b.prediction_hash IN (SELECT value FROM json_each(?))
            """,
            (json.dumps(LIVE_PREDICTIONS),),
        ).fetchall(),
        schema=["family", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"],
        orient="row",
    )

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
# 显示文字：按模型族汇总信号阶段的夏普比率：
print("Family-level signal-stage Sharpe summary:")
print(family_summary)

# %%
fig, ax = plt.subplots(figsize=(9, 4))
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
# 显示文字：各模型族的基准夏普比率：四分位距及最大值
ax.set_title("Baseline Sharpe by family: interquartile range and maximum")
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
# 显示文字：验证期夏普比率按模型族逐行展示：点标记中位数，横条跨越四分位距，叉号表示该族最大值，虚线标出零值。
show_with_alt(
    fig,
    "Validation Sharpe by model family, one row per family: a marker at the median with a bar "
    "spanning the interquartile range, a cross at the family maximum, and a dashed line at zero.",
)

# %% [markdown]
# **中位数和最大值回答不同问题，因此两个都要画。** 模型族的中位数显示从中抽取一个配置时通常能取得什么表现；最大值则显示其中最强的配置取得了什么表现，而搜索恰恰会返回最强的那个。如果某一族的最大值远高于自身中位数，其领先者更可能只是从一个很宽的分布中抽到的极端结果。
#
# **比起模型族之间谁更高，更值得看的是它们重叠多少。** 阅读四分位距条：若不同族的横条互相覆盖，信号阶段就没有确定它们的名次。最终入选配置所属的模型族取得当前位置，可能是后续阶段的作用，不一定是信号本身。
#
# **下方沿策略沿革绘制的瀑布图有助于分清这一点。** 它跟踪同一预测从信号、配置、成本到风险的表现。若某个领先配置直到后段才领先，优势来自组合构建而非信号排序，便会体现为曲线随后上升，而不是起点就很高。两种形状都不天然更好，区别在于它们支持不同的业绩来源解释。

# %%
lineage = explorer.champion_lineage(TOP_PHASH)
ci_lo: dict[str, float] = {}
ci_hi: dict[str, float] = {}
for stage_name, info in lineage.items():
    bm = load_backtest_metrics(CASE_STUDY, backtest_hash=info["backtest_hash"])
    if not bm.is_empty():
        row = bm.row(0, named=True)
        ci_lo[stage_name] = row.get("sharpe_ci95_lo")
        ci_hi[stage_name] = row.get("sharpe_ci95_hi")

# 显示文字：排名第 1 的预测具备以下沿革阶段：
print("Lineage stages present for rank-1 prediction:")
for s, info in lineage.items():
    lo, hi = ci_lo.get(s), ci_hi.get(s)
    # 显示文字：`{s}`：哈希值 = `{info['backtest_hash']}`，夏普比率 = `{_fmt_ci(info['sharpe'], lo, hi)}`
    print(f"  {s}: hash={info['backtest_hash']}, Sharpe={_fmt_ci(info['sharpe'], lo, hi)}")

# %%
fig = plot_sharpe_waterfall(lineage, ci_lo=ci_lo, ci_hi=ci_hi)
# 显示文字：锁定策略沿革的各阶段各用一根柱表示，从基准回测到资产配置、成本和风险控制叠加；误差条为对应的分块自助置信区间。
show_with_alt(
    fig,
    "One bar per stage of the locked lineage, from the baseline backtest through allocation, cost "
    "and risk overlay, each carrying its block-bootstrap interval as an error bar.",
)

# %%
# 用 load_paired_metrics 读取阶段过渡的差值，绝不在本单元临时重算配对指标。ETF 是少数几个排名第 1 的预测登记了全套四阶段回测的案例，因此每个阶段过渡都有已填充的配对记录。配对取该预测实际具有的相邻阶段，顺序由 STAGE_SEQUENCE 决定，也就是回测运行的顺序：确定仓位，施加风险控制，再衡量现实交易成本会从胜出策略中扣去多少。
present = [s for s in STAGE_SEQUENCE if lineage.get(s)]
for stage_name in STAGE_SEQUENCE:
    if lineage.get(stage_name) is None:
        # 显示文字：阶段 `{stage_name}`：未针对这项预测运行
        print(f"Stage {stage_name}: not run for this prediction")
for prev_stage, stage_name in zip(present, present[1:]):
    kind = f"{prev_stage}_leader"
    stage_info = lineage[stage_name]
    # champion_lineage 在各阶段独立选择领先者，因此两条记录可能是同源的兄弟配置，而非前一项派生出后一项。生成程序只在后续阶段完整继承先前阶段的策略配置前缀时才写入配对。查询它决定不写的配对属于正常情形，应该说明不配对的原因，而不能仅仅报告缺行。
    if not descends_from(
        stage_info.get("_strategy", {}),
        lineage[prev_stage].get("_strategy", {}),
        prev_stage,
    ):
        # 显示文字：阶段 `{stage_name}`：未与 `{kind}` 配对。这次运行并非从 `{prev_stage}` 阶段的领先配置派生。两者是兄弟配置，二者差异不能解释为该阶段的作用。
        print(
            f"Stage {stage_name}: not paired against {kind} - this run does not "
            f"descend from the {prev_stage} leader, so the two are siblings and "
            f"the difference between them is not a stage effect."
        )
        continue
    pair = load_paired_metrics(
        CASE_STUDY,
        challenger_hash=stage_info["backtest_hash"],
        benchmark_kind=kind,
    )
    if pair.is_empty():
        # 显示文字：阶段 `{stage_name}`：缺少类型为 `{kind}` 的配对记录
        print(f"Stage {stage_name}: paired row missing for kind={kind}")
        continue
    r = pair.row(0, named=True)
    # 显示文字：`{stage_name}` 挑战者与 `{kind}` 的比较：
    print(f"{stage_name} challenger vs {kind}:")
    print(
        f"  sharpe_diff = "
        f"{_fmt_ci(r['sharpe_diff'], r['sharpe_diff_ci95_lo'], r['sharpe_diff_ci95_hi'])}"
    )
    print(f"  p_value = {r['p_value']:.3f}")
    print(f"  prob_challenger_wins = {r['prob_challenger_wins']:.3f}")
    # 显示文字：置信区间状态：`{ci_status(r['sharpe_diff_ci95_lo'], r['sharpe_diff_ci95_hi'])}`
    print(f"  CI status: {ci_status(r['sharpe_diff_ci95_lo'], r['sharpe_diff_ci95_hi'])}")
    moved = _changed(stage_info["backtest_hash"], r["benchmark_hash"])
    # 显示文字：发生变化的维度：`{(', '.join(moved) if moved else 'none')}`
    print(f"  axes that differ: {', '.join(moved) if moved else 'none'}")
    chal_axes, bench_axes = _axes(stage_info["backtest_hash"]), _axes(r["benchmark_hash"])
    if "cost model" in moved and _priced(bench_axes) and not _priced(chal_axes):
        # 换一个方向解读，这才是该项比较能够支持的方向。
        # 显示文字：挑战者是成本网格中不计摩擦的成员，而基准计入了成本。因此测得的是摩擦所付出的代价——夏普比率相差 `{r['sharpe_diff']:.3f}`，不是成本阶段创造了增益。
        print(
            f"  the challenger is the frictionless member of the cost grid and the benchmark is "
            f"priced, so what this measures is the price of friction: {r['sharpe_diff']:.3f} "
            f"Sharpe, not a gain the cost stage produced"
        )
    if len(moved) > 1:
        # 显示文字：共有 `{len(moved)}` 个维度同时变化，不能将其中的差异单独归因于 `{stage_name}`。
        print(
            f"  {len(moved)} axes moved at once, so none of the difference is attributable to "
            f"{stage_name} specifically"
        )
    print()

# %% [markdown]
# 解读上面列出的阶段过渡时，要按回测的实际运行顺序来看：先确定仓位，再对已确定仓位的策略施加风险控制，最后对经过这两步保留下来的策略计入成本。每一行都将本阶段与上一阶段的领先配置作比较，因此，正的 `sharpe_diff` 就是这一步单独带来的增益。（译注：按上文对比较维度的说明，这一归因以只有该步骤发生变化为前提。若多个维度同时变化，就无法分离出该步骤的贡献。）
#
# 有两种情况需要仔细解读。若置信区间跨零，当前样本便不足以确定这一步的贡献。点估计仍能给出差异的方向，`prob_challenger_wins` 也给出了挑战者在自助抽样中领先的频率，但两者都不足以拒绝原假设。若某次过渡被报告为两个同源配置而非一组配对，也并非证据缺失：两个阶段各自独立选择领先配置，后者没有继承前者的配置。因此，两者的差值混合了该阶段的作用与其他所有配置差异，程序不会为它们写入配对记录。

# %%
# 显式写出阶段名称，不使用默认值。本篇需要为每个分配器画一条线，目标正是资产配置阶段，碰巧与旧默认值相同。但登记库中大多数预测只有信号阶段，没有配置阶段。过去若遇到没有走过分配器候选菜单的预测，这个单元便会抛错，而调用中甚至没有指出所请求的阶段。
conc_df = explorer.concentration_curve(TOP_PHASH, stage="allocation")
if not conc_df.is_empty():
    fig = plot_concentration_curve(conc_df)
    # 显示文字：横轴是持仓数量，纵轴是验证期夏普比率。每种前 k 名持仓方案对应一个标记，旁边注明该 k 下最佳分配器，并突出最佳 k。
    show_with_alt(
        fig,
        "Validation Sharpe against the number of positions held, one marker per top-k with the "
        "best allocator at that k annotated beside it and the best k highlighted.",
    )
    best_per_k = conc_df.sort("sharpe", descending=True).group_by("top_k").first().sort("top_k")
    # 显示文字：资产配置：各 top_k 设置下的最佳夏普比率：
    print("Allocation: best Sharpe by top_k:")
    print(best_per_k.select("top_k", "allocator", "sharpe", "max_drawdown"))
else:
    # 显示文字：没有持仓集中度数据：该预测缺少资产配置阶段。
    print("No concentration data - allocation stage absent for this prediction.")

# %% [markdown]
# **持仓集中度是信号排序本身没有决定的组合选择。** 持有较少的基金，意味着更倚重信号对排名靠前基金的判断，较少利用整个投资范围的分散化效应；持有更多基金则相反。在跨资产投资范围内，这项权衡还涉及资产类别：基金涵盖股票、债券、商品和货币，只选少数基金可能使持仓集中在一个类别内，失去跨类别分散投资的效果。
#
# 读这条曲线，要看它从哪里开始趋平，而不是寻找最大值。从这次扫描中挑选最大值，等于在此前所有选择所用的同一验证窗口上再做一次选择。该策略沿革实际采用的持仓集中度，是资产配置阶段登记的那个设置。

# %% [markdown]
# <a id="3-what-the-strategy-earned-with-its-uncertainty"></a>
#
# ## §3 策略赚了多少，以及这个结果有多不确定？
#
# 只看一个策略和一个验证窗口，每个数字都附上分块自助法所得的区间。选用分块抽样而非独立抽样，是因为策略日收益存在序列相关；把每日收益独立重采样，所得区间会远窄于数据能支持的范围。
#
# 权益曲线图在相同日期上将策略与等权 ETF 组合比较。这个基准最适合本案例：它持有完全相同的一组工具，却不使用任何模型，因此两条曲线之间的差距反映了排名带来了什么。

# %%
full = load_backtest_metrics(CASE_STUDY, backtest_hash=TOP_HASH).row(0, named=True)

spec_block = {
    "case_study": CASE_STUDY,
    "family": RANK1_FAMILY,
    "config_name": RANK1_CONFIG,
    "label": SELECTED_LABEL,
    "signal_method": lineage["signal"].get("signal_method"),
    "top_k": lineage["signal"].get("top_k"),
    "allocation": lineage.get("allocation", {}).get("allocator"),
    "cost_assumption": "no costs at signal stage; sensitivity in §5",
    "risk_overlay": lineage.get("risk_overlay", {}).get("risk_name"),
    "validation_window_periods": int(full["n_periods"]),
    "num_trades": int(full["num_trades"]) if full["num_trades"] is not None else None,
    "avg_turnover": full.get("avg_turnover"),
    "bootstrap_block_length": int(full["bootstrap_block_length"]),
    "bootstrap_n": int(full["bootstrap_n"]),
}
# 显示文字：入选配置的规范（信号阶段，验证窗口）：
print("The selected configuration specification (signal stage, validation window):")
for k, v in spec_block.items():
    print(f"  {k}: {v}")

# 核查：bootstrap_block_length 根据标签期限确定，fwd_ret_21d 对应 21 个交易日。setup.yaml 中的再平衡安排是每月月末一次（约 21 根 K 线），两者代表相同的自相关时间尺度。
_block = int(full["bootstrap_block_length"])
# 显示文字：核查：bootstrap_block_length = `{_block}` 天（再平衡安排 = `{setup['decision']['cadence']}`，约 21 根 K 线）
print(
    f"  audit: bootstrap_block_length={_block} days "
    f"(rebalance cadence={setup['decision']['cadence']} ≈ 21 bars)"
)

# %%
sharpe_status = ci_status(full["sharpe_ci95_lo"], full["sharpe_ci95_hi"])
sortino_status = ci_status(full["sortino_ci95_lo"], full["sortino_ci95_hi"])
ann_status = ci_status(full["ann_return_ci95_lo"], full["ann_return_ci95_hi"])
mdd_status = ci_status(full["max_dd_ci95_lo"], full["max_dd_ci95_hi"])
calmar_status = ci_status(full["calmar_ci95_lo"], full["calmar_ci95_hi"])


def _hrow(metric: str, point: str, lo: str, hi: str, status: str) -> dict:
    return {"metric": metric, "point": point, "ci95_lo": lo, "ci95_hi": hi, "status": status}


# 选择校正列从 cohort_metrics 连接而来，不含逐行置信区间，因此对应的区间单元格显示“不可用”，不能当作已计算的界限。
headline = pl.DataFrame(
    [
        _hrow(
            "Sharpe",
            _fmt(full["sharpe"]),
            _fmt(full["sharpe_ci95_lo"]),
            _fmt(full["sharpe_ci95_hi"]),
            sharpe_status,
        ),
        _hrow(
            "Sortino",
            _fmt(full["sortino"]),
            _fmt(full["sortino_ci95_lo"]),
            _fmt(full["sortino_ci95_hi"]),
            sortino_status,
        ),
        _hrow(
            "Annualized return",
            _fmt(full["cagr"]),
            _fmt(full["ann_return_ci95_lo"]),
            _fmt(full["ann_return_ci95_hi"]),
            ann_status,
        ),
        _hrow(
            "Max drawdown",
            _fmt(full["max_drawdown"]),
            _fmt(full["max_dd_ci95_lo"]),
            _fmt(full["max_dd_ci95_hi"]),
            mdd_status,
        ),
        _hrow(
            "Calmar",
            _fmt(full["calmar"]),
            _fmt(full["calmar_ci95_lo"]),
            _fmt(full["calmar_ci95_hi"]),
            calmar_status,
        ),
        {
            "metric": "PSR p-value (H0: SR≤0)",
            "point": _fmt(full["psr_pvalue"]),
            "ci95_lo": "-",
            "ci95_hi": "-",
            "status": "n/a",
        },
        {
            "metric": "DSR (selection-adjusted)",
            "point": _fmt(full["dsr"]),
            "ci95_lo": "-",
            "ci95_hi": "-",
            "status": "n/a",
        },
        {
            "metric": "Expected max Sharpe",
            "point": _fmt(full["expected_max_sharpe"]),
            "ci95_lo": "-",
            "ci95_hi": "-",
            "status": "n/a",
        },
        {
            "metric": "PBO",
            "point": _fmt(full["pbo"]),
            "ci95_lo": "-",
            "ci95_hi": "-",
            "status": "n/a",
        },
    ]
)
# 显示文字：入选配置的主要指标及 95% 置信区间：
print("The selected configuration headline metrics with 95% CIs:")
print(headline)

# %%
# 森林图：排名第 1 的配置的指标、置信区间条及参考线
ew_val = load_benchmark_metrics(CASE_STUDY, SELECTED_LABEL, period="validation")
forest_metrics = [
    ("Sharpe", full["sharpe"], full["sharpe_ci95_lo"], full["sharpe_ci95_hi"]),
    ("Sortino", full["sortino"], full["sortino_ci95_lo"], full["sortino_ci95_hi"]),
    ("Calmar", full["calmar"], full["calmar_ci95_lo"], full["calmar_ci95_hi"]),
    ("Ann. return", full["cagr"], full["ann_return_ci95_lo"], full["ann_return_ci95_hi"]),
]

fig, ax = plt.subplots(figsize=(8, 4))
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
# `load_benchmark_metrics` 在找不到基准 JSON 时会返回 None；它的文档字符串已说明这一点，而仅包含本次运行产物的工作区通常正是如此。参考线要呈现与等权基准的比较，如果没有基准，就没有可画的参考线；但森林图的其他部分仍值得绘制。处理方式与下方风险控制叠加参考线相同，后者一向只在数据可用时绘制。
if ew_val is not None:
    # 显示文字：等权基准的验证期夏普比率（`{ew_val['sharpe']:.2f}`）
    ax.axvline(
        ew_val["sharpe"],
        color="#43A047",
        linestyle=":",
        linewidth=1.0,
        label=f"EW validation Sharpe ({ew_val['sharpe']:.2f})",
    )
risk_sharpe = lineage.get("risk_overlay", {}).get("sharpe")
if risk_sharpe is not None:
    # 显示文字：风险控制叠加阶段领先者的夏普比率（`{risk_sharpe:.2f}`）
    ax.axvline(
        risk_sharpe,
        color="#E53935",
        linestyle=":",
        linewidth=1.0,
        label=f"Risk-overlay leading Sharpe ({risk_sharpe:.2f})",
    )
ax.set_yticks(y)
ax.set_yticklabels([m[0] for m in forest_metrics])
ax.invert_yaxis()
# 显示文字：数值
ax.set_xlabel("Value")
# 显示文字：入选配置的主要指标及 95% 置信区间
ax.set_title("The selected configuration Headline Metrics with 95% CIs")
ax.legend(loc="lower right", fontsize=8, frameon=False)
fig.tight_layout()
# 显示文字：每项主要指标各占一行，用点表示估计值，横条表示 95% 区间；虚线标出零值，有数据时另用点线标出等权基准和风险控制叠加阶段的参考值。
show_with_alt(
    fig,
    "One row per headline metric, each a point estimate with a bar spanning its 95% interval, "
    "against a dashed line at zero and dotted reference lines for the equal-weight and risk- "
    "overlay comparisons where those are available.",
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
    load_benchmark_returns(CASE_STUDY, SELECTED_LABEL, period="validation")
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
fig, ax = plt.subplots(figsize=(10, 4.2))
# 显示文字：入选配置对应的策略
ax.plot(
    aligned["ts"],
    cum_strat,
    color="#1565C0",
    linewidth=1.2,
    label="The selected configuration strategy",
)
# 显示文字：投资范围内的等权组合
ax.plot(aligned["ts"], cum_bench, color="#43A047", linewidth=1.2, label="EW universe")
ax.axhline(0, color="#9E9E9E", linewidth=0.6, linestyle="--")
# 显示文字：累计收益率
ax.set_ylabel("Cumulative return")
# 显示文字：验证窗口累计收益率：排名第 1 的策略与等权组合
ax.set_title("Validation-window cumulative return: rank-1 strategy vs EW universe")
ax.legend(loc="best", frameon=False)
fig.tight_layout()
# 显示文字：验证窗口的累计收益率曲线：一条为入选策略，另一条为等权组合；虚线标出零收益。
show_with_alt(
    fig,
    "Cumulative return over the validation window, one line for the selected strategy and one for "
    "the equal-weight universe, against a dashed line at zero.",
)

# %% [markdown]
# **第一道门槛读取的是夏普区间的下界。** 它回答的问题比点估计更具体：并非策略表现有多好，而是这个窗口的结果是否与策略毫无优势也相容。点估计无法作答，区间可以。
#
# **概率夏普比率从参数模型的角度再回答同一个问题。** 它校正了普通夏普比率没有考虑的偏度和峰度。如果两者结论不同，自助区间所依赖的假设更少。
#
# **回撤区间不是显著性检验。** 按定义，回撤取负值，因此区间不含零不能说明什么。它约束的是回撤幅度；确定仓位时应看区间的宽度，而非只看点估计。
#
# **选择校正统计量衡量搜索的代价。** 若 `cohort_metrics` 中没有该策略沿革的对应行，它们应显示为不可用，不应解读为有利结果。表格未列折减夏普比率，并不等于选择影响为零。若缺少这些指标，样本内只能靠概率夏普比率做把关，决定性证据转移到 §6。这意味着证据比看起来更弱，应明确说明。

# %% [markdown]
# <a id="4-risk-and-drawdown-analysis"></a>
#
# ## §4 风险与回撤分析
#
# 风险指标将验证窗口内的策略收益与同期等权基准收益配对。回撤面板展示最严重的一次回撤及其恢复过程；滚动夏普比率和滚动贝塔用于判断策略收益何时开始与等权基准的走势脱钩。ETF 是本书所涉工具中流动性最高的品种之一，因此这里的回撤反映的是信号衰减或跨资产轮动反转，而非执行滑点。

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
# 显示文字：上下两图共用日期轴：上图为策略的累计收益率，下图为其从峰值到谷值的回撤。
show_with_alt(
    fig,
    "Two panels sharing a date axis: cumulative return of the strategy above, and its peak-to- "
    "trough drawdown below.",
)

# %%
# 滚动夏普比率与滚动贝塔（窗口为 126 个交易日，约 6 个月）
roll = pa.compute_rolling_metrics(windows=[126], metrics=["sharpe", "beta"])
# 显示文字：滚动窗口结果中的键：
print("Rolling-window keys:")
print({k: type(v).__name__ for k, v in roll.items()} if isinstance(roll, dict) else roll)

# 直接从登记库读取尾部风险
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
if fold_df.height > 0:
    # 显示文字：逐折明细（`{fold_df.height}` 个折）：
    print(f"Per-fold breakdown ({fold_df.height} folds):")
    print(fold_df.select("fold_id", "sharpe", "max_drawdown", "n_days"))
    print()
    # 显示文字：各折夏普比率范围：[`{fold_df['sharpe'].min():.3f}`, `{fold_df['sharpe'].max():.3f}`]
    print(f"Fold Sharpe range: [{fold_df['sharpe'].min():.3f}, {fold_df['sharpe'].max():.3f}]")
    # 显示文字：各折夏普比率标准差：`{fold_df['sharpe'].std():.3f}`
    print(f"Fold Sharpe std:   {fold_df['sharpe'].std():.3f}")
else:
    # 显示文字：当前 backtest_hash 未填入逐折指标。ETF 排名第 1 的回测是在合并后的验证窗口上做自助抽样，而非逐个扩展窗口折进行；因此策略的主要指标使用合并区间，§6 的验证期到留出期配对检验代替显式的逐折稳定性检查。
    print(
        "Per-fold metrics not populated for this backtest_hash. "
        "ETFs rank-1 was bootstrapped against the consolidated validation "
        "window rather than expanding-window folds; the strategy headline "
        "uses the consolidated CI, and §6's val→ho paired test substitutes "
        "for an explicit per-fold stability check."
    )

# %% [markdown]
# **回撤深度与持续时间是两种风险，夏普比率只体现其中一种。** 策略可能在深跌后很快恢复，也可能在浅跌后多年无法重返高点；后者足以让投资委托终止。因此面板同时报告二者。
#
# **峰度会影响上文区间的可信度。** 厚尾意味着观察到的夏普比率依赖的有效观测数少于样本数显示的数量。如果风险控制叠加对左尾的截断强于右尾，表现出来的就是偏度随叠加控制而变，而非随信号而变。
#
# **滚动夏普比率和滚动贝塔可以定位策略何时不再跟随其投资范围。** 一个大部分时间做多股票的跨资产策略，其贝塔接近一，无法展示分散化的作用。贝塔下降的地方表明模型转向了债券或商品；这样的轮动是否有帮助，要看同一时期的滚动夏普比率。

# %% [markdown]
# <a id="5-how-much-friction-the-strategy-tolerates"></a>
#
# ## §5 策略能承受多少交易摩擦？
#
# ETF 是本书中流动性较高的工具之一。最大规模基金的买卖价差不到一个基点，行业、国际和商品基金的成本则可达数个基点。成本阶段在一系列单边成本水平下测量入选配置。下图画出其夏普比率如何响应成本变化，并用阴影带标出品种范围中流动性最高的一端和典型 ETF 的成本区间。
#
# 值得读的是事先设定的成本与曲线降到零的位置相距多远，而非某个单一成本水平上的夏普比率。[`17_costs`](17_costs.ipynb) 直接计算该交点；若测试网格没有覆盖交点，则报告一个界限。

# %%
with sqlite3.connect(str(_db)) as _con:
    cost_df = pl.DataFrame(
        _con.execute(
            """
            SELECT
                b.spec_json,
                bm.sharpe,
                bm.sharpe_ci95_lo,
                bm.sharpe_ci95_hi,
                bm.max_drawdown
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p   ON b.prediction_hash = p.prediction_hash
            WHERE b.stage = 'cost_sensitivity'
              AND p.split = 'validation'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """
        ).fetchall(),
        schema=[
            "spec_json",
            "sharpe",
            "sharpe_ci95_lo",
            "sharpe_ci95_hi",
            "max_drawdown",
        ],
        orient="row",
    )


def _cost_bps(spec_str: str) -> float:
    # 中文说明
    # 从锁定的规范中提取单边成本（基点）。
    #
    # 各成本费率以小数形式保存在 backtest_config.commission.rate 和 backtest_config.slippage.rate 中；两者之和乘以 10_000，就是以基点计的单边总成本。
    """Per-leg cost (bps) extracted from locked spec.

    Cost rates live under backtest_config.commission.rate +
    backtest_config.slippage.rate as decimal fractions; sum × 10_000
    is total per-leg cost in bps.
    """
    spec = json.loads(spec_str)
    bc = spec.get("backtest_config", {})
    comm = bc.get("commission", {}) or {}
    slip = bc.get("slippage", {}) or {}
    return float((comm.get("rate", 0) + slip.get("rate", 0)) * 10000)


cost_df = cost_df.with_columns(
    pl.col("spec_json").map_elements(_cost_bps, return_dtype=pl.Float64).alias("cost_bps")
)
cost_curve = (
    cost_df.group_by("cost_bps")
    .agg(
        sharpe_max=pl.col("sharpe").max(),
        sharpe_min=pl.col("sharpe").min(),
        sharpe_median=pl.col("sharpe").median(),
        sharpe_ci_lo=pl.col("sharpe_ci95_lo").min(),
        sharpe_ci_hi=pl.col("sharpe_ci95_hi").max(),
        n=pl.len(),
    )
    .sort("cost_bps")
)
# 显示文字：成本敏感度曲线（验证期，全部配置）：
print("Cost sensitivity curve (validation, all configs):")
print(cost_curve)

# %%
fig, ax = plt.subplots(figsize=(9, 4))
xs = cost_curve["cost_bps"].to_numpy()
# 显示文字：跨配置的置信区间包络（最佳至最差）
ax.fill_between(
    xs,
    cost_curve["sharpe_ci_lo"].to_numpy(),
    cost_curve["sharpe_ci_hi"].to_numpy(),
    alpha=0.18,
    color="#5B9BD5",
    label="best–worst CI envelope across configs",
)
# 显示文字：夏普比率中位数
ax.plot(
    xs,
    cost_curve["sharpe_median"].to_numpy(),
    color="#1565C0",
    linewidth=1.4,
    label="median Sharpe",
)
# 显示文字：最佳配置的夏普比率
ax.plot(
    xs,
    cost_curve["sharpe_max"].to_numpy(),
    color="#43A047",
    linewidth=1.0,
    linestyle="--",
    label="best-config Sharpe",
)
ax.axhline(0, color="#9E9E9E", linewidth=0.8, linestyle="--")
# 现实 ETF 交易摩擦：
# - 流动性最高的 ETF（SPY/QQQ/IWM）：往返价差 0.2–1 个基点
# - 典型 ETF：往返价差 2–5 个基点
# 显示文字：流动性最高的 ETF（0.2–1 个基点）
ax.axvspan(0.2, 1.0, color="#43A047", alpha=0.10, label="most-liquid ETF (0.2–1 bps)")
# 显示文字：典型 ETF（2 至 5 个基点）
ax.axvspan(2.0, 5.0, color="#FB8C00", alpha=0.10, label="typical ETF (2 to 5 bps)")
# 显示文字：单边成本（基点）
ax.set_xlabel("Per-leg cost (bps)")
# 显示文字：夏普比率（验证期）
ax.set_ylabel("Sharpe (validation)")
# 显示文字：ETF 成本敏感度（验证期，基准回测、资产配置与成本阶段）
ax.set_title("Cost sensitivity - etfs (validation, baseline+allocation+cost stages)")
ax.legend(loc="best", fontsize=8, frameon=False)
fig.tight_layout()
# 显示文字：以基点计的单边成本为横轴，夏普比率为纵轴：实线表示各配置的中位数，虚线表示最佳配置，阴影表示最佳到最差的包络；零值另用虚线标出，色带表示高流动性 ETF 和典型 ETF 的价差范围。
show_with_alt(
    fig,
    "Sharpe against per-leg cost in basis points: the median across configurations as a line, the "
    "best configuration dashed, the best-to-worst envelope shaded, a dashed line at zero, and "
    "shaded bands for the most-liquid and typical ETF spread ranges.",
)

# %%
# 盈亏平衡成本：最佳配置的夏普比率区间下界与零相交处。
crossing_rows = cost_curve.filter(pl.col("sharpe_ci_lo") > 0)
if not crossing_rows.is_empty():
    breakeven = crossing_rows["cost_bps"].max()
    # 显示文字：夏普比率置信区间的下界保持 > 0，直至成本达到 `{breakeven:.0f}` 个基点
    print(f"Sharpe CI lower bound stays > 0 up to: {breakeven:.0f} bps")
else:
    # 显示文字：在整个成本网格上，夏普比率置信区间的下界从未超过 0。
    print("Sharpe CI lower bound never exceeds 0 across the cost grid.")

# 研究设置中指定的成本配置
cost_config = setup.get("costs", {})
print()
# 显示文字：现实 ETF 交易摩擦（按 setup.yaml）：
print("Realistic ETF friction (per setup.yaml):")
for k, v in cost_config.items():
    print(f"  {k}: {v}")
# 显示文字：交易成本框架见第 18 章。
print("See Chapter 18 for the transaction-cost framework.")

# %% [markdown]
# **将不同配置之间的离散程度与成本曲线的斜率对照。** 若在同一成本水平，不同配置带来的表现差距，比成本跨过好几个档位的影响还大，决定策略命运的就是配置选择，而非摩擦。月度策略通常如此，这说明的是再平衡频率的作用，不是模型本身的性质。[`17_costs`](17_costs.ipynb) 直接计算与零相交的成本水平。

# %% [markdown]
# <a id="6-the-holdout-opened-once"></a>
#
# ## §6 只打开一次的留出集
#
# 上面的所有结果都在用于选出策略的窗口内测量。本节提供本案例唯一的样本外证据，而留出集只能使用一次：在这里读取，接下来的任何结果都不得再用于选择。
#
# 有两项配对检验。第一项问，策略优势是否从选出策略的窗口延续到了未参与筛选的窗口。第二项问，在*留出期内部*，策略能否战胜等权组合；工具相同、日期相同，基准却完全没有使用模型。两项结果都来自 `backtest_paired_metrics`，并非直接将两个夏普比率相减。

# %% [markdown]
# 锚定对象是按入选配置的**策略**进行复现的留出期回测，而非与它具有相同训练哈希值的回测中，留出期夏普比率最高的那个。按策略来匹配，才会沿着实际选定的配置沿革，即使某个实验性的旁路分配器使用同一留出预测集并取得更高的留出期夏普比率，也不会改变锚点。`val_rank1_self` 配对是根据正式沿革对应的留出回测哈希值写入的，因此只有按这种方式匹配才能找到。
#
# 如果还不存在相应回测，本节会说明登记库当前的状态，之后不再计算任何数字。最常见的是留出期尚未评估，按顺序学习的读者会在完成该步骤前遇到这种情况。它表明某个阶段还没运行，不意味着本阶段失败。

# %%
holdout_replay = resolve_holdout_self_backtest(CASE_STUDY, TOP_HASH)
HOLDOUT_AVAILABLE = holdout_replay.found
HO_HASH = holdout_replay.backtest_hash

# 显示文字：验证期排名第 1 的哈希值：`{TOP_HASH}`
print(f"Validation rank-1 hash: {TOP_HASH}")
if HOLDOUT_AVAILABLE:
    # 显示文字：留出期排名第 1 的哈希值：`{HO_HASH}`
    print(f"Holdout rank-1 hash:    {HO_HASH}")
else:
    # 显示文字：留出期最终核验不可用：`{holdout_replay.reason}`
    print(f"Holdout closure unavailable: {holdout_replay.reason}")

val_full = full
ho_full = (
    load_backtest_metrics(CASE_STUDY, backtest_hash=HO_HASH).row(0, named=True)
    if HOLDOUT_AVAILABLE
    else None
)

# %% [markdown]
# 缺少配对记录时，明确报告缺失，而不用 NaN 填充。衰减值一旦填成 NaN，就会传入下方表格、第 9 节的判定门槛和评估产物，并显示成一条短横线，读者无法区分它和计算所得的零。门槛判断也会建立在实际上从未做过的比较之上。因此这里不使用替代值计算。

# %%
vh = None
if HOLDOUT_AVAILABLE:
    val_ho_pair = load_paired_metrics(
        CASE_STUDY, challenger_hash=HO_HASH, benchmark_kind="val_rank1_self"
    )
    if val_ho_pair.is_empty():
        # 显示文字：留出期复现回测已登记，但没有 val_rank1_self 配对，因此无法计算验证期至留出期的衰减。生成程序仅在两条序列具有足够重叠、可以进行自助抽样时写入该配对。
        print(
            "The holdout replay is registered but carries no val_rank1_self pair, so the "
            "validation-to-holdout decay cannot be computed. The populator writes that pair "
            "only when both series overlap enough to bootstrap."
        )
    else:
        vh = val_ho_pair.row(0, named=True)
VAL_HO_DECAY_AVAILABLE = vh is not None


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
        "validation": _fmt(v, ".4f") if v is not None else "-",
        "holdout": _fmt(h, ".4f") if h is not None else "-",
        "diff (h-v)": _fmt(diff, ".4f") if diff is not None else "-",
        "diff CI95": (f"[{_fmt(lo, '.4f')}, {_fmt(hi, '.4f')}]" if lo is not None else "-"),
        "p-value": _fmt(p, ".4f") if p is not None else "-",
    }


if not VAL_HO_DECAY_AVAILABLE:
    # 显示文字：没有可报告的验证期至留出期衰减。
    print("No validation-to-holdout decay to report.")
else:
    val_ho_table = pl.DataFrame(
        [
            _diff_row(
                "Sharpe",
                val_full["sharpe"],
                ho_full["sharpe"],
                vh["sharpe_diff"],
                vh["sharpe_diff_ci95_lo"],
                vh["sharpe_diff_ci95_hi"],
                vh["p_value"],
            ),
            _diff_row(
                "Annualized return",
                val_full["cagr"],
                ho_full["cagr"],
                vh["ret_diff"],
                vh["ret_diff_ci95_lo"],
                vh["ret_diff_ci95_hi"],
                None,
            ),
            _diff_row(
                "Max drawdown",
                val_full["max_drawdown"],
                ho_full["max_drawdown"],
                vh["max_dd_diff"],
                vh["max_dd_diff_ci95_lo"],
                vh["max_dd_diff_ci95_hi"],
                None,
            ),
            _diff_row(
                "Information ratio",
                None,
                None,
                vh["info_ratio"],
                vh["info_ratio_ci95_lo"],
                vh["info_ratio_ci95_hi"],
                None,
            ),
        ]
    )
    # 显示文字：验证期到留出期的配对自助法衰减估计（排名第 1 的策略与自身比较）：
    print("validation to holdout paired-bootstrap decay (rank-1 self):")
    print(val_ho_table)
    print(f"prob_challenger_wins: {vh['prob_challenger_wins']:.3f}")
    # 显示文字：置信区间状态（夏普比率之差）：`{ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}`
    print(
        "CI status (Sharpe diff): "
        f"{ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}"
    )
    print()
    # 显示文字：验证窗口与留出窗口没有共同观测，因此没有可配对的差值序列。生成程序分别在两个窗口各自的完整长度上做自助抽样；没有截断数据，也没有配对任何两次抽样。缺少配对不等于两个夏普比率独立：它们来自同一策略的相邻时期，仍然相互依赖。应把区间解读为这两个窗口的差距，不能把它解读为同一段日历时间内的比较，也不能据此检验某种优势是否贯穿两期。
    print(
        "The validation and holdout windows share no observations, so there is no difference "
        "series to pair on and the populator bootstraps each window separately over its whole "
        "length. Nothing is truncated and no two draws are paired. That is the absence of a "
        "pairing, not independence - the two Sharpes are the same strategy in adjacent periods "
        "and stay dependent. Read the interval as the gap between these two windows, not as a "
        "comparison over overlapping calendar time and not as a test of whether one edge "
        "carried across both."
    )

# %%
he = None
if HOLDOUT_AVAILABLE:
    ho_vs_ew = load_paired_metrics(
        CASE_STUDY,
        challenger_hash=HO_HASH,
        benchmark_kind="equal_weight_holdout_side_artifact",
    )
    if ho_vs_ew.is_empty():
        # 显示文字：留出期复现回测已登记，但没有与留出窗口等权组合的配对。生成程序只有在留出期回测确实交易时才写入该配对；没有交易的留出期就没有可供自助抽样的收益序列。
        print(
            "The holdout replay is registered but carries no pair against the holdout-window "
            "equal-weight universe. The populator writes that pair only when the holdout "
            "backtest traded; a holdout with no trades has no return series to bootstrap."
        )
    else:
        he = ho_vs_ew.row(0, named=True)
HO_VS_EW_AVAILABLE = he is not None

if not HO_VS_EW_AVAILABLE:
    # 显示文字：没有可报告的留出期策略与基准比较。
    print("No holdout strategy-versus-benchmark comparison to report.")
else:
    ew_ho = load_benchmark_metrics(CASE_STUDY, SELECTED_LABEL, period="holdout")
    # 显示文字：留出期策略与同一留出窗口内等权组合的比较：
    print("Holdout strategy against the holdout-window equal-weight universe:")
    # 显示文字：策略夏普比率：`{ho_full['sharpe']:.3f}`
    print(f"  strategy Sharpe:  {ho_full['sharpe']:.3f}")
    # 显示文字：等权基准夏普比率：`{ew_ho['sharpe']:.3f}`
    print(f"  EW Sharpe:        {ew_ho['sharpe']:.3f}")
    # 显示文字：夏普比率之差：`{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}`
    print(
        "  diff Sharpe: "
        f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}"
    )
    print(f"  p_value:                {he['p_value']:.4f}")
    print(f"  prob_challenger_wins:   {he['prob_challenger_wins']:.3f}")
    # 显示文字：info_ratio（策略相对于等权基准）：`{_fmt_ci(he['info_ratio'], he['info_ratio_ci95_lo'], he['info_ratio_ci95_hi'])}`
    print(
        "  info_ratio (strategy vs EW): "
        f"{_fmt_ci(he['info_ratio'], he['info_ratio_ci95_lo'], he['info_ratio_ci95_hi'])}"
    )
    # 显示文字：置信区间状态：`{ci_status(he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}`
    print(f"  CI status: {ci_status(he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}")

# %% [markdown]
# **两项配对检验回答不同的问题。** 第一项问，策略优势能否从选择时的窗口延续至未用于选择的窗口；若差值为很大的负数，表明选择结果未能泛化。第二项问，在*留出期内部*，策略能否胜过不使用模型、在同一组日期持有同一组工具的简单等权组合。策略可以输掉第一项却赢得第二项，也可以相反，两项结果都具有独立的信息价值。
#
# **两项都来自 `backtest_paired_metrics`，而不是直接将两个夏普比率相减。** 点估计之差没有区间，无法说明差距是否大过噪声。配对自助法把两条收益序列一起重采样，为差值计算自己的置信区间；第 9 节的门槛读取的正是这个区间。
#
# **验证期和留出期在日历时间上互不重叠**，因此这一项没有可供配对的观测。程序在两个窗口各自的完整长度上分别做自助抽样，再用独立抽样的结果相减。这也是这里的信息比率为空的原因：信息比率需要一条收益*差值序列*，而不相交的窗口不能产生这样的序列。若把区间当作同期比较，或以为两边的抽样彼此配对，都会赋予区间超出实际的证明力。
#
# **各自独立抽样，并不意味着两个夏普比率彼此独立。** 在窗口内重采样，是以该窗口的收益为条件，因此区间衡量的是这两个具体窗口之间的差距。它看不到同一市场状态以不同方式作用在两个窗口上的影响，而这恰恰决定某种优势是否真的跨期延续。对于后一种解释，区间会偏窄而非偏宽；这里若无法确认是否衰减，它作为稳定性证据的力度，比在同一窗口上得到相同区间要弱。
#
# **留出期较短。** 无论点估计是多少，用这么短的窗口得到的区间都会较宽。统计上无法判定衰减是预期之内的结果，并不令人意外。点估计倾向于什么、区间可以排除什么，是两个问题，完整报告应同时交代两者。

# %% [markdown]
# <a id="7-benchmark-aware-diagnostics"></a>
#
# ## §7 相对于基准的诊断
#
# 正式基准是候选 ETF 的等权组合。第 1 层通过 `PortfolioAnalysis` 报告通用的 alpha、beta 和信息比率（IR）；第 2 层以安慰剂组合为对照，增加 FF5+MOM 因子归因。这里的 ETF 涵盖股票、债券、商品和货币，而 FF5+MOM 最初为美国个股设计，只能捕捉其中的股票部分。因此，应预期 R² 较为有限，不能靠这组分解来定义整个策略。安慰剂基准可区分投资范围自然带来的因子敞口和策略筛选产生的因子敞口。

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
# 安慰剂回归：仅以等权基准作为解释变量进行回归，得到残余 α 及 HAC t 统计量。
import statsmodels.api as sm

X = sm.add_constant(bench_arr)
ols = sm.OLS(strat_arr, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
alpha_daily = ols.params[0]
alpha_t = ols.tvalues[0]
alpha_p = ols.pvalues[0]
beta = ols.params[1]
beta_t = ols.tvalues[1]
print()
# 显示文字：相对于等权基准的安慰剂回归（HAC，maxlags=5）：
print("Placebo regression vs EW universe (HAC, maxlags=5):")
# 显示文字：α（日度）= `{alpha_daily:.6f}`，α（年化）= `{alpha_daily * PERIODS_PER_YEAR:.4f}`
print(f"  α (daily) = {alpha_daily:.6f}, α (annualized) = {alpha_daily * PERIODS_PER_YEAR:.4f}")
# 显示文字：α 的 t 统计量 = `{alpha_t:.3f}`，p = `{alpha_p:.3f}`
print(f"  α t-stat = {alpha_t:.3f}, p = {alpha_p:.3f}")
print(f"  β        = {beta:.3f}, β t-stat = {beta_t:.3f}")
# 显示文字：置信区间状态（α）：`{('excludes_zero_strong' if alpha_p < 0.05 else 'straddles_zero')}`
print(f"  CI status (α): {'excludes_zero_strong' if alpha_p < 0.05 else 'straddles_zero'}")

# %% [markdown]
# **第 2 层：FF5+MOM 因子归因（HAC，滞后 5 阶）：**

# %%
strat_returns_pd = pd.Series(
    strat_arr,
    index=pd.to_datetime([str(t) for t in ts_arr]),
    name="strategy",
)
_start = str(strat_returns_pd.index.min().date())
_end = str(strat_returns_pd.index.max().date())
# 显示文字：因子归因区间：`{_start}` → `{_end}`，n = `{len(strat_returns_pd)}`
print(f"Factor attribution period: {_start} → {_end}, n={len(strat_returns_pd)}")

_factors = load_factor_data(start=_start, end=_end)
_reg = run_factor_regression(
    strat_returns_pd, _factors, model="ff5_mom", hac_lags=5, dollar_neutral=False
)

# 显示文字：=== FF5+MOM 因子归因（HAC）===
# 观测数：`{_reg['n_obs']}`
# 策略夏普比率：`{_reg['strategy_sharpe']:+.2f}`
# 残差夏普比率：`{_reg['residual_sharpe']:+.2f}`
# R^2：`{_reg['r_squared']:.3f}`
# Alpha（年化）：`{_reg['alpha_annualized']:+.1%}`（t = `{_reg['alpha_t_stat']:.2f}`，p = `{_reg['alpha_p_value']:.3f}`）
print(f"""
=== FF5+MOM Factor Attribution (HAC) ===
Observations:     {_reg["n_obs"]}
Strategy Sharpe:  {_reg["strategy_sharpe"]:+.2f}
Residual Sharpe:  {_reg["residual_sharpe"]:+.2f}
R^2:              {_reg["r_squared"]:.3f}
Alpha (ann.):     {_reg["alpha_annualized"]:+.1%} (t={_reg["alpha_t_stat"]:.2f}, p={_reg["alpha_p_value"]:.3f})
""")

# 显示文字：各因子的贝塔系数：
print("Factor Betas:")
for factor, beta_f in _reg["betas"].items():
    t = _reg["t_stats"][factor]
    sig = "*" if _reg["p_values"][factor] < 0.05 else ""
    print(f"  {factor:8s}: {beta_f:+.4f}  (t={t:+.2f}){sig}")

# %%
# 滚动因子敞口（63 日窗口，约 3 个月）
_rolling = compute_rolling_exposures(
    strat_returns_pd, _factors, model="ff5_mom", window=63, dollar_neutral=False
)
fig_roll = plot_rolling_exposures(
    _rolling, title="ETFs Strategy: Rolling Factor Exposures (63-day)"
)
# 显示文字：每个共同因子和年化 alpha 各占一个面板，显示其 63 日滚动估计随时间变化的曲线，并以虚线标出零值。
show_with_alt(
    fig_roll,
    "One panel per common factor plus annualized alpha, each tracing its 63-day rolling estimate "
    "over time against a dashed line at zero.",
)

# %% [markdown]
# **安慰剂基准（随机 ETF 组合）：**

# %%
from data import load_etfs as _load_etfs

_etf_data = _load_etfs()
_etf_daily = (
    _etf_data.sort("symbol", "timestamp")
    .with_columns(ret=pl.col("close").pct_change().over("symbol"))
    .drop_nulls("ret")
    .with_columns(date=pl.col("timestamp").dt.date())
    .group_by("symbol", "date")
    .agg(daily_ret=pl.col("ret").last())
    .sort("symbol", "date")
)
_etf_wide = (
    _etf_daily.pivot(on="symbol", index="date", values="daily_ret").to_pandas().set_index("date")
)
_etf_wide.index = pd.to_datetime(_etf_wide.index)

_placebo = run_placebo_benchmark(
    _etf_wide,
    _factors,
    n_sims=500,
    top_k=10,
    model="ff5_mom",
    dollar_neutral=False,
    seed=42,
)

if _placebo["n_sims"] > 0:
    # 显示文字：=== 安慰剂基准（`{_placebo['n_sims']}` 个随机、只做多的前 10 只基金组合）===
    # 随机组合的 Mkt-RF 贝塔：`{_placebo['Mkt-RF_mean']:+.3f}` ± `{_placebo['Mkt-RF_std']:.3f}`　[90% 置信区间：`{_placebo['Mkt-RF_p5']:+.3f}`, `{_placebo['Mkt-RF_p95']:+.3f}`]
    # 随机组合的 SMB 贝塔：`{_placebo['SMB_mean']:+.3f}` ± `{_placebo['SMB_std']:.3f}`
    # 随机组合的 HML 贝塔：`{_placebo['HML_mean']:+.3f}` ± `{_placebo['HML_std']:.3f}`
    # 随机组合的年化 alpha：`{_placebo['alpha_ann_mean']:+.1%}` ± `{_placebo['alpha_ann_std']:.1%}`
    # 随机组合的 R²：`{_placebo['r_squared_mean']:.3f}`
    print(f"""
=== Placebo Benchmark ({_placebo["n_sims"]} random long-only top-10 portfolios) ===
Random Mkt-RF beta: {_placebo["Mkt-RF_mean"]:+.3f} ± {_placebo["Mkt-RF_std"]:.3f}  [90% CI: {_placebo["Mkt-RF_p5"]:+.3f}, {_placebo["Mkt-RF_p95"]:+.3f}]
Random SMB beta:    {_placebo["SMB_mean"]:+.3f} ± {_placebo["SMB_std"]:.3f}
Random HML beta:    {_placebo["HML_mean"]:+.3f} ± {_placebo["HML_std"]:.3f}
Random alpha (ann): {_placebo["alpha_ann_mean"]:+.1%} ± {_placebo["alpha_ann_std"]:.1%}
Random R-squared:   {_placebo["r_squared_mean"]:.3f}
""")
    for factor in ("Mkt-RF", "SMB", "HML"):
        strat_beta = _reg["betas"].get(factor, 0)
        p5 = _placebo[f"{factor}_p5"]
        p95 = _placebo[f"{factor}_p95"]
        inside = "within" if p5 <= strat_beta <= p95 else "OUTSIDE"
        # 显示文字：策略的 `{factor}`：`{strat_beta:+.3f}`；与随机组合 90% 置信区间 [`{p5:+.3f}`, `{p95:+.3f}`] 的位置关系：`{inside}`
        print(
            f"  Strategy {factor}: {strat_beta:+.3f} -- "
            f"{inside} random 90% CI [{p5:+.3f}, {p95:+.3f}]"
        )

# %%
# 使用分块自助法计算 alpha 和因子载荷的置信区间
_boot = compute_bootstrap_ci(
    strat_returns_pd,
    _factors,
    model="ff5_mom",
    n_boot=1000,
    block_size=20,
    dollar_neutral=False,
    seed=42,
)
if _boot.get("n_boot", 0) > 0:
    # 显示文字：=== 自助法置信区间（n = `{_boot['n_boot']}`，块长 = 20 天）===
    # 年化 Alpha 的 95% 置信区间：[`{_boot['alpha_ann_lo']:+.1%}`, `{_boot['alpha_ann_hi']:+.1%}`]
    print(
        f"=== Bootstrap CIs (n={_boot['n_boot']}, block=20 days) ===\n"
        f"Alpha (ann.) 95% CI: [{_boot['alpha_ann_lo']:+.1%}, {_boot['alpha_ann_hi']:+.1%}]"
    )
    for factor in _reg["factor_columns"]:
        key_lo = f"{factor}_lo"
        key_hi = f"{factor}_hi"
        if key_lo in _boot:
            print(f"  {factor:8s}: [{_boot[key_lo]:+.4f}, {_boot[key_hi]:+.4f}]")

# %%
fig_attr = plot_attribution_waterfall(_reg, title="ETFs Strategy: Factor Attribution")
# 显示文字：每个共同因子及残差项各用一根柱表示，柱高为该项对夏普比率的贡献；虚线标出策略总夏普比率。
show_with_alt(
    fig_attr,
    "One bar per common factor plus a residual bar, each sized by that term's contribution to "
    "Sharpe, with a dashed line at the strategy's total Sharpe.",
)

# %% [markdown]
# 第 1 层安慰剂回归的 alpha 和第 2 层 FF5+MOM 归因讲述的是一致的情况。跨资产投资范围限制了 R²：债券、商品和货币 ETF 的收益大体与股票因子正交。因此残差夏普比率占策略总体夏普比率中不可忽视的一部分；但 alpha 本身的置信区间又足够宽，仅凭验证窗口无法有把握地认定“主动选择相对于因子复制增加了价值”。安慰剂基准也证实，随机生成的 ETF 组合具有类似的有限因子 R²，这说明策略因子特征的一部分由投资范围决定，并非全部来自主动选择。AQR 的跨资产因子（时间序列动量 TSMOM、跨市场价值 value-everywhere、期限结构持有收益）能提供更完整的归因；那是第 20 章的跨资产扩展，不是每个案例分别加深的内容。

# %% [markdown]
# <a id="8-strategy-tear-sheet"></a>
#
# ## §8 策略绩效报告
#
# 诊断库从磁盘上的产物直接为入选配置生成完整绩效报告；验证窗口中的等权 ETF 组合用作基准序列。报告的 HTML 文件写在 `OUTPUT_DIR` 下，不纳入 Git；读者可在本地重新生成。
#
# 所需产物由前面各阶段写出，本篇不产生它们，因此下方的文件存在性检查关注的是运行顺序，而非仓库是否健康。假如登记库尚未运行 [`14_backtest`](14_backtest.ipynb) 到 [`16_risk_management`](16_risk_management.ipynb)，此时运行 18，`TOP_HASH` 指定的目录便没有 `trades.parquet`，绩效报告会因文件缺失而失败。此处没有东西损坏，也无须修复；先运行前面的回测阶段即可。

# %%
backtest_dir = CASE_DIR / "run_log" / "backtest" / TOP_HASH
ho_dir = (CASE_DIR / "run_log" / "backtest" / HO_HASH) if HOLDOUT_AVAILABLE else None
# 显示文字：验证期 backtest_dir：`{backtest_dir}`
print(f"Validation backtest_dir: {backtest_dir}")
print(f"  trades.parquet present: {(backtest_dir / 'trades.parquet').exists()}")
if ho_dir is None:
    # 显示文字：留出期 backtest_dir：无，尚未登记留出期复现回测
    print("Holdout backtest_dir:    none, the holdout replay is not registered")
else:
    print(f"Holdout backtest_dir:    {ho_dir}")
    print(f"  trades.parquet present: {(ho_dir / 'trades.parquet').exists()}")

# generate_tearsheet_from_run_artifacts 需要一维（1-D）基准序列，不能传入多列 DataFrame。
bench_series = aligned["benchmark"].to_numpy()

meta = BacktestReportMetadata(
    title="ETFs - The selected configuration Lineage",
    strategy_name=f"{RANK1_FAMILY}/{RANK1_CONFIG} - {SELECTED_LABEL}",
    universe=f"{setup['universe'].get('size', 100)} ETFs across categories",
    benchmark_name="ETF equal-weight universe (validation window)",
    evaluation_window=f"{aligned['ts'].min()} to {aligned['ts'].max()}",
    calendar=setup.get("evaluation", {}).get("calendar", "NYSE"),
)

tear_path = OUTPUT_DIR / f"{CASE_STUDY}_tearsheet.html"
html = generate_tearsheet_from_run_artifacts(
    backtest_dir,
    template="risk_manager",
    benchmark=bench_series,
    benchmark_name="EW universe (validation)",
    calendar=setup.get("evaluation", {}).get("calendar", "NYSE"),
    report_metadata=meta,
    output_path=str(tear_path),
)
# 显示文字：绩效报告已写入：`{tear_path}`
print(f"Tear sheet written to: {tear_path}")
# 显示文字：HTML 大小：`{len(html):,}` 字节
print(f"HTML size: {len(html):,} bytes")

# %% [markdown]
# <a id="9-pre-ch20-judgment--handoff"></a>
#
# ## §9 进入第 20 章前的判断与交接
#
# 本节明确界定交给第 20 章的结果。以下数字严格限定在 ETF 案例内部；跨案例比较由第 20 章负责。

# %%
op_profile = compute_operating_profile(lineage, setup)
# ETF 设置采用 `decision.cadence`，而非 evaluation_protocol。
op_profile = op_profile.with_columns(
    pl.when(pl.col("property") == "Trading cadence")
    .then(pl.lit(setup["decision"]["cadence"]))
    .otherwise(pl.col("value"))
    .alias("value")
)
# 显示文字：运行表现概况（etfs，验证窗口）：
print("Operating profile (etfs, validation window):")
print(op_profile)
print()
# 显示文字：夏普比率：`{_fmt_ci(val_full['sharpe'], val_full['sharpe_ci95_lo'], val_full['sharpe_ci95_hi'])}`
print(
    f"Sharpe: {_fmt_ci(val_full['sharpe'], val_full['sharpe_ci95_lo'], val_full['sharpe_ci95_hi'])}"
)
# 显示文字：信息比率（相对于验证期等权基准）：`{_fmt(getattr(metrics, 'information_ratio', None))}`
print(f"Info ratio (vs EW val): {_fmt(getattr(metrics, 'information_ratio', None))}")
# 显示文字：最大回撤：`{val_full['max_drawdown']:.3f}`
print(f"Max drawdown: {val_full['max_drawdown']:.3f}")

# %%
gate1_status = gate1_validation_sharpe_geq_zero(val_full["sharpe_ci95_lo"])
_gate1_phrase = {
    "pass": "≥ 0 (passes)",
    "fail": "< 0 (fails)",
    "no_data": "CI unavailable",
}[gate1_status]
gate1_evidence = (
    f"Sharpe CI lower bound = {_fmt(val_full['sharpe_ci95_lo'], '.3f')} ({_gate1_phrase})"
)
# 这道门槛读取留出期比较；没有比较，也就没有可评估的门槛。正确答案是报告“未评估”。若从缺失的差值计算结果，就会在没有证据的情况下宣布通过或失败，这比明确两者都未判定更糟。
if HO_VS_EW_AVAILABLE:
    gate2_ci_status = ci_status(he["sharpe_diff_ci95_lo"], he["sharpe_diff_ci95_hi"])
    gate2_status = gate2_holdout_diff_not_excludes_zero_negatively(
        gate2_ci_status, he["sharpe_diff"]
    )
else:
    # `no_data` 是门槛无数据可读时已有的状态，`gate_passes` 也已将其在评估产物中映射为 null。如果另造第四种状态，就会把一个没有对应显示标签的字符串传给 `fmt_gate`。
    gate2_ci_status = None
    gate2_status = "no_data"
gate2_evidence = (
    "Holdout strategy vs EW diff-Sharpe = "
    f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])} "
    f"({gate2_ci_status})"
    if HO_VS_EW_AVAILABLE
    else "the holdout has not been evaluated, so this gate has no comparison to read"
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
# **本分析不能说明什么。**
#
# **验证窗口处于一种市场状态，留出期处于另一种。** 利率下行期间美国股票持续强势十年，只说明我们长时间观察了同一种市场环境，不能代表多种市场环境。若留出期只有一两年，且处于另一种市场状态，就无法区分两种情况：策略已经失效，或者策略仍然有效，但其适用的环境没有出现在留出期。衰减区间的宽度体现了这种不确定性，并非检验本身有缺陷。
#
# **点估计与区间可能指向不同方向，两者都可以成立。** 如果衰减的区间跨越零，就无法在统计上确认衰减；如果衰减的点估计很大，这个较大的数值仍是最可能的估计值。只报告区间容易让人放心，只报告点估计又像是已有定论。§6 因此同时报告两者。
#
# **缺少针对配置选择进行校正的统计量时，样本内检验提供的保障比看上去弱。** 概率夏普比率在评估夏普比率时考虑了单个收益分布的形状，却没有考虑选中当前配置之前一共尝试过多少种配置。只有折减夏普比率和回测过拟合概率考虑了这一点。如果 `cohort_metrics` 中没有这条策略沿革的记录，这两项统计量就都不可得。
#
# **本案例没有对策略容量建模。** 策略使用设定的初始资金，每月调仓，持有投资范围中五分之一的标的。这里的计算均未计入市场冲击。在实盘中为流动性较低的债券基金和商品基金确定仓位时，会面临 §5 的各条曲线均未涵盖的成本。

# %% [markdown]
# **这个案例为跨案例比较提供什么？** 它提供了一个只做多、跨资产、每月再平衡的观测点。投资范围中的成员本身就是分散化组合，一年再平衡十二次，而非每日调整。第 20 章会从下方写出的评估产物中读取两项内容：入选配置的夏普比率及其区间、留出期的最终核验。如果留出期尚未评估，后一项会整体缺省，而不是写成一组 null 字段；这样跨案例面板就不会把未运行的阶段与已经运行的结果混在一起取平均。

# %%
search_ctx = ctx
assessment = {
    "case_study": CASE_STUDY,
    "primary_label": PRIMARY_LABEL,
    "spine_version": "v1",
    "rank1": {
        "family": RANK1_FAMILY,
        "config_name": RANK1_CONFIG,
        "label": SELECTED_LABEL,
        "prediction_hash": TOP_PHASH,
        "validation_backtest_hash": TOP_HASH,
        "holdout_backtest_hash": HO_HASH,  # 在留出期完成评估前为 None。
    },
    "headline_performance": {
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
        },
        "ann_return": {
            "point": val_full["cagr"],
            "ci95_lo": val_full["ann_return_ci95_lo"],
            "ci95_hi": val_full["ann_return_ci95_hi"],
        },
        "max_drawdown": {
            "point": val_full["max_drawdown"],
            "ci95_lo": val_full["max_dd_ci95_lo"],
            "ci95_hi": val_full["max_dd_ci95_hi"],
        },
        "psr_pvalue": val_full["psr_pvalue"],
        "bootstrap_block_length": int(val_full["bootstrap_block_length"]),
        "bootstrap_n": int(val_full["bootstrap_n"]),
    },
    "selection_bias": {
        "k_variants": (
            int(val_full["k_variants"]) if val_full.get("k_variants") is not None else None
        ),
        "dsr": val_full.get("dsr"),
        "dsr_pvalue": val_full.get("dsr_pvalue"),
        "expected_max_sharpe": val_full.get("expected_max_sharpe"),
        "min_trl_periods": val_full.get("min_trl_periods"),
        "pbo": val_full.get("pbo"),
        "pbo_n_folds": (
            int(val_full["pbo_n_folds"]) if val_full.get("pbo_n_folds") is not None else None
        ),
        "pbo_n_combinations": (
            int(val_full["pbo_n_combinations"])
            if val_full.get("pbo_n_combinations") is not None
            else None
        ),
        "selection_adjustment_unavailable": val_full.get("dsr") is None,
    },
    "benchmark_relative": {
        "benchmark_name": "equal_weight_universe",
        "benchmark_validation_sharpe": ew_val["sharpe"] if ew_val is not None else None,
        "benchmark_holdout_sharpe": ew_ho["sharpe"] if HO_VS_EW_AVAILABLE else None,
        "alpha_annualized_placebo": float(alpha_daily * PERIODS_PER_YEAR),
        "alpha_t_hac": float(alpha_t),
        "beta_to_ew": float(beta),
        "factor_attribution": format_attribution_summary(_reg, _boot),
    },
    # 只有确实做过留出期最终核验时，产物才记录该项。在这个键下放置一组 null 值，会让下游误以为实测未发现衰减，实际上只是这个阶段尚未运行。而第 20 章正要依据这些字段做跨案例汇总。
    "holdout_decay": None
    if not VAL_HO_DECAY_AVAILABLE
    else {
        "val_hash": TOP_HASH,
        "holdout_hash": HO_HASH,
        "sharpe_diff": vh["sharpe_diff"],
        "sharpe_diff_ci95_lo": vh["sharpe_diff_ci95_lo"],
        "sharpe_diff_ci95_hi": vh["sharpe_diff_ci95_hi"],
        "sharpe_diff_p_value": vh["p_value"],
        "info_ratio": vh["info_ratio"],
        "decay_classification": ci_status(vh["sharpe_diff_ci95_lo"], vh["sharpe_diff_ci95_hi"]),
        "vs_ew_holdout": None
        if not HO_VS_EW_AVAILABLE
        else {
            "sharpe_diff": he["sharpe_diff"],
            "sharpe_diff_ci95_lo": he["sharpe_diff_ci95_lo"],
            "sharpe_diff_ci95_hi": he["sharpe_diff_ci95_hi"],
            "p_value": he["p_value"],
            "ci_status": ci_status(he["sharpe_diff_ci95_lo"], he["sharpe_diff_ci95_hi"]),
        },
    },
    "search_context": {
        "total_signal_backtests": int(search_ctx["total"]),
        "median_sharpe": search_ctx["median_sharpe"],
        "p90_sharpe": search_ctx["p90_sharpe"],
        "pct_positive": search_ctx["pct_positive"],
    },
    "kill_gates": {
        "validation_sharpe_ci_lower_bound_geq_zero": gate_passes(gate1_status),
        "holdout_vs_ew_ci_does_not_exclude_zero_negatively": gate_passes(gate2_status),
    },
    "ch20_handoff": {
        "contributes_to": [
            "Ch20 nb01 - cross-CS leading Sharpe and holdout-decay aggregation",
            "Ch20 nb05 - strategy-vs-universe holdout panel (long-only multi-asset datapoint)",
        ],
        "asset_class_label": "etfs_cross_asset",
        "rebalance_cadence": setup["decision"]["cadence"],
    },
}
assessment_path = write_strategy_assessment(CASE_STUDY, assessment)
# 显示文字：strategy_assessment.json 已写入：`{assessment_path}`
print(f"strategy_assessment.json written to: {assessment_path}")
