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
# <a id="us-firm-characteristics---strategy-analysis"></a>
#
# # 美国公司特征：策略分析
#
# 本笔记本将美国公司特征案例的回测登记记录整理为该案例自身的策略评估。报告指标及其区块自助法置信区间，每项比较均通过 `backtest_paired_metrics` 进行。最终留出期判断以配对比较为基础，不仅看两个点估计的差。跨案例比较留到第 20 章。
#
# **学习目标**
#
# - 从登记库读取可反映不确定性的回测指标，包括夏普比率及置信区间、概率夏普比率（PSR）和降胀夏普比率（DSR），避免只摘录点估计。
# - 从所选验证运行的完整策略规格确定唯一的留出期评估，避免根据留出表现重新挑选。
# - 根据入选股票的非流动性特征，采用更符合微盘股实际情况的扩展成本网格，量化实施摩擦。
# - 区分衰减区间包含零的两种解释：可能确实没有衰减，也可能只是一年的留出样本太短。
#
# **书中对应内容**：第 20 章第 20.1 节。第 9 节的移交结果供第 20 章
# 跨案例汇总使用。
#
# **前置条件**：案例流程至少运行到
# [`16_holdout_backtest`](16_holdout_backtest.ipynb)，并具备登记库（`case_studies/us_firm_characteristics/run_log/registry.db`）。
#
# **范围**：不训练模型，也不重新跑回测。在本笔记本运行前，案例流程会登记
# 派生的配对指标行，此后分析只读取登记库。

# %%
# 中文说明
# 美国公司特征：策略分析。
"""US Firm Characteristics - Strategy Analysis."""

import datetime as _dt
import json
import sqlite3

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# ml4t.diagnostic 会加载 cudart，须先导入 torch，使其自带的运行库在符号解析时优先。导入仅用于这个副作用，ruff 无法识别；若没有 noqa，清理无用导入时会删除它，导致笔记本加载 cudart 失败。
import torch  # noqa: F401
import yaml
from matplotlib.colors import LinearSegmentedColormap

# %%
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.integration import (
    BacktestReportMetadata,
    generate_tearsheet_from_run_artifacts,
)
from ml4t.diagnostic.visualization.backtest.tail_risk import plot_tail_risk_analysis
from ml4t.diagnostic.visualization.portfolio.drawdown_plots import (
    plot_drawdown_underwater,
)
from ml4t.diagnostic.visualization.portfolio.returns_plots import (
    plot_annual_returns_bar,
    plot_cumulative_returns,
    plot_monthly_returns_heatmap,
    plot_returns_distribution,
)
from ml4t.diagnostic.visualization.portfolio.risk_plots import plot_rolling_sharpe

# %%
from case_studies.research.population import split_unpublished_members
from case_studies.research.workspace import open_study
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.benchmark import load_benchmark_metrics, load_benchmark_returns
from case_studies.utils.conformal import CALIBRATION_VERSION
from case_studies.utils.external_benchmarks import (
    align_to_strategy_monthly as align_external_benchmark_monthly,
)
from case_studies.utils.external_benchmarks import (
    compute_benchmark_diagnostics,
    compute_subperiod_diagnostics,
    load_ff_market_returns,
)

# %%
from case_studies.utils.factor_attribution import (
    compute_bootstrap_ci,
    compute_rolling_exposures,
    load_factor_data,
    plot_attribution_waterfall,
    plot_rolling_exposures,
    run_factor_regression,
    run_placebo_benchmark,
)
from case_studies.utils.notebook_contracts import degenerate_prediction_sql
from case_studies.utils.registry import (
    load_backtest_fold_metrics,
    load_backtest_metrics,
    load_paired_metrics,
    load_prediction_index,
)
from case_studies.utils.strategy_analysis import (
    ci_status,
    fmt_gate,
    gate1_validation_sharpe_geq_zero,
    gate2_holdout_diff_not_excludes_zero_negatively,
    rank_backtests_on_common_support,
    resolve_solvent_carrier,
    select_holdout_self_backtest,
)
from utils.paths import display_path, get_case_study_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, ml4t_diverging, show_with_alt

# %% [markdown]
# Papermill 只能覆盖下方单元中定义的名称。若没有这一单元，就无法使用与生产相同的运行器缩小规模运行，也就无法作生产前的检查。

# %% tags=["parameters"]
CASE_STUDY = "us_firm_characteristics"
SEED = 42
# 即使下文不直接读取，这两个名称也要保留绑定。测试框架正是据此强制预览并提供工作区；`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 明确寻找这一对。缺失它们时正式分支会就地重新生成结果，依赖 CI 检出目录没有的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在读取路径或登记库之前先打开研究案例。预览时，这会激活工作区并在整个进程重写 `ML4T_OUTPUT_DIR`；若预先构建 `CASE_DIR` 或 `BacktestExplorer`，它仍会指向已发布登记库，而后续读取的却是预览库。只打开一次并复用；下方若再次调用 `open_study`，会重新激活环境。若两次调用对层级的判断不同，笔记本甚至可能在一页之中悄然切换登记库。

# %%
study = open_study(CASE_STUDY, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %%
PRIMARY_LABEL = "fwd_ret_1m"  # setup.yaml 指定的主标签，基准序列以该标签为键
PERIODS_PER_YEAR = 12  # 月度决策频率
CASE_DIR = get_case_study_dir(CASE_STUDY)
OUTPUT_DIR = get_output_dir(20, CASE_STUDY)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
set_global_seeds(SEED)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

explorer = BacktestExplorer(CASE_STUDY)
print(explorer)


# %% [markdown]
# 紧凑的格式化函数在面向读者的表格中明确标示登记库缺失值。


# %%
def _fmt_ci(point: float | None, lo: float | None, hi: float | None, fmt: str = ".3f") -> str:
    # 中文说明
    # 紧凑的 `点估计 [下限, 上限]` 格式化函数，可处理 NULL。
    """Compact `point [lo, hi]` formatter with NULL-safety."""
    if point is None:
        return "-"
    p = format(point, fmt)
    if lo is None or hi is None:
        return f"{p} [-, -]"
    return f"{p} [{format(lo, fmt)}, {format(hi, fmt)}]"


# %%
def _fmt(val: float | None, fmt: str = ".4f") -> str:
    return "-" if val is None else format(val, fmt)


# %% [markdown]
# <a id="the-two-derived-tables-this-notebook-reads"></a>
#
# ### 本笔记本读取的两张派生表
#
# 将本笔记本自身的 `PERIODS_PER_YEAR` 传给 `populate_paired_metrics`。默认也会从案例声明解析出相同的 12，所以显式传参是为了让读者在调用位置就看清这个量。这里以前曾对月频案例使用 252 的平方根年化；明确列出频率，能防止这种问题被掩盖。
#
# `cohort_metrics` 保存第 3 节用于下调夏普比率的选择偏差统计，`backtest_paired_metrics` 保存第 6 节留出期结论使用的自助法比较。两者都从扫描中已登记的行派生，无需新回测。读者重新生成登记库时，如果缺少这些派生结果，这里会补算。
#
# 比填充结果更重要的是写入前检查。两项计算都具有幂等性，能精确再现已存数值，但执行仍会改写登记库文件，而本案例所发布的每个数字都来自这个文件。因此只有本笔记本需要的内容确实缺失时才执行。
#
# “缺失”按第 6 节真正读取的最终比较来定义：须有一条 `val_rank1_self` 配对，且其中接受比较的策略就是本笔记本解析出的留出回测。两种更宽松的判据都试过，都不可靠。验证配对一写入，行数便永远非零，后续就不会生成留出配对。只要曾经为任何留出回测生成过配对，即便属于已退役旧版，基准类别集合也不再为空；于是修正配置、重跑留出期后，表里可能还只有旧版配对，而检查拒绝补算，第 6 节随后抛出 `Incomplete holdout closure pairs`。本案例重新生成留出结果时就实际发生过。

# %%
from case_studies.utils.cohort_metrics import compute_and_register
from case_studies.utils.paired_metrics import populate_paired_metrics
from case_studies.utils.uncertainty import ENTIRE_REGISTRY, annualize_per_period_sharpe_fields

_db = CASE_DIR / "run_log" / "registry.db"
# 仅纳入发布者当前仍认可的预测集合。`compute_and_register` 按预测限制统计组的范围；若不限制，就会覆盖整个登记库：这里的 22 个配置拥有不止一代训练结果，而在为 fwd_ret_1m_win 和 fwd_class_1m 回测后，候选池还增加了约 2,300 次回测。K 是降胀夏普计算所用的除数，范围不受限便会按本页未描述的总体作校正。所有声明的标签都要保留，因为它们都在基准阶段竞争且都有资格入选。需要排除的是已被替代的旧版结果。
_live_index = split_unpublished_members(
    study,
    load_prediction_index(CASE_STUDY, split="validation"),
)
LIVE_PREDICTIONS = _live_index.live["prediction_hash"].to_list()
if not LIVE_PREDICTIONS:
    raise RuntimeError(f"no live validation prediction sets for {CASE_STUDY}")
# 显示文字：现行预测集合：`{len(LIVE_PREDICTIONS):,}`
print(f"Live prediction sets: {len(LIVE_PREDICTIONS):,}")
# 预检询问的是这一次具体留出回测，故必须事先解析。第 6 节会再解析并核实两次一致。采用 `resolve_solvent_carrier` 而非仅使用来源链解析器：两者选择相同，但前者还能拒绝权益跌至零的所选配置。
_lineage = resolve_solvent_carrier(CASE_STUDY)
_expected_holdout = _lineage["holdout_backtest_hash"]
with sqlite3.connect(str(_db)) as _con:
    _tables = {r[0] for r in _con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    _n_cohorts = (
        _con.execute("SELECT count(*) FROM cohort_metrics").fetchone()[0]
        if "cohort_metrics" in _tables
        else 0
    )
    _n_pairs = (
        _con.execute("SELECT count(*) FROM backtest_paired_metrics").fetchone()[0]
        if "backtest_paired_metrics" in _tables
        else 0
    )
    _kinds_present = (
        {
            row[0]
            for row in _con.execute(
                "SELECT DISTINCT benchmark_kind FROM backtest_paired_metrics "
                "WHERE challenger_hash IS ?",
                (_expected_holdout,),
            )
        }
        if "backtest_paired_metrics" in _tables
        else set()
    )
    # 表中存在记录，说明派生表曾经构建，却不能说明当时采用的是本笔记本报告的总体。把统计组限于当前预测会改变 K，而旧的未限范围记录仍可能采用相同枚举值。只检查存在会误接受旧记录，并打印“已存在，未写入”，使校正继续基于本页并未描述的总体。若统计组未记下成员、领先者属于已退役预测，或所属阶段仍包含退役预测，就判为陈旧；配对任一侧陈旧也一样。这与最早处理该问题的 `case_studies/etfs/20_strategy_analysis.py` 中的 `_stale_derived_rows` 判据相同。
    _live_payload = json.dumps(LIVE_PREDICTIONS)
    _stale_cohorts = (
        _con.execute(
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
            (_live_payload,),
        ).fetchone()[0]
        if "cohort_metrics" in _tables
        else 0
    )
    _stale_pairs = (
        _con.execute(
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
            (_live_payload,),
        ).fetchone()[0]
        if "backtest_paired_metrics" in _tables
        else 0
    )
REQUIRED_PAIR_KINDS = {"val_rank1_self", "equal_weight_holdout_side_artifact"}
if (
    _n_cohorts == 0
    or not REQUIRED_PAIR_KINDS.issubset(_kinds_present)
    or _stale_cohorts
    or _stale_pairs
):
    _cohort_counts = compute_and_register(CASE_STUDY, prediction_hashes=LIVE_PREDICTIONS)
    # 直接传入来源链，以免内部另行推导。若填充器自行按原始夏普比率排名，就会成为解析器、本笔记本和成本扫描之外的第四套选择规则；它此前确实选过退役的共形版本，使配对所描述的策略与案例实际报告的配置不同。前面的统计组调用范围限于 `LIVE_PREDICTIONS`，而这里的配对从所有已登记预测集合选取。此处明确说明范围；是否进一步缩小是另一项决策。`replace_all=False` 让写入保持追加行为，与本笔记本此前一致。
    _paired_rows = populate_paired_metrics(
        CASE_STUDY,
        periods_per_year=PERIODS_PER_YEAR,
        carrier=_lineage,
        prediction_hashes=ENTIRE_REGISTRY,
        replace_all=False,
    )
    _n_cohorts = sum(_cohort_counts[k] for k in ("family", "stagelabel", "label"))
    _n_pairs = sum(1 for row in _paired_rows if "skip" not in row)
    # 显示文字：cohort_metrics：`{_n_cohorts}` 行；backtest_paired_metrics：`{_n_pairs}` 对（已写入）
    print(f"cohort_metrics: {_n_cohorts} rows; backtest_paired_metrics: {_n_pairs} pairs (written)")
else:
    # 显示文字：cohort_metrics：`{_n_cohorts}` 行；backtest_paired_metrics：`{_n_pairs}` 对（已有记录，未写入）
    print(
        f"cohort_metrics: {_n_cohorts} rows; backtest_paired_metrics: {_n_pairs} pairs "
        "(already present, nothing written)"
    )


# %% [markdown]
# <a id="1-handoff-from-model-analysis"></a>
#
# ## 第 1 节　从模型分析接收结果
#
# 策略阶段承接 `10_model_analysis.py` 第 8 节选出的一个模型。第 3 节的降胀夏普和第 6 节的留出期检验正是要处理这次选择的影响，所以在此先交代选择过程。
#
# 选择规则由研究流程决定：在基准和资产配置两个阶段中，选验证回测夏普比率最高者。此处不覆盖该规则，实际入选的模型族、配置和标签均从下方解析器读取并打印。预测集合的 IC 是将连续型模型分数与连续型已实现收益进行比较。
#
# 三个声明标签均参加回测：设置中指定的主标签 `fwd_ret_1m`、缩尾标签 `fwd_ret_1m_win` 与分类变体 `fwd_class_1m`。它们在基准阶段竞争，选择覆盖全部三个，因此策略阶段要使用的标签从下方解析器读取，不能直接假定为主标签。

# %% [markdown]
# 当存在修正后的共形配置记录时，共用解析器采用共同覆盖期的比较约定：这些候选比等权基准晚一折才开始，直接按登记的全时段结果排名，会把部分由较短窗口引起的差异误归于仓位配置规则。只在验证集选一次策略，留出期不参与排名。
#
# 实际入选的仓位规则从所选运行自己的策略规格读取，因为等权基准和其他配置方法变体都是候选，两类都有机会胜出。

# %%
rank1 = resolve_solvent_carrier(CASE_STUDY)
TOP_HASH = rank1["val_backtest_hash"]
TOP_PHASH = rank1["val_prediction_hash"]
RANK1_STAGE = rank1["val_stage"]
RANK1_FAMILY = rank1["family"]
RANK1_CONFIG = rank1["config_name"]
RANK1_LABEL = rank1["label"]
COMMON_SUPPORT_SHARPE = rank1["val_sharpe"]
COMMON_SUPPORT_N = rank1["comparison_n_periods"]
COMMON_SUPPORT_START = rank1["comparison_start"]
COMMON_SUPPORT_END = rank1["comparison_end"]

with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as _con:
    _spec = json.loads(
        _con.execute(
            "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?", (TOP_HASH,)
        ).fetchone()[0]
    )
RANK1_ALLOCATOR = (_spec.get("strategy", {}).get("allocation") or {}).get("method", "equal_weight")
RANK1_TOP_K = int(_spec["strategy"]["signal"]["top_k"])


# %% [markdown]
# 登记库元数据将所选运行及其预测侧 IC 与下游使用的精确验证哈希绑定。


# %%
with sqlite3.connect(str(_db)) as _con:
    _row = _con.execute(
        "SELECT ic_mean_daily, ic_ci_lo, ic_ci_hi, ic_t_hac, ic_p_hac, ic_n_days, "
        "ic_hac_lag, ic_pct_positive "
        "FROM prediction_metrics WHERE prediction_hash = ?",
        (TOP_PHASH,),
    ).fetchone()


# %% [markdown]
# 选择偏差统计来自包含所选验证运行的模型族统计组。


# %%
with sqlite3.connect(str(_db)) as _con:
    _cohort_row = _con.execute(
        "SELECT k_variants, dsr_raw, dsr_raw_pvalue, dsr_mp, dsr_mp_pvalue, "
        "dsr_er, dsr_er_pvalue, expected_max_sharpe_raw, "
        "expected_max_sharpe_mp, expected_max_sharpe_er, min_trl_periods_raw, "
        "min_trl_periods_mp, min_trl_periods_er, pbo, pbo_n_combinations, "
        "pbo_n_folds, leader_hash, leader_sharpe "
        "FROM cohort_metrics "
        "WHERE cohort_type='family' AND stage=? AND label=? AND family=?",
        (RANK1_STAGE, RANK1_LABEL, RANK1_FAMILY),
    ).fetchone()


# %%
COHORT = (
    {
        "k_variants": _cohort_row[0],
        "dsr_raw": _cohort_row[1],
        "dsr_raw_pvalue": _cohort_row[2],
        "dsr_mp": _cohort_row[3],
        "dsr_mp_pvalue": _cohort_row[4],
        "dsr_er": _cohort_row[5],
        "dsr_er_pvalue": _cohort_row[6],
        "expected_max_sharpe_raw": _cohort_row[7],
        "expected_max_sharpe_mp": _cohort_row[8],
        "expected_max_sharpe_er": _cohort_row[9],
        "min_trl_periods_raw": _cohort_row[10],
        "min_trl_periods_mp": _cohort_row[11],
        "min_trl_periods_er": _cohort_row[12],
        "pbo": _cohort_row[13],
        "pbo_n_combinations": _cohort_row[14],
        "pbo_n_folds": _cohort_row[15],
        "leader_hash": _cohort_row[16],
        "leader_sharpe": _cohort_row[17],
    }
    if _cohort_row is not None
    else None
)


# %%
ic_mean, ic_lo, ic_hi, ic_t, ic_p, ic_ndays, ic_lag, ic_pct = _row

# 显示文字：排名第 1：模型族=`{RANK1_FAMILY}`，配置=`{RANK1_CONFIG}`，标签=`{RANK1_LABEL}`
print(f"Rank-1: family={RANK1_FAMILY}, config={RANK1_CONFIG}, label={RANK1_LABEL}")
print(f"        prediction_hash={TOP_PHASH}, backtest_hash={TOP_HASH}")
# 显示文字：共同覆盖期夏普比率=`{COMMON_SUPPORT_SHARPE:.4f}`，n=`{COMMON_SUPPORT_N}`，从 `{COMMON_SUPPORT_START:%Y-%m-%d}` 到 `{COMMON_SUPPORT_END:%Y-%m-%d}`
print(
    f"        common-support Sharpe={COMMON_SUPPORT_SHARPE:.4f}, "
    f"n={COMMON_SUPPORT_N}, {COMMON_SUPPORT_START:%Y-%m-%d} to {COMMON_SUPPORT_END:%Y-%m-%d}"
)
# 显示文字：配置中的主标签=`{PRIMARY_LABEL}`；以下比较采用实际排名第 1 的标签=`{RANK1_LABEL}`。
print(
    f"        setup-primary label={PRIMARY_LABEL}; comparisons follow rank-1 label={RANK1_LABEL}."
)
print()
# 显示文字：各决策时点的 IC（验证集，连续预测分数与连续实际收益）：
print("Per-decision-time IC (validation, continuous score vs continuous returns):")
# 显示文字：IC = `{_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}`（HAC，滞后阶数=`{int(ic_lag)}`）
print(f"  IC = {_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}  (HAC, lag={int(ic_lag)})")
print(f"  t_HAC = {ic_t:.3f}, p_HAC = {ic_p:.3e}")
print(f"  n_days = {int(ic_ndays)}, pct_positive = {ic_pct:.1%}")
# 显示文字：置信区间状态：`{ci_status(ic_lo, ic_hi)}`
print(f"  CI status: {ci_status(ic_lo, ic_hi)}")


# %% [markdown]
# 留出期运行是由入选验证运行推导出来的，无须再挑选。解析器要求策略规格精确匹配、检查点相同，并要求训练运行自身的交叉验证声明含有留出折。因此返回的是 [`15_holdout_predictions`](15_holdout_predictions.ipynb) 重新拟合、由 [`16_holdout_backtest`](16_holdout_backtest.ipynb) 交易的结果，不会误用在验证折上拟合、却拿到此处评分的模型。若放松这些条件，就可能按留出表现挑配置方法，把事后选择伪装成评估。


# %%
HO_HASH = select_holdout_self_backtest(CASE_STUDY, TOP_HASH)
if HO_HASH is None:
    raise RuntimeError("No strict-lineage holdout matches the selected validation run.")
if rank1["holdout_backtest_hash"] != HO_HASH:
    raise RuntimeError("Canonical resolver and exact-spec holdout lookup disagree.")

with sqlite3.connect(str(_db)) as _con:
    _holdout_meta = _con.execute(
        "SELECT p.training_hash, t.family, t.config_name, t.label, pm.ic_mean_daily "
        "FROM backtest_runs b "
        "JOIN prediction_sets p ON b.prediction_hash=p.prediction_hash "
        "JOIN training_runs t ON p.training_hash=t.training_hash "
        "JOIN prediction_metrics pm ON p.prediction_hash=pm.prediction_hash "
        "WHERE b.backtest_hash=? AND p.split='holdout'",
        (HO_HASH,),
    ).fetchone()
_HO_TRAINING_HASH, HO_FAMILY, HO_CONFIG, HO_LABEL, HO_IC = _holdout_meta


# %% [markdown]
# 分析开始前，发布登记库应已完整。两项派生的留出比较都必须存在，其中涉及验证的那一项必须准确指明已冻结的验证运行。


# %%
with sqlite3.connect(str(_db)) as _con:
    _holdout_pairs = _con.execute(
        "SELECT benchmark_kind, benchmark_hash FROM backtest_paired_metrics "
        "WHERE challenger_hash=? AND benchmark_kind IN "
        "('val_rank1_self', 'equal_weight_holdout_side_artifact')",
        (HO_HASH,),
    ).fetchall()
_pair_map = {kind: benchmark_hash for kind, benchmark_hash in _holdout_pairs}
if set(_pair_map) != {"val_rank1_self", "equal_weight_holdout_side_artifact"}:
    raise RuntimeError(f"Incomplete holdout closure pairs: {_pair_map}")
if _pair_map["val_rank1_self"] != TOP_HASH:
    raise RuntimeError("Holdout decay is not paired against the frozen validation run.")


# %%
# 显示文字：严格匹配来源链的留出期结果：`{HO_FAMILY}`/`{HO_CONFIG}`，标签=`{HO_LABEL}`，backtest_hash=`{HO_HASH}`，IC=`{HO_IC:.4f}`
print(
    f"Strict-lineage holdout: {HO_FAMILY}/{HO_CONFIG}, label={HO_LABEL}, "
    f"backtest_hash={HO_HASH}, IC={HO_IC:.4f}"
)

# %% [markdown]
# 上方 IC 表应按连续分数与连续收益的关系解读。HAC 校正后的置信区间状态显示，预测优势是否在正向达到 `excludes_zero_strong`。预测阶段 IC 如何转化为策略表现，取决于组合集中度：同一 IC 用在少数股票或覆盖整个横截面，产生的夏普比率会不同。第 3 节将结合扫描过的 k 种变体，报告调整选择效应后的夏普比率。
#
# 本案例在 `setup.yaml` 中未编码专用的**终止条件**。第 9 节检查两个通用门槛：(i) 验证期夏普比率置信区间下限 ≥ 0；(ii) 留出期策略相对等权基准的配对区间没有在负向完全排除零。两项均报告通过、部分通过或失败，不据此作投资建议。

# %% [markdown]
# <a id="2-search-context-family-comparison-and-lineage-waterfall"></a>
#
# ## 第 2 节　搜索范围、模型族比较与各阶段结果沿革
#
# 等权基准覆盖完整的“模型族 × 配置 × 标签”网格。下表先汇总搜索结果分布，再按族定位所选运行。这样不仅看到最大值，还能看到为找到它进行了多大规模的搜索。

# %% tags=["results"]
ctx = explorer.search_context("signal")
search_table = pl.DataFrame(
    [
        {"metric": "Total baseline backtests", "value": f"{ctx['total']:,}"},
        {"metric": "Mean Sharpe", "value": f"{ctx['mean_sharpe']:.3f}"},
        {"metric": "Median Sharpe", "value": f"{ctx['median_sharpe']:.3f}"},
        {"metric": "P90 Sharpe", "value": f"{ctx['p90_sharpe']:.3f}"},
        {"metric": "% positive Sharpe", "value": f"{ctx['pct_positive']:.1f}%"},
        {"metric": "Top-by-Sharpe in this sweep", "value": f"{ctx['champion_sharpe']:.3f}"},
        {"metric": "Top-by-Sharpe percentile", "value": f"{ctx['champion_percentile']:.1f}%"},
    ]
)
# 显示文字：等权基准的搜索范围：
print("Equal-weight baseline search context:")
print(search_table)

# %%
with sqlite3.connect(str(_db)) as _con:
    _famdf = pl.DataFrame(
        _con.execute(
            """
            SELECT
                t.family,
                bm.sharpe,
                bm.max_drawdown,
                bm.sharpe_ci95_lo,
                bm.sharpe_ci95_hi
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t  ON p.training_hash = t.training_hash
            WHERE b.stage = 'signal'
              AND p.split = 'validation'
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """
        ).fetchall(),
        schema=["family", "sharpe", "max_drawdown", "sharpe_ci95_lo", "sharpe_ci95_hi"],
        orient="row",
    )

# 仅对始终有清偿能力的运行计算统计量，并在旁边计数其余运行。这与 `11_backtest` 的分族表做法一致，避免同一模型族出现两套中位数。如果权益已降到零，就没有资本继续实现收益，这种夏普算术结果不能参与移动中位数；但若剔除却不计数，又会形成仅按幸存者评价模型族的偏差。未记录回撤的运行另计，因为从未测出的失败并不等于破产。查询不按夏普值提前过滤，破产运行的夏普可能为空，在 SQL 中剔除就会使 `insolvent` 来不及将它计入。
_solvent = pl.col("max_drawdown") > -1.0
_solvent_mask = _solvent.fill_null(False)
family_summary = (
    _famdf.group_by("family")
    .agg(
        n=_solvent.sum(),
        insolvent=(pl.col("max_drawdown") <= -1.0).sum(),
        unknown=pl.col("max_drawdown").is_null().sum(),
        sharpe_median=pl.col("sharpe").filter(_solvent_mask).median(),
        sharpe_q25=pl.col("sharpe").filter(_solvent_mask).quantile(0.25),
        sharpe_q75=pl.col("sharpe").filter(_solvent_mask).quantile(0.75),
        sharpe_max=pl.col("sharpe").filter(_solvent_mask).max(),
        pct_positive=(pl.col("sharpe").filter(_solvent_mask) > 0).mean() * 100,
    )
    .sort("sharpe_median", descending=True, nulls_last=True)
)
# 显示文字：各模型族等权基准的夏普比率汇总，只统计保持清偿能力的运行：
print("Family-level equal-weight baseline Sharpe summary, over the solvent runs:")
# 九列超出默认显示宽度，Polars 最先省略的恰好是中位数，而上文正请读者将它与最大值比较。
with pl.Config(tbl_cols=-1, tbl_width_chars=160):
    print(family_summary)

# %%
fig, ax = plt.subplots(figsize=(9, 4))
fams = family_summary["family"].to_list()
y = np.arange(len(fams))
medians = family_summary["sharpe_median"].to_numpy()
q25 = family_summary["sharpe_q25"].to_numpy()
q75 = family_summary["sharpe_q75"].to_numpy()
maxima = family_summary["sharpe_max"].to_numpy()

# 显示文字：中位数及四分位距
ax.errorbar(
    medians,
    y,
    xerr=[medians - q25, q75 - medians],
    fmt="o",
    color=COLORS["blue"],
    ecolor=COLORS["slate"],
    elinewidth=2.0,
    capsize=4,
    label="median with IQR",
)
ax.scatter(maxima, y, marker="x", color=COLORS["amber"], s=60, label="max", zorder=5)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels(fams)
# 显示文字：验证期夏普比率
ax.set_xlabel("Validation Sharpe")
# 显示文字：有一个模型族占据基准扫描结果的上尾
add_message_title(ax, "One family carries the upper tail of the baseline sweep")
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False)
# 显示文字：按模型族展示验证期夏普比率，每个族一行：标记为中位数，线段跨四分位区间，叉号为该族最大值，零值处有虚线。
show_with_alt(
    fig,
    "Validation Sharpe by model family, one row per family: a marker at the median with a bar "
    "spanning the interquartile range, a cross at the family maximum, and a dashed line at zero.",
)

# %% [markdown]
# 两项统计回答不同问题。中位数表明某族的配置一般是否值得交易；最大值只反映最幸运的那次达到哪里。无论该族是否有优势，尝试的配置越多，最大值都越可能上升。如果各族四分位区间重叠，入选运行的优势可能更多来自它恰位于本族分布的什么位置。

# %% [markdown]
# 来源链列出为所选预测集合登记的全部阶段。登记库中名为 `signal` 的阶段就是等权基准。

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

# 显示文字：所选预测已有的来源链阶段：
print("Lineage stages present for the selected prediction:")
for s, info in lineage.items():
    lo, hi = ci_lo.get(s), ci_hi.get(s)
    # 显示文字：`{s}`：哈希=`{info['backtest_hash']}`，夏普比率=`{_fmt_ci(info['sharpe'], lo, hi)}`
    print(f"  {s}: hash={info['backtest_hash']}, Sharpe={_fmt_ci(info['sharpe'], lo, hi)}")

missing_stages = [s for s in ("allocation", "cost_sensitivity", "risk_overlay") if s not in lineage]
if missing_stages:
    print()
    # 显示文字：未对该预测运行的阶段转换：`{missing_stages}`
    print(f"Stage transitions not run for this prediction: {missing_stages}")
    # 显示文字：（登记库中确有 cost_sensitivity 和 risk_overlay 的扫描，但登记时绑定了不同的 prediction_hashes。跨预测的阶段转换留给第 20 章。）
    print(
        "  (cost_sensitivity and risk_overlay sweeps exist in the registry but "
        "were registered against different prediction_hashes; cross-prediction "
        "stage transitions are Ch20's lane.)"
    )

# %% [markdown]
# 修正后的共形候选比等权基准晚一折开始，登记的时间窗口长短不同。直接比较两项夏普比率，会把部分窗口差异错误归因于仓位规则。下方在两边时间戳的精确交集上重算，若两侧仍未对齐则报错。
#
# 合格总体中每种仓位规则各占一行，列出该规则下最强的候选，通过排名找出，不点名预设。无论最终选择落在哪种规则，表格都能以同样方式解读；新增配置方法也会新增一行，不会悄悄落到检查范围之外。
#
# 这些行必须来自选择规则使用的同一个总体：两边都要与选中运行比较，下面还会核实它是否为自身所属规则的最强者。若扩大候选池，某个从未有资格入选的运行就可能令该检查失败。
#
# 要排除成本敏感性阶段。那些记录是同一策略按成本网格各项收费水平重跑，其中零成本版本自然可能超过其采用声明成本的原版本。若加入排名，就等于把成本假设当成仓位规则。基准模型族以及有某折只产生常数预测的预测集合也要按解析器的理由排除，因为都无资格作为正式案例策略。

# %% tags=["results"]
_ELIGIBLE_STAGES = ("signal", "allocation", "risk_overlay", "holdout")
with sqlite3.connect(str(_db)) as _con:
    _sizing_candidates = _con.execute(
        "SELECT b.backtest_hash, "
        "  COALESCE(json_extract(b.spec_json, '$.strategy.allocation.method'),"
        "           'equal_weight') AS allocator, "
        "  json_extract(b.spec_json, '$.strategy.allocation.calibration_version') AS calibration "
        "FROM backtest_runs b "
        "JOIN backtest_metrics bm ON bm.backtest_hash=b.backtest_hash "
        "JOIN prediction_sets p ON p.prediction_hash=b.prediction_hash "
        "JOIN training_runs t ON t.training_hash=p.training_hash "
        f"WHERE b.stage IN ({', '.join('?' * len(_ELIGIBLE_STAGES))}) "
        "AND p.split='validation' AND bm.sharpe IS NOT NULL "
        "AND t.family != 'benchmark' "
        # 使用与统计组校正相同的现行总体。若不限范围，会纳入选择时未参与排名的旧版运行，让它们影响共同覆盖期交集的长短。这样比较时使用的窗口与所选运行当初排名的窗口不同，图上标着解析器的期数，却展示另一段期间。
        f"AND p.prediction_hash IN ({', '.join('?' * len(LIVE_PREDICTIONS))})"
        + degenerate_prediction_sql("p.prediction_hash"),
        (*_ELIGIBLE_STAGES, *LIVE_PREDICTIONS),
    ).fetchall()

# 已被替代的共形校准不能成为候选；其余仓位规则无须作这种区分。现行约定从 `CALIBRATION_VERSION` 中读取。此处曾把 `walk_forward_v2` 写死为严格规则，当整体流程改用 `walk_forward_v3` 时，字面值与任何记录都不匹配，笔记本报出“no conformal candidate is registered”（未登记共形候选）。看似没运行过扫描，其实只是字符串过期。
#
# 从登记库读取哪些规则实际存在。过去本单元只点名 `equal_weight` 和 `conformal_weighted` 并为各自构建比较行，选择规则却覆盖整个配置扫描。后来缩尾标签的 `score_weighted` 配置排到第 1，它所属规则在表中没有行，下面因其与一个它根本没参加的排名不符而拒绝。只有从同一候选总体提取规则，“在自身仓位规则下最强”才确实描述本次选择，而非某两个手填条目的比较。
_method_of = {
    row[0]: row[1]
    for row in _sizing_candidates
    if row[1] != "conformal_weighted" or row[2] == CALIBRATION_VERSION
}
_methods = set(_method_of.values())
if "conformal_weighted" not in _methods:
    raise RuntimeError(
        f"No conformal candidate at the current calibration {CALIBRATION_VERSION!r} is "
        "registered. Re-run 12_portfolio_management: the registry's conformal generation "
        "predates the current contract and cannot be executed."
    )
if "equal_weight" not in _methods:
    raise RuntimeError("No equal-weight baseline candidate is registered.")
if TOP_HASH not in _method_of:
    raise RuntimeError(
        f"The selected run {TOP_HASH} is not in the eligible sizing population, so this "
        "comparison would rank it against candidates the selection never saw."
    )

sizing_ranking = rank_backtests_on_common_support(
    CASE_STUDY,
    sorted(_method_of),
    periods_per_year=PERIODS_PER_YEAR,
)
sizing_ranking = sizing_ranking.with_columns(
    pl.col("backtest_hash").replace_strict(_method_of).alias("method")
)
selection_comparison = (
    sizing_ranking.sort("sharpe", descending=True)
    .group_by("method", maintain_order=True)
    .first()
    .with_columns(
        pl.when(pl.col("backtest_hash") == TOP_HASH)
        .then(pl.col("method") + pl.lit(" (selected)"))
        .otherwise(pl.col("method"))
        .alias("method")
    )
)
if selection_comparison["n_periods"].n_unique() != 1:
    raise RuntimeError("Selection comparison does not have identical period support.")
if TOP_HASH not in selection_comparison["backtest_hash"].to_list():
    raise RuntimeError(
        "The selected run is not the strongest under its own sizing rule on common support, "
        "which means the registered ranking and the common-support ranking disagree."
    )
# 显示文字：各仓位规则在共同覆盖期内的最强候选：
print("Strongest candidate under each sizing rule, on common support:")
print(selection_comparison.select("method", "backtest_hash", "sharpe", "n_periods", "start", "end"))

# %%
stage_labels = selection_comparison["method"].to_list()
stage_values = selection_comparison["sharpe"].to_numpy()

fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
x = np.arange(len(stage_labels))
bars = ax.bar(
    x,
    stage_values,
    color=[COLORS["blue"], COLORS["amber"]],
    width=0.55,
)
ax.bar_label(bars, labels=[f"{value:.3f}" for value in stage_values], padding=4)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
ax.set_xticks(x, stage_labels)
_COMPARISON_N = int(selection_comparison["n_periods"][0])
# 显示文字：共同 `{_COMPARISON_N}` 个月覆盖期的验证夏普比率
ax.set_ylabel(f"Validation Sharpe on common {_COMPARISON_N}-month support")
# 显示文字：选择规则读取每种仓位方案的最高点
# 显示文字：在共享窗口内重新计算的各规则最强候选
add_message_title(
    ax,
    "Selection reads the peak of each sizing rule, not its average",
    subtitle="Strongest candidate under each rule, recomputed on the shared window",
)
# 显示文字：每种仓位规则一根柱，标出该规则最强候选的夏普比率，均在两种规则共同覆盖的月份上重算。
show_with_alt(
    fig,
    "One bar per sizing rule, each labelled with the Sharpe of the strongest candidate under that "
    "rule, recomputed on the months the two rules share.",
)

# %% [markdown]
# 对这项比较，有两件事同时成立。
#
# 选择规则只看验证回测夏普比率最高者，此处没有覆盖。上图哪种规则的柱子更高，策略阶段就采用哪种，第 3 节起描述的就是该项运行。
#
# 规则对每个候选只读一个数，并在候选中取最大值。它不衡量规则在网格其他位置表现如何，而 `12_portfolio_management` 正好测了这一点。在相同的十组预测、四种集中度下取平均，共形加权不如等权；而在最集中的设置下，其十次运行有八次最终权益为负，等权只有两次。某种规则可以拥有全网格最高的那一格，却整体偏弱，按最大值筛选无法辨别两者。
#
# 这是取最大值的性质，也是第 3 节要报告降胀夏普、第 6 节要在选择时从未看过的留出集上评估的原因。两种校正都不能恢复选择时没有查看的平均表现，只能限制可将多少峰值归因于搜索。
#
# 第 5 节把成本敏感性扫描解读为整个配置统计组的摩擦下限，不把它当作所选来源链的阶段转换。

# %% [markdown]
# <a id="3-headline-performance-with-uncertainty"></a>
#
# ## 第 3 节　主要业绩与不确定性
#
# 先在共同覆盖的比较窗口内选定规格，再通过 `backtest_metrics` 的区块自助法置信区间报告该运行的整个验证期记录。这两个窗口长度不同，上面的规格区块会打印两者，便于读者看出相差多少。
#
# 自助重抽的区块长度用于捕捉收益的序列依赖，无须恰好等于一个月的调仓间隔，却不能比它短。若在同一持有期内拆块重抽，就会把同一持仓内部的数据当成独立样本，低估区间应反映的依赖。下方单元末尾实际核算两者的关系，不满足就停止运行。

# %% tags=["results"]
full = load_backtest_metrics(CASE_STUDY, backtest_hash=TOP_HASH).row(0, named=True)

top_strategy = _spec["strategy"]
top_signal = top_strategy["signal"]
top_allocation = top_strategy.get("allocation") or {}

spec_block = {
    "case_study": CASE_STUDY,
    "family": RANK1_FAMILY,
    "config_name": RANK1_CONFIG,
    "label": RANK1_LABEL,
    "setup_primary_label": PRIMARY_LABEL,
    "signal_method": top_signal.get("method"),
    "allocator": top_allocation.get("method", "equal_weight"),
    "top_k": top_signal.get("top_k"),
    "rebalance_step": setup["labels"]["rebalance_step"][RANK1_LABEL],
    "cost_assumption": "stage-dependent; §5 reports the cost sensitivity curve",
    "cross_stage_rank1_stage": RANK1_STAGE,
    "selection_sharpe_common_support": COMMON_SUPPORT_SHARPE,
    "selection_window_periods": COMMON_SUPPORT_N,
    "full_validation_sharpe": full["sharpe"],
    "full_validation_periods": int(full["n_periods"]),
    "num_trades": int(full["num_trades"]) if full["num_trades"] is not None else None,
    "avg_turnover": full["avg_turnover"],
    "bootstrap_block_length": int(full["bootstrap_block_length"]),
    "bootstrap_n": int(full["bootstrap_n"]),
}
# 显示文字：选中运行的验证窗口：
print("Selected run, validation window:")
for k, v in spec_block.items():
    print(f"  {k}: {v}")

_block = int(full["bootstrap_block_length"])
_rstep = setup["labels"]["rebalance_step"][RANK1_LABEL]
if _block < _rstep:
    raise RuntimeError(
        f"bootstrap block is {_block} months against a {_rstep}-month rebalance step. A "
        "block shorter than the holding period resamples inside it, so the confidence "
        "intervals below would understate the serial dependence they exist to carry."
    )
# 显示文字：依赖性核查：自助区块长 `{_block}` 个月，调仓间隔 `{_rstep}` 个月，因此区块至少涵盖一个持有期
print(
    f"  dependence audit: bootstrap block={_block} months, rebalance step={_rstep} month, "
    "so the block spans at least one holding period"
)


# %% [markdown]
# 用紧凑的辅助函数生成各行，使指标表的构建逻辑更清楚。


# %%
def _row(metric: str, point: str, lo: str, hi: str, status: str) -> dict:
    return {"metric": metric, "point": point, "ci95_lo": lo, "ci95_hi": hi, "status": status}


# %% tags=["results"]
metric_specs = [
    ("Sharpe", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"),
    ("Sortino", "sortino", "sortino_ci95_lo", "sortino_ci95_hi"),
    ("Annualized return", "cagr", "ann_return_ci95_lo", "ann_return_ci95_hi"),
    ("Max drawdown", "max_drawdown", "max_dd_ci95_lo", "max_dd_ci95_hi"),
    ("Calmar", "calmar", "calmar_ci95_lo", "calmar_ci95_hi"),
]
headline_rows = [
    _row(name, _fmt(full[point]), _fmt(full[lo]), _fmt(full[hi]), ci_status(full[lo], full[hi]))
    for name, point, lo, hi in metric_specs
]
headline_rows.append(_row("PSR p-value (H0: SR <= 0)", _fmt(full["psr_pvalue"]), "-", "-", "n/a"))
# 登记库按单期尺度存储折减夏普比率和期望最大夏普比率。表中将两者年化，使其与夏普比率一行采用相同的尺度。
deflation = annualize_per_period_sharpe_fields(COHORT, PERIODS_PER_YEAR) if COHORT else None

for name, key, p_key, prefix in [
    ("DSR raw", "dsr_raw", "dsr_raw_pvalue", "raw"),
    ("DSR ER (maintainer default)", "dsr_er", "dsr_er_pvalue", "er"),
    ("DSR MP", "dsr_mp", "dsr_mp_pvalue", "mp"),
]:
    point = _fmt(deflation[key]) if deflation else "unavailable"
    status = (
        f"{prefix}_p={COHORT[p_key]:.3f}" if COHORT and COHORT[p_key] is not None else "unavailable"
    )
    headline_rows.append(_row(name, point, "-", "-", status))

headline_rows.extend(
    [
        _row(
            "Expected max Sharpe (ER)", _fmt(deflation["expected_max_sharpe_er"]), "-", "-", "n/a"
        ),
        _row("PBO", _fmt(COHORT["pbo"]), "-", "-", "n/a"),
        _row("k variants (family cohort)", str(int(COHORT["k_variants"])), "-", "-", "n/a"),
    ]
)
headline = pl.DataFrame(headline_rows)
# 显示文字：所选策略的主要指标及其置信区间：
print("Selected strategy, headline metrics with confidence intervals:")
print(headline)

# %% [markdown]
# 每条区间都从自身下限画到上限，再标出点估计，避免把误差线写成必须从点估计向两侧延伸的距离。区间包含点时两种画法相同；若不包含，这样仍能正常渲染并把异常显示出来。对于偏态序列，百分位自助区间并不保证包含全样本点估计，因此这种情形值得报告，却不能单凭它判定是错误。本案例曾确有缺陷：保存的 Sortino 比率与自助法用来计算区间的下行偏差定义不一致。下面会列出哪些指标落在自身边界之外。

# %%
ew_val = load_benchmark_metrics(CASE_STUDY, RANK1_LABEL, period="validation")
forest_metrics = [
    ("Sharpe", full["sharpe"], full["sharpe_ci95_lo"], full["sharpe_ci95_hi"]),
    ("Sortino", full["sortino"], full["sortino_ci95_lo"], full["sortino_ci95_hi"]),
    ("Calmar", full["calmar"], full["calmar_ci95_lo"], full["calmar_ci95_hi"]),
]

inverted = [
    f"{name} ({point:.4f} against [{lo:.4f}, {hi:.4f}])"
    for name, point, lo, hi in forest_metrics
    if not (lo <= point <= hi)
]
# 显示文字：所有点估计均在各自的区间内。
# 显示文字：下列点估计位于自身区间外，可能意味着点估计与区间并非同一量的两种测量：`{'; '.join(inverted)}`
print(
    "Every estimate lies inside its own interval."
    if not inverted
    else "Outside its own interval, so the estimate and the interval may not be the same "
    f"quantity measured two ways: {'; '.join(inverted)}"
)

fig, ax = plt.subplots(figsize=(8, 4))
y = np.arange(len(forest_metrics))
points = np.array([m[1] for m in forest_metrics])
los = np.array([m[2] for m in forest_metrics])
his = np.array([m[3] for m in forest_metrics])
ax.hlines(y, los, his, color=COLORS["slate"], linewidth=2.0)
ax.scatter(points, y, color=COLORS["blue"], s=49, zorder=3)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
ax.set_yticks(y)
ax.set_yticklabels([m[0] for m in forest_metrics])
ax.invert_yaxis()
# 显示文字：风险调整后比率
ax.set_xlabel("Risk-adjusted ratio")
_above_zero = sum(1 for _, _, lo, _ in forest_metrics if lo > 0)
# 显示文字：`{len(forest_metrics)}` 个风险调整指标中，`{_above_zero}` 个的区间下限高于零
# 显示文字：各风险调整指标的区间下限均高于零
add_message_title(
    ax,
    f"{_above_zero} of {len(forest_metrics)} risk-adjusted metrics hold a lower bound above zero"
    if _above_zero < len(forest_metrics)
    else "Every risk-adjusted metric holds a lower bound above zero",
)
# 显示文字：每个风险调整指标占一行，水平线从区间下限延伸到上限，点表示估计值；零处有虚线。
show_with_alt(
    fig,
    "One row per risk-adjusted metric, each a point estimate on a horizontal line spanning its "
    "interval, against a dashed line at zero.",
)

# %%
strat_returns_path = CASE_DIR / "run_log" / "backtest" / TOP_HASH / "daily_returns.parquet"
strat_df = (
    pl.read_parquet(strat_returns_path)
    .sort("timestamp")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select(pl.col("ts"), pl.col("daily_return").alias("strategy"))
)

bench_val = (
    load_benchmark_returns(CASE_STUDY, RANK1_LABEL, period="validation")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select(pl.col("ts"), pl.col("ew_return").alias("benchmark"))
)

aligned = strat_df.join(bench_val, on="ts", how="inner").sort("ts")
# 显示文字：验证期叠加对照窗口：`{aligned['ts'].min()}` → `{aligned['ts'].max()}`，n=`{aligned.height}`
print(
    f"Validation overlay window: {aligned['ts'].min()} → {aligned['ts'].max()}, n={aligned.height}"
)

# %% [markdown]
# 上方报告验证期夏普比率的区间及其 `ci_status` 分类。PSR p 值检验原假设 H0：夏普比率 ≤ 0。上述 DSR 三个变体（raw / MP / ER）给出相应的选择校正，范围为模型族统计组中的 k_variants，维护者推荐默认采用 ER。PBO 是对逐折夏普矩阵进行组合对称交叉验证（CSCV）得到的回测过拟合概率；第 6 节从验证到留出的对照提供另一项样本外检查。
#
# 累积收益图对照验证期策略轨迹与等权股票池。纵轴把资金中性的多空结构所得月收益逐月复合，因此十年后的终值只是算术推演：假设每月利润都能按相同杠杆再投入，既无容量限制，也无借券约束。主要年化收益的置信区间沿用相同假设。第 5 节会用实施摩擦对照这项毛收益表现。

# %% [markdown]
# <a id="second-benchmark-fama-french-market"></a>
#
# ### 第二个基准：Fama–French 市场组合
#
# 等权股票池是策略内部基准，即在相同股票中不择时配置。Fama–French 市场序列（Mkt-RF + RF）是学术研究常用的外部基准，每项横截面异象实际上都会与它作比较。该序列直接匹配策略月频。相对于市场的贝塔系数量化多空结构是否真正达成其名义上追求的市场中性。

# %%
ff_m = load_ff_market_returns(
    start=aligned["ts"].min(),
    end=aligned["ts"].max(),
    frequency="monthly",
)
ff_aligned = align_external_benchmark_monthly(
    aligned.select("ts", "strategy"),
    ff_m,
    timestamp_col="ts",
)
ff_diag = compute_benchmark_diagnostics(
    ff_aligned["strategy"].to_numpy(),
    ff_aligned["benchmark_return"].to_numpy(),
    PERIODS_PER_YEAR,
)
ew_diag = compute_benchmark_diagnostics(
    aligned["strategy"].to_numpy(),
    aligned["benchmark"].to_numpy(),
    PERIODS_PER_YEAR,
)

# %% tags=["results"]
benchmark_table = pl.DataFrame(
    [
        {
            "benchmark": "EW universe (validation)",
            "n_periods": ew_diag["n"],
            "info_ratio": _fmt(ew_diag["info_ratio"], ".3f"),
            "beta": _fmt(ew_diag["beta"], ".3f"),
            "correlation": _fmt(ew_diag["correlation"], ".3f"),
            "tracking_error": _fmt(ew_diag["tracking_error"], ".3f"),
        },
        {
            "benchmark": "FF-market (Mkt-RF + RF, monthly)",
            "n_periods": ff_diag["n"],
            "info_ratio": _fmt(ff_diag["info_ratio"], ".3f"),
            "beta": _fmt(ff_diag["beta"], ".3f"),
            "correlation": _fmt(ff_diag["correlation"], ".3f"),
            "tracking_error": _fmt(ff_diag["tracking_error"], ".3f"),
        },
    ]
)
# 显示文字：策略相对各基准的诊断：
print("Strategy diagnostics vs benchmarks:")
print(benchmark_table)

# %% [markdown]
# <a id="sub-period-decomposition-5-year-buckets"></a>
#
# ### 分时段拆解（每 5 年一组）
#
# 整体验证夏普跨全期平均，会掩盖收益是持续出现还是集中于某一阶段。下方将验证期分为两个各约五年的窗口，并把留出期放在旁边。按冻结训练来源链中完整策略规格的唯一匹配项确定留出结果，与第 6 节配对比较采用同一规则。

# %% tags=["results"]
ho_panel = (
    pl.read_parquet(CASE_DIR / "run_log" / "backtest" / HO_HASH / "daily_returns.parquet")
    .sort("timestamp")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select("ts", pl.col("daily_return").alias("strategy"))
)
bench_ho = (
    load_benchmark_returns(CASE_STUDY, RANK1_LABEL, period="holdout")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select("ts", pl.col("ew_return").alias("benchmark"))
)
ho_aligned = (
    ho_panel.join(bench_ho, on="ts", how="inner").sort("ts")
    if ho_panel.height > 0
    else pl.DataFrame()
)

val_buckets = [
    ("2006-2010 (val)", _dt.date(2006, 1, 1), _dt.date(2010, 12, 31)),
    ("2011-2015 (val)", _dt.date(2011, 1, 1), _dt.date(2015, 12, 31)),
]
val_table = compute_subperiod_diagnostics(
    aligned,
    val_buckets,
    periods_per_year=PERIODS_PER_YEAR,
)
ho_table = (
    compute_subperiod_diagnostics(
        ho_aligned,
        [("2016 (ho)", _dt.date(2016, 1, 1), _dt.date(2016, 12, 31))],
        periods_per_year=PERIODS_PER_YEAR,
    )
    if ho_aligned.height > 0
    else pl.DataFrame()
)
subperiod_table = pl.concat([val_table, ho_table]) if ho_table.height > 0 else val_table
# 显示文字：分时段拆解（验证期按 5 年分组，加留出期）：
print("Sub-period decomposition (validation 5y buckets + holdout):")
print(subperiod_table)

# %% [markdown]
# <a id="4-risk-and-drawdown-analysis"></a>
#
# ## 第 4 节　风险与回撤分析
#
# 将验证窗口的策略收益与同期等权基准配对，计算风险指标。主要指标区间与尾部风险概括整体风险状况；`backtest_fold_metrics` 若提供逐折明细，则可进一步定位已实现夏普比率来自哪些交叉验证折。

# %% tags=["results"]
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
tail_table = pl.DataFrame(
    [
        {"metric": "Volatility (ann.)", "value": f"{full['volatility']:.4f}"},
        {"metric": "VaR 95% (period)", "value": f"{full['var_95']:.4f}"},
        {"metric": "CVaR 95% (period)", "value": f"{full['cvar_95']:.4f}"},
        {"metric": "Tail ratio", "value": f"{full['tail_ratio']:.3f}"},
        {"metric": "Skewness", "value": f"{full['skewness']:.3f}"},
        {"metric": "Kurtosis", "value": f"{full['kurtosis']:.3f}"},
    ]
)
print()
# 显示文字：尾部风险特征：
print("Tail risk profile:")
print(tail_table)

# %%
fold_df = load_backtest_fold_metrics(CASE_STUDY, backtest_hash=TOP_HASH)
# 显示文字：逐折明细：`{fold_df.height}` 行。
print(f"Per-fold breakdown: {fold_df.height} rows.")
if fold_df.is_empty():
    # 显示文字：（空：逐折指标写入程序未为这条回测谱系登记逐折指标。此处以第 3 节主要指标的置信区间代替折间方差。）
    print(
        "  (Empty - fold writer did not register fold metrics for this "
        "lineage. Headline CI in §3 stands in for fold variance.)"
    )
else:
    print(fold_df.select("fold_id", "sharpe", "max_drawdown", "n_days"))

# %% [markdown]
# 最大回撤指策略实际经历的最严重峰谷跌幅。规划时应看其置信下限：它代表同样长的一次运行可能经历的深度，如果部署资金只能承受点估计、却承受不了更低的区间边界，资本就不够。年化波动率采用资金中性的杠杆假设；尾部峰度与尾部比率描述实际分布的对称程度。

# %% [markdown]
# <a id="4b-inline-diagnostic-panels"></a>
#
# ## 第 4b 节　内嵌诊断图
#
# 条件允许时，第 8 节生成独立 HTML 策略评估报告（Plotly Dash 的多标签应用显示效果最佳）。为便于在笔记本内查看，这里从验证期 `PortfolioAnalysis` 取出诊断库的核心图。需要成交记录才能绘制的面板——IC 时间序列、十分位组收益、预测与成交的一致程度——在本案例中**不可用**。向量化回测器输出 `daily_returns.parquet` 和 `weights.parquet`，但不输出 `trades.parquet`；而构造 `BacktestProfile` 的适配层需要逐笔成交数据才能生成这些机器学习诊断视图。按策略分析约定，不编造模拟成交作为替代。第 3 节（森林图）与第 6 节（留出期配对）的 IC 分析提供其他证据，下方收益分布与风险视图则补充内嵌图形。

# %% [markdown]
# **累计收益。** 验证窗口的策略权益与等权股票池比较。

# %%
fig_cum = plot_cumulative_returns(pa, benchmark_label="EW universe")
# 显示文字：所选策略的累积增长超过股票池基准
fig_cum.update_layout(title="The selected strategy compounds ahead of the universe benchmark")
fig_cum.show()

# %% [markdown]
# **年度收益。** 按自然年并列绘制策略与基准柱状图。

# %%
fig_annual = plot_annual_returns_bar(pa, benchmark_label="EW universe")
# 显示文字：策略在验证期每个可观测年份均取得盈利
fig_annual.update_layout(title="The strategy posts gains in every observed validation year")
fig_annual.show()

# %% [markdown]
# **月收益热图。** 按年份和月份排布收益。

# %%
fig_monthly = plot_monthly_returns_heatmap(pa)
# 显示文字：验证期多数月份录得正收益
fig_monthly.update_layout(title="Gains persist across most validation months")
fig_monthly.show()

# %% [markdown]
# **收益分布。** 月收益直方图叠加正态分布曲线，补充第 4 节尾部比率表。

# %%
fig_dist = plot_returns_distribution(pa)
# 显示文字：月收益呈右偏，亏损幅度受限
fig_dist.update_layout(title="Monthly returns are right-skewed with contained losses")
# 显示文字：月收益
fig_dist.update_xaxes(title_text="Monthly return")
for annotation, y_position in zip(fig_dist.layout.annotations, [0.92, 0.78], strict=False):
    annotation.update(y=y_position, yshift=0)
fig_dist.show()

# %% [markdown]
# **水下回撤图。** 绘制策略相对于此前高点的回撤曲线，与第 4 节的最大回撤数值对照。

# %%
fig_underwater = plot_drawdown_underwater(pa)
# 显示文字：低于前期高点的深度及持续时间
fig_underwater.update_layout(title="Underwater depth and time spent below the prior peak")
fig_underwater.show()

# %% [markdown]
# **滚动夏普比率。** 十二个月和 36 个月滚动夏普显示策略的风险调整收益集中在哪些时期。

# %%
fig_rolling = plot_rolling_sharpe(pa, windows=[12, 36])
for trace, label in zip(fig_rolling.data, ["12 months", "36 months"], strict=False):
    trace.name = label
# 显示文字：表现在 12 个月和 36 个月窗口内均有延续
fig_rolling.update_layout(title="Performance persists across 12- and 36-month windows")
fig_rolling.show()

# %% [markdown]
# **尾部风险面板。** 对照经验分布尾部，绘制两个常用置信水平下的风险价值（VaR）与条件风险价值（CVaR）。

# %%
fig_tail = plot_tail_risk_analysis(strat_arr)
_var_99 = float(np.quantile(strat_arr, 0.01))
for annotation, y_position in zip(
    fig_tail.layout.annotations,
    [0.96, 0.82, 0.68, 0.54],
    strict=False,
):
    annotation.update(y=y_position, yanchor="middle")
# 显示文字：月度亏损分位数与拟合的正态分布尾部对照
fig_tail.update_layout(
    title="Monthly loss quantiles against the fitted normal tail",
    height=650,
    margin={"b": 70, "l": 60, "r": 30, "t": 80},
)
fig_tail.show()

# %% [markdown]
# <a id="5-friction-budget--cost-sensitivity"></a>
#
# ## 第 5 节　交易摩擦预算与成本敏感性
#
# 月频多空股票策略的换手有限，但多空两侧均承担交易成本，使交易成本敞口加倍，空头还要付借券费。以下分两层衡量摩擦预算：
#
# 1. **登记库中的成本扫描**：cost_sensitivity 阶段在已声明成本网格的各档费率上重跑入选策略，其他条件全部固定。因此下图反映同一策略对摩擦的响应，不是不同配置的表现分布。`setup.yaml` 声明 `cost_sensitivity: 1`，所以只对一条来源链扫描，每档成本对应一个夏普比率。
# 2. **适合微盘股实际情况的扩展网格**：多空两侧都集中在市值小、流动性差的股票上，按资产类别取平均的价差会低估成交成本。因此将单边成本扩至最高 500 个基点，并叠加换手测量，以显示所选股票部署时真正相关的成本区间。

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
              AND b.prediction_hash = ?
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """,
            (TOP_PHASH,),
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


# %%
def _cost_bps(spec_str: str) -> float:
    spec = json.loads(spec_str)
    bc = spec.get("backtest_config", {})
    comm = bc.get("commission", {}) or {}
    slip = bc.get("slippage", {}) or {}
    return float((comm.get("rate", 0) + slip.get("rate", 0)) * 10000)


cost_df = cost_df.with_columns(
    pl.col("spec_json").map_elements(_cost_bps, return_dtype=pl.Float64).alias("cost_bps")
)
# 如果此处为空，说明成本阶段扫描的来源链与上面选中者不同，属于两条选择路径不一致，而不等于根本没有扫描。此时应停止，避免只绘制空坐标轴。
if cost_df.is_empty():
    raise RuntimeError(
        f"No cost_sensitivity run is registered against the selected prediction "
        f"{TOP_PHASH}. The cost notebook swept a different lineage, so its curve does "
        "not describe the strategy this section reports."
    )
cost_curve = cost_df.select("cost_bps", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi").sort(
    "cost_bps"
)
# 显示文字：所选策略的成本敏感性（验证期）：
print("Cost sensitivity of the selected strategy (validation):")
with pl.Config(tbl_rows=cost_curve.height):
    print(cost_curve)

# %%
cost_range = setup["costs"]["per_leg_cost_bps_range"]
fig, ax = plt.subplots(figsize=(9, 4))
xs = cost_curve["cost_bps"].to_numpy()
# 显示文字：自助法置信区间
ax.fill_between(
    xs,
    cost_curve["sharpe_ci95_lo"].to_numpy(),
    cost_curve["sharpe_ci95_hi"].to_numpy(),
    alpha=0.18,
    color=COLORS["slate"],
    label="bootstrap confidence interval",
)
# 显示文字：扣费后夏普比率
ax.plot(
    xs,
    cost_curve["sharpe"].to_numpy(),
    color=COLORS["blue"],
    linewidth=1.4,
    label="Sharpe, net of the charge",
)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
# 显示文字：协议声明的单边成本（`{cost_range[0]}`–`{cost_range[1]}` 个基点）
ax.axvspan(
    cost_range[0],
    cost_range[1],
    color=COLORS["amber"],
    alpha=0.10,
    label=f"protocol per-leg cost ({cost_range[0]}-{cost_range[1]} bps)",
)
# 显示文字：单边成本（基点）
ax.set_xlabel("Per-leg cost (bps)")
# 显示文字：夏普比率（验证期）
ax.set_ylabel("Sharpe (validation)")
# 显示文字：夏普比率沿整个已声明成本网格缓慢下降
# 显示文字：验证期各月；策略相同，只改变交易费率
add_message_title(
    ax,
    "Sharpe declines slowly across the whole declared cost grid",
    subtitle="Validation months; the strategy is unchanged, only what it pays to trade",
)
ax.legend(loc="best", fontsize=8, frameon=False)
# 显示文字：验证夏普比率随单边费用变化的路径。阴影表示自助法区间，虚线为零线；横轴上另用阴影标出协议声明的费率范围。
show_with_alt(
    fig,
    "Validation Sharpe against the per-leg cost charged, with a shaded bootstrap interval around "
    "the path, a dashed line at zero, and the protocol's declared cost range shaded along the "
    "horizontal axis.",
)

# %% tags=["results"]
_crossed = cost_curve.filter(pl.col("sharpe_ci95_lo") <= 0).sort("cost_bps")
if _crossed.height == cost_curve.height:
    # 显示文字：网格每一档费率下，夏普比率置信下限都不高于零。
    print("The Sharpe CI lower bound is at or below zero at every level of the grid.")
elif _crossed.is_empty():
    # 显示文字：直到网格最高的 `{cost_curve['cost_bps'].max():.0f}` 个基点，夏普比率置信下限各档均高于零，故触零点处于扫描范围之外。
    print(
        f"The Sharpe CI lower bound is above zero at every level up to "
        f"{cost_curve['cost_bps'].max():.0f} bps, the top of the grid, so the level at "
        "which it would cross lies outside the range swept."
    )
else:
    # 应以置信下限首次触零的那一档标记触零，而不是以其最后仍高于零的那一档标记。两者是相邻的网格点。若把交点下方的费率档位当成交点，就会将策略可承受的成本高估一个网格步长。
    _first = _crossed["cost_bps"][0]
    _below = cost_curve.filter(pl.col("cost_bps") < _first)["cost_bps"]
    _last_ok = f"{_below.max():.0f}" if _below.len() else "none"
    # 显示文字：单边成本为 `{_first:.0f}` 个基点时，夏普比率置信下限首次触零；最后仍高于零的一档是 `{_last_ok}` 个基点。交点介于两者之间，网格无法分辨更细的位置。
    print(
        f"The Sharpe CI lower bound first reaches zero at {_first:.0f} bps per leg; the "
        f"highest level still clear of it is {_last_ok} bps. The crossing lies between "
        "those two, and the grid does not resolve it more finely."
    )

# 显示文字：协议单边成本：`{cost_range}` 个基点。借券说明：`{setup['costs'].get('borrow_cost_note', '-')}`。时期说明：`{setup['costs'].get('era_note', '-')}`。
print(
    f"Protocol per-leg cost: {cost_range} bps. "
    f"Borrow note: {setup['costs'].get('borrow_cost_note', '-')}. "
    f"Era note: {setup['costs'].get('era_note', '-')}."
)
# 显示文字：交易成本框架的细节见第 18 章。
print("See Chapter 18 for transaction-cost framework details.")

# %% [markdown]
# 上方输出给交点划定区间：一端是扫描中置信区间首次触零的费率，另一端是最高但尚未触零的费率。真正交点在两者之间，仅有十一档的网格无法确定具体值。若没有一档触零，就明确报告这一较弱结论，仅说明交点在已测范围之外。
#
# 曲线下降缓慢源于换手。每月调仓且持股数量固定，每期仅更换组合的一部分，只有实际交易的份额支付费用，所以损耗随往返成本乘以换手率而变化，不能只看买卖价差。
#
# 曲线回答按资产类别平均价差收取的交易费用是否会耗尽策略优势，却不能证明该策略确实能按这种价差成交。下一小节将说明，所选股票并不符合这种平均假设。

# %% [markdown]
# <a id="illiquidity-profile-of-selected-stocks"></a>
#
# ### 入选股票的非流动性特征
#
# 组合的实际配置权重说明每月真正持有哪些股票。把它们与准备好的特征面板连接，可以描述实际组合的流动性，无需按已实现收益排序。连接键是策略实际采取的头寸，不是后来该头寸赚了多少钱。

# %%
_attr_returns_path = strat_returns_path
_strategy_rets = pd.Series(
    pl.read_parquet(_attr_returns_path).sort("timestamp")["daily_return"].to_numpy(),
    index=pd.to_datetime(
        pl.read_parquet(_attr_returns_path).sort("timestamp")["timestamp"].to_list()
    ),
    name="strategy",
)
_start = str(_strategy_rets.index.min().date())
_end = str(_strategy_rets.index.max().date())

_liq_features = ["LME", "Spread", "LTurnover", "IdioVol"]
_weights_path = CASE_DIR / "run_log" / "backtest" / TOP_HASH / "weights.parquet"
_weights = pl.read_parquet(_weights_path).select(
    pl.col("timestamp").cast(pl.Date),
    pl.col("symbol").cast(pl.String),
    "weight",
)
_features = (
    pl.scan_parquet(CASE_DIR / "features" / "financial.parquet")
    .select(
        pl.col("timestamp").cast(pl.Date),
        pl.col("symbol").cast(pl.String),
        *_liq_features,
    )
    .filter(pl.col("timestamp").is_in(_weights["timestamp"].unique().implode()))
    .collect()
)
_selected = _weights.join(_features, on=["timestamp", "symbol"], how="inner", validate="m:1")
if _selected.height != _weights.height:
    raise RuntimeError("Every realized portfolio weight must match one prepared feature row.")

# %% tags=["results"]
_selected_long = _selected.with_columns(
    pl.when(pl.col("weight") > 0).then(pl.lit("Long")).otherwise(pl.lit("Short")).alias("segment")
).unpivot(index="segment", on=_liq_features, variable_name="feature", value_name="value")
_universe_long = _features.unpivot(
    on=_liq_features, variable_name="feature", value_name="value"
).with_columns(pl.lit("Universe").alias("segment"))
_liq_df = (
    pl.concat([_selected_long, _universe_long], how="diagonal")
    .group_by("segment", "feature")
    .agg(pl.col("value").mean().alias("mean"))
    .sort("feature", "segment")
)
# 显示文字：实际权重对应的流动性特征（经排名归一化）：
print("Actual-weight liquidity profile (rank-normalized features):")
_liq_df

# %%
_liq_wide = _liq_df.pivot(on="segment", index="feature", values="mean")
_x = np.arange(len(_liq_features))
fig_liq, ax_liq = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
for _offset, (_segment, _color) in enumerate(
    [("Long", COLORS["blue"]), ("Short", COLORS["copper"]), ("Universe", COLORS["neutral"])]
):
    _values = [
        _liq_wide.filter(pl.col("feature") == feature)[_segment][0] for feature in _liq_features
    ]
    ax_liq.bar(_x + (_offset - 1) * 0.24, _values, 0.24, label=_segment, color=_color)
ax_liq.axhline(0, color=COLORS["slate"], linewidth=0.8)
ax_liq.set_xticks(_x, _liq_features)
# 显示文字：经过排名归一化的特征均值
ax_liq.set_ylabel("Mean rank-normalized feature")
# 显示文字：策略持有的股票规模较小，也较难交易
add_message_title(ax_liq, "The strategy holds smaller and harder-to-trade names")
ax_liq.legend(frameon=False, ncol=3)
# 显示文字：图中给出排名归一化后规模、价差、换手和特质波动率特征的均值。多头、空头和整个股票池分别就每项特征绘制一根柱。
show_with_alt(
    fig_liq,
    "Mean rank-normalized size, spread, turnover and idiosyncratic-volatility features, drawn as "
    "one bar per feature for the long leg, the short leg and the universe.",
)

# %% [markdown]
# LME 为负表示公司较小；Spread、LTurnover 和 IdioVol 为正表示执行交易较困难。图中衡量的是实际持仓的这些属性。没有根据未来收益反推持仓，也没有把归一化特征换算成基点。

# %% [markdown]
# <a id="extended-cost-grid-micro-cap-realistic"></a>
#
# ### 扩展交易成本网格（适合微盘股的水平）
#
# 登记库的 cost_sensitivity 阶段每条腿最多收取 50 个基点，因此我们把网格延伸到更贴近微盘股实际的价差水平，以显式计算的换手率与交易成本乘积调整策略的月度毛收益。这是把 Avramov、Cheng 和 Metzker（2020）的批评应用到本案例：以全股票池平均价差衡量的机器学习盈利，计入实际入选股票的交易限制后可能大幅缩水。

# %%
_turnover_pcts = [0.10, 0.25, 0.50, 0.75, 1.00]
_cost_bps_extended = [0, 10, 50, 100, 200, 300, 500]
_grid_ext = []

for turnover in _turnover_pcts:
    for cost_bps in _cost_bps_extended:
        cost_per_period = turnover * 2 * (cost_bps / 10_000)
        adj_rets = _strategy_rets - cost_per_period
        sharpe_adj = (
            float(adj_rets.mean() / adj_rets.std() * np.sqrt(PERIODS_PER_YEAR))
            if adj_rets.std() > 0
            else 0.0
        )
        _grid_ext.append(
            {
                "turnover_pct": turnover,
                "cost_bps": cost_bps,
                "sharpe": sharpe_adj,
                "annual_drag": cost_per_period * PERIODS_PER_YEAR,
            }
        )

_ext_df = pd.DataFrame(_grid_ext)
_ext_heat = _ext_df.pivot(index="turnover_pct", columns="cost_bps", values="sharpe")

# %%
_cost_cmap = LinearSegmentedColormap.from_list("ml4t_cost", ml4t_diverging())

fig_ext, ax_ext = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
im = ax_ext.imshow(
    _ext_heat.values,
    cmap=_cost_cmap,
    aspect="auto",
    vmin=min(0, _ext_heat.values.min()),
    vmax=_ext_heat.values.max(),
)
ax_ext.set_xticks(range(len(_cost_bps_extended)))
ax_ext.set_xticklabels([f"{c}" for c in _cost_bps_extended])
ax_ext.set_yticks(range(len(_turnover_pcts)))
ax_ext.set_yticklabels([f"{t:.0%}" for t in _turnover_pcts])
# 显示文字：单边成本（基点）
ax_ext.set_xlabel("One-way cost (bps)")
# 显示文字：月换手率
ax_ext.set_ylabel("Monthly turnover")
# 显示文字：微盘股成本比按股票池平均水平构建的网格更早成为约束
add_message_title(ax_ext, "Micro-cap costs bind before the universe-mean grid does")
for i in range(len(_turnover_pcts)):
    for j in range(len(_cost_bps_extended)):
        val = _ext_heat.values[i, j]
        color = "white" if val < 0.5 else "black"
        ax_ext.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9, color=color)
# 显示文字：夏普比率（验证期，扣除交易摩擦后）
fig_ext.colorbar(im, ax=ax_ext, label="Sharpe (validation, post-friction)", shrink=0.8)
# 显示文字：热力图以月换手率和单边成本（基点）为两个维度，显示验证期夏普比率。每个格子标注具体数值，并采用发散色阶。
show_with_alt(
    fig_ext,
    "Heatmap of validation Sharpe over monthly turnover against one-way cost in basis points, "
    "each cell annotated with its value and shaded on a diverging scale.",
)

# %% tags=["results"]
# 显示文字：扩展的换手率 × 成本敏感性分析（夏普比率）：
print("Extended turnover × cost sensitivity (Sharpe ratios):")
pl.from_pandas(_ext_heat.reset_index())

# %%
for turnover in _turnover_pcts:
    row = _ext_df[_ext_df["turnover_pct"] == turnover].sort_values("cost_bps")
    positive = row[row["sharpe"] > 0]
    if positive.empty:
        # 显示文字：换手率 `{turnover:.0%}`：在所有成本水平下均为负
        print(f"  Turnover {turnover:.0%}: negative at all cost levels")
    elif len(positive) < len(row):
        max_cost = int(positive.iloc[-1]["cost_bps"])
        # 显示文字：换手率 `{turnover:.0%}`：单边成本不超过 `{max_cost}` 个基点时为正
        print(f"  Turnover {turnover:.0%}: positive up to {max_cost} bps one-way")
    else:
        # 显示文字：换手率 `{turnover:.0%}`：在所有测试水平下均为正（最高测试值为 `{_cost_bps_extended[-1]}` 个基点）
        print(
            f"  Turnover {turnover:.0%}: positive at all levels "
            f"(max tested: {_cost_bps_extended[-1]} bps)"
        )

# %% [markdown]
# 上述网格列出一系列情景，不能视为成本估计：这里没有测量该组合实际会付出多少成本。每一格回答的是，在读者设定的换手率和单边成本下，夏普比率会是多少。它用来找出结果在哪些条件下不再成立，从而描述策略的性质，而非预测一个数值。
#
# 第 9 节的两项门槛检验均不读取该网格，因此网格不会改变检验结果。它提示了容量限制：部署时可以只纳入流动性超过门槛的股票，但这也会缩小想要捕捉的多空收益差；也可以把毛收益视为这组特征所能提取收益的上限。第 18 章将介绍如何利用交易成本框架把这张网格转化为决策。

# %% [markdown]
# <a id="6-holdout-closure-with-paired-bootstrap"></a>
#
# ## §6 用配对自助法完成留出期检验
#
# 留出期只有一个日历年的月度观测。观测数太少，无论效应有多大，配对自助法区间都会很宽。因此置信区间覆盖零，只说明该窗口无法分辨差异，不能说明差异不存在。本节的安排就是为了防止将它反过来解读。
#
# 两项配对检验为案例收尾。第一项在入选运行的训练谱系内，找到唯一与其完整策略规格一致的留出期回测，和同一运行的验证期记录比较：夏普比率能否延续？第二项把该留出期回测与同期等权基准比较：选股是否胜过持有整个股票池？
#
# 两组数值都来自 `backtest_paired_metrics`，该函数对两条序列联合进行自助抽样。它们都不是简单地用验证期夏普比率减去留出期夏普比率：直接相减得不到区间，两个窗口的抽样误差也不会随之相减。

# %%
# 显示文字：入选的验证期回测：`{TOP_HASH}`
print(f"Selected validation backtest: {TOP_HASH}")
# 显示文字：匹配的留出期回测哈希：`{HO_HASH}`
print(f"Holdout mate hash:       {HO_HASH}")
# 显示文字：入选策略：`{RANK1_FAMILY}`/`{RANK1_CONFIG}`/`{RANK1_LABEL}`，`{RANK1_ALLOCATOR}`
print(f"Selected strategy: {RANK1_FAMILY}/{RANK1_CONFIG}/{RANK1_LABEL}, {RANK1_ALLOCATOR}")

ho_full = load_backtest_metrics(CASE_STUDY, backtest_hash=HO_HASH).row(0, named=True)
val_full = full

# %%
val_ho_pair = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="val_rank1_self",
)
if val_ho_pair.is_empty():
    raise RuntimeError("Missing required val_rank1_self paired metric.")
if val_ho_pair.height != 1 or val_ho_pair["benchmark_hash"].item() != TOP_HASH:
    raise RuntimeError("Validation-to-holdout pair does not identify the frozen run exactly.")
vh = val_ho_pair.row(0, named=True)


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
        "diff (h-v)": _fmt(diff, ".4f") if diff is not None else "-",
        "diff CI95": f"[{_fmt(lo, '.4f')}, {_fmt(hi, '.4f')}]" if lo is not None else "-",
        "p-value": _fmt(p, ".4f") if p is not None else "-",
    }


# %%
val_ho_rows = [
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
]

# %% tags=["results"]
val_ho_rows.extend(
    [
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
val_ho_table = pl.DataFrame(val_ho_rows)
# 显示文字：从验证期到留出期，对入选运行自身的两个窗口进行配对自助检验：
print("Validation to holdout, paired bootstrap, the selected run against itself:")
print(val_ho_table)
print(f"prob_challenger_wins: {vh['prob_challenger_wins']:.3f}")
# 显示文字：置信区间状态（夏普比率之差）：`{ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}`
print(f"CI status (Sharpe diff): {ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}")
print()
# 显示文字：注：验证期有 `{int(val_full['n_periods'])}` 个月度观测，留出期有 `{int(ho_full['n_periods'])}` 个。填充程序以 `_min_paired_n(ppy=12)` 规定至少需要 6 个观测，因而允许这组配对；置信区间的宽度反映了截短至 12 期的抽样。
print(
    f"Note: validation has {int(val_full['n_periods'])} monthly observations; "
    f"holdout has {int(ho_full['n_periods'])}. The "
    "populator's `_min_paired_n(ppy=12)` floor of 6 admits this pair; CI "
    "width reflects the 12-period truncated draw."
)

# %% tags=["results"]
ho_vs_ew = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="equal_weight_holdout_side_artifact",
)
if ho_vs_ew.is_empty():
    raise RuntimeError("Missing required equal_weight_holdout_side_artifact pair.")
he = ho_vs_ew.row(0, named=True)

ew_ho = load_benchmark_metrics(CASE_STUDY, RANK1_LABEL, period="holdout")
# 显示文字：留出期策略与留出期等权股票池的比较：
print("Holdout strategy vs holdout EW universe:")
# 显示文字：策略夏普比率：`{ho_full['sharpe']:.3f}`
print(f"  strategy Sharpe:    {ho_full['sharpe']:.3f}")
# 显示文字：等权组合夏普比率：`{ew_ho['sharpe']:.3f}`
print(f"  EW Sharpe:          {ew_ho['sharpe']:.3f}")
# 显示文字：夏普比率之差：`{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}`
print(
    "  diff Sharpe: "
    f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}"
)
print(f"  p_value:                {he['p_value']:.4f}")
print(f"  prob_challenger_wins:   {he['prob_challenger_wins']:.3f}")
# 显示文字：info_ratio（策略与等权组合之比对）：`{_fmt_ci(he['info_ratio'], he['info_ratio_ci95_lo'], he['info_ratio_ci95_hi'])}`
print(
    f"  info_ratio (strategy vs EW): "
    f"{_fmt_ci(he['info_ratio'], he['info_ratio_ci95_lo'], he['info_ratio_ci95_hi'])}"
)
# 显示文字：置信区间状态：`{ci_status(he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}`
print(f"  CI status: {ci_status(he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}")

# %% [markdown]
# **如何解读衰减。** 按定义检验的顺序阅读上面两张表。第一行比较同一策略在分界点两侧的表现：点估计接近零，表示夏普比率大致延续；区间说明一年的数据能否分辨这一点。第二项比较策略与留出期的等权股票池。
#
# 在这么短的窗口内，区间若覆盖零，能说的是留出期未能分辨比较双方的差异。它既不能证明策略发生衰减，也不能证明策略效果延续。状态列标明每行属于哪种区间情形，两种情形本身都不能据以断言策略是否具有优势。

# %% [markdown]
# <a id="7-benchmark-aware-diagnostics"></a>
#
# ## §7 以基准为参照的诊断
#
# 第一层通过 `PortfolioAnalysis`，以等权股票池为基准，报告通用的 alpha、beta 和信息比率（IR）概况。由于本案例属于股票类案例，第二层采用股票因子归因（FF5+MOM）。此外，还引入随机投资组合作为安慰剂基准，以区分信号带来的因子暴露与股票池本身带来的暴露。

# %% tags=["results"]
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
# 显示文字：第一层：入选运行与验证期等权股票池的比较：
print("Layer 1: the selected run against the validation equal-weight universe:")
print(attr_df)

# %% [markdown]
# <a id="layer-2---ff5mom-factor-attribution"></a>
#
# ### 第二层：FF5+MOM 因子归因
#
# 特征集里的许多公司特征本身就是 FF5+MOM 因子的代理或组成部分：账面市值比、营业盈利能力、资产增长和动量同时出现在两边。因此，用它们拟合的模型可能只是在复制某个因子组合。回归用来衡量这些共同因子能解释多少策略收益，以及解释后是否还存在残差。

# %%
_factors = load_factor_data(start=_start, end=_end)
_reg = run_factor_regression(
    _strategy_rets, _factors, model="ff5_mom", hac_lags=4, dollar_neutral=True
)

# 显示文字：FF5+MOM 回归（HAC，滞后 4 期）：观测数：`{_reg['n_obs']}`；策略夏普比率：`{_reg['strategy_sharpe']:+.2f}`；残差夏普比率：`{_reg['residual_sharpe']:+.2f}`；R²：`{_reg['r_squared']:.3f}`；年化 alpha：`{_reg['alpha_annualized']:+.1%}`（t=`{_reg['alpha_t_stat']:.2f}`，p=`{_reg['alpha_p_value']:.3f}`）
print(f"""
FF5+MOM regression (HAC, lags=4):
Observations:     {_reg["n_obs"]}
Strategy Sharpe:  {_reg["strategy_sharpe"]:+.2f}
Residual Sharpe:  {_reg["residual_sharpe"]:+.2f}
R²:               {_reg["r_squared"]:.3f}
Alpha (ann.):     {_reg["alpha_annualized"]:+.1%} (t={_reg["alpha_t_stat"]:.2f}, p={_reg["alpha_p_value"]:.3f})
""")

# 显示文字：各因子的 beta：
print("Factor betas:")
for factor, beta in _reg["betas"].items():
    t = _reg["t_stats"][factor]
    sig = "*" if _reg["p_values"][factor] < 0.05 else ""
    print(f"  {factor:8s}: {beta:+.4f}  (t={t:+.2f}){sig}")

# %%
_rolling = compute_rolling_exposures(
    _strategy_rets, _factors, model="ff5_mom", window=36, dollar_neutral=True
)
fig_roll = plot_rolling_exposures(
    _rolling, title="Common-factor exposures vary across 36-month windows"
)
for _ax in fig_roll.axes:
    _ax.xaxis.set_major_locator(mdates.YearLocator(2))
    _ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _ax.tick_params(axis="x", rotation=35)
# 显示文字：每个共同因子和年化 alpha 各占一个面板，绘出其 36 个月滚动估计值随时间的变化，以零值虚线为参照。
show_with_alt(
    fig_roll,
    "One panel per common factor plus annualized alpha, each tracing its 36-month rolling "
    "estimate over time against a dashed line at zero.",
)

# %%
fig_attr = plot_attribution_waterfall(_reg, title="Most validation performance remains residual")
fig_attr.axes[0].set_ylim(top=3.1)
fig_attr.axes[0].legend(loc="upper left", frameon=False)
# 显示文字：每个共同因子和残差项各对应一根柱，柱高表示该项对夏普比率的贡献；虚线标明策略的总体夏普比率。
show_with_alt(
    fig_attr,
    "One bar per common factor plus a residual bar, each sized by that term's contribution to "
    "Sharpe, with a dashed line at the strategy's total Sharpe.",
)

# %% tags=["results"]
_boot = compute_bootstrap_ci(
    _strategy_rets,
    _factors,
    model="ff5_mom",
    n_boot=1000,
    block_size=4,
    dollar_neutral=True,
    seed=SEED,
)

if _boot.get("n_boot", 0) > 0:
    # 显示文字：自助法置信区间（n=`{_boot['n_boot']}`，区组长度为 4 个月）：
    print(f"Bootstrap CIs (n={_boot['n_boot']}, block=4 months):")
    # 显示文字：年化 alpha：[`{_boot['alpha_ann_lo']:+.1%}`，`{_boot['alpha_ann_hi']:+.1%}`]
    print(f"  Alpha (ann.): [{_boot['alpha_ann_lo']:+.1%}, {_boot['alpha_ann_hi']:+.1%}]")
    for factor in _reg["factor_columns"]:
        key_lo = f"{factor}_lo"
        key_hi = f"{factor}_hi"
        if key_lo in _boot:
            print(f"  {factor:8s}: [{_boot[key_lo]:+.4f}, {_boot[key_hi]:+.4f}]")

# %% [markdown]
# <a id="placebo-benchmark-random-dollar-neutral-portfolios"></a>
#
# ### 安慰剂基准：随机的金额中性投资组合
#
# 为区分由信号与由股票池带来的因子暴露，下面的单元格从相同的股票池抽取随机金额中性组合，并把策略的因子载荷与这些组合的载荷分布对比。
#
# 每个随机组合每条腿的股票数与入选策略一致，直接从策略规格中读取。构造规模不同的随机组合，本来就会产生不同的因子暴露。因此，一旦入选组合的集中度改变，沿用固定股票数便是在拿策略与并非其实际对手的组合进行比较。

# %%
_prices_path = CASE_DIR / "labels" / "prices.parquet"
if _prices_path.exists():
    _returns = (
        pl.scan_parquet(_prices_path)
        .select(
            pl.col("timestamp").cast(pl.Date),
            pl.col("symbol").cast(pl.String),
            "ret",
        )
        .filter(
            pl.col("timestamp").is_between(_strategy_rets.index.min(), _strategy_rets.index.max())
        )
        .collect()
    )
    _fc_wide = _returns.pivot(on="symbol", index="timestamp", values="ret").to_pandas()
    _fc_wide = _fc_wide.set_index("timestamp")
    _fc_wide.index = pd.to_datetime(_fc_wide.index)

    _placebo = run_placebo_benchmark(
        _fc_wide,
        _factors,
        n_sims=500,
        top_k=RANK1_TOP_K,
        model="ff5_mom",
        seed=SEED,
        periods_per_year=PERIODS_PER_YEAR,
    )

# %%
if _prices_path.exists():
    if _placebo["n_sims"] > 0:
        # 显示文字：安慰剂基准（`{_placebo['n_sims']}` 个随机金额中性组合，每条腿 `{RANK1_TOP_K}` 只股票）：
        print(
            f"Placebo benchmark ({_placebo['n_sims']} random dollar-neutral "
            f"portfolios of {RANK1_TOP_K} names per leg):"
        )
        # 显示文字：随机组合 Mkt-RF：`{_placebo['Mkt-RF_mean']:+.3f}` [`{_placebo['Mkt-RF_p5']:+.3f}`，`{_placebo['Mkt-RF_p95']:+.3f}`]
        print(
            f"  Random Mkt-RF: {_placebo['Mkt-RF_mean']:+.3f} "
            f"[{_placebo['Mkt-RF_p5']:+.3f}, {_placebo['Mkt-RF_p95']:+.3f}]"
        )
        # 显示文字：随机组合 SMB：`{_placebo['SMB_mean']:+.3f}` [`{_placebo['SMB_p5']:+.3f}`，`{_placebo['SMB_p95']:+.3f}`]
        print(
            f"  Random SMB:    {_placebo['SMB_mean']:+.3f} "
            f"[{_placebo['SMB_p5']:+.3f}, {_placebo['SMB_p95']:+.3f}]"
        )
        # 显示文字：随机组合 HML：`{_placebo['HML_mean']:+.3f}` [`{_placebo['HML_p5']:+.3f}`，`{_placebo['HML_p95']:+.3f}`]
        print(
            f"  Random HML:    {_placebo['HML_mean']:+.3f} "
            f"[{_placebo['HML_p5']:+.3f}, {_placebo['HML_p95']:+.3f}]"
        )
        # 显示文字：随机组合年化 alpha：`{_placebo['alpha_ann_mean']:+.1%}` ± `{_placebo['alpha_ann_std']:.1%}`
        print(
            f"  Random alpha (ann): {_placebo['alpha_ann_mean']:+.1%} "
            f"± {_placebo['alpha_ann_std']:.1%}"
        )
        print(f"  Random R²:     {_placebo['r_squared_mean']:.3f}")
        print()

        for factor in ["Mkt-RF", "SMB", "HML"]:
            strat_beta = _reg["betas"].get(factor, 0)
            p5 = _placebo[f"{factor}_p5"]
            p95 = _placebo[f"{factor}_p95"]
            inside = "within" if p5 <= strat_beta <= p95 else "OUTSIDE"
            # 显示文字：策略 `{factor}`：`{strat_beta:+.3f}`，相对于随机组合 90% 置信区间 [`{p5:+.3f}`，`{p95:+.3f}`] 的位置：`{inside}`
            print(
                f"  Strategy {factor}: {strat_beta:+.3f} - {inside} random 90% CI "
                f"[{p5:+.3f}, {p95:+.3f}]"
            )
else:
    _placebo = {"n_sims": 0}
    # 显示文字：找不到价格 Parquet 文件，已跳过安慰剂基准。
    print("Prices parquet not found - placebo benchmark skipped.")

# %% [markdown]
# **解读第一层和第二层。** 回归 R² 表示共同因子能够解释月度收益波动的比例。如果模型确实获得了共同因子以外的收益，这些收益应当体现在剩余的残差中。
#
# 因子载荷显著，本身无法证明选股有效，这正是进行安慰剂比较的原因。从相同股票池抽取的五百个随机金额中性组合也会带有该股票池的因子倾向。因此，策略 beta 如果落**在**它们的区间**以内**，反映的是股票池的特征；只有落在区间**以外**的 beta 才可以归因于选股。在把每个系数当作研究发现之前，先与其安慰剂区间比较。

# %% [markdown]
# <a id="8-strategy-tear-sheet"></a>
#
# ## §8 策略绩效报告
#
# 诊断库直接利用磁盘上的产物为入选谱系生成绩效报告。本案例采用向量化回测器，产生 `daily_returns.parquet`、`weights.parquet` 和 `spec.json`，但**没有** `trades.parquet`：源数据集（美国公司特征）直接提供组合收益，没有底层成交记录流。为独立的 HTML 绩效报告构造 `BacktestProfile` 的衔接层需要逐笔成交数据，因此这里有意不提供该报告。遵循策略分析的约定，我们不合成交易记录。
#
# 绩效报告本应列出的内容分布在以下各节：
#
# - **收益和权益：** 第 3 节的森林图、第 3 节的权益曲线叠图及第 3 节的分期分解。
# - **风险面板：** 第 4 节的回撤分析，第 4b 节的内嵌收益分布、回撤水下图、滚动夏普比率和尾部风险。
# - **留出期检验：** 第 6 节的配对自助法置信区间。
# - **因子归因：** 第 7 节的 FF5+MOM 回归和滚动暴露。
# - **机器学习与 IC 诊断：** 第 3 节的森林图用 HAC 置信区间概括预测端 IC；绩效报告通常还会展示按交易条件比较预测与结果的视图，这里也因缺少逐笔成交记录而无法提供。
#
# 这里说明的是这项案例的数据形式，而非一项研究结果。只提供组合收益的数据集，在简化处理流程的同时，能制作的绩效报告也会少一些细节。上面的各项诊断分模块提供了相同的证据。

# %%
backtest_dir = CASE_DIR / "run_log" / "backtest" / TOP_HASH
ho_dir = CASE_DIR / "run_log" / "backtest" / HO_HASH
trades_present = (backtest_dir / "trades.parquet").exists()
ho_trades_present = (ho_dir / "trades.parquet").exists()
# 显示文字：验证期 backtest_dir：`{display_path(backtest_dir)}`
print(f"Validation backtest_dir: {display_path(backtest_dir)}")
print(f"  trades.parquet present:   {trades_present}")
print(f"  daily_returns.parquet:    {(backtest_dir / 'daily_returns.parquet').exists()}")
print(f"  weights.parquet:          {(backtest_dir / 'weights.parquet').exists()}")
print()
print(f"Holdout backtest_dir:    {display_path(ho_dir)}")
print(f"  trades.parquet present:   {ho_trades_present}")
print()

if trades_present:
    bench_series = bench_val.rename({"benchmark": "ew_return"})["ew_return"].to_numpy()
    meta = BacktestReportMetadata(
        title="US Firm Characteristics - Rank-1 Lineage",
        strategy_name=f"{RANK1_FAMILY}/{RANK1_CONFIG} - {RANK1_LABEL}",
        universe=("~2,500 US firms (filters: min_price=$5, min_ADV=$1M, ex-financials/REITs/ADRs)"),
        benchmark_name="EW universe (validation)",
        evaluation_window=f"{aligned['ts'].min()} to {aligned['ts'].max()}",
        calendar=setup["evaluation"].get("calendar") or "NYSE",
    )
    tear_path = OUTPUT_DIR / f"{CASE_STUDY}_tearsheet.html"
    html = generate_tearsheet_from_run_artifacts(
        backtest_dir,
        template="risk_manager",
        benchmark=bench_series,
        benchmark_name="EW universe (validation)",
        calendar=setup["evaluation"].get("calendar") or "NYSE",
        report_metadata=meta,
        output_path=str(tear_path),
    )
    # 显示文字：绩效报告写入：`{display_path(tear_path)}`
    print(f"Tear sheet written to: {display_path(tear_path)}")
    # 显示文字：HTML 大小：`{len(html):,}` 字节
    print(f"HTML size: {len(html):,} bytes")
    tear_status = "rendered"
else:
    tear_status = "skipped_no_trades"

# %% [markdown]
# <a id="9-pre-ch20-judgment--handoff"></a>
#
# ## §9 进入第 20 章之前的判断与交接
#
# 本节明确列出移交第 20 章的内容。以下数值严格限于 us_firm_characteristics；跨案例比较由第 20 章处理。

# %% [markdown]
# 所有描述策略的行均直接读取入选运行的回测规格。这样，无论选择后来是否改变，表格始终描述实际入选的运行。

# %% tags=["results"]
_costs = _spec["backtest_config"]
_cost_bps = (_costs["commission"]["rate"] + _costs["slippage"]["rate"]) * 10_000
_execution = _costs["execution"]
op_profile = pl.DataFrame(
    [
        {
            "property": "Selected strategy",
            "value": f"{RANK1_FAMILY}/{RANK1_CONFIG}/{RANK1_LABEL}",
        },
        {
            "property": "Signal",
            "value": f"{_spec['strategy']['signal']['method']}, {RANK1_TOP_K} names per leg",
        },
        {"property": "Allocation", "value": RANK1_ALLOCATOR},
        {"property": "Trading cadence", "value": setup["decision"]["cadence"]},
        {
            "property": "Execution",
            "value": f"{_execution['execution_mode']} at {_execution['execution_price']}",
        },
        {"property": "Registered cost", "value": f"{_cost_bps:.1f} bps per leg"},
        {"property": "Validation Sharpe", "value": f"{val_full['sharpe']:.3f}"},
        {"property": "Holdout Sharpe", "value": f"{ho_full['sharpe']:.3f}"},
        {"property": "Validation max drawdown", "value": f"{val_full['max_drawdown']:.1%}"},
    ]
)
# 显示文字：运行概况（us_firm_characteristics，验证窗口）：
print("Operating profile (us_firm_characteristics, validation window):")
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

# %% tags=["results"]
gate1_status = gate1_validation_sharpe_geq_zero(val_full["sharpe_ci95_lo"])
_gate1_phrase = {
    "pass": "≥ 0 (passes)",
    "fail": "< 0 (fails)",
    "no_data": "CI unavailable",
}[gate1_status]
gate1_evidence = (
    f"Sharpe CI lower bound = {_fmt(val_full['sharpe_ci95_lo'], '.3f')} ({_gate1_phrase})"
)
gate2_ci_status = ci_status(he["sharpe_diff_ci95_lo"], he["sharpe_diff_ci95_hi"])
gate2_status = gate2_holdout_diff_not_excludes_zero_negatively(gate2_ci_status, he["sharpe_diff"])
gate2_evidence = (
    f"Holdout strategy vs EW diff-Sharpe = "
    f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])} "
    f"({gate2_ci_status})"
)

# 显示文字：策略终止条件检验：
print("Kill-condition gates:")
# 显示文字：[`{fmt_gate(gate1_status)}`] 验证期夏普比率的置信区间下界 ≥ 0：
print(f"  [{fmt_gate(gate1_status)}] Validation Sharpe CI lower bound ≥ 0:")
print(f"      {gate1_evidence}")
# 显示文字：[`{fmt_gate(gate2_status)}`] 留出期策略的置信区间未完全落在零以下：
print(f"  [{fmt_gate(gate2_status)}] Holdout strategy CI does not exclude zero negatively:")
print(f"      {gate2_evidence}")

# %% [markdown]
# **本分析无法说明什么。** 验证窗口使用每季更新的公司特征及月度收益，留出期只有一个日历年。它很短，第 6 节的配对区间横跨一个数量级，这是窗口自身的局限。所有数值均对应设置中指定的主标签 `fwd_ret_1m`，该标签也是等权基准；两个已声明的变体虽已拟合，但从未回测，因此这里无法推论其效果。第 5 节贴合微盘股实际的成本网格揭示了毛收益指标没有反映的实施摩擦；若部署受容量限制，多空收益差会比验证期所示明显缩小。金额中性（多空）构造假设空头腿能以 `setup.yaml` 所列、随时代而变的费率借到股票。第 3 节通过同族候选的 DSR 变体（原始 / MP / ER）和来自 cohort_metrics 的 PBO 统计量报告了选择调整。

# %% [markdown]
# **移交第 20 章。** 本案例为第 20 章笔记本 01 的入选夏普比率和留出期衰减汇总提供“美国股票／月度／横截面公司特征”数据点；第 6 节的衰减幅度及第 6 节中留出期策略相对等权基准的结果，用于第 20 章笔记本 05 的衰减分类表；第 5 节贴合微盘股实际的成本网格，则为第 20 章笔记本 04 的成本压力下策略存续比较提供了一个容量限制实际起约束作用的实例。
