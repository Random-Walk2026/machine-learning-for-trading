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
# <a id="nasdaq-100-microstructure--strategy-analysis"></a>
#
# # 纳斯达克 100 微观结构：策略分析
#
# 本笔记本根据纳斯达克 100 微观结构案例的回测登记表，对策略作整体评估。报告每项指标时同时给出区间；比较策略时利用配对数据，而非直接相减两个汇总数；留出结果只读取一次。与其他案例的横向比较留给综合分析章节。
#
# 全文贯穿两个思路。**配对比较**：对于在相同日期评估的两项策略，逐日比较会抵消共同的市场波动，剩下的才是二者的差异。把各自的汇总统计量相减，会丢失配对关系，使区间比证据实际支持的宽得多。**分块自助法**：构建区间时重新抽取连续多日的数据块，而不独立抽取单日，因为相邻日收益彼此相关，按日独立重采样会低估不确定性。
#
# **学习目标**
#
# - 从登记表直接读取回测指标及其区间，避免手抄点估计。
# - 沿着一条被选中的运行链追踪各阶段，将每一步变化归因于该阶段改变的字段。
# - 分别在验证与留出窗口的相同日期，将策略与等权基准作比较。
# - 将判定条件表述成确实可能不通过的规则，并说明通过究竟能证明什么、还有什么无法证明。
#
# **书中位置**：第 20 章 §20.1（本笔记本 §9 的交接结果将用于第 20 章的跨案例汇总）。
#
# **先修条件**：案例研究流程已运行至 `14_backtest`，并可读取锁定的登记表（`case_studies/nasdaq100_microstructure/run_log/registry.db`）。
#
# **范围**：不训练模型，也不重新回测。本笔记本读取 `14_backtest` 至 `17_costs` 登记的结果；如缺少 `cohort_metrics` 和 `backtest_paired_metrics`，则自行从已有运行推导，因此本案例不再依赖先运行第 20 章的某份笔记本。登记表已有所需数据时，按此处的范围说明不会写入。

# %%
# 中文说明
# 纳斯达克 100 微观结构：策略分析。
"""NASDAQ-100 Microstructure — Strategy Analysis."""

import json
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# ml4t.diagnostic 会加载 cudart；必须先导入 torch，使其自带运行库优先用于符号解析。这个导入只为产生该副作用，ruff 无法识别。不加 noqa，清理无用导入时它会被删掉，笔记本会在加载 cudart 时失败。
import torch  # noqa: F401
import yaml
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.integration import (
    BacktestReportMetadata,
    generate_tearsheet_from_run_artifacts,
)

from case_studies.research import read_only_study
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
)
from case_studies.utils.notebook_contracts import (
    degenerate_prediction_sql,
    derived_tables_off_canonical_universe,
    strategy_input_counts,
)
from case_studies.utils.paired_metrics import populate_paired_metrics, rung_for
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
    plot_concentration_curve,
    plot_equity_drawdown,
    plot_sharpe_waterfall,
    resolve_solvent_carrier,
    write_strategy_assessment,
)
from case_studies.utils.sweep_config import get_universe_filters_for
from case_studies.utils.uncertainty import ENTIRE_REGISTRY, NO_CARRIER
from utils.paths import get_output_dir
from utils.style import show_with_alt

# 图形均通过 `show_with_alt` 输出，不再调用 `tight_layout()`。这两处都有实测原因：`utils/style` 和 `matplotlibrc` 设置了 `figure.constrained_layout.use`，因此 `tight_layout()` 会与已启用的布局引擎冲突并报警；在非交互后端调用 `fig.show()` 也会提示画布无法显示。每幅图便有两条 UserWarning 被写入渲染单元。本案例已纳入 `done` 的六本笔记本均只采用此处的写法，没有另外两个调用。
#
# 替代文本说明结构、坐标轴与参照线，避免写死哪个序列胜出。排名来自登记表，重建后可能反转，而重建不会自动改写替代文本。若在此写死顺序，看不见图形的读者所依赖的唯一说明就可能悄然过期。

# %% tags=["parameters"]
CASE_STUDY = "nasdaq100_microstructure"
MAX_SYMBOLS = 0
# 指定本笔记本从哪里读取。空值代表正式登记表；冒烟测试则传入前面各阶段写入的工作区。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 本笔记本只读取数据，不登记任何内容，这决定了它应如何打开登记表。`open_study` 的每条调用路径最终都会执行 `Study.activate()`，改写进程在余下运行期间使用的 `ML4T_OUTPUT_DIR`，并清空以该变量为键的缓存。因此，之后每次调用 `get_case_study_dir`，返回的目录都会与此处解析出的目录不同。在正式层级且未指定工作区时，这条路径会调用 `Study.regenerate`。除非 `features`、`labels` 和 `run_log` 都是符号链接，否则它会直接拒绝执行。维护者工作树满足这一条件，全新克隆均不满足。
#
# `read_only_study` 则无需激活。它根据给定层级和工作区解析出根目录，再返回指向该目录的 `Study.at`。这样，路径辅助函数会指向该根目录，变量也得以保留。`CASE_DIR` 就是这个根目录。本笔记本对目录清单、运行链、各个总体及产物的所有查询都从这里读取数据。

# %%
study = read_only_study(
    CASE_STUDY,
    workspace=WORKSPACE or None,
    execution_tier=EXECUTION_TIER,
    entry_point="20_strategy_analysis",
)
CASE_DIR = study.root
PERIODS_PER_YEAR = 252  # 先将策略收益汇总到日频，再计算夏普比率
OUTPUT_DIR = get_output_dir(20, CASE_STUDY)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

explorer = BacktestExplorer(CASE_STUDY)
print(explorer)

# %% [markdown]
# <a id="produce-the-derived-tables-this-notebook-reads"></a>
#
# ### 生成本笔记本要读取的派生表
#
# 下文读取 `cohort_metrics` 和 `backtest_paired_metrics`：前者提供折减夏普与 PBO 列，后者用于查找留出运行对应的验证运行。此前案例内部没有程序写出这两张表。旧版开头甚至明说它们由第 20 章笔记本 `20_strategy_synthesis/01_aggregate_synthesis.py` 填充。案例若反向依赖汇总它的章节，就无法通过自身流程独立运行；在案例之外的程序碰巧先执行前，所需数字都不存在。
#
# 两个生成程序其实已有按单个案例调用的函数版本，正是从第 20 章相应的循环中抽取的。`populate_paired_metrics` 自身的文档字符串说明了这一点，`cme_futures/17` 已经在使用它们。这里沿用相同模式。
#
# 填表操作具有幂等性：按键插入或更新，能精确重现存储值。不过它毕竟会重写登记表，所以按这里的设计只在表不存在或为空时运行。登记表已经填充时，本笔记本作为纯读取者使用原结果。

# %%
_db = CASE_DIR / "run_log" / "registry.db"
_counts_before = strategy_input_counts(CASE_DIR)
_n_backtests = _counts_before["backtest_runs"]
_n_cohorts = _counts_before["cohort_metrics"]
_n_pairs = _counts_before["backtest_paired_metrics"]

if _n_backtests == 0:
    # 没有数据就拒绝生成报告。所有图形与门槛都依赖回测运行，若一项也未登记，只会生成看似已经完成分析的空结果。负责填充此处的是 `14_backtest`。
    raise RuntimeError(
        f"{CASE_STUDY} has no registered backtest runs, so there is nothing to analyse. "
        "Run 14_backtest through 17_costs first; this notebook reads what they "
        "register and computes no backtests of its own."
    )

# 两个生成程序都需要本案例的正式筛选条件。如果两者都不传，得到的不是同一选择的缩小版，而是另一种选择。`setup.yaml` 说明全范围变体“不能作为正式第一名、组别或 DSR 的候选”，仅存在于 17_costs 的比较中。不传过滤条件计算组别，会把案例明确排除的行混进领先者、试验次数、DSR 和 PBO。过滤器从 `setup.yaml` 读取，不在此另写，避免与生成运行的扫描不一致。配对指标相应还要固定策略层级：纳斯达克案例采用交易成本可行范围内的集成，这在打开留出集之前已经确定。
_UNIVERSE_FILTER = get_universe_filters_for(CASE_STUDY)[0]
_RUNG = rung_for(CASE_STUDY)

# 两张表分别填充。此前，只用一个 `if either is empty` 条件，只要有一张表为空就会重算两张表。由于 `compute_and_register` 使用 `replace_all=True` 写入，如果登记表中的组别数据正确而配对表为空，填充配对表时就会连带覆盖正确的组别数据。
#
# 行数只能回答“这张表是否填充过”。重跑时需要判断的是，已有数据是否对应当前筛选。两张表都是根据筛选结果写入的。如果早先运行时所选范围不同，例如当时本笔记本还没有传入投资范围过滤器，那么旧表即使已经填满，对当前筛选来说也是错的。两张表都没有记录生成它们时使用的筛选条件，因此要从各行引用的对象反推其范围：正式表中的行不能引用正式投资范围以外的回测运行。
_stale = derived_tables_off_canonical_universe(CASE_DIR, _UNIVERSE_FILTER)
for _table in sorted(_stale):
    # 显示文字：`{_table}` 引用了 `{_UNIVERSE_FILTER}` 范围以外的运行，因此重建
    print(f"{_table} references runs outside {_UNIVERSE_FILTER}, so it is rebuilt")

if _n_cohorts == 0 or "cohort_metrics" in _stale:
    # `compute_and_register` 使用 `replace_all=True` 写入，所以如果重建没有生成任何组别，原表将被清空，而不是保留前次结果。这与 `populate_paired_metrics` 遇到相同失败时的处理恰好相反。空表也会通过下文的范围检查，因为它根本找不到任何行。若不处理，这种清空不会被发现，所有组别图都会变空。应在此处同时掌握前后行数时捕获问题。
    _n_cohorts_before = _n_cohorts
    # 组别只按所选策略层级的投资范围过滤。该层级上的每个预测集都计入 K，包括已经退役的批次。
    _counts = compute_and_register(
        CASE_STUDY, universe_filter=_UNIVERSE_FILTER, prediction_hashes=ENTIRE_REGISTRY
    )
    _n_cohorts = sum(_counts[k] for k in ("family", "stagelabel", "label"))
    if _n_cohorts == 0:
        # 前置检查保证已有回测登记。如果仍未算出任何组别，要么正式筛选条件一项也没匹配到，要么每组匹配的变体太少，无法形成组别。无论哪种情况，选择偏差图都缺少输入；绘制空白图会让读者误以为已分析却一无所获，实则根本未计算。与拒绝空 `backtest_runs` 同理，这里也直接拒绝。
        _lost = (
            f" and replaced {_n_cohorts_before} existing rows with none"
            if _n_cohorts_before > 0
            else ""
        )
        raise RuntimeError(
            f"rebuilding cohort_metrics for {_UNIVERSE_FILTER} produced no cohort{_lost}. "
            f"Check that {_UNIVERSE_FILTER} matches the backtest runs this case study "
            f"registered, and that the sweep left more than one variant per cohort."
        )
    # 显示文字：已填充 cohort_metrics：`{_n_cohorts}` 行
    print(f"populated cohort_metrics: {_n_cohorts} rows")
else:
    # 显示文字：cohort_metrics 已填充：`{_n_cohorts}` 行
    print(f"already populated: cohort_metrics {_n_cohorts} rows")

# 配对表每次都重建，上面的组别表则只在看起来不正确时才重建。按投资范围恢复来源，不能回答配对表的问题。它只能检查行所指向的对象，而旧筛选条件下写出的配对，可能仍指向当前范围内的回测：2026-09-14 将 `family == "ensemble"` 移出本案例所固定的条件后，第一名由夏普 +0.566 的集成变为夏普 +2.300 的 `deep_learning/nlinear`。旧表里的集成行仍属正式范围、仍满足成本可行性，而且仍为 `fwd_ret_15m`。这行本身看不出过期，因为“位于筛选范围之外”与“不再是该条件选中的对象”是两件事，从行中只能恢复前者，行数则都回答不了。所以直接重算，不通过验证旧行猜测。`replace_all=True` 使这次调用生成完整快照，耗时约一秒，而整本笔记本约需 25 至 40 秒。`NO_CARRIER` 指的是生成程序内部按原始夏普排名，不是解析过的来源链；本案例固定了一个正式解析器不了解的层级。
_pairs = populate_paired_metrics(
    CASE_STUDY,
    explorer,
    rung=_RUNG,
    replace_all=True,
    carrier=NO_CARRIER,
    prediction_hashes=ENTIRE_REGISTRY,
)
_n_pairs = sum(1 for row in _pairs if "skip" not in row)
# 显示文字：已填充 backtest_paired_metrics：`{_n_pairs}` 对
print(f"populated backtest_paired_metrics: {_n_pairs} pairs")

# 若重建未能生成正式表，保留旧表对数据保护是恰当的：旧数据可以恢复，已经删除的行则不能。但本笔记本不能接着读取旧行，把基于本章未声明范围的选择统计当作当前结果，应当拒绝渲染。尚未填充的登记表没有超出范围的行可查，因此不会走到这里。
_still_stale = derived_tables_off_canonical_universe(CASE_DIR, _UNIVERSE_FILTER)
if _still_stale:
    raise RuntimeError(
        f"{', '.join(sorted(_still_stale))} still reference runs outside "
        f"{_UNIVERSE_FILTER} after rebuilding. The rebuild produced nothing to replace them "
        f"with, so every figure below would describe a selection this case study does not "
        f"make. Re-run the backtests for {_UNIVERSE_FILTER} before this notebook."
    )


def _fmt_ci(point: float | None, lo: float | None, hi: float | None, fmt: str = ".3f") -> str:
    if point is None:
        return "—"
    p = format(point, fmt)
    if lo is None or hi is None:
        return f"{p} [—, —]"
    return f"{p} [{format(lo, fmt)}, {format(hi, fmt)}]"


def _fmt(val: float | None, fmt: str = ".4f") -> str:
    return "—" if val is None else format(val, fmt)


# %% [markdown]
# <a id="1-handoff-from-model-analysis"></a>
#
# ## §1 接收模型分析的结果
#
# 策略阶段继承一个配置。这个配置只选一次，仅依据验证结果，从有资格进入留出评估的信号、资产配置和风险叠加阶段中选出。
#
# 选择由共用解析器 `resolve_solvent_carrier` 完成，无需在此对夏普比率列重新排名。`18_holdout_predictions` 与 `19_holdout_backtest` 也使用同一解析器，因此本页报告的就是这两本笔记本重新拟合并回测的配置。遇到以下三种情况，解析器都会永久拒绝该结果，不会跳过问题另选配置：第一名没有 `max_drawdown` 记录；其回撤达到 -100%，此时计算夏普比率所依据的账户已不复存在；或拟合该配置时使用的保形校准版本已无法由 `run_backtest` 执行。
#
# **本案例实际上只有一个阶段符合资格。** `UNIVERSE_RESTRICTIONS` 将第一名限定在 `backtest.sweep.universe_filter` 声明为正式投资范围的 `cost_feasible` 内，而 `15_portfolio_management` 和 `16_risk_management` 登记的规格都没有 `universe_filter`。因此，资产配置和风险叠加阶段均未提供合格记录，进入留出评估的是基准阶段的配置。
#
# 标签取自实际选择结果。候选池覆盖所有已声明的标签，因此入选策略可能采用变体标签。所有下游加载器都跟随实际入选的标签读取数据。
#
# **本案例入选的正是变体。** `config/setup.yaml` 声明的主标签是 `fwd_ret_15m`，而方向变体 `fwd_dir_15m` 的验证夏普比率最高，因此选中的是后者。两张表分别出现这两个标签，其含义应当说清楚：留出评估用在了方向变体上。各阶段的参数扫描则是在主标签上运行的。全部 60 次资产配置回测和全部 20 次风险叠加回测都属于主标签，方向变体在这两个阶段均无回测，却拥有唯一一条留出回测记录。因此，下文的资产配置与风险叠加证据描述的是主标签，§6 的样本外证据描述的是方向变体。每类证据都应按产生它的配置解读，两者不能互相替代。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY)
TOP_HASH = carrier["val_backtest_hash"]
TOP_PHASH = carrier["val_prediction_hash"]
RANK1_FAMILY = carrier["family"]
RANK1_CONFIG = carrier["config_name"]
RANK1_LABEL = carrier["label"]
PRIMARY_LABEL = RANK1_LABEL

_db = CASE_DIR / "run_log" / "registry.db"
with sqlite3.connect(str(_db)) as _con:
    _row = _con.execute(
        "SELECT ic_mean_daily, ic_ci_lo, ic_ci_hi, ic_t_hac, ic_p_hac, ic_n_days, "
        "ic_hac_lag, ic_pct_positive "
        "FROM prediction_metrics WHERE prediction_hash = ?",
        (TOP_PHASH,),
    ).fetchone()

ic_mean, ic_lo, ic_hi, ic_t, ic_p, ic_ndays, ic_lag, ic_pct = _row

# 显示文字：第一名：模型族=`{RANK1_FAMILY}`，配置=`{RANK1_CONFIG}`，标签=`{PRIMARY_LABEL}`
print(f"Rank-1: family={RANK1_FAMILY}, config={RANK1_CONFIG}, label={PRIMARY_LABEL}")
print(f"        prediction_hash={TOP_PHASH}, backtest_hash={TOP_HASH}")
print()
# 显示文字：按日汇总的 IC（验证期）：
print("Daily-pooled IC (validation):")
# 显示文字：IC = `{_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}`（HAC，滞后=`{int(ic_lag)}`）
print(f"  IC = {_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}  (HAC, lag={int(ic_lag)})")
print(f"  t_HAC = {ic_t:.3f}, p_HAC = {ic_p:.3f}")
print(f"  n_days = {int(ic_ndays)}, pct_positive = {ic_pct:.1%}")
# 显示文字：置信区间状态：`{ci_status(ic_lo, ic_hi)}`
print(f"  CI status: {ci_status(ic_lo, ic_hi)}")

# %% [markdown]
# 上面的单元从 `prediction_metrics` 报告入选预测集自身的评分和区间。应看区间而不只看点估计，因为它表明策略交易依据的排序是否能与完全不含信息的排序区分开，这是后续分析的前提。
#
# 后面报告的概率夏普比率问的是策略层面的相关问题：考虑收益分布形状后，其夏普是否可与零区分？若策略偶尔大赚、经常小亏，普通夏普可能颇为好看，而这一修正会打折扣。
#
# 本案例没有在 `setup.yaml` 为策略声明专用的停止条件，所以 §9 检查通用的两个条件：验证区间下界能否达到零；以及留出期相对基准的比较区间是否完全落在负侧。每项都报告通过、部分通过或失败。

# %% [markdown]
# <a id="2-search-context-family-comparison-and-lineage-waterfall"></a>
#
# ## §2 搜索背景、模型族比较与运行链瀑布图
#
# 基准阶段对多个模型族与标签期限做了大量验证回测。入选行是该搜索的一次结果；即便全部配置都没有优势，只要搜索多项配置，也一定会出现最高值。
#
# 两个视角有助于理解。入选结果在自身模型族的分布中处于什么位置，可以区分它是真的突出，还是一组彼此紧挨的结果中恰好最高。沿流程各阶段如何变化，则表明是哪一阶段带来改变、改变相对于自身不确定性究竟有多大。

# %%
ctx = explorer.search_context("signal")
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
# 显示文字：基准阶段的搜索背景：
print("Baseline-stage search context:")
print(search_table)

# %% [markdown]
# 模型族比较直接读取每项回测已存的区间，不重新估计，因此图形可显示误差线，而不只有点估计。
#
# 范围限定在正式投资范围，因为基准阶段有两个范围，各模型族在其中的分布并不均匀。`backtest.sweep.signal_passes` 只对 `mechanism_top_n` 预测在完整投资范围重跑，而这些预测来自第一轮排得最高的模型族。如果混合两个范围，就会把其他模型族无对应结果的行掺进某一族，改变它的中位数。这里倒是有意合并各标签，因为问题在于某个模型族可能取得怎样的结果分布，而本案例的大多数模型族都按每个标签训练。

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
            JOIN backtest_runs b      ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p    ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t      ON p.training_hash   = t.training_hash
            WHERE b.stage = 'signal'
              AND p.split = 'validation'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              AND COALESCE(
                  json_extract(b.spec_json, '$.strategy.signal.universe_filter'), 'full'
              ) = ?
            """,
            (_UNIVERSE_FILTER or "full",),
        ).fetchall(),
        schema=["family", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"],
        orient="row",
    )
if _famdf.is_empty():
    msg = (
        f"No baseline-stage validation backtests on the {_UNIVERSE_FILTER or 'full'} universe "
        f"for {CASE_STUDY}, so there is no family distribution to plot. The rest of this "
        "notebook reads the same universe, so this is the first place a registry missing it "
        "shows up."
    )
    raise RuntimeError(msg)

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
# 显示文字：各模型族基准夏普汇总：
print("Family-level baseline Sharpe summary:")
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
# 显示文字：验证夏普比率
ax.set_xlabel("Validation Sharpe")
# 显示文字：各模型族信号阶段夏普：四分位距与最大值
ax.set_title("Family-level Signal Sharpe — IQR + max")
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False)
# 显示文字：按模型族横向绘制验证夏普。每族一行，名称沿纵轴自上而下排列。实心圆表示中位数，水平条横跨四分位区间，红叉表示该族表现最好的单个配置。垂直虚线为零夏普。中位数与红叉的间距反映最佳结果是从怎样的分布跨度中挑出来的。
show_with_alt(
    fig,
    "Horizontal chart of validation Sharpe by model family. One row per family, named on "
    "the vertical axis which runs top to bottom. A filled circle marks that family's "
    "median Sharpe with a horizontal bar spanning its interquartile range, and a red "
    "cross marks its single best configuration. A dashed vertical line sits at zero "
    "Sharpe. The gap between a family's median and its cross is the spread the best draw "
    "was taken from.",
)

# %% [markdown]
# **如何读模型族分布。** 各条形展示每个模型族验证结果的分散程度，而非每族只有一个数。这是刻意安排的：每族都尝试多种配置，因此最佳值实际上是该族样本的最大值，样本越大，最大值就越倾向于升高，无论该模型族是否真有优势。
#
# 比较各族时看中位数；各带的宽度则表示同族配置与相邻配置之间能相差多少。如果区间高度重叠，说明各族产生的结果范围相近，最大值的排序并不能证明谁更好。
#
# 这里采用引擎的成本模型，并向每种配置收取相同口径的费用。因此模型族间的差异不是收费口径造成的。出于同样原因，每一行都采用同一投资范围。

# %% [markdown]
# 来源链为这个预测在各个流程阶段最多给出一项回测，同时读取各阶段保存的区间，便于将前后阶段的变化与各自的不确定性对照。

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

# 显示文字：入选预测的来源链包含以下阶段：
print("Lineage stages present for selected prediction:")
for s, info in lineage.items():
    lo, hi = ci_lo.get(s), ci_hi.get(s)
    # 显示文字：`{s}`：哈希=`{info['backtest_hash']}`，夏普=`{_fmt_ci(info['sharpe'], lo, hi)}`
    print(f"  {s}: hash={info['backtest_hash']}, Sharpe={_fmt_ci(info['sharpe'], lo, hi)}")

missing_stages = [s for s in ("cost_sensitivity", "risk_overlay") if s not in lineage]
if missing_stages:
    print()
    # 显示文字：未对本预测运行的阶段转换：`{missing_stages}`
    print(f"Stage transitions not run for this prediction: {missing_stages}")

# %%
fig = plot_sharpe_waterfall(lineage, ci_lo=ci_lo, ci_hi=ci_hi)
# 显示文字：瀑布图沿入选配置锁定的运行链，依次显示信号、资产配置、成本和风险叠加的夏普比率，每阶段一根柱。每根柱的不对称误差线表示其分块自助法 95% 置信区间。这些是各阶段自身的边际区间，不能用来检验阶段间差异。真正用于比较的是图下方打印的配对差值，即使两根柱的区间有重叠，配对差值区间仍可能不含零。
show_with_alt(
    fig,
    "Waterfall of Sharpe across the selected configuration's locked lineage: signal, then "
    "allocation, then cost, then risk overlay, one bar per stage in that order. Each bar carries "
    "asymmetric error bars for its block-bootstrap 95 percent confidence interval. Those are "
    "marginal intervals on each stage and not a test between stages: whether one stage differs "
    "from the next is the paired difference printed below the figure, which can exclude zero "
    "while two bars overlap.",
)

# %% [markdown]
# 各阶段转换直接读取存储的配对比较，无需重新计算。如果某阶段登记时对应另一预测集，本来源链就没有这一转换，应报告为未运行，不能用不配对的数字重构。

# %%
ALLOC_HASH = lineage.get("allocation", {}).get("backtest_hash")
if ALLOC_HASH is not None:
    pair = load_paired_metrics(
        CASE_STUDY,
        challenger_hash=ALLOC_HASH,
        benchmark_kind="signal_leader",
    )
    if not pair.is_empty():
        r = pair.row(0, named=True)
        # 显示文字：阶段转换：资产配置挑战者对信号阶段领先者
        print("Stage transition: allocation challenger vs signal leader")
        print(
            f"  sharpe_diff = "
            f"{_fmt_ci(r['sharpe_diff'], r['sharpe_diff_ci95_lo'], r['sharpe_diff_ci95_hi'])}"
        )
        print(f"  p_value = {r['p_value']:.3f}")
        print(f"  prob_challenger_wins = {r['prob_challenger_wins']:.3f}")
        # 显示文字：置信区间状态：`{ci_status(r['sharpe_diff_ci95_lo'], r['sharpe_diff_ci95_hi'])}`
        print(f"  CI status: {ci_status(r['sharpe_diff_ci95_lo'], r['sharpe_diff_ci95_hi'])}")

# %% [markdown]
# 上面打印的阶段转换数值从 `backtest_paired_metrics` 读取。本案例每个阶段的差值都很小，仓位层面的风险叠加均未产生完全落在正侧的阶段差值置信区间。制约仍在于信号本身的经济收益；配置器和风险规则改变的是亏损幅度，没有带来可由区间确认的正向改善。

# %%
# top_k 属于入场选择参数，所以改变它的扫描在以下阶段登记：
# stage=signal。在这个案例中，入选配置分别有持仓数为 5、10 和 20 的记录。
# 在这些信号行可找到相应结果；`concentration_curve` 默认查询的资产配置阶段反而没有。使用默认值时函数会报错而非返回空值，这正是有意设置该拒绝条件的原因。以前只要登记表根本没有该入选配置的行，这格便只打印“没有集中度数据”并静默略去图形。
conc_df = explorer.concentration_curve(TOP_PHASH, stage="signal")
if not conc_df.is_empty():
    fig = plot_concentration_curve(conc_df)
    # 显示文字：折线图显示夏普与组合集中度的关系。横轴是持仓数 top_k，纵轴是入选预测在各持仓数下实现的夏普。着重观察曲线形状，而非某一个点，它回答仓位集中究竟改善还是损害了表现。
    show_with_alt(
        fig,
        "Line chart of Sharpe against portfolio concentration. The horizontal axis is the "
        "number of positions held, top_k, and the vertical axis is the Sharpe the selected "
        "prediction achieves at each. The shape rather than any single point is the content: "
        "it shows whether concentrating the book helped or hurt.",
    )
    best_per_k = conc_df.sort("sharpe", descending=True).group_by("top_k").first().sort("top_k")
    # 显示文字：集中度扫描：各 top_k 对应的最佳夏普：
    print("Concentration sweep: best Sharpe by top_k:")
    print(best_per_k.select("top_k", "allocator", "sharpe", "max_drawdown"))
else:
    # 显示文字：无集中度数据：该预测未登记 top_k 扫描。
    print("No concentration data: no top_k sweep registered for this prediction.")

# %% [markdown]
# **如何读集中度曲线。** 持仓数量体现一种权衡。少持有几只股票，就会把资金集中于排名中信号最强的判断，排序正确时回报更高，错误时损失也更大；随着排名变化，各个持仓的换手也更频繁。持有较多股票会同时稀释这两种效应。当持仓数接近投资范围内的股票总数时，组合趋近于整个投资范围，排序就没有发挥空间。
#
# 读图要看形状。如果曲线在中间位置出现明显峰值，表明持仓广度对这项策略确实是个选择；若曲线平坦，说明排序信号弱到集中与否影响不大，表面最佳的持仓数只是在噪声中挑出的高点。

# %% [markdown]
# <a id="3-headline-performance-with-uncertainty"></a>
#
# ## §3 主要表现指标及其不确定性
#
# 入选策略规格对应的是基准阶段夏普比率最高的那次验证窗口回测。每项指标均同时报告 `backtest_metrics` 中保存的分块自助法区间。净值叠加图将策略的累计收益轨迹与纳斯达克 100 投资范围的等权基准进行比较。

# %%
full = load_backtest_metrics(CASE_STUDY, backtest_hash=TOP_HASH).row(0, named=True)
full = dict(full)  # 便于后续修改

_db = CASE_DIR / "run_log" / "registry.db"
_cohort_leader_hash = None
_cohort_leader_sharpe = None
_cohort_stage = None
with sqlite3.connect(str(_db)) as _con:
    _stage_for_rank1 = _con.execute(
        "SELECT stage FROM backtest_runs WHERE backtest_hash = ?",
        (TOP_HASH,),
    ).fetchone()[0]
for _try_stage in dict.fromkeys((_stage_for_rank1, "allocation", "signal")):
    with sqlite3.connect(str(_db)) as _con:
        _cohort = _con.execute(
            """
            SELECT dsr_er, dsr_er_pvalue, expected_max_sharpe_er,
                   min_trl_periods_er, dsr_mp, dsr_mp_pvalue,
                   expected_max_sharpe_mp, min_trl_periods_mp,
                   dsr_raw, dsr_raw_pvalue,
                   expected_max_sharpe_raw, min_trl_periods_raw,
                   n_trials_effective_mp, n_trials_effective_er,
                   pbo, pbo_n_combinations, pbo_n_folds,
                   k_variants, leader_hash, leader_sharpe
            FROM cohort_metrics
            WHERE cohort_type='family' AND stage=? AND label=? AND family=?
              AND leader_sharpe IS NOT NULL
            """,
            (_try_stage, RANK1_LABEL, RANK1_FAMILY),
        ).fetchone()
    if _cohort is not None:
        (
            full["dsr_er"],
            full["dsr_er_pvalue"],
            full["expected_max_sharpe_er"],
            full["min_trl_periods_er"],
            full["dsr_mp"],
            full["dsr_mp_pvalue"],
            full["expected_max_sharpe_mp"],
            full["min_trl_periods_mp"],
            full["dsr_raw"],
            full["dsr_raw_pvalue"],
            full["expected_max_sharpe_raw"],
            full["min_trl_periods_raw"],
            full["n_trials_effective_mp"],
            full["n_trials_effective_er"],
            full["pbo"],
            full["pbo_n_combinations"],
            full["pbo_n_folds"],
            full["k_variants"],
            _cohort_leader_hash,
            _cohort_leader_sharpe,
        ) = _cohort
        _cohort_stage = _try_stage
        # 将 DSR_ER 的值同步到旧版 `dsr`、`dsr_pvalue`、`expected_max_sharpe` 字段，使仍读取这些键的下游程序获得默认的 ER 结果。
        full["dsr"] = full["dsr_er"]
        full["dsr_pvalue"] = full["dsr_er_pvalue"]
        full["expected_max_sharpe"] = full["expected_max_sharpe_er"]
        full["min_trl_periods"] = full["min_trl_periods_er"]
        break

spec_block = {
    "case_study": CASE_STUDY,
    "family": RANK1_FAMILY,
    "config_name": RANK1_CONFIG,
    "label": RANK1_LABEL,
    "signal_method": lineage["signal"].get("signal_method"),
    "top_k": lineage["signal"].get("top_k"),
    "allocation": lineage.get("allocation", {}).get("allocator"),
    "risk_overlay": lineage.get("risk_overlay", {}).get("risk_name"),
    "rebalance_step_bars": setup["labels"]["rebalance_step"][RANK1_LABEL],
    "cost_assumption": "engine cost model: 5 bps commission + 2 bps slippage at the baseline stage; per_share_plus_spread sensitivity in §5",
    "validation_window_periods": int(full["n_periods"]) if full["n_periods"] is not None else None,
    "num_trades": int(full["num_trades"]) if full["num_trades"] is not None else None,
    "avg_turnover": full["avg_turnover"],
    "bootstrap_block_length": int(full["bootstrap_block_length"])
    if full["bootstrap_block_length"] is not None
    else None,
    "bootstrap_n": int(full["bootstrap_n"]) if full["bootstrap_n"] is not None else None,
}
# 显示文字：第一名的规格（验证窗口，跨阶段选择）：
print("Rank-1 specification (cross-stage selection, validation window):")
for k, v in spec_block.items():
    print(f"  {k}: {v}")

_block = int(full["bootstrap_block_length"])
_rstep = setup["labels"]["rebalance_step"][RANK1_LABEL]
# 显示文字：审计：bootstrap_block_length=`{_block}` 天；rebalance_step=`{_rstep}` 根行情柱（`{_rstep * 15}` 分钟）
print(
    f"  audit: bootstrap_block_length={_block} day(s); "
    f"rebalance_step={_rstep} bar(s) ({_rstep * 15} minutes)"
)

# 组别回退审计：如果入选运行链所在阶段缺少组别记录，显示 DSR 实际取自哪里。
if _cohort_stage and _cohort_stage != _stage_for_rank1:
    # 显示文字：组别回退：入选阶段 ``{_stage_for_rank1}`` 缺少 cohort_metrics 行（跨阶段时间戳对齐受限）；DSR/EMS/MinTRL/PBO 来自模型族组别 ``{_cohort_stage}`/`{RANK1_LABEL}`/`{RANK1_FAMILY}``（k=`{int(full['k_variants'])}`，leader_hash=`{_cohort_leader_hash}`，leader_sharpe=`{_cohort_leader_sharpe:+.3f}`；主运行链中的同源策略与它相差 `{full['sharpe'] - _cohort_leader_sharpe:+.3f}`）。
    print(
        f"  cohort cascade: selected stage `{_stage_for_rank1}` has no "
        f"cohort_metrics row (cross-stage timestamp-alignment limit); "
        f"DSR/EMS/MinTRL/PBO sourced from family cohort `{_cohort_stage}/"
        f"{RANK1_LABEL}/{RANK1_FAMILY}` (k={int(full['k_variants'])}, "
        f"leader_hash={_cohort_leader_hash}, leader_sharpe="
        f"{_cohort_leader_sharpe:+.3f}; spine sibling differs by "
        f"{full['sharpe'] - _cohort_leader_sharpe:+.3f})."
    )
elif _cohort_stage:
    # 显示文字：模型族组别：``{_cohort_stage}`/`{RANK1_LABEL}`/`{RANK1_FAMILY}``（k=`{int(full['k_variants'])}`，leader_hash=`{_cohort_leader_hash}`）；主运行链中的同源策略与它相差 `{full['sharpe'] - _cohort_leader_sharpe:+.3f}`。
    print(
        f"  cohort: family cohort `{_cohort_stage}/{RANK1_LABEL}/"
        f"{RANK1_FAMILY}` (k={int(full['k_variants'])}, leader_hash="
        f"{_cohort_leader_hash}); spine sibling differs by "
        f"{full['sharpe'] - _cohort_leader_sharpe:+.3f}."
    )


# %%
def _row(metric: str, point: str, lo: str, hi: str, status: str) -> dict:
    return {"metric": metric, "point": point, "ci95_lo": lo, "ci95_hi": hi, "status": status}


sharpe_status = ci_status(full["sharpe_ci95_lo"], full["sharpe_ci95_hi"])
sortino_status = ci_status(full["sortino_ci95_lo"], full["sortino_ci95_hi"])
ann_status = ci_status(full["ann_return_ci95_lo"], full["ann_return_ci95_hi"])
mdd_status = ci_status(full["max_dd_ci95_lo"], full["max_dd_ci95_hi"])
calmar_status = ci_status(full["calmar_ci95_lo"], full["calmar_ci95_hi"])

headline = pl.DataFrame(
    [
        _row(
            "Sharpe",
            _fmt(full["sharpe"]),
            _fmt(full["sharpe_ci95_lo"]),
            _fmt(full["sharpe_ci95_hi"]),
            sharpe_status,
        ),
        _row(
            "Sortino",
            _fmt(full["sortino"]),
            _fmt(full["sortino_ci95_lo"]),
            _fmt(full["sortino_ci95_hi"]),
            sortino_status,
        ),
        _row(
            "Annualized return",
            _fmt(full["cagr"]),
            _fmt(full["ann_return_ci95_lo"]),
            _fmt(full["ann_return_ci95_hi"]),
            ann_status,
        ),
        _row(
            "Max drawdown",
            _fmt(full["max_drawdown"]),
            _fmt(full["max_dd_ci95_lo"]),
            _fmt(full["max_dd_ci95_hi"]),
            mdd_status,
        ),
        _row(
            "Calmar",
            _fmt(full["calmar"]),
            _fmt(full["calmar_ci95_lo"]),
            _fmt(full["calmar_ci95_hi"]),
            calmar_status,
        ),
        {
            "metric": "PSR p-value (H0: SR≤0)",
            "point": _fmt(full["psr_pvalue"]),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_ER (selection-adjusted)",
            "point": _fmt(full.get("dsr_er")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_ER p-value",
            "point": _fmt(full.get("dsr_er_pvalue")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_MP",
            "point": _fmt(full.get("dsr_mp")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_MP p-value",
            "point": _fmt(full.get("dsr_mp_pvalue")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_RAW (naive raw-K)",
            "point": _fmt(full.get("dsr_raw")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_RAW p-value",
            "point": _fmt(full.get("dsr_raw_pvalue")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": (
                f"Expected max Sharpe (k={int(full['k_variants'])})"
                if full.get("k_variants") is not None
                else "Expected max Sharpe"
            ),
            "point": _fmt(full.get("expected_max_sharpe_er")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "PBO (CSCV)",
            "point": _fmt(full.get("pbo"), ".3f"),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
    ]
)
# 显示文字：第一名主要指标及 95% 置信区间：
print("Rank-1 headline metrics with 95% CIs:")
print(headline)

# %% [markdown]
# 表中有两种单位。夏普、索提诺和卡尔马比率已年化；三行 DSR 及预期最大夏普使用登记表保存的日频单位。将后面这几项乘以 252 的平方根，才能与夏普行直接比较。正负号与 p 值在两种尺度下均相同。

# %%
# 森林图：入选运行链的指标、置信区间和参照线
ew_val = load_benchmark_metrics(CASE_STUDY, PRIMARY_LABEL, period="validation")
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
# 显示文字：等权验证夏普（`{ew_val['sharpe']:.2f}`）
ax.axvline(
    ew_val["sharpe"],
    color="#43A047",
    linestyle=":",
    linewidth=1.0,
    label=f"EW validation Sharpe ({ew_val['sharpe']:.2f})",
)
_alloc_sharpe = lineage.get("allocation", {}).get("sharpe")
if _alloc_sharpe is not None:
    # 显示文字：资产配置阶段入选结果的夏普（`{_alloc_sharpe:.2f}`）
    ax.axvline(
        _alloc_sharpe,
        color="#E53935",
        linestyle=":",
        linewidth=1.0,
        label=f"Allocation selection Sharpe ({_alloc_sharpe:.2f})",
    )
ax.set_yticks(y)
ax.set_yticklabels([m[0] for m in forest_metrics])
ax.invert_yaxis()
# 显示文字：数值
ax.set_xlabel("Value")
# 显示文字：第一名的主要指标及 95% 置信区间
ax.set_title("Rank-1 Headline Metrics with 95% CIs")
ax.legend(loc="lower right", fontsize=8, frameon=False)
# 显示文字：入选配置主要指标的森林图。纵轴每行标出一个指标，点表示估计值，水平条表示其 95% 置信区间，共用横向数值轴。垂直虚线标记零，其他垂直参照线标记等权验证夏普与资产配置阶段夏普。这两条线均用夏普作单位，只有夏普行可直接与其比较；索提诺、卡尔马及年化收益行虽然共用坐标轴，衡量的却是不同量。
show_with_alt(
    fig,
    "Forest plot of the selected configuration's headline metrics. One row per metric, named on "
    "the vertical axis, with a point estimate and a horizontal bar for its 95 percent confidence "
    "interval, read on a shared horizontal value axis. A dashed vertical line marks zero, and "
    "further vertical reference lines mark the equal-weight validation Sharpe and the "
    "allocation-stage Sharpe. Those two lines are Sharpe values, so only the Sharpe row is "
    "comparable with them; the Sortino, Calmar and annualized-return rows share the axis but "
    "measure different quantities.",
)

# %% [markdown]
# 策略收益按日存储，基准按决策频率存储，因此先将基准复合到日频再对齐。否则不同频率的序列比较会把一天与一天中的一小段错误配对。

# %%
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
    .group_by("ts")
    .agg(((1 + pl.col("ew_return")).product() - 1).alias("benchmark"))
    .sort("ts")
)

aligned = strat_df.join(bench_val, on="ts", how="inner").sort("ts")
# 显示文字：验证期叠加图窗口：`{aligned['ts'].min()}` → `{aligned['ts'].max()}`，n=`{aligned.height}`
print(
    f"Validation overlay window: {aligned['ts'].min()} → {aligned['ts'].max()}, n={aligned.height}"
)

cum_strat = np.cumprod(1 + aligned["strategy"].to_numpy()) - 1
cum_bench = np.cumprod(1 + aligned["benchmark"].to_numpy()) - 1
fig, ax = plt.subplots(figsize=(10, 4.2))
# 显示文字：入选策略
ax.plot(aligned["ts"], cum_strat, color="#1565C0", linewidth=1.2, label="Selected strategy")
# 显示文字：投资范围等权基准
ax.plot(aligned["ts"], cum_bench, color="#43A047", linewidth=1.2, label="EW universe")
ax.axhline(0, color="#9E9E9E", linewidth=0.6, linestyle="--")
# 显示文字：累计收益率
ax.set_ylabel("Cumulative return")
# 显示文字：验证窗口累计收益：入选策略与等权基准
ax.set_title("Validation-window cumulative return: selected strategy vs EW universe")
ax.legend(loc="best", frameon=False)
# 显示文字：图中以时间为横轴，展示验证窗口内的两条累计收益轨迹，一条对应入选策略，另一条对应投资范围等权基准，图例予以区分。纵轴为累计收益，水平虚线标记零。策略轨迹只有与它所交易的投资范围放在一起，才有可解释的参照。
show_with_alt(
    fig,
    "Two cumulative return paths over the validation window, plotted against time. One "
    "line is the selected strategy and the other the equal-weight universe, distinguished "
    "in the legend; the vertical axis is cumulative return and a dashed horizontal line "
    "marks zero. The comparison is the point: the strategy's path is only informative "
    "beside the universe it traded in.",
)

# %% [markdown]
# **如何理解选择偏差修正。** 折减夏普比率先问：如果所有配置都没有优势，如此规模的搜索所能找到的最高结果会有多高？再用这一尺度给实际看到的结果打折。搜索的配置越多，门槛越高。
#
# 输入包括被搜索组别的变体数量、收益分布形状与记录长度。三者都在上面打印。尤其是变体数量决定了修正大小，若悄悄把已选配置的重复项计入，就会过度修正。
#
# 配套的量是：要将如此大小的结果与零区分开，至少需要多长的业绩记录。如果所需长度超过已有历史，无论点估计如何，这个窗口都不足以定论。

# %% [markdown]
# <a id="4-risk-and-drawdown-analysis"></a>
#
# ## §4 风险与回撤分析
#
# 风险指标使用验证窗口的策略收益，并与同窗口的等权基准配对。回撤图显示最糟的亏损阶段及之后是否收复；滚动夏普与滚动贝塔则帮助查看指标全期是否平稳，还是由部分时段主导。
#
# 下方面板值得看的不只有深度，还有形状：亏损是贯穿整个窗口逐渐累积，还是集中在一个阶段？之后收复了多少？这最多能描述策略何时受损，无法确定原因。即使成本超过优势，策略仍可能有获利交易和局部修复；即使完全没有成本，也可能一路下跌。因此 §5 直接改变成本进行测量，不从该曲线反推原因。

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
# 显示文字：两个上下排列的面板共用时间轴。上方是入选策略在窗口内的累计收益，下方是回撤，即各时点相对迄今最高水平的跌幅。沿同一日期纵向阅读，就可将当时的收益水平与为持有策略正在承受的亏损配对。
show_with_alt(
    fig,
    "Two stacked panels sharing a time axis. The upper panel is the selected strategy's "
    "cumulative return over the window and the lower panel is its drawdown, the distance "
    "below the running maximum at each moment. Reading a date down both panels pairs a "
    "level of return with the loss being carried to hold it.",
)

# %%
# 滚动夏普与滚动贝塔。`aligned` 是日频数据，策略收益按日存储，基准也按日复合。因此窗口为 126 个交易日，约六个月；整个验证窗口大约有 253 个交易日。
ROLL_WINDOW = 126
roll = pa.compute_rolling_metrics(windows=[ROLL_WINDOW], metrics=["sharpe", "beta"])

# 输出统计摘要，不直接打印对象。旧写法只输出结果中各成员的数据类型，对策略没有解释力，而本节正文承诺展示这两个序列。已经算出却没呈现给读者的结果，对读者来说等同于从未计算。
_roll_rows = []
for _label, _store in (("Rolling Sharpe", roll.sharpe), ("Rolling beta", roll.beta)):
    _series = _store.get(ROLL_WINDOW)
    _valid = _series.drop_nulls() if _series is not None else None
    if _valid is None or _valid.len() == 0:
        _roll_rows.append({"series": _label, "n": 0, "min": "n/a", "median": "n/a", "max": "n/a"})
        continue
    _roll_rows.append(
        {
            "series": _label,
            "n": _valid.len(),
            "min": f"{_valid.min():+.3f}",
            "median": f"{_valid.median():+.3f}",
            "max": f"{_valid.max():+.3f}",
        }
    )
# 显示文字：`{ROLL_WINDOW}` 个交易日的滚动指标（整个窗口有 `{aligned.height}` 天）：
print(f"Rolling metrics over {ROLL_WINDOW} trading days ({aligned.height} days in the window):")
print(pl.DataFrame(_roll_rows))

# 从登记表直接读取尾部风险，指标已经算好并存储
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
# 显示文字：分折结果（`{fold_df.height}` 折）：
print(f"Per-fold breakdown ({fold_df.height} folds):")
print(fold_df.select("fold_id", "sharpe", "max_drawdown", "n_days"))
print()
# 显示文字：各折夏普范围：[`{fold_df['sharpe'].min():.3f}`, `{fold_df['sharpe'].max():.3f}`]
print(f"Fold Sharpe range: [{fold_df['sharpe'].min():.3f}, {fold_df['sharpe'].max():.3f}]")
# 显示文字：各折夏普标准差：`{fold_df['sharpe'].std():.3f}`
print(f"Fold Sharpe std:   {fold_df['sharpe'].std():.3f}")

# %% [markdown]
# **如何读上面的四组输出。** 每组回答其他组无法回答的问题。这里不手抄具体数值，因为本笔记本每次运行都从登记表重新确定入选配置；写在说明里的数值只能描述写下当天的第一名。
#
# *分折夏普*帮助判断总体结果是策略共有的表现，还是某个区块独有的现象。只有两折且符号一致，支持证据仍弱；两折符号相反，则是反对稳定性的有力证据。采用 `evaluation.n_splits: 2` 时没有第三个区块打破平局；若两折结论分裂，应当怀疑总体数字，而不要简单取平均。
#
# *偏度与峰度*描述夏普背后的分布形状。负偏且高峰度代表频繁小赚、偶尔大亏，夏普只看前两阶矩，容易把这类分布描绘得太好。正偏则相反，常见于每次交易都付出成本、偶尔换来大额收益的策略。
#
# *尾部比率*是第 95 百分位除以第 5 百分位的绝对值，比较两侧尾部开始的位置，不反映越过这些分界后还有多少极端值。接近 1 表示两侧分界的绝对幅度相近。它与偏度回答不同问题，偏度还受这些分位以外的极端值支配，两项指标在同一序列上可能指向相反方向。例如罕见的巨大损失可以拉低偏度，却不改变第 5 百分位。两项指标不一致，本身就是分布特征。
#
# *滚动窗口*帮助定位结果出现的时间。每个点都是截至当日过去 126 个交易日的夏普，摘要报告估计量在整个窗口内变化了多少，不只是给出全期的一个数。应看最小值至最大值的幅度，而非只看符号。相邻窗口共享 126 天中的 125 天，所以序列按构造就存在自相关。约 253 天的验证期大致只容纳两个不重叠窗口。即使序列平稳，这种长度下单靠抽样波动也会出现符号改变，过零不能证明市场状态发生切换；持续为正同样不能证明表现稳定。滚动贝塔也应这样看：每个点都基于一个含 126 个交易日的滚动窗口估计，各窗口高度重叠，真实总体贝塔为零的组合，样本贝塔照样会偏离零。
#
# 美元中性与基准贝塔是两种不同性质，只有后者需要估计。美元中性是权重本身的事实，即多空名义金额相加是否为零，可以直接从配置读取。贝塔取决于这些头寸与基准的共同变动。即便组合完全美元中性，只要多头和空头对基准的敏感度不同，仍可能带有贝塔。滚动贝塔估计的是后者；序列游移意味着应当连同不确定性一起衡量暴露，不足以直接读出真实暴露。

# %% [markdown]
# <a id="5-friction-budget--cost-sensitivity"></a>
#
# ## §5 交易摩擦预算与成本敏感性
#
# 对短周期再平衡策略，成本敏感性会决定成败：成本逐笔收取，而此策略交易频繁。这里读取两个网格：**成本网格**从零开始提高佣金与滑点；**风险叠加网格**考察在信号以外的条件成立时平掉仓位的规则。
#
# 两者回答不同问题。成本网格考察优势消失之前策略能承受多少交易摩擦，据此说明执行质量要求，而不只是报告某种成本假设下赚了多少。叠加网格问的是，能否在表现不佳的仓位上*减少*交易或持有，使保住的收益多于由此新增的交易成本。两组扫描独立进行，风险叠加在引擎成本为零时评估，从而可以将各自结果归于本次扫描所改变的字段。
#
# **两组网格都不局限于入选运行链，使用的投资范围也不同。** 两者都跨标签读取整个阶段，所以下面要按期限分层。成本行来自 `17_costs`，其候选池固定于正式的 `cost_feasible` 投资范围；叠加行来自 `16_risk_management`，它将风控应用在不带 `universe_filter` 的配置阶段规格上，因此覆盖整个投资范围。本节的成本曲线与风险叠加行不是同一组合的两种测量。§5.2 支持比较的是阈值变化产生的梯度，不能把其中的水平与 §5.1 直接比较。

# %% [markdown]
# <a id="51-cost-sensitivity-stratified-by-label-horizon"></a>
#
# ### §5.1 按标签期限分层的成本敏感性

# %%
with sqlite3.connect(str(_db)) as _con:
    cost_df = pl.DataFrame(
        _con.execute(
            """
            SELECT
                b.spec_json,
                t.family,
                t.config_name,
                t.label,
                bm.sharpe,
                bm.sharpe_ci95_lo,
                bm.sharpe_ci95_hi,
                bm.max_drawdown,
                bm.cagr,
                bm.num_trades,
                bm.avg_turnover
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash  = b.backtest_hash
            JOIN prediction_sets p   ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t     ON p.training_hash   = t.training_hash
            WHERE b.stage = 'cost_sensitivity'
              AND p.split = 'validation'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """
        ).fetchall(),
        schema=[
            "spec_json",
            "family",
            "config_name",
            "label",
            "sharpe",
            "sharpe_ci95_lo",
            "sharpe_ci95_hi",
            "max_drawdown",
            "cagr",
            "num_trades",
            "avg_turnover",
        ],
        orient="row",
    )


def _cost_bps(spec_str: str) -> float:
    # 中文说明
    # 从锁定规格读取每一交易侧的成本，单位为基点。
    #
    # `backtest_config.commission.rate` 与 `backtest_config.slippage.rate` 均为小数形式的比例，两者相加再乘 10000，即得每一交易侧的总基点成本。
    """Cost per leg in bps from the locked spec.

    `backtest_config.commission.rate` and `backtest_config.slippage.rate`
    are decimal fractions; sum × 10000 gives total per-leg cost in bps.
    """
    spec = json.loads(spec_str)
    bc = spec.get("backtest_config", {})
    comm = bc.get("commission", {}) or {}
    slip = bc.get("slippage", {}) or {}
    return float((comm.get("rate", 0) + slip.get("rate", 0)) * 10000)


cost_df = cost_df.with_columns(
    pl.col("spec_json").map_elements(_cost_bps, return_dtype=pl.Float64).alias("cost_bps")
)

# 按（标签，cost_bps）汇总：给出配置中的最大夏普及取值包络
cost_curve_per_label = (
    cost_df.group_by(["label", "cost_bps"])
    .agg(
        n=pl.len(),
        sharpe_max=pl.col("sharpe").max(),
        sharpe_min=pl.col("sharpe").min(),
        sharpe_median=pl.col("sharpe").median(),
        # 每个（标签，成本）组合取*夏普最高那一行*的置信区间下界，表示主要结果单元格对应的可信范围。
        best_ci_lo=pl.col("sharpe_ci95_lo").top_k_by("sharpe", 1).first(),
        best_ci_hi=pl.col("sharpe_ci95_hi").top_k_by("sharpe", 1).first(),
        best_n_trades=pl.col("num_trades").top_k_by("sharpe", 1).first(),
        best_avg_turnover=pl.col("avg_turnover").top_k_by("sharpe", 1).first(),
        best_family=pl.col("family").top_k_by("sharpe", 1).first(),
        best_config=pl.col("config_name").top_k_by("sharpe", 1).first(),
    )
    .sort(["label", "cost_bps"])
)
# 显示文字：分标签成本网格（验证期，每个标签与成本组合取最佳夏普）：
print("Per-label cost grid (validation, best Sharpe per (label, cost) cell):")
with pl.Config(tbl_rows=33):
    print(
        cost_curve_per_label.select(
            [
                "label",
                "cost_bps",
                "sharpe_max",
                "best_ci_lo",
                "best_ci_hi",
                "sharpe_median",
                "best_n_trades",
                "best_family",
                "best_config",
            ]
        )
    )

# %%
# 分标签成本曲线：每个标签期限一条线
fig, ax = plt.subplots(figsize=(9.5, 4.5))
label_order = ["fwd_ret_5m", "fwd_ret_15m", "fwd_ret_60m"]
label_colors = {
    "fwd_ret_5m": "#C62828",
    "fwd_ret_15m": "#FB8C00",
    "fwd_ret_60m": "#1565C0",
}
for lbl in label_order:
    sub = cost_curve_per_label.filter(pl.col("label") == lbl).sort("cost_bps")
    if sub.is_empty():
        continue
    xs = sub["cost_bps"].to_numpy()
    # 显示文字：`{lbl}`（最佳配置）
    ax.plot(
        xs,
        sub["sharpe_max"].to_numpy(),
        color=label_colors[lbl],
        linewidth=1.6,
        marker="o",
        markersize=4,
        label=f"{lbl} (best config)",
    )
    ax.fill_between(
        xs,
        sub["best_ci_lo"].to_numpy(),
        sub["best_ci_hi"].to_numpy(),
        color=label_colors[lbl],
        alpha=0.10,
    )

ax.axhline(0, color="#9E9E9E", linewidth=0.8, linestyle="--")
# 显示文字：等权验证夏普（`{ew_val['sharpe']:.2f}`）
ax.axhline(
    ew_val["sharpe"],
    color="#43A047",
    linewidth=0.9,
    linestyle=":",
    label=f"EW validation Sharpe ({ew_val['sharpe']:.2f})",
)
# 显示文字：大盘股价差（1–3 个基点）
ax.axvspan(1.0, 3.0, color="#43A047", alpha=0.08, label="large-cap spread (1–3 bps)")
# 显示文字：中盘股价差（3–8 个基点）
ax.axvspan(3.0, 8.0, color="#FB8C00", alpha=0.08, label="mid-cap spread (3–8 bps)")
# 显示文字：协议规定的摩擦下限（5 个基点）
ax.axvline(
    5.0, color="#C62828", linewidth=0.8, linestyle=":", label="protocol friction floor (5 bps)"
)
# 显示文字：每一交易侧成本（基点）
ax.set_xlabel("Per-leg cost (bps)")
# 显示文字：夏普比率（验证期，各成本水平取最佳配置）
ax.set_ylabel("Sharpe (validation, best config per cost level)")
# 显示文字：按标签期限比较成本敏感性：各标签与成本组合取最佳配置
ax.set_title("Cost sensitivity by label horizon — best config per (label, cost)")
ax.legend(loc="best", fontsize=8, frameon=False)
# 显示文字：折线图以每一交易侧的基点成本为横轴，验证夏普为纵轴。每个标签期限一条线，标出各成本水平的最佳配置，周围用阴影带显示范围。水平虚线标出零夏普。两个竖直阴影区标出现实价差范围：大盘股约 1 至 3 个基点，中盘股约 3 至 8 个；垂直点线标出协议的 5 个基点摩擦下限。这只是参照线。本案例的 config/setup.yaml 实际收取每股佣金加各证券特有的半价差，并非统一费率。
show_with_alt(
    fig,
    "Line chart of validation Sharpe against per-leg cost in basis points, one line per label "
    "horizon, each showing the best configuration at every cost level with a shaded band around "
    "it. A dashed horizontal line marks zero Sharpe. Two shaded vertical spans mark realistic "
    "spreads, roughly 1 to 3 basis points for large caps and 3 to 8 for mid caps, and a dotted "
    "vertical line marks the protocol's 5 basis point friction floor. That floor is a reference "
    "and not what this case study charges: config/setup.yaml bills a per-share commission plus "
    "symbol-specific half-spreads, not a flat rate.",
)

# %% [markdown]
# 零成本时的交易笔数，在真正收取成本前就能提示各标签对摩擦的暴露程度。同样的逐笔成本下，交易频率翻倍的配置会支付双倍成本。因此交易数预示各标签成本曲线的斜率，而非曲线高度。

# %%
turnover_table = (
    cost_df.filter(pl.col("cost_bps") == 0)
    .group_by("label")
    .agg(
        n_configs=pl.len(),
        max_sharpe=pl.col("sharpe").max(),
        median_sharpe=pl.col("sharpe").median(),
        max_num_trades=pl.col("num_trades").max(),
        min_num_trades=pl.col("num_trades").min(),
        median_avg_turnover=pl.col("avg_turnover").median(),
    )
    .sort("median_avg_turnover", descending=True)
)
# 显示文字：各标签期限在零成本下的交易笔数与换手：
print("Trade count and turnover at zero cost by label horizon:")
print(turnover_table)


# %% [markdown]
# 每个标签报告两种盈亏平衡成本。第一种取点估计仍为正的最高成本；第二种取区间下界仍为正的最高成本。第二种标准更严也更有解释价值：它表示策略在承担多少成本后，仍能与毫无策略效果的情形区分开。


# %%
def _breakevens(curve: pl.DataFrame) -> dict:
    point_be = curve.filter(pl.col("sharpe_max") > 0)["cost_bps"].max()
    ci_be = curve.filter(pl.col("best_ci_lo") > 0)["cost_bps"].max()
    return {
        "point_estimate_max_bps": point_be,
        "ci_aware_max_bps": ci_be,
    }


# 显示文字：分标签盈亏平衡分析：
print("Breakeven analysis (per-label):")
for lbl in label_order:
    sub = cost_curve_per_label.filter(pl.col("label") == lbl)
    be = _breakevens(sub)
    # 显示文字：`{lbl}`：点估计夏普>0 的成本最高为 `{be['point_estimate_max_bps']}` 个基点；置信区间下界>0 的成本最高为 `{be['ci_aware_max_bps']}` 个基点
    print(
        f"  {lbl}: point-estimate Sharpe>0 up to {be['point_estimate_max_bps']} bps; "
        f"CI lower bound>0 up to {be['ci_aware_max_bps']} bps"
    )

print()
# 显示文字：纳斯达克 100 现实交易摩擦（来自 setup.yaml）：
print("Realistic NQ100 friction (per setup.yaml):")
# 显示文字：成本模型：`{setup['costs'].get('model')}`
print(f"  Cost model: {setup['costs'].get('model')}")
# 显示文字：每股佣金：每股 `{setup['costs'].get('per_share')}` 美元
print(f"  Per-share commission: ${setup['costs'].get('per_share')}/share")
# 显示文字：每笔最低收费：`{setup['costs'].get('minimum', 0.0)}` 美元
print(f"  Minimum per trade: ${setup['costs'].get('minimum', 0.0)}")
# 显示文字：半价差来源：`{setup['costs'].get('asset_spreads_source', 'n/a')}`
print(f"  Half-spread source: {setup['costs'].get('asset_spreads_source', 'n/a')}")
# 显示文字：交易成本框架的详细说明见第 18 章。
print("See Chapter 18 for transaction-cost framework details.")

# %% [markdown]
# **如何读成本曲面。** 每行沿同一标签的运行链遍历各个成本水平，有两个特征值得关注。
#
# 首先，零成本处的数值表示尚未承受交易摩擦的策略。若在那里都不为正，任何正成本假设都无法挽救它，该行后续只是在描述亏损策略怎样亏损。
#
# 其次，一行在何处穿过零，就给出了盈亏平衡成本，表明策略值得执行所要求的成交质量。这个数字可以拿去与某一交易场所、某一订单规模实际能够达到的成本比较；仅在某个假设成本下算出的利润做不到这一点。
#
# 点估计和区间要一起看。如果某行在所有成本水平的区间都跨过零，说明网格上没有哪一点能确定收益方向，表面上的盈亏平衡交点也就没有得到可靠测量。
#
# 各期限能吸收的摩擦不同，原因在于算术：较长期限意味着每个仓位持有更久，同一笔交易成本由预期幅度更大的价格变动分摊。

# %% [markdown]
# <a id="52-risk-overlay-sensitivity-sweep"></a>
#
# ### §5.2 风险叠加规则的敏感性扫描
#
# risk_overlay 阶段在各标签的基础配置上逐仓位应用风险规则：**跟踪止损**（价格从建仓以来的最高水位回撤达到阈值时退出）、**止损**（未实现亏损超过阈值时退出），以及**定时退出**（持有固定根数的行情柱后平仓）。每条规则只作用于一个仓位，组合其他持仓继续交易。
#
# 本节不扫描组合级停交易条件，例如最大回撤或日亏损限制。它们一旦触发便永久停止交易，触发条件的配置得到的是截断收益序列，其汇总统计量不能与跑完整个窗口的配置相比。这些属于治理措施，不宜当作扫描参数。
#
# 扫描真正改变的是阈值。收得很紧的阈值频繁触发，支付保护成本的次数更多，并可能对普通波动而非原本要防范的亏损作出反应。宽松阈值很少触发，成本低，保护也少。阈值之间的变化趋势可为其他策略提供借鉴，单个网格点的表现水平则不宜照搬。

# %%
with sqlite3.connect(str(_db)) as _con:
    risk_df = pl.DataFrame(
        _con.execute(
            """
            SELECT
                b.spec_json,
                t.label,
                bm.sharpe,
                bm.sharpe_ci95_lo,
                bm.sharpe_ci95_hi,
                bm.max_drawdown,
                bm.cagr,
                bm.num_trades,
                bm.avg_turnover,
                bm.volatility
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash  = b.backtest_hash
            JOIN prediction_sets p   ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t     ON p.training_hash   = t.training_hash
            WHERE b.stage = 'risk_overlay'
              AND p.split = 'validation'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """
        ).fetchall(),
        schema=[
            "spec_json",
            "label",
            "sharpe",
            "sharpe_ci95_lo",
            "sharpe_ci95_hi",
            "max_drawdown",
            "cagr",
            "num_trades",
            "avg_turnover",
            "volatility",
        ],
        orient="row",
    )


def _risk_name(spec_str: str) -> str:
    s = json.loads(spec_str).get("strategy", {}) or {}
    r = s.get("risk_overlay", s.get("risk", {})) or {}
    return r.get("name", r.get("type", "-"))


def _risk_family(spec_str: str) -> str:
    # 中文说明
    # 将仓位层面的风险叠加规则按类型分组，供作图使用。
    """Group the position-level overlays into families for visualization."""
    name = _risk_name(spec_str)
    if name.startswith("trailing_"):
        return "trailing_stop"
    if name.startswith("stop_loss"):
        return "stop_loss"
    if name.startswith("time_exit"):
        return "time_exit"
    return "other"


risk_df = risk_df.with_columns(
    pl.col("spec_json").map_elements(_risk_name, return_dtype=pl.String).alias("risk_name"),
    pl.col("spec_json").map_elements(_risk_family, return_dtype=pl.String).alias("risk_family"),
)

# 按标签与规则类型汇总风险叠加结果
risk_summary = (
    risk_df.group_by(["label", "risk_family"])
    .agg(
        n=pl.len(),
        best_sharpe=pl.col("sharpe").max(),
        best_overlay=pl.col("risk_name").top_k_by("sharpe", 1).first(),
        best_ci_lo=pl.col("sharpe_ci95_lo").top_k_by("sharpe", 1).first(),
        best_ci_hi=pl.col("sharpe_ci95_hi").top_k_by("sharpe", 1).first(),
        best_maxdd=pl.col("max_drawdown").top_k_by("sharpe", 1).first(),
        best_n_trades=pl.col("num_trades").top_k_by("sharpe", 1).first(),
        median_sharpe=pl.col("sharpe").median(),
    )
    .sort(["label", "best_sharpe"], descending=[False, True])
)
# 显示文字：各（标签，规则类型）组合的风险叠加敏感性：
print("Risk-overlay sensitivity by (label, family):")
with pl.Config(tbl_rows=20, fmt_str_lengths=40):
    print(risk_summary)

# %%
# 每个标签排名前 3 的风险叠加规则：主要改善结果表
top_per_label = (
    risk_df.sort("sharpe", descending=True)
    .group_by("label")
    .head(3)
    .sort(["label", "sharpe"], descending=[False, True])
)
# 显示文字：各标签期限排名前 3 的风险叠加规则：
print("Top-3 risk overlays per label horizon:")
with pl.Config(tbl_rows=12, fmt_str_lengths=40):
    print(
        top_per_label.select(
            [
                "label",
                "risk_name",
                "risk_family",
                "sharpe",
                "sharpe_ci95_lo",
                "sharpe_ci95_hi",
                "max_drawdown",
                "num_trades",
                "avg_turnover",
            ]
        )
    )

# %%
# 森林图：各标签与规则类型的最佳叠加表现及置信区间
families_order = ["trailing_stop", "stop_loss", "time_exit"]
fig, ax = plt.subplots(figsize=(10, 5))
y_pos = []
y_labels = []
y_idx = 0
family_colors = {
    "trailing_stop": "#FB8C00",
    "stop_loss": "#1565C0",
    "time_exit": "#C62828",
}
for lbl in label_order:
    for fam in families_order:
        sub = risk_summary.filter((pl.col("label") == lbl) & (pl.col("risk_family") == fam))
        if sub.is_empty():
            continue
        row = sub.row(0, named=True)
        ax.errorbar(
            row["best_sharpe"],
            y_idx,
            xerr=[
                [row["best_sharpe"] - row["best_ci_lo"]],
                [row["best_ci_hi"] - row["best_sharpe"]],
            ],
            fmt="o",
            color=family_colors.get(fam, "#666"),
            ecolor=family_colors.get(fam, "#666"),
            elinewidth=1.6,
            capsize=4,
            markersize=7,
        )
        y_pos.append(y_idx)
        y_labels.append(f"{lbl} · {fam}\n({row['best_overlay']})")
        y_idx += 1

ax.axvline(0, color="#9E9E9E", linestyle="--", linewidth=0.8)
# 显示文字：等权验证夏普（`{ew_val['sharpe']:.2f}`）
ax.axvline(
    ew_val["sharpe"],
    color="#43A047",
    linestyle=":",
    linewidth=1.0,
    label=f"EW validation Sharpe ({ew_val['sharpe']:.2f})",
)
ax.set_yticks(y_pos)
ax.set_yticklabels(y_labels, fontsize=8)
ax.invert_yaxis()
# 显示文字：验证夏普比率
ax.set_xlabel("Validation Sharpe")
# 显示文字：风险叠加敏感性：各标签与规则类型的最佳叠加结果及 95% 置信区间
ax.set_title("Risk-overlay sensitivity — best overlay per (label, family) with 95% CIs")
ax.legend(loc="lower right", fontsize=8, frameon=False)
# 显示文字：风险叠加敏感性的横向图。纵轴从上到下每行对应一组标签与规则类型，点表示其中最佳叠加规则的验证夏普，水平条为其 95% 置信区间。垂直虚线标记零，另一条垂直线标记用于参照的夏普值。这些都是单行的边际区间，只能用来与两个固定参照值比较，不能用于各行之间的配对判断。
show_with_alt(
    fig,
    "Horizontal chart of risk-overlay sensitivity. One row per label and family pair on the "
    "vertical axis, running top to bottom, each showing the best overlay's validation Sharpe as "
    "a point with a horizontal bar for its 95 percent confidence interval. A dashed vertical "
    "line marks zero and a further vertical line marks the reference Sharpe. The intervals are "
    "marginal, one per row, so they place each overlay against those two fixed values and not "
    "against each other.",
)

# %%
# 对每个标签比较叠加规则带来的改善与无叠加基准。
#
# 在整个阶段取 `MAX(sharpe)`，容易让恒定预测胜出。一个预测集若在每折只给同一个数值，根本无法排序，组合在开头建仓一次就再也不替换头寸，几乎不用付成本。在由成本主导的扫描里，这会成为登顶最便宜的路径。下方 `num_trades > 0` 本想防止这种情形，却只查零笔交易，偏偏这里的重要情形还会交易一两次。
#
# 不必由本笔记本另写一遍判断规则：`degenerate_prediction_sql` 与 `resolve_best_backtest_runs` 使用的是同一条件。因此 16 和 17 从未出现这个漏洞，因为它们通过该函数进行选择，而此单元自行编写 SQL。
#
# 在编写这里的说明时，这只是潜在问题，在当时的登记表上尚未触发。各标签的最大值来自实际进行了 900 至 3,165 次交易的模型，排除恒定预测没有改变任何标签的基准。保留该条件是为了候选池变更后依然如此，因为下方 `rescue` 报告的是相对这个基准的差值。
no_overlay_baseline = pl.read_database(
    f"""
        SELECT t.label, MAX(bm.sharpe) AS best_signal_sharpe
        FROM backtest_runs b
        JOIN backtest_metrics bm ON bm.backtest_hash  = b.backtest_hash
        JOIN prediction_sets p   ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t     ON p.training_hash   = t.training_hash
        WHERE b.stage = 'signal' AND p.split = 'validation'
          AND bm.sharpe IS NOT NULL AND (bm.num_trades IS NULL OR bm.num_trades > 0)
          {degenerate_prediction_sql("b.prediction_hash")}
        GROUP BY t.label
        """,
    sqlite3.connect(str(_db)),
).filter(pl.col("label").is_in(label_order))

best_overlay_per_label = (
    risk_df.sort("sharpe", descending=True)
    .group_by("label")
    .head(1)
    .select(
        [
            "label",
            "sharpe",
            "sharpe_ci95_lo",
            "sharpe_ci95_hi",
            "risk_name",
            "max_drawdown",
            "num_trades",
        ]
    )
    .rename({"sharpe": "best_overlay_sharpe"})
)
rescue_table = no_overlay_baseline.join(best_overlay_per_label, on="label", how="inner").sort(
    "label"
)
# 显示文字：风险叠加改善分析（最佳无叠加结果与最佳叠加结果）：
print("Risk-overlay rescue analysis (no-overlay best vs best-overlay):")
print(
    rescue_table.with_columns(rescue=pl.col("best_overlay_sharpe") - pl.col("best_signal_sharpe"))
)

# %% [markdown]
# **如何理解叠加对照。** 每行将一个标签在信号阶段的最佳结果与最佳叠加结果配成一对，两者之差衡量这项叠加规则对该运行链的贡献。
#
# 关注差值。两边共享信号、配置和成本，区分它们的只剩退出规则；只有满足这些条件，才能把变化归因于风险叠加，而不是被叠加规则作用的配置。
#
# 风险叠加改变平仓时点，无法创造信号原本没有的优势；用在亏损配置上，它改变的是亏损方式。之所以配对比较，就是为了避免把一点改善误读成扭亏。

# %% [markdown]
# <a id="6-holdout-closure-with-paired-bootstrap"></a>
#
# ## §6 用配对自助法完成留出评估
#
# 最终在留出期使用的模型未必是验证时入选的模型。以留出期对应的训练窗口重新拟合后，预测可能退化，得分接近常数，没有可交易的排序。此时留出结果生成程序会顺次尝试下一个已训练模型，避免回测一个已无法作出区分的模型。
#
# 因此留出分析需要以实际部署的模型为准，并与*该模型自身*的验证回测比较。接下来做两组配对检验：部署模型相对它自己的验证表现，考察表现能否维持；部署模型相对留出窗口内的等权基准，考察是否跑赢持有整个投资范围。
#
# 两种检验都强调利用共享日期上的配对关系。只从留出夏普中减去验证夏普会丢掉配对，得到一个没有可用区间的差值。

# %% [markdown]
# 此案例恰有一项正式留出回测。如果另有保形加权的同源结果，它是为提高透明度而提供的变体，在此按配置方法排除。下文解析出的单项结果才是正式读数。
#
# 直接解析留出运行，不要求它与验证入选预测共享同一来源链，因为最终部署的可能是备用模型。后续配对检验据此锚定已部署模型，与该模型自己的验证回测比较。

# %%
# 上方正文给出一条不变量：正式留出回测恰好一项。这里实际查询登记表来核实。`ORDER BY created_at ASC LIMIT 1` 取的是*最早*一项，因此若重跑 `19_holdout_backtest` 后登记了第二个留出回测，它会被悄然忽略，本节仍用已过时的结果结束案例。登记表只追加不覆盖，正因如此，取最早值不是适当的并列处理方式。
with sqlite3.connect(str(_db)) as _con:
    _ho_rows = _con.execute(
        """
        SELECT b.backtest_hash, p.training_hash, b.created_at
        FROM backtest_runs b
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        WHERE b.stage IN ('signal','allocation','risk_overlay','holdout')
          AND p.split = 'holdout'
          AND COALESCE(
              json_extract(b.spec_json, '$.strategy.allocation.method'), ''
          ) != 'conformal_weighted'
        ORDER BY b.created_at ASC
        """,
    ).fetchall()
if not _ho_rows:
    msg = (
        f"No canonical holdout backtest registered for {CASE_STUDY}, so §6 has nothing to "
        "close on. `19_holdout_backtest` is what registers it, and it runs after "
        "`18_holdout_predictions` has generated the holdout prediction set."
    )
    raise RuntimeError(msg)
if len(_ho_rows) > 1:
    _listed = ", ".join(f"{h} ({ts})" for h, _, ts in _ho_rows)
    msg = (
        f"{len(_ho_rows)} canonical holdout backtests registered for {CASE_STUDY}: {_listed}. "
        "This section reports one and the registry is append-only, so taking the oldest "
        "would close the case study on a superseded read while the current one sits beside "
        "it. Retire the ones that are not the deployed configuration, or pin the carrier."
    )
    raise RuntimeError(msg)
HO_HASH, _HO_TRAINING, _ = _ho_rows[0]

# 保形同源留出变体（若有登记）仅为透明度而展示。按正式留出运行自身的来源链查询，不按验证期入选结果查询。
with sqlite3.connect(str(_db)) as _con:
    _ho_conformal_row = _con.execute(
        """
        SELECT b.backtest_hash, bm.sharpe
        FROM backtest_runs b
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
        WHERE b.stage IN ('signal','allocation','risk_overlay','holdout')
          AND p.split = 'holdout'
          AND bm.sharpe IS NOT NULL
          AND json_extract(b.spec_json, '$.strategy.allocation.method') = 'conformal_weighted'
          AND p.training_hash = ?
        ORDER BY b.created_at ASC
        LIMIT 1
        """,
        (_HO_TRAINING,),
    ).fetchone()
HO_HASH_CONFORMAL = _ho_conformal_row[0] if _ho_conformal_row else None
HO_SHARPE_CONFORMAL = _ho_conformal_row[1] if _ho_conformal_row else None

# 显示文字：验证期（入选运行链）：`{TOP_HASH}`
print(f"Validation (selected lineage): {TOP_HASH}")
# 显示文字：留出期（正式运行）：`{HO_HASH}`
print(f"Holdout (canonical):           {HO_HASH}")
if HO_HASH_CONFORMAL:
    # 显示文字：留出期（保形同源变体）：`{HO_HASH_CONFORMAL}`（夏普 `{HO_SHARPE_CONFORMAL:+.3f}`；作为正式基准的透明度变体，不用于 §6 的最终评估）
    print(
        f"Holdout (conformal sibling):   {HO_HASH_CONFORMAL} "
        f"(Sharpe {HO_SHARPE_CONFORMAL:+.3f}; transparency variant of "
        "canonical baseline, not used for §6 closure)"
    )

ho_full = load_backtest_metrics(CASE_STUDY, backtest_hash=HO_HASH).row(0, named=True)

with sqlite3.connect(str(_db)) as _con:
    _val_self_row = _con.execute(
        "SELECT benchmark_hash FROM backtest_paired_metrics "
        "WHERE challenger_hash = ? AND benchmark_kind = 'val_rank1_self'",
        (HO_HASH,),
    ).fetchone()
if _val_self_row and _val_self_row[0]:
    val_full = load_backtest_metrics(CASE_STUDY, backtest_hash=_val_self_row[0]).row(0, named=True)
else:
    val_full = full

# %%
# 从 load_paired_metrics 读取验证期到留出期的配对衰减表
val_ho_pair = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="val_rank1_self",
)
if val_ho_pair.is_empty():
    # 显示文字：[警告] 留出运行 `{HO_HASH}` 未登记 val_rank1_self 配对。以下结论来自用当前登记表实际调用生成程序自身的解析逻辑：`_val_rank1_carrier` 遍历固定层级内的候选，寻找具有匹配留出运行的对象，结果一个也没找到；于是 `populate_paired_metrics` 回退，将该层级领先者的预测哈希用作 `prefer_prediction_hash`，而以该哈希为限定条件的 `_holdout_lineage_for` 返回 None。改传实际进入留出评估的预测哈希，同一调用便能解析出 `{HO_HASH}`。差异在于标签：固定条件用的是 fwd_ret_15m，其领先者为 deep_learning/nlinear，夏普 +2.300；18 和 19 实际重训的却是方向变体 fwd_dir_15m 上的 gbm/default_multiclass，夏普 +2.416。没有任何 fwd_ret_15m 候选具有留出结果，因此遍历到末尾仍无匹配。继续执行，验证到留出的衰减记为 NaN。
    print(
        f"[WARN] No val_rank1_self pair registered against holdout {HO_HASH}. "
        "Measured rather than inferred, by calling the producer's own resolution "
        "with this registry: `_val_rank1_carrier` walks the rung-restricted "
        "candidates for one with a matching holdout and finds none, so "
        "`populate_paired_metrics` falls back to the rung leader's prediction "
        "hash as `prefer_prediction_hash`, and `_holdout_lineage_for` pinned on "
        "that hash returns None. Pass the carrier's prediction hash instead and "
        f"the same call resolves {HO_HASH}. What separates them is the label: "
        "the pin is on fwd_ret_15m, where the leader is deep_learning/nlinear at "
        "+2.300, and the carrier that 18 and 19 refit is gbm/default_multiclass "
        "on the fwd_dir_15m variant at +2.416. No fwd_ret_15m candidate has a "
        "holdout, so the walk exhausts. Continuing with NaN val to holdout decay."
    )
    vh = {
        "sharpe_diff": float("nan"),
        "sharpe_diff_ci95_lo": float("nan"),
        "sharpe_diff_ci95_hi": float("nan"),
        "ret_diff": float("nan"),
        "ret_diff_ci95_lo": float("nan"),
        "ret_diff_ci95_hi": float("nan"),
        "max_dd_diff": float("nan"),
        "max_dd_diff_ci95_lo": float("nan"),
        "max_dd_diff_ci95_hi": float("nan"),
        "p_value": float("nan"),
        "prob_challenger_wins": float("nan"),
        "info_ratio": float("nan"),
        "info_ratio_ci95_lo": float("nan"),
        "info_ratio_ci95_hi": float("nan"),
    }
else:
    vh = val_ho_pair.row(0, named=True)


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
        "diff (h−v)": _fmt(diff, ".4f") if diff is not None else "—",
        "diff CI95": f"[{_fmt(lo, '.4f')}, {_fmt(hi, '.4f')}]" if lo is not None else "—",
        "p-value": _fmt(p, ".4f") if p is not None else "—",
    }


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
# 显示文字：验证期 → 留出期，配对自助法估计的衰减（入选运行链与自身比较）：
print("val → holdout paired-bootstrap decay (the selected lineage self):")
print(val_ho_table)
print(f"prob_challenger_wins: {vh['prob_challenger_wins']:.3f}")
# 显示文字：置信区间状态（夏普之差）：`{ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}`
print(f"CI status (Sharpe diff): {ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}")
print()
# 显示文字：注意：验证窗口和留出窗口不重叠（验证期为 2020-07 → 2021-06，留出期为 2021-07 → 2021-12），因此填表程序先将自助抽样的两条夏普序列截到相同的较短长度，再按行号配对。置信区间应解读为抽样结果按索引配对时的夏普差值区间，不能理解为按相同日历日期对齐的重叠。
print(
    "Note: validation and holdout windows are disjoint (validation 2020-07 "
    "→ 2021-06; holdout 2021-07 → 2021-12), so the populator pairs "
    "the bootstrapped Sharpe series by row index after a min-length "
    "truncation. The CI is interpreted as bootstrap-resampled Sharpe "
    "difference under index-paired draws, not as a calendar-aligned overlap."
)

# %%
# 在留出窗口对策略与等权基准作配对比较
ho_vs_ew = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="equal_weight_holdout_side_artifact",
)
if ho_vs_ew.is_empty():
    # 显示文字：[警告] 留出运行 `{HO_HASH}` 未登记 equal_weight_holdout_side_artifact 配对。它与上方的衰减配对使用相同的解析过程，也在同一步失败。留出运行本身包含 420 笔交易与 128 个日收益，缺的是比较，而非策略结果。继续执行，差值记为 NaN。
    print(
        "[WARN] No equal_weight_holdout_side_artifact pair registered against "
        f"holdout {HO_HASH}. Same resolution as the decay pair above, and it "
        "fails at the same step. The holdout itself carries 420 trades and 128 "
        "daily returns, so this is an absent comparison rather than an absent "
        "result. Continuing with NaN diffs."
    )
    he = {
        "sharpe_diff": float("nan"),
        "sharpe_diff_ci95_lo": float("nan"),
        "sharpe_diff_ci95_hi": float("nan"),
        "ret_diff": float("nan"),
        "ret_diff_ci95_lo": float("nan"),
        "ret_diff_ci95_hi": float("nan"),
        "max_dd_diff": float("nan"),
        "max_dd_diff_ci95_lo": float("nan"),
        "max_dd_diff_ci95_hi": float("nan"),
        "p_value": float("nan"),
        "prob_challenger_wins": float("nan"),
        "info_ratio": float("nan"),
        "info_ratio_ci95_lo": float("nan"),
        "info_ratio_ci95_hi": float("nan"),
    }
else:
    he = ho_vs_ew.row(0, named=True)

ew_ho = load_benchmark_metrics(CASE_STUDY, PRIMARY_LABEL, period="holdout")
# 显示文字：留出策略与留出期等权投资范围比较：
print("Holdout strategy vs holdout EW universe:")
# 显示文字：策略夏普：`{ho_full['sharpe']:.3f}`
print(f"  strategy Sharpe:  {ho_full['sharpe']:.3f}")
# 显示文字：等权夏普：`{ew_ho['sharpe']:.3f}`
print(f"  EW Sharpe:        {ew_ho['sharpe']:.3f}")
# 显示文字：夏普差值：`{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}`
print(
    "  diff Sharpe: "
    f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}"
)
print(f"  p_value:                {he['p_value']:.4f}")
print(f"  prob_challenger_wins:   {he['prob_challenger_wins']:.3f}")
# 显示文字：info_ratio（策略相对等权基准的信息比率）：`{_fmt_ci(he['info_ratio'], he['info_ratio_ci95_lo'], he['info_ratio_ci95_hi'])}`
print(
    f"  info_ratio (strategy vs EW): "
    f"{_fmt_ci(he['info_ratio'], he['info_ratio_ci95_lo'], he['info_ratio_ci95_hi'])}"
)
# 显示文字：置信区间状态：`{ci_status(he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}`
print(f"  CI status: {ci_status(he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}")

# %% [markdown]
# **如何读两行配对结果。** 每行都报告一个差值及其区间，如何解读取决于该区间。
#
# 第一行比较实际部署模型的留出期结果与该模型自身的验证期结果。若差值区间完全落在零以下，说明表现下降的幅度超出了重采样能够解释的范围。若区间包含零，说明凭这个窗口的数据无法区分两期表现。这在较短的留出期内很常见，不能据此认定表现得以维持。
#
# 第二行在相同的留出期交易日上比较策略与等权基准。判断策略是否值得运行，要看这项比较。策略即使较验证期退步，也可能跑赢基准；即使维持了验证期水平，也可能落后于基准。
#
# 留出集只在 §1 选定的运行链上评估一次。只要换用另一配置重算其中任一行，哪怕只有一次，这段数据就不再是留出集。


# %% [markdown]
# <a id="7-benchmark-aware-diagnostics"></a>
#
# ## §7 结合基准进行诊断
#
# 第一层通过 `PortfolioAnalysis`，以纳斯达克 100 投资范围的等权基准为参照，报告通用的阿尔法、贝塔与信息比率（IR）。本案例属于股票策略，还可做第二层股票因子归因，即 FF5+MOM 模型及 HAC 标准误。对纳斯达克 100 的美元中性日内策略，这一归因回答的是：经过标准股票风格风险分解后，是否仍有剩余 α？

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
# 显示文字：第一层：入选运行链与验证期纳斯达克 100 等权基准相比较（PortfolioAnalysis）：
print("Layer 1: the selected lineage vs validation EW NASDAQ-100 universe (PortfolioAnalysis):")
print(attr_df)

# %%
# 安慰剂回归：只用等权基准解释收益时，给出剩余 α 和 HAC t 统计量。
import statsmodels.api as sm

X = sm.add_constant(bench_arr)
ols = sm.OLS(strat_arr, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
alpha_daily = ols.params[0]
alpha_t = ols.tvalues[0]
alpha_p = ols.pvalues[0]
beta_ew = ols.params[1]
beta_t = ols.tvalues[1]
print()
# 显示文字：安慰剂回归（HAC，maxlags=5）：
print("Placebo regression (HAC, maxlags=5):")
# 显示文字：α（日度）= `{alpha_daily:.6f}`，α（年化）= `{alpha_daily * PERIODS_PER_YEAR:.4f}`
print(f"  α (daily) = {alpha_daily:.6f}, α (annualized) = {alpha_daily * PERIODS_PER_YEAR:.4f}")
# 显示文字：α 的 t 统计量 = `{alpha_t:.3f}`，p = `{alpha_p:.3f}`
print(f"  α t-stat = {alpha_t:.3f}, p = {alpha_p:.3f}")
print(f"  β        = {beta_ew:.3f}, β t-stat = {beta_t:.3f}")
# 显示文字：置信区间状态（α）：`{('excludes_zero_strong' if alpha_p < 0.05 else 'straddles_zero')}`
print(f"  CI status (α): {'excludes_zero_strong' if alpha_p < 0.05 else 'straddles_zero'}")

# %% [markdown]
# 策略多空两侧持有等额名义价值，因此收益已净掉资本成本。回归使用原始收益，不再减去无风险利率。标准误允许相邻交易日存在相关性。

# %%
strategy_rets = pd.Series(
    strat_arr,
    index=pd.to_datetime(aligned["ts"].to_list()),
    name="strategy",
)
factor_start = str(strategy_rets.index.min().date())
factor_end = str(strategy_rets.index.max().date())
factor_data = load_factor_data(start=factor_start, end=factor_end)
reg = run_factor_regression(
    strategy_rets, factor_data, model="ff5_mom", hac_lags=5, dollar_neutral=True
)

print()
# 显示文字：第二层：FF5+MOM 回归（HAC，美元中性）
print("Layer 2: FF5+MOM regression (HAC, dollar-neutral)")
# 显示文字：观测数：`{reg['n_obs']}`
print(f"  Observations:    {reg['n_obs']}")
# 显示文字：策略夏普：`{reg['strategy_sharpe']:+.3f}`
print(f"  Strategy Sharpe: {reg['strategy_sharpe']:+.3f}")
# 显示文字：残差夏普：`{reg['residual_sharpe']:+.3f}`
print(f"  Residual Sharpe: {reg['residual_sharpe']:+.3f}")
print(f"  R²:              {reg['r_squared']:.3f}")
# 显示文字：年化阿尔法：`{reg['alpha_annualized']:+.4f}`（t=`{reg['alpha_t_stat']:+.2f}`，p=`{reg['alpha_p_value']:.3f}`）
print(
    f"  Alpha (ann.):    {reg['alpha_annualized']:+.4f} "
    f"(t={reg['alpha_t_stat']:+.2f}, p={reg['alpha_p_value']:.3f})"
)
print()
# 显示文字：因子贝塔（p<0.05 的显著结果以 * 标记）：
print("Factor betas (significant at p<0.05 marked *):")
for factor, beta in reg["betas"].items():
    sig = "*" if reg["p_values"][factor] < 0.05 else ""
    print(f"  {factor:8s}: {beta:+.4f}  (t={reg['t_stats'][factor]:+.2f}){sig}")

# %%
# 以分块自助法构建阿尔法和因子贝塔的置信区间
boot = compute_bootstrap_ci(
    strategy_rets,
    factor_data,
    model="ff5_mom",
    n_boot=1000,
    block_size=20,
    dollar_neutral=True,
    seed=42,
)
if boot.get("n_boot", 0) > 0:
    # 显示文字：自助法置信区间（n=`{boot['n_boot']}`，块长为 20 天）：
    print(f"Bootstrap CIs (n={boot['n_boot']}, block=20 days):")
    # 显示文字：年化阿尔法：[`{boot['alpha_ann_lo']:+.4f}`, `{boot['alpha_ann_hi']:+.4f}`]
    print(f"  Alpha (ann.): [{boot['alpha_ann_lo']:+.4f}, {boot['alpha_ann_hi']:+.4f}]")
    for factor in reg["factor_columns"]:
        lo_key, hi_key = f"{factor}_lo", f"{factor}_hi"
        if lo_key in boot:
            print(f"  {factor:8s}: [{boot[lo_key]:+.4f}, {boot[hi_key]:+.4f}]")

# %%
# 滚动因子暴露（63 天窗口，约 3 个月）
rolling = compute_rolling_exposures(
    strategy_rets, factor_data, model="ff5_mom", window=63, dollar_neutral=True
)
fig_roll = plot_rolling_exposures(
    rolling, title="NQ100 Strategy: Rolling Factor Exposures (63-day, FF5+MOM)"
)
# 显示文字：一组折线小图，每个序列一图。首图给出年化阿尔法，其余各图分别给出 FF5+MOM 模型各因子的系数。横轴是日期，绘制 63 天滚动值，零水平设虚线。首图纵轴是 Alpha，其余图纵轴是 Beta。未使用的网格位置被隐藏。
show_with_alt(
    fig_roll,
    "Grid of line panels, one per series: annualized alpha first, then one "
    "coefficient panel for each factor in the FF5+MOM model. Each panel plots the "
    "63-day rolling value against date with a dashed line at zero; the y-axis is "
    "Alpha on the first panel and Beta on the rest. Unused grid slots are hidden.",
)

# %%
# 归因瀑布图
fig_attr = plot_attribution_waterfall(reg, title="NQ100 Strategy: Factor Attribution")
# 显示文字：每个因子一根柱，最右为灰色残差柱。纵轴是对夏普的贡献，零以上为蓝色，以下为红色，各柱标出数值。水平虚线对应策略自身夏普，图例注明其值。
show_with_alt(
    fig_attr,
    "Bar chart with one bar per factor and a grey Residual bar at the right. The "
    "y-axis is Sharpe Contribution, bars are blue above zero and red below, each "
    "carries its value as a label, and a dashed horizontal line marks the strategy's "
    "own Sharpe with its value in the legend.",
)

attr_summary = format_attribution_summary(reg, boot)

# %% [markdown]
# **如何读因子归因。** 回归考察策略收益中有多少能由已知股票因子暴露解释，以及计入这些暴露后还剩下多少收益。
#
# 因子载荷表明，多头减空头的组合构造是否无意间引入了因子倾向。以中性为目标的策略若在某个因子上有很大的载荷，就承担了原本无意承担的风险，策略表现也有一部分来自该因子。
#
# 截距表示因子无法解释的部分。解读截距时要看它的区间。分块自助法不假设各日误差相互独立，因此得到的区间比参数法区间更宽，应以分块自助法区间为准。若截距区间跨零，就意味着因子模型已经吸收了策略产生的全部表现，没有留下可归因于策略本身的部分。
#
# 仅以基准为解释变量的安慰剂回归充当对照。将它与完整的因子回归比较，可以看出有多少结论依赖于更广的因子集，又有多少仅凭市场暴露就能解释。
#
# **每项因子暴露的数值、符号和排序都要从上方的回归输出中读取。** `plot_attribution_waterfall` 按 `beta / sum(|beta|) * (strategy_sharpe - residual_sharpe)` 为每个因子分配夏普贡献，因此图中的柱子与贝塔有两点区别。第一，分配幅度与载荷的绝对值成正比，并非按贝塔乘以该因子自身的夏普比率分配。因此，即使某因子在窗口内的收益为零，只要载荷很大，图上仍会有一根很高的柱子。第二，每当残差夏普高于策略夏普时，因子解释的部分就为负。乘以这个负值会使每根柱子的方向翻转，图上各柱的符号和排序也就与因子载荷相反。该图只展示分解的形态，不应从中引用任何数值。


# %% [markdown]
# <a id="8-strategy-tear-sheet"></a>
#
# ## §8 策略业绩报告
#
# 诊断库直接从磁盘文件生成入选运行链的完整业绩报告，以验证窗口内的纳斯达克 100 等权基准为比较序列。HTML 报告写入 `OUTPUT_DIR`，已由 Git 忽略；读者可在本地重新生成。

# %%
backtest_dir = CASE_DIR / "run_log" / "backtest" / TOP_HASH
ho_dir = CASE_DIR / "run_log" / "backtest" / HO_HASH
ho_has_trades = (ho_dir / "trades.parquet").exists()
# 显示文字：验证期 backtest_dir：`{backtest_dir}`（存在 trades.parquet）
print(f"Validation backtest_dir: {backtest_dir} (trades.parquet present)")
# 显示文字：留出期 backtest_dir：`{ho_dir}`（是否存在 trades.parquet：`{ho_has_trades}`）
print(f"Holdout backtest_dir:    {ho_dir} (trades.parquet present: {ho_has_trades})")
# 显示文字：业绩报告取自验证回测；策略分析按约定以验证运行链生成报告。
print(
    "Tear sheet sourced from validation backtest; the strategy-analysis convention "
    "renders tear sheets from the validation lineage."
)

# generate_tearsheet_from_run_artifacts 需要一维基准收益序列，不接受 DataFrame；这里传入按日聚合的等权基准序列。
bench_series = aligned["benchmark"].to_numpy()

meta = BacktestReportMetadata(
    title="NASDAQ-100 Microstructure — Rank-1 Lineage",
    strategy_name=f"{RANK1_FAMILY}/{RANK1_CONFIG} — {PRIMARY_LABEL}",
    universe=(
        f"{setup['universe']['n_assets']} declared NASDAQ-100 constituents, "
        f"{(setup['decision'].get('cadence_by_label') or {}).get(RANK1_LABEL, setup['decision']['bar_frequency'])} cadence"
    ),
    benchmark_name="NQ100 equal-weight universe (validation window)",
    evaluation_window=f"{aligned['ts'].min()} to {aligned['ts'].max()}",
    calendar=setup["evaluation"]["calendar"],
)

tear_path = OUTPUT_DIR / f"{CASE_STUDY}_tearsheet.html"
html = generate_tearsheet_from_run_artifacts(
    backtest_dir,
    template="risk_manager",
    benchmark=bench_series,
    benchmark_name="EW NQ100 universe (validation)",
    calendar=setup["evaluation"]["calendar"],
    report_metadata=meta,
    output_path=str(tear_path),
)
# 显示文字：业绩报告已写入：`{tear_path}`
print(f"Tear sheet written to: {tear_path}")
# 显示文字：HTML 大小：`{len(html):,}` 字节
print(f"HTML size: {len(html):,} bytes")

# %% [markdown]
# <a id="9-pre-ch20-judgment--handoff"></a>
#
# ## §9 进入第 20 章之前的判断与交接
#
# 本节是向第 20 章显式交接的地方。下列数字严格限定在 nasdaq100_microstructure 案例内部，跨案例比较由第 20 章完成。

# %%
op_profile = compute_operating_profile(lineage, setup)
# `compute_operating_profile` 读取 `evaluation_protocol.rebalance_frequency`，但本案例配置未声明该项，因此在此提供决策频率。
#
# 按标签取值，不读 `decision.bar_frequency`。该键是案例默认值，进入留出评估的配置未必使用主标签，当前确实没有。实际决策频率为 `decision.cadence_by_label[label]`，这也是传给 `resolve_decision_schedule` 的值。对所有 15 分钟标签，两者相同；对 `fwd_ret_60m` 则不同。读取默认值会让报告中的频率变成策略实际交易频率的四倍。
CARRIER_CADENCE = (setup["decision"].get("cadence_by_label") or {}).get(
    RANK1_LABEL, setup["decision"]["bar_frequency"]
)
op_profile = op_profile.with_columns(
    pl.when(pl.col("property") == "Trading cadence")
    .then(pl.lit(CARRIER_CADENCE))
    .otherwise(pl.col("value"))
    .alias("value")
)
# 显示文字：运行概况（nasdaq100_microstructure，验证窗口）：
print("Operating profile (nasdaq100_microstructure, validation window):")
print(op_profile)
print()
# 显示文字：夏普：`{_fmt_ci(val_full['sharpe'], val_full['sharpe_ci95_lo'], val_full['sharpe_ci95_hi'])}`
print(
    f"Sharpe: {_fmt_ci(val_full['sharpe'], val_full['sharpe_ci95_lo'], val_full['sharpe_ci95_hi'])}"
)
# 显示文字：信息比率（相对验证期等权基准）：`{_fmt_ci(getattr(metrics, 'information_ratio', None), None, None)}`
print(f"Info ratio (vs EW val): {_fmt_ci(getattr(metrics, 'information_ratio', None), None, None)}")
# 显示文字：最大回撤：`{val_full['max_drawdown']:.3f}`
print(f"Max drawdown: {val_full['max_drawdown']:.3f}")

# %%
# 评估停止条件（通用门槛，见 §1）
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

# 显示文字：停止条件的判定：
print("Kill-condition gates:")
# 显示文字：[`{fmt_gate(gate1_status)}`] 验证夏普的置信区间下界 ≥ 0：
print(f"  [{fmt_gate(gate1_status)}] Validation Sharpe CI lower bound ≥ 0:")
print(f"      {gate1_evidence}")
# 显示文字：[`{fmt_gate(gate2_status)}`] 留出策略差值的置信区间没有完全落在零以下：
print(f"  [{fmt_gate(gate2_status)}] Holdout strategy CI does not exclude zero negatively:")
print(f"      {gate2_evidence}")

# %% [markdown]
# <a id="what-the-two-gates-establish-and-what-they-cannot"></a>
#
# ### 两项门槛能确定什么，不能确定什么
#
# 上述门槛都表述为确实可能失败的条件。根据现有证据，每条都提出一个有明确答案的问题，并根据区间而非点估计来回答。
#
# 第一条问，验证结果能否在有利的一侧与零区分。如果策略的区间仍含零，连在开发使用的窗口内能赚钱这一点都未能证明。这已经是最低限度的要求，应首先检查。
#
# 第二条问，留出结果是否能在不利一侧与基准区分。它刻意不与第一条完全对称。通过并不能证明策略有效，只表示这个窗口没有证明它失败。留出期只有几个月，未能拒绝原假设是很弱的结论。
#
# 两条门槛都针对 §1 选定的策略，且该策略恰好只在留出集评估一次。若换另一个配置重复检验任何一条，就不能再把这些数据当作留出集。
#
# §5 的成本扫描与风险叠加扫描，每次相对相应运行链只改变一个字段，因此差异可归于被改变的字段。它们不能证明某个绝对水平：如果扫描中的每个单元格都落在零的同一侧，只能说明结论不取决于真实值落在扫描范围的哪个位置。这对稳健性的说明强于对盈利能力的说明。
#
# **本分析未涵盖的范围。** 相比分块自助法重采样的块长，留出窗口较短，因此区间宽度同时反映了这种结构与策略自身的波动。此处不设行业或单仓限制，而投资范围集中在一个行业，生产版本应约束相应暴露。登记结果采用固定每股佣金加逐资产实测半价差的成本模型；扫描则使用简化的单一成本轴，以便同时观察交易频率与成本。

# %% [markdown] tags=["results"]
# <a id="the-gates-on-this-run"></a>
#
# ### 本次运行对两项门槛的判定

# %%
# 显示文字：入选运行链：`{RANK1_FAMILY}`/`{RANK1_CONFIG}`，标签为 `{RANK1_LABEL}`
print(f"Selected lineage: {RANK1_FAMILY}/{RANK1_CONFIG} on {RANK1_LABEL}")
# 显示文字：回测 `{TOP_HASH}`，预测 `{TOP_PHASH}`
print(f"  backtest {TOP_HASH}  prediction {TOP_PHASH}")
# 显示文字：[`{fmt_gate(gate1_status)}`] 验证夏普区间下界不低于零
print(f"[{fmt_gate(gate1_status)}] Validation Sharpe interval lower bound at or above zero")
print(f"    {gate1_evidence}")
# 显示文字：[`{fmt_gate(gate2_status)}`] 留出期相对基准的差值区间未完全落在负侧
print(f"[{fmt_gate(gate2_status)}] Holdout difference from benchmark not negative-excluding")
print(f"    {gate2_evidence}")

# %%
# 策略评估 JSON：在现有模式中增加本笔记本的策略分析字段。
search_ctx = ctx
assessment = {
    "case_study": CASE_STUDY,
    "primary_label": PRIMARY_LABEL,
    "spine_version": "v1",
    "rank1": {
        "family": RANK1_FAMILY,
        "config_name": RANK1_CONFIG,
        "label": RANK1_LABEL,
        "prediction_hash": TOP_PHASH,
        "validation_backtest_hash": TOP_HASH,
        "validation_backtest_hash_cohort_leader": _cohort_leader_hash,
        "holdout_backtest_hash": HO_HASH,
        "holdout_backtest_hash_conformal_sibling": HO_HASH_CONFORMAL,
        "holdout_sharpe_conformal_sibling": (
            float(HO_SHARPE_CONFORMAL) if HO_SHARPE_CONFORMAL is not None else None
        ),
    },
    "cohort_leader_sibling": (
        {
            "cohort_stage": _cohort_stage,
            "cohort_leader_hash": _cohort_leader_hash,
            "cohort_leader_sharpe": (
                float(_cohort_leader_sharpe) if _cohort_leader_sharpe is not None else None
            ),
            "spine_rank1_sharpe": val_full["sharpe"],
            "divergence_reason": (
                "cross_stage_alignment_library_limit: selected stage cohort row absent; "
                f"cascade resolved to family/{_cohort_stage}/{RANK1_LABEL}/{RANK1_FAMILY}"
                if (_cohort_stage and _cohort_stage != _stage_for_rank1)
                else "rank1_is_cohort_stage_match"
            ),
        }
        if _cohort_leader_hash is not None
        else None
    ),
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
        "architecture": "cohort_metrics",
        "cohort_cascade_stage": _cohort_stage,
        "cohort_cascade_fallback_used": (
            _cohort_stage != _stage_for_rank1 if _cohort_stage else None
        ),
        "cohort_leader_hash": _cohort_leader_hash,
        "cohort_leader_sharpe": (
            float(_cohort_leader_sharpe) if _cohort_leader_sharpe is not None else None
        ),
        "k_variants": int(val_full["k_variants"]) if val_full["k_variants"] is not None else None,
        "n_trials_effective_mp": (
            float(val_full.get("n_trials_effective_mp"))
            if val_full.get("n_trials_effective_mp") is not None
            else None
        ),
        "n_trials_effective_er": (
            float(val_full.get("n_trials_effective_er"))
            if val_full.get("n_trials_effective_er") is not None
            else None
        ),
        "dsr_er": val_full.get("dsr_er"),
        "dsr_er_pvalue": val_full.get("dsr_er_pvalue"),
        "dsr_mp": val_full.get("dsr_mp"),
        "dsr_mp_pvalue": val_full.get("dsr_mp_pvalue"),
        "dsr_raw": val_full.get("dsr_raw"),
        "dsr_raw_pvalue": val_full.get("dsr_raw_pvalue"),
        "expected_max_sharpe_er": val_full.get("expected_max_sharpe_er"),
        "expected_max_sharpe_mp": val_full.get("expected_max_sharpe_mp"),
        "expected_max_sharpe_raw": val_full.get("expected_max_sharpe_raw"),
        "min_trl_periods_er": (
            None
            if val_full.get("min_trl_periods_er") in (None, float("inf"))
            else val_full.get("min_trl_periods_er")
        ),
        "pbo": val_full.get("pbo"),
        "pbo_n_combinations": val_full.get("pbo_n_combinations"),
        "pbo_n_folds": val_full.get("pbo_n_folds"),
    },
    "benchmark_relative": {
        "benchmark_name": "equal_weight_universe",
        "benchmark_validation_sharpe": ew_val["sharpe"],
        "benchmark_holdout_sharpe": ew_ho["sharpe"],
        "alpha_annualized_placebo": float(alpha_daily * PERIODS_PER_YEAR),
        "alpha_t_hac": float(alpha_t),
        "beta_to_ew": float(beta_ew),
        "factor_attribution": {
            "status": "applicable",
            "model": "ff5_mom_hac",
            "n_obs": int(reg["n_obs"]),
            "alpha_annualized": float(reg["alpha_annualized"]),
            "alpha_t_hac": float(reg["alpha_t_stat"]),
            "alpha_p_value": float(reg["alpha_p_value"]),
            "residual_sharpe": float(reg["residual_sharpe"]),
            "r_squared": float(reg["r_squared"]),
            "betas": {f: float(b) for f, b in reg["betas"].items()},
            "classification": attr_summary.get("classification"),
        },
    },
    "holdout_decay": {
        "val_hash": TOP_HASH,
        "holdout_hash": HO_HASH,
        "sharpe_diff": vh["sharpe_diff"],
        "sharpe_diff_ci95_lo": vh["sharpe_diff_ci95_lo"],
        "sharpe_diff_ci95_hi": vh["sharpe_diff_ci95_hi"],
        "sharpe_diff_p_value": vh["p_value"],
        "info_ratio": vh["info_ratio"],
        "decay_classification": ci_status(vh["sharpe_diff_ci95_lo"], vh["sharpe_diff_ci95_hi"]),
        "vs_ew_holdout": {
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
    "cost_sensitivity": {
        "grid_shape": {
            "labels": label_order,
            "n_cost_levels": int(cost_curve_per_label["cost_bps"].n_unique()),
            "configs_per_cell": 3,
            "total_rows": int(cost_df.height),
        },
        "per_label": [
            {
                "label": lbl,
                "best_config_at_zero_cost": {
                    "family": cost_curve_per_label.filter(
                        (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                    ).row(0, named=True)["best_family"],
                    "config_name": cost_curve_per_label.filter(
                        (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                    ).row(0, named=True)["best_config"],
                    "sharpe": float(
                        cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                        ).row(0, named=True)["sharpe_max"]
                    ),
                    "ci_lo": float(
                        cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                        ).row(0, named=True)["best_ci_lo"]
                    ),
                    "ci_hi": float(
                        cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                        ).row(0, named=True)["best_ci_hi"]
                    ),
                    "num_trades": float(
                        cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                        ).row(0, named=True)["best_n_trades"]
                    ),
                    "avg_turnover": float(
                        cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                        ).row(0, named=True)["best_avg_turnover"]
                    ),
                },
                "breakeven": {
                    "point_estimate_max_bps": (
                        None
                        if cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("sharpe_max") > 0)
                        ).is_empty()
                        else float(
                            cost_curve_per_label.filter(
                                (pl.col("label") == lbl) & (pl.col("sharpe_max") > 0)
                            )["cost_bps"].max()
                        )
                    ),
                    "ci_aware_max_bps": (
                        None
                        if cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("best_ci_lo") > 0)
                        ).is_empty()
                        else float(
                            cost_curve_per_label.filter(
                                (pl.col("label") == lbl) & (pl.col("best_ci_lo") > 0)
                            )["cost_bps"].max()
                        )
                    ),
                },
            }
            for lbl in label_order
            if not cost_curve_per_label.filter(
                (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
            ).is_empty()
        ],
        "realistic_friction_setup_yaml": dict(setup["costs"]),
    },
    "risk_overlay_sensitivity": {
        "grid_shape": {
            "labels": label_order,
            "n_overlays_per_label": 81,
            "total_rows": int(risk_df.height),
        },
        "best_per_label": [
            {
                "label": row["label"],
                "no_overlay_baseline_sharpe": float(row["best_signal_sharpe"]),
                "best_overlay_name": row["risk_name"],
                "best_overlay_sharpe": float(row["best_overlay_sharpe"]),
                "ci_lo": float(row["sharpe_ci95_lo"]),
                "ci_hi": float(row["sharpe_ci95_hi"]),
                "ci_status": ci_status(row["sharpe_ci95_lo"], row["sharpe_ci95_hi"]),
                "max_drawdown": float(row["max_drawdown"]),
                "num_trades": float(row["num_trades"]),
                "rescue_sharpe_units": float(
                    row["best_overlay_sharpe"] - row["best_signal_sharpe"]
                ),
            }
            for row in rescue_table.to_dicts()
        ],
        "best_overlay_family_per_label": [
            {
                "label": row["label"],
                "risk_family": row["risk_family"],
                "best_overlay": row["best_overlay"],
                "best_sharpe": float(row["best_sharpe"]),
                "ci_lo": float(row["best_ci_lo"]),
                "ci_hi": float(row["best_ci_hi"]),
            }
            for row in risk_summary.to_dicts()
        ],
    },
    "kill_gates": {
        "validation_sharpe_ci_lower_bound_geq_zero": gate_passes(gate1_status),
        "holdout_vs_ew_ci_does_not_exclude_zero_negatively": gate_passes(gate2_status),
    },
    "ch20_handoff": {
        "contributes_to": [
            "Ch20 nb01 — cross-CS the selected lineage Sharpe and holdout-decay aggregation",
            "Ch20 nb04 — cost-survival comparison (cadence × cost grid + overlay rescue)",
            "Ch20 nb05 — regime risk layer (position-level overlays modulate magnitude; do not reverse loss)",
        ],
        "asset_class_label": "long_short_equity_intraday",
        "rebalance_step_bars": setup["labels"]["rebalance_step"][PRIMARY_LABEL],
    },
}
assessment_path = write_strategy_assessment(CASE_STUDY, assessment)
# 显示文字：strategy_assessment.json 已写入：`{assessment_path}`
print(f"strategy_assessment.json written to: {assessment_path}")
