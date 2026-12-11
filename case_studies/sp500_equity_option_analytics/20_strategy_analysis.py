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
# <a id="sp-500-equityoptions-strategy-assessment"></a>
#
# # 标普 500 股票与期权：策略评估
#
# 本笔记本是系列的最后一篇，不生成新的研究结果。我们从等权基准出发，按照各阶段的执行顺序，追踪一个主要标签配置经过仓位配置、固定风险控制和成本敏感性分析的过程，再读取 `18_holdout_predictions` 与 `19_holdout_backtest` 针对这一筛选流程选中配置生成的留出期结果。
#
# **学习目标**
#
# 1. 从登记表中已配置且覆盖完整的行重建当前配置，避免直接使用全表夏普比率最大的行。
# 2. 分别解读各阶段的变化、承受成本的能力、配对风险比较的不确定性以及选择调整。
# 3. 当方法修正改变验证配置，而留出期已经被查看时，区分首次使用留出期与后续重复使用，保证只有首次使用能作为未见证据。
# 4. 撰写发布评估，区分验证期证据和尚未确定的样本外效果。
#
# **对应书中章节：** 第 20 章，第 20.1、20.6 和 20.7 节。
#
# **先修要求：** `14_backtest` 至 `17_costs` 以及这些笔记本修正后的 v3.1 登记记录。本笔记本只读，不训练模型、不运行回测，也不写入登记结果。
#
# **研究总体：** 本案例使用现有成份股名单，而非各历史时点的标普 500 成份股。历史结果描述的是用今天名单回溯得到的股票池，无法据此推断指数成份调整机制下的表现，或未来标普 500 股票池的表现。

# %%
# 中文说明
# 标普 500 股票与期权：修正后的策略评估。
"""S&P 500 Equity+Options: corrected strategy assessment."""

import json
import sqlite3

import matplotlib.pyplot as plt
import polars as pl

# %% [markdown]
# 共用辅助函数从登记产物重建预设的筛选流程及其不确定性，无需重新训练或评估。
# %%
from case_studies.research import Study, open_selection_field
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.utils.backtest_loaders import get_backtest_config
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    set_backtest_costs_bps,
    set_backtest_costs_per_share,
    strategy_view,
)
from case_studies.utils.cv_window import canonical_window
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    load_backtest_fold_metrics,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.registry.specs import training_hash_from_spec
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from case_studies.utils.sweep_config import (
    get_cost_grid_bps,
    get_cost_grid_half_spread_usd,
    get_per_share_commission,
    get_position_risk_controls,
)
from case_studies.utils.uncertainty import (
    compute_cohort_metrics,
    compute_paired_uncertainty,
    load_daily_returns_with_timestamp,
    periods_per_year_from_setup,
)
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY = "sp500_equity_option_analytics"
SEED = 42

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY)
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"
bt_config = get_backtest_config(CASE_STUDY)
# 本阶段使用哪个标签取决于筛选结果，因此在下方解析。`labels.primary` 恰好是胜出者的标签只是巧合：候选集覆盖所有已声明标签，而筛选后的各环节，包括价格窗口、决策计划抽稀以及收益计算约定，都必须按获胜标签确定。
REQUESTED_LABEL = ""
PERIODS_PER_YEAR = periods_per_year_from_setup(CASE_STUDY)
CONFIGURED_COST_BPS = bt_config.commission_bps + bt_config.slippage_bps
set_global_seeds(SEED)

# 显示文字：案例：`{CASE_STUDY}`，模式：只读登记表
print(f"Case study: {CASE_STUDY}; mode: registry read-only")

# %% [markdown]
# <a id="1-reconstruct-the-corrected-configuration"></a>
#
# ## 1. 重建修正后的配置
#
# 筛选流程从主要标签出发，仅让 `setup.yaml` 为仓位配置阶段声明且覆盖完整的基准配置进入下一轮；配置记录仅保留已声明的分配器，风险记录仅保留预先声明的控制规则。历史保形预测记录、其他标签以及用整个验证集的 MAE 校准的规则均不得进入。
#
# 覆盖率按标准验证窗口（``coverage_window="canonical"``）衡量。此登记表的参数扫描早于现行结果期限边界，部分检查点带有几个早于边界的决策日，增加了原始存储天数，却未增加有效建模窗口的覆盖。

# %% [markdown]
# **晋级的配置来自当前生效的候选总体。** 每个总体均不可变，重新拟合会发布替代旧版本的快照；新旧两份仍可读取。读取路径没有过滤已被替换的总体：`case_studies/utils/registry/queries.py` 里连 `supersed` 都没有出现过。若不筛选，已停用的代次会与自己的新版本争夺同一个名额，在下面的流程中看似有许多策略，实则独立策略更少。这里把集合直接传入查询，因为它同时界定排序所依据的完整覆盖门槛，事后过滤查询输出无法达到同样效果。

# %%
# `Study.at` 是只读入口，只需一个根目录，无须激活。这些笔记本通过该入口只读取候选总体，各自的回测另有访问登记库的路径。其他入口最终都会调用 `activate()`，改写整个进程的 `ML4T_OUTPUT_DIR`。在标准层级调用 `open_study` 会转到 `Study.regenerate`，后者要求 `features`、`labels` 和 `run_log` 均为符号链接才会执行。维护者的工作树符合这个条件，干净克隆和 CI 运行均不符合。即使在预览环境中，`CASE_DIR` 也已经是本笔记本解析出的目录，因此用它直接查询，得到的就是本笔记本其余部分所读登记库中的信息。
_study = Study.at(CASE_DIR, case_study=CASE_STUDY, entry_point="20_strategy_analysis")
_members, _population_notes = prediction_members_in_force(_study)
for _note in _population_notes:
    print(_note)
CURRENT_MEMBERS = _members
if CURRENT_MEMBERS is not None:
    # 显示文字：当前生效的候选总体中共有 `{len(CURRENT_MEMBERS):,}` 个预测集
    print(f"{len(CURRENT_MEMBERS):,} prediction sets in the populations in force")

# %%
CANDIDATE_SET_NAME = f"{CASE_STUDY}:holdout-candidates"
# 若已有冻结集就读取，否则按相同方法实时构造。16_risk_management 通过打开研究来写出该集合，而标准重建要求生成目录是符号链接，因此在读者的干净克隆和测试夹具中均会拒绝。发布的运行日志中保存了集合，其他环境则没有。读取冻结集的证据更强，因为集合不可变，不会跟随上游变化。实时推导使用相同规则，却察觉不了上游是否发生变化。程序会打印采用的路径。
#
# 两条路径都经过 `open_selection_field`，这也是第 16 本冻结集合所用的函数。以前分别维护的两份实现并不一致：冻结路径覆盖所有已声明标签，回退路径只覆盖一个。读者最终选中的配置，竟会取决于登记库是否有 `candidate_sets` 表。
FIELD = open_selection_field(
    _study,
    case_study=CASE_STUDY,
    name=CANDIDATE_SET_NAME,
    prediction_hashes=CURRENT_MEMBERS,
    resolve_best_backtest_runs=resolve_best_backtest_runs,
)
CANDIDATES = FIELD.candidate_set
FIELD_HASHES = list(FIELD.members)
# 候选集决定哪些回测有资格入选，解析器决定实际选中哪一个。`SelectionField` 通过 `best_validation_sharpe` 同时回答两者；该方法只按保存的夏普比率排序，以哈希打破平局。它不会在候选共同拥有的时间戳上重新排序，不因资不抵债剔除，也不限制标签或股票池。在当前登记表中，两种方法选中同一回测，但数值不同：保存值是 2.6087，而在所有候选都有估值的交易日上是 2.6329。原因是有个保形分配器在预热期空仓，收益记为严格的零。`18_holdout_predictions` 和 `19_holdout_backtest` 实际调用的是解析器，因此本页必须报告解析器的结果。
CARRIER = resolve_solvent_carrier(CASE_STUDY, admitted=frozenset(FIELD_HASHES))
SELECTED = _study.results.open(CARRIER["val_backtest_hash"])
FIELD_NAME = f"frozen candidate set {CANDIDATES.hash}" if CANDIDATES is not None else "live ranking"
SELECTION_SOURCE = FIELD.source

# 筛选后的各阶段按胜出者的标签运行。若显式传入 LABEL，就表示要求改用指定标签；它必须与选中标签一致，否则分析将基于筛选结果未指定的收益约定。
LABEL = CARRIER["label"]
if REQUESTED_LABEL and REQUESTED_LABEL != LABEL:
    raise RuntimeError(
        f"LABEL={REQUESTED_LABEL!r} was requested but the selection carried forward is "
        f"{SELECTED.hash} on {LABEL!r}. Running the analysis under another "
        "label's contract would report a different strategy from the one selected."
    )
# 显示文字：所选配置使用的标签：`{LABEL}`
print(f"Label carried by the selection: {LABEL}")
# 显示文字：筛选结果读取自 `{SELECTION_SOURCE}`
print(f"Selection read from the {SELECTION_SOURCE}")

_why = SELECTED.completeness()
if _why is not None:
    raise RuntimeError(
        f"the selected validation backtest {SELECTED.hash} is incomplete: {_why}. "
        f"It was chosen from the {SELECTION_SOURCE}."
    )
if SELECTED.execution_tier != "canonical":
    raise RuntimeError(f"the selected validation backtest {SELECTED.hash} is not canonical")

# 下文所有比较直接从冻结集提取，不再另行查询，保证评判范围就是当初用来选择的范围。夏普比率存储于 `backtest_metrics` 而非运行记录，因此在这里统一连接一次。`members` 是由哈希组成的元组，没有直接携带结果，这里按哈希分别打开一次。
_member_hashes = list(FIELD_HASHES)
with sqlite3.connect(REGISTRY_DB) as db:
    _member_metrics = dict(
        db.execute(
            "SELECT backtest_hash, sharpe FROM backtest_metrics WHERE backtest_hash IN "
            f"({','.join('?' for _ in _member_hashes)})",
            _member_hashes,
        ).fetchall()
    )
_candidate_rows = []
for _member_hash in _member_hashes:
    _member = _study.results.open(_member_hash)
    _spec = _member.spec()
    _view = strategy_view(_spec)
    _candidate_rows.append(
        {
            "backtest_hash": _member.hash,
            "prediction_hash": _member.registry_record()["prediction_hash"],
            "spec_json": json.dumps(_spec),
            "sharpe": _member_metrics.get(_member.hash),
            "allocator": (_view.get("allocation") or {}).get("method", "equal_weight"),
            "top_k": (_view.get("signal") or {}).get("top_k"),
            "risk": (_view.get("risk") or {}).get("name"),
        }
    )
candidate_frame = pl.DataFrame(_candidate_rows)
if candidate_frame.filter(pl.col("sharpe").is_null()).height:
    raise RuntimeError("a frozen candidate carries no registered Sharpe")

strategy_carrier = candidate_frame.filter(pl.col("backtest_hash") == SELECTED.hash).row(
    0, named=True
)
# 取出冻结集中的等权记录，作为所选配置的起点。从同一集合获取，能让基准与后续配置沿革采用冻结时同一套资格条件。
baseline_pool = candidate_frame.filter(
    (pl.col("allocator") == "equal_weight") & pl.col("risk").is_null()
)
# 同一运行有两个数字，不能混用。`val_sharpe` 是选择所依据的指标：候选集中有一个保形分配器在预热期保持空仓，并将收益记为严格的零，因此在所有候选均能估值的交易日上重新排序。`sharpe` 是 `backtest_metrics` 保存的数值，基于该次运行自身的时间范围计算。下面同一张表内的差异均用存储列比较；用这一列的两个值作差有意义，把其中一个值与筛选指标作差则没有可比性。因此并列打印两者。
# 显示文字：`{FIELD_NAME}`：共 `{len(FIELD_HASHES)}` 个成员（`{baseline_pool.height}` 个等权基准），选中 `{SELECTED.hash}`；在所有候选都能估值的交易日上，验证夏普比率为 `{CARRIER['val_sharpe']:.3f}`（按自身时间范围登记的数值为 `{strategy_carrier['sharpe']:.3f}`）
print(
    f"{FIELD_NAME}: {len(FIELD_HASHES)} members "
    f"({baseline_pool.height} equal-weight baselines), selected {SELECTED.hash} "
    f"at validation Sharpe {CARRIER['val_sharpe']:.3f} over the sessions every candidate "
    f"prices ({strategy_carrier['sharpe']:.3f} as registered over its own span)"
)

# %% [markdown]
# 标准分折边界已考虑五个交易日的结果期限，保证最后一个验证日所作决策的五日收益在留出期开始前可以观察到。登记表的扫描发生在采用该边界之前，因此最后一个验证折一直伸到留出期起点，并带有约一个预测期限的尾部决策，其结果要到留出期内才能获知。下方打印由此剔除了多少个决策和收益日；后续全部只读标准范围，从而隔离留出期与筛选。

# %%
validation_window = canonical_window(CASE_STUDY, LABEL, split="validation")
if validation_window is None:
    raise RuntimeError(f"No canonical validation window derivable for {LABEL}")


def to_canonical_window(frame: pl.DataFrame | None) -> pl.DataFrame | None:
    # 中文说明
    # 将带时间戳的产物截取到标准验证窗口。
    """Cut a timestamped artifact to the canonical validation window."""
    if frame is None:
        return None
    return frame.filter(
        pl.col("timestamp").cast(pl.Date).is_between(validation_window[0], validation_window[1])
    )


def canonical_daily_returns(backtest_hash: str) -> pl.DataFrame | None:
    # 中文说明
    # 读取某次回测已登记的日收益，并截取到标准窗口。
    """Registered daily returns for one backtest, cut to the canonical window."""
    return to_canonical_window(load_daily_returns_with_timestamp(CASE_STUDY, backtest_hash))


registered_predictions = read_predictions(CASE_STUDY, strategy_carrier["prediction_hash"])
carrier_predictions = to_canonical_window(registered_predictions)
if carrier_predictions.is_empty():
    raise RuntimeError("The selected strategy has no decisions in the canonical validation window")
latest_decision = carrier_predictions["timestamp"].max()
latest_decision_date = (
    latest_decision.date() if hasattr(latest_decision, "date") else latest_decision
)
registered_returns = load_daily_returns_with_timestamp(
    CASE_STUDY, strategy_carrier["backtest_hash"]
)
if registered_returns is None:
    raise RuntimeError("The selected strategy has no registered daily-return artifact")
carrier_returns = to_canonical_window(registered_returns)
# 应在尚未按边界截取的数据框上测量。若先截取，再拿最小和最大日期与窗口比较，只可能发现覆盖不足，永远发现不了越界；超出封存边界的登记产物就会被误报为完全吻合。
registered_dates = registered_returns["timestamp"].cast(pl.Date)
if registered_dates.is_empty():
    raise RuntimeError("The selected strategy's registered daily-return artifact is empty")
registered_window = (registered_dates.min(), registered_dates.max())
if registered_window[0] > validation_window[0] or registered_window[1] < validation_window[1]:
    raise RuntimeError(
        "The registered selected strategy does not cover the canonical validation window: "
        f"registered={registered_window}, canonical={validation_window}"
    )
dropped = len(registered_predictions) - len(carrier_predictions)
dropped_returns = len(registered_returns) - len(carrier_returns)
# 显示文字：标准验证窗口：`{validation_window[0]}` 至 `{validation_window[1]}`；配置中最晚的决策日：`{latest_decision_date}`；剔除窗口之后的决策数：`{dropped}`；剔除窗口之后的收益日数：`{dropped_returns}`
print(
    f"Canonical validation window: {validation_window[0]} to {validation_window[1]}; "
    f"configuration latest decision: {latest_decision_date}; "
    f"decisions dropped past the window: {dropped}; "
    f"return days dropped past the window: {dropped_returns}"
)

# %%
fixed_controls = get_position_risk_controls(CASE_STUDY)
risk_plans = []
# 当前候选池已纳入风险控制层，因此所选配置本身可能带有控制层。以下各项比较都应以叠加规则之前的策略为基准。若把带控制层的配置当成它自己的基准，所报配对改善将严格等于零，读者也就看不到单纯仓位配置阶段的结果。
#
# 在冻结集中查找父配置，不能简单从配置中去掉风险块后重建。这样做无法复现父配置，因为两条记录还具有不同的 `chapter` 标签，用来标识登记阶段；该标签也参与回测身份计算，重建的哈希并无对应行。真正的父配置是同一冻结集内使用同一预测、同一分配器及相同集中度，却没有叠加风险规则的成员。
CARRIER_SPEC = json.loads(strategy_carrier["spec_json"])


def _un_overlaid_parents(frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 取 ``frame`` 中与此配置使用同一策略、尚未叠加风险规则的行。
    """Rows in ``frame`` that are this configuration's strategy without the overlay."""
    return frame.filter(
        (pl.col("prediction_hash") == strategy_carrier["prediction_hash"])
        & (pl.col("allocator") == strategy_carrier["allocator"])
        & (pl.col("top_k") == strategy_carrier["top_k"])
        & pl.col("risk").is_null()
    )


# 优先在候选集中查找，因为参与过竞争的父配置是恰当的比较对象。不过，父配置是选中配置自身的属性：16_risk_management 正是在它之上叠加风险规则。因此，当候选集不含父配置时，就直接查询登记表。候选集比登记范围窄时，两者会不同：缩减的扫描可登记带风险规则的版本，却把对应的不带规则版本留在合格集合之外。如果强制要求父配置也在集合内，即使基准确实完整存在，也会拒绝评估规则的效果。
no_overlay_rows = _un_overlaid_parents(candidate_frame)
PARENT_SOURCE = "the frozen field"
if no_overlay_rows.height != 1:
    with sqlite3.connect(REGISTRY_DB) as db:
        _sibling_rows = db.execute(
            """
            SELECT b.backtest_hash, b.prediction_hash, b.spec_json, m.sharpe
            FROM backtest_runs b JOIN backtest_metrics m USING(backtest_hash)
            WHERE b.prediction_hash = ? AND m.sharpe IS NOT NULL
            """,
            (strategy_carrier["prediction_hash"],),
        ).fetchall()
    _siblings = pl.DataFrame(
        [
            {
                "backtest_hash": h,
                "prediction_hash": ph,
                "spec_json": sj,
                "sharpe": sharpe,
                "allocator": (strategy_view(json.loads(sj)).get("allocation") or {}).get(
                    "method", "equal_weight"
                ),
                "top_k": (strategy_view(json.loads(sj)).get("signal") or {}).get("top_k"),
                "risk": (strategy_view(json.loads(sj)).get("risk") or {}).get("name"),
            }
            for h, ph, sj, sharpe in _sibling_rows
        ]
    )
    no_overlay_rows = _un_overlaid_parents(_siblings) if _siblings.height else _siblings
    PARENT_SOURCE = "the registry, outside the eligible field"
if no_overlay_rows.height != 1:
    raise RuntimeError(
        f"the selected configuration {strategy_carrier['backtest_hash']} has {no_overlay_rows.height} "
        "un-overlaid parents, not one, in the frozen field or in the registry, so its overlay "
        "cannot be scored against the strategy it was laid over"
    )
NO_OVERLAY = no_overlay_rows.row(0, named=True)
NO_OVERLAY_HASH = NO_OVERLAY["backtest_hash"]
if strategy_carrier["risk"] is None and strategy_carrier["backtest_hash"] != NO_OVERLAY_HASH:
    raise RuntimeError(
        "the selected configuration declares no overlay, so it must be its own un-overlaid parent; got "
        f"{NO_OVERLAY_HASH} against {strategy_carrier['backtest_hash']}"
    )
# 显示文字：未叠加风险规则的父配置 `{NO_OVERLAY_HASH}`，来源 `{PARENT_SOURCE}`，验证夏普比率 `{NO_OVERLAY['sharpe']:.3f}`
# 显示文字：；所选配置添加 `{strategy_carrier['risk']}`，夏普比率变化 `{strategy_carrier['sharpe'] - NO_OVERLAY['sharpe']:+.3f}`
# 显示文字：（即所选配置本身，无风险控制层入选）
print(
    f"Un-overlaid parent {NO_OVERLAY_HASH} from {PARENT_SOURCE} "
    f"at validation Sharpe {NO_OVERLAY['sharpe']:.3f}"
    + (
        f"; the selected configuration adds {strategy_carrier['risk']} for "
        f"{strategy_carrier['sharpe'] - NO_OVERLAY['sharpe']:+.3f}"
        if strategy_carrier["risk"]
        else " (the selected configuration itself - no overlay was chosen)"
    )
)

# 需要两套基准，因为两个敏感性分析面登记时使用的是两种不同策略。本笔记本复现二者的原始身份，无须重新计算。
#
# `risk_base` 是无风险控制层的父配置：`16_risk_management` 在其上分别叠加各项控制，因此每个变体仅在持仓规则上有差异。`cost_base` 则是所选配置本身：`17_costs` 对经过风险阶段后留下的策略做压力测试，包括已选中的控制层。从同一份配置生成两组计划，会导致两组哈希都无法复现。
risk_base = json.loads(NO_OVERLAY["spec_json"])
cost_base = CARRIER_SPEC
base_spec = risk_base
execution = base_spec["backtest_config"]["execution"]
metadata = base_spec["backtest_config"]["metadata"]
stops = base_spec["backtest_config"]["stops"]
# 交易频率从所选标签读取。此处检验的是同一根价格柱内的信息使用情况，由执行模式、成交时点及止损滞后决定，多久决策一次是另一项声明。所有标签使用相同时间网格时，固定为每周一次没有问题；现在每个标签可自行声明频率，合规胜出的 10 日标签每两周决策一次，固定每周会让程序在这里错误中止。
EXPECTED_CADENCE = bt_config.cadence_for(LABEL)
if (
    execution["execution_mode"] != "next_bar"
    or execution["execution_price"] != "open"
    or metadata["cadence"] != EXPECTED_CADENCE
    or metadata["fill_timing"] != "MONDAY_OPEN"
    or stops["trail_stop_timing"] != "lagged"
):
    raise RuntimeError(
        "Selected-configuration execution or stop timing permits same-bar information use, or its cadence "
        f"{metadata['cadence']!r} is not the {EXPECTED_CADENCE!r} that {LABEL} declares"
    )
for control in fixed_controls:
    spec = clone_backtest_spec(base_spec)
    spec["chapter"] = "ch19"
    rule = {"type": control["type"]}
    if control["type"] == "time_exit":
        rule["bars"] = control["bars"]
    else:
        rule["threshold"] = control["threshold"]
    spec["strategy"]["risk"] = {
        "name": control["name"],
        "position_rules": [rule],
    }
    risk_plans.append(
        {
            "risk_name": control["name"],
            "risk_type": control["type"],
            "backtest_hash": backtest_hash_from_parts(strategy_carrier["prediction_hash"], spec),
        }
    )

# %% [markdown]
# 只接受计划中明确列出的哈希，防止停用规则或根据验证集调过的规则混入固定风险控制的比较。

# %%
risk_hashes = [plan["backtest_hash"] for plan in risk_plans]
with sqlite3.connect(REGISTRY_DB) as db:
    risk_metrics = pl.read_database(
        f"""
        SELECT b.backtest_hash, b.prediction_hash, b.stage,
               bm.sharpe, bm.sharpe_ci95_lo, bm.sharpe_ci95_hi,
               bm.max_drawdown, bm.cagr, bm.total_return
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        WHERE b.backtest_hash IN ({",".join("?" for _ in risk_hashes)})
        """,
        connection=db,
        execute_options={"parameters": risk_hashes},
    )
# 读取结果为空时，返回的连接键为 null 类型，因此连接会抛出 SchemaError，下方的行数检查也就来不及报告实际缺少哪些记录。
risk_metrics = risk_metrics.with_columns(pl.col("backtest_hash").cast(pl.String))
risk_surface = pl.DataFrame(risk_plans).join(risk_metrics, on="backtest_hash", how="inner")
# 这项检查只按原定方向执行：计划外的配置一律不能进入比较。反向要求每个已声明控制都有登记行，只有完整扫描才可能满足。`16_risk_management` 仅登记实际运行的控制，缩减运行的清单较短。因此声明的数量取决于配置，登记的数量取决于本次运行；本笔记本报告的是实际运行。
_planned = {plan["backtest_hash"] for plan in risk_plans}
with sqlite3.connect(REGISTRY_DB) as db:
    _registered = {
        row[0]
        for row in db.execute(
            "SELECT backtest_hash FROM backtest_runs "
            "WHERE prediction_hash = ? AND stage = 'risk_overlay'",
            (strategy_carrier["prediction_hash"],),
        )
    }
_unplanned = _registered - _planned
if _unplanned:
    raise RuntimeError(
        f"{len(_unplanned)} risk-overlay row(s) on configuration "
        f"{strategy_carrier['prediction_hash']} are not among the declared controls: "
        + ", ".join(sorted(_unplanned)[:5])
        + ". A rule that is not declared in config/setup.yaml cannot enter this surface."
    )
if risk_surface.is_empty():
    raise RuntimeError(
        f"no declared risk control is registered for configuration "
        f"{strategy_carrier['prediction_hash']}, so there is no risk surface to report"
    )
if len(risk_surface) != len(risk_plans):
    # 显示文字：此配置已登记 `{len(risk_surface)}` 项风险控制，声明总数为 `{len(risk_plans)}`；下文只评估已登记者，其余无法据此判断
    print(
        f"{len(risk_surface)} of {len(risk_plans)} declared risk controls are registered for "
        "this configuration; the surface below covers those and says nothing about the rest"
    )
if risk_surface.filter(pl.col("stage") != "risk_overlay").height:
    raise RuntimeError("A corrected risk hash has the wrong registry stage")
no_overlay = {
    "risk_name": "No overlay",
    "risk_type": "none",
    "backtest_hash": NO_OVERLAY_HASH,
    "prediction_hash": strategy_carrier["prediction_hash"],
    "sharpe": NO_OVERLAY["sharpe"],
}
risk_candidates = pl.concat([risk_surface, pl.DataFrame([no_overlay])], how="diagonal_relaxed")
risk_leader = risk_candidates.sort("sharpe", descending=True).row(0, named=True)

# %% [markdown]
# 等权起点与仓位配置的沿革来自同一候选池，因此使用相同的合格条件。若单独查询，会再次套用原始存储天数的门槛，导致这一配置沿革的预测遭剔除，尽管它在标准窗口内已满足覆盖要求。

# %%
carrier_baselines = baseline_pool.filter(
    pl.col("prediction_hash") == strategy_carrier["prediction_hash"]
)
# 等权起点是流程的第一步，取决于实际运行。14_backtest 只为实际扫描的各个预测及入场方案登记基准，缩减的扫描登记得更少。若某配置的预测没有相应基准，流程就从仓位配置阶段开始，忠实反映实际测过什么。无需因为某一步从未运行，就拒绝报告余下结果。
baseline_row = (
    carrier_baselines.sort("sharpe", descending=True).row(0, named=True)
    if not carrier_baselines.is_empty()
    else None
)
if baseline_row is None:
    # 显示文字：所选预测 `{strategy_carrier['prediction_hash']}` 没有登记等权基准，因此下方流程从仓位配置开始，无法列出等权对照
    print(
        f"No equal-weight baseline was registered for selected prediction "
        f"{strategy_carrier['prediction_hash']}, so the funnel below starts at the allocation "
        "step and no equal-weight comparison is shown"
    )

# %% [markdown]
# 图中可见的路径保留等权起点、风险控制前夏普比率最高的策略，以及确实改善验证表现时的风险控制决策。

# %%
carrier_rows = (
    [
        {
            "stage": "Equal weight",
            "backtest_hash": baseline_row["backtest_hash"],
            "sharpe": baseline_row["sharpe"],
        }
    ]
    if baseline_row is not None
    else []
)
# 仓位配置阶段应取未叠加风险规则的父配置。若所选配置已经带有风险规则，两者不同；若此处直接使用带规则的配置，规则效果会提前计入仓位配置阶段，而风险阶段看起来毫无增益。
if baseline_row is None or baseline_row["backtest_hash"] != NO_OVERLAY_HASH:
    carrier_rows.append(
        {
            "stage": strategy_carrier["allocator"],
            "backtest_hash": NO_OVERLAY_HASH,
            "sharpe": NO_OVERLAY["sharpe"],
        }
    )
if risk_leader["backtest_hash"] != NO_OVERLAY_HASH:
    carrier_rows.append(
        {
            "stage": risk_leader["risk_name"],
            "backtest_hash": risk_leader["backtest_hash"],
            "sharpe": risk_leader["sharpe"],
        }
    )
carrier = pl.DataFrame(carrier_rows)

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    carrier_metrics = pl.read_database(
        f"""
        SELECT backtest_hash, sharpe_ci95_lo, sharpe_ci95_hi, max_drawdown
        FROM backtest_metrics
        WHERE backtest_hash IN ({",".join("?" for _ in carrier["backtest_hash"])})
        """,
        connection=db,
        execute_options={"parameters": carrier["backtest_hash"].to_list()},
    )
carrier = carrier.join(carrier_metrics, on="backtest_hash", how="left")

with sqlite3.connect(REGISTRY_DB) as db:
    carrier_identity = db.execute(
        """
        SELECT t.family, t.config_name
        FROM prediction_sets p
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE p.prediction_hash = ? AND p.split = 'validation'
        """,
        (strategy_carrier["prediction_hash"],),
    ).fetchone()
if carrier_identity is None:
    msg = (
        f"No validation training_runs row for selected prediction "
        f"{strategy_carrier['prediction_hash']}. The registry is missing the "
        f"training run this prediction was registered under."
    )
    raise RuntimeError(msg)
carrier_family, carrier_config = carrier_identity

# 显示文字：所选配置：预测=`{strategy_carrier['prediction_hash']}`；模型=`{carrier_family}`/`{carrier_config}`；分配器=`{strategy_carrier['allocator']}`；top_k=`{strategy_carrier['top_k']}`；风险控制=`{risk_leader['risk_name']}`
print(
    f"Selected configuration: prediction={strategy_carrier['prediction_hash']}; "
    f"model={carrier_family}/{carrier_config}; "
    f"allocator={strategy_carrier['allocator']}; top_k={strategy_carrier['top_k']}; "
    f"risk={risk_leader['risk_name']}"
)
# 显示文字：各阶段的验证夏普比率：
print(
    "Validation Sharpe by stage: "
    + " -> ".join(
        f"{stage} {sharpe:.3f}"
        for stage, sharpe in zip(
            carrier["stage"].to_list(), carrier["sharpe"].to_list(), strict=True
        )
    )
)
carrier

# %% [markdown]
# 上方输出给出修正后的主要标签配置以及各筛选阶段的夏普比率。请从实际输出读取模型、分配器与风险规则。资格取决于对标准窗口的覆盖，真正进入下一阶段的是修正后筛出的配置，不能将它写死在说明里。

# %%
fig_stage, ax_stage = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
x = list(range(len(carrier)))
points = carrier["sharpe"].to_list()
lower = carrier["sharpe_ci95_lo"].to_list()
upper = carrier["sharpe_ci95_hi"].to_list()
ax_stage.errorbar(
    x,
    points,
    yerr=[
        [point - lo for point, lo in zip(points, lower, strict=True)],
        [hi - point for point, hi in zip(points, upper, strict=True)],
    ],
    marker="o",
    color=COLORS["blue"],
    ecolor=COLORS["slate"],
    capsize=4,
    linewidth=2,
)
ax_stage.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=1)


_ACRONYMS = {"mvo", "hrp", "gbm", "sdf", "sae", "ipca", "lstm"}


def as_label(name: str) -> str:
    # 中文说明
    # 将登记标识转换为图中坐标轴或标题的可读文本。
    """Registry identifier rendered for a chart axis or title."""
    words = []
    for word in name.replace("_", " ").split():
        if word.lower() in _ACRONYMS:
            words.append(word.upper())
        elif word.endswith("pct") and word[:-3].isdigit():
            words.append(f"{word[:-3]}%")
        else:
            words.append(word.capitalize())
    return " ".join(words)


ax_stage.set_xticks(x, [as_label(stage) for stage in carrier["stage"].to_list()])
# 显示文字：验证期年化夏普比率
ax_stage.set_ylabel("Annualized validation Sharpe")
# 显示文字：各筛选阶段的验证夏普比率
# 显示文字：验证期 2019–2020 年；单边 `{CONFIGURED_COST_BPS:.1f}` 个基点；95% 分块自助法区间
add_message_title(
    ax_stage,
    "Validation Sharpe at each stage of the funnel",
    f"Validation 2019-2020; {CONFIGURED_COST_BPS:.1f} bps/side; 95% block-bootstrap intervals",
)
# 显示文字：各阶段的验证期年化夏普比率。每阶段一个标记，按顺序连线，各自附有 95% 分块自助法区间，虚线表示零值。
show_with_alt(
    fig_stage,
    "Annualized validation Sharpe at each stage of the selection funnel, one marker per stage "
    "joined in order, each with its 95% block-bootstrap interval, against a dashed line at zero.",
)

# %% [markdown]
# <a id="2-cost-survival-on-the-strategy-the-case-study-selected"></a>
#
# ## 2. 所选策略能够承受多高的成本
#
# 成本敏感性针对所选配置本身测量，包括入选的风险控制层。因为这才是 `17_costs` 压力测试的对象，也是案例准备发布的策略。若换成未叠加风险控制的父配置，就会报告另一套无人提议交易的策略所承受的摩擦。
#
# 只使用确切的计划哈希，以阻止其他配置沿革和已移除的分配器进入成本曲线。

# %%
cost_plans = []
for cost_bps in get_cost_grid_bps(CASE_STUDY):
    spec = set_backtest_costs_bps(
        clone_backtest_spec(cost_base),
        commission_bps=cost_bps / 2,
        slippage_bps=cost_bps / 2,
    )
    spec["chapter"] = "ch18"
    cost_plans.append(
        {
            "regime": "bps",
            "cost_value": float(cost_bps),
            "backtest_hash": backtest_hash_from_parts(strategy_carrier["prediction_hash"], spec),
        }
    )

# %% [markdown]
# 按每股费用计的配套检验使用同一配置，只改变成本计量约定。

# %%
for half_spread in get_cost_grid_half_spread_usd(CASE_STUDY):
    spec = set_backtest_costs_per_share(
        clone_backtest_spec(cost_base),
        per_share=get_per_share_commission(CASE_STUDY),
        default_half_spread_usd=half_spread,
    )
    spec["chapter"] = "ch18"
    cost_plans.append(
        {
            "regime": "per_share",
            "cost_value": float(half_spread),
            "backtest_hash": backtest_hash_from_parts(strategy_carrier["prediction_hash"], spec),
        }
    )

# %%
cost_hashes = [plan["backtest_hash"] for plan in cost_plans]
with sqlite3.connect(REGISTRY_DB) as db:
    cost_metrics = pl.read_database(
        f"""
        SELECT b.backtest_hash, b.stage, bm.sharpe,
               bm.sharpe_ci95_lo, bm.sharpe_ci95_hi
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        WHERE b.backtest_hash IN ({",".join("?" for _ in cost_hashes)})
        """,
        connection=db,
        execute_options={"parameters": cost_hashes},
    )
cost_metrics = cost_metrics.with_columns(pl.col("backtest_hash").cast(pl.String))
cost_surface = pl.DataFrame(cost_plans).join(cost_metrics, on="backtest_hash", how="inner")
# 检验方向与上面的风险控制面一致：计划之外的配置不得进入，声明的网格取决于配置，登记了哪些点则取决于实际运行。
_planned_costs = {plan["backtest_hash"] for plan in cost_plans}
with sqlite3.connect(REGISTRY_DB) as db:
    _registered_costs = {
        row[0]
        for row in db.execute(
            "SELECT backtest_hash FROM backtest_runs "
            "WHERE prediction_hash = ? AND stage = 'cost_sensitivity'",
            (strategy_carrier["prediction_hash"],),
        )
    }
_unplanned_costs = _registered_costs - _planned_costs
if _unplanned_costs:
    raise RuntimeError(
        f"{len(_unplanned_costs)} cost row(s) on configuration "
        f"{strategy_carrier['prediction_hash']} are not on the declared cost grid: "
        + ", ".join(sorted(_unplanned_costs)[:5])
    )
if cost_surface.is_empty():
    raise RuntimeError(
        f"no declared cost level is registered for configuration "
        f"{strategy_carrier['prediction_hash']}, so there is no cost surface to report"
    )
if len(cost_surface) != len(cost_plans):
    # 显示文字：此配置已登记 `{len(cost_surface)}` 档成本，声明总数为 `{len(cost_plans)}`；下文仅覆盖这些档位，其余无法据此判断
    print(
        f"{len(cost_surface)} of {len(cost_plans)} declared cost levels are registered for this "
        "configuration; the surface below covers those and says nothing about the rest"
    )
if cost_surface.filter(pl.col("stage") != "cost_sensitivity").height:
    raise RuntimeError("A corrected cost hash has the wrong registry stage")

# %%
bps = cost_surface.filter(pl.col("regime") == "bps").sort("cost_value")


def first_zero_cost(column: str) -> float | None:
    # 中文说明
    # 返回 `column` 达到零的最低网格成本；若整个网格均未达到，则返回 None。
    """Lowest grid cost at which `column` reaches zero, or None if it never does."""
    reached = bps.filter(pl.col(column) <= 0)
    return reached["cost_value"].min() if reached.height else None


first_crossing = first_zero_cost("sharpe_ci95_lo")
point_crossing = first_zero_cost("sharpe")
max_bps = bps["cost_value"].max()

fig_cost, ax_cost = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
ax_cost.plot(
    bps["cost_value"],
    bps["sharpe"],
    marker="o",
    color=COLORS["blue"],
    linewidth=2,
)
ax_cost.fill_between(
    bps["cost_value"],
    bps["sharpe_ci95_lo"],
    bps["sharpe_ci95_hi"],
    color=COLORS["blue"],
    alpha=0.14,
)
ax_cost.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=1)
# 显示文字：单边成本（相对成交名义金额的基点数）
ax_cost.set_xlabel("One-way cost per traded notional (bps)")
# 显示文字：验证期年化夏普比率
ax_cost.set_ylabel("Annualized validation Sharpe")
if first_crossing is not None:
    ax_cost.axvline(first_crossing, color=COLORS["neutral"], linestyle=":", linewidth=1)
    # 显示文字：区间下界触及零
    ax_cost.annotate(
        "lower bound reaches zero",
        (first_crossing, ax_cost.get_ylim()[1]),
        xytext=(4, -8),
        textcoords="offset points",
        fontsize=8,
        color=COLORS["slate"],
        va="top",
    )
# 显示文字：各成本档位上的点估计及其区间下界
# 显示文字：验证期 2019–2020 年；单边成本；95% 分块自助法区间带
add_message_title(
    ax_cost,
    "Where the point path and its lower bound stand across the cost grid",
    "Validation 2019-2020; one-way costs; 95% block-bootstrap band",
)
# 显示文字：横轴为相对成交名义金额的单边成本，纵轴为验证期年化夏普比率。带点折线给出点估计，阴影为 95% 分块自助法区间，水平虚线表示零值；若网格内下界触零，则在第一次触零处画竖向点线。
show_with_alt(
    fig_cost,
    "Annualized validation Sharpe against one-way cost per traded notional, drawn as a marked "
    "line with its 95% block-bootstrap band shaded, a dashed line at zero, and a dotted vertical "
    "line where the lower bound first reaches zero if it does so inside the grid.",
)


# %%
def _crossing(cost: float | None) -> str:
    return f"{cost:.0f} bps" if cost is not None else "not within the grid"


# 显示文字：区间下界首次触零：`{_crossing(first_crossing)}`；夏普比率点估计首次触零：`{_crossing(point_crossing)}`；网格最高单边成本为 `{max_bps:.0f}` 个基点，此处点估计为 `{bps['sharpe'][-1]:.3f}`
print(
    f"Lower bound first reaches zero: {_crossing(first_crossing)}; "
    f"point Sharpe first reaches zero: {_crossing(point_crossing)}; "
    f"grid runs to {max_bps:.0f} bps one-way, where point Sharpe is {bps['sharpe'][-1]:.3f}"
)

# %% [markdown]
# 上方输出分别给出两者首次触零的成本，若网格内未触零则如实说明。关于成本承受能力的判断应以区间下界的交点为限。若夏普点估计仍为正而区间跨过零，只能说明对不同成本假设的稳健性，无法据此估计扣费后的表现。

# %% [markdown]
# <a id="3-paired-risk-effect-and-risk-cohort-selection-adjustment"></a>
#
# ## 3. 风险控制的配对效果与候选风险规则的选择调整
#
# 把最靠前的风险控制层与其确切的仓位配置基准按时间戳对齐比较。随后，仅在风险规则候选集中，检验表面领先有多少可能源于从多项已声明规则中挑选。它没有考虑更早对模型和分配器的搜索，因此只是总搜索成本的下界。

# %%
# 这里要用无风险控制的父配置。若所选配置已叠加风险规则，这两者就是两行不同记录，错用所选配置会把获胜规则与自身比较，所报配对差值严格等于零。
baseline_returns = canonical_daily_returns(NO_OVERLAY_HASH)
leader_returns = canonical_daily_returns(risk_leader["backtest_hash"])
if baseline_returns is None or leader_returns is None:
    raise RuntimeError("Missing daily returns for the corrected configuration")
aligned = (
    baseline_returns.rename({"ret": "baseline_ret"})
    .join(leader_returns.rename({"ret": "challenger_ret"}), on="timestamp", how="inner")
    .sort("timestamp")
)
if aligned.is_empty():
    raise RuntimeError("The overlay and its baseline are flat across the canonical window")
# `challenger_overlays_baseline` 规定如何解释挑战者收益为零的交易日，当前挑战者恰好是在该配置之上运行的风险规则。两者从所选配置首次交易起均已生效，因此某天风险规则选择空仓，就是该规则的实际持仓决策，属于本次要测量的效果，必须纳入比较。默认设置针对两条独立序列，会将挑战者首次发出信号前的零值视为预热。在这里套用默认设置会删除规则最明显的作用，使待检验方向上的 `sharpe_diff` 被拉向零。
paired_risk = compute_paired_uncertainty(
    aligned["challenger_ret"],
    aligned["baseline_ret"],
    periods_per_year=PERIODS_PER_YEAR,
    case_study=CASE_STUDY,
    label=LABEL,
    n_boot=2000,
    seed=SEED,
    challenger_overlays_baseline=True,
)

# %% [markdown]
# 选择调整仅覆盖预先声明的风险控制层，并保留不加控制层的配置作为经济基准。

# %%
returns_by_hash = {
    backtest_hash: canonical_daily_returns(backtest_hash)
    for backtest_hash in risk_surface["backtest_hash"]
}
fold_returns_by_hash = {
    backtest_hash: load_backtest_fold_metrics(CASE_STUDY, backtest_hash=backtest_hash)[
        "sharpe"
    ].to_numpy()
    for backtest_hash in risk_surface["backtest_hash"]
}
risk_cohort = compute_cohort_metrics(
    returns_by_hash,
    periods_per_year=PERIODS_PER_YEAR,
    baseline_returns=baseline_returns,
    fold_returns_by_hash=fold_returns_by_hash,
    rademacher_n_simulations=2000,
    rademacher_seed=SEED,
)
if (
    risk_leader["risk_type"] != "none"
    and risk_cohort.get("leader_hash") != risk_leader["backtest_hash"]
):
    raise RuntimeError("Risk cohort leader does not match the corrected configuration")

# %%
risk_diagnostics = pl.DataFrame(
    [
        {"diagnostic": "Paired Sharpe difference", "value": paired_risk["sharpe_diff"]},
        {"diagnostic": "Paired 95% lower bound", "value": paired_risk["sharpe_diff_ci95_lo"]},
        {"diagnostic": "Paired 95% upper bound", "value": paired_risk["sharpe_diff_ci95_hi"]},
        {"diagnostic": "Bootstrap win probability", "value": paired_risk["prob_challenger_wins"]},
        {"diagnostic": "Risk-cohort DSR ER p-value", "value": risk_cohort["dsr_er_pvalue"]},
        {"diagnostic": "Risk-cohort PBO", "value": risk_cohort["pbo"]},
        {"diagnostic": "Risk-cohort folds", "value": risk_cohort["pbo_n_folds"]},
    ]
)
# 显示文字：`{risk_leader['risk_name']}` 相对自身仓位配置基准的配对改善：`{paired_risk['sharpe_diff']:+.3f}` [`{paired_risk['sharpe_diff_ci95_lo']:.3f}`，`{paired_risk['sharpe_diff_ci95_hi']:.3f}`]
print(
    f"Paired improvement of {risk_leader['risk_name']} over its allocation baseline: "
    f"{paired_risk['sharpe_diff']:+.3f} "
    f"[{paired_risk['sharpe_diff_ci95_lo']:.3f}, {paired_risk['sharpe_diff_ci95_hi']:.3f}]"
)
risk_diagnostics

# %% [markdown]
# 上方配对区间衡量风险规则本身的作用，时间戳已与其确切的仓位配置基准对齐。同表中经过选择调整的诊断统计量考虑了从固定控制规则中挑选造成的影响；但时间稳定性分析只有两个验证折可用，因此整个候选组的统计结论样本基础较薄弱。

# %% [markdown]
# <a id="4-holdout-result"></a>
#
# ## 4. 留出期结果
#
# `18_holdout_predictions` 为筛选流程所选配置生成留出期预测，`19_holdout_backtest` 为它评分。本节仅读取结果，不生成，也不对其实施准入门槛。
#
# 这里有意不设置封存机制。封存原本可以用研究锁、拟合与上锁先后顺序检查、封存与发布拟合的逐字段身份比较，以及 `holdout_evaluations` 的沿革查询，使留出期无法重复运行，并裁定之后配置发生改变时该如何处理。本案例允许重新运行留出评估：若最初跑错配置，就对正确配置重跑。强制阻止这种纠正，只会留下过时答案。取而代之的是明确计数：每次拟合都留档，若同一窗口有多个留出拟合，就报告这个窗口已被多次查看。
#
# 值得核查的是，磁盘上的记录是否真的对应此流程选中的配置。下面用一次连接操作完成这一检查。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    carrier_training_hash = db.execute(
        "SELECT training_hash FROM prediction_sets WHERE prediction_hash = ?",
        (strategy_carrier["prediction_hash"],),
    ).fetchone()[0]
    holdout_rows = db.execute(
        """
        SELECT b.backtest_hash, p.prediction_hash, p.training_hash, t.family, t.config_name,
               b.spec_json, bm.sharpe, bm.sharpe_ci95_lo, bm.sharpe_ci95_hi, bm.max_drawdown,
               t.label, p.checkpoint_kind, p.checkpoint_value, t.spec_json AS training_spec_json
        FROM backtest_runs b
        JOIN backtest_metrics bm ON b.backtest_hash = bm.backtest_hash
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t ON p.training_hash = t.training_hash
        WHERE b.stage = 'holdout'
        ORDER BY b.created_at
        """
    ).fetchall()

# %% [markdown]
# 所选配置在留出期的拟合与在验证期的拟合，按设计就是*两次不同的训练运行*。交叉验证的分折结构是训练身份的一部分，而留出折并不等于各验证折，因此不能按验证训练的哈希匹配留出记录。
#
# 需要从五方面取得一致，模型名称仅是其中之一。
#
# - **模型家族、配置和标签**确认用同一估计器拟合同一目标，这也是 [`18_holdout_predictions`](18_holdout_predictions.ipynb) 重新拟合的对象。
# - **除重新编码字段之外的训练规格**确认用相同的固定数据产物执行相同计算。只检查名称会接受使用已停用特征产物的拟合，它其实是同名的另一种估计器。
# - **检查点**确认取的是选择过程对应的同一训练进度。否则，一个发布十个检查点的模型就会带来十个可选留出结果。
# - **策略相关规格**包括分配器、集中度、风险控制、执行与成本。它们一致，才说明用预测构建的是同一个组合，这是 [`19_holdout_backtest`](19_holdout_backtest.ipynb) 运行的内容。
#
# 只匹配模型会接受在不同分配器下运行的同名模型，或使用过时产物的留出记录，并把它们误报为所选配置自身的样本外结果。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    carrier_source = db.execute(
        "SELECT family, config_name, label, spec_json FROM training_runs WHERE training_hash = ?",
        (carrier_training_hash,),
    ).fetchone()
    carrier_checkpoint = db.execute(
        "SELECT checkpoint_kind, checkpoint_value FROM prediction_sets WHERE prediction_hash = ?",
        (strategy_carrier["prediction_hash"],),
    ).fetchone()
if carrier_source is None or carrier_checkpoint is None:
    raise RuntimeError(
        f"the selected configuration lineage {carrier_training_hash} is not in this registry"
    )


def _without(value, path: tuple[str, ...]):
    # 中文说明
    # 从 ``value`` 中移除 ``path``，并保留所有同级项。
    """``value`` with ``path`` removed, leaving every sibling in place."""
    if not isinstance(value, dict) or path[0] not in value:
        return value
    pruned = dict(value)
    if len(path) == 1:
        pruned.pop(path[0])
    else:
        pruned[path[0]] = _without(pruned[path[0]], path[1:])
    return pruned


# 应比较完整回测规格。`strategy_view` 只返回信号、仓位配置及风险；若仅以它为准，使用不同佣金、滑点、成交时点或止损行为的留出运行也会被当作所选配置自身的结果，而这些设置恰恰必须固定，留出指标才具有可比性。两次运行可以合理不同的是消耗的预测及截取的价格面板，因此只将这两项排除在比较之外。
BACKTEST_VARYING_PATHS = (
    ("_runtime_backtest_config",),
    ("input_identity",),
    ("backtest_config", "metadata", "prediction_hash"),
    ("backtest_config", "metadata", "preset_path"),
)


def _comparable_backtest(spec: dict) -> dict:
    projected = spec
    for path in BACKTEST_VARYING_PATHS:
        projected = _without(projected, path)
    return projected


CARRIER_BACKTEST = _comparable_backtest(json.loads(strategy_carrier["spec_json"]))
CARRIER_TRAINING_SPEC = json.loads(carrier_source[3])


# 这里推导所选配置在留出期*应当具有*的身份，避免靠部分字段近似匹配。`build_holdout_training_spec` 与 18_holdout_predictions 的拟合及 19_holdout_backtest 的检查使用同一推导方法，因此各项边界都进入哈希：标签缓冲期、约束训练起点的最早特征日期、折标识和请求元数据。任一项不同都会产生不同身份。它只需读取数据集，不必重新拟合。
OBSERVATIONS = (
    pl.read_parquet(_study.root / "labels" / f"{carrier_source[2]}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
# 推导需要当前格式下已经解析好的训练规格，以便将解析器的逐折字段重新映射至留出折。因此，早于此模式版本拟合的配置无法用这一方法匹配。可推导时使用这一最有力的检查，否则采用较弱的结构匹配，并明确报告哪一种得出了结论。“这是所选配置自身的那次留出拟合”与“这是一次配置相同的留出拟合”是不同强度的主张，读者有权知道属于哪一种。
try:
    EXPECTED_HOLDOUT_TRAINING = training_hash_from_spec(
        build_holdout_training_spec(
            _study, CARRIER_TRAINING_SPEC, timeline=OBSERVATIONS, case_study=CASE_STUDY
        )
    )
    HOLDOUT_MATCH_BASIS = f"derived training identity {EXPECTED_HOLDOUT_TRAINING}"
except (ValueError, KeyError, NotImplementedError) as exc:
    EXPECTED_HOLDOUT_TRAINING = None
    HOLDOUT_MATCH_BASIS = (
        f"family, configuration, label, checkpoint and strategy - the holdout identity could "
        f"not be derived from this configuration's training specification ({exc})"
    )
# 显示文字：留出行依据 `{HOLDOUT_MATCH_BASIS}` 与所选配置匹配
print(f"Holdout rows are matched to the selected configuration by {HOLDOUT_MATCH_BASIS}")


def is_this_carriers_holdout(row) -> bool:
    # 中文说明
    # 取所选配置本身为留出评估重新拟合后，在所选检查点得到的结果。
    #
    # 若能推导出训练标识，大部分匹配工作就由该标识完成。拟合所用的日期、随机种子或运行层级不同，或者使用了已停用的特征产物，都会产生不同的哈希值，因而无法匹配。若无法推导出训练标识，就直接核查三项：估计器是否相同、目标是否相同，以及是否采用留出划分。这种检查较弱，因为它无法锁定确切的时间区间。
    #
    # 无论采用哪种检查，都必须使用筛选时选中的检查点，回测规格也必须描述同一投资组合。成本、成交时点和止损行为都须一致，仅比较策略块会允许这些设置发生变化。
    """The selected configuration itself, refitted for the holdout, at the selected checkpoint.

    The training identity does most of the work when it can be derived: a fit over different
    dates, at a different seed, in a different tier, or against a retired feature artifact is a
    different hash and cannot match. Where it cannot be derived the same three properties are
    checked directly - same estimator against the same target, over the holdout split - which is
    weaker because it does not pin the interval.

    Either way the checkpoint must be the one selection was made at, and the backtest
    specification must describe the same portfolio, including the costs, fill timing and stop
    behaviour a strategy-block comparison would let vary.
    """
    if (row[11], row[12]) != carrier_checkpoint:
        return False
    if _comparable_backtest(json.loads(row[5])) != CARRIER_BACKTEST:
        return False
    if EXPECTED_HOLDOUT_TRAINING is not None:
        return row[2] == EXPECTED_HOLDOUT_TRAINING
    if (row[3], row[4], row[10]) != (carrier_source[0], carrier_source[1], carrier_source[2]):
        return False
    _cv = (json.loads(row[13])["computation"].get("cv") or {}) if row[13] else {}
    return _cv.get("split") == "holdout"


matching = [r for r in holdout_rows if is_this_carriers_holdout(r)]
if len(matching) > 1:
    raise RuntimeError(
        f"{len(matching)} holdout rows match this configuration: "
        + ", ".join(r[0] for r in matching)
        + ". Two holdout results for one configuration cannot both be the out-of-sample "
        "evidence for it, and this notebook will not pick between them. Both rows stay in the "
        "registry - they are the record that the window was read twice - and the case study "
        "has to say which read it is publishing and why."
    )
holdout_result = matching[-1] if matching else None

# 对该标签的全部留出训练沿革计数，来源是 `prediction_sets`，不用上方的回测行。原因有二，尤其要注意第二项。首先，即便某条沿革属于别的配置，仍表明 2021 年窗口已被查看；若只数匹配项，可能把第二次或更晚的查看当作全新证据。其次，第 18 本已登记但第 19 本尚未回测的拟合，在 `backtest_runs` 里根本没有记录。生成这些预测时已经读过窗口，从回测表计数会完全漏掉它。
with sqlite3.connect(REGISTRY_DB) as db:
    WINDOW_READS = {
        row[0]
        for row in db.execute(
            "SELECT DISTINCT p.training_hash FROM prediction_sets p "
            "JOIN training_runs t USING(training_hash) "
            "WHERE p.split = 'holdout' AND t.label = ?",
            (carrier_source[2],),
        )
    }
# 显示文字：所选配置：`{carrier_source[0]}`/`{carrier_source[1]}`，使用标签 `{carrier_source[2]}`
print(f"Selected configuration: {carrier_source[0]}/{carrier_source[1]} on {carrier_source[2]}")
if len(WINDOW_READS) > 1:
    # 显示文字：2021 年窗口有 `{len(WINDOW_READS)}` 个留出训练身份（`{', '.join(sorted(WINDOW_READS))}`），表明它在多种配置上已被查看。无论本页报告其中哪一种，都不能视作首次读取未见窗口，下文样本外结论的证据强度应相应下调。
    print(
        f"The 2021 window carries {len(WINDOW_READS)} holdout training identities "
        f"({', '.join(sorted(WINDOW_READS))}), so it has been read on more than one "
        "configuration. Whichever of them this page reports, it is not a first read of an "
        "unseen window, and the out-of-sample claim below has to be discounted accordingly."
    )
# 显示文字：登记库中的留出行数：`{len(holdout_rows)}`；与此配置匹配：`{len(matching)}`
print(
    f"Holdout rows in the registry: {len(holdout_rows)}; matching this configuration: {len(matching)}"
)
if holdout_result is None:
    # 显示文字：此配置没有留出回测。请运行 18_holdout_predictions 和 19_holdout_backtest。若已存在其他留出行，它们对应当前筛选流程不再选中的配置；保留原记录，因为它们证明该窗口已在相应配置上被查看。
    print(
        "No holdout backtest for this configuration. Run 18_holdout_predictions and "
        "19_holdout_backtest. Any holdout rows already present describe a configuration the "
        "funnel no longer selects; leave them where they are, because they are the record "
        "that the window was read on that configuration."
    )
else:
    # 显示文字：留出期夏普比率 `{holdout_result[6]:.3f}` [`{holdout_result[7]:.3f}`，`{holdout_result[8]:.3f}`]，最大回撤 `{holdout_result[9]:.3f}`
    print(
        f"Holdout Sharpe {holdout_result[6]:.3f} "
        f"[{holdout_result[7]:.3f}, {holdout_result[8]:.3f}], "
        f"max drawdown {holdout_result[9]:.3f}"
    )

# %%
pl.DataFrame(
    [
        {
            "backtest_hash": r[0],
            "prediction_hash": r[1],
            "family": r[3],
            "config": r[4],
            "allocator": (strategy_view(json.loads(r[5])).get("allocation") or {}).get("method"),
            "risk": (strategy_view(json.loads(r[5])).get("risk") or {}).get("name"),
            "sharpe": r[6],
            "sharpe_ci_lo": r[7],
            "sharpe_ci_hi": r[8],
            "max_drawdown": r[9],
            "matches_carrier": is_this_carriers_holdout(r),
        }
        for r in holdout_rows
    ]
    if holdout_rows
    else []
)

# %% [markdown]
# 留出结果只是从一个窗口取得的一次观测，所附区间揭示据此能确定的内容相当有限。它与验证结果并列报告：验证夏普比率是多个折的平均，留出夏普比率来自单一时期，两者不是同一种测量，因此留出数值更高或更低都不足以证明验证期估计偏乐观。它所能确立的是，筛选流程选中的配置曾在筛选各阶段均未使用的数据上运行一次。

# %% [markdown]
# <a id="5-publication-assessment"></a>
#
# ## 5. 发布评估
#
# 修正后的验证记录在内部已经闭合：计划中的每个分配、成本与风险哈希均存在，所选风险结果也能精确复现。记录闭合不等于效果理想。下方按各项检查本身的标准列示结论，其中尤其应关注风险控制的配对区间。剩余缺口既非计算失败，也非缺少留出记录；真正的问题是，留出窗口曾被用于一项训练，而该训练身份后来已由本案例替换。


# %%
final_row = carrier.row(len(carrier) - 1, named=True)
stress = bps.sort("cost_value").row(len(bps) - 1, named=True)
assessment = pl.DataFrame(
    [
        {
            "gate": "Corrected validation configuration",
            "status": "PASS",
            "evidence": (
                f"{carrier_family}/{carrier_config} / {strategy_carrier['allocator']} / "
                f"top {strategy_carrier['top_k']} / {risk_leader['risk_name']}"
            ),
        },
        {
            "gate": "Validation Sharpe uncertainty",
            "status": "PASS" if final_row["sharpe_ci95_lo"] > 0 else "INCONCLUSIVE",
            "evidence": (
                f"{final_row['sharpe']:.3f} "
                f"[{final_row['sharpe_ci95_lo']:.3f}, {final_row['sharpe_ci95_hi']:.3f}]"
            ),
        },
        {
            "gate": "Paired risk improvement",
            "status": "PASS" if paired_risk["sharpe_diff_ci95_lo"] > 0 else "INCONCLUSIVE",
            "evidence": (
                f"{paired_risk['sharpe_diff']:+.3f} "
                f"[{paired_risk['sharpe_diff_ci95_lo']:.3f}, "
                f"{paired_risk['sharpe_diff_ci95_hi']:.3f}]"
            ),
        },
        {
            "gate": f"{stress['cost_value']:.0f} bps point stress",
            "status": "PASS" if stress["sharpe"] > 0 else "FAIL",
            "evidence": (
                f"Sharpe {stress['sharpe']:.3f} "
                f"[{stress['sharpe_ci95_lo']:.3f}, {stress['sharpe_ci95_hi']:.3f}]"
            ),
        },
        {
            # 这里不判定是否允许开展留出运行，系统允许重复运行。实际要问的是两点：是否有与本流程所选配置一致的留出结果，以及窗口此前是否已被读取？即使区间下界高于零，若窗口此前已看过也不能判为 PASS，因为无论得出什么数字，再次查看已见窗口都不能当作新的样本外检验。
            "gate": "Holdout on the selected configuration",
            "status": (
                "NOT RUN"
                if holdout_result is None
                else "INCONCLUSIVE"
                if len(WINDOW_READS) > 1 or holdout_result[7] <= 0
                else "PASS"
            ),
            "evidence": (
                "no holdout backtest for this configuration"
                if holdout_result is None
                else (
                    f"{holdout_result[6]:.3f} [{holdout_result[7]:.3f}, {holdout_result[8]:.3f}]"
                    + (
                        f"; window read on {len(WINDOW_READS)} configurations, so not a first read"
                        if len(WINDOW_READS) > 1
                        else ""
                    )
                )
            ),
        },
        {
            "gate": "Deployment claim",
            "status": "FAIL",
            "evidence": "validation-positive is not out-of-sample efficacy",
        },
    ]
)
assessment

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 修正后的 v3.1 验证配置，由上方评估表列出的模型、分配器、top-k 及风险规则共同确定。资格按对标准验证窗口的覆盖来判断，窗口之外多出几个决策日不会给检查点带来优势。
# 2. 阶段图仅绘制实际筛选流程产生的夏普比率。仓位配置与风险控制是否分别优于上一阶段，决定图上是一至三个点。各阶段的区间都很宽；点估计移动的幅度远大于不确定性收窄的幅度。
# 3. 风险规则相对于确切仓位配置基准的配对改善，附有自身的区间。选择调整只覆盖固定控制规则；用于稳定性分析的验证折仅有两个。
# 4. 成本判断以曲线的区间下界为准。图下方的单元报告点估计及下界各自首次触零的成本；关于可承受成本的主张必须尊重下界交点。
# 5. 留出结果直接读取，不设运行准入。第 4 节将所选配置在 2021 年的结果及其区间与验证记录并列。验证夏普比率平均多个折，留出夏普比率只覆盖一个时期，二者有差异本身不足以说明验证过于乐观。如果原留出行对应流程已不再选择的配置，就用当前配置重跑两本留出笔记本。本笔记本无意阻止合理的重跑。被替代的行应原样保留：它们是此前读过该窗口的唯一记录，本页对它们计数并说明。
# 6. 记录支持的是特定配置在验证期的结果，以及该配置的一次样本外观测。仅凭一次观测和宽阔的区间无法主张适合部署，本笔记本也未作这种主张。
