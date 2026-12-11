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
# <a id="sp-500-equityoptions-holdout-backtest"></a>
#
# # 标普 500 股票与期权：留出期回测
#
# [`18_holdout_predictions`](18_holdout_predictions.ipynb) 重新拟合所选配置并生成 2021 年的预测。本笔记本根据这些预测运行选中的*策略*，沿用同一分配器、集中度、风险控制层及成本，报告投资组合本可获得的收益。这是本案例首个基于筛选阶段未见数据得到的策略结果。
#
# **学习目标**
#
# 1. 在两个窗口中固定策略规格，仅改变其使用的预测。
# 2. 把留出期结果与当初据以选择配置的验证指标对照，理解两者差值能够说明什么、有哪些局限。
# 3. 在解释表现下降时，辨别哪些可能来自筛选，哪些可能来自市场时期。
#
# **对应书中章节：** 第 20 章，第 20.3 节。
#
# **先修要求：** [`18_holdout_predictions`](18_holdout_predictions.ipynb)。信号在周五收盘后形成，在下一次可交易的开盘时执行。采用当前成份股名单会保留幸存者偏差，这个阶段受其影响比本案例其他环节更大：用今天的成员评估 2021 年，就排除了其后退出指数的所有公司，因而结果偏乐观，偏差幅度未在本案例测量。

# %%
# 中文说明
# 标普 500 股票与期权：根据留出期预测运行所选策略。
"""S&P 500 Equity+Options: run the selected strategy on the holdout predictions."""

import json
import sqlite3

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import Study, open_selection_field
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    warmup_periods_for,
)
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    model_source,
    read_predictions,
    resolve_best_backtest_runs,
)
from case_studies.utils.registry.specs import training_hash_from_spec
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from case_studies.utils.uncertainty import load_daily_returns_with_timestamp
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
LABEL = ""
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="what-is-asked-for-and-what-it-resolves-to"></a>
#
# ### 请求了哪些参数，实际解析出什么
#
# 以上参数是调用请求。笔记本将解析后的运行值存于不同名称下，以免覆盖相应的原始请求。显式传入的参数优先，否则采用案例自身声明。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"
bt_config = get_backtest_config(CASE_STUDY_ID)
# 本阶段使用哪个标签取决于筛选结果，因此在下方解析。`labels.primary` 恰好是胜出者的标签只是巧合：候选集覆盖所有已声明标签，而筛选后的各环节，包括价格窗口、决策计划抽稀以及收益计算约定，都必须按获胜标签确定。
REQUESTED_LABEL = LABEL
# 显示文字：案例研究：`{CASE_STUDY_ID}`
print(f"Case study: {CASE_STUDY_ID}")

# %%
_study = Study.at(CASE_DIR, case_study=CASE_STUDY_ID, entry_point="19_holdout_backtest")
CURRENT_MEMBERS, _population_notes = prediction_members_in_force(_study)
for _note in _population_notes:
    print(_note)

# %% [markdown]
# <a id="1-the-strategy-read-out-of-the-frozen-candidate-set"></a>
#
# ## 1. 从冻结候选集中读取策略
#
# [`16_risk_management`](16_risk_management.ipynb) 冻结了实际参与排序的候选集。本笔记本及 [`18_holdout_predictions`](18_holdout_predictions.ipynb) 都从该集合读取选择结果，无须各自重建。集合不可变，所以无须另外传递配置，两者也能解析到同一结果。若通过参数或文件交接，反倒会多一条可能不一致的路径。
#
# 如果读者能自由指定任意策略运行留出回测，就能借此在留出集上搜索。本实现不提供这种自由。

# %%
CANDIDATE_SET_NAME = f"{CASE_STUDY_ID}:holdout-candidates"
# 若已有冻结集就读取，否则按相同方法实时构造。16_risk_management 通过打开研究来写出该集合，而标准重建要求生成目录是符号链接，因此在读者的干净克隆和测试夹具中均会拒绝。发布的运行日志中保存了集合，其他环境则没有。读取冻结集的证据更强，因为集合不可变，不会跟随上游变化。实时推导使用相同规则，却察觉不了上游是否发生变化。程序会打印采用的路径。
#
# 两条路径都经过 `open_selection_field`，这也是第 16 本冻结集合所用的函数。以前分别维护的两份实现并不一致：冻结路径覆盖所有已声明标签，回退路径只覆盖一个。读者最终选中的配置，竟会取决于登记库是否有 `candidate_sets` 表。
FIELD = open_selection_field(
    _study,
    case_study=CASE_STUDY_ID,
    name=CANDIDATE_SET_NAME,
    prediction_hashes=CURRENT_MEMBERS,
    resolve_best_backtest_runs=resolve_best_backtest_runs,
)
CANDIDATES = FIELD.candidate_set
FIELD_HASHES = list(FIELD.members)
FIELD_NAME = f"frozen candidate set {CANDIDATES.hash}" if CANDIDATES is not None else "live ranking"
SELECTION_SOURCE = FIELD.source
# 候选集界定可供选择的回测，解析器决定实际选中哪一个。传给解析器的是该集合，并非整个登记库。`SelectionField.selected` 对应 `CandidateSet.best_validation_sharpe`，只按登记的夏普比率排序，以哈希打破平局，不在候选共同拥有的时间戳上重排，不限制标签或股票池，也不拒绝净值曾降至零的运行。本案例包含一个保形分配器，预热期空仓并将收益记为严格的零，所以两种排序观察的样本不同。它们在此登记库选中同一回测，但存储的夏普比率为 2.6087，而共同交易日上的数值为 2.6329。`20_strategy_analysis` 也按相同方式解析，因此三本笔记本描述同一配置。
CARRIER = resolve_solvent_carrier(CASE_STUDY_ID, admitted=frozenset(FIELD_HASHES))
SELECTED = _study.results.open(CARRIER["val_backtest_hash"])
# 显示文字：`{FIELD_NAME}` 有 `{len(FIELD_HASHES)}` 个成员；解析器选中 `{SELECTED.hash}`，按登记夏普比率选中 `{FIELD.selected.hash}`
print(
    f"{FIELD_NAME}: {len(FIELD_HASHES)} members, resolver picks {SELECTED.hash}, "
    f"stored-Sharpe pick {FIELD.selected.hash}"
)

# 筛选后的各阶段使用胜出者的标签，而非自动取案例的主要标签。若显式传入 LABEL，就表示要运行指定标签；它须与所选标签相符，否则留出回测就会采用筛选结果并未指定的收益约定。
HOLDOUT_LABEL = CARRIER["label"]
if REQUESTED_LABEL and REQUESTED_LABEL != HOLDOUT_LABEL:
    raise RuntimeError(
        f"LABEL={REQUESTED_LABEL!r} was requested but the selection carried forward is "
        f"{SELECTED.hash} on {HOLDOUT_LABEL!r}. Running the holdout backtest under another "
        "label's contract would report a different strategy from the one selected."
    )
# 显示文字：所选配置使用的标签：`{HOLDOUT_LABEL}`
print(f"Label carried by the selection: {HOLDOUT_LABEL}")
# 显示文字：筛选结果读取自 `{SELECTION_SOURCE}`
print(f"Selection read from the {SELECTION_SOURCE}")

_why = SELECTED.completeness()
if _why is not None:
    raise RuntimeError(
        f"the selected validation backtest {SELECTED.hash} is incomplete: {_why}. "
        f"It was chosen from the {SELECTION_SOURCE}."
    )
CARRIER_SPEC = SELECTED.spec()
CARRIER_STRATEGY = strategy_view(CARRIER_SPEC)
carrier_record = SELECTED.registry_record()
CARRIER_PREDICTION_HASH = carrier_record["prediction_hash"]

with sqlite3.connect(REGISTRY_DB) as db:
    _carrier_source = db.execute(
        "SELECT t.family, t.config_name FROM prediction_sets p "
        "JOIN training_runs t USING(training_hash) WHERE p.prediction_hash = ?",
        (CARRIER_PREDICTION_HASH,),
    ).fetchone()
# 显示文字：`{FIELD_NAME}` 包含 `{len(FIELD_HASHES)}` 个成员，选中 `{model_source(*_carrier_source)}`；分配方法 `{(CARRIER_STRATEGY.get('allocation') or {}).get('method', 'equal_weight')}`，取前 `{(CARRIER_STRATEGY.get('signal') or {}).get('top_k')}` 个，
# 显示文字：风险控制层为 `{(CARRIER_STRATEGY.get('risk') or {}).get('name')}`
# 显示文字：无风险控制层
print(
    f"{FIELD_NAME} with {len(FIELD_HASHES)} members selects "
    f"{model_source(*_carrier_source)} with "
    f"{(CARRIER_STRATEGY.get('allocation') or {}).get('method', 'equal_weight')} allocation, "
    f"top-{(CARRIER_STRATEGY.get('signal') or {}).get('top_k')}, "
    + (
        f"risk overlay {(CARRIER_STRATEGY.get('risk') or {}).get('name')}"
        if (CARRIER_STRATEGY.get("risk") or {}).get("name")
        else "no risk overlay"
    )
)

# %% [markdown]
# <a id="2-which-holdout-prediction-set-belongs-to-this-configuration"></a>
#
# ## 2. 哪一组留出预测属于所选配置
#
# 留出拟合与验证拟合按设计就是不同的训练运行；时间区间不同，计算就不同，因此不能直接用同一个训练哈希匹配。仅凭模型家族和配置名匹配，又会接受在错误窗口拟合的同一模型。
#
# 与其逐项对照字段并假设清单没有遗漏，不如直接用 [`18_holdout_predictions`](18_holdout_predictions.ipynb) 拟合时调用的 `build_holdout_training_spec` 推导所选配置在留出期*应当具有*的身份，然后要求存在以该确切哈希登记的预测。推导是确定性的，只需读取一次数据集，无须拟合，因此两本笔记本按构造保持一致。各项边界、标签缓冲期、特征起点下限、折标识和请求元数据都参与哈希计算，任一不同即构成另一身份，此处不会接受。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    carrier_training_hash = db.execute(
        "SELECT training_hash FROM prediction_sets WHERE prediction_hash = ?",
        (CARRIER_PREDICTION_HASH,),
    ).fetchone()[0]
    VALIDATION_SPEC = json.loads(
        db.execute(
            "SELECT spec_json FROM training_runs WHERE training_hash = ?",
            (carrier_training_hash,),
        ).fetchone()[0]
    )
    carrier_checkpoint = db.execute(
        "SELECT checkpoint_kind, checkpoint_value FROM prediction_sets WHERE prediction_hash = ?",
        (CARRIER_PREDICTION_HASH,),
    ).fetchone()
    holdout_rows = db.execute(
        "SELECT p.prediction_hash, p.training_hash, p.checkpoint_kind, p.checkpoint_value "
        "FROM prediction_sets p WHERE p.split = 'holdout'"
    ).fetchall()

# %%
OBSERVATIONS = (
    pl.read_parquet(_study.root / "labels" / f"{VALIDATION_SPEC['label']}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
EXPECTED_HOLDOUT_SPEC = build_holdout_training_spec(
    _study, VALIDATION_SPEC, timeline=OBSERVATIONS, case_study=CASE_STUDY_ID
)
EXPECTED_HOLDOUT_TRAINING = training_hash_from_spec(EXPECTED_HOLDOUT_SPEC)
_expected_fold = EXPECTED_HOLDOUT_SPEC["computation"]["cv"]["folds"][0]
# 显示文字：所选配置的留出拟合是 `{EXPECTED_HOLDOUT_TRAINING}`：训练从 `{str(_expected_fold['train_start'])[:10]}` 至 `{str(_expected_fold['train_end'])[:10]}`，评估从 `{str(_expected_fold['val_start'])[:10]}` 至 `{str(_expected_fold['val_end'])[:10]}`
print(
    f"The selected configuration's holdout fit is {EXPECTED_HOLDOUT_TRAINING}: "
    f"train {str(_expected_fold['train_start'])[:10]} to {str(_expected_fold['train_end'])[:10]}, "
    f"evaluate {str(_expected_fold['val_start'])[:10]} to {str(_expected_fold['val_end'])[:10]}"
)

matches = [row for row in holdout_rows if row[1] == EXPECTED_HOLDOUT_TRAINING]
if not matches:
    raise RuntimeError(
        f"no holdout prediction is registered under {EXPECTED_HOLDOUT_TRAINING}, the identity "
        f"this configuration's configuration derives. Run 18_holdout_predictions. The registry holds "
        + (
            ", ".join(f"{row[0]} (training {row[1]})" for row in holdout_rows)
            if holdout_rows
            else "no holdout predictions at all"
        )
    )
if len(matches) > 1:
    raise RuntimeError(
        f"{len(matches)} holdout predictions share training {EXPECTED_HOLDOUT_TRAINING}: "
        + ", ".join(row[0] for row in matches)
        + ". A holdout fit publishes exactly the selected checkpoint, so this registry carries "
        "rows from an older rule."
    )

HOLDOUT_PREDICTION_HASH, HOLDOUT_TRAINING_HASH, holdout_kind, holdout_value = matches[0]
if (holdout_kind, holdout_value) != carrier_checkpoint:
    raise RuntimeError(
        f"the holdout prediction is at {holdout_kind}={holdout_value} but the selection was made "
        f"on {carrier_checkpoint[0]}={carrier_checkpoint[1]}"
    )
# 显示文字：留出预测 `{HOLDOUT_PREDICTION_HASH}` 来自训练 `{HOLDOUT_TRAINING_HASH}`，即将验证配置 `{carrier_training_hash}` 按留出期重新拟合，检查点 `{holdout_kind}`=`{holdout_value}`
print(
    f"Holdout prediction {HOLDOUT_PREDICTION_HASH} from training {HOLDOUT_TRAINING_HASH}, "
    f"the validation configuration {carrier_training_hash} refitted over the holdout interval "
    f"at {holdout_kind}={holdout_value}"
)

# %% [markdown]
# 并排列出两次拟合分别看到的窗口。训练结束与留出期开端之间留出一个标签缓冲期，以免最后一个训练标签的五日收益要到被评估的窗口内才确定。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    holdout_spec = json.loads(
        db.execute(
            "SELECT spec_json FROM training_runs WHERE training_hash = ?",
            (HOLDOUT_TRAINING_HASH,),
        ).fetchone()[0]
    )
holdout_fold = holdout_spec["computation"]["cv"]["folds"][0]
validation_folds = VALIDATION_SPEC["computation"]["cv"]["folds"]

pl.DataFrame(
    [
        {
            "fit": "validation",
            "folds": len(validation_folds),
            "train from": min(str(f["train_start"])[:10] for f in validation_folds),
            "train to": max(str(f["train_end"])[:10] for f in validation_folds),
            "evaluated": f"{min(str(f['val_start'])[:10] for f in validation_folds)}"
            f" to {max(str(f['val_end'])[:10] for f in validation_folds)}",
        },
        {
            "fit": "holdout",
            "folds": 1,
            "train from": str(holdout_fold["train_start"])[:10],
            "train to": str(holdout_fold["train_end"])[:10],
            "evaluated": f"{str(holdout_fold['val_start'])[:10]}"
            f" to {str(holdout_fold['val_end'])[:10]}",
        },
    ]
)

# %% [markdown]
# <a id="3-run-the-selected-strategy-on-the-holdout-window"></a>
#
# ## 3. 在留出窗口运行所选策略
#
# 复制所选配置本身的规格，只把预测来源改为留出预测。这里不重新推导任何策略设置，否则上游任意一处变化都可能悄悄改变留出评估的策略，却不会显示为另一次选择。
#
# 加载留出窗口的价格时，一并加载分配器预热所需的窗口前历史。本配置使用的协方差估计器在首次调仓前需要历史数据；若缺少这段前置历史，恰在用来读取结果的日期上，就只能退回到填补的预热估计。

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    HOLDOUT_LABEL,
    split="holdout",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)
# 显示文字：可用价格：`{len(prices):,}` 行，共 `{prices['symbol'].n_unique()}` 个证券代码，`{prices['timestamp'].min()}` 至 `{prices['timestamp'].max()}`
print(
    f"Price support: {len(prices):,} rows across {prices['symbol'].n_unique()} symbols, "
    f"{prices['timestamp'].min()} to {prices['timestamp'].max()}"
)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
# 显示文字：预测：`{predictions.height:,}` 行，覆盖 `{predictions['timestamp'].n_unique()}` 个交易日
print(
    f"Predictions: {predictions.height:,} rows over {predictions['timestamp'].n_unique()} sessions"
)

# %%
holdout_strategy_spec = clone_backtest_spec(
    ensure_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        CARRIER_SPEC,
        prices=prices,
        prediction_hash=HOLDOUT_PREDICTION_HASH,
        initial_cash=bt_config.initial_cash,
    )
)
HOLDOUT_BACKTEST_HASH = backtest_hash_from_parts(HOLDOUT_PREDICTION_HASH, holdout_strategy_spec)

# 应比较完整回测规格。`strategy_view` 仅返回信号、仓位配置和风险控制，若据此检查，改变了佣金、滑点、成交时点或止损行为的留出运行也会通过。固定这些设置，恰是留出结果与验证结果具有可比性的主要原因。两次运行允许不同的是所用预测和截取的价格面板，因此只排除这两项。
BACKTEST_VARYING_PATHS = (
    ("_runtime_backtest_config",),
    ("input_identity",),
    ("backtest_config", "metadata", "prediction_hash"),
    ("backtest_config", "metadata", "preset_path"),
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


def _comparable_backtest(spec: dict) -> dict:
    projected = spec
    for path in BACKTEST_VARYING_PATHS:
        projected = _without(projected, path)
    return projected


carried = _comparable_backtest(holdout_strategy_spec)
validation_carried = _comparable_backtest(CARRIER_SPEC)
if carried != validation_carried:
    moved = sorted(
        key
        for key in set(carried) | set(validation_carried)
        if carried.get(key) != validation_carried.get(key)
    )
    raise RuntimeError(f"the holdout strategy differs from the selected one in {moved}")
# 显示文字：留出回测身份 `{HOLDOUT_BACKTEST_HASH}`
print(f"Holdout backtest identity {HOLDOUT_BACKTEST_HASH}")

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    already = db.execute(
        "SELECT stage FROM backtest_runs WHERE backtest_hash = ?", (HOLDOUT_BACKTEST_HASH,)
    ).fetchone()
if already is None:
    result = run_backtest(
        CASE_STUDY_ID,
        HOLDOUT_PREDICTION_HASH,
        holdout_strategy_spec,
        prices=prices,
        predictions=predictions,
        label=HOLDOUT_LABEL,
        register=True,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )
    # 显示文字：已运行：夏普比率=`{result.metrics['sharpe']:.3f}`，最大回撤=`{result.metrics['max_drawdown']:.1%}`
    print(
        f"Ran: Sharpe={result.metrics['sharpe']:.3f}, "
        f"max drawdown={result.metrics['max_drawdown']:.1%}"
    )
else:
    # 显示文字：已在阶段 `{already[0]!r}` 下登记；直接读取现有结果，未重新运行
    print(f"Already registered under stage {already[0]!r}; read, not re-run")

with sqlite3.connect(REGISTRY_DB) as db:
    registered_stage = db.execute(
        "SELECT stage FROM backtest_runs WHERE backtest_hash = ?", (HOLDOUT_BACKTEST_HASH,)
    ).fetchone()
if registered_stage is None:
    raise RuntimeError("the holdout backtest did not register")
if registered_stage[0] != "holdout":
    raise RuntimeError(
        f"the holdout backtest registered under stage {registered_stage[0]!r}; the stage is "
        "inferred from the prediction's split, so this row is not reachable as holdout evidence"
    )

# %% [markdown]
# <a id="4-what-the-holdout-says"></a>
#
# ## 4. 如何解读留出期结果
#
# 下方两行是同一策略在两个窗口的结果，均从 `backtest_metrics` 读取，因此各自覆盖其运行实际估值的期间。验证行是登记运行自身的指标，并非最终选择所依据的数字。本例的保形分配器预热期间保持空仓，收益记为严格的零，因此排序时在所有候选均能估值的交易日上重新衡量每一个候选。表上方打印的就是这个数字；在本登记库中，两者分别为共同交易日的 2.6329 与登记的 2.6087。
#
# 无论用哪个口径，验证结果按构造都会偏乐观：它是搜索的最大值，用最大值估计被搜索对象本身有偏。留出结果没有来自*本案例这次筛选*的这种偏差。
#
# 留出结果有另一项局限。窗口只有一年，而 2021 年恰逢美股普涨。同样亮眼的结果只出现在这样一年，其证据强度低于横跨十年的相同结果。只有一个窗口，就无法分清是策略普遍有效，还是它恰好适合受测时期，下游步骤也无法补上这一点。

# %%
# 在表前先列出实际选择配置所依据的指标，以免误读下方验证行；该行是登记运行在自身时间范围内的结果。
# 显示文字：选中配置的依据为夏普比率 `{CARRIER['val_sharpe']:.4f}`，计算范围是所有候选均有估值的 `{CARRIER['comparison_n_periods'] or 'full'}` 个交易日
print(
    f"selected on Sharpe={CARRIER['val_sharpe']:.4f} over the "
    f"{CARRIER['comparison_n_periods'] or 'full'} sessions every candidate prices"
)

with sqlite3.connect(REGISTRY_DB) as db:
    comparison = pl.read_database(
        """
        SELECT b.backtest_hash, b.stage, m.sharpe, m.total_return, m.max_drawdown,
               m.volatility, m.num_trades, m.n_periods,
               m.sharpe_ci95_lo, m.sharpe_ci95_hi
        FROM backtest_runs b JOIN backtest_metrics m USING(backtest_hash)
        WHERE b.backtest_hash IN (?, ?)
        """,
        connection=db,
        execute_options={"parameters": [HOLDOUT_BACKTEST_HASH, SELECTED.hash]},
    )
if comparison.height != 2:
    raise RuntimeError("one of the two backtests has no registered metrics")

comparison = comparison.with_columns(
    pl.when(pl.col("backtest_hash") == HOLDOUT_BACKTEST_HASH)
    .then(pl.lit("holdout (2021)"))
    .otherwise(pl.lit("validation (registered span)"))
    .alias("window")
).sort("window")
comparison.select(
    "window",
    "sharpe",
    "sharpe_ci95_lo",
    "sharpe_ci95_hi",
    "total_return",
    "max_drawdown",
    "volatility",
    "num_trades",
    "n_periods",
)

# %% [markdown]
# 先看夏普比率的区间。它们能够支持的结论比表面上更有限。
#
# 每个区间仅描述*自身*估计的不确定性。留出区间反映一年内每周调仓所能确定的夏普比率范围；若区间跨零，该年甚至不足以证明策略赚得了正收益。验证区间对于开发窗口表达同样的意思，同时还有另一个问题：验证点估计是搜索中的最大值，带有乐观偏差，而两个区间都没有量出这种偏差。
#
# 两者都没有提供关于两个窗口*差值*的检验；需要为差值本身建立区间。两次测量来自互不重合的时期，观测数也不同，因此不能只看一边的点估计有没有落入另一边的区间就作出判断。以下单元只报告两个区间及算术差值。差异究竟来自选择偏差、市场不同还是二者兼有，一个留出年份不足以归因，后续任何笔记本都同样做不到。

# %%
_holdout = comparison.filter(pl.col("window") == "holdout (2021)").row(0, named=True)
_validation = comparison.filter(pl.col("window") == "validation (registered span)").row(
    0, named=True
)
_spans_zero = _holdout["sharpe_ci95_lo"] <= 0.0 <= _holdout["sharpe_ci95_hi"]
# 显示文字：验证夏普比率 `{_validation['sharpe']:.3f}`，按登记期间计算，区间 [`{_validation['sharpe_ci95_lo']:.3f}`，`{_validation['sharpe_ci95_hi']:.3f}`]，覆盖 `{int(_validation['n_periods'])}` 个交易日
print(
    f"Validation Sharpe {_validation['sharpe']:.3f} over the registered span "
    f"[{_validation['sharpe_ci95_lo']:.3f}, {_validation['sharpe_ci95_hi']:.3f}] "
    f"over {int(_validation['n_periods'])} sessions"
)
# 显示文字：留出夏普比率 `{_holdout['sharpe']:.3f}`，区间 [`{_holdout['sharpe_ci95_lo']:.3f}`，`{_holdout['sharpe_ci95_hi']:.3f}`]，覆盖 `{int(_holdout['n_periods'])}` 个交易日
print(
    f"Holdout Sharpe {_holdout['sharpe']:.3f} "
    f"[{_holdout['sharpe_ci95_lo']:.3f}, {_holdout['sharpe_ci95_hi']:.3f}] "
    f"over {int(_holdout['n_periods'])} sessions"
)
# 显示文字：算术差值 `{_holdout['sharpe'] - _validation['sharpe']:+.3f}`，未做差值检验
print(f"Arithmetic difference {_holdout['sharpe'] - _validation['sharpe']:+.3f}, untested")
# 显示文字：留出期夏普比率的置信区间
# 显示文字：跨过零，因此这一年不足以证明策略能获得正收益
# 显示文字：不含零，因此这一年的夏普比率区间与零分离
print(
    "The holdout interval "
    + (
        "spans zero, so this year does not establish that the strategy earns anything"
        if _spans_zero
        else "excludes zero, so this year places its Sharpe away from zero"
    )
)

# %% [markdown]
# 单独绘制留出期净值曲线。策略按周调仓，而这里仅有一年，因此曲线所含信息远少于同样画法下的完整验证窗口。绘图旨在看清回撤轨迹，不能作为进一步结论的依据。

# %%
holdout_returns = load_daily_returns_with_timestamp(CASE_STUDY_ID, HOLDOUT_BACKTEST_HASH)
if holdout_returns is None or holdout_returns.is_empty():
    raise RuntimeError("the holdout backtest registered no daily return series")

curve = holdout_returns.sort("timestamp").with_columns(
    ((1.0 + pl.col("ret")).cum_prod()).alias("equity")
)
curve = curve.with_columns((pl.col("equity") / pl.col("equity").cum_max() - 1.0).alias("drawdown"))

fig, (ax_equity, ax_dd) = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["dual_v"],
    sharex=True,
    height_ratios=[2, 1],
    constrained_layout=True,
)
ax_equity.plot(curve["timestamp"], curve["equity"], color=COLORS["blue"], linewidth=1.6)
# 显示文字：初始资本为 1 时的净值
ax_equity.set_ylabel("Growth of 1")
ax_dd.fill_between(curve["timestamp"], curve["drawdown"], 0.0, color=COLORS["negative"], alpha=0.5)
# 显示文字：回撤
ax_dd.set_ylabel("Drawdown")
# 显示文字：所选策略在 2021 年留出期的净值与回撤
# 显示文字：上图为初始资本为 1 的净值，下图为峰谷回撤，均按日绘制
add_message_title(
    ax_equity,
    "Selected strategy on the 2021 holdout: equity curve and drawdown",
    "Growth of 1 above, peak-to-trough drawdown below, daily",
)
# 显示文字：上下两幅图使用同一留出年份的日期轴。上图显示一单位资本的增长，下图以填色显示从峰值到谷值的回撤。
show_with_alt(
    fig,
    "Two panels sharing a date axis over the holdout year: growth of one unit of capital above, "
    "and peak-to-trough drawdown filled below.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 这里复制所选配置本身的策略规格，再将其指向留出预测。由于没有重新推导策略，上游发生变化会体现为选择改变，而不会悄悄改变留出回测内容。
# 2. 通过逐项核对两份训练规格，将留出预测集与所选配置对应。留出重拟合的训练身份不同，无法靠相同的训练哈希直接匹配。
# 3. 验证指标是搜索中的最大值，因而通常偏乐观。单一留出年份不受该次搜索的选择偏差影响，但噪声较大，登记的夏普比率区间描述其不确定性。两个区间都不能检验彼此的差值，因此不报告这类检验。
# 4. 从验证期到留出期表现下降，至少有两种足以解释的原因：选择偏差、市场环境不同。一个窗口无法区分两者，后续笔记本同样不能。
# 5. 幸存者偏差在此尤其重要。股票池使用今天的标普 500 成员，等于用已知后来留在指数中的公司来评估 2021 年。
#
# **下一步：** [`20_strategy_analysis`](20_strategy_analysis.ipynb) 汇总本案例各阶段确立的事实，并说明哪些主张得到这个窗口的支持。
