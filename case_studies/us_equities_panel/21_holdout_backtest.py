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
# <a id="us-equities-panel-trading-the-holdout-predictions"></a>
#
# # 美国股票面板：将留出预测用于交易
#
# [`20_holdout_predictions`](20_holdout_predictions.ipynb) 用留出窗口开启前的历史数据重新拟合了入选配置，并写入该配置对留出窗口的预测。本篇沿用案例此前采用的持仓集中度、资金配置器、叠加风控和成本假设，依据这些预测进行交易回测，并登记结果。
#
# **这里不再作任何选择。** 预测、资金配置器、持仓集中度、再平衡频率、叠加风控及收费标准都已在此前的笔记本中固定，本篇只决定原样应用它们。整个设计旨在确保看过留出结果后不再作任何决定，留出结果的价值正取决于这一条件得到遵守的程度。这里每留下一个可调参数，就多留下一项决定。
#
# 本篇打印与验证期的对照，但不作解读。验证期数值是整个扫描中排名最高的结果，留出期数值则是约两年零三个月窗口内的一次测量。二者之间的差距能够支持什么结论，将由 [`22_strategy_analysis`](22_strategy_analysis.ipynb) 结合估计区间讨论。
#
# **学习目标**
#
# - 推导出某一配置对应的留出预测集，并说明若改用搜索，必须猜测什么。
# - 解释按保形预测区间宽度确定仓位的资金配置器为何需要在本面板设置校准隔离期，以及哪项声明规定了隔离期的长度。
# - 说明决定某次运行能否进入留出回测的检查为何依据回测哈希，而非一份字段清单。
# - 并排解读验证期和留出期的数值，避免将两者之差视为策略衰减的估计。
#
# **教材对应内容**：第 20 章第 20.2 节
#
# **先修内容**：[`20_holdout_predictions`](20_holdout_predictions.ipynb) 已登记重新拟合的训练运行及其预测集。
#
# **输出**：一次回测，登记在 `stage='holdout'`。本篇不进行筛选，对照仅限于并排打印两个数值。

# %%
# 中文说明
# 美国股票面板：依照已入选配置对留出预测进行交易回测。
"""US equities panel: trade the holdout predictions under the selected configuration."""

import json
import sqlite3

import polars as pl

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import ensure_backtest_spec, strategy_view
from case_studies.utils.backtest_runner import resolved_allow_short_selling, run_backtest
from case_studies.utils.conformal import (
    compute_holdout_conformal_widths,
    ensure_conformal_calibration_identity,
    holdout_conformal_embargo_steps,
)
from case_studies.utils.registry import (
    backtest_run_status,
    read_predictions,
    training_hash_from_spec,
)
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
MAX_SYMBOLS = 0

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)


def _registered_holdout_backtests(case_dir, prediction_hash):
    # 中文说明
    # 对同一留出预测集已登记的回测哈希。
    """The backtest hashes already registered against one holdout prediction set."""
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as conn:
        rows = conn.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ? "
            "ORDER BY backtest_hash",
            (prediction_hash,),
        ).fetchall()
    return [backtest_hash for (backtest_hash,) in rows]


# %% [markdown]
# <a id="1-the-configuration-and-the-predictions-it-produced-on-the-holdout"></a>
#
# ## 1. 入选配置及其在留出期产生的预测
#
# 使用与 [`19_costs`](19_costs.ipynb)、[`20_holdout_predictions`](20_holdout_predictions.ipynb) 一致的方式解析入选配置，从构造上保证三篇运行的是同一配置，无须互相抄录哈希值。
#
# 哪组留出预测属于该配置，是推导出来的。重新推导留出训练规格，会得到 20 号笔记本登记的训练标识，因为推导具有确定性，标识也涵盖该规格。然后依据标识及所选配置的检查点查找预测集。若只在全部留出预测中搜索，就得猜哪一组属于该配置。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY_ID)
LABEL = carrier["label"]
validation_prediction_record = study.results.open(carrier["val_prediction_hash"]).registry_record()

holdout_spec = build_holdout_training_spec(
    study,
    study.results.open(carrier["training_hash"]).spec(),
    timeline=(
        pl.read_parquet(study.root / "labels" / f"{LABEL}.parquet")
        .get_column("timestamp")
        .unique()
        .sort()
        .to_list()
    ),
    case_study=CASE_STUDY_ID,
)
holdout_training_hash = training_hash_from_spec(holdout_spec)

with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    match = conn.execute(
        """
        SELECT prediction_hash FROM prediction_sets
        WHERE split = 'holdout' AND training_hash = ?
          AND checkpoint_kind IS ? AND checkpoint_value IS ?
        """,
        (
            holdout_training_hash,
            validation_prediction_record["checkpoint_kind"],
            validation_prediction_record["checkpoint_value"],
        ),
    ).fetchone()
if match is None:
    raise RuntimeError(
        f"No holdout prediction set for training {holdout_training_hash}. Run "
        "20_holdout_predictions first; this notebook does not fit."
    )
HOLDOUT_PREDICTION_HASH = match[0]

# 显示文字：入选配置：`{carrier['val_backtest_hash']}`  `{carrier['config_name']}`（`{LABEL}`）
print(f"Selected configuration: {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
# 显示文字：留出训练：`{holdout_training_hash}`
print(f"Holdout training:   {holdout_training_hash}")
# 显示文字：留出预测：`{HOLDOUT_PREDICTION_HASH}`
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-calibration-where-the-allocator-needs-it"></a>
#
# ## 2. 在资金配置器需要时进行校准
#
# 按保形预测区间宽度确定仓位的资金配置器，需要用模型已经产生的预测误差校准。留出期开始时还没有可用于校准的留出误差：只有相应收益实现后，误差才可使用，而留出收益都是在被评估的窗口内实现的。因此，这类配置依据验证预测集的验证残差确定区间宽度，这也是资金配置器在留出窗口开启时能够获得的信息。
#
# 隔离期对本面板很重要，而且长度因标签而异。时间戳为 `t` 的残差衡量的是在该标签期限内实现的收益。对于 `fwd_ret_5d` 或 `fwd_ret_21d`，验证期末尾若干残差对应的收益区间延伸到了留出窗口。用这些残差校准，就会用到留出期的价格信息来确定留出仓位。隔离步数取自 `conformal.py` 中经审核的表，该表按标签逐一记录期限，并非每个案例只设一个期限。
#
# 这里保留这一条件分支，因为入选配置可能变化。`conformal_weighted` 是本案例扫描的七种资金配置器之一，有可能入选。若它未入选，下方也会明确说明，读者由此可知程序已经检查过该条件。
#
# 此处**暂不写入**区间宽度。现在写入会覆盖已登记回测用于确定仓位的校准数据，而第 3 节的替换检查随后仍可能拒绝本次运行。这样，已登记的留出回测就会指向一份已经不存在的校准结果。因此，写入操作安排在通过检查之后。

# %% tags=["results"]
allocation = strategy_view(json.loads(carrier["spec_json"])).get("allocation") or {}
NEEDS_CALIBRATION = allocation.get("method") == "conformal_weighted"
embargo_steps = holdout_conformal_embargo_steps(CASE_STUDY_ID, LABEL) if NEEDS_CALIBRATION else 0
if NEEDS_CALIBRATION:
    # 显示文字：保形配置：隔离 `{embargo_steps}` 个观测，宽度将在下文写入。
    print(f"Conformal configuration: embargo {embargo_steps} observation(s), widths written below.")
else:
    # 显示文字：配置器 `{allocation.get('method', 'equal_weight')!r}` 无须校准。
    print(f"Allocator {allocation.get('method', 'equal_weight')!r} needs no calibration.")

# %% [markdown]
# <a id="3-the-backtest"></a>
#
# ## 3. 回测
#
# 沿用入选配置自己的策略规格，只将输入改指留出预测集和留出价格窗口。持仓集中度、配置器、风控，以及佣金与滑点均沿用 `setup.yaml` 声明的水平，本案例此前的所有验证数字都已扣除这些成本。
#
# 本次运行登记在 `stage='holdout'`。注册表根据预测集所属切分自动推导阶段，不依赖本篇的声明。这一推断优先于风险阶段配置携带的风控区块，否则留出回测就会被错记为另一项风险叠加。
#
# **这个窗口只允许一个回测**，理由与 20 号只允许生成一组预测相同。20 号的防护仅检查模型，即训练标识与检查点，无法捕捉这里的变化：只要改变配置器、风控、成本水平或校准方式，即便留出预测相同，也会产生不同的交易结果。与 20 号一样，这里拒绝替换；删除一项已经看过的结果，不能抹去观察本身。
#
# 检查对象是回测哈希。按设计，凡是会改变结果的输入均包含在哈希中；若逐项列出字段，就必须保证每项都列对。任何实际运行前即求得哈希，在判明是否允许执行之前，不会在留出集上开展评估。哈希来自 `backtest_run_status`，这正是运行器本身调用的函数，只有共用它才能保证双方对运行身份的判断一致。运行后还会再次断言二者吻合，避免防护已悄然失去准确预测哈希的能力，却表面正常地放行一切。

# %% tags=["results"]
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="holdout", max_symbols=MAX_SYMBOLS)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
# 显示文字：价格：`{len(prices):,}` 行，`{prices['symbol'].n_unique():,}` 只股票
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique():,} names")
# 显示文字：预测：`{predictions.height:,}` 行，`{predictions['timestamp'].n_unique():,}` 个交易日
print(f"Predictions: {predictions.height:,} rows, {predictions['timestamp'].n_unique():,} sessions")

spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    json.loads(carrier["spec_json"]),
    prices=prices,
    prediction_hash=HOLDOUT_PREDICTION_HASH,
    initial_cash=bt_config.initial_cash,
)
spec["chapter"] = "ch20"
# 计算任何哈希之前就把隔离期写入规格。宽度是本次回测的输入，而隔离期决定宽度，因此两种隔离期对应两个结果，不能共用同一身份。
if NEEDS_CALIBRATION:
    spec = ensure_conformal_calibration_identity(spec, holdout_embargo_steps=embargo_steps)

spec["backtest_config"]["account"]["allow_short_selling"] = resolved_allow_short_selling(spec, None)
prospective_hash = backtest_run_status(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH, spec).backtest_hash
superseded_backtests = sorted(
    set(_registered_holdout_backtests(CASE_DIR, HOLDOUT_PREDICTION_HASH)) - {prospective_hash}
)
if superseded_backtests:
    raise RuntimeError(
        "the holdout window already carries a backtest of a different configuration: "
        + ", ".join(superseded_backtests)
        + f". This run would register {prospective_hash} and has not run. Same rule as "
        "20_holdout_predictions: discarding the earlier result would not undo having observed "
        "it, so there is no switch here. Leave the selection where it was, or retire the earlier "
        "evaluation through the registry's lifecycle."
    )

# 防护已通过，本次运行可以登记，用于定仓的宽度也正是应该与这组预测保存在一起的那一份。
if NEEDS_CALIBRATION:
    widths = compute_holdout_conformal_widths(
        CASE_STUDY_ID,
        carrier["val_prediction_hash"],
        HOLDOUT_PREDICTION_HASH,
        alpha=float(allocation.get("alpha", 0.2)),
        min_calibration_n=int(allocation["min_calibration_n"]),
        embargo_steps=embargo_steps,
        write=True,
    )
    # 显示文字：保形区间宽度：`{widths.height:,}` 行，覆盖 `{widths['symbol'].n_unique():,}` 只股票，隔离 `{embargo_steps}` 个观测
    print(
        f"Conformal widths: {widths.height:,} rows over "
        f"{widths['symbol'].n_unique():,} names, embargo {embargo_steps} observation(s)"
    )

result = run_backtest(
    CASE_STUDY_ID,
    HOLDOUT_PREDICTION_HASH,
    spec,
    prices=prices,
    predictions=predictions,
    label=LABEL,
    register=True,
    initial_cash=bt_config.initial_cash,
    calendar=bt_config.calendar,
)
if result.backtest_hash != prospective_hash:
    raise RuntimeError(
        f"the guard predicted {prospective_hash} and the runner registered "
        f"{result.backtest_hash}. The guard decides what may run on the holdout, so a guard that "
        "no longer reproduces the runner's identity is not a smaller problem than the one it was "
        "written for."
    )
# 显示文字：留出回测：`{result.backtest_hash}`
print(f"Holdout backtest: {result.backtest_hash}")

# 对登记阶段还要显式核实。风险阶段入选的配置在规格中有风控区块，而阶段推断优先读取预测切分，再读该区块，所以留出运行会正确登记为 `holdout`。如果这个顺序被改变，整个样本外结果会落入 `risk_overlay`，`22_strategy_analysis` 到时便找不到留出数据，故障直到两本笔记本之后才显现。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    registered_stage = conn.execute(
        "SELECT stage FROM backtest_runs WHERE backtest_hash = ?", (result.backtest_hash,)
    ).fetchone()[0]
if registered_stage != "holdout":
    raise RuntimeError(
        f"the holdout backtest registered under stage={registered_stage!r} rather than "
        "'holdout'; the split-based inference in registry.store._infer_stage did not take "
        "precedence over this configuration's risk block"
    )

# %% [markdown]
# <a id="4-what-it-came-out-at"></a>
#
# ## 4. 实际取得的结果
#
# 下方是同一策略在两个不重叠时期的测量值，二者之差不能视为衰减估计。验证数字来自全批扫描排名的最大值，含有筛选效应；留出数字只在短得多的窗口内测量一次，含有该窗口的抽样误差。即使策略优势没有任何真实变化，这两个因素本身都能令数字分开。[`22_strategy_analysis`](22_strategy_analysis.ipynb) 才会提供区间并作配对比较。

# %% tags=["results"]
metrics = result.metrics
# 这里取的是所选配置在注册表中记录的验证期夏普比率，而非解析函数报告的值。`resolve_solvent_carrier`
# 报告的是按共同样本计算的夏普比率：只用所有候选配置都覆盖的时间戳计算该比率，再据此对候选配置重新排名。
# 这个数值适合用来选择候选配置，却不适合与按整个留出集窗口计算的夏普比率并列比较。
# 两种口径的验证期夏普比率都会打印出来，
# 无需从一个推断另一个。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    carrier_sharpe, carrier_periods, carrier_trades = conn.execute(
        "SELECT sharpe, n_periods, num_trades FROM backtest_metrics WHERE backtest_hash = ?",
        (carrier["val_backtest_hash"],),
    ).fetchone()

# 显示文字：验证期夏普比率（`{int(carrier_periods):,}` 个交易日）：`{carrier_sharpe:.3f}`
print(f"Validation Sharpe over {int(carrier_periods):,} sessions: {carrier_sharpe:.3f}")
# 显示文字：同一运行在共同覆盖样本上重新排名的数值：`{carrier['val_sharpe']:.3f}`
print(f"  the same run re-ranked on common support: {carrier['val_sharpe']:.3f}")
# 显示文字：留出期夏普比率（`{int(metrics['n_periods']):,}` 个交易日）：`{metrics.get('sharpe', float('nan')):.3f}`
print(
    f"Holdout Sharpe over {int(metrics['n_periods']):,} sessions:    "
    f"{metrics.get('sharpe', float('nan')):.3f}"
)
# 显示文字：留出期：复合年增长率 `{metrics.get('cagr', float('nan')):.1%}`，最大回撤 `{metrics.get('max_drawdown', float('nan')):.2%}`，胜率 `{metrics.get('win_rate', float('nan')):.0%}`
print(
    f"Holdout: CAGR {metrics.get('cagr', float('nan')):.1%}, "
    f"max drawdown {metrics.get('max_drawdown', float('nan')):.2%}, "
    f"win rate {metrics.get('win_rate', float('nan')):.0%}"
)
# 只有逐 K 线引擎记录交易次数，向量化的权重乘收益路径存为 NULL。[`18_risk_management`](18_risk_management.ipynb) 也从同一列区分同样的三种状态。因此只有两边都有交易次数时才同时打印，否则明确指出哪一侧缺失，不把空值当成零。如果两边都有记录，且再平衡频率相同，但留出期调仓远少于验证期，说明持仓篮子的组成变得不再经常变化，这与夏普比率降低是不同的现象。
holdout_trades = metrics.get("num_trades")
if holdout_trades is None or carrier_trades is None:
    # 显示文字：未记录交易次数的阶段：
    # 显示文字：- 本次运行采用向量化路径，不保存交易次数
    print(
        "Trades: not recorded on "
        + " and ".join(
            name
            for name, value in (("the holdout", holdout_trades), ("validation", carrier_trades))
            if value is None
        )
        + " - this run went through the vectorized path, which stores no trade count"
    )
else:
    # 显示文字：交易次数：留出期 `{int(holdout_trades):,}`，验证期 `{int(carrier_trades):,}`
    print(f"Trades: {int(holdout_trades):,} on the holdout, {int(carrier_trades):,} on validation")

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本确认了什么，哪些问题仍未回答
#
# 本篇为入选配置生成一条收益序列，所用时期没有参与本案例的任何选择。这就是留出期能提供的结果，其证据分量比看起来要低：与用来比较的验证区间相比，该窗口很短，观测数不足以区分策略确实衰减，还是仅仅经历了普通的两年。
#
# 它没有证实选择这个配置进入留出期就是对的。选择在验证期完成，候选池足够大，使得最佳值按构造便可能偏乐观。本篇继承该候选池，没有进行偏差调整。针对筛选效应的折减由 [`22_strategy_analysis`](22_strategy_analysis.ipynb) 处理。
#
# 对同一配置重跑本篇是幂等的，无须重新计算：回测哈希不变，直接返回已登记的运行。不同配置则会被拒绝，原因见 20 号笔记本。
#
# **下一篇：** [`22_strategy_analysis`](22_strategy_analysis.ipynb)。
