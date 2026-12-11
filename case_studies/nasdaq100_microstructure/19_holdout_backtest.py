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
# <a id="nasdaq-100-microstructure-holdout-backtest"></a>
#
# # 纳斯达克 100 微观结构：留出期回测
#
# **第 20 章——样本外评估**
#
# [`18_holdout_predictions`](18_holdout_predictions.ipynb) 在留出窗口开始前的历史数据上重新拟合选定配置，并写出了它在该窗口内的预测。本笔记本根据这些预测交易，沿用本案例其余部分的持仓集中度、资金分配器、风险叠加策略与成本假设，并登记结果。
#
# 这里没有待选项。预测、分配器、集中度、调仓频率、风险叠加规则和费用都已在前面的笔记本中确定，本笔记本唯一的决定就是原样应用。这是整个设计的用意：只有在看到结果后未据此作任何决定，留出期结果才有相应的价值；在此处留下任何可调参数，都意味着还要作一个决定。
#
# 这里打印与验证期的比较，但先不作解读。验证期的数字是从一千多次回测中排名所得的最大值，留出期的数字则来自短得多的窗口内的一次测量。[`20_strategy_analysis`](20_strategy_analysis.ipynb) 将给出区间，再讨论两者之差能够说明什么。
#
# **准备工作：** [`18_holdout_predictions`](18_holdout_predictions.ipynb)。
#
# **范围：** 一次回测。没有选择过程，比较仅限于并列打印两个结果。

# %%
# 中文说明
# 纳斯达克 100 微观结构：留出期回测。
"""NASDAQ-100 Microstructure: Holdout Backtest."""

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
CASE_STUDY_ID = "nasdaq100_microstructure"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
MAX_SYMBOLS = 0

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)

# `MAX_SYMBOLS` 会缩小本次交易所用的价格面板，却完全传不到 `backtest_hash`。因此对同一组留出预测，无论是缩减运行还是全量运行，生成的哈希都相同，第二次会直接拿到第一次的结果。`14_backtest` 和 `15_portfolio_management` 通过在它们*新建*的规格中声明实际交易范围，给缩减运行独立的标识。本笔记本则通过 `ensure_backtest_spec` 沿用入选配置的规格，它没有这个参数，无法在这里另给缩减结果设定标识。正式层级唯一正确的处理是拒绝缩减。这在本环节尤其重要：它是整项研究唯一被称作未见的窗口，只有一项回测；若将缩减结果登记于此，之后便无法与声明投资组合的结果分辨开。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        ". A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )


def _registered_holdout_backtests(case_dir, prediction_hash):
    # 中文说明
    # 已针对某一组留出期预测登记的回测哈希值。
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
# ## 1. 选定配置及其在留出期产生的预测
#
# 此处与 [`17_costs`](17_costs.ipynb)、[`18_holdout_predictions`](18_holdout_predictions.ipynb) 使用相同的方法解析所选配置，三者因而必定运行同一配置，无需在笔记本间抄录哈希值。
#
# 我们通过推导确定属于该配置的留出期预测集。重新推导留出期训练规格，即可重现 18 所登记的训练标识，因为推导是确定性的，标识也涵盖推导结果。随后利用该标识及选定配置的检查点查找预测集。若在所有留出期预测集中搜索，便只能猜测哪个属于该配置。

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
    # 查不到结果有两种原因，需要采取相反的行动，因此错误消息必须区分它们。最直观的是 18 尚未运行。另一种可能是 18 与本笔记本执行之间，入选配置*改变*了：两者按设计独立解析，而此案例未声明回测总体，`published_members_at(member_kind="backtest")` 因此为 None，候选池中的回测行也永不退役。若两次执行之间有一次扫描登记了夏普更高的网格项，`resolve_solvent_carrier` 的返回值就会改变。本笔记本据此推导出另一个训练标识，自然查不到原留出结果。
    #
    # 若是后一种情况，提示“先运行 18”就是误导。18 本来也会拒绝，因为 `holdout_generations_to_retire` 正是为此设置；但等到它拒绝，读者已被要求浪费一次运行来尝试注定行不通的做法。
    with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
        registered = conn.execute(
            """
            SELECT t.config_name, t.label, p.training_hash,
                   p.checkpoint_kind, p.checkpoint_value
            FROM prediction_sets p JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE p.split = 'holdout'
            ORDER BY p.created_at
            """
        ).fetchall()
    # 检查点是界定批次的一部分。18 的退役检查以 `(training_hash, (checkpoint_kind, checkpoint_value))` 为键，上面的查询也要求三者全部匹配。因此即便配置名相同，检查点不同的集合也应视为另一配置，走“选择已改变”分支，不能走重放分支。
    _ckpt = (
        validation_prediction_record["checkpoint_kind"],
        validation_prediction_record["checkpoint_value"],
    )
    same_config = [
        (cfg, lab, th)
        for cfg, lab, th, ck_kind, ck_value in registered
        if cfg == carrier["config_name"] and lab == LABEL and (ck_kind, ck_value) == _ckpt
    ]
    named = ", ".join(
        f"{cfg} on {lab} at {ck_kind}={ck_value} ({th})"
        for cfg, lab, th, ck_kind, ck_value in registered[:4]
    )
    if not registered:
        msg = (
            f"No holdout prediction set for training {holdout_training_hash}, and this registry "
            "holds none at all. Run 18_holdout_predictions first; this notebook does not fit."
        )
    elif same_config:
        # 这里确实是已拟合的那项配置，但它的训练标识与本笔记本刚推导的不同。没有改变的是选择，改变的是推导过程，例如留出规格、构造该规格的标签时间线，或参与哈希的某一输入。诊断与下方分支不同，所以分开处理，但处置相同：18 在两者下都会拒绝。`holdout_generations_to_retire` 只会跳过其 (training_hash, checkpoint) 与即将登记批次完全相等的行，之前的标识不满足。有旧行时，它会按训练规格进入三个退役类别之一：是真正重训时记为 `superseded`，否则是 `not_out_of_sample` 或 `unattributable`。任一类别都会让 18 在拟合开始前报错。`superseded` 的报错称“另一配置的重训”，这里的“配置”指 18 所定义的批次标识，不只指配置名称。
        msg = (
            f"No holdout prediction set for training {holdout_training_hash}, but "
            f"{carrier['family']}/{carrier['config_name']} on {LABEL} at "
            f"{_ckpt[0]}={_ckpt[1]} - the configuration that resolves now - already has one under "
            f"{', '.join(th for _, _, th in same_config)}. So the selection did not move and "
            "its derived training identity did: the holdout spec, the label timeline it reads, "
            "or an input the identity covers has changed since 18 ran. Re-running 18 on its "
            "own will NOT recover this: it matches a registered generation on the exact "
            "training hash and checkpoint, so the row under the earlier identity reads as a "
            "superseded refit and 18 refuses before fitting. Either restore the derivation "
            "the registered row was fitted under, or retire that generation through the "
            "registry's own lifecycle - which records that the window was looked at twice - "
            "and then re-run 18."
        )
    else:
        msg = (
            f"No holdout prediction set for training {holdout_training_hash}, but this registry "
            f"holds {len(registered)} for other configurations: {named}. So "
            "18_holdout_predictions has run and the selected configuration has MOVED since - it "
            f"now resolves to {carrier['family']}/{carrier['config_name']} on {LABEL}. A "
            "backtest row is never retired from the carrier pool, so a sweep registering a "
            "higher-Sharpe cell between the two notebooks is enough to do it. Do NOT re-run 18 "
            "to fit the new one: that spends a second holdout observation on a second "
            "configuration, which is what its retirement check refuses. Decide which "
            "configuration this case study carries."
        )
    raise RuntimeError(msg)
HOLDOUT_PREDICTION_HASH = match[0]

# 显示文字：选定配置：`{carrier['val_backtest_hash']}`  `{carrier['config_name']}`（`{LABEL}`）
print(f"Selected configuration: {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
# 显示文字：留出期训练：`{holdout_training_hash}`
print(f"Holdout training:   {holdout_training_hash}")
# 显示文字：留出期预测：`{HOLDOUT_PREDICTION_HASH}`
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-calibration-where-the-allocator-needs-it"></a>
#
# ## 2. 分配器需要校准时
#
# 按保形预测区间宽度确定仓位的分配器，需要用模型此前的预测误差来校准。留出窗口开始时，还没有可用的留出期误差。只有对应收益已经实现，误差才能确定，而留出期的所有收益都在待评估窗口内才实现。因此，如果选中这类配置，就用验证预测集的验证残差确定区间宽度。这是分配器在留出窗口开始时就能获得的信息。
#
# 时间隔离对本案例的标签很重要，对其他标签则未必如此。`t` 时刻预测的残差要到 `t + h + 1min` 才能确定，比标签的预测期限晚一根行情柱。入场价取决策后第一根行情柱的成交量加权平均价（VWAP），所以 `t` 时刻的标签要用到 `t + h + 1` 的报价。因此，验证期最后一些残差要用留出窗口内的价格才能确定。若用这些残差校准，就会用留出期的价格信息决定留出期的仓位。
#
# 隔离长度取自 `conformal.py` 中经过核查的表。正因为标签还要用到预测期限之后的报价，表中记录的是标签的**缓冲长度**，而非预测期限。`fwd_ret_5m` 的缓冲长度为 6，`fwd_ret_15m` 和 `fwd_dir_15m` 均为 16，`fwd_ret_60m` 为 61。配置的选择涵盖所有已声明的标签，因此要按所选配置的实际标签查表，不能直接套用主标签的值。缓冲长度以预测数据的步数计。在本面板中，一步是**一分钟**，并非一个决策间隔。对四个标签而言，相邻预测时间戳之差的众数均为 0:01:00。该表的早期版本按决策间隔计数，结果标签要用到十六分钟后的数据，却只隔离了一分钟。
#
# 本案例中，从决策到标签结果确定的时间跨度以分钟计，ETF 案例中的相应跨度为三周。无论跨度多长，问题都一样。需要用到边界另一侧数据的残差恰好离边界最近，而校准时赋予这些残差的权重最大。
#
# 保留这一分支，是因为所选配置可能改变。本案例目前报告的配置按指定窗口内波动率的倒数确定仓位，无需校准，因此不会进入校准分支。下方会打印该分配器无需校准的提示，让读者知道程序已经检查过这一条件。
#
# 此处暂不写入区间宽度。写入会覆盖已登记回测用于确定仓位的校准文件，而第 3 节的替换检查随后仍可能拒绝本次运行。那样一来，已登记的留出期回测就会指向已不存在的校准结果。因此，写入操作放在检查通过之后。

# %% tags=["results"]
allocation = strategy_view(json.loads(carrier["spec_json"])).get("allocation") or {}
NEEDS_CALIBRATION = allocation.get("method") == "conformal_weighted"
embargo_steps = holdout_conformal_embargo_steps(CASE_STUDY_ID, LABEL) if NEEDS_CALIBRATION else 0
if NEEDS_CALIBRATION:
    # 显示文字：保形配置：隔离 `{embargo_steps}` 条观测；下文再写入区间宽度。
    print(f"Conformal configuration: embargo {embargo_steps} observation(s), widths written below.")
else:
    # 显示文字：分配器 `{allocation.get('method', 'equal_weight')!r}` 无需校准。
    print(f"Allocator {allocation.get('method', 'equal_weight')!r} needs no calibration.")

# %% [markdown]
# <a id="3-the-backtest"></a>
#
# ## 3. 回测
#
# 策略规格沿用选定配置，仅把预测集和价格窗口指向留出期。集中度、分配器、风险叠加、佣金和滑点水平都取自 `setup.yaml`，案例中的每个验证结果也都已经扣除了这些成本。
#
# 本次运行登记在 `stage='holdout'` 下。登记系统从预测集的数据划分推导阶段，而不依赖此处的声明。划分的优先级高于选定配置自带的风险设置，否则系统会将本次运行归类为又一次风险叠加测试。
#
# **该窗口只允许一次回测**，理由与 18 只允许生成一套预测相同。18 的检查针对模型，即训练标识和检查点，因此看不到这一层的变化：改变分配器、风险叠加、成本水平或校准设置，同一组留出期预测就可能产生不同结果。和 18 一样，此处会拒绝新的结果：删除已经看过的结果，无法消除看过它这一事实。
#
# 检查依据是回测哈希值。根据设计，所有会改变结果的输入都参与哈希计算；若逐字段检查，就必须确保无一遗漏。系统在运行前先解析哈希值，保证检查完成前不会在留出期上作任何评估。哈希值由 `backtest_run_status` 返回，回测执行器本身也调用它，才能确保防护检查与执行器采用同一套标识规则。运行后还要断言两者仍然一致，因为如果检查悄然失去预判哈希值的能力，就会在外观一切正常的情况下放行所有运行。

# %% tags=["results"]
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="holdout", max_symbols=MAX_SYMBOLS)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
# 显示文字：价格：`{len(prices):,}` 行，`{prices['symbol'].n_unique():,}` 个证券代码
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique():,} symbols")
# 显示文字：预测：`{predictions.height:,}` 行，`{predictions['timestamp'].n_unique():,}` 个决策时间戳，`{predictions['timestamp'].dt.date().n_unique():,}` 个交易日
print(
    f"Predictions: {predictions.height:,} rows, "
    f"{predictions['timestamp'].n_unique():,} decision timestamps, "
    f"{predictions['timestamp'].dt.date().n_unique():,} sessions"
)

spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    json.loads(carrier["spec_json"]),
    prices=prices,
    prediction_hash=HOLDOUT_PREDICTION_HASH,
    initial_cash=bt_config.initial_cash,
)
spec["chapter"] = "ch20"
# 在对规格进行任何哈希计算前写入隔离期。区间宽度是回测输入，隔离期决定这些宽度，因此两个不同的隔离期对应两个不同的结果，不能共用标识。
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
        "18_holdout_predictions: discarding the earlier result would not undo having observed "
        "it, so there is no switch here. Leave the selection where it was, or retire the "
        "earlier evaluation through the registry's lifecycle."
    )

# 已通过检查，本次运行将登记；用于确定仓位的区间宽度也应与这份预测集一同保存。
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
    # 显示文字：保形区间宽度：`{widths.height:,}` 行，覆盖 `{widths['symbol'].n_unique():,}` 个标的，隔离 `{embargo_steps}` 条观测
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
        f"{result.backtest_hash}. The guard decides what may run on the holdout, so a guard "
        "that no longer reproduces the runner's identity is not a smaller problem than the one "
        "it was written for."
    )
# 显示文字：留出期回测：`{result.backtest_hash}`
print(f"Holdout backtest: {result.backtest_hash}")

# 核验阶段。此配置来自风险阶段，规格中带有风险设置。阶段推断会先读取预测的数据划分，再读取该设置，因此留出期运行归入 `holdout`。若这一顺序改变，整套样本外结果会落入 `risk_overlay`，到了 `20_strategy_analysis` 便找不到任何留出期结果，故障表现与其起因相隔四份笔记本。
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
# ## 4. 回测结果
#
# 下方两个数值是在互不重叠的两个时期对同一策略的测量，两者之差不能用来估计策略优势的衰减。验证结果是一千多次回测排序后的最大值，带有选择效应；留出期数字则是在短得多的窗口里测量一次的结果，带有该窗口的抽样误差。即使策略优势尚未发生真实变化，两种因素本身也会拉大差距。[`20_strategy_analysis`](20_strategy_analysis.ipynb) 将给出区间和配对比较。

# %% tags=["results"]
metrics = result.metrics
# 使用选定配置自身登记的夏普比率。`resolve_solvent_carrier` 报告的是共同覆盖区间上的数值，即只用每个候选都覆盖的时间戳重新排名。选取候选时应使用这个数字，但留出期按自身的完整窗口评估，应与验证期的完整窗口比较。两者均打印出来，读者无需从一个数值推断另一个。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    carrier_sharpe, carrier_periods, carrier_trades = conn.execute(
        "SELECT sharpe, n_periods, num_trades FROM backtest_metrics WHERE backtest_hash = ?",
        (carrier["val_backtest_hash"],),
    ).fetchone()

# `n_periods` 位于**日频**网格上。回测器先将收益汇总到日频，再计算各项指标；`evaluation.periods_per_year`（252）正是用来将该网格年化。因此，长约半年的日内留出期会报告数百个而非数万个周期。若误读为决策时点数，就会重现提交到仓库的纳斯达克 100 基准曾有的错误：其值被低估约五倍，直到 #362 才重新生成。
# 显示文字：验证期 `{int(carrier_periods):,}` 个交易日的夏普比率：`{carrier_sharpe:.3f}`
print(f"Validation Sharpe over {int(carrier_periods):,} sessions: {carrier_sharpe:.3f}")
# 显示文字：同一运行按共同覆盖区间重新排名时的夏普比率：`{carrier['val_sharpe']:.3f}`
print(f"  the same run re-ranked on common support: {carrier['val_sharpe']:.3f}")
# 显示文字：留出期 `{int(metrics['n_periods']):,}` 个交易日的夏普比率：`{metrics.get('sharpe', float('nan')):.3f}`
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
# 本案例使用逐根 K 线的引擎。叠加风险控制的基础配置声明了移动止损，以权重乘收益的向量化方式无法表达这一规则。因此会记录交易笔数并可作比较。如果调仓频率相同，留出期的实际调仓却远少于验证期，这说明投资组合的成分变得稳定，含义与夏普比率下降不同。
# 显示文字：交易笔数：留出期 `{int(metrics.get('num_trades', 0)):,}`，验证期 `{int(carrier_trades):,}`
print(
    f"Trades: {int(metrics.get('num_trades', 0)):,} on the holdout, "
    f"{int(carrier_trades):,} on validation"
)

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能证实什么，还有哪些问题悬而未决
#
# 我们得到了选定配置在一段从未用于本案例任何选择的时期内的收益序列。这是留出法所能给出的结果，其证明力比表面看起来有限：与用于比较的验证期相比，留出窗口较短，观测太少，难以区分策略优势已经衰减与策略只是经历了表现平常的一年。
#
# 这里无法证明带到留出期的配置就是正确选择。此前在验证期上作选择，候选池足够大，其最大值天然偏乐观；本笔记本继承了这个候选池，尚未作选择偏差修正。修正留待 [`20_strategy_analysis`](20_strategy_analysis.ipynb)。
#
# 使用相同配置重跑不会增加计算开销，结果也幂等：回测哈希不变，系统直接返回已经登记的运行。配置不同则会被拒绝，原因见 18。
#
# **下一步：** [`20_strategy_analysis`](20_strategy_analysis.ipynb)。
