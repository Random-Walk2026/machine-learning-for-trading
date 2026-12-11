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
# <a id="crypto-perpetuals-funding-holdout-backtest"></a>
#
# # 加密货币永续合约资金费：留出集回测
#
# **第 20 章 - 样本外评估**
#
# [`17_holdout_predictions`](17_holdout_predictions.ipynb) 使用 2024 年之前的历史数据重新拟合了所选配置，并保存了该配置对 2024-25 年的预测。本笔记本沿用该配置的仓位设置和叠加规则，根据这些预测进行模拟交易，并将结果登记在 `stage='holdout'` 下。
#
# **前置步骤：** [`17_holdout_predictions`](17_holdout_predictions.ipynb)。本笔记本不执行拟合。如果缺少所需的预测集，它会抛出异常，不会自行生成预测集。
#
# **范围：** 仅进行一次回测。与验证集结果的比较及该比较所需的校正由 [`19_strategy_analysis`](19_strategy_analysis.ipynb) 完成。

# %%
# 中文说明
# 加密货币永续合约资金费：留出集回测。
"""Crypto Perpetuals Funding: Holdout Backtest."""

import json
import sqlite3
import warnings

import polars as pl

warnings.filterwarnings("ignore")

from case_studies.crypto_perps_funding.funding_data import funding_rates_for_prices
from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    ensure_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import resolved_allow_short_selling, run_backtest
from case_studies.utils.conformal import (
    compute_holdout_conformal_widths,
    ensure_conformal_calibration_identity,
    holdout_conformal_embargo_steps,
)
from case_studies.utils.notebook_contracts import require_bool_parameter
from case_studies.utils.registry import (
    backtest_run_status,
    read_predictions,
    training_hash_from_spec,
)
from case_studies.utils.registry.maintenance import delete_backtest
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "crypto_perps_funding"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
MAX_SYMBOLS = 0
# 是否允许本次运行替换另一种策略的留出集回测。默认关闭。
# `17_holdout_predictions` 在模型端也使用同一个开关。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)


def _registered_holdout_backtests(case_dir, prediction_hash):
    # 中文说明
    # 已登记在某个留出集预测集名下的回测哈希值。
    """The backtest hashes already registered against one holdout prediction set."""
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as conn:
        rows = conn.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ? "
            "ORDER BY backtest_hash",
            (prediction_hash,),
        ).fetchall()
    return [{"backtest_hash": backtest_hash} for (backtest_hash,) in rows]


def _delete_holdout_backtest(case_dir, backtest_hash):
    # 中文说明
    # 删除一次已登记的留出集回测及其派生记录。
    #
    # 这里沿用 `17_holdout_predictions` 替换旧一代预测时的规则：如果旧的留出集结果已被看过，替换后又保留它供人查阅，就仍可能有人引用这个数值。
    #
    # `delete_backtest` 执行级联删除，根据数据库模式确定哪些表引用了该回测，并删除该回测的产物目录。
    """Remove one registered holdout backtest and the rows derived from it.

    Same rule as `17_holdout_predictions`' replacement of a superseded generation: a holdout
    result that has been observed and then left readable beside its replacement is still a
    number someone can quote.

    The cascade is `delete_backtest`, which derives the referencing tables from the schema and
    removes the backtest's artifact directory.
    """
    deleted = delete_backtest(case_dir / "run_log" / "registry.db", backtest_hash)
    for table, n in sorted(deleted.items()):
        # 显示文字：已从 `{table}` 中删除 `{n:>3}` 行
        print(f"  deleted {n:>3} from {table}")


# %% [markdown]
# <a id="1-the-configuration-and-the-predictions-it-produced-on-the-holdout"></a>
#
# ## 1. 所选配置及其在留出集上生成的预测
#
# 本笔记本确定所选配置的方法与 [`16_costs`](16_costs.ipynb) 和 [`17_holdout_predictions`](17_holdout_predictions.ipynb) 相同。这一设计确保三者运行同一配置，无须在笔记本之间复制哈希值。
#
# 该配置对应哪个留出集预测集，可以直接推导出来，无须遍历所有预测集。重新推导留出集训练规格，即可复现笔记本 17 登记的训练标识，因为推导过程是确定性的，所得规格也已纳入标识。因此，可以根据该标识和所选配置的检查点查到对应的预测集。如果在各个留出集预测集中搜索，就得猜测哪个属于该配置。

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
        "17_holdout_predictions first; this notebook does not fit."
    )
HOLDOUT_PREDICTION_HASH = match[0]

# 显示文字：所选配置： `{carrier['val_backtest_hash']}`  `{carrier['config_name']}` (`{LABEL}`)
print(f"Selected configuration: {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
# 显示文字：留出集训练标识：   `{holdout_training_hash}`
print(f"Holdout training:   {holdout_training_hash}")
# 显示文字：留出集预测标识： `{HOLDOUT_PREDICTION_HASH}`
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-what-the-allocator-needs-before-the-window-opens"></a>
#
# ## 2. 评估窗口开始前，权重分配器需要哪些数据
#
# 该配置使用 `mvo_ledoit_wolf` 分配权重。这是一种矩估计方法，它读取滚动窗口内的标的资产价格，根据其协方差计算权重。评估期重新开始时，滚动窗口不会随之重置。如果只加载留出集切片，首次调仓就没有历史数据可供估计，加载器只得在预热期用中位数填补缺失值。这样，留出集最初几周的交易权重就无法反映资产间的协方差，所得夏普比率衡量的也就是这一后备方案的表现。
#
# 因此，加载价格时采用与验证阶段相同的分配器回看期。`setup.yaml` 声明了 `allocator_lookback: 240`，即 240 根八小时 K 线，约八十天。加载器将取数起点向前延长一个回看期，终点仍限定在规定的窗口结束时刻。额外加载的前段数据仅供滚动窗口使用，不计入收益汇总，因为引擎只汇总预测所对应的调仓时间戳上的收益。
#
# 由于所选配置是在运行时确定的，并不固定，代码保留了下方的共形分支，但当前配置不会启用它。`conformal_weighted` 根据模型已有的预测残差确定仓位。留出集的每一期收益都在评估窗口内才实现，因此没有可供预先校准的留出集残差。如果选中共形配置，就会用验证集残差校准，并设置覆盖标签预测期的隔离期。当前配置根据价格的统计矩分配权重，完全不需要校准。

# %% tags=["results"]
strategy = strategy_view(json.loads(carrier["spec_json"]))
allocation = strategy.get("allocation") or {}
warmup = strategy_warmup_periods({"allocation": allocation} if allocation else {})
NEEDS_CALIBRATION = allocation.get("method") == "conformal_weighted"
embargo_steps = holdout_conformal_embargo_steps(CASE_STUDY_ID, LABEL) if NEEDS_CALIBRATION else 0
# 显示文字：权重分配器 `{allocation.get('method', 'equal_weight')!r}`，预热期为 `{warmup}` 根 K 线
print(f"Allocator {allocation.get('method', 'equal_weight')!r}, warmup {warmup} bars")
if NEEDS_CALIBRATION:
    # 显示文字：共形配置：隔离期为 `{embargo_steps}` 个观测值，区间宽度将在下方写入。
    print(
        f"  conformal configuration: embargo {embargo_steps} observation(s), widths written below."
    )
else:
    # 显示文字：无须校准，仓位大小根据预热窗口内价格的统计矩确定。
    print("  needs no calibration; sized from price moments over the warmup window.")

# %% [markdown]
# <a id="3-the-backtest"></a>
#
# ## 3. 回测
#
# 回测使用所选配置自身的策略规格，将其重新指向留出集预测集和留出集价格窗口。其余设置均保持不变：沿用原有的信号、权重分配器和 `time_exit_20` 叠加规则，佣金和滑点采用 `setup.yaml` 声明的水平。本案例的所有验证结果都已扣除按这些水平计算的成本，[`16_costs`](16_costs.ipynb) 遍历的参数网格也包含这些水平。
#
# 本次运行登记在 `stage='holdout'` 下。登记系统根据预测集所属的数据划分推导该值，无须在此指定。
#
# 同一留出集窗口每次只保留一个回测，原因与笔记本 17 每次只允许该窗口保留一代预测相同。笔记本 17 检查的是模型，即训练标识和检查点，无法识别这里的变化：更换权重分配器、叠加规则或成本水平，留出集预测仍然相同，回测结果却会不同。
#
# 有两个字段需要重新计算。`input_identity` 记录本次运行实际读取的数据摘要，这里包括价格面板和官方资金费结算数据，而所选配置中的原有记录描述的是验证窗口。如果照搬，记录列出的输入就不是本次运行实际用过的数据。下游使用者将价格摘要与标准摘要核对时，就会拒绝这样的记录。因此，这两个摘要都根据留出集的数据表重新计算。
#
# 除计算摘要外，还要将资金费结算数据传给回测执行器。本案例研究的是持仓期间产生的现金流，交易本身不会触发这笔现金流。每个验证结果都已计入头寸实际支付或收到的资金费。如果留出集回测漏掉资金费，就相当于用剔除了核心现金流的策略与保留该现金流的策略作比较。
#
# 检查看的是回测哈希值，无须逐字段比较。按设计，凡是会改变结果的输入都纳入该哈希值；如果逐个指定要检查的字段，就必须确保每个字段都选得正确。哈希值在回测开始前就已确定，因此只有先判定是否允许运行，才会在留出集上进行评估。哈希值来自 `backtest_run_status`，回测执行器自身也调用它，因此前置检查和执行器对回测标识的判定必然一致。回测完成后，程序还会用断言确认两者仍然一致，因为一旦前置检查悄然失去预判哈希值的能力，就会在看似正常的情况下放行所有回测。

# %% tags=["results"]
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    LABEL,
    split="holdout",
    warmup_periods=warmup,
    max_symbols=MAX_SYMBOLS,
)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
funding_rates = funding_rates_for_prices(prices)
# 显示文字：价格： `{len(prices):,}` 行，`{prices['symbol'].n_unique():,}` 种资产
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique():,} assets")
# 显示文字：资金费： `{funding_rates.height:,}` 笔结算，涵盖 `{funding_rates['symbol'].n_unique():,}` 个标的
print(
    f"Funding: {funding_rates.height:,} settlements over "
    f"{funding_rates['symbol'].n_unique():,} names"
)
# 显示文字：预测： `{predictions.height:,}` 行，`{predictions['timestamp'].n_unique():,}` 个时间戳
print(f"Predictions: {predictions.height:,} rows, {predictions['timestamp'].n_unique():,} stamps")

spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    json.loads(carrier["spec_json"]),
    prices=prices,
    prediction_hash=HOLDOUT_PREDICTION_HASH,
    initial_cash=bt_config.initial_cash,
)
spec["chapter"] = "ch20"
spec["input_identity"] = {
    **spec.get("input_identity", {}),
    "prices": value_digest(prices),
    "funding_rates": value_digest(funding_rates),
}
if NEEDS_CALIBRATION:
    spec = ensure_conformal_calibration_identity(spec, holdout_embargo_steps=embargo_steps)

spec["backtest_config"]["account"]["allow_short_selling"] = resolved_allow_short_selling(spec, None)
prospective_hash = backtest_run_status(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH, spec).backtest_hash
superseded_backtests = sorted(
    {
        row["backtest_hash"]
        for row in _registered_holdout_backtests(CASE_DIR, HOLDOUT_PREDICTION_HASH)
    }
    - {prospective_hash}
)
require_bool_parameter("REPLACE_HOLDOUT", REPLACE_HOLDOUT)
if superseded_backtests and not REPLACE_HOLDOUT:
    raise RuntimeError(
        "the holdout window already carries a backtest of a different configuration: "
        + ", ".join(superseded_backtests)
        + f". This run would register {prospective_hash} and has not run. Set "
        "REPLACE_HOLDOUT=True to discard the earlier one, or leave the selection where it was."
    )
for backtest_hash in superseded_backtests:
    # 显示文字：正在替换留出集回测 `{backtest_hash}`
    print(f"REPLACING holdout backtest {backtest_hash}")
    _delete_holdout_backtest(CASE_DIR, backtest_hash)

# 前置检查已通过，本次运行将予以登记，确定仓位大小所用的产物应与该预测集存放在一起。如果在检查前写入，就会覆盖已登记回测确定仓位时使用的校准数据，而随后的检查仍可能拒绝本次运行。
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
    # 显示文字：共形区间宽度： `{widths.height:,}` 行，涵盖 `{widths['symbol'].n_unique():,}` 个标的，隔离期为 `{embargo_steps}` 个观测值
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
    funding_rates=funding_rates,
    register=True,
    initial_cash=bt_config.initial_cash,
    calendar=bt_config.calendar,
)
if result.backtest_hash != prospective_hash:
    raise RuntimeError(
        f"the guard predicted {prospective_hash} and the runner registered "
        f"{result.backtest_hash}. The guard decides what may run on the holdout, so a guard "
        "that no longer reproduces the runner's identity is not a smaller problem than the "
        "one it was written for."
    )
# 显示文字：留出集回测： `{result.backtest_hash}`
print(f"Holdout backtest: {result.backtest_hash}")

# %% [markdown]
# <a id="4-what-it-came-out-at"></a>
#
# ## 4. 回测结果
#
# 下面两个数值是同一策略在两个互不重叠的时期内的测量结果，两者之差不能用来估计策略优势衰减了多少。验证集数值是数千次回测排名中的最大值，因而受到筛选的影响。留出集数值来自单次测量，有其自身的抽样误差。即使策略优势尚未发生任何实际变化，这两种因素也会拉大两个数值之间的差距。
# [`19_strategy_analysis`](19_strategy_analysis.ipynb) 给出相应的区间估计，并对筛选效应进行校正。

# %% tags=["results"]
metrics = result.metrics
# 这里读取所选配置自身登记的夏普比率，而非配置解析函数报告的数值。`resolve_solvent_carrier` 报告的是基于共同时间戳计算的夏普比率，即只用所有候选配置都覆盖的时间戳对它们重新排名。该数值适合用来选择候选配置，却不适合与在完整留出集窗口上测得的夏普比率并列比较。两种验证集夏普比率都会输出，无须由其中一个推断另一个。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    carrier_sharpe, carrier_periods = conn.execute(
        "SELECT sharpe, n_periods FROM backtest_metrics WHERE backtest_hash = ?",
        (carrier["val_backtest_hash"],),
    ).fetchone()

# 显示文字：验证集 `{int(carrier_periods):,}` 个周期的夏普比率： `{carrier_sharpe:.3f}`
print(f"Validation Sharpe over its {int(carrier_periods):,} periods: {carrier_sharpe:.3f}")
# 显示文字：同一次运行按共同时间戳重新排名时的夏普比率： `{carrier['val_sharpe']:.3f}`
print(f"  the same run re-ranked on common support: {carrier['val_sharpe']:.3f}")
# 显示文字：留出集 `{int(metrics['n_periods']):,}` 个周期的夏普比率：      `{metrics.get('sharpe', float('nan')):.3f}`
print(
    f"Holdout Sharpe over {int(metrics['n_periods']):,} periods:      "
    f"{metrics.get('sharpe', float('nan')):.3f}"
)
# 显示文字：留出集：复合年增长率 `{metrics.get('cagr', float('nan')):.1%}`，最大回撤 `{metrics.get('max_drawdown', float('nan')):.2%}`，胜率 `{metrics.get('win_rate', float('nan')):.0%}`
print(
    f"Holdout: CAGR {metrics.get('cagr', float('nan')):.1%}, "
    f"max drawdown {metrics.get('max_drawdown', float('nan')):.2%}, "
    f"win rate {metrics.get('win_rate', float('nan')):.0%}"
)

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能说明什么，不能说明什么
#
# 本笔记本得出了所选配置在一段时期内的收益序列，本案例中的任何选择都没有用到这段时期的数据。这是留出集唯一能提供的结果。
#
# 这一结果不能证明选取该配置进行留出集评估是正确的。该配置是根据验证集结果从大量候选配置中选出的。候选配置如此之多，取最大值的做法本身就会使结果偏于乐观。本笔记本沿用这一候选范围，没有校正由此产生的偏差。[`19_strategy_analysis`](19_strategy_analysis.ipynb) 负责对虚高的表现作折减校正。
#
# 留出集评估仍可重新运行。如果所选配置发生变化，就删除这一代结果，再生成新一代结果。留出集并不会因这次使用而耗尽。
#
# **下一步：** [`19_strategy_analysis`](19_strategy_analysis.ipynb)。
