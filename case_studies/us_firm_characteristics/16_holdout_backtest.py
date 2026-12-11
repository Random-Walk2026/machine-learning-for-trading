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
# <a id="us-firm-characteristics-holdout-backtest"></a>
#
# # 美国公司特征：留出期回测
#
# **第 20 章：样本外评估**
#
# [`15_holdout_predictions`](15_holdout_predictions.ipynb) 已在留出窗口之前的历史上重新拟合选中的配置，并写出留出期预测。本笔记本沿用案例其余部分的仓位和成本假设，根据这些预测交易，并登记结果。
#
# 这里没有筛选步骤。预测、配置方法、组合集中度、调仓频率及费用都由先前笔记本确定，本笔记本只负责原样应用。这正是设计的核心：留出结果有多少价值，取决于看过结果后有没有据此做新决定。在这里开放的任何一个可调设置都会变成一次事后决定。
#
# 打印与验证期的比较，但暂不解释。一年只有十二次月度决策。基于十二个观测估计的夏普比率能说明多少，会在 [`17_strategy_analysis`](17_strategy_analysis.ipynb) 中连同区间一起讨论。
#
# **留出窗口为 2016 年，在 `config/setup.yaml` 中声明为 `holdout_start` 2016-01-01 至 `holdout_end` 2016-12-31。** 数据是月频，`labels.rebalance_step` 为 1，所以策略每个月底作一次决定，窗口共十二次决策。十二这个数直接决定如何解读结果：第 4 节打印的每个数字都建立在这个样本量上，所以重点是这些数字还无法区分哪些情形。
#
# 留出一年而非五年，源于向前滚动设计。`evaluation` 声明十次划分，每折使用十年训练期和一年验证期，在始于 1996 年的面板上依次向前滚动。如果延长留出期，就得从用于选模型的十折中拿走这些年份；月频面板每年仅有有限次横截面，若再压缩，可能连可靠排名所需的数据都不够。这种选择的代价，正是本笔记本反复提到的采样误差。
#
# **前置条件：** [`15_holdout_predictions`](15_holdout_predictions.ipynb)。
#
# **范围：** 一次回测。除打印一对数字外，不再比较，也不作筛选。

# %%
# 中文说明
# 美国公司特征：留出期回测。
"""US Firm Characteristics: Holdout Backtest."""

import json
import sqlite3
import warnings

import polars as pl

warnings.filterwarnings("ignore")

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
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
from case_studies.utils.registry import backtest_run_status, read_predictions
from case_studies.utils.registry.maintenance import delete_backtest
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
MAX_SYMBOLS = 0
# 是否允许本次运行替代一个已登记的、属于**另一种策略**的留出期回测。默认关闭，与 `15_holdout_predictions` 在模型侧使用的开关相同。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)


def _registered_holdout_backtests(case_dir, prediction_hash):
    # 中文说明
    # 查询针对某个留出预测集合已经登记的回测哈希。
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
    # 删除一个已登记的留出期回测及由它派生的记录。
    #
    # 规则与 `15_holdout_predictions` 替代旧版时相同：被看过的留出结果若仍与替代版本并排可读，就仍是一个别人可以引用的数字。
    #
    # 级联操作由 `delete_backtest` 执行。它根据数据库结构找出所有引用该结果的表，并删除回测的产物目录。
    """Remove one registered holdout backtest and the rows derived from it.

    Same rule as `15_holdout_predictions`' replacement of a superseded generation: a
    holdout result that has been observed and then left readable beside its replacement is
    still a number someone can quote.

    The cascade is `delete_backtest`, which derives the referencing tables from the schema and
    removes the backtest's artifact directory.
    """
    deleted = delete_backtest(case_dir / "run_log" / "registry.db", backtest_hash)
    for table, n in sorted(deleted.items()):
        # 显示文字：已从 `{table}` 删除 `{n:>3}`
        print(f"  deleted {n:>3} from {table}")


# %% [markdown]
# <a id="1-the-configuration-and-the-predictions-it-produced-on-the-holdout"></a>
#
# ## 1. 所选配置及其在留出期生成的预测
#
# 与 [`14_costs`](14_costs.ipynb) 和 [`15_holdout_predictions`](15_holdout_predictions.ipynb) 使用相同的解析方法来确定所选配置，确保三处按构造运行同一配置，不必在笔记本间手工复制哈希。
#
# 所属的留出预测集合通过推导确定。重新推导留出训练规格可重现阶段 15 登记的训练标识，因为推导具有确定性，且相应内容属于标识的一部分。通过此标识及所选配置的检查点即可精确查找预测集合。若盲目搜索所有留出预测集合，就得猜哪个属于该配置，而且本案例登记库中确实有一个并不属于它的旧集合。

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

# %%
from case_studies.utils.registry import training_hash_from_spec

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
        "15_holdout_predictions first; this notebook does not fit."
    )
HOLDOUT_PREDICTION_HASH = match[0]

print(f"Carrier:            {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
# 显示文字：留出期训练：`{holdout_training_hash}`
print(f"Holdout training:   {holdout_training_hash}")
# 显示文字：留出期预测：`{HOLDOUT_PREDICTION_HASH}`
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-calibrating-the-allocator-on-validation-residuals-only"></a>
#
# ## 2. 仅用验证期残差校准配置方法
#
# 该配置使用共形预测区间宽度确定仓位，宽度根据模型此前犯下的误差校准。留出期内没有可用于事前校准的误差：只有对应收益实现后才知道误差，而每个留出收益都在被评估的窗口内部实现。所以宽度采用验证预测集合中的验证残差，这是配置方法在留出期开始时实际可以获得的历史。
#
# 共形预测区间围绕预测值展开；其宽度经过校准，使规定比例的过去误差落入以相同方式构造的区间。参数 `alpha` 是允许落在区间外的比例，因此 alpha 越小，区间越宽。宽度反映这个模型过去在这只股票上可能错多少，不能直接表示预期收益有多大。
#
# 因此 `conformal_weighted` 与 `score_weighted` 是不同策略。`score_weighted` 把更多资金投向预测收益更大的股票，`conformal_weighted` 则把更多资金投向预测历史上更可靠的股票。只有在模型信心碰巧与预测大小一致时，两者才会相同。在本面板上没有理由作这种假设：一家公司的特征可能暗示很高的预期收益，但它自身的残差历史可能很短，也可能十分分散。
#
# 宽度并不总由公司自身决定，这一点对公司数量如此多的面板尤为重要。`min_calibration_n` 指某只股票须积累多少个验证残差才能有自己的宽度。`compute_holdout_conformal_widths` 确实会从逐股票表中删除不足者，但它们**仍会获得宽度**：通过与留出期自身股票集合进行反连接，找回缺失股票，对经隔离筛选的所有验证残差统一计算一个分位数再分配给它们，产物记录为 `calibration_scope = "pooled"` 而非 `"symbol"`。因此覆盖稀薄的公司按本模型族的典型可靠性配置资金，仍会入选，每只已选股票都有宽度。`compute_conformal_weights` 依赖这一点：只要某个已选资产缺少宽度，就会抛错。
#
# 真正传递到组合权重中的信息更少。`compute_conformal_weights` 在每个时点于多头和空头侧分别对 `1 / width` 归一化，因此只有当月各侧内部宽度的横截面差别会改变权重。如果某月所有股票的宽度都差不多，包括大部分都使用汇总回退值的情形，配置就接近等权。宽度的整体水平不会进入权重。
#
# 边界处没有丢掉任何验证观测，原因是标签的定义。设置隔离期是因为在 `t` 观察的残差衡量在 `(t, t+h]` 实现的收益，所以若采用 `h > 0`，验证期末尾的残差可能延伸到留出窗口内，间接利用留出价格决定仓位。但本面板声明 `h = 0D`，各行按收益实际赚得的月份标记日期，所以当观察该行时，结果已经实现，不向后延伸。步数来自 `conformal.py` 中已复核、记录标签期限的表格。该表过去对这些标签记录为 1，导致校准丢掉最后一个月，实际上却没有需要用这种做法防范的信息泄漏。
#
# 在此先推导隔离期，因为下方的回测标识需将它纳入。宽度本身暂不写入：这会替代已登记运行用于定仓的产物，而第 3 节的替代检验仍可能拒绝新运行。按旧顺序就曾产生已登记回测仍指向某份不复存在的校准的情况，所以写入移至检验后，在允许本次登记前不会覆盖任何数据。

# %% tags=["results"]
allocation = strategy_view(json.loads(carrier["spec_json"])).get("allocation") or {}
NEEDS_CALIBRATION = allocation.get("method") == "conformal_weighted"
embargo_steps = holdout_conformal_embargo_steps(CASE_STUDY_ID, LABEL) if NEEDS_CALIBRATION else 0
if NEEDS_CALIBRATION:
    # 显示文字：采用共形宽度的策略：隔离期为 `{embargo_steps}` 个观测，宽度将在下方写入。
    print(f"Conformal carrier: embargo {embargo_steps} observation(s), widths written below.")
else:
    # 显示文字：配置方法 `{allocation.get('method', 'equal_weight')!r}` 无须校准。
    print(f"Allocator {allocation.get('method', 'equal_weight')!r} needs no calibration.")

# %% [markdown]
# <a id="3-the-backtest"></a>
#
# ## 3. 回测
#
# 使用所选配置自己的策略规格，将输入改为留出预测集合和留出价格窗口，其他部分不动。佣金与滑点均采用 `setup.yaml` 声明的水平，案例中的每项验证结果都已扣除同等费用，[`14_costs`](14_costs.ipynb) 的网格中也包含相同水平。
#
# 在此按顺序把完整策略放在一起，方便读者理解规格如何把预测变成交易，无需从前面四本笔记本自行拼凑。每月末模型给横截面中每家公司评分。`setup.yaml` 声明 `entry_logic: rank_top_k_long_bottom_k_short`，策略因此**做多排名最高的 `k` 只、做空最低的 `k` 只**，数量来自 `backtest.sweep.top_k_grid` 声明的网格 5、10、20 和 50。组合最多持有 `2k` 只，而非 `k` 只，两侧互不重叠：`build_target_weights` 将实际 `k` 限在横截面规模的一半，股票数为奇数时，正中间那家不选。配置方法根据分数或共形宽度在各侧分配权重，再分别归一化。最终得到当月一组权重，回测据此赚取每只股票在该月实现的前瞻收益。
#
# **`min_weight_change` 和 `min_trade_value` 在这里都不起作用。** 之所以要说明，是因为 `setup.yaml` 在 `backtest.rebalance.default` 下声明了两项设置。它们属于引擎成交路径的阈值：目标权重变化低于阈值时不转成订单。本案例运行 `_run_vectorized`，直接接收目标权重并计算收益与换手，根本不会收到这两个阈值。因此不会因交易量小而过滤交易，[`14_costs`](14_costs.ipynb) 的成本扫描会对完整的逐月权重变化收费。两个声明仍保留，是因为同一文件也驱动真正采用引擎成交路径的其他案例，它们在那里生效。这与 [`13_risk_management`](13_risk_management.ipynb) 保留 `MAX_SYMBOLS` 的理由相同。
#
# 运行登记在 `stage='holdout'` 下，归属由登记库根据预测集合的数据划分推导，不靠本笔记本自行指定。
#
# 有一项校准未必由旧哈希覆盖：共形配置从预测集合旁边的产物读取宽度，而回测标识覆盖配置方法声明的参数，却没有包含构造宽度所用的校准。只改变隔离期时旧哈希不变，登记库就可能返回一个依赖已不存在输入的旧结果。此状态会以拒绝覆盖的方式暴露，登记库不会贸然接受其中一方。因此要重新校准本案例的留出回测，必须先删除已登记运行。[`15_holdout_predictions`](15_holdout_predictions.ipynb) 的第 3 节对被替代版本采用相同规则。

# %% tags=["results"]
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="holdout", max_symbols=MAX_SYMBOLS)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
# 显示文字：价格：`{len(prices):,}` 行，`{prices['symbol'].n_unique():,}` 个资产
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique():,} assets")
# 显示文字：预测：`{predictions.height:,}` 行，`{predictions['timestamp'].n_unique()}` 个日期
print(f"Predictions: {predictions.height:,} rows, {predictions['timestamp'].n_unique()} dates")

spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    json.loads(carrier["spec_json"]),
    prices=prices,
    prediction_hash=HOLDOUT_PREDICTION_HASH,
    initial_cash=bt_config.initial_cash,
)
spec["chapter"] = "ch20"
# 这里在计算哈希之前把隔离期写入规格。宽度是回测输入，又取决于隔离期，所以两个不同隔离期应有不同结果标识。过去改变它后哈希不动，登记库只能拒绝覆盖已登记运行。由笔记本而非 `run_backtest` 内部写入，是因为别处的调用者会自行构建并计算已解析规格的哈希，然后与运行器答案比较；若运行器后来才增加键，这些比较会失败。
if NEEDS_CALIBRATION:
    spec = ensure_conformal_calibration_identity(spec, holdout_embargo_steps=embargo_steps)

# 此窗口一次只保留一个回测，与阶段 `15` 一次只允许一代预测的理由相同。阶段 `15` 检查的是模型，也就是训练标识和检查点，无法看到这里要区分的情况：改变配置方法、叠加风控、成本水平或校准，可以得到相同的留出预测，却从中产生不同的策略结果。
#
# 用回测哈希作检验。按构造，所有影响结果的输入都进入哈希；若逐字段列出，检查就必须不漏任何一项。早先版本只比较 `strategy`，漏掉了位于该区块之外的成本配置和校准标识。
#
# 在开始回测前就解析哈希，先确认是否允许，避免提前在留出数据上评估。标识来自 `backtest_run_status`，这是运行器自己判断规格是否已登记时调用的函数。直接调用它才能确保检查与运行器采用相同标识；此前在本地拼接各部分，推导出了 f23ff90cf518，而运行器得到 b2acfd5420c8。完成后还要断言两者一致，因为若预检已无法正确预测哈希，它表面正常，却可能放行所有请求。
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
    # 显示文字：正在替代留出期回测 `{backtest_hash}`
    print(f"REPLACING holdout backtest {backtest_hash}")
    _delete_holdout_backtest(CASE_DIR, backtest_hash)

# 已通过检查，本次运行将登记。现在写入的共形宽度才是与此预测集合配套、实际用于仓位配置的宽度。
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
    # 显示文字：共形宽度：`{widths.height:,}` 行、`{widths['symbol'].n_unique():,}` 只股票，隔离 `{embargo_steps}` 个观测
    print(
        f"Conformal widths: {widths.height:,} rows over "
        f"{widths['symbol'].n_unique():,} names, embargo {embargo_steps} observation(s)"
    )
    # 显示文字：calibration_n：中位数 `{widths['calibration_n'].median():.0f}`
    print(f"  calibration_n: median {widths['calibration_n'].median():.0f}")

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
        "that no longer reproduces the runner's identity is not a smaller problem than the "
        "one it was written for."
    )
# 显示文字：留出期回测：`{result.backtest_hash}`
print(f"Holdout backtest: {result.backtest_hash}")

# %% [markdown]
# <a id="4-what-it-came-out-at"></a>
#
# ## 4. 回测结果
#
# 下方两个数字是同一策略在互不重叠时期的测量，其差距不能直接解释为优势衰减的估计。验证结果从一千多次回测中选择最大值，带有选择效应；留出结果则只来自十二个月收益，带有十二个观测的采样误差。即使策略真正的优势毫无变化，这两方面也足以拉开数字。[`17_strategy_analysis`](17_strategy_analysis.ipynb) 将给出区间并作配对比较。
#
# 这里打印四项统计量，但它们在短窗口中的信息量不同。CAGR 是能产生窗口总收益的固定年化增长率。该窗口恰好一年，因此 CAGR 就是总收益本身，没有额外信息，仅为了与其他案例可比而报告。夏普比率是月均收益除以其标准差，再按 `setup.yaml` 声明的 `periods_per_year` 为 12 进行年化。只有十二个观测，估计标准误很大，区间可能覆盖很宽的数值范围，因此这里暂不解释。
#
# 最大回撤与胜率在短窗口中有不同性质，影响方向相反。最大回撤是权益曲线最大的峰谷跌幅，是实际经历的一次极端变动而非均值。即使窗口较短，该段期间确实回吐了多少仍有明确含义。胜率则是十二个月中正收益月份所占比例，只能按十二分之一的步长变化，也无法区分赢得很少与赢得很多的策略。应把它读作次数，而不是胜出的概率。

# %% tags=["results"]
metrics = result.metrics
# 这里使用选中配置自己登记的夏普比率。解析器 `resolve_solvent_carrier` 报告共同覆盖期的值，在所有候选都有观测的时间戳上重新排列共形配置。这适合用于候选之间的选择，但不宜和使用自身完整窗口的留出测量直接并列。两种数字都打印出来，无须从其中一个猜另一个。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    carrier_sharpe, carrier_periods = conn.execute(
        "SELECT sharpe, n_periods FROM backtest_metrics WHERE backtest_hash = ?",
        (carrier["val_backtest_hash"],),
    ).fetchone()

# 显示文字：验证期 `{int(carrier_periods)}` 个月的夏普比率：`{carrier_sharpe:.3f}`
print(f"Validation Sharpe over its {int(carrier_periods)} months:  {carrier_sharpe:.3f}")
# 显示文字：同一次运行按共同覆盖期重新排名时的夏普比率：`{carrier['val_sharpe']:.3f}`
print(f"  the same run re-ranked on common support: {carrier['val_sharpe']:.3f}")
# 显示文字：留出期 `{int(metrics['n_periods'])}` 个月的夏普比率：`{metrics.get('sharpe', float('nan')):.3f}`
print(
    f"Holdout Sharpe over {int(metrics['n_periods'])} months:        "
    f"{metrics.get('sharpe', float('nan')):.3f}"
)
# 显示文字：留出期：CAGR `{metrics.get('cagr', float('nan')):.1%}`，最大回撤 `{metrics.get('max_drawdown', float('nan')):.2%}`，胜率 `{metrics.get('win_rate', float('nan')):.0%}`
print(
    f"Holdout: CAGR {metrics.get('cagr', float('nan')):.1%}, "
    f"max drawdown {metrics.get('max_drawdown', float('nan')):.2%}, "
    f"win rate {metrics.get('win_rate', float('nan')):.0%}"
)
# 不报告成交笔数或换手指标。本案例使用的向量化调仓路径没有记录该项；登记库中所有回测，无论验证还是留出，`num_trades` 都为 NULL。如果用零代替未记录的计数，读者会误以为策略没有交易。

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能确立什么，又有哪些问题仍待回答
#
# 它为已选配置建立了一条收益序列，所用时段不曾参与本案例任何选择。这正是留出期能提供的证据，但其分量有限：一年月度调仓只有十二个观测，不足以区分策略确实衰减和它只是经历了普通的一年。
#
# 它不能证明把这个配置带进留出期就是正确决定。选择来自验证阶段，在足够大的候选池中取最大值天然会偏乐观。本笔记本继承了这一选择，并未就此校正。相应的膨胀调整由 [`17_strategy_analysis`](17_strategy_analysis.ipynb) 完成。
#
# 留出期流程仍可重跑。如果选择改变，会先删除这一代结果再生成另一代；从这个运行机制看，窗口尚未成为一次用完就不可再运行的资源。
#
# **下一步：** [`17_strategy_analysis`](17_strategy_analysis.ipynb)。
