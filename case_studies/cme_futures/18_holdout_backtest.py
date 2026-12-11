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
# <a id="cme-futures-holdout-backtest"></a>
#
# # CME 期货：留出集回测
#
# **第 20 章 - 样本外评估**
#
# [`17_holdout_predictions`](17_holdout_predictions.ipynb) 用留出窗口开始前的历史数据重新拟合了所选配置，并写入了该配置在窗口内的预测结果。本笔记本沿用本案例其余部分的头寸规模设定方法和成本假设，根据这些预测模拟交易，并登记回测结果。
#
# 这里不再做任何选择。预测、分配器、持仓集中度、调仓频率和交易费用都已在前面的笔记本中确定，本笔记本唯一的决定就是照原样应用它们。整个设计的用意就在于此：留出集结果的价值完全取决于能否做到不在看到结果后再做决定，而这里每留一个可调参数，就多留了一项决定。
#
# 这里只打印与验证集的对照结果，不作解读。两年内每周做一次决策，观测数约为一百。虽然比月度面板提供的观测多，但用这些观测估计夏普比率，所得区间仍然很宽。[`19_strategy_analysis`](19_strategy_analysis.ipynb) 将给出区间，并讨论据此可以得出哪些结论。
#
# **前置要求：** [`17_holdout_predictions`](17_holdout_predictions.ipynb)。
#
# **范围：** 一次回测。不做筛选，除并列打印两个数值外，不做其他比较。

# %%
# 中文说明
# CME 期货：留出集回测。
"""CME Futures: Holdout Backtest."""

import dataclasses
import json
import sqlite3
import warnings

import polars as pl

warnings.filterwarnings("ignore")

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import (
    get_backtest_config,
    load_backtest_prices_for,
    load_contract_specs_from_yaml,
    load_futures_market_contract,
)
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
    canonical_json,
    compute_hash,
    read_predictions,
)
from case_studies.utils.registry.maintenance import delete_backtest
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "cme_futures"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
MAX_SYMBOLS = 0
# 是否允许本次运行替换另一种策略的留出集回测。默认关闭，
# `17_holdout_predictions` 在模型端也使用同一开关。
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


# %% [markdown]
# <a id="1-the-configuration-and-the-predictions-it-produced-on-the-holdout"></a>
#
# ## 1. 所选配置及其在留出集上的预测
#
# 这里确定所选配置的方法与 [`16_costs`](16_costs.ipynb) 和 [`17_holdout_predictions`](17_holdout_predictions.ipynb) 相同。因此，三份笔记本运行同一配置是由设计保证的，无须在它们之间复制哈希值。
#
# 哪个留出集预测集属于该配置，可以直接推导出来，无须遍历查找。重新推导留出集训练规格，即可复现 15 中登记的训练标识，因为推导过程是确定的，且训练标识涵盖了这份规格。因此，可用该标识和所选配置的检查点查到相应的预测集。如果遍历留出集预测集，就得猜测哪一个属于该配置，而本案例的注册表中确实还存有一个不属于该配置的旧预测集。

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
        "17_holdout_predictions first; this notebook does not fit."
    )
HOLDOUT_PREDICTION_HASH = match[0]

# 显示文字：所选配置：`{carrier['val_backtest_hash']}`  `{carrier['config_name']}` (`{LABEL}`)
print(f"Selected configuration: {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
# 显示文字：留出集训练：   `{holdout_training_hash}`
print(f"Holdout training:   {holdout_training_hash}")
# 显示文字：留出集预测： `{HOLDOUT_PREDICTION_HASH}`
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-calibrating-the-allocator-on-validation-residuals-only"></a>
#
# ## 2. 仅用验证集残差校准分配器
#
# 这种配置根据保形预测区间的宽度确定头寸规模，区间宽度则用模型以往的预测误差校准。留出集上没有可用的误差：只有等到相应收益实际实现后，才能使用该预测误差，而留出集的每一笔收益都在待评估窗口内实现。因此，区间宽度取自验证集预测的残差，这些残差是分配器在窗口起点就能获得的信息。
#
# 这里确实要剔除边界处的验证集观测，剔除多少取决于筛选配置时采用的预测期限。之所以设置隔离期，是因为记在 `t` 时点的残差衡量的是在 `(t, t+h]` 期间实现的收益。因此，验证期末尾的残差涉及留出窗口内的价格。如果用这些残差确定留出集的头寸规模，就会用到留出集的价格信息。这是日频面板，两个标签都声明了 `h > 0`：`fwd_ret_5d` 的隔离期为 5 个交易日，`fwd_ret_21d` 为 21 个交易日。这些值直接从 `conformal.py` 中已审核的表读取，无须在此另行定义。因此，要舍弃验证集最后一周或最后一个月的残差，因为标签的定义确实会造成这种信息泄漏，并未排除它。
#
# 这些要求都不适用于实际选中的配置。该配置使用 `hrp` 分配头寸，根据协方差确定头寸规模，无须使用区间宽度。因此，下文的 `NEEDS_CALIBRATION` 为假，不计算也不写入区间宽度。保留本节，是因为所选配置由注册表确定，重新运行参数搜索可能会选中采用保形预测的配置。届时，在留出集上确定头寸规模就要遵守上述隔离期。
#
# 这里先推导隔离期，因为下文构建回测标识时要用到它。区间宽度本身不在这里写入：写入会替换已登记回测确定头寸规模时使用的文件，而第 3 节的替换检查随后仍可能拒绝本次运行。按原来的顺序，已登记的留出集回测会指向已不存在的校准结果。因此，写入操作已移到检查之后，只有本次运行获准登记，才会覆盖原有文件。

# %% tags=["results"]
allocation = strategy_view(json.loads(carrier["spec_json"])).get("allocation") or {}
NEEDS_CALIBRATION = allocation.get("method") == "conformal_weighted"
embargo_steps = holdout_conformal_embargo_steps(CASE_STUDY_ID, LABEL) if NEEDS_CALIBRATION else 0
if NEEDS_CALIBRATION:
    # 显示文字：保形预测配置：隔离 `{embargo_steps}` 个观测，区间宽度将在下文写入。
    print(f"Conformal configuration: embargo {embargo_steps} observation(s), widths written below.")
else:
    # 显示文字：分配器 `{allocation.get('method', 'equal_weight')!r}` 无须校准。
    print(f"Allocator {allocation.get('method', 'equal_weight')!r} needs no calibration.")

# %% [markdown]
# <a id="3-the-backtest"></a>
#
# ## 3. 回测
#
# 回测沿用所选配置自身的策略规格，只将其指向留出集预测集和留出集价格窗口。其余设置均不变。佣金和滑点采用 `setup.yaml` 声明的水平，本案例的每项验证结果都已扣除按这些水平计算的成本，[`16_costs`](16_costs.ipynb) 搜索的参数网格也包含这些水平。
#
# 本次运行登记在 `stage='holdout'` 下。注册表根据预测集所属的数据划分推导该值，无须在这里指定。
#
# 有一项信息不在哈希值的覆盖范围内：采用保形预测的配置从预测集旁的文件读取区间宽度，而回测标识涵盖分配器声明的参数，却不涵盖生成这些宽度所用的校准信息。改变隔离期，哈希值仍然不变，于是系统可能返回一个已登记的运行结果，而它所对应的输入已不存在。此时注册表会拒绝覆盖，不接受冲突双方中的任何一方，这个问题也就随之显现。因此，要重新校准本案例的留出集，必须先删除已登记的运行记录。[`17_holdout_predictions`](17_holdout_predictions.ipynb) 的第 3 节在替换上一代结果时也采用同一规则。

# %% tags=["results"]
# 这种配置必须在窗口前补入预热数据。`hrp` 根据滚动窗口估计的协方差确定头寸规模，如果从留出窗口起点才开始加载价格，就没有历史数据可供估计。
# 这时，`compute_hrp_weights` 会退回到等权分配，直到积累了足够的历史数据来估计协方差。因此，留出期最初几周会按不同于所选规则的方式分配头寸：这相当于换了一个分配器，而不只是原分配器的效果变差。相比之下，验证期的每个权重都由所选配置本身给出。策略规格没有记录两次运行之间的这一差异，第 4 节的比较就会把它计入策略衰减。
#
# `strategy_warmup_periods` 读取已确定的分配设置，对任何无须估计统计矩的分配器都返回 0。因此，这里无条件调用，无须按配置设置分支：如果重新运行参数搜索后选中等权配置，同一调用就会返回 0。
#
# 预热期不计入收益。加载器不限制窗口起点，终点仍以标准窗口的终点为限。引擎只在预测数据所带的调仓时间戳上汇总收益，因此额外的历史数据只供分配器的滚动窗口使用，留出期开始前的数据均不计入评估。
warmup_periods = strategy_warmup_periods({"allocation": allocation})
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    LABEL,
    split="holdout",
    warmup_periods=warmup_periods,
    max_symbols=MAX_SYMBOLS,
)
# 显示文字：分配器预热：使用窗口开始前 `{warmup_periods}` 期的历史数据
print(f"Allocator warmup: {warmup_periods} period(s) of pre-window history")
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
# `13_backtest` 说明，面向读者的数据行使用 `product`，共用接口则将其转换为引擎使用的 `symbol` 键，因此传入的价格数据框可能带有其中任一列。
# 这里从数据框获取实际列名，避免因预设列名而悄无声息地漏报结果。
_ENTITY_COL = next(c for c in ("product", "symbol") if c in prices.columns)
# 显示文字：价格：`{len(prices):,}` 行，`{prices[_ENTITY_COL].n_unique():,}` 个 `{_ENTITY_COL}`
print(f"Prices: {len(prices):,} rows, {prices[_ENTITY_COL].n_unique():,} {_ENTITY_COL}s")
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
# 期货回测需要合约规格，这里是流程末段唯一必须手动恢复合约规格的地方。对于已经规范化的回测规格，`ensure_backtest_spec` 是幂等的：它创建深拷贝，只更新预测哈希值。对其他所有案例而言，这样处理都是正确的，因此 `etfs/19_holdout_backtest` 到这一步就够了。CME 案例是例外：`research/strategy.py` 只为 `cme_futures` 加载合约规格，而且只有从头构建回测规格时才会加载，克隆现有规格不会走这条路径。
#
# 四个条目中有两个由价格数据框决定，因此应取自留出集，而不能取自克隆这份规格时使用的原运行记录。加载 `futures_market` 时依据的是实际有价格数据的品种。如果留出窗口与验证窗口涵盖的品种不同，克隆得到的值就会包含本次运行不交易的合约。合约规格本身来自
# from a static YAML and the entity contract is a fixed key mapping, so those two carry
# 原样沿用。这里仍将它们重新写入，不依赖克隆得到的值，因为一份规格如果一半来自克隆、一半来自留出集，核查起来会更困难。
#
# 如果省略这一步，引擎就收不到合约乘数、最小价格变动单位或保证金表，规格的哈希值却仍表明引擎收到了这些信息。回测不会报错，而是会用错误的单位计算留出集盈亏，再将其与单位正确的验证结果比较。
contract_specs = load_contract_specs_from_yaml()
serialized_contract_specs = {
    symbol: dataclasses.asdict(contract_spec) for symbol, contract_spec in contract_specs.items()
}
futures_market = load_futures_market_contract(
    prices.get_column("symbol").unique().sort().to_list()
    if "symbol" in prices.columns
    else prices.get_column("product").unique().sort().to_list()
)
identity = spec.setdefault("input_identity", {})
identity["contract_specs"] = compute_hash(canonical_json(serialized_contract_specs))
identity["futures_market"] = compute_hash(canonical_json(futures_market))
# 第三个条目 `prices` 也会出现与另外两项同类的错误：从验证运行克隆过来的是验证集价格数据框的摘要，而本次回测实际使用的是留出集价格数据框。这样一来，记录就会声称本次运行读取了实际并未读取的价格。`us_equities_panel/22_strategy_analysis.py` 展示了下游代码如何专门核查这一点。
#
# 摘要以采用引擎键名的数据框为准。对 CME 而言，就是将面向读者的数据框中的 `product` 重命名为 `symbol`。在 `_build_spec` 计算摘要之前，`research/strategy.py::_engine_prices` 会执行这项重命名，因此不能直接用刚加载的数据框计算摘要。
engine_prices = prices.rename({"product": "symbol"}) if "product" in prices.columns else prices
identity["prices"] = value_digest(engine_prices)
spec["futures_market"] = futures_market
spec["entity_contract"] = {
    "reader_key": "product",
    "engine_key": "symbol",
    "mapping": "one_to_one_at_backtest_boundary",
}
# 这里先将隔离期写入规格，再计算规格的哈希值。区间宽度是本次回测的一项输入，取决于隔离期，因此两个不同的隔离期对应两个结果，不应共用同一标识。此前它们却共用标识：更改隔离期后，哈希值仍然不变，注册表因而拒绝覆盖已登记的运行记录，不接受冲突双方中的任何一方。
# 隔离期由本笔记本记录，而不在 `run_backtest` 内部记录，因为其他调用方会自行构建已确定的规格，计算其哈希值，再与运行器返回的结果比较。如果运行器事后再添加一个键，这些比较就会失败。
if NEEDS_CALIBRATION:
    spec = ensure_conformal_calibration_identity(spec, holdout_embargo_steps=embargo_steps)

# 留出窗口一次只保留一个回测，原因与 `17` 一次只允许保留一代预测相同。`17` 检查的是模型，即训练标识和检查点，无法发现这里的变化：更换分配器、叠加规则、成本水平或校准设置，都不会改变留出集预测，却会使同一组预测产生不同的回测结果。
#
# 检查依据是回测哈希值，无须逐字段比较。按设计，凡是会改变结果的输入都参与哈希计算。如果改为指定字段逐一检查，就必须正确识别所有相关字段。最初的实现只比较 `strategy`，因而漏掉了位于该配置块之外的成本配置和校准标识。
#
# 哈希值在运行前就已确定，因此在判定能否运行之前，不会在留出集上做任何评估。该值来自 `backtest_run_status`，运行器本身也调用它来判断某份规格是否已经登记。只有调用同一函数，才能确保检查逻辑和运行器对标识的判定一致。此前在这里根据各组成部分重建哈希值，预判得到的是 f23ff90cf518，运行器得到的却是 b2acfd5420c8。
# 运行结束后还会通过断言确认两者仍然一致，因为如果检查逻辑已无法正确预判哈希值，却没有报错，它看似正常，实际上会放行所有运行。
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
    deleted = delete_backtest(CASE_DIR / "run_log" / "registry.db", backtest_hash)
    for table, n in sorted(deleted.items()):
        # 显示文字：已从 `{table}` 删除 `{n:>3}` 条记录
        print(f"  deleted {n:>3} from {table}")

# 替换检查已通过，本次运行将予以登记，因此预测集旁应保存本次运行确定头寸规模时所用的区间宽度。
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
    # 显示文字：保形预测区间宽度：`{widths.height:,}` 行，涵盖 `{widths[next((c for c in ('product', 'symbol') if c in widths.columns))].n_unique():,}` 项资产，隔离 `{embargo_steps}` 个观测
    print(
        f"Conformal widths: {widths.height:,} rows over "
        f"{widths[next(c for c in ('product', 'symbol') if c in widths.columns)].n_unique():,} "
        f"assets, embargo {embargo_steps} observation(s)"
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
    contract_specs=contract_specs,
)
if result.backtest_hash != prospective_hash:
    raise RuntimeError(
        f"the guard predicted {prospective_hash} and the runner registered "
        f"{result.backtest_hash}. The guard decides what may run on the holdout, so a guard "
        "that no longer reproduces the runner's identity is not a smaller problem than the "
        "one it was written for."
    )
# 显示文字：留出集回测：`{result.backtest_hash}`
print(f"Holdout backtest: {result.backtest_hash}")

# %% [markdown]
# <a id="4-what-it-came-out-at"></a>
#
# ## 4. 回测结果
#
# 下面两个数值衡量的是同一策略在两个互不重叠时期的表现，两者之差不能用来估计策略衰减。验证值取自一千多次回测排名中的最高值，因此受筛选影响。留出集数值则是用 2024 年和 2025 年各交易日的数据做的一次测量，因此带有该窗口的抽样误差。即使策略优势尚未发生任何实质变化，这两个因素各自也会拉大两者的差距。[`19_strategy_analysis`](19_strategy_analysis.ipynb) 将给出两者的区间估计，并进行配对比较。

# %% tags=["results"]
metrics = result.metrics
# 这里取所选配置自身登记的夏普比率，与配置解析函数报告的值有所区别。`resolve_solvent_carrier` 报告的是在共同样本上计算的夏普比率：它只用所有候选配置均覆盖的时间戳，对采用保形预测的候选配置重新排名。这个数值适合用来筛选候选配置，却不适合与按完整留出窗口计算的夏普比率并列比较。这里同时打印两个验证值，无须从其中一个推断另一个。
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as conn:
    carrier_sharpe, carrier_periods = conn.execute(
        "SELECT sharpe, n_periods FROM backtest_metrics WHERE backtest_hash = ?",
        (carrier["val_backtest_hash"],),
    ).fetchone()

# 显示文字：验证集 `{int(carrier_periods)}` 个交易日的夏普比率：  `{carrier_sharpe:.3f}`
print(f"Validation Sharpe over its {int(carrier_periods)} sessions:  {carrier_sharpe:.3f}")
# 显示文字：同一次运行在共同样本上重新排名时的夏普比率： `{carrier['val_sharpe']:.3f}`
print(f"  the same run re-ranked on common support: {carrier['val_sharpe']:.3f}")
# 显示文字：留出集 `{int(metrics['n_periods'])}` 个交易日的夏普比率：        `{metrics.get('sharpe', float('nan')):.3f}`
print(
    f"Holdout Sharpe over {int(metrics['n_periods'])} sessions:        "
    f"{metrics.get('sharpe', float('nan')):.3f}"
)
# 显示文字：留出集：复合年增长率 `{metrics.get('cagr', float('nan')):.1%}`，最大回撤 `{metrics.get('max_drawdown', float('nan')):.2%}`，胜率 `{metrics.get('win_rate', float('nan')):.0%}`
print(
    f"Holdout: CAGR {metrics.get('cagr', float('nan')):.1%}, "
    f"max drawdown {metrics.get('max_drawdown', float('nan')):.2%}, "
    f"win rate {metrics.get('win_rate', float('nan')):.0%}"
)
# 这里不报告交易次数或换手率。本案例采用的向量化调仓流程不记录这些指标。注册表中每次回测的 `num_trades` 都是 NULL，留出集和验证集均如此。如果用零代替未记录的交易次数，就会让人误以为策略从未交易。

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本的结果能说明什么，又不能说明什么
#
# 本笔记本得到了所选配置在一段时期内的收益率序列，本案例做任何选择时都没有使用该时期的数据。这是留出集唯一能提供的结果，其价值比表面看来要小。窗口涵盖从 2024-01-01 起两年内的所有交易日，有几百个观测，而非十来个。但这些是非每日调仓策略的日收益率，因此，按观测个数衡量会高估其中独立证据的数量。仅凭这些数据，仍不足以辨别策略的优势是否真的衰减，还是它只经历了表现平常的两年。
#
# 这些结果无法证明，将这个配置选入留出集评估是正确的。当初是在验证集上从大量候选配置中选出它的。候选池足够大，取其中的最大值本身就会使结果偏乐观。本笔记本沿用了这个候选池，并未校正由此产生的偏差。[`19_strategy_analysis`](19_strategy_analysis.ipynb) 会对这种高估作出校正。
#
# 留出集回测仍可重新运行。如果所选配置发生变化，就删除当代结果并生成新一代结果。留出集并未因为用过一次就耗尽。
#
# **下一步：** [`19_strategy_analysis`](19_strategy_analysis.ipynb)。
