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
# <a id="nasdaq-100-microstructure-risk-controls"></a>
#
# # 纳斯达克 100 微观结构：风险控制
#
# **第 19 章：风险管理**
#
# 本笔记本通过 ml4t-backtest 引擎，在资产配置阶段排名靠前的组合上检验**仓位层面的风险控制**。扫描三类规则：固定止损、跟踪止损（含按最大不利变动 MAE 校准的变体）和定时退出。每项规则都只平掉单个仓位，不叫停组合的其余部分；某只股票退出后，策略继续交易。
#
# **这里有两种时钟，下列所有阈值都按较快的时钟判断。** 策略每十五分钟*作一次决策*，即 `config/setup.yaml` 中的 `decision.cadence_by_label`，也是 `fwd_ret_15m` 所衡量的期限。引擎却每分钟*观察一次*：`config/backtest/base.yaml` 声明 `calendar.data_frequency: 1m`，经纪商模拟器每处理一根价格柱，就将仓位的 `bars_held` 推进一步。风险规则按观察时钟触发，正因如此，它能表达信号本身没有表达的动作。若止损只能在下一次再平衡时触发，那恰好也是策略本就要重新审视仓位的时刻。
#
# 组合级紧急停止开关，包括最大回撤熔断与每日亏损限额，在第 19 章 §19.8 中作为治理工具处理，这里不把它们当作可选超参数扫描。它们一旦触发就永久停交易，可能在排名中产生由零标准差引起的夏普异常值。参见引擎库的 `MaxDrawdownLimit`、`DailyLossLimit` 类（依然可用于治理）和 §19.8 的演示笔记本。
#
# 第 1–2 节生成风险叠加回测并写入登记表。第 3 节通过 `BacktestExplorer` 查询登记表进行分析。
#
# **学习目标**
# 1. 在引擎回测中应用仓位层面的止损、跟踪止损和定时退出。
# 2. 衡量各叠加规则如何改变净值曲线与回撤形态。
# 3. 识别能改善风险调整后收益、又不会使在场时间过度缩短的阈值。
#
# **书中位置**：第 19 章，第 19.3–19.6 节
#
# **先修条件**：已完成第 17 章资产配置扫描，且结果已存入 `registry.db`。

# %%
# 中文说明
# 纳斯达克 100 微观结构：风险控制。
"""NASDAQ-100 Microstructure: Risk Controls."""

import json
import time

import polars as pl

from case_studies.research import open_study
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
from case_studies.utils.backtest_runner import precompute_weights, run_backtest
from case_studies.utils.notebook_contracts import excluded_families
from case_studies.utils.registry import read_predictions, resolve_best_backtest_runs
from case_studies.utils.sweep_config import (
    calibrate_trailing_stops,
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
LABEL = ""
MAX_SYMBOLS = 0
# 零表示使用所有控制规则；正值分别限制仓位级与组合级规则的数量。
MAX_RISK_VARIANTS = 0
TOP_N_COMBOS = None
# 后续虽然不读取这两个名称，但必须保留绑定，测试框架才能强制预览并提供工作区；`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 恰好查找这两个参数。缺少它们会使正式分支在原处重新生成结果，而持续集成的检出目录没有生成文件所需的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析任何路径或读取注册表之前，先打开本案例。打开时会启用一个根目录，并在整个进程内重设 `ML4T_OUTPUT_DIR`。此后的每次 `get_case_study_dir` 调用、预测读取和注册表写入，都根据该变量解析路径。如果在这一行之前绑定 `CASE_DIR`，它就会指向已发布的注册表，而本笔记本会写入工作区，两边的路径始终对不上。这样一来，参数扫描查不到任何已登记的记录，凡是以另一根目录中的哈希值为条件的查询，也都会返回空结果。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
if not LABEL:
    LABEL = bt_config.primary_label

from case_studies.utils.backtest_loaders import VECTORIZED_CASE_STUDIES

IS_VECTORIZED = CASE_STUDY_ID in VECTORIZED_CASE_STUDIES
MODE_LABEL = "vectorized" if IS_VECTORIZED else "engine"
# 显示文字：案例研究：`{CASE_STUDY_ID}`，标签：`{LABEL}`，模式：`{MODE_LABEL}`
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}, mode: {MODE_LABEL}")
if excluded_families(CASE_STUDY_ID):
    # 显示文字：当前模型过滤：排除 `{', '.join(sorted(excluded_families(CASE_STUDY_ID)))}`，等待修正后重跑
    print(
        "Active-model filter: excluding "
        f"{', '.join(sorted(excluded_families(CASE_STUDY_ID)))} pending corrected reruns"
    )

# %% [markdown]
# <a id="1-load-the-allocation-stage-combinations"></a>
#
# ## 1. 加载资产配置阶段的组合
#
# 以下风险规则应用于资产配置阶段评分最高的回测。它们是固定的对照基础，保证各行间变化的只有叠加规则。
#
# 这个基础具体是什么？`15_portfolio_management` 是该阶段唯一生成程序，它登记的每行都在完整投资范围内，按 `equal_weight_top_k` 在每个决策时点再平衡。这里没有采用持仓槽位机制：该笔记本有意移除槽位，使配置器比较都基于简单的逐柱再平衡基准。因此，这里是在本案例换手最高的配置上衡量风险规则，提前退出在这类配置上的费用最高，可能提供的保护也最大。
#
# 本笔记本考察仓位叠加的运作方式，即固定止损、跟踪止损和定时退出分别如何改变结果分布。这里不作配置选择，基础策略的绝对成绩也不是研究重点；只在同一基准上比较两项叠加规则，不与流程中的其他运行混比。

# %%
top_combos = resolve_best_backtest_runs(
    CASE_STUDY_ID, LABEL, split="validation", stage="allocation", top_n=TOP_N_COMBOS
)

if top_combos.is_empty():
    msg = "No allocation-stage results found. Run the portfolio management notebook first."
    raise RuntimeError(msg)

for row in top_combos.iter_rows(named=True):
    spec = json.loads(row["spec_json"])
    alloc = strategy_view(spec).get("allocation", {}).get("method", "equal_weight")
    # 显示文字：夏普=`{row['sharpe']:.3f}`，配置器=`{alloc}`，bt_hash=`{row['backtest_hash'][:8]}`
    print(f"  Sharpe={row['sharpe']:.3f}  alloc={alloc}  bt_hash={row['backtest_hash'][:8]}")

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    warmup_periods=warmup_periods_for(CASE_STUDY_ID),
    max_symbols=MAX_SYMBOLS,
)

# `MAX_SYMBOLS` 会缩小价格面板，却没有传递到 `backtest_hash`，因此以同一组预测执行的缩减运行和完整运行会生成相同哈希，第二次只能拿到第一次的结果。`14_backtest` 和 `15_portfolio_management` 通过在所*构造*的规格中声明实际交易范围，赋予缩减运行独立标识。本笔记本却经由 `ensure_backtest_spec` 延用晋级配置的规格，而此接口没有对应参数，无法在这一步补上标识。因此正式层级必须拒绝缩减，防止局部扫描混入本书数字所据的登记表。本笔记本以 `register=True` 登记，而 `resolve_best_backtest_runs` 会在同阶段所有回测中取最高夏普，仅对十二只股票测出的夏普可能排在整个面板上的结果之前。持续集成使用带工作区的预览层级运行本笔记本，上方参数单元已对此安排，因此不影响缩减测试任务。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        ". A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )

# %% [markdown]
# <a id="mae-calibrated-trailing-stops"></a>
#
# ### 按最大不利变动校准跟踪止损
#
# `setup.yaml` 中声明的阈值是事先选定的整齐数值，选取时尚未做任何测量。要判断某个阈值是否有依据，需要考察价格路径本身的一个指标：**最大不利变动**是持有期限内出现的最深回撤。止损阈值设在该分布的主体范围内，就会提前平掉原本能够恢复的仓位；设在分布尾部之外，则根本不会触发。
#
# `calibrate_trailing_stops` 取 10、20 和 40 根行情柱这三种持有期限下 MAE 的第 10 和第 25 百分位数，将其转换为以 `trailing_mae_p10_h20` 等名称标识的阈值。下方单元格将这些阈值**追加**到已声明的网格中，保留原有阈值。随后对两类阈值都进行扫描，就能在同一基准上比较预设的整齐数值与校准所得的数值，无须预先断定哪一类更好。
#
# 与最大不利变动相对应的是最大有利变动，即同一持有期限内出现的最大未实现收益。这个指标可以用来校准止盈阈值。本笔记本只使用不利方向的变动来校准止损，因此没有用到最大有利变动。
#
# 采用向量化执行方式时，或载入的数据表中没有 `close` 列时，都会跳过校准。衡量最大不利变动需要知道仓位从建仓到平仓所经历的价格路径，而这两种情况下都无法观察到这条路径。

# %%
_position_grid = get_position_risk_controls(CASE_STUDY_ID)
if not IS_VECTORIZED and "close" in prices.columns:
    calibrated = calibrate_trailing_stops(prices)
    if calibrated:
        existing_thresholds = {rc.get("threshold", 0) for rc in _position_grid}
        new_calibrated = [c for c in calibrated if c["threshold"] not in existing_thresholds]
        position_controls = _position_grid + new_calibrated
        # 显示文字：MAE/MFE 校准新增 `{len(new_calibrated)}` 个阈值
        print(f"MAE/MFE calibration added {len(new_calibrated)} thresholds")
    else:
        position_controls = _position_grid
        # 显示文字：MAE/MFE 校准没有返回结果，使用标准网格
        print("MAE/MFE calibration returned no results; using standard grid")
else:
    position_controls = _position_grid
    # 显示文字：跳过 MAE/MFE 校准（价格表中没有 close 列）
    print("Skipping MAE/MFE calibration (no close column in prices)")

portfolio_controls = get_portfolio_risk_controls(CASE_STUDY_ID)
if MAX_RISK_VARIANTS > 0:
    position_controls = position_controls[:MAX_RISK_VARIANTS]
    portfolio_controls = portfolio_controls[:MAX_RISK_VARIANTS]
    # 显示文字：每类风险变体限制为 `{MAX_RISK_VARIANTS}` 个
    print(f"Risk variants limited to {MAX_RISK_VARIANTS} each")

# %% [markdown]
# <a id="2-risk-overlay-sweep"></a>
#
# ## 2. 扫描风险叠加规则
#
# 对每个领先组合，先运行一次不带风险规则的基准回测，再对每种仓位级风控规则分别运行一次回测。
#
# 组合同时做多和做空，`get_backtest_config("nasdaq100_microstructure").long_short` 为 `True`。因此，以下每条规则都分多头和空头两种情形，引擎均已实现。
#
# - **固定止损**：在仓位基准价的亏损方向上，按固定百分比设定止损价。行情柱的价格区间一旦触及该价位便平仓。多头的止损价低于基准价，由柱内最低价触发；空头的止损价高于基准价，由柱内最高价触发。默认以成交价为基准，若 `stop_level_basis` 指定使用信号价，则以信号价为基准。止损在柱内触发，因此即使价格穿过止损位后又在收盘前恢复，仓位仍会平掉。规则只衡量相对基准价的绝对亏损，与此前的价格路径无关。若多头一度上涨百分之四，随后将涨幅全部回吐，此时相对基准价仍无亏损，固定止损便不会触发。
# - **跟踪止损**：当价格从*建仓以来*达到的最有利价位回撤至设定阈值时平仓。多头参考最高价，空头参考最低价。由于参照价位随行情移动，跟踪止损能为未实现收益设定下限，也能识别上述多头回吐百分之四涨幅的情形。默认采用上一根行情柱的水位，这一时序由 `TrailStopTiming` 选择。设定的阈值网格为 1% 至 20%，比固定止损的 3% 至 15% 更宽，因为从最有利价位算起的回撤与从入场价算起的亏损不在同一尺度上。
# - **定时退出**：经过固定根数的观察柱后平仓。本案例采用一分钟行情，因此柱数就是分钟数。设定的网格为 10、20 和 40 分钟，刻意在决策周期两侧都设置了阈值。定时退出规定的是持仓时长的*上限*，绝不会延长持仓。策略照常再平衡，股票一旦跌出目标组合，无论是否达到时限都会平仓。因此，三种设置中只有 `time_exit_10` 会约束它所作用的每个仓位：平仓时，距离入场信号所预测的十五分钟结果揭晓还有五分钟。另外两个时限只会约束那些按信号原本会跨过一个或数个后续决策时点的仓位。
#
# 每次触发规则只平掉一个仓位。策略继续持有其余仓位，并在下一次再平衡时对新标的建仓。每次触发退出都增加了一次信号原本没有要求的往返交易。无论原本是否真的会出现这笔亏损，策略都要承担价差与市场冲击成本。这是网格中每一行所体现的权衡，也解释了为什么一条规则可以减小回撤，却同时降低夏普比率。

# %% [markdown]
# <a id="run-a-single-risk-overlay-backtest"></a>
#
# ### 运行单项风险叠加回测
#
# 辅助函数在基础规格上应用一种仓位风险规则（固定止损、跟踪止损或定时退出），并执行回测。


# %%
def run_risk_backtest(rc, base_spec, pred_hash, predictions, combo_weights, level="position"):
    # 中文说明
    # 运行一项风险叠加回测，成功时返回 True。
    """Run one risk-overlay backtest. Returns True on success."""
    spec_risk = clone_backtest_spec(base_spec)
    spec_risk["chapter"] = "ch19"

    if level == "position":
        rule_key = "bars" if rc["type"] == "time_exit" else "threshold"
        spec_risk["strategy"]["risk"] = {
            "name": rc["name"],
            "position_rules": [{"type": rc["type"], rule_key: rc[rule_key]}],
        }
    else:
        spec_risk["strategy"]["risk"] = {
            "name": rc["name"],
            "portfolio_limits": [{"type": rc["type"], "threshold": rc["threshold"]}],
        }

    try:
        result = run_backtest(
            CASE_STUDY_ID,
            pred_hash,
            spec_risk,
            prices=prices,
            predictions=predictions,
            label=LABEL,
            register=True,
            initial_cash=bt_config.initial_cash,
            calendar=bt_config.calendar,
            precomputed_weights=combo_weights,
        )
        # 显示文字：`{rc['name']}`：夏普=`{result.metrics.get('sharpe', 0):.3f}`，最大回撤=`{result.metrics.get('max_drawdown', 0):.2%}`
        print(
            f"    {rc['name']}: Sharpe={result.metrics.get('sharpe', 0):.3f}, "
            f"MaxDD={result.metrics.get('max_drawdown', 0):.2%}"
        )
        return True
    except Exception as e:
        print(f"    {rc['name']}: FAILED — {e}")
        return False


# %%
n_done = 0

for combo_idx, combo_row in enumerate(top_combos.iter_rows(named=True)):
    pred_hash = combo_row["prediction_hash"]
    base_spec = ensure_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        json.loads(combo_row["spec_json"]),
        prices=prices,
        prediction_hash=pred_hash,
        initial_cash=bt_config.initial_cash,
    )
    alloc_method = strategy_view(base_spec).get("allocation", {}).get("method", "equal_weight")
    predictions = read_predictions(CASE_STUDY_ID, pred_hash)

    t0 = time.time()
    combo_weights = precompute_weights(
        predictions, base_spec, prices, label=LABEL, case_study=CASE_STUDY_ID
    )
    # 显示文字：组合 `{combo_idx + 1}`/`{len(top_combos)}`：`{alloc_method}`；权重预计算耗时 `{time.time() - t0:.0f}` 秒
    print(
        f"  Combo {combo_idx + 1}/{len(top_combos)}: {alloc_method} — "
        f"weights precomputed in {time.time() - t0:.0f}s"
    )

    if not IS_VECTORIZED:
        for rc in position_controls:
            n_done += run_risk_backtest(
                rc, base_spec, pred_hash, predictions, combo_weights, "position"
            )

    for rc in portfolio_controls:
        n_done += run_risk_backtest(
            rc, base_spec, pred_hash, predictions, combo_weights, "portfolio"
        )

# 显示文字：风险扫描结束：`{n_done}` 项回测
print(f"\nRisk sweep complete: {n_done} backtests")

# %% [markdown]
# <a id="3-risk-impact-analysis"></a>
#
# ## 3. 分析风险控制的影响
#
# 本节**只读**：查询登记表中风险叠加的结果，并相对资产配置阶段的基准计算影响。
#
# 主要指标 `sharpe_delta` 是添加叠加规则后夏普的变化；参照值是它所作用的资产配置在无叠加时的夏普，按预测与配置器严格匹配。有了对应基准才算差值：每个组合有自身的配置方法与信号，若拿另一组合的无叠加基准作比较，就会把两项策略本身的差异错误归于风控规则。
#
# 两列记录权衡中的两个方向，必须一起报告。`max_drawdown` 是叠加规则想要降低的量，规则若不能降低它，就没起到应有作用。`sharpe` 体现所付代价，来自额外退出带来的往返交易和退出后直到下一决策时点的离场时间。对日内策略，后一环节尤其显著：一分钟观察频率下阈值若太紧，普通的十五分钟价格起伏也会触发，每次都付出一次完整往返的代价，换取小幅回撤改善。
#
# 能推广到其他策略的是阈值之间的变化趋势，例如权衡是否单调改善、是否在某个阈值反转，还是从未改善。单独一行的表现水平没有同样的可推广性。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)

# %%
risk_df = explorer.risk_impact()

if not risk_df.is_empty():
    # 各风险类型的最佳结果
    for risk_type in risk_df["risk_type"].unique().sort().to_list():
        subset = risk_df.filter(pl.col("risk_type") == risk_type).sort("sharpe", descending=True)
        best = subset.head(1)
        # 显示文字：最佳 `{risk_type}`：`{best['risk_name'][0]}` → 夏普=`{best['sharpe'][0]:.3f}`
        print(f"  Best {risk_type}: {best['risk_name'][0]} → Sharpe={best['sharpe'][0]:.3f}")

    # 显示文字：全部风险叠加（`{len(risk_df)}` 项）：
    print(f"\nAll risk overlays ({len(risk_df)}):")
    print(
        risk_df.select("risk_name", "risk_type", "sharpe", "max_drawdown", "sharpe_delta")
        .sort("sharpe", descending=True)
        .head(15)
    )
else:
    # 显示文字：登记表中没有风险叠加数据
    print("No risk overlay data in registry")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 各仓位叠加规则都按信号以外的条件退出：固定止损看亏损阈值，跟踪止损看相对最有利价位的回撤，定时退出看持有时长。每种规则都以更多交易换取较窄的亏损分布，因为每次触发都增加了原本信号并未要求的往返交易。
#
# 阈值因而是设计的核心。阈值紧会频繁触发、频繁付出保护费；再平衡间隔短时，可能因正常波动而退出，并没等到原本想防的亏损。阈值松则很少触发，便宜但保护也有限。能推广到别的策略的是跨阈值的趋势，不能照搬某一行的绝对水平。
#
# 有意不扫描最大回撤与单日亏损等组合级紧急停止开关。它们一旦触发便永久停止交易，使相应配置只产生截断的收益序列，汇总统计无法与运行到样本末尾的配置相比。需要治理措施时，引擎仍提供 `MaxDrawdownLimit` 和 `DailyLossLimit` 类；它们不宜作为待优化参数。
#
# **下一步**：第 20 章的综合分析汇总全部案例在第 16–19 章的结果。
