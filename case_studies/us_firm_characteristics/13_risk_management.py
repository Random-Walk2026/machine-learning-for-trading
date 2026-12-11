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
# <a id="us-firm-characteristics-risk-overlay-applicability"></a>
#
# # 美国公司特征：风险叠加规则的适用性
#
# **第 19 章：风险管理**
#
# 风险叠加规则根据持仓期间发生的事情平仓。例如，价格较入场价下跌规定幅度时止损，较持仓期间的高点回落规定幅度时触发跟踪止损，或经过固定根数的价格柱后退出。所有这些规则都需要知道从建仓到原本应当平仓*之间*，价格如何变动。
#
# 本案例按向量化远期收益路径回测。每次再平衡保留一个权重向量，乘以整月实现的远期收益；回测看不到月内价格。止损所需的信息在回测数据结构中根本不存在。若据此模拟止损，就只能虚构一条月内路径，再报告这条虚构路径的结果。
#
# **信息缺失源于公开数据的发布方式**，因此即使增加回测引擎投入也无法解决。要把 `config/setup.yaml` 中的两项声明合起来看：`universe.identifiers` 为 `anonymous_split_scoped_firm_axis`，旁注说明标识符仅在已发布张量的各个区块内部持续有效，区块之间没有公开映射。每个观测本身只是月度特征向量。既没有可据以查日价的股票代码，又没有持续可追溯的公司身份，因此无法为这些公司购买、关联或重建月内价格序列。换用引擎路径也只会花更多工夫得到同一张空表。
#
# 书中其他案例的差别正在于此。工具具有公开标识符，而且有与之对应的日内或日度价格历史时，就能使用引擎路径。本案例的数据有意不公开这些标识，因为匿名是公司特征能够发布的前提。
#
# 本笔记本确定这些规则的适用边界：先选出原本要叠加规则的母运行，列明配置所声明的控制，继而一项也不登记。第 3 节通过查询登记库核实这一点，空的查询结果正是结论。
#
# **学习目标：**
# 1. 在基线与资产配置两个阶段中选择母运行
# 2. 在配置规则前，先判断选定的回测路径能否表达它
# 3. 区分治理约束与按验证期夏普比率竞争的策略变体
#
# **书中对应内容：** 第 19 章，第 19.3–19.6 节及第 19.8 节。
#
# **前置条件：** 第 17 章的配置扫描（`12_portfolio_management`），其运行结果位于 `registry.db`。

# %%
# 中文说明
# 美国公司特征：风险与引擎层面的风险规则。
"""US Firm Characteristics: Risk: Engine-Level Risk Rules."""

import json
import time
import warnings

import polars as pl

warnings.filterwarnings("ignore")

from case_studies.research import open_study
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.backtest_loaders import (
    VECTORIZED_CASE_STUDIES,
    get_backtest_config,
    load_backtest_prices_for,
)
from case_studies.utils.backtest_presets import (
    clone_backtest_spec,
    ensure_backtest_spec,
    strategy_view,
)
from case_studies.utils.backtest_runner import precompute_weights, run_backtest
from case_studies.utils.registry import read_predictions, resolve_best_backtest_runs
from case_studies.utils.sweep_config import (
    calibrate_trailing_stops,
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir

# %% [markdown]
# `MAX_SYMBOLS` 只缩减价格面板。向量化路径从预测数据框取得股票池和损益，只读取价格面板的再平衡日历，因此降低该参数不会缩小这里的回测规模。参数仍保留在单元格中，因为它能缩减使用引擎路径的案例，而且测试框架会对全部案例统一绑定这个参数。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
LABEL = ""
MAX_SYMBOLS = 0
# 零表示使用所有控制；正数分别限制头寸控制和组合控制的数量。
MAX_RISK_VARIANTS = 0
TOP_N_COMBOS = None
# 即使下文不直接读取，这两个名称也要保留绑定。测试框架正是据此强制预览并提供工作区；`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 明确寻找这一对。缺失它们时正式分支会就地重新生成结果，依赖 CI 检出目录没有的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析路径或读取登记库前先打开案例。预览层级下，打开案例会激活工作区并在整个进程内改写 `ML4T_OUTPUT_DIR`，随后所有 `get_case_study_dir` 调用都据此解析。若先建立 `CASE_DIR`、候选索引或 `BacktestExplorer`，它们将指向发布版登记库，而笔记本会写入预览版，二者将彼此错开。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
if not LABEL:
    LABEL = bt_config.primary_label

IS_VECTORIZED = CASE_STUDY_ID in VECTORIZED_CASE_STUDIES
MODE_LABEL = "vectorized" if IS_VECTORIZED else "engine"
# 显示文字：案例：`{CASE_STUDY_ID}`，标签：`{LABEL}`，模式：`{MODE_LABEL}`
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}, mode: {MODE_LABEL}")

# %% [markdown]
# <a id="1-the-parent-run"></a>
#
# ## 1. 母运行
#
# 应先确定风险规则要加到哪项运行上。候选同时来自两个阶段：`11_backtest` 的等权基线及 `12_portfolio_management` 的资产配置变体。若投资组合构造未能胜过其等权母策略，从两者中选择验证期夏普比率更高的一项，可以避免流程永远偏向配置器。
#
# 选择只参考验证期月份，下面的数值也全都来自这些月份。留出期保留给策略分析笔记本。


# %%
def _resolve_pre_risk_runs(case_study: str, label: str, *, split: str, top_n: int) -> pl.DataFrame:
    candidates = [
        resolve_best_backtest_runs(
            case_study,
            label,
            split=split,
            stage=stage,
            top_n=top_n,
        )
        for stage in ("signal", "allocation")
    ]
    candidates = [frame for frame in candidates if not frame.is_empty()]
    if not candidates:
        return pl.DataFrame()
    return (
        pl.concat(candidates)
        .sort("sharpe", descending=True)
        .unique("backtest_hash", maintain_order=True)
        .head(top_n)
    )


# %% tags=["results"]
top_combos = _resolve_pre_risk_runs(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    top_n=TOP_N_COMBOS,
)

if top_combos.is_empty():
    msg = "No baseline or allocation results found. Run the upstream notebooks first."
    raise RuntimeError(msg)

for row in top_combos.iter_rows(named=True):
    spec = json.loads(row["spec_json"])
    alloc = strategy_view(spec).get("allocation", {}).get("method", "equal_weight")
    # 权益耗尽的账户没有夏普比率。权益一旦归零，引擎便将所有比例指标写为 NULL。本案例登记的配置运行中有 29 个属于这种情况，全都发生在 `top_k=5` 时，此时多空映射一共持有十只股票。在所声明的 `top_n` 下，母运行始终排名最高，按构造不可能属于这些破产的运行。因此扩大候选池前，下面的格式字符串从未遇到过 None。
    sharpe = row["sharpe"]
    shown = f"{sharpe:.3f}" if sharpe is not None else "ruined"
    # 显示文字：夏普比率=`{shown}`  配置器=`{alloc}`  bt_hash=`{row['backtest_hash'][:8]}`
    print(f"  Sharpe={shown}  alloc={alloc}  bt_hash={row['backtest_hash'][:8]}")

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)

# %% [markdown]
# <a id="maemfe-calibrated-trailing-stops"></a>
#
# ### 利用 MAE/MFE 校准跟踪止损
#
# 最大不利变动（MAE）指平仓前价格相对于建仓方向走得最不利的距离，最大有利变动（MFE）则是向有利方向走得最远的距离。两者都取决于整个持仓路径。据此校准止损，是希望把阈值设在能避开亏损交易又不会过早截断盈利交易的位置；若止损比典型盈利交易经历的不利波动还紧，就会平掉原本即将盈利的交易。
#
# 因此，校准与执行止损本身都需要开仓和平仓之间的价格。向量化月度结果路径里，一个头寸只有入场权重和整月实现的收益，根本无法定义期间的最大变动。故跳过此项校准，也不执行配置中的头寸控制目录。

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
    reason = (
        "the backtest path is vectorized"
        if IS_VECTORIZED
        else "the price panel carries no close column"
    )
    # 显示文字：跳过 MAE/MFE 校准：`{reason}`
    print(f"Skipping MAE/MFE calibration: {reason}")

portfolio_controls = get_portfolio_risk_controls(CASE_STUDY_ID)
# 组合层面的叠加限制已于 2026-05-17 清除；本案例只扫描头寸层面的叠加控制。如果以后在 setup.yaml 重新加入组合叠加规则，应显式报错，防止它悄无声息地沿主流程重新登记叠加回测。
assert not portfolio_controls, (
    f"Unexpected portfolio risk controls for {CASE_STUDY_ID}: {portfolio_controls}. "
    "Portfolio-limit overlays were removed; only position-level overlays are swept."
)
if MAX_RISK_VARIANTS > 0:
    position_controls = position_controls[:MAX_RISK_VARIANTS]
    portfolio_controls = portfolio_controls[:MAX_RISK_VARIANTS]
    # 显示文字：每类风险变体最多 `{MAX_RISK_VARIANTS}` 个
    print(f"Risk variants limited to {MAX_RISK_VARIANTS} each")

# %% [markdown]
# <a id="2-risk-overlay-sweep"></a>
#
# ## 2. 扫描风险叠加规则
#
# 在引擎路径案例中，循环为每个头寸控制登记一次回测。在这里，路径无法表达这些规则，因此跳过头寸循环；组合控制清单又按配置为空。因此循环体没有可登记的回测，下面的计数应当为零。计数器会区别这种情形与运行失败。
#
# 两类控制都没有执行，原因却不同。头寸层面的控制询问某一头寸在持有期间发生了什么，受限于月内价格缺失。组合层面的控制只需知道再平衡时的组合状况，例如总敞口、单只股票最大权重或必须持有的股票数。向量化路径保存了权重向量，完全足以回答这些问题。
#
# 此处没有组合控制，是因为 `config/setup.yaml` 明确没有声明，这是有意的设计。总敞口限制或个股权重上限是交易台不论回测结果如何都要遵守的约束，应由外部指定。若把它与配置器一起扫描，就会让它们按验证期夏普比率竞争，但这个排名回答不了交易台愿意承担多少潜在损失。推荐在验证月份得分最高的上限，会让估计值替代真正承担风险的人来决定授权范围。
#
# 无法预判哪个上限得分最高，这个论点也不依赖排名方向。将全部权重按常数缩放，在成本扣除前不会改变夏普比率。个股上限则不是简单缩放：`case_studies/utils/allocation.py` 中的 `_cap_weights` 会截下超过 `max_weight` 的权重，将超额部分均分给仍低于上限的股票，反复操作直到没有超限者。**不会剔除任何股票**，因此生效的上限改变的是同一组股票之间的相对敞口。已实现夏普比率可能上升，也可能下降：被下调权重的恰是原本配置最重的股票，若它们落后则有利，若它们贡献了主要收益则有害。值得质疑的是用这种方法决定上限，而非它会得出哪个上限。
#
# 本案例通过 `top_k` 约束集中度；它是策略本身所声明并接受扫描的参数。

# %%
n_done = 0
n_failed = 0

# %% [markdown]
# 下面循环中的每项运行都要使用 `combo_weights`，计算它需要再次运行母策略的配置器。当两个控制清单都无法产生运行时，这项工作没有使用者，因此完全跳过循环，也不计算权重。

# %%
will_register = bool(portfolio_controls) or (not IS_VECTORIZED and bool(position_controls))
if not will_register:
    # 显示文字：此回测路径下没有可执行的控制，因此不计算配置权重，也不登记回测。
    print(
        "No control can run on this backtest path, so no allocation weights are "
        "computed and no backtest is registered."
    )

for combo_idx, combo_row in enumerate(top_combos.iter_rows(named=True) if will_register else []):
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
    # 显示文字：组合 `{combo_idx + 1}`/`{len(top_combos)}`：`{alloc_method}`，预计算权重耗时 `{time.time() - t0:.0f}` 秒
    print(
        f"  Combo {combo_idx + 1}/{len(top_combos)}: {alloc_method} - "
        f"weights precomputed in {time.time() - t0:.0f}s"
    )

    # 头寸层面的风险规则（仅限引擎路径）
    if not IS_VECTORIZED:
        for rc in position_controls:
            spec_risk = clone_backtest_spec(base_spec)
            spec_risk["chapter"] = "ch19"
            if rc["type"] == "time_exit":
                spec_risk["strategy"]["risk"] = {
                    "name": rc["name"],
                    "position_rules": [{"type": rc["type"], "bars": rc["bars"]}],
                }
            else:
                spec_risk["strategy"]["risk"] = {
                    "name": rc["name"],
                    "position_rules": [{"type": rc["type"], "threshold": rc["threshold"]}],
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
                n_done += 1
                # 显示文字：`{rc['name']}`：夏普比率=`{result.metrics.get('sharpe', 0):.3f}`，最大回撤=`{result.metrics.get('max_drawdown', 0):.2%}`
                print(
                    f"    {rc['name']}: Sharpe={result.metrics.get('sharpe', 0):.3f}, "
                    f"MaxDD={result.metrics.get('max_drawdown', 0):.2%}"
                )
            except Exception as e:
                n_failed += 1
                print(f"    {rc['name']}: FAILED - {e}")

    # 组合层面的风险限制
    for rc in portfolio_controls:
        spec_risk = clone_backtest_spec(base_spec)
        spec_risk["chapter"] = "ch19"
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
            n_done += 1
            print(
                f"    {rc['name']}: Sharpe={result.metrics.get('sharpe', 0):.3f}, "
                f"MaxDD={result.metrics.get('max_drawdown', 0):.2%}"
            )
        except Exception as e:
            n_failed += 1
            print(f"    {rc['name']}: FAILED - {e}")

# 显示文字：风险扫描完成：已登记 `{n_done}` 项，失败 `{n_failed}` 项
print(f"\nRisk sweep complete: {n_done} registered, {n_failed} failed")

# %% [markdown]
# <a id="3-what-the-registry-holds"></a>
#
# ## 3. 登记库保存了什么
#
# 本节只读，查询本案例登记的所有叠加运行，并列出各运行相对于所叠加母运行的夏普比率变化。
#
# 查询为空就是本笔记本要展示的结果。如果给每条规则列一个夏普比率差值，读者会以为那是止损实际带来的影响。可是在这条路径上，它只能来自数据本来就没有的月内价格序列，因此应如实呈现空表。

# %% [markdown]
# 查询范围限定为母运行所用的预测。登记库会累积不同标签和历次筛选流程中的项，而本节依据行数作答。不限范围会把其他入选运行的叠加规则误当作本次结果，使人误以为那些从未检验这里结论的记录推翻了它。

# %%
explorer = BacktestExplorer(CASE_STUDY_ID)
parent_hash = top_combos["prediction_hash"][0]

# %% tags=["results"]
risk_df = explorer.risk_impact(prediction_hash=parent_hash)

if risk_df.is_empty():
    # 显示文字：母运行下没有登记风险叠加运行，这就是本节的结果。
    print("No risk overlay run is filed against the parent run, which is the outcome.")
else:
    # 显示文字：母运行登记的风险叠加项：`{len(risk_df)}`
    print(f"Risk overlays filed against the parent run: {len(risk_df)}")
    with pl.Config(tbl_rows=risk_df.height):
        print(
            risk_df.select("risk_name", "risk_type", "sharpe", "max_drawdown", "sharpe_delta").sort(
                "sharpe_delta", descending=True
            )
        )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 某条规则是否能得到表达，取决于回测路径。止损需要两次再平衡之间的价格；向量化远期收益路径每次再平衡只保留一个收益值，因此无论参数取多少都无法评估止损。
# 2. 配置里仍声明了头寸层面的控制，因为使用引擎路径的案例也读取同一个文件，且确实能执行这些控制。是否声明与能否应用是两个问题，本笔记本回答后者。
# 3. 有意不设置组合层面的限制。总敞口或个股权重上限由交易台施加，若让上限参与争夺最高验证期夏普比率，就可能以得分最高为由保留最宽松的上限。
# 4. 叠加阶段不登记任何结果，也不读取留出期月份，因此进入策略分析时仍沿用第 1 节的母运行。
#
# **下一步：** [`14_costs`](14_costs.ipynb) 对入选配置扫描成本网格，本阶段结果是该配置的候选来源之一。[`17_strategy_analysis`](17_strategy_analysis.ipynb) 检视这一流程做出的选择，并负责解读结果。
