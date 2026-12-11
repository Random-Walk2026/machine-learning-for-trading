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
# <a id="sp-500-options-holdout-backtest"></a>
#
# # 标普 500 期权：留出集回测
#
# **第 20 章：样本外评估**
#
# [`16_holdout_predictions`](16_holdout_predictions.ipynb) 已用留出窗口之前的历史数据重新拟合选定配置，并写入它对留出窗口的预测。本笔记本据此卖出跨式组合，沿用本案例其他环节的集中度、配置器、入场日程、对冲规则和成本假设，并登记回测结果。
#
# 这里没有待选项。预测、配置器、集中度、每周入场日程、delta 对冲阈值及逐腿费用，都由先前的笔记本固定。本笔记本唯一要做的决定是原样使用。留出检验的价值正取决于看到结果之后没有再做决策；此处每多留一个可调参数，就多了一次事后决策的机会。
#
# 这里只打印与验证集的比较，不作解读。验证值是整轮候选排序的最大值；留出值是单独一年里的一次测量。两者差距究竟说明什么，由 [`18_strategy_analysis`](18_strategy_analysis.ipynb) 结合区间回答。
#
# **前置笔记本：** [`16_holdout_predictions`](16_holdout_predictions.ipynb)。
#
# **范围：** 一次回测。不做选择，比较限于并列打印两个结果。

# %%
# 中文说明
# 标普 500 期权：留出集回测。
"""S&P 500 Options: Holdout Backtest."""

import json
import sqlite3
import warnings

import polars as pl

warnings.filterwarnings("ignore")

from case_studies.research import supersedes_for_run
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.sp500_options.research_workflow import (
    open_study,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.utils.backtest_presets import strategy_view
from case_studies.utils.registry import training_hash_from_spec
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_options"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 本次运行要取代哪一代留出集回测集合。集合在同一名称下不可随意变动，所以重跑时若成员改变，必须指明要替换的那一代；系统拒绝操作时会打印当前哈希。只有当登记库从未存在此名称时，空值才正确。每当 `16_holdout_predictions` 改为重新拟合不同的配置，集合版本就会变；上游修正正会造成这种情况。笔记本原来完全没有这项声明，第一次遇到此类修正时，因此无法登记自己刚跑完的回测。
SUPERSEDES_HOLDOUT_POPULATION: str = ""

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY = CASE_DIR / "run_log" / "registry.db"

# %% [markdown]
# <a id="1-the-configuration-and-the-predictions-it-produced-on-the-holdout"></a>
#
# ## 1. 配置及其在留出集上的预测
#
# 选定配置的解析方式与 [`15_costs`](15_costs.ipynb) 及 [`16_holdout_predictions`](16_holdout_predictions.ipynb) 一致。三个笔记本依靠相同的解析逻辑就能使用同一配置，无须手工传抄哈希。
#
# 这里推导出属于该配置的留出预测集，没有在候选中搜索。根据留出训练规范重新推导，可复现笔记本 16 登记的训练标识，因为推导是确定性的，规范也包含在标识中；随后用该标识及所选配置的检查点查找预测集。如果直接搜留出预测集，还得猜哪个属于本配置，而且登记库过去确实曾有完全不对应任何重新拟合的留出预测集。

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

with sqlite3.connect(str(REGISTRY)) as conn:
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
        "16_holdout_predictions first; this notebook does not fit."
    )
HOLDOUT_PREDICTION_HASH = match[0]

# 显示文字：选定配置：`{carrier['val_backtest_hash']}`  `{carrier['config_name']}`（`{LABEL}`）
print(f"Selected configuration: {carrier['val_backtest_hash']}  {carrier['config_name']} ({LABEL})")
# 显示文字：留出集训练：`{holdout_training_hash}`
print(f"Holdout training:   {holdout_training_hash}")
# 显示文字：留出集预测：`{HOLDOUT_PREDICTION_HASH}`
print(f"Holdout prediction: {HOLDOUT_PREDICTION_HASH}")

# %% [markdown]
# <a id="2-the-request-and-what-may-run-on-the-window"></a>
#
# ## 2. 回测请求以及这个窗口允许运行什么
#
# 策略取自选定配置自身的登记规范，预测输入改为指向留出预测集。`signal` 包含入场日程、流动性标的池筛选条件和集中度，`allocation` 包含仓位规模规则。这里直接读取两者，因此即使重建参数遍历，本笔记本也不会继续运行上季度的策略。
#
# **留出窗口只允许一次回测。** 笔记本 16 的检查针对模型，核对的是训练标识和检查点。它无法发现这里的问题：改变资金分配方法、集中度或成本水平，留出预测仍然相同，用这些预测得到的回测结果却会不同。两道约束分别防范两种错误。下方的检查会拒绝属于其他预测集的留出阶段回测，因为那相当于在同一窗口评估第二种*配置*。本次运行发布的正式集合则拒绝在同一批预测上评估第二种*策略*：此时同名集合已经存在，成员列表却不同。`create` 只有在明确获知要替换哪一代集合时才会覆盖，而本笔记本没有指明该代次。
#
# 遇到上述冲突，两道检查都会拒绝执行，也都没有供使用者替换结果的开关。已经看过的结果，删除也无法让它变成从未被看过。由此引入的选择偏差也不会随记录一同消失。

# %%
with sqlite3.connect(str(REGISTRY)) as conn:
    foreign_holdout_backtests = [
        backtest_hash
        for (backtest_hash,) in conn.execute(
            """
            SELECT b.backtest_hash FROM backtest_runs b
            JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash
            WHERE p.split = 'holdout' AND b.prediction_hash != ?
            ORDER BY b.backtest_hash
            """,
            (HOLDOUT_PREDICTION_HASH,),
        ).fetchall()
    ]
if foreign_holdout_backtests:
    raise RuntimeError(
        "the holdout window already carries a backtest of a different configuration: "
        + ", ".join(foreign_holdout_backtests)
        + ". This run has not started. Same rule as 16_holdout_predictions: discarding the "
        "earlier result would not undo having observed it, so there is no switch here. Leave "
        "the selection where it was, or retire the earlier evaluation through the registry's "
        "lifecycle."
    )

carrier_strategy = strategy_view(json.loads(carrier["spec_json"]))
SIGNAL = carrier_strategy["signal"]
ALLOCATION = carrier_strategy.get("allocation")
HOLDOUT_POPULATION = f"{CASE_STUDY_ID}-holdout-{LABEL}"
# 显示文字：信号：`{SIGNAL}`
print(f"Signal:     {SIGNAL}")
print(f"Allocation: {ALLOCATION}")

# %% [markdown]
# <a id="3-the-backtest"></a>
#
# ## 3. 回测
#
# 运行通过 `run_official_backtest_requests`，与验证阶段的参数遍历调用同一入口，由 `split="holdout"` 指定价格窗口。这里刻意采用参数，而没有另写一条代码路径：两个窗口的入场日程、delta 对冲和到期内在价值结算完全相同，只有价格不同；复制一份留出专用函数，会使其日后可能偏离产生全部验证数字的实现。
#
# 该调用在此处执行整个案例通用的步骤：解析预测所对应的卖出跨式组合，在新解释器中重放这一解析并在两次结果不一致时中止；发布决策产物，在执行前计算回测标识，并以此标识登记运行。
#
# 运行登记为 `stage='holdout'`。登记库根据预测集的数据划分推导阶段，不依靠本笔记本自行声明。下方会核实推导结果：如果推断规则失去优先级，整个样本外结果可能被写进 `allocation`，到笔记本 18 时才发现没有任何留出结果，报错地点与根因相隔两个笔记本。

# %% tags=["results"]
requests = strategy_request_frame(
    [
        {
            "request_name": f"holdout-{carrier['config_name']}",
            "prediction_hash": HOLDOUT_PREDICTION_HASH,
            "label": LABEL,
            "signal": SIGNAL,
            "allocation": ALLOCATION,
            "chapter": "ch20",
        }
    ]
)
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=HOLDOUT_POPULATION,
    split="holdout",
    supersedes=supersedes_for_run(
        study,
        population_name=HOLDOUT_POPULATION,
        declared=SUPERSEDES_HOLDOUT_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
result = execution.results[0]
# 显示文字：留出集回测：`{result.hash}`
print(f"Holdout backtest: {result.hash}")
execution.catalog_rows

# %% [markdown]
# 这里直接读回已登记的回测记录，而不根据请求推断登记内容。已登记回测的策略视图必须与选定配置的策略视图一致，否则就是另一套策略冒用了该配置的名称。这里根据 `signal` 和 `allocation` 重建策略规范，并从 `setup.yaml` 补入调仓频率和成本水平。比较这两个策略视图，才能确认补入的值与验证阶段一致。

# %% tags=["results"]
with sqlite3.connect(str(REGISTRY)) as conn:
    registered_stage, registered_spec_json = conn.execute(
        "SELECT stage, spec_json FROM backtest_runs WHERE backtest_hash = ?", (result.hash,)
    ).fetchone()
if registered_stage != "holdout":
    raise RuntimeError(
        f"the holdout backtest registered under stage={registered_stage!r} rather than "
        "'holdout'; the split-based inference in registry.store._infer_stage did not take "
        "precedence over this configuration's allocation block"
    )
registered_strategy = strategy_view(json.loads(registered_spec_json))
if registered_strategy != carrier_strategy:
    raise RuntimeError(
        "the holdout backtest did not register the selected configuration's strategy. Configuration: "
        f"{carrier_strategy}. Registered: {registered_strategy}."
    )
# 显示文字：阶段=`{registered_stage}`，策略与选定配置一致
print(f"stage={registered_stage}, strategy matches the selected configuration")
# 显示文字：正式集合 `{HOLDOUT_POPULATION}`：`{execution.population.hash}`
print(f"Official population {HOLDOUT_POPULATION}: {execution.population.hash}")

# %% [markdown]
# <a id="4-what-it-came-out-at"></a>
#
# ## 4. 回测结果
#
# 下方两个数是同一策略在两个不相交时期的测量值，两者之差不能用来估计衰减。验证值是整轮参数遍历排名后的最大值，包含选择效应；留出值只测量了一年，包含该窗口的抽样误差。在策略优势发生真实变化之前，两者就足以拉开距离。况且本配置的验证集夏普比率已经为负，留出结果可以支持或动摇的是一项负面发现。
#
# [`18_strategy_analysis`](18_strategy_analysis.ipynb) 会给出区间并进行配对比较。

# %% tags=["results"]
METRIC_COLUMNS = ("sharpe", "cagr", "max_drawdown", "win_rate", "n_periods")
with sqlite3.connect(str(REGISTRY)) as conn:
    columns = ", ".join(METRIC_COLUMNS)
    carrier_metrics, holdout_metrics = (
        dict(
            zip(
                METRIC_COLUMNS,
                conn.execute(
                    f"SELECT {columns} FROM backtest_metrics WHERE backtest_hash = ?",
                    (backtest_hash,),
                ).fetchone(),
                strict=True,
            )
        )
        for backtest_hash in (carrier["val_backtest_hash"], result.hash)
    )

# 取选定配置登记的夏普比率。`resolve_solvent_carrier` 报告的是共同时间支撑集上的结果，即只在所有候选都有覆盖的时间戳上重新排名。这个值适合在候选间做选择，却不适合与按自身完整窗口计量的留出值并列。两者均会打印，无须根据一个推测另一个。
#
# 刻意省略 `num_trades`。持有到期（HTM）的批次引擎将每个跨式组合持有到期结算，不按整个组合反复调仓，因此两次运行均未登记交易笔数。若打印零，读者会以为“停止交易了”，而真实含义是“此引擎没有统计交易笔数”。
for name, metrics in (("Validation", carrier_metrics), ("Holdout   ", holdout_metrics)):
    # 显示文字：`{name}`，共 `{int(metrics['n_periods']):,}` 个交易日：夏普比率 `{metrics['sharpe']:.3f}`，复合年增长率 `{metrics['cagr']:.1%}`，最大回撤 `{metrics['max_drawdown']:.2%}`，胜率 `{metrics['win_rate']:.0%}`
    print(
        f"{name} over {int(metrics['n_periods']):,} sessions: Sharpe "
        f"{metrics['sharpe']:.3f}, CAGR {metrics['cagr']:.1%}, "
        f"max drawdown {metrics['max_drawdown']:.2%}, win rate {metrics['win_rate']:.0%}"
    )
# 显示文字：将验证运行按共同时间支撑集重新排名后的夏普比率：`{carrier['val_sharpe']:.3f}`
print(f"  the validation run re-ranked on common support: {carrier['val_sharpe']:.3f}")

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能证实什么，还有哪些问题无法回答
#
# 它给出一条收益序列，对应选定配置在本案例从未用来作出任何决策的一段时期内的表现。这是留出集能提供的全部证据，其证明力也没有表面看起来那么大：一年内按周建仓的跨式组合批次只包含少量独立观测，无法分辨究竟是策略衰减，还是它仅仅度过了一个普通年份。
#
# 它不能证明选择这套配置进入留出评估就是正确的。选取发生在验证阶段，候选池相当大，从中取最大值本身就带有乐观偏差。本笔记本沿用该候选池，不对此作校正；校正由 [`18_strategy_analysis`](18_strategy_analysis.ipynb) 完成。
#
# 用同一配置重跑本笔记本不必再承担回测成本，而且具有幂等性：回测标识不变，直接返回已有登记记录。若更换配置，则基于笔记本 16 说明的原因拒绝执行。
#
# **下一步：** [`18_strategy_analysis`](18_strategy_analysis.ipynb)。
