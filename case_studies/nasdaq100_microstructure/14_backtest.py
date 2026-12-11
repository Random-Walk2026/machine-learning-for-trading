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
# <a id="nasdaq-100-microstructure-backtest--signal-evaluation"></a>
#
# # NASDAQ-100 微观结构：回测与信号评估
#
# **第 16 章 — 策略模拟**
#
# 本笔记本将第 11–15 章的模型输出转化为交易策略，并在 NASDAQ-100 微观结构案例中进行回测。声明的 115 只股票中，有 113 只有价格数据，策略每 15 分钟对这些股票做一次交易决策。
# 回测使用 **ml4t-backtest 引擎**，输入为根据 AlgoSeek TAQ 成交价构建的 15 分钟 OHLCV K 线。后续章节（第 17–19 章）也使用这些数据实施头寸级风险控制、模拟实际成交并核算交易成本。
#
# 1. **流程测试** — 验证引擎的处理流程不会产生虚假 alpha
# 2. **参数扫描** — 测试所有（预测 × 信号方法）组合
# 3. **统计分析** — DSR、模型家族比较以及 IC 与夏普比率的关系
#
# 第 1–2 节生成新的回测结果（写入注册表）。第 3 节为只读，通过 `BacktestExplorer` 查询注册表，可以单独重新运行，无需再次扫描。
#
# **书中对应章节：** 第 16 章，第 16.4–16.8 节
#
# **前提条件：** 已完成本案例的模型训练（第 11–15 章）。

# %%
# 中文说明
# 第 16 章 回测与信号评估 — NASDAQ-100 微观结构案例研究。
"""Ch16 Backtest & Signal Evaluation — NASDAQ-100 Microstructure case study."""

import json
import sqlite3
import time

import polars as pl

from case_studies.research import (
    SUPERSEDES_LIVE,
    OfficialPopulation,
    open_study,
    population_supersedes,
    prediction_rows_at,
    published_population_names_at,
    reuse_disclosure,
    superseded_members_at,
)
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    serializable_backtest_spec,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import (
    normalize_prediction_columns,
    run_backtest,
    run_plumbing_test,
)
from case_studies.utils.ensemble import (
    ensemble_training_spec,
    load_ensemble_declaration,
    mean_forecast,
    resolve_members,
)
from case_studies.utils.notebook_contracts import (
    degenerate_prediction_hashes,
    excluded_families,
    prediction_members_in_force,
)
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
)
from case_studies.utils.registry.registration import (
    register_prediction_set,
    register_training_run,
)
from case_studies.utils.sweep_config import (
    get_entry_schemes_for,
    get_signal_passes_for,
    get_top_k_values_for,
    get_top_n_predictions,
    get_universe_filters_for,
)
from utils.paths import get_case_study_dir
from utils.style import show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
LABEL = ""
SPLIT = "validation"
# 零表示取 setup.yaml 的 backtest.sweep.top_k_grid 中最小的 top_k。
TOP_K = 0
MAX_SYMBOLS = 0
FORCE_REBACKTEST = False  # 设为 True 即可在已有完整 backtest_hash 的情况下仍重新回测
TOP_N_PREDICTIONS = None
# 零表示使用所有可行的入场方案。正值表示只保留前 N 个方案，因此本笔记本的缩减版可在几分钟内运行完毕：`backtest.sweep.signal_nasdaq100` 将两种选择方法、三个分位数、两个方向、三种仓位槽数量、两个持仓窗口和两个信号退出阈值交叉组合，其中有 42 种组合在这个面板上可行。2026-09-11 实测，该面板的一次回测耗时 31.8 s，因此对单个预测集跑完全部 45 个方案约需 34 分钟。这个参数的作用与笔记本 16 中的 `MAX_RISK_VARIANTS` 及成本分析笔记本中的 `MAX_COST_POINTS` 相同。截短列表后仍保留 `signal_passes.baseline_schemes` 指定的标准等权方案，因此缩减运行仍能完成第 1 轮。
MAX_ENTRY_SCHEMES = 0
# 虽然后面的代码不读取这两个名称，这里仍要为它们赋值。测试框架据此强制使用预览模式并提供工作区，因为 `tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 查找的正是这对名称。缺少它们时，正式运行分支会就地重新生成产物，这需要指向生成产物的符号链接，而 CI 检出的代码中没有这些链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# <a id="1-setup--plumbing-test"></a>
#
# ## 1. 设置与流程测试
#
# 扫描前，先用一个不含任何信息的信号检查回测流程。将预测替换为随机分数后，用同一引擎运行，策略不应盈利。如果盈利，利润就来自流程本身而非信号，例如成交时点存在前视偏差、数据连接错位，或成本模型从未扣费。
#
# 这是一项单侧检验。随机交易每次调仓都要支付买卖价差，又没有任何交易优势来弥补成本，因此明显亏损符合预期，并不意味着测试失败。扣除成本后仍持续盈利，才意味着测试失败。

# %% [markdown]
# 在解析任何路径或读取注册表之前，先打开研究项目。打开时会激活一个根目录，并在整个进程中重设 `ML4T_OUTPUT_DIR`。之后的 `get_case_study_dir` 调用、预测索引读取和注册表写入都根据该变量确定路径。如果在这一行之前就绑定 `CASE_DIR`，它会指向已发布的注册表，而扫描结果会写入工作区，两者始终对不上：扫描找不到任何已注册的结果，凡是用另一个根目录中的哈希值限定范围的查询也都返回空结果。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "signal")

if not LABEL:
    LABEL = bt_config.primary_label

# 显示文字：=== 回测协议参数表 ===
#   案例研究：    `{CASE_STUDY_ID}`
#   标签：         `{LABEL}`
#   交易日历：      `{bt_config.calendar}`
#   决策频率：       `{bt_config.cadence}`
#   佣金：    `{bt_config.commission_bps:.1f}` bps
#   滑点：      `{bt_config.slippage_bps:.1f}` bps
#   总成本：    `{bt_config.commission_bps + bt_config.slippage_bps:.1f}` bps/单边
#   多头/空头：    `{bt_config.long_short}`
print(
    f"""=== Protocol Term Sheet ===
  Case study:    {CASE_STUDY_ID}
  Label:         {LABEL}
  Calendar:      {bt_config.calendar}
  Cadence:       {bt_config.cadence}
  Commission:    {bt_config.commission_bps:.1f} bps
  Slippage:      {bt_config.slippage_bps:.1f} bps
  Total cost:    {bt_config.commission_bps + bt_config.slippage_bps:.1f} bps/leg
  Long/short:    {bt_config.long_short}
""",
    flush=True,
)
if excluded_families(CASE_STUDY_ID):
    # 显示文字：启用模型筛选：暂时排除 `{', '.join(sorted(excluded_families(CASE_STUDY_ID)))}`，等待修正后重新运行
    print(
        "Active-model filter: excluding "
        f"{', '.join(sorted(excluded_families(CASE_STUDY_ID)))} pending corrected reruns",
        flush=True,
    )

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)

# `MAX_SYMBOLS` 会缩小价格面板。在运行规格明确记录这一点之前，`backtest_hash` 并不反映范围缩小：对同一批预测进行缩减运行和完整运行会得到相同的哈希值，后运行的一方直接取用先运行一方的结果，缩减范围也就失去了意义。在计算任何哈希值前先在此声明范围，缩减运行便有了独立标识。`run_backtest` 对照声明检查面板，并将预测限制在同一范围内，因此扫描实际排序的横截面与声明一致，上面的 `n_assets` 描述的也是同一组资产。完整运行不作这项声明，与此前逐字节相同。
# 缩减运行属于预览运行。正式运行模式拒绝此参数，以免缩小范围的结果进入本书数据所依据的注册表，也防止两种结果进入同一注册表而被放在一起排名：`resolve_best_predictions` 对同一预测的所有回测取 MAX(sharpe)，因此只在少数股票上取得的夏普比率就可能使一个配置排在按整个面板评估的配置之前。`us_equities_panel` 的笔记本 16 至 19 已经用这种方式拒绝该参数。`canonically_refused_parameters` 从源码中读取这一限制，因此正式模式下的测试夹具会移除该参数名，以免传入一个会让笔记本在首个单元格就抛出异常的参数。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        ". A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )
TRADED_UNIVERSE = traded_universe_declaration(prices) if MAX_SYMBOLS else None

n_assets = prices["symbol"].n_unique()
if TOP_K == 0:
    _feasible_top_k = get_top_k_values_for(CASE_STUDY_ID, LABEL, n_assets)
    if not _feasible_top_k:
        raise ValueError(
            f"top_k_grid for {LABEL!r} in {CASE_STUDY_ID} has no value < "
            f"n_assets={n_assets}; declare a feasible k in setup.yaml"
        )
    TOP_K = _feasible_top_k[0]
# 显示文字：价格数据：`{len(prices):,}` 行，`{n_assets}` 个资产；流程测试 TOP_K=`{TOP_K}`
print(f"Prices: {len(prices):,} rows, {n_assets} assets; plumbing-test TOP_K={TOP_K}", flush=True)

# %%
strategy_spec = build_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    prices=prices,
    traded_universe=TRADED_UNIVERSE,
    prediction_hash="plumbing_test",
    initial_cash=bt_config.initial_cash,
    chapter="ch16",
    # 这里按标签设置决策频率（setup.yaml::decision.cadence_by_label），因此构建规格时若未指定标签，就会采用实际运行从未使用的默认值。
    label=LABEL,
    signal={
        "method": "score_weighted_top_k",
        "top_k": TOP_K,
        "long_short": bt_config.long_short,
    },
)

try:
    random_sharpe = run_plumbing_test(
        CASE_STUDY_ID,
        prices,
        strategy_spec,
        top_k=TOP_K,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )

    status = "FAIL" if random_sharpe > 1.5 else "PASS"
    # 显示文字：随机信号的夏普比率：`{random_sharpe:.3f}`  [`{status}`]
    print(f"Random signal Sharpe: {random_sharpe:.3f}  [{status}]", flush=True)

    if random_sharpe > 1.5:
        # 显示文字：警告：随机信号产生了正夏普比率 — 请检查回测流程
        print("WARNING: Random signal produces positive Sharpe — investigate pipeline", flush=True)
    elif random_sharpe < -1.5:
        # 显示文字：提示：随机信号的夏普比率远低于零，反映了按报价计入交易成本时，换手对收益的拖累。
        print(
            "NOTE: Strongly negative random Sharpe reflects turnover drag under quote-aware costs",
            flush=True,
        )
except ValueError as e:
    if "zero variance" in str(e).lower():
        # 显示文字：已跳过流程测试：`{e}`（资产太少，测试没有实际意义）
        print(f"Plumbing test skipped: {e} (too few assets for meaningful test)", flush=True)
        random_sharpe = 0.0
    else:
        raise

# %% [markdown]
# <a id="2-the-signal-sweep"></a>
#
# ## 2. 信号扫描
#
# 下面的每种预测与入场方案组合都调用 `run_backtest()`，与单次回测完全相同，因此扫描与单次回测的执行方式不会出现分歧。
#
# 扫描分两轮。第 1 轮在成本可行的股票池中，分别等权持有排名前 5、10 和 20 的股票，用这三种方式交易每组预测。本章最终策略实际交易的就是这个股票池。第 2 轮取第 1 轮得分最高的预测，遍历 `backtest.sweep.signal_nasdaq100` 声明的仓位槽参数网格，考察入场机制如何影响这些预测的交易结果。对同一批预测，还会在不做成本筛选的情况下运行相同的三种等权方案。第 3 节读取的就是这组成对比较中未经筛选的一侧。
#
# 对整个股票池排序，是可行性分析中提醒过应避免的朴素做法。这里保留它作为对照，不将其作为主网格。排序常常把最强的信号赋给面板中流动性最差的股票，而在这样的调仓频率下，每个此类头寸都会反复开仓和平仓。
#
# 扫描还区分了两个容易混淆的问题：预测对横截面的排序有多准确，以及这种排序会引发多少交易。在排序质量相同的情况下，分数在相邻 K 线间剧烈变化的预测，比得分变化平滑的预测引发更多头寸变动。这些变动的成本在此处的回测中扣除，预测评分本身并不计入这些成本。

# %% [markdown]
# 如果网格单元的标识已注册，或本轮扫描已将其加入队列，就跳过该单元。两个方案可能对应同一标识，因为回测由实际计算的内容定义，与方案标签无关。如果只检查是否已注册而不检查是否已入队，第一个方案会计算结果，第二个方案则会复用缓存，却仍被计为已完成的工作，导致扫描报告的回测数多于注册表中的实际数量。

# %%
pred_index = load_prediction_index(
    CASE_STUDY_ID,
    label=LABEL,
    split=SPLIT,
)
if not pred_index.is_empty():
    # 排除 causal_dml（并非交易信号）和合成的集成预测。集成预测是第 4 节（第二幕）为成本可行股票池构建的，不属于全股票池的基准扫描。
    pred_index = pred_index.filter(~pl.col("family").is_in(["causal_dml", "ensemble"]))

if pred_index.is_empty():
    msg = f"No predictions found for {CASE_STUDY_ID}/{LABEL}/{SPLIT}"
    raise RuntimeError(msg)

# `load_prediction_index` 回答的是“这个注册表里有哪些预测”，至于哪些预测符合使用条件，则由调用方判断。回测问的是另一个问题：“我应该用哪些预测来交易？”两者之间的差别，正是目录所判定的那些条件。如果没有这层筛选，扫描就会使用正式预测集合不可能包含的记录：即使正式集合解析为空，运行仍会报告所有回测均已完成，失败数为零。问题并非到最后才报错，而是用错了记录却明确报告成功，跑完整个扫描才能发现。
# 这里只需检查 `complete`：目录已要求记录的标识有效才能标记为完整，而运行模式取决于记录来自哪个注册表，无需比较列值。在此重新断言任一条件，都会把预览运行自己的记录排除在外。
# 直接从 `CASE_DIR` 读取目录，也就是 `load_prediction_index` 刚刚读取的目录，无需打开 `Study`。`Study.open` 的每个分支最后都会调用 `activate()`，这既会让查询针对另一个注册表，而非正在筛选的注册表，也会让笔记本的后续操作都指向刚激活的根目录，包括 `run_backtest(register=True)` 的写入位置。
_catalog = prediction_rows_at(CASE_DIR)
# `complete` 不表示记录是否已被后续版本取代，尽管这两个问题看起来相似。只要产物和各折指标齐全，记录就是完整的，而 `identity_status == "current"` 仅表示注册表仍能识别写入时使用的数据模式。模型笔记本重新拟合时，这两项状态都不会改变：已退役版本的记录仍然完整，标识仍然有效。如果只根据目录选择，扫描就会同时遍历两代记录。它不会报错，而是会在两倍规模的集合上成功运行，并把混合结果固化到后续每一次回测中。
#
# 2026-09-11 核查该注册表时，只发现一条版本替代关系，属于 `nasdaq100_microstructure-linear-validation-v1`。该名称下已退役的版本列出了 61 个预测标识，现行版本与之没有一个重合，因为重新拟合会改变每个哈希值。这 61 个标识都不在目录中，因此目前这次连接不会移除任何记录，目录中的每条记录都属于某个已声明的集合。
#
# 只要重新拟合时也将退役记录从目录中移除，这个筛选器就看不出效果，线性模型重新拟合时便是如此。一旦某个版本退役而其记录仍保留在目录中，筛选器就会发挥作用。这里无法保证某次重新拟合会出现哪种情况，因此始终保留这次连接，无需每次重新拟合时再作决定。
_retired = superseded_members_at(CASE_DIR)
_admissible = _catalog.filter(
    pl.col("complete") & ~pl.col("prediction_hash").is_in(list(_retired))
).select("prediction_hash")
_offered = len(pred_index)
_offered_hashes = set(pred_index["prediction_hash"])
pred_index = pred_index.join(_admissible, on="prediction_hash", how="inner")
if pred_index.is_empty():
    msg = (
        f"{_offered} prediction sets exist for {CASE_STUDY_ID}/{LABEL}/{SPLIT} but none is "
        "admissible. Either every row is missing an artifact or a fold metric, or carries an "
        "identity this schema version no longer recognises; or every row belongs to a "
        f"generation its own name has moved past ({len(_retired)} identities in this registry "
        "are retired that way). Backtesting them would produce a full sweep over a population "
        "that cannot be official. Re-run the model notebooks on the research interface first."
    )
    raise RuntimeError(msg)
if len(pred_index) < _offered:
    # 这里检查了两个条件，后续处理各不相同，因此分别计数。不完整的记录需要完成对应的拟合，已被取代的记录则无需处理，因为它属于已退役版本，扫描理应跳过它。先判断是否已被取代，是因为仅凭这一条就能确定是否排除该记录；即使补全已退役的记录，也不能让它重新入选。
    _dropped = _offered_hashes - set(pred_index["prediction_hash"])
    _dropped_superseded = len(_dropped & _retired)
    # 显示文字：已从 `{_offered}` 个预测集中排除 `{len(_dropped)}` 个：`{len(_dropped) - _dropped_superseded}` 个不完整，`{_dropped_superseded}` 个已被所属集合的后续版本取代
    print(
        f"  Excluded {len(_dropped)} of {_offered} prediction sets: "
        f"{len(_dropped) - _dropped_superseded} not complete, "
        f"{_dropped_superseded} superseded by a later generation of their own population",
        flush=True,
    )

# 成员资格检查放在这里，与上面的排除步骤分开，有两个容易忽略的原因。首先，资格检查的报错路径必须保留：如果目录筛选清空了候选池，就必须抛出指出记录不完整或已被取代的错误；若走到这里才报错，就会把候选池为空误报为预测尚未发布。其次，上面的 _dropped 从原集合中减去保留项，再将排除项分成两类计数。如果提前按成员资格剔除记录，这些记录就会被算作不完整。
#
# 按成员资格筛出的集合与上面按排除条件得到的集合不同，此前扫描用的是较宽松的条件。“未退役”允许纳入从未被任何集合列出的预测，因为案例中从未发布的实验自然不会被任何集合退役；“已发布”则会排除这种预测。`published_members_at` 自身会扣除已退役的集合成员，因此这项检查绝不会更宽松。`sp500_equity_option_analytics/14_backtest:292` 已经采用同样的检查方式。即使结果相同，也应消除九个案例使用两套规则的不一致。
#
# 在这里，两条规则对发布情况给出的答案一致：注册表发布了 784 个预测集，存有的也是 784 个。但这并不表示筛选器没有作用。2026-09-13 的正式运行显示，它分两步缩小了候选池，两步都实际剔除了记录：
#
# 784 个成员中有 220 个被剔除，因为其横截面覆盖范围小于特征面板所提供的范围
# 现行集合中有 564 个预测集
# 对于此标签，又排除了 80 个预测集，它们完整且未退役，但没有任何现行集合发布它们
# 共扫描 162 个预测集
#
# 首个被点名剔除的是一个 `deep_learning/lstm_h64` 预测集，它只覆盖输入面板所提供的（实体，交易时段）组合的 81.2%。上次扫描没有这层筛选，进入第 2 轮的八项中，四项是覆盖率为 67.4% 的 `nlinear` 检查点，另四项是输出常数的 L1 线性模型预测集，8,006,995 行中只有两个不同的预测值。因此，在 360 次入场机制回测中，有 180 次是在无法对股票排序的预测上评估包含 45 个方案的入场网格。
#
# `None` 表示注册表根本没有声明任何集合，例如使用测试夹具或全新克隆的仓库时，此时没有可供筛选的依据。因此保留原有范围，不把候选池缩减为空，这就是 `prediction_members_in_force` 返回 `None` 的含义。
#
# 这项检查很慢，而且执行时没有输出。它会打开每个已发布成员的产物，检查股票代码覆盖情况。对这个注册表而言，需要读取 784 个 parquet 文件，共计 94.3 GB。在 2026-09-13 的正式运行中，实测耗时 **8,608 s - 2 h 23 m，每个成员 11.0 s**。这些时间都花在扫描的第一次回测之前，期间没有任何打印输出，因为本单元格中的所有打印语句都在调用返回之后才执行。这是检查本身需要的时间，程序并未挂起；在这里说明，是为了让下一位盯着静默日志的读者知道原因。这项检查也不区分标签：无论调用方扫描哪个标签，它都会检查每个已发布成员的覆盖情况，因此有三分之二的读取针对本次运行根本不涉及的标签。若要仅检查调用方能使用的候选项，需要修改共享辅助函数，因此本笔记本只说明情况，不在此处改动。
_members, _population_notes = prediction_members_in_force(study, CASE_DIR)
for _note in _population_notes:
    print(f"  {_note}", flush=True)
if _members is not None:
    # 显示文字：现行集合中有 `{len(_members):,}` 个预测集
    print(f"  {len(_members):,} prediction sets in the populations in force", flush=True)
    _before_membership = set(pred_index["prediction_hash"])
    pred_index = pred_index.filter(pl.col("prediction_hash").is_in(list(_members)))
    _unpublished = _before_membership - set(pred_index["prediction_hash"])
    if _unpublished:
        # 显示文字：又排除了 `{len(_unpublished)}` 个预测集，它们完整且未退役，但没有任何现行集合发布它们
        print(
            f"  Excluded {len(_unpublished)} further prediction sets that are complete and "
            "not retired but that no population in force publishes",
            flush=True,
        )
    if pred_index.is_empty():
        msg = (
            f"{len(_before_membership)} prediction sets for {CASE_STUDY_ID}/{LABEL}/{SPLIT} "
            "are complete and not retired, and no population in force publishes any of "
            f"them. The registry publishes {len(_members):,} prediction identities under "
            f"{len(published_population_names_at(CASE_DIR))} population names; this label's "
            "rows are in none of them, so the model notebook that wrote them registered "
            "them outside the population mechanism. Re-run it before sweeping."
        )
        raise RuntimeError(msg)

# 在此处保存允许扫描使用的候选池，也就是上面的成员资格和覆盖率筛选之后、下面的预览截断之前。集成模型读取这个候选池；目录层的 `_admissible` 只表示“完整且未退役”，在两项筛选之前就已确定。之所以在截断前保存，是因为 `TOP_N_PREDICTIONS` 限制的是预览运行*扫描*哪些预测，不影响本案例可以对哪些预测取平均。
SWEPT_POOL = set(pred_index["prediction_hash"])

if TOP_N_PREDICTIONS > 0:
    pred_index = pred_index.head(TOP_N_PREDICTIONS)

n_predictions = len(pred_index)
# 显示文字：待扫描的预测数：`{n_predictions}`
print(f"Predictions to sweep: {n_predictions}", flush=True)
ic_min, ic_max = pred_index["ic_mean"].min(), pred_index["ic_mean"].max()
# 显示文字：IC 范围：`{ic_min:.4f}` — `{ic_max:.4f}`
# 显示文字：IC 范围：尚未计算
print(
    f"  IC range: {ic_min:.4f} — {ic_max:.4f}"
    if ic_min is not None
    else "  IC range: not yet computed",
    flush=True,
)

# %%
# 要查询 setup.yaml 声明了哪些方案，而非当前面板可以交易哪些方案时，将此值作为横截面宽度传入。它大于这里所有网格声明的持股数量，因此 `get_entry_schemes_for` 不会因可行性限制而剔除任何方案，返回的是声明的方案名。
NO_FEASIBILITY_LIMIT = 1_000_000

entry_schemes = get_entry_schemes_for(
    CASE_STUDY_ID, LABEL, n_assets, long_short=bt_config.long_short
)
if MAX_ENTRY_SCHEMES:
    entry_schemes = entry_schemes[:MAX_ENTRY_SCHEMES]

# 股票池这一维度，以及各回测方案分别与哪些股票池取值组合。
#
# 这里的 `backtest.sweep.universe_filter` 声明了 `cost_feasible`，而 `universe.cost_feasible` 列出验证集的 50 个股票代码和留出集的 50 个股票代码，`apply_universe_filter` 将交易范围限定在相应的代码内。此前本笔记本没有读取这两项设置：所有已注册的规格都缺少 `signal.universe_filter`，因此 `BacktestExplorer` 将它们全部默认为 "full"。第一幕碰巧因此能够运行，两个按声明值读取数据的地方却一无所获：下面的第 4 节打印空表后以状态码 0 退出，`17_costs` 没有估算任何成本也以状态码 0 退出，只有 `20_strategy_analysis` 报错。2026-09-09 实测：已注册 202 次信号回测，包含该键的有 0 次。
_declared_universes = [u for u in get_universe_filters_for(CASE_STUDY_ID) if u]
universe_filters: list[str | None] = [None, *_declared_universes]

# 分两轮遍历网格，两轮的安排在 `backtest.sweep.signal_passes` 中声明。
#
# 此前这个单元格会针对每个预测，将所有方案与所有股票池交叉组合。在本案例中，这意味着 741 个预测集 × 117 个方案 × 2 个股票池 = 173,394 次回测。2026-09-11 实测，该面板的一次回测耗时 31.8 s，因此跑完所有组合约需 1,500 小时。书中其他案例声明的入场方案均不超过四个，股票池均不超过一个。
#
# 第 1 轮在最终策略交易的股票池中，以三种持股数量构建等权组合，判断哪些预测值得研究。第 2 轮考察入场机制如何影响交易结果，只考察第 1 轮排名最高的预测。两个问题需要覆盖的范围不同，此前做一次全组合扫描，却按较大的范围回答了两个问题。
_passes = get_signal_passes_for(CASE_STUDY_ID)
_by_name = {s["name"]: s for s in entry_schemes}

if _passes is None:
    # 未声明扫描计划时，运行完整的笛卡尔积，其他所有案例都采用这种方式。
    baseline_arms = [(s, u) for u in universe_filters for s in entry_schemes]
    mechanism_arms: list[tuple[dict, str | None]] = []
    mechanism_top_n = 0
else:
    # `baseline_schemes` 中的方案名缺失有两个原因，其中只有一个是错误。`get_entry_schemes_for` 会剔除横截面无法满足的持股数量，因此，只要运行所用面板比声明的网格要求更窄，就必然会少一些方案。CI 测试夹具在十二只股票中进行多空交易，多空选股需要 2k 只不同的股票，因此 `ew_top5` 可行，而 `ew_top10` 和 `ew_top20` 都不可行。以 n_assets=12 调用此函数进行实测，得到的方案列表与该次运行完全一致。如果在任何宽度下，所有已声明的网格都无法生成某个名称，那就是 setup.yaml 中的名称拼错了。
    #
    # 解除可行性限制后再次调用同一个函数，即可区分这两种情况，无需在其他地方重复编写方案命名规则。此前的检查依据是 `MAX_ENTRY_SCHEMES`，但它回答的是另一个问题：它只是缩减规模的几种方式之一，而测试夹具执行到这里时并未设置该参数。因此，面板缩小时，即使配置正确，也会误报名称拼写错误。
    _declared_names = {
        s["name"]
        for s in get_entry_schemes_for(
            CASE_STUDY_ID,
            LABEL,
            NO_FEASIBILITY_LIMIT,
            long_short=bt_config.long_short,
            ranked_width=NO_FEASIBILITY_LIMIT,
        )
    }
    _undeclared = [n for n in _passes["baseline_schemes"] if n not in _declared_names]
    if _undeclared:
        msg = (
            f"backtest.sweep.signal_passes.baseline_schemes names {_undeclared}, which "
            f"get_entry_schemes_for does not produce for {LABEL} at any cross-section width. "
            f"Names the declared grids do produce: {sorted(_declared_names)[:8]}"
        )
        raise KeyError(msg)
    _baseline_names = [n for n in _passes["baseline_schemes"] if n in _by_name]
    if not _baseline_names:
        # 本次运行的横截面宽度不足以实现任何一个已声明的基准持股档位。这样一来，第 1 轮会在没有扫描任何方案、也没有对任何预测排名的情况下报告运行完成。此前上面的检查只是碰巧能发现这个问题。
        msg = (
            f"none of backtest.sweep.signal_passes.baseline_schemes "
            f"{_passes['baseline_schemes']} is feasible for {LABEL} on this run: "
            f"{n_assets} assets in the price panel, long_short={bt_config.long_short}, and "
            f"every declared concentration needs more names than that leaves. Declare a "
            f"smaller concentration, or widen the panel and the fitting stages together."
        )
        raise RuntimeError(msg)
    baseline_arms = [(_by_name[n], _passes["baseline_universe"]) for n in _baseline_names]
    mechanism_arms = [
        (s, _passes["baseline_universe"]) for s in entry_schemes if s["name"] not in _baseline_names
    ]
    # 参照股票池只运行标准的几档持股数量。`17_costs` 读取这些结果，以比较全股票池与筛选后的股票池；下面的第一幕也读取这些结果，作为未经筛选的基准。这里无需再做一次完整扫描。
    mechanism_arms += [
        (_by_name[n], _passes["reference_universe"])
        for n in _passes["reference_schemes"]
        if n in _by_name
    ]
    mechanism_top_n = _passes["mechanism_top_n"]

# 显示文字：入场方案（`{len(entry_schemes)}`）：
print(f"\nEntry schemes ({len(entry_schemes)}):", flush=True)
for es in entry_schemes:
    print(f"  {es['name']}: {es['method']} (top_k={es.get('top_k', '-')})", flush=True)
print(
    "Universes: " + ", ".join("full" if u is None else str(u) for u in universe_filters),
    flush=True,
)

n_pass2_predictions = min(mechanism_top_n, n_predictions) if mechanism_arms else 0
n_pass1 = n_predictions * len(baseline_arms)
n_pass2 = n_pass2_predictions * len(mechanism_arms)
total_backtests = n_pass1 + n_pass2
# 显示文字：第 1 轮（基准）：`{n_predictions}` 个预测 × `{len(baseline_arms)}` 个方案 = `{n_pass1}` 次回测
print(
    f"\nPass 1 (baseline): {n_predictions} predictions × {len(baseline_arms)} arms "
    f"= {n_pass1} backtests",
    flush=True,
)
# 显示文字：第 2 轮（入场机制）：按第 1 轮夏普比率排名的前 `{n_pass2_predictions}` 个预测 × `{len(mechanism_arms)}` 个方案 = `{n_pass2}` 次回测
print(
    f"Pass 2 (mechanism): top {n_pass2_predictions} by pass-1 Sharpe × "
    f"{len(mechanism_arms)} arms = {n_pass2} backtests",
    flush=True,
)
# 显示文字：整个网格共计 `{total_backtests}` 次回测
print(f"Total grid: {total_backtests} backtests", flush=True)

# %%
t0 = time.time()
tally = {"completed": 0, "skipped": 0, "failed": 0}
existing_hashes = load_existing_backtest_hashes(CASE_STUDY_ID, stage="signal")
# 合并已注册的标识与本次扫描已加入队列的标识。两者都意味着“运行这个网格单元不会增加新结果”，这正是判断是否跳过该单元的依据。
planned = set(existing_hashes)
# 显示文字：注册表中已有的信号阶段哈希值数量：`{len(existing_hashes):,}`
print(f"Existing signal-stage hashes in registry: {len(existing_hashes):,}", flush=True)


def run_arms(rows, arms, pass_name):
    # 中文说明
    # 执行一轮扫描：对 `rows` 中的每个预测运行 `arms` 中的每个方案。
    #
    # 两轮执行同一个循环，区别仅在于传入哪些预测和哪些方案。如果没有传入方案，该轮就返回空结果，无需抛出异常：预览运行会截短方案列表，因此第 2 轮为空也是正常情况。
    """Run one pass: every arm in `arms` against every prediction in `rows`.

    Both passes walk the same loop, so what separates them is only which
    predictions and which arms they are handed. A pass that is given no arms
    returns nothing rather than raising: a preview run truncates the scheme list
    and can legitimately leave pass 2 empty.
    """
    out = []
    n_cells = len(rows) * len(arms)
    if not n_cells:
        # 显示文字：`{pass_name}`：没有网格单元
        print(f"\n{pass_name}: no grid cells", flush=True)
        return out
    # 显示文字：`{pass_name}`：`{len(rows)}` 个预测 × `{len(arms)}` 个方案 = `{n_cells}` 个网格单元
    print(
        f"\n{pass_name}: {len(rows)} predictions × {len(arms)} arms = {n_cells} cells", flush=True
    )

    for i, pred_row in enumerate(rows.iter_rows(named=True)):
        pred_hash = pred_row["prediction_hash"]
        source = pred_row["source"]
        ic_mean = pred_row["ic_mean"]

        pending_schemes = []

        for j, (scheme, universe) in enumerate(arms):
            idx = i * len(arms) + j + 1

            signal = {
                "method": scheme["method"],
                "top_k": scheme.get("top_k", 20),
                "long_short": bt_config.long_short,
            }
            signal.update({k: v for k, v in scheme.items() if k not in ("name", "method")})
            # 仅在声明了筛选器时才写入该键。在规格中写入 `None` 与省略该键不同：写入会改变引入这个维度之前注册的每条记录的 `backtest_hash`。正因如此，`get_universe_filters_for` 会将 "full" 和 "none" 统一转换为 None。
            if universe is not None:
                signal["universe_filter"] = universe
            spec = build_backtest_spec(
                CASE_STUDY_ID,
                bt_config,
                prices=prices,
                traded_universe=TRADED_UNIVERSE,
                prediction_hash=pred_hash,
                initial_cash=bt_config.initial_cash,
                chapter="ch16",
                label=LABEL,
                signal=signal,
            )
            backtest_hash = backtest_hash_from_parts(pred_hash, serializable_backtest_spec(spec))

            if backtest_hash in planned:
                # 跳过的单元既要计数，也要留下记录。跳过仅意味着本轮该单元的结果已在注册表中。第 2 轮根据第 1 轮的全部单元排名，不能只用本次调用恰好计算的那部分。
                tally["skipped"] += 1
                out.append(
                    {
                        "prediction_hash": pred_hash,
                        "source": source,
                        "family": pred_row["family"],
                        "config_name": pred_row["config_name"],
                        "ic_mean": ic_mean,
                        "signal_method": scheme["name"],
                        "universe": "full" if universe is None else universe,
                        "pass": pass_name,
                        "backtest_hash": backtest_hash,
                        "ran": False,
                        # 跳过的单元，其指标保存在注册表中，此处没有。`out` 的两部分必须使用相同的数据模式，polars 才能将它们合成一个数据框。
                        "sharpe": None,
                        "total_return": None,
                        "max_drawdown": None,
                        "cagr": None,
                        "volatility": None,
                        "num_trades": None,
                        "failure": None,
                    }
                )
                continue
            planned.add(backtest_hash)
            pending_schemes.append((idx, scheme, universe, spec))

        if not pending_schemes:
            continue

        predictions = normalize_prediction_columns(read_predictions(CASE_STUDY_ID, pred_hash))

        for idx, scheme, universe, spec in pending_schemes:
            record = {
                "prediction_hash": pred_hash,
                "source": source,
                "ic_mean": ic_mean,
                "family": pred_row["family"],
                "config_name": pred_row["config_name"],
                "signal_method": scheme["name"],
                "universe": "full" if universe is None else universe,
                "pass": pass_name,
                "ran": True,
            }
            try:
                result = run_backtest(
                    CASE_STUDY_ID,
                    pred_hash,
                    spec,
                    prices=prices,
                    predictions=predictions,
                    label=LABEL,
                    register=True,
                    force_rebacktest=FORCE_REBACKTEST,
                    initial_cash=bt_config.initial_cash,
                    calendar=bt_config.calendar,
                )
                record.update(
                    backtest_hash=result.backtest_hash,
                    sharpe=result.metrics["sharpe"],
                    total_return=result.metrics["total_return"],
                    max_drawdown=result.metrics["max_drawdown"],
                    cagr=result.metrics.get("cagr", 0.0),
                    volatility=result.metrics.get("volatility", 0.0),
                    num_trades=result.metrics["num_trades"],
                    failure=None,
                )
                tally["completed"] += 1
                if result.backtest_hash:
                    existing_hashes.add(result.backtest_hash)
                    planned.add(result.backtest_hash)
            except Exception as exc:  # noqa: BLE001 - one cell must not end the sweep
                # 报告抛出的异常及其所在的网格单元。此前日志只记失败次数，从不列出详情，结果在 `fwd_ret_5m` 上，第 2 轮的 360 个单元有 144 个失败，运行却以状态码 0 退出，标签覆盖检查也报告正常。每次失败都是因为仓位槽方案遇到了无法用于排序的常数预测，但运行结束时没有任何信息说明原因。`record` 中已有模型家族、配置和方案，因此消息可以指出具体单元，而不只给出异常。
                tally["failed"] += 1
                # 显示文字：失败 [`{idx}`/`{n_cells}`] `{record['family']}`/`{record['config_name']}` 方案 `{record['signal_method']}`，股票池 `{record['universe']}`（预测 `{pred_hash[:12]}`）：`{type(exc).__name__}`：`{exc}`
                print(
                    f"  FAILED [{idx}/{n_cells}] {record['family']}/{record['config_name']} "
                    f"{record['signal_method']} on {record['universe']} "
                    f"(pred {pred_hash[:12]}): {type(exc).__name__}: {exc}",
                    flush=True,
                )
                record.update(
                    backtest_hash=None,
                    sharpe=None,
                    total_return=None,
                    max_drawdown=None,
                    cagr=None,
                    volatility=None,
                    num_trades=None,
                    failure=f"{type(exc).__name__}: {exc}",
                )
            out.append(record)

            if idx % 20 == 0 or idx == n_cells:
                elapsed = time.time() - t0
                rate = idx / elapsed if elapsed > 0 else 0
                # 显示文字：[`{idx}`/`{n_cells}`] `{elapsed:.0f}`s（`{rate:.1f}` 次回测/s） | 已完成：`{tally['completed']}` 已跳过：`{tally['skipped']}` 失败：`{tally['failed']}`
                print(
                    f"  [{idx}/{n_cells}] {elapsed:.0f}s ({rate:.1f} bt/s) | "
                    f"completed: {tally['completed']} skipped: {tally['skipped']} "
                    f"failed: {tally['failed']}",
                    flush=True,
                )
    return out


baseline_results = run_arms(pred_index, baseline_arms, "Pass 1 (baseline)")

# %% [markdown]
# <a id="which-predictions-pass-2-studies"></a>
#
# ### 第 2 轮研究哪些预测
#
# 入场机制的参数网格只用于第 1 轮得分最高的预测。排名依据是第 1 轮在验证集上的夏普比率。
#
# 这里不按信息系数排名。`load_prediction_index` 返回的行按 `ic_mean` 降序排列，如果只取前几行（`top_n_predictions.signal` 就是这样做的），哪些模型有机会接受回测就取决于秩相关系数。两组预测即使排序质量相同，只要换手率不同，秩相关系数就无法反映两者交易结果的差异，这正是本章讨论的问题。因此，本书每个案例都声明了 `signal: 0`。
#
# 这种做法也继承了第 1 轮选择基准时的任意性：在三种持仓集中度下等权配置，只是依据预测进行交易的一种方式。适合持仓槽位机制却不适合等权配置的预测进不了第 2 轮。这是两轮设计本身的特点，并非这个网格独有，也是省去全组合回测的代价。

# %%
# 虽然刚结束的第 1 轮会把新算出的结果写入注册表，同时生成 `baseline_results`，但排名所用的夏普比率取自注册表。标识已登记的网格单元会被跳过，因此扫描可以断点续跑。对于这些单元，本次调用不会重新计算指标。如果只按本次调用算出的指标排名，排名范围就取决于第 1 轮还剩哪些单元要算：首次运行时涵盖整轮，中断后续跑时只涵盖其中一部分，重新运行已完成的扫描时则一个单元也没有。这样一来，入选名单就可能在没有任何提示的情况下改变，甚至变空。无论是否续跑，注册表都保存着第 1 轮全部单元的结果。
#
# 按显式指定的模式，仅用两个哈希字段构建数据框，无须使用整条记录。`pl.DataFrame` 根据前 100 行推断模式，而被跳过记录的指标列全为空值。如果先跳过前一百个单元，再计算一个单元，就会向推断为 Null 类型的列传入浮点数，导致数据框构建失败，连丢弃这些列的 `.select` 都来不及执行。长时间扫描中断后续跑时，记录恰好会按这种顺序出现。
_cells = pl.DataFrame(
    [
        {"prediction_hash": r["prediction_hash"], "backtest_hash": r["backtest_hash"]}
        for r in baseline_results
    ],
    schema={"prediction_hash": pl.String, "backtest_hash": pl.String},
    orient="row",
).drop_nulls()
pass2_index = pred_index.head(0)
if mechanism_arms and not _cells.is_empty():
    _conn = sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db"))
    _metrics = pl.read_database(
        "SELECT backtest_hash, sharpe FROM backtest_metrics",
        connection=_conn,
        schema_overrides={"sharpe": pl.Float64},
    )
    _conn.close()
    # 这里仅用 `drop_nulls` 就足以完成检查，原因仅在于夏普比率经 SQLite 存取。若某条回测路径破产，其所有排名指标（`backtest_runner.RUIN_UNRANKABLE_METRICS`）都会写为 `float("nan")`。如果读回 polars 的仍是 NaN，它就不会被 `drop_nulls` 滤掉，而且在 `descending=True` 时会排在所有有限的夏普比率之前，让破产策略占用第 2 轮的一个名额。SQLite 没有 NaN，会将其存为 NULL，因此检查空值就足够了。如果从注册表以外的地方读取分数，这一行还需要 `is_finite`。
    _scored = _cells.join(_metrics, on="backtest_hash", how="inner").drop_nulls("sharpe")
    if not _scored.is_empty():
        _ranked = (
            _scored.group_by("prediction_hash")
            .agg(best_sharpe=pl.col("sharpe").max())
            .sort("best_sharpe", descending=True)
            .head(mechanism_top_n)
        )
        pass2_index = pred_index.join(
            _ranked.select("prediction_hash"), on="prediction_hash", how="inner"
        )
        print(
            _ranked.join(
                pred_index.select("prediction_hash", "source", "family"),
                on="prediction_hash",
                how="left",
            ).select("source", "family", "best_sharpe")
        )

if mechanism_arms and pass2_index.is_empty():
    # 第 1 轮没有为任何网格单元登记指标，因此第 2 轮无从选择，只会在空数据框上运行，而扫描仍会报告成功。
    msg = (
        f"pass 1 ran {len(_cells)} grid cells for {LABEL} and the registry holds a Sharpe "
        "for none of them, so the mechanism grid has nothing to select. Either every "
        "pass-1 backtest failed, or the metrics were written to a different registry than "
        f"{CASE_DIR / 'run_log' / 'registry.db'}."
    )
    raise RuntimeError(msg)

# %%
mechanism_results = run_arms(pass2_index, mechanism_arms, "Pass 2 (mechanism)")
results = baseline_results + mechanism_results

elapsed = time.time() - t0
completed, skipped, failed = tally["completed"], tally["skipped"], tally["failed"]
# 显示文字：扫描完成，耗时 `{elapsed:.0f}`s：`{reuse_disclosure(completed, skipped, failed)}`
print(
    f"\nSweep complete in {elapsed:.0f}s: {reuse_disclosure(completed, skipped, failed)}",
    flush=True,
)

# %% [markdown]
# <a id="3-full-universe-signal-evaluation-act-1"></a>
#
# ## 3. 全股票池信号评估（第 1 幕）
#
# 本节**只读**，通过 `BacktestExplorer` 查询注册表，读取未做成本可行性筛选的记录。通过成本筛选的策略见第 4 节。
#
# 这里读取第 2 轮中未经筛选的一组方案：使用第 1 轮排名最高的预测，面板中所有股票均可入选，分别对排名前 5、10 和 20 的股票等权配置。持仓槽位机制只在筛选后的股票池上运行，因此这些记录中没有该机制。本节在同一入场规则下比较不同持仓集中度和不同模型族。入场规则之间的比较见第 4 节。
#
# 用未经筛选的方案与筛选后的方案对照，就能用实测结果检验成本筛选这一决策：对相同的预测使用相同的三种交易方式，分别考察有无这一约束时的表现。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)
print(repr(explorer))

# 第 1 幕仅考察全股票池。成本可行策略的记录（universe_filter == "cost_feasible"）在第 4 节分析。
all_signal = explorer.best(stage="signal", top_n=99999)
full_signal = all_signal.filter(pl.col("universe_filter") == "full")
# 显示文字：全股票池信号回测数：`{full_signal.height:,}`（信号阶段共有 `{all_signal.height:,}` 条记录）
print(
    f"Full-universe signal backtests: {full_signal.height:,} "
    f"(of {all_signal.height:,} total signal-stage rows)"
)

# %% [markdown]
# <a id="what-turnover-does-to-the-same-ordering"></a>
#
# ### 同一排序下，换手如何影响交易结果
#
# 对同一排序，两种入场方案引发的交易量不同。等权 top-k 方案在每个决策时点重新排序并调仓，只要一只股票跌出入选范围，就卖出它并买入另一只。槽位机制维持固定数量的头寸，只有候选股票得分高于拟替换的持仓时才换仓，因此只要现有持仓仍有竞争力，就继续持有。
#
# 用同一组预测比较两者，唯一的差别就是交易规则，因此可以将换手成本与排序质量的影响区分开来。下文按方法汇总结果，展示其分布，而非每种方法只报一个数。在这样大的网格中，结果最极端的配置最可能反映噪声，中位数更能体现方法本身的表现。

# %%
method_split = (
    full_signal.group_by("signal_method")
    .agg(
        n=pl.len(),
        pos_frac=(pl.col("sharpe") > 0).mean().round(3),
        sharpe_max=pl.col("sharpe").max().round(2),
        sharpe_median=pl.col("sharpe").median().round(2),
    )
    .sort("n", descending=True)
)
print(method_split)

# %% [markdown]
# <a id="the-strongest-validation-configurations"></a>
#
# ### 验证表现最好的配置
#
# 下表列出扫描中得分最高的配置，留待流程后续进行样本外检验。解读此表时要注意两点。
#
# 这些配置位居一个大型网格的前列，因此它们最适合这个特定的验证窗口，排名靠前也有运气成分。网格越大，运气对头部排名的影响就越大。
#
# 此处并未选定配置。后续采用哪个配置，只按策略分析笔记本中的规则选择一次，并且只在留出集上检验一次。

# %%
top = full_signal.sort("sharpe", descending=True).head(10)
print(top.select("source", "signal_method", "sharpe", "cagr", "max_drawdown"))

# %% [markdown]
# <a id="model-family-comparison-across-the-universe"></a>
#
# ### 全股票池上的模型族比较
#
# 将扫描结果按生成各组预测的模型族分组，可以考察一个模型族的排序质量能否体现在交易结果上。
#
# 两者未必一致，原因在于换手。模型即使能很好地对股票做横截面排序，如果其评分在相邻决策时点之间跳变，策略表现仍可能很差，因为每次跳变都会引发交易，而每笔交易都要付出买卖价差。离散评分（例如根据预测类别得到的评分）呈阶梯式变化，在排序质量相同的情况下，比连续评分引发的交易更多。

# %%
families = (
    full_signal.group_by("family")
    .agg(
        n=pl.len(),
        sharpe_max=pl.col("sharpe").max(),
        sharpe_median=pl.col("sharpe").median(),
    )
    .sort("sharpe_max", descending=True)
)
print(families)

# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 夏普比率分布直方图（全股票池）
if not full_signal.is_empty():
    axes[0].hist(full_signal["sharpe"].to_numpy(), bins=30, edgecolor="white")
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1)
    # 显示文字：夏普比率
    axes[0].set_xlabel("Sharpe Ratio")
    axes[0].set_ylabel("Count")
    # 显示文字：全股票池扫描：换手率主导夏普比率的分布
    axes[0].set_title("Full-Universe Sweep: Turnover Drives the Sharpe Distribution")

    # IC 与夏普比率
    axes[1].scatter(
        full_signal["ic_mean"].fill_null(0).to_numpy(),
        full_signal["sharpe"].to_numpy(),
        alpha=0.4,
        s=20,
    )
    # 显示文字：预测 IC（均值）
    axes[1].set_xlabel("Prediction IC (mean)")
    # 显示文字：回测夏普比率
    axes[1].set_ylabel("Backtest Sharpe")
    # 显示文字：IC → 夏普比率：预测更好 = 交易表现更好？
    axes[1].set_title("IC → Sharpe: Better Prediction = Better Trading?")

# 不调用 `tight_layout()`：`matplotlibrc` 已为所有图设置布局引擎，再执行一次布局只会在渲染输出中产生警告，无助于改善布局。
# 显示文字：两幅图并排展示全股票池基准扫描的结果。左图是回测夏普比率的直方图，分为 30 组，纵轴为频数，横轴为夏普比率，零值处有一条红色竖虚线。右图是散点图，纵轴为回测夏普比率，横轴为平均预测 IC，每个半透明点代表一种回测配置。两幅图从相反的方向回答同一个问题：直方图中夏普比率的差异，有多少可以用预测质量解释？
show_with_alt(
    fig,
    "Two panels side by side from the full-universe baseline sweep. Left: a 30-bin "
    "histogram of backtest Sharpe ratios, counts on the vertical axis and Sharpe on the "
    "horizontal, with a dashed red vertical line at zero. Right: a scatter of backtest "
    "Sharpe on the vertical axis against mean prediction IC on the horizontal, one "
    "translucent point per backtested configuration. The two panels answer the same "
    "question from opposite directions: how much of the Sharpe spread the histogram shows "
    "is accounted for by prediction quality.",
)

# %% [markdown]
# <a id="sharpe-vs-trade-count-diagnostic"></a>
#
# ### 用交易笔数与夏普比率诊断成本问题
#
# 在 15 分钟的决策频率下，夏普比率与交易笔数的关系揭示了成本占主导的问题。交易笔数多（频繁调仓）的策略，其夏普比率远低于零，因为成本拖累随交易笔数线性增加。只有交易极少的配置才有正的夏普比率：它们要么是退化策略（深度学习模型给出的预测近乎恒定），要么持仓极为集中（top_k=5，且很少换仓）。
#
# 这一诊断引出了第 18 章的调仓频率 × 成本分析：降低调仓频率，是从策略结构上解决成本占主导问题的办法。

# %% [markdown]
# 下面的查询仅读取全股票池的回测记录。排除筛选后股票池产生的记录，就可以单独在未筛选的基准上考察交易笔数与结果的关系，避免混入两种股票池的结果。

# %%
db_path = CASE_DIR / "run_log" / "registry.db"
conn = sqlite3.connect(str(db_path))

trade_df = pl.read_database(
    """
    SELECT
        br.backtest_hash,
        bm.sharpe,
        bm.num_trades
    FROM backtest_runs br
    JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
    WHERE br.stage = 'signal'
      AND json_extract(br.spec_json, '$.strategy.signal.universe_filter') IS NULL
    """,
    connection=conn,
    schema_overrides={"num_trades": pl.Float64, "sharpe": pl.Float64},
)
conn.close()

trade_df = trade_df.drop_nulls("num_trades")
# 显示文字：信号阶段有交易数据的回测数：`{len(trade_df)}`
print(f"Signal-stage backtests with trade data: {len(trade_df)}")
# 显示文字：交易笔数范围：`{trade_df['num_trades'].min():.0f}` — `{trade_df['num_trades'].max():.0f}`
print(f"Trade count range: {trade_df['num_trades'].min():.0f} — {trade_df['num_trades'].max():.0f}")
# 显示文字：交易笔数中位数：`{trade_df['num_trades'].median():.0f}`
print(f"Median trades: {trade_df['num_trades'].median():.0f}")

# %%
if not trade_df.is_empty():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 散点图：夏普比率与交易笔数
    axes[0].scatter(
        trade_df["num_trades"].to_numpy(),
        trade_df["sharpe"].to_numpy(),
        alpha=0.15,
        s=10,
    )
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1)
    # 显示文字：交易笔数
    axes[0].set_xlabel("Number of Trades")
    # 显示文字：夏普比率
    axes[0].set_ylabel("Sharpe Ratio")
    # 显示文字：夏普比率与交易笔数（基准阶段）
    axes[0].set_title("Sharpe vs Trade Count (baseline stage)")

    # 仅突出显示夏普比率为正的配置
    positive = trade_df.filter(pl.col("sharpe") > 0)
    if not positive.is_empty():
        # 显示文字：夏普比率 > 0（`{len(positive)}`）
        axes[0].scatter(
            positive["num_trades"].to_numpy(),
            positive["sharpe"].to_numpy(),
            color="green",
            alpha=0.6,
            s=20,
            label=f"Sharpe > 0 ({len(positive)})",
        )
        axes[0].legend()

    # 直方图：交易笔数分布
    axes[1].hist(trade_df["num_trades"].to_numpy(), bins=50, edgecolor="white")
    axes[1].set_xlabel("Number of Trades")
    axes[1].set_ylabel("Count")
    # 显示文字：交易笔数分布
    axes[1].set_title("Distribution of Trade Counts")

    # 参见上图的注释：整个代码仓库统一设置布局引擎。
    # 显示文字：两幅图并排展示。左图是散点图，纵轴为回测夏普比率，横轴为交易笔数，每个半透明灰点代表一种回测配置。夏普比率为零处有一条红色水平虚线，高于零的配置用绿色重绘，图例中列出其数量。右图将同一批交易笔数绘成 50 组的直方图，纵轴为频数。对照绿色点的横轴位置与直方图中数据集中的区间。
    show_with_alt(
        fig,
        "Two panels side by side. Left: a scatter of backtest Sharpe on the vertical axis "
        "against number of trades on the horizontal, one translucent grey point per "
        "backtested configuration, with a dashed red horizontal line at zero Sharpe and "
        "the configurations above zero redrawn in green and counted in the legend. Right: "
        "a 50-bin histogram of the same trade counts, counts on the vertical axis. Read "
        "the horizontal position of the green points against the bulk of the histogram.",
    )

    # 小结：夏普比率为正的策略交易笔数少
    if not positive.is_empty():
        # 显示文字：夏普比率为正的回测数：`{len(positive)}` / `{len(trade_df)}`（`{len(positive) / len(trade_df):.1%}`）
        print(
            f"\nPositive-Sharpe backtests: {len(positive)} / {len(trade_df)} "
            f"({len(positive) / len(trade_df):.1%})"
        )
        # 显示文字：交易笔数中位数（夏普比率为正）：`{positive['num_trades'].median():.0f}`
        print(f"  Median trades (positive Sharpe): {positive['num_trades'].median():.0f}")
        # 显示文字：交易笔数中位数（全部）：`{trade_df['num_trades'].median():.0f}`
        print(f"  Median trades (all): {trade_df['num_trades'].median():.0f}")
        # 显示文字：→ 全部策略的交易笔数中位数是夏普比率为正策略的 `{trade_df['num_trades'].median() / max(positive['num_trades'].median(), 1):.1f}` 倍
        print(
            f"  → Positive Sharpe strategies trade "
            f"{trade_df['num_trades'].median() / max(positive['num_trades'].median(), 1):.1f}x less"
        )

# %% [markdown]
# 无论排序质量如何，预测值在相邻 K 线之间变化小，引发的换仓就少，付出的价差成本也低。这相当于让模型预测的平滑程度决定交易频率，却没有人主动做过这项决策。`17_costs` 直接扫描调仓频率，显式地做出这项决策。

# %% [markdown]
# <a id="4-the-cost-feasible-carrier-act-2"></a>
#
# ## 4. 成本可行的交易策略（第 2 幕）
#
# 第 1 幕已经表明，对全部 113 只股票排序并在每根 K 线上调仓，所得收益抵不过成本。第 2 幕应用可行性分析中的**成本可行性筛选**（只交易成本可行股票池，即交易成本最低的股票，每个数据划分内的名单固定），并用控制换手的**持仓槽位机制**取代逐根 K 线调仓：同时持有的头寸数（槽位数）固定，每只股票的信号超过该股滚动计算的百分位阈值时才建仓。每个头寸都有最长持有期限，只有更新的信号才能将其替换。这样，组合在持仓构成变化时才交易，不必在每根 K 线上重新排序。机制详见 `case_studies/utils/slot_strategy.py`。
#
# 这里展示的方案固定了同时可用的槽位数、头寸最长持有时间、信号入场须超过的百分位以及退出规则。选定这四项设置的网格扫描只在筛选后的股票池上运行，入选方案也在同一股票池上评估：机制的目的是降低交易高成本尾部股票所付出的代价，如果面板仍保留这些股票，就无从为这一目的择优。这些回测以 `universe_filter='cost_feasible'` 登记，可直接查询。

# %% [markdown]
# <a id="the-forecast-the-chapter-carries"></a>
#
# ### 本章最终采用的预测
#
# 本章最终采用的策略不依赖单一模型交易，而是对研究中所有正则化 LightGBM 模型的预测取平均，以此形成统一的交易排序。这些模型共有十二种配置，由三种损失函数与四种叶节点数组合而成。
#
# 要按这个集成预测交易，得先把它构建出来，这一步就在此处完成。成员从注册记录中确定，无须逐一列举。每个成员采用其最后一个检查点的预测，平均结果以 `family='ensemble'` 单独登记为一个预测集。此后，下游各环节都按读取单个模型预测的方式读取它，包括下文的回测、留出集笔记本，以及 `20_strategy_analysis` 中的跨案例比较。
#
# 取平均的目的并非改善预测，通常也不会得到更好的预测。它给出的是一个没有经过人为挑选的预测。生成这一预测的规则在查看验证窗口之前就已固定，因此验证结果衡量的是这条规则的表现，而非原本可以报告的十二个结果中的最佳表现。
#
# 每个成员采用最后一个检查点而非表现最好的检查点，理由相同：如果根据验证表现选择检查点，做选择和评估结果用的就是同一个窗口。

# %%
_ens = load_ensemble_declaration(CASE_STUDY_ID)
ensemble_prediction_hash = None
# 记录平均预测涵盖的配置数。到了笔记本后面，不能靠 `_members` 确定这个数量：在下面的分支将它重新绑定到 `resolve_members` 返回的数据框之前，它保存的是成员筛选得到的现行预测标识。若跳过集成，后续读取 `.height` 时面对的就会是一个 frozenset。
ENSEMBLE_MEMBER_COUNT = None
if _ens is None:
    # 显示文字：本案例未声明集成模型。
    print("No ensemble declared for this case study.", flush=True)
elif EXECUTION_TIER != "canonical":
    # 预览运行的训练规格必须让标识反映其缩减范围。这个集成本身没有额外缩减，只对实际成员的预测取平均。集成属于正式运行层级。若正式注册表中已有相应记录，预览运行就读取这些记录，否则将第 4 节的集成结果行留空。
    # 显示文字：已跳过集成：集成属于正式运行层级，本次运行的层级为 `{EXECUTION_TIER}`。
    print(f"Ensemble skipped: it is a canonical-tier object and this run is {EXECUTION_TIER}.")
else:
    # 使用扫描实际采用的候选池，两个阶段由此自然保持一致，无须依赖注释约定。此前传入的是 `_admissible`，它只反映目录筛选的条件，即记录完整且未退役；计算它时，`prediction_members_in_force` 尚未根据发布状态和横截面覆盖率缩小候选池。2026-09-13 的运行中，目录有 784 条记录，实际扫描的只有 162 条。因此，未发布或覆盖不足的成员即使被扫描排除在回测之外，仍可能进入集成，并随集成的发布流入下游。
    #
    # 在此基础上还要排除退化预测集，因为扫描本身不检查退化情况，而且把常数预测计入均值，相当于加入一个固定偏移量，并非仅仅加入一个较弱的成员。这个注册表中的四个 L1 线性模型预测集在 8,006,995 行中只有两个不同的预测值。
    _eligible = SWEPT_POOL - degenerate_prediction_hashes(CASE_DIR)
    _members = resolve_members(
        CASE_DIR,
        label=LABEL,
        family=str(_ens["member_family"]),
        split=SPLIT,
        max_num_leaves=int(_ens["max_num_leaves"]),
        admissible=_eligible,
    )
    _member_spec_json = sqlite3.connect(
        f"file:{CASE_DIR / 'run_log' / 'registry.db'}?mode=ro", uri=True
    )
    try:
        _row = _member_spec_json.execute(
            "SELECT spec_json FROM training_runs WHERE training_hash = ?",
            (_members["training_hash"][0],),
        ).fetchone()
    finally:
        _member_spec_json.close()
    _member_spec = json.loads(_row[0])
    _task = (_member_spec.get("computation", {}).get("task") or {}).get("type")

    if _task != "regression":
        # 对类别评分取平均与对预测值取平均的构造方式不同：前者需要类别取值和划分这些类别所依据的连续变量列，注册表也要求提供两者。主策略使用连续标签，因此这里不凭猜测构建类别评分集成。
        # 显示文字：已跳过 `{LABEL}` 的集成：其 `{_ens['member_family']}` 成员属于 `{_task}` 模型，而这里仅对回归模型定义了平均预测。
        print(
            f"Ensemble skipped for {LABEL}: its {_ens['member_family']} members are "
            f"{_task} models, and a mean forecast is defined here for regression only.",
            flush=True,
        )
    else:
        ENSEMBLE_MEMBER_COUNT = _members.height
        # 显示文字：集成成员（`{_members.height}` 个，`{_ens['member_family']}`，叶节点数 <= `{_ens['max_num_leaves']}`，取最后一个检查点）：
        print(
            f"Ensemble members ({_members.height}, {_ens['member_family']} at "
            f"<= {_ens['max_num_leaves']} leaves, last checkpoint):",
            flush=True,
        )
        for _m in _members.iter_rows(named=True):
            # 显示文字：`{_m['config_name']:22}` 叶节点数 `{_m['num_leaves']:>3}`  检查点 `{_m['checkpoint_value']}`
            print(
                f"  {_m['config_name']:22} leaves {_m['num_leaves']:>3}  "
                f"checkpoint {_m['checkpoint_value']}",
                flush=True,
            )

        _spec = ensemble_training_spec(
            _row[0],
            members=_members,
            method=str(_ens["method"]),
            config_name=str(_ens["config_name"]),
            provenance={
                "entry_point": "case_studies.utils.ensemble",
                "notebook_path": "14_backtest",
                "member_family": str(_ens["member_family"]),
            },
        )
        _ens_training_hash = register_training_run(
            CASE_STUDY_ID, _spec, case_dir=CASE_DIR, entry_point="14_backtest.py"
        )
        _averaged = mean_forecast(CASE_STUDY_ID, _members["prediction_hash"].to_list())
        ensemble_prediction_hash = register_prediction_set(
            CASE_STUDY_ID,
            _ens_training_hash,
            checkpoint_kind="final",
            checkpoint_value=None,
            split=SPLIT,
            predictions=_averaged,
            expected_keys=_averaged.select("fold_id", "symbol", "timestamp"),
            label=LABEL,
            case_dir=CASE_DIR,
        )
        # 登记和发布是两回事，遴选时看的是是否已发布。只有当生成该预测的程序所发布的集合仍列有该标识时，它才有资格入选。`selectable_validation_candidates` 检查的是成员资格，而非是否被排除，因此一个预测集无论多么完整，只要从未被任何集合列为成员，就不会参与排名。每个模型笔记本都发布一个集合，这里发布的是集成的集合。
        #
        # 按标签分别命名，因为本笔记本按标签分别运行，且集合一经写入就不可更改。同一哈希下重复创建集合是幂等的，因此集成未发生变化时，重新运行会打开先前发布的集合，无须写入第二代。
        #
        # 另一项设置是 `supersedes`。对于只有人工编辑才会改变集合的笔记本，这一项可选，但在这里必须设置。这个集合的唯一成员是由各成员预测值计算出的哈希，所以任何上游重新拟合都会改变集成的预测标识，例如重新拟合一个 gbm 配置、调整检查点计划或重新生成特征文件。如果沿用已有名称却改变成员，又未指明替代哪个集合，`create` 就会拒绝创建。因此，上游首次重新拟合后，发布操作就会在下文回测之前抛出异常，上一代集合仍然生效。`SUPERSEDES_LIVE` 会解析为当前生效的一代，这与解析器文档列出的三种情况都吻合：全新克隆时没有前代，原样重跑时指向同一集合，重新拟合时指向最新一代。
        _population_name = f"{CASE_STUDY_ID}-ensemble-{LABEL}-{SPLIT}-v1"
        _population = OfficialPopulation.create(
            study,
            name=_population_name,
            member_kind="prediction",
            members=(ensemble_prediction_hash,),
            supersedes=population_supersedes(
                study, name=_population_name, declared=SUPERSEDES_LIVE
            ),
        )
        # 显示文字：集成已登记：`{ensemble_prediction_hash}`（共 `{_averaged.height:,}` 行，分布在 `{_averaged['fold_id'].n_unique()}` 折中），发布名称为 `{_population.name}`
        print(
            f"\nEnsemble registered: {ensemble_prediction_hash} "
            f"({_averaged.height:,} rows over {_averaged['fold_id'].n_unique()} folds), "
            f"published as {_population.name}",
            flush=True,
        )

# %% [markdown]
# 集成只用一种入场方案进行回测，无须遍历整个网格。它是本章后续采用的预测，不再作为候选项参与遴选，使用的交易方案也已由上文的扫描确定。

# %%
if ensemble_prediction_hash is not None:
    _featured = _by_name.get(str(_ens["featured_scheme"]))
    if _featured is None:
        msg = (
            f"ensemble.featured_scheme names {_ens['featured_scheme']!r}, which "
            f"get_entry_schemes_for does not produce for {LABEL}. The declared slot grid "
            "and this name have to agree."
        )
        raise KeyError(msg)
    _signal = {
        "method": _featured["method"],
        "top_k": _featured.get("top_k", 20),
        "long_short": bt_config.long_short,
        "universe_filter": str(_ens["universe_filter"]),
    }
    _signal.update({k: v for k, v in _featured.items() if k not in ("name", "method")})
    _spec_bt = build_backtest_spec(
        CASE_STUDY_ID,
        bt_config,
        prices=prices,
        traded_universe=TRADED_UNIVERSE,
        prediction_hash=ensemble_prediction_hash,
        initial_cash=bt_config.initial_cash,
        chapter="ch16",
        label=LABEL,
        signal=_signal,
    )
    _result = run_backtest(
        CASE_STUDY_ID,
        ensemble_prediction_hash,
        _spec_bt,
        prices=prices,
        predictions=normalize_prediction_columns(
            read_predictions(CASE_STUDY_ID, ensemble_prediction_hash)
        ),
        label=LABEL,
        register=True,
        force_rebacktest=FORCE_REBACKTEST,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )
    # 显示文字：集成在 `{_featured['name']}` / `{_ens['universe_filter']}` 上的表现：夏普比率 `{_result.metrics['sharpe']:+.3f}`，交易 `{_result.metrics.get('num_trades', 0):.0f}` 笔
    print(
        f"Ensemble on {_featured['name']} / {_ens['universe_filter']}: "
        f"Sharpe {_result.metrics['sharpe']:+.3f}, "
        f"{_result.metrics.get('num_trades', 0):.0f} trades",
        flush=True,
    )

# %%
conn = sqlite3.connect(str(db_path))
carrier = pl.read_database(
    """
    SELECT
        tr.family,
        tr.config_name,
        -- Carried so a reader of this frame can ask what produced a row, and so the
        -- degeneracy filter below has something to filter on: a constant forecast is a
        -- property of the prediction set, not of the arm it was backtested under.
        br.prediction_hash,
        json_extract(br.spec_json, '$.strategy.signal.method')    AS method,
        json_extract(br.spec_json, '$.strategy.signal.max_slots')  AS slots,
        json_extract(br.spec_json, '$.strategy.signal.long_q')     AS entry_q,
        json_extract(br.spec_json, '$.strategy.signal.top_k')      AS top_k,
        bm.sharpe,
        bm.num_trades
    FROM backtest_runs br
    JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
    JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
    JOIN training_runs tr ON tr.training_hash = ps.training_hash
    WHERE br.stage = 'signal' AND ps.split = 'validation'
      AND json_extract(br.spec_json, '$.strategy.signal.universe_filter') = 'cost_feasible'
    ORDER BY bm.sharpe DESC
    """,
    connection=conn,
    schema_overrides={"sharpe": pl.Float64, "num_trades": pl.Float64},
)
conn.close()
print(carrier)

# %% [markdown]
# <a id="the-slot-mechanism-clears-the-cost-barrier"></a>
#
# ### 槽位机制跨过交易成本门槛
#
# 下表在*同一个*筛选后的股票池上并列比较选定的槽位方案和等权 top-k 基准，两者仅在交易时机上有别。读表时先看交易笔数，再看夏普比率。槽位组合维持固定数量的头寸，只有更新的信号取代现有头寸时才换仓，因此交易笔数仅为每根 K 线都重新排序时的一小部分。这是否足以跨过成本门槛，正是这里要测量的问题，实测结果直接列在输出中。

# %%
slot_design = carrier.filter(
    (pl.col("method") == "slot_persistent_signal_exit")
    & (pl.col("slots") == 10)
    & (pl.col("entry_q") == 0.9)
)
gbm_slots = slot_design.filter(pl.col("family") == "gbm")
ensemble_slot = slot_design.filter(pl.col("family") == "ensemble")
eqw = carrier.filter(pl.col("method") == "equal_weight_top_k").sort("top_k")

# 显示文字：选定的槽位方案（10 / 8h / 0.90 / 仅持有），各个 gbm 模型：
print("Featured slot design (10 / 8h / 0.90 / hold-only), single gbm models:")
if not gbm_slots.is_empty():
    # 显示文字：模型数：`{gbm_slots.height}`  夏普比率范围 `{gbm_slots['sharpe'].min():+.2f}` .. `{gbm_slots['sharpe'].max():+.2f}`  均值 `{gbm_slots['sharpe'].mean():+.2f}`
    print(
        f"  models: {gbm_slots.height}  "
        f"Sharpe range {gbm_slots['sharpe'].min():+.2f} .. {gbm_slots['sharpe'].max():+.2f}  "
        f"mean {gbm_slots['sharpe'].mean():+.2f}"
    )
else:
    # 显示文字：模型数：0（此注册表中没有该策略的记录）
    print("  models: 0 (carrier not present in this registry)")
if not ensemble_slot.is_empty():
    # 这里有两个不同的计数，以前这行输出误把第二个当成第一个：一个只有 12 个成员的集成，却显示为“72 个 gbm 的平均预测”。`gbm_slots.height` 统计的是该方案下单个 gbm 模型的回测次数。每种配置为扫描提供多个预测集，但只为集成提供一个成员。如果一次运行只读取注册表而没有构建集成，它就只知道夏普比率，不知道成员构成，输出也会明确说明这一点。
    _averaged = (
        f"{ENSEMBLE_MEMBER_COUNT} gbm configurations"
        if ENSEMBLE_MEMBER_COUNT is not None
        else "the registered members (not resolved by this run)"
    )
    # 显示文字：集成（`{_averaged}` 的平均预测，与上方 `{gbm_slots.height}` 次单模型回测对照）：夏普比率 `{ensemble_slot['sharpe'][0]:+.3f}`  交易笔数 `{ensemble_slot['num_trades'][0]:.0f}`
    print(
        f"  ENSEMBLE (mean forecast of {_averaged}, against {gbm_slots.height} "
        f"single-model backtests above): "
        f"Sharpe {ensemble_slot['sharpe'][0]:+.3f}  "
        f"trades {ensemble_slot['num_trades'][0]:.0f}"
    )
# 每个 top_k 值输出一行，而非每次回测一行。`eqw` 包含筛选后股票池上的所有等权网格单元，每个（预测集 x top_k）组合对应一个单元。2026-09-13，三种 top_k 取值各有 781 个模型，逐行遍历便在本应只有三行的标题下输出了全部 2,343 行。标题要比较的是槽位方案和某个 top_k 取值对应的方案，因此每个 top_k 对应的行都应展示该方案在所有采用它的模型上的结果分布。
# 显示文字：同一筛选后股票池上的等权 top-k（呼应第 1 幕）：
print("\nEqual-weight top-k on the same screened universe (Act-1 echo):")
_eqw_by_k = (
    eqw.group_by("top_k")
    .agg(
        n=pl.len(),
        sharpe_max=pl.col("sharpe").max(),
        sharpe_median=pl.col("sharpe").median(),
        trades_median=pl.col("num_trades").median(),
    )
    .sort("top_k")
)
for r in _eqw_by_k.iter_rows(named=True):
    # 显示文字：top_`{int(r['top_k']):<2}`：`{r['n']:>5}` 个模型  夏普比率中位数 `{r['sharpe_median']:+.3f}`  最佳值 `{r['sharpe_max']:+.3f}`  交易笔数（中位数）`{r['trades_median']:.0f}`
    print(
        f"  top_{int(r['top_k']):<2}: {r['n']:>5} models  "
        f"Sharpe median {r['sharpe_median']:+.3f}  best {r['sharpe_max']:+.3f}  "
        f"trades (median) {r['trades_median']:.0f}"
    )

# %% [markdown]
# <a id="what-an-ensemble-of-forecasts-is-for"></a>
#
# ### 预测集成的作用
#
# 将同一模型族中多个模型的预测取平均，可以得到一个不由任何单一模型决定的排序。在这样大的网格中，各配置的结果分布很广，而相邻配置间的差异又在噪声足以造成的范围内，因此不能放心地按这个区间内的排名下注：在一个验证窗口中位居榜首的配置，到了后续窗口未必仍然领先。
#
# 集成的目标并非超出这个表现区间，通常也不会超出。它免去了从区间内挑选一个成员的必要。当区间内的排名不稳定时，这一点有价值；如果验证窗口足以证明某个配置确实更好，这一点就毫无价值。
#
# 下面将集成与筛选后表现最好的单一配置作比较，但必须先排除一种情况。如果一个预测集在每折内只有一个取值，就无法为股票排序，于是槽位组合只在建仓时填充槽位，此后从不换仓。它只交易寥寥几笔，几乎不付成本，却在由成本决定的排名中居首。在这个注册表中，该方案下的每条线性模型记录都属于这种情况，因此下面的单元格会报告没有可作比较的线性模型，而非给出一个数值。
#
# 排除这些记录并不是对配置本身下判断。实际检验的是预测值：在主标签上，`lasso_a0.1` 的 8,006,995 行预测中，每折恰好只有一个取值，第 0 折全为 -0.000003，第 1 折全为 +0.000009。预测完全不随特征变化，说明在惩罚项的作用下，没有任何特征入选。此时的回测等同于买入并持有第一根 K 线上碰巧排在前面的股票。排除这些记录，就是为了避免将这种买入持有策略的夏普比率误读为线性模型的验证表现。

# %%
# 常数预测不能作为比较基准。上节用表现最好的单一配置衡量集成，而在这个注册表中，该方案下的每条线性模型记录都来自这样的预测集：8,006,995 行中只有两个不同的值。这些预测无法为股票排序，因此槽位组合只在建仓时填充槽位，此后从不重新排序。排名前 24 的记录各交易 0 到 2 笔，其中一个仅交易 1 笔的买入持有策略取得了 +1.062 的夏普比率，而集成为 +0.566。如果将前者报告为“筛选后线性配置中的最佳验证表现”，读者很容易得出集成输给线性模型的结论。
#
# 这些预测之所以占据榜首，与它们没有比较价值的原因相同：扫描结果由成本主导，不交易自然是登顶最便宜的方式。`degenerate_prediction_
# hashes` 已经标出了这些预测；它们之所以还会出现在这里，是因为扫描本身不筛除退化预测集。因此，先排除这些预测，再报告剩余结果，即使没有剩余结果也照实报告。
_degenerate = degenerate_prediction_hashes(CASE_DIR)
schematic_all = carrier.filter(
    (pl.col("family") == "linear") & (pl.col("method") == "slot_persistent_signal_exit")
)
schematic = schematic_all.filter(~pl.col("prediction_hash").is_in(list(_degenerate))).sort(
    "sharpe", descending=True
)
_dropped = schematic_all.height - schematic.height
if schematic.is_empty():
    # 显示文字：进入这一回测方案的线性配置全部退化了：全部 `{schematic_all.height}` 行结果都来自预测值为常数的预测集，因此没有可与集成模型比较的单个线性模型结果。本案例的单模型比较见上方输出的 gbm 部分，其中将集成模型的夏普比率与各个 gbm 模型夏普比率的范围和均值进行比较。
    print(
        f"No non-degenerate linear configuration reached this arm: all {schematic_all.height} "
        "of its rows come from prediction sets that hold a constant forecast, so there is no "
        "single-model linear result to compare the ensemble against. The single-model "
        "comparison this case study does have is the gbm block printed above, where the "
        "ensemble sits against the range and mean of the individual gbm models."
    )
else:
    # 标题只提到一个配置，因此只输出一个配置。此前，代码会在这个标题下逐行输出
    # 整个数据框，读者既找不到最大值，也无从得知这个最大值取自多少个结果。
    # 比较时需要知道这个数量：从 288 次试验中取最大值，
    # 与从三次试验中取最大值，含义不同。
    _top = schematic.row(0, named=True)
    # 显示文字：筛选后的 `{schematic.height}` 个线性配置中，验证表现最佳的是采用 `{int(_top['slots'])}` 个持仓槽位的线性模型，验证集夏普比率为 `{_top['sharpe']:+.3f}`，共交易 `{_top['num_trades']:.0f}` 次
    print(
        f"Highest validation outcome among the {schematic.height} screened linear "
        f"configurations: linear {int(_top['slots'])}-slot, validation Sharpe "
        f"{_top['sharpe']:+.3f} on {_top['num_trades']:.0f} trades"
    )
    if _dropped:
        # 显示文字：另排除 `{_dropped}` 行，因为其预测集中的预测值为常数
        print(f"  {_dropped} further rows excluded: their prediction sets are constant")
    if schematic.height > 1:
        _rest = schematic["sharpe"].slice(1)
        # 显示文字：其余 `{_rest.len()}` 个配置的夏普比率介于 `{_rest.min():+.3f}` 和 `{_rest.max():+.3f}` 之间，中位数为 `{_rest.median():+.3f}`
        print(
            f"  the other {_rest.len()} run from {_rest.min():+.3f} to {_rest.max():+.3f}, "
            f"median {_rest.median():+.3f}"
        )

# %% [markdown]
# <a id="deflated-sharpe-on-the-cost-feasible-carrier"></a>
#
# ### 成本可行策略的折减夏普比率
#
# 试过 K 个配置后，排名第一的配置是否确有预测能力？
# 要回答这个选择偏差问题，我们考察成本可行策略的回测组
# （`cohort_metrics`，由不确定性指标回填程序写入）。这里的有效试验次数较少，
# 因为配置搜索（持仓槽位数、持仓期限、入场和出场规则）
# 已在上游的完整股票池中完成。筛选后股票池的注册记录只包含各模型采用所选方案的结果
# 及对照结果，没有覆盖整个参数网格。
# 因此，DSR 反映的是固定交易方案后在模型家族内进行选择的影响，
# 没有涵盖完整的配置搜索。综合分析一章明确指出了这一局限。
#
# 下表按注册表中存储的原值输出，两项指标的时间尺度不同：`leader_sharpe` 已年化，
# `dsr_er` 按日计。将 `dsr_er` 乘以 252 的平方根，即可与排名第一的配置的夏普比率按同一尺度比较。
# 换算前后，其符号和 p 值均相同。

# %%
conn = sqlite3.connect(str(db_path))
dsr_cohorts = pl.read_database(
    """
    SELECT cohort_type, family, k_variants,
           n_trials_effective_er, dsr_er, dsr_er_pvalue, leader_sharpe
    FROM cohort_metrics
    ORDER BY cohort_type, family
    """,
    connection=conn,
)
conn.close()
print(dsr_cohorts)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **解读结果前，先检查回测流程。** 将随机信号输入同一回测引擎，
#    不应得到盈利策略。这项测试能发现成交时点中的前视偏差、
#    数据连接错位，以及成本模型从未扣费等问题。
#    单看参数扫描的输出，看不出这些问题。
#
# 2. **换手是策略决策，并非实现细节。** 对同一排序采用两种交易方式，
#    会得到两种不同的结果，因为一种规则会对排名的每次变化作出反应，
#    另一种只在变化大到足以替换现有持仓时才交易。
#    当调仓间隔很短时，两种规则造成的差异
#    可能超过模型之间的差异。
#
# 3. **排序质量不能直接决定交易结果。** 即使预测能很好地给股票做横截面排序，
#    按此交易仍可能亏损，因为评分本身无法说明排序多久变化一次、
#    排名靠前的股票流动性如何，
#    或者按这一排序交易要付出多少成本。
#
# 4. **缩小股票池和控制换手是两种独立的手段。**
#    在筛选后的股票池中，用两种交易规则重复同样的比较，
#    就能看出是哪种手段在起作用。如果同时改变两者，
#    仅凭一个结果就无法把效果归于其中任何一项。
#
# 5. **集成的作用在于提高稳定性，而非增强预测能力。** 将同一模型家族的预测取平均，
#    就无需押注哪个成员能在新样本上保持表现。集成的目的并非超越成员模型的表现区间，
#    这样理解恰好颠倒了它的用意。
#
# 6. **在大型参数网格中名列前茅，部分靠运气。** 本笔记本不作配置选择。
#    后续按明确的规则选择一次配置，
#    选定后只在留出集上评估一次。
#
# **下一步：** 资产配置笔记本（第 17 章）将为成本可行策略确定组合中各头寸的规模，
# 成本分析笔记本（第 18 章）则直接量化完整股票池
# 与筛选后股票池之间的差异。
