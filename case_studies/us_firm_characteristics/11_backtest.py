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
# <a id="us-firm-characteristics-backtest-and-equal-weight-baseline"></a>
#
# # 美国公司特征：回测与等权基线
#
# **第 16 章：策略模拟**
#
# 美国公司特征案例是横截面预测的学术基准：一个覆盖众多美股的月度面板，以异象特征描述股票。之前各模型笔记本均已将验证期预测写入运行日志。本笔记本把每组预测转为等权多空策略，每种入场方案一个，并登记各自取得的收益。此处不读取封存的留出期。
#
# **入场方案**规定如何从排名得到头寸：等权做多前 *k* 只、做空后 *k* 只股票。对同组预测扫描多个 *k*，可以区分两件事：模型排名有多准，按此排名构建的组合又须集中到什么程度才能获得收益。
#
# 分三步：
#
# 1. **流程自检**：让随机排名经过相同代码路径，核实它没有带来收益，以便排除引擎本身产生虚假的正收益。
# 2. **参数扫描**：对每组预测运行每一种入场方案。
# 3. **基线结果全貌**：读回扫描登记的结果。
#
# 第 1–2 节写入登记库。第 3 节只通过 `BacktestExplorer` 查询，可以单独重跑，无需再次扫描。
#
# **书中对应内容：** 第 16 章，第 16.4–16.8 节。
#
# **前置条件：** 完成本案例第 11–15 章的模型训练。

# %%
# 中文说明
# 美国公司特征的第 16 章回测与等权基线。
"""Ch16 backtest and equal-weight baseline for US Firm Characteristics."""

import time
from collections import Counter
from itertools import cycle

import polars as pl

from utils.style import COLORS, add_message_title, apply_ml4t_style, show_with_alt

apply_ml4t_style()

from case_studies.research import open_study, reuse_disclosure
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
from case_studies.utils.registry import (
    backtest_hash_from_parts,
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
)
from case_studies.utils.sweep_config import get_entry_schemes_for, get_top_n_predictions
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
LABEL = ""
SPLIT = "validation"
TOP_K = 20
# 此参数只缩减价格面板。向量化回测从预测数据框按权重 × y_true 计算收益，因此股票池和损益均来自预测。价格面板只提供再平衡日历，无论纳入哪些股票，都是相同的 110 个月末。本笔记本实测，使用 300 只股票和全部 3,708 只股票时，8 组预测的全部 32 次回测得到的夏普比率、CAGR 和回撤逐位相同，耗时分别为 21 秒和 19 秒。所有案例共用这个参数，所以予以保留；在这里实际能缩减运行规模的参数是 TOP_N_PREDICTIONS。
MAX_SYMBOLS = 0
FORCE_REBACKTEST = False  # 设为 True 时，即使已存在完整的 backtest_hash，也重新回测。
TOP_N_PREDICTIONS = None
# 无优势信号的夏普比率偏离零多远，才应将流程自检解读为引擎出错，而非抽样噪声。所有案例统一使用 1.5。
PLUMBING_SHARPE_TOLERANCE = 1.5
# 即使下文不直接读取，这两个名称也要保留绑定。测试框架正是据此强制预览并提供工作区；`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 明确寻找这一对。缺失它们时正式分支会就地重新生成结果，依赖 CI 检出目录没有的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在解析路径或读取登记库之前打开案例。预览层级会因此激活工作区，并在整个进程内改写 `ML4T_OUTPUT_DIR`，后续 `get_case_study_dir` 调用均据此解析。如果先构造 `CASE_DIR`、预测索引或 `BacktestExplorer`，它们将指向发布版登记库，而扫描写入预览版，导致读写落到不同位置。

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-setup--plumbing-test"></a>
#
# ## 1. 设置与流程自检
#
# 回测引擎可能凭空制造策略没有赚到的收益，例如按无法成交的价格撮合、按已含未来结果的列排序，或对从未持有的头寸计算复利。这些错误不会抛出异常，而会呈现为漂亮的夏普比率。
#
# 将不携带信息的信号送过相同的代码路径，可以检出这些问题。保持实际验证期价格不变，用有固定随机种子的随机排名替代模型分数，再执行模型预测也会采用的向量化回测。随机排名没有优势，若能系统性获利，就应检查引擎。
#
# 数值不会精确等于零。即使没有优势，有限月份样本中的夏普比率也会围绕零波动，因此检查设有容差，并与结果一起打印。

# %%
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "signal")

if not LABEL:
    LABEL = bt_config.primary_label

# 显示文字：=== 回测协议要项 === 案例：`{CASE_STUDY_ID}` 标签：`{LABEL}` 日历：`{bt_config.calendar}` 频率：`{bt_config.cadence}` 佣金：`{bt_config.commission_bps:.1f}` 个基点 滑点：`{bt_config.slippage_bps:.1f}` 个基点 总成本：每条腿 `{bt_config.commission_bps + bt_config.slippage_bps:.1f}` 个基点 多头/空头：`{bt_config.long_short}`
print(f"""=== Protocol Term Sheet ===
  Case study:    {CASE_STUDY_ID}
  Label:         {LABEL}
  Calendar:      {bt_config.calendar}
  Cadence:       {bt_config.cadence}
  Commission:    {bt_config.commission_bps:.1f} bps
  Slippage:      {bt_config.slippage_bps:.1f} bps
  Total cost:    {bt_config.commission_bps + bt_config.slippage_bps:.1f} bps/leg
  Long/short:    {bt_config.long_short}
""")

# %%
prices = load_backtest_prices_for(CASE_STUDY_ID, LABEL, split="validation", max_symbols=MAX_SYMBOLS)

# `MAX_SYMBOLS` 缩小价格面板，但过去若运行规格没有声明这种缩减，`backtest_hash` 就无法识别它：缩小版和完整版在相同预测下得到相同哈希，后跑的一项会读到前者的结果，缩减起不到作用。因此在计算任何哈希前就声明缩减，使预览运行拥有自己的标识。`run_backtest` 会核对面板与声明，再据此缩小预测范围，使排名的横截面和上文 `n_assets` 所描述的集合一致。完整运行不作声明，与以往逐字节相同。缩小版属于预览，正式层拒绝它，既避免缩小范围的结果进入书中数据所在的登记库，也避免两种范围在同一登记库中竞争：`resolve_best_predictions` 对一组预测的全部回测取 MAX(sharpe)，少数股票上的高夏普比率有可能挤掉覆盖整个面板的配置。`us_equities_panel` 16 至 19 已经这样拒绝该参数；`canonically_refused_parameters` 从源代码读取这项约束，因此正式测试夹具会省略这个参数，以免一传入就让笔记本首个单元格报错。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        ". A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )
TRADED_UNIVERSE = traded_universe_declaration(prices) if MAX_SYMBOLS else None

n_assets = prices["symbol"].n_unique()
# 显示文字：价格：`{len(prices):,}` 行，`{n_assets}` 个资产
print(f"Prices: {len(prices):,} rows, {n_assets} assets")

pred_index = load_prediction_index(
    CASE_STUDY_ID,
    label=LABEL,
    split=SPLIT,
)
if pred_index.is_empty():
    msg = f"No predictions found for {CASE_STUDY_ID}/{LABEL}/{SPLIT}"
    raise RuntimeError(msg)

plumbing_predictions = normalize_prediction_columns(
    read_predictions(CASE_STUDY_ID, pred_index["prediction_hash"][0])
)

# %%
strategy_spec = build_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    prices=prices,
    traded_universe=TRADED_UNIVERSE,
    prediction_hash="plumbing_test",
    initial_cash=bt_config.initial_cash,
    chapter="ch16",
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
        predictions=plumbing_predictions,
        label=LABEL,
        top_k=TOP_K,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )

    status = "PASS" if abs(random_sharpe) < PLUMBING_SHARPE_TOLERANCE else "FAIL"
    # 显示文字：随机信号夏普比率：`{random_sharpe:.3f}`  [`{status}`]
    print(f"Random signal Sharpe: {random_sharpe:.3f}  [{status}]")
    # 显示文字：容差：|夏普比率| < `{PLUMBING_SHARPE_TOLERANCE}`
    print(f"Tolerance: |Sharpe| < {PLUMBING_SHARPE_TOLERANCE}")

    if status == "FAIL":
        # 显示文字：警告：随机信号产生了不可忽略的夏普比率，请排查流程
        print("WARNING: Random signal produces non-trivial Sharpe - investigate pipeline")
except ValueError as e:
    if "zero variance" in str(e).lower():
        # 显示文字：跳过流程自检：`{e}`（资产过少，测试缺乏意义）
        print(f"Plumbing test skipped: {e} (too few assets for meaningful test)")
        random_sharpe = 0.0
    else:
        raise

# %% [markdown]
# <a id="2-parametric-sweep"></a>
#
# ## 2. 参数扫描
#
# 用单次回测使用的**同一 `run_backtest()` 函数**遍历所有预测与入场方案的组合。扫描只负责编排这些调用。
#
# 先按模型族打印预测索引，使读者在扫描前知道候选范围。因果 DML 在另一张登记表估计处理效应，不产生交易预测，因而不会出现。这里只评估主标签，其他标签对应独立运行。

# %%
if TOP_N_PREDICTIONS > 0:
    pred_index = pred_index.head(TOP_N_PREDICTIONS)

n_predictions = len(pred_index)
# 显示文字：待扫描的预测：`{n_predictions}`
print(f"Predictions to sweep: {n_predictions}")
print(pred_index.group_by("family").len().sort("family"))
ic_min, ic_max = pred_index["ic_mean"].min(), pred_index["ic_mean"].max()
if ic_min is not None:
    # 显示文字：IC 范围：`{ic_min:.4f}` 至 `{ic_max:.4f}`
    print(f"  IC range: {ic_min:.4f} to {ic_max:.4f}")
else:
    # 显示文字：IC 范围：尚未计算
    print("  IC range: not yet computed")

# %%
entry_schemes = get_entry_schemes_for(
    CASE_STUDY_ID, LABEL, n_assets, long_short=bt_config.long_short
)
n_schemes = len(entry_schemes)

# 显示文字：入场方案（`{n_schemes}`）：
print(f"\nEntry schemes ({n_schemes}):")
for es in entry_schemes:
    print(f"  {es['name']}: {es['method']} (top_k={es.get('top_k', '-')})")

total_backtests = n_predictions * n_schemes
# 显示文字：完整网格：`{n_predictions}` 组预测 × `{n_schemes}` 种方案 = `{total_backtests}` 次回测
print(
    f"\nTotal grid: {n_predictions} predictions x {n_schemes} schemes = {total_backtests} backtests"
)

# 网格没有方案意味着配置有误，却可能静默发生：`get_entry_schemes_for` 丢弃横截面无法实现的每个已声明 k，返回空列表，导致下面的扫描在零秒内完成并报告零次失败，后面各节读取的登记库却没有本次写入的数据。因此应在手头仍有解释原因所需数值时立即拒绝，而非等数个单元格后首次空读时报错。
if n_schemes == 0:
    raise RuntimeError(
        f"No entry scheme in backtest.sweep.top_k_grid[{LABEL!r}] is feasible on "
        f"{n_assets} assets. A scheme needs k < n_assets, because k == n_assets is the "
        f"whole universe and that is the equal-weight benchmark rather than a "
        f"prediction-based portfolio; long-short additionally needs 2k <= n_assets so the "
        f"two legs stay disjoint. Widen the universe (MAX_SYMBOLS) or declare a smaller k."
    )

# %%
results = []
failures: Counter[str] = Counter()
t0 = time.time()
failed = 0
skipped = 0
completed_attempts = 0
existing_hashes = load_existing_backtest_hashes(CASE_STUDY_ID, stage="signal")
# 显示文字：登记库已有等权基线哈希数：`{len(existing_hashes):,}`
print(f"Existing equal-weight baseline hashes in registry: {len(existing_hashes):,}")

for pred_row in pred_index.iter_rows(named=True):
    pred_hash = pred_row["prediction_hash"]
    source = pred_row["source"]
    ic_mean = pred_row["ic_mean"]

    pending_schemes = []

    for scheme in entry_schemes:
        signal = {
            "method": scheme["method"],
            "top_k": scheme.get("top_k", 20),
            "long_short": bt_config.long_short,
        }
        signal.update({k: v for k, v in scheme.items() if k not in ("name", "method")})
        spec = build_backtest_spec(
            CASE_STUDY_ID,
            bt_config,
            prices=prices,
            traded_universe=TRADED_UNIVERSE,
            prediction_hash=pred_hash,
            initial_cash=bt_config.initial_cash,
            chapter="ch16",
            # 标签声明的步长属于回测标识，仅通过 `label=` 进入规格。若省略，下面计算的哈希就与任何已登记运行都不相符，所有基线行都会被视为缺失，触发全量重算。
            label=LABEL,
            signal=signal,
        )
        backtest_hash = backtest_hash_from_parts(pred_hash, serializable_backtest_spec(spec))
        if backtest_hash in existing_hashes:
            skipped += 1
            completed_attempts += 1
            if completed_attempts % 20 == 0 or completed_attempts == total_backtests:
                elapsed = time.time() - t0
                rate = completed_attempts / elapsed if elapsed > 0 else 0
                # 显示文字：[`{completed_attempts}`/`{total_backtests}`] `{elapsed:.0f}` 秒（每秒 `{rate:.1f}` 次回测）| 失败：`{failed}`
                print(
                    f"  [{completed_attempts}/{total_backtests}] {elapsed:.0f}s "
                    f"({rate:.1f} bt/s) | failed: {failed}"
                )
            continue
        pending_schemes.append((scheme, spec))

    if not pending_schemes:
        continue

    predictions = normalize_prediction_columns(read_predictions(CASE_STUDY_ID, pred_hash))

    for scheme, spec in pending_schemes:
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

            results.append(
                {
                    "prediction_hash": pred_hash,
                    "source": source,
                    "ic_mean": ic_mean,
                    "family": pred_row["family"],
                    "config_name": pred_row["config_name"],
                    "signal_method": scheme["name"],
                    "backtest_hash": result.backtest_hash,
                    "sharpe": result.metrics["sharpe"],
                    "total_return": result.metrics["total_return"],
                    "max_drawdown": result.metrics["max_drawdown"],
                    "cagr": result.metrics.get("cagr", 0.0),
                    "volatility": result.metrics.get("volatility", 0.0),
                    "num_trades": result.metrics.get("num_trades", 0),
                    "error": None,
                }
            )
            if result.backtest_hash:
                existing_hashes.add(result.backtest_hash)
        except Exception as error:
            # 回测抛异常时，要记录每个原因并计数。否则即便全部失败，扫描仍会打印完成信息和失败总数，而第 3 节读取的登记库没有写入任何内容，读者也无法知道原因。
            failed += 1
            failures[f"{type(error).__name__}: {error}"] += 1
            results.append(
                {
                    "prediction_hash": pred_hash,
                    "source": source,
                    "ic_mean": ic_mean,
                    "family": pred_row["family"],
                    "config_name": pred_row["config_name"],
                    "signal_method": scheme["name"],
                    "backtest_hash": None,
                    "sharpe": None,
                    "total_return": None,
                    "max_drawdown": None,
                    "cagr": None,
                    "volatility": None,
                    "num_trades": None,
                    "error": f"{type(error).__name__}: {error}",
                }
            )

        completed_attempts += 1
        if completed_attempts % 20 == 0 or completed_attempts == total_backtests:
            elapsed = time.time() - t0
            rate = completed_attempts / elapsed if elapsed > 0 else 0
            print(
                f"  [{completed_attempts}/{total_backtests}] {elapsed:.0f}s "
                f"({rate:.1f} bt/s) | failed: {failed}"
            )

elapsed = time.time() - t0
# 显示文字：扫描完成，耗时 `{elapsed:.0f}` 秒：`{reuse_disclosure(len(results), skipped, failed)}`
print(f"\nSweep complete in {elapsed:.0f}s: {reuse_disclosure(len(results), skipped, failed)}")
for reason, count in failures.most_common():
    print(f"  {count:>5} x {reason[:150]}")

# %% [markdown]
# <a id="3-equal-weight-baseline-evaluation"></a>
#
# ## 3. 等权基线评估
#
# 本节**只读**，通过 `BacktestExplorer` 查询登记库。无论是否刚刚运行过扫描，都可以随时重跑本节，分析已有结果。
#
# 扫描可以回答两个问题。第一，这些预测能否取得正的验证期夏普比率？第二，模型预测与实际结果之间的秩相关，同按该预测排序构建的投资组合的收益表现，究竟有多紧密的联系？
#
# 第二个问题值得关注，必须在各模型族*内部*分别考察。不同模型族在两个坐标轴上所处的水平不同。无论任何一个族内部的 IC 与夏普比率是否同向变动，单凭族间差异，合并数据就会呈现正相关。因此，下方散点图按模型族着色。整体点云与各颜色组可能给出相反的结论，只有按颜色区分各族，才能回答这里提出的问题。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)
print(repr(explorer))

# %% [markdown]
# <a id="the-upper-tail-of-the-surface"></a>
#
# ### 扫描结果的上尾
#
# 每个配置最多占两个名额。下表列出未破产运行中表现最好的十项，并给出每项所用的模型以及多空两侧各持有多少只股票。不能简单地取夏普比率最高的十项，因为一个配置的后续检查点与其最佳检查点极为相似。若不限制名额，它们就会一同上榜，占满表格。应当用这张表观察上尾的形态，不能据此选定策略。这些数值是数百次尝试中最高的几个，尝试次数越多，最大值的向上偏差就越大。下文的折减夏普比率是对此的初步校正，策略选择问题将在策略分析笔记本中正式处理。这些结果已经按每次再平衡的换手量扣除了 `setup.yaml` 声明的佣金和滑点。尚待考察的有投资组合构建、其他成本假设和风险叠加规则，接下来的三本笔记本将依次处理这三项。

# %% tags=["results"]
# 多空组合单期亏损可能超过本金。多头最多亏损 -100%，但空头损失没有上限，集中的空头被轧时损失可超过账户余额。引擎没有追加保证金机制，权益可直接跌穿零；往后在负余额上复利，盈亏符号颠倒，夏普比率失去意义。`max_drawdown` 达到 -100% 正是此情形：谷值到达或穿过零，相对峰值的回撤达到 -1。恰好位于边界也算破产，因为零权益以后赚不到收益；笔记本 12 的配置阶段使用相同约定。
all_runs = explorer.best(stage="signal", top_n=9999)
ruined = all_runs.filter(pl.col("max_drawdown") <= -1.0)
# 显示文字：权益归零或转负的运行：`{ruined.height}` 项，共 `{all_runs.height}` 项
print(f"runs whose equity reached zero or went negative: {ruined.height} of {all_runs.height}")
if ruined.height:
    # 显示文字：这些运行报告的夏普比率从 `{ruined['sharpe'].min():.2f}` 到 `{ruined['sharpe'].max():.2f}`，其中包含资本耗尽后仍参与收益计算的时期
    print(
        "their reported Sharpe ranges "
        f"{ruined['sharpe'].min():.2f} to {ruined['sharpe'].max():.2f}, computed on periods "
        "with no capital left to earn a return"
    )

# 限定同一模型配置最多占用的名额。每个配置按检查点发布预测集，各检查点互为近似副本，只按夏普比率排名就会一同出现。最强配置的多个检查点可能占满全表。设限前，`gbm/leaves_7_mse` 占据十席中的八席，两个配置包揽全部十席，其他模型族完全没有出现。
MAX_SLOTS_PER_CONFIG = 2

# 仅在未破产的运行中排名。破产路径仍可能有一个夏普比率，负余额甚至可能使它超过所有保住资本的策略。`all_runs` 已按夏普比率降序排列，对同一来源累计计数，保留每个配置最好的几项即可。下图也使用相同的偿付能力筛选，但图展示全部运行的分布，因此不套用名额上限。
top = (
    all_runs.filter(pl.col("max_drawdown") > -1.0)
    .with_columns(slot=pl.int_range(pl.len()).over("source"))
    .filter(pl.col("slot") < MAX_SLOTS_PER_CONFIG)
    .drop("slot")
    .head(10)
)

# `best` 报告的是 `signal.method`，而本扫描所有入场方案都使用同一字符串，无法凭此区别每侧五只与每侧五十只股票的组合。集中度就在同一规格的相邻键中，在此重新连接回来。
concentration = (
    explorer.specs("signal")
    .drop("stage")
    .with_columns(
        names_per_side=pl.col("spec_json")
        .str.json_path_match("$.strategy.signal.top_k")
        .cast(pl.Int64)
    )
    .drop("spec_json")
)

top = top.join(concentration, on="backtest_hash", how="left")
print(top.select("source", "names_per_side", "sharpe", "cagr", "max_drawdown"))
_families = top["family"].n_unique()
_other_best = all_runs.filter(
    (pl.col("max_drawdown") > -1.0) & (pl.col("family") != top["family"][0])
)["sharpe"].max()
# 显示文字：每个配置最多 `{MAX_SLOTS_PER_CONFIG}` 席：共 `{top['source'].n_unique()}` 个配置，`{_families}` `{('family' if _families == 1 else 'families')}`。
print(
    f"At most {MAX_SLOTS_PER_CONFIG} slots per configuration: "
    f"{top['source'].n_unique()} configurations, {_families} "
    f"{'family' if _families == 1 else 'families'}."
)
# 设限有助于区分两种情况。单个配置的检查点占满全表，是给近似副本排名的产物；单个模型族占满全表，却可能确实是比较结果。可在表旁打印领先族之外最好的未破产运行，并与表中最弱一项比较，实际核对。
# 显示文字：`{top['family'][0]}` 凭表现占满此表：其表内最低值为 `{top['sharpe'].min():.3f}`，其他族最好的未破产运行也只有 `{_other_best:.3f}`。
print(
    f"{top['family'][0]} fills the table on merit - its weakest entry here is "
    f"{top['sharpe'].min():.3f} and the best solvent run of any other family is "
    f"{_other_best:.3f}."
)

# %% [markdown]
# <a id="by-model-family"></a>
#
# ### 按模型族比较
#
# 按族汇总考察的是该族策略整体上是否值得交易。如果只有一个很高的夏普比率，中位数接近零，则像是一次幸运的抽样；若中位数显著高于零，则说明该族产生了信号。扫描规模会抬高最大值，却不会以同样方式抬高中位数。
#
# 每行标签相同，因此模型族间的差异来自模型及其检查点，而非拟合目标。
#
# 夏普比率列仅统计未破产运行；`insolvent` 统计该族权益归零的运行，`unknown` 统计缺少回撤记录的运行，后者不参与统计也不定性为失败。这三项必须一起读。纳入破产运行会让统计失去意义，但只丢弃而不计数，则会让多数运行破产的模型族靠少数幸存者排名。因此应结合旁列的计数理解中位数。

# %% tags=["results"]
families = explorer.compare_families(stage="signal", exclude_insolvent=True)
print(families)
# 显示文字：夏普比率仅针对未破产运行；`insolvent` 和 `unknown` 统计其余运行。在所有族的 `{all_runs.height:,}` 项已登记信号阶段运行中，有 `{ruined.height:,}` 项权益归零或转负。
print(
    f"Sharpe statistics are computed over solvent runs only; `insolvent` and `unknown` "
    f"count the rest. Across all families, {ruined.height:,} of {all_runs.height:,} "
    f"registered signal-stage runs reached zero or went past it."
)

# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 只绘制未破产运行。破产路径也有夏普比率和 IC，但把它们画出来就会把失去意义的数值混入读者用于得出结论的分布。
all_signal = explorer.best(stage="signal", top_n=9999).filter(pl.col("max_drawdown") > -1.0)
if not all_signal.is_empty():
    axes[0].hist(all_signal["sharpe"].to_numpy(), bins=30, color=COLORS["blue"], edgecolor="white")
    axes[0].axvline(0, color=COLORS["amber"], linestyle="--", linewidth=1)
    # 显示文字：验证期夏普比率
    axes[0].set_xlabel("Validation Sharpe ratio")
    axes[0].set_ylabel("Strategies")
    # 显示文字：几乎每项基线都取得了正的验证期夏普比率
    # 显示文字：已扣除声明的佣金与滑点，未叠加资产配置或风险控制
    add_message_title(
        axes[0],
        "Almost every baseline earned a positive validation Sharpe",
        subtitle="Net of the declared commission and slippage; no allocation or risk overlay",
    )

    # 从未计算过 IC 的预测在这条轴上没有坐标。用零填充会给它指定一个未经测量的值，使这些预测在 IC 为零处堆成一列，削弱已测预测所呈现的关系。应剔除这些预测，并报告剔除数量。
    scored = all_signal.filter(pl.col("ic_mean").is_not_null())
    unscored = all_signal.height - scored.height
    # 按族着色，因为此面板要问排名能力是否与组合收益同步，而模型族界定了要比较的组。用循环配色而非按固定位置索引，以免上游增加第五个族时它被悄悄漏画。
    palette = cycle([COLORS["amber"], COLORS["blue"], COLORS["copper"], COLORS["slate"]])
    for colour, (family,) in zip(palette, sorted(scored.select("family").unique().rows())):
        group = scored.filter(pl.col("family") == family)
        axes[1].scatter(
            group["ic_mean"].to_numpy(),
            group["sharpe"].to_numpy(),
            alpha=0.5,
            s=20,
            color=colour,
            label=family,
        )
    axes[1].axhline(0, color=COLORS["recede"], linestyle="--", linewidth=1)
    # 显示文字：预测 IC（跨验证月份的均值）
    axes[1].set_xlabel("Prediction IC (mean across validation months)")
    axes[1].set_ylabel("Validation Sharpe ratio")
    axes[1].legend(frameon=False, fontsize=8)
    # 显示文字：同一模型族内，IC 较高并不意味着夏普比率较高
    # 显示文字：每个点代表一组预测和一种入场方案，按模型族着色
    add_message_title(
        axes[1],
        "Higher IC does not mean higher Sharpe inside a family",
        subtitle="One point per prediction set and entry scheme, coloured by model family",
    )
    # 显示文字：已绘策略：`{scored.height:,}` | 因未计算 IC 剔除：`{unscored:,}` | 因破产排除：`{ruined.height:,}`
    print(
        f"Strategies plotted: {scored.height:,} | dropped for no computed IC: {unscored:,} "
        f"| excluded as insolvent: {ruined.height:,}"
    )

# 不调用 tight_layout()：仓库的 matplotlibrc 已全局设置 `figure.constrained_layout.use: True`。若再调用 tight_layout()，Matplotlib 会切换布局引擎，并在图下方的标准错误输出块中显示提示。
# 显示文字：两幅图均针对未破产的基线回测。左图为验证期夏普比率直方图，以虚线标出零值。右图每点代表一组预测与一种入场方案，以平均预测 IC 和验证期夏普比率为坐标，按模型族着色。
show_with_alt(
    fig,
    "Two panels over the solvent baseline backtests: on the left a histogram of validation Sharpe "
    "with a dashed line at zero, on the right one point per prediction set and entry scheme "
    "placing validation Sharpe against mean prediction IC, coloured by model family.",
)

# %% [markdown]
# <a id="deflated-sharpe-ratio"></a>
#
# ### 折减夏普比率
#
# **折减夏普比率**衡量在已知尝试过多少种策略之后，观测到的夏普比率究竟有多出人意料。在同一个验证期上尝试足够多的配置，即使全部没有真实优势，最高的夏普比率也会很大，不能单凭原始数值作为证据。
#
# $$DSR = \Phi\left[\frac{(\hat{SR} - SR^*) \sqrt{T-1}}{\sqrt{1 - \hat{\gamma}_3 \hat{SR} + \frac{\hat{\gamma}_4 - 1}{4} \hat{SR}^2}}\right]$$
#
# $\hat{SR}$ 是观测夏普比率，$T$ 为用于估计它的收益观测数。$SR^*$ 是折减所用的基准，即假设全无优势，*N 次独立尝试中最好的一次*预期会达到的夏普比率，它会随尝试数增加而提高。$\hat{\gamma}_3$ 和 $\hat{\gamma}_4$ 分别是收益的偏度与峰度；不对称或厚尾收益使夏普比率估计精度低于正态收益下的同一数值，故二者进入分母。$\Phi$ 为标准正态分布函数，因此结果可解读为概率。
#
# 此处只能计算单个策略一侧的部分。$SR^*$ 取决于整个流程的尝试数，而还有三本有关配置、成本和风险变体的笔记本尚未运行。此处报告原始夏普比率及单策略的不确定性；折减本身、有效尝试数和回测过拟合概率，待尝试数确定后在策略分析笔记本统一计算。

# %%
from case_studies.utils.backtest_loaders import print_stage_dsr_summary

print_stage_dsr_summary(explorer, top_n=20, head=10)

# %% [markdown]
# <a id="sharpe-progression-preview"></a>
#
# ### 夏普比率随阶段变化预览
#
# 登记库按阶段、按预测各记一行。若预测已历经资产配置、成本和风险叠加，就能看到各阶段如何改变其夏普比率。按当前流程顺序，预览只有等权基线，这是预期结果，如实说明后续阶段尚未执行。

# %%
if not top.is_empty():
    best_pred = top["prediction_hash"][0]
    prog = explorer.progression(best_pred)
    if not prog.is_empty():
        # 显示文字：夏普比率最高的预测（`{top['source'][0]}`）在各阶段的表现：
        print(f"\nSharpe progression for the highest-Sharpe prediction ({top['source'][0]}):")
        print(prog.select("stage", "sharpe", "cagr", "max_drawdown"))

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能确立什么，又有哪些问题仍待回答
#
# 这里唯一能独立成立的结论来自流程自检。一组不含预测信息的排序经过了与模型预测相同的回测代码路径，上文列出了它的夏普比率和检验所用的容差。通过这项检验，才有理由把后续回测得到的夏普比率归因于预测信号，而非回测引擎本身。
#
# 其余内容展示了各参数组合下的表现，尚不足以单独得出策略结论。每组预测都按每种持仓集中度做了回测，结果已登记，供后续笔记本读取。解读这些结果时要记住两点。第一，数百个配置都在同一验证期接受了检验。整批试验中的最高夏普比率是从多次尝试中取出的最大值，尝试次数越多，其向上偏差就越大。第二，这里的基线有特定含义。回测已扣除所声明的佣金和滑点，各头寸均为等权，只检验了一种成本假设，也未施加风险叠加规则。接下来的三本笔记本将依次放宽这三个条件。
#
# 要校正多次尝试带来的向上偏差，必须考虑整个筛选流程，因为只有最后一个阶段运行完毕，才能知道尝试总数。因此，在折减夏普比率的计算中，这里只报告单个策略的原始夏普比率及其不确定性，整批试验的统计量暂留为空。策略分析笔记本将在流程结束时统一计算这些统计量。
#
# **下一步：** 投资组合管理笔记本将考察，与等权持有入选股票相比，调整这些股票之间的资金分配会带来哪些变化。
