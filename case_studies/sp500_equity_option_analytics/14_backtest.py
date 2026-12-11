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
# <a id="sp-500-equityoptions-backtest-and-signal-evaluation"></a>
#
# # 标普 500 股票与期权：回测与信号评估
#
# **第 16 章——策略模拟**
#
# 本笔记本在各标签自己的决策日网格上，把验证期预测转换为只做多的股票组合，并评估等权前 $K$ 名基准。`decision.cadence_by_label` 将两个 10 日标签设为每两周决策一次，5 日标签仍为每周一次。下方的交易协议摘要会打印实际解析的频率。期权衍生特征仅作预测输入，策略实际买卖的是股票。
#
# **学习目标**
#
# - 用随机信号冒烟测试，验证收盘形成决策、下一次开盘成交的时序。
# - 为主要标签扫描等权前 5、前 10 及前 20 名组合。
# - 只对验证日期覆盖范围可比的预测集排序。
# - 在不打开留出期的前提下，解读自助法与选择调整后的不确定性。
#
# 第 1–2 节仅登记主要标签缺失的基准，第 3 节以只读方式评估登记库中已有的全部五种标签。
#
# **对应书中章节：** 第 16 章，第 16.4–16.8 节。
#
# **先修要求：** 第 11–15 章完成的验证预测，以及 `config/setup.yaml` 中的案例协议。

# %%
# 中文说明
# 第 16 章：基于标普 500 股票和期权特征的回测与信号评估。
"""Ch16 backtest and signal evaluation for S&P 500 equity and option features."""

import time

import matplotlib.pyplot as plt
import polars as pl

from case_studies.research import (
    OfficialPopulation,
    Study,
    attest_sweep,
    open_study,
    open_sweep_attempt,
    population_supersedes,
    predictions_identity,
    published_population_names_at,
    reuse_disclosure,
    sweep_plan_name,
)
from case_studies.utils.backtest_explorer import BacktestExplorer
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
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.notebook_render import selection_adjusted_leader_table
from case_studies.utils.registry import (
    backtest_dir,
    backtest_hash_from_parts,
    load_existing_backtest_hashes,
    load_prediction_index,
    read_predictions,
    resolve_best_predictions,
)
from case_studies.utils.sweep_config import (
    get_entry_schemes_for,
    get_top_k_values_for,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
SPLIT = "validation"
# 零表示使用 setup.yaml 的 backtest.sweep.top_k_grid 中最小的 top_k。
TOP_K = 0
MAX_SYMBOLS = 0
FORCE_REBACKTEST = False  # 设为 True 时，即使已有完整的 backtest_hash，也重新运行回测
TOP_N_PREDICTIONS = None
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="1-setup--plumbing-test"></a>
#
# ## 1. 配置与交易流程冒烟测试
#
# 按协议，在周五收盘时形成信号，提交的订单安排在下一次可以交易的开盘时执行，通常是周一开盘。这样的事件顺序能防止使用周五收盘特征的信号在同一根价格柱成交。使用固定随机种子的随机信号进行冒烟测试，可以发现引擎明显的偏差，但不能证明每个研究选择都不存在偏差。

# %% [markdown]
# <a id="what-is-asked-for-and-what-it-resolves-to"></a>
#
# ### 请求了哪些参数，实际解析出什么
#
# 以上参数是请求，回测的实际用值在此解析，并采用不同名称。两者分开使运行时可打印原请求与解析值，后者也不会悄悄覆盖前者。优先顺序始终一致：显式传入的参数优先，否则使用案例自身声明。

# %%
# 若指定了工作区，本次运行就在其中读取并登记；`open_study` 会激活该根目录。激活会为进程余下部分改写 `ML4T_OUTPUT_DIR`，因此必须在第一次 `get_case_study_dir` 前完成，不能推迟至下方读取登记表时。到那时 `CASE_DIR` 就应已经指向工作区。
#
# 两个执行层级均读取 `WORKSPACE`。若仅在预览分支读取，即使标准运行提供了工作区，也会转到 `Study.regenerate`，把回测写入发布库，而调用者却从所指定的工作区读取。过程中没有异常或警告，退出状态却表示运行遭拒。带工作区的标准运行应以完整规格执行同一套扫描，只改变写入的根目录，这正是私有登记库演练所需的行为。预览依然必须提供工作区，否则没有独立位置可供写入。
_workspace_study = None
if EXECUTION_TIER == "preview" and not WORKSPACE:
    raise ValueError("preview execution requires WORKSPACE")
if WORKSPACE or EXECUTION_TIER == "preview":
    _workspace_study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=WORKSPACE or None,
        entry_point="14_backtest",
    )
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)
TOP_N = (
    TOP_N_PREDICTIONS
    if TOP_N_PREDICTIONS is not None
    else get_top_n_predictions(CASE_STUDY_ID, "signal")
)
BACKTEST_LABEL = LABEL or bt_config.primary_label

# 显示文字：交易协议摘要
#   案例：        `{CASE_STUDY_ID}`
#   标签：        `{BACKTEST_LABEL}`
#   日历：        `{bt_config.calendar}`
#   决策频率：    `{bt_config.cadence_for(BACKTEST_LABEL)}`
#   佣金：        `{bt_config.commission_bps:.1f}` 个基点
#   滑点：        `{bt_config.slippage_bps:.1f}` 个基点
#   总成本：      每边 `{bt_config.commission_bps + bt_config.slippage_bps:.1f}` 个基点
#   多空设置：    `{bt_config.long_short}`
print(f"""Protocol term sheet
  Case study:    {CASE_STUDY_ID}
  Label:         {BACKTEST_LABEL}
  Calendar:      {bt_config.calendar}
  Cadence:       {bt_config.cadence_for(BACKTEST_LABEL)}
  Commission:    {bt_config.commission_bps:.1f} bps
  Slippage:      {bt_config.slippage_bps:.1f} bps
  Total cost:    {bt_config.commission_bps + bt_config.slippage_bps:.1f} bps/leg
  Long/short:    {bt_config.long_short}
""")

# %%
prices = load_backtest_prices_for(
    CASE_STUDY_ID, BACKTEST_LABEL, split="validation", max_symbols=MAX_SYMBOLS
)
n_assets = prices["symbol"].n_unique()

# `MAX_SYMBOLS` 会缩减价格面板；以前若不在运行规格中声明，这种缩减就不会反映在 `backtest_hash`。对同一预测做缩减运行与全量运行会得到相同哈希，后者因而复用前者的结果，缩减并未得到独立检验。在计算任何哈希前于此声明，就能让缩减运行拥有自己的身份。`run_backtest` 核对面板与声明，并将预测限制在对应股票中，保证扫描排序的横截面就是声明的集合，上方的 `n_assets` 也描述同一集合。全量运行不添加声明，和此前逐字节一致。
# 缩减只允许在预览层级。标准层级会拒绝，以免窄股票池的结果进入书中指标使用的登记库，更不能让大小股票池的结果在同一登记库一同排名。`resolve_best_predictions` 在一个预测的全部回测中取 MAX(sharpe)，若混放，凭少数股票取得的夏普比率可能超过整个面板上的候选而晋级。`us_equities_panel` 的第 16 至 19 本已以同样方法拒绝这个参数。`canonically_refused_parameters` 从源代码读取拒绝规则，标准测试夹具因而会丢弃该参数，不把首个单元必定报错的值传给笔记本。
if EXECUTION_TIER == "canonical" and MAX_SYMBOLS:
    raise ValueError(
        "MAX_SYMBOLS narrows the universe this run trades, which makes it a different "
        "portfolio from the declared one and gives it its own backtest identity "
        ". A canonical run trades the declared universe: set "
        "MAX_SYMBOLS=0, or run under EXECUTION_TIER='preview' with a WORKSPACE."
    )
TRADED_UNIVERSE = traded_universe_declaration(prices) if MAX_SYMBOLS else None

# 始终调用，因为这个调用本身就是可行性检查：如果声明的 k 没有一个能容纳于 `n_assets`，就会抛错。以前它放在 `if TOP_K:` 的 `else` 分支，因此 papermill 注入 TOP_K 时，除了绕过原本用来提供的默认值，也跳过了检查。当 MAX_SYMBOLS 为 3、TOP_K 为 1 时，笔记本曾因此运行一个 `6 predictions x 0 schemes` 的空扫描，没有登记任何新记录，却对夹具原来就有的行给出了分析。
_feasible_top_k = get_top_k_values_for(CASE_STUDY_ID, BACKTEST_LABEL, n_assets)
PLUMBING_TOP_K = TOP_K if TOP_K else _feasible_top_k[0]
# 显示文字：可用价格：`{len(prices):,}` 行，共 `{n_assets}` 个历史证券代码；冒烟测试取前 K=`{PLUMBING_TOP_K}` 个
print(
    f"Price support: {len(prices):,} rows across {n_assets} historical symbols; "
    f"plumbing-test top-K={PLUMBING_TOP_K}"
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
    signal={
        "method": "score_weighted_top_k",
        "top_k": PLUMBING_TOP_K,
        "long_short": bt_config.long_short,
    },
    label=BACKTEST_LABEL,
)

try:
    random_sharpe = run_plumbing_test(
        CASE_STUDY_ID,
        prices,
        strategy_spec,
        top_k=PLUMBING_TOP_K,
        seed=SEED,
        initial_cash=bt_config.initial_cash,
        calendar=bt_config.calendar,
    )

    status = "PASS" if abs(random_sharpe) < 1.5 else "FAIL"
    # 显示文字：随机信号的夏普比率：`{random_sharpe:.3f}` [`{status}`]
    print(f"Random signal Sharpe: {random_sharpe:.3f}  [{status}]")

    if abs(random_sharpe) >= 1.5:
        # 显示文字：警告：随机信号产生不可忽略的夏普比率，请检查整个流程
        print("WARNING: random signal produces non-trivial Sharpe; inspect the pipeline")
except ValueError as e:
    if "zero variance" in str(e).lower():
        # 显示文字：跳过交易流程测试：`{e}`（资产数过少，测试没有足够意义）
        print(f"Plumbing test skipped: {e} (too few assets for meaningful test)")
        random_sharpe = 0.0
    else:
        raise

# %% [markdown]
# <a id="2-parametric-sweep"></a>
#
# ## 2. 参数扫描
#
# 对主要标签的所有“预测 × 集中度”组合，使用与单策略相同的 `run_backtest()` 函数运行回测。扫描把每个非退化预测的结果都存入库；下文排名前才施加较严格的最大覆盖资格要求。
#
# 前 $K$ 名网格保持等权不变，只改变集中度。每周选前 5、前 10 和前 20 名，可以检验随着入选尾部扩大，排序信号是否依然有效。

# %% [markdown]
# **候选总体不可变，登记库保留每一代。如果直接从库里建候选集，就会把退役成员和现行成员一并计数。** 用修正后的估计器重拟合会发布替代旧版的新快照，新旧仍可读取，读取路径却没有自动过滤已被取代的记录；`case_studies/utils/registry/queries.py` 中甚至没有出现 `supersed`。没有筛选时，同一配置的两代会以分数近乎相同的不同候选参加排名，公布的领先者看似很多，实则不同策略较少。
#
# `prediction_members_in_force` 负责过滤，共两步，缺一不可。先把各名称当前发布的成员取并集：`OfficialPopulation.one` 解析出该名称沿革中尚未被取代的唯一代次，若沿革分叉则拒绝，不猜测。再减去这些名称已退役的成员。之所以还要做减法，是因为缩减运行或预览运行会冻结当日目录的一个快照，并永久以自己的名称维持生效；只做并集，就会借仍列出旧成员的冻结名称，把退役代次带回来。
#
# 完全未发布候选总体的登记库（如测试夹具或读者的干净克隆）与已发布但成员为空并不相同。在前者上跳过过滤，并明确说明；下方扫描的可纳入范围转由目录资格决定。

# %%
# `Study.at` 只需一个根目录，无须激活，适合只读访问。这些笔记本读候选总体，回测则经各自路径写入登记库。其他入口最终都会调用 `activate()`，改写整个进程的 `ML4T_OUTPUT_DIR`。在标准层级且未指定工作区时，`open_study` 会转到 `Study.regenerate`；除非 `features`、`labels` 和 `run_log` 都是符号链接，否则会拒绝执行。维护者的工作树符合，干净克隆和 CI 则不符合。指定工作区时会转到 `Study.open`，所以上方只要设置了 `WORKSPACE` 就打开工作区，不局限于预览。`CASE_DIR` 已是本笔记本解析出的正确目录（包括工作区），直接使用它能读到与后文一致的登记库。
_study = (
    _workspace_study
    if _workspace_study is not None
    else Study.at(CASE_DIR, case_study=CASE_STUDY_ID, entry_point="14_backtest")
)
_members, _population_notes = prediction_members_in_force(_study, CASE_DIR)
for _note in _population_notes:
    print(_note)
CURRENT_MEMBERS = _members
# 为下方的拒绝提示保留这些名称，以便能点明读取范围由什么界定。`_population_notes` 报告覆盖缺口，但不说明哪些候选总体生效。当基准查询为空时，只有名称才能解释到底查的是哪些集合。
CURRENT_POPULATIONS = sorted(published_population_names_at(_study.root))
if CURRENT_MEMBERS is not None:
    # 显示文字：当前生效的候选总体中共有 `{len(CURRENT_MEMBERS):,}` 个预测集
    print(f"{len(CURRENT_MEMBERS):,} prediction sets in the populations in force")

# %%
pred_index = load_prediction_index(
    CASE_STUDY_ID,
    label=BACKTEST_LABEL,
    split=SPLIT,
    # 若不指定，索引会自行解析案例目录，落到标准目录，即便本笔记本其余部分均在读取预览工作区；该查询没有参与 `open_study` 执行的激活。于是预览会报告“未找到预测”，即使其自身登记库实际存有预测：2026-09-06 就有 247 个。
    case_dir=CASE_DIR,
)
if CURRENT_MEMBERS is not None:
    pred_index = pred_index.filter(pl.col("prediction_hash").is_in(CURRENT_MEMBERS))

if pred_index.is_empty():
    msg = f"No predictions found for {CASE_STUDY_ID}/{BACKTEST_LABEL}/{SPLIT}"
    raise RuntimeError(msg)

if TOP_N > 0:
    pred_index = pred_index.head(TOP_N)

n_predictions = len(pred_index)
# 显示文字：待扫描预测数：`{n_predictions}`
print(f"Predictions to sweep: {n_predictions}")
ic_min, ic_max = pred_index["ic_mean"].min(), pred_index["ic_mean"].max()
if ic_min is not None:
    # 显示文字：跨折汇总的 IC 范围：`{ic_min:.4f}` 至 `{ic_max:.4f}`
    print(f"  Fold-aggregate IC range: {ic_min:.4f} to {ic_max:.4f}")
else:
    # 显示文字：IC 范围：尚未计算
    print("  IC range: not yet computed")

# %%
entry_schemes = get_entry_schemes_for(
    CASE_STUDY_ID, BACKTEST_LABEL, n_assets, long_short=bt_config.long_short
)
n_schemes = len(entry_schemes)

# 显示文字：入场方案（`{n_schemes}` 种）：
print(f"\nEntry schemes ({n_schemes}):")
for es in entry_schemes:
    print(f"  {es['name']}: {es['method']} (top_k={es.get('top_k', '-')})")

total_backtests = n_predictions * n_schemes
# 显示文字：完整网格：`{n_predictions}` 组预测 × `{n_schemes}` 种方案 = `{total_backtests}` 项回测
print(
    f"\nTotal grid: {n_predictions} predictions × {n_schemes} schemes = {total_backtests} backtests"
)

# %% [markdown]
# 对于每个预测集，用基于内容的哈希识别已在库中的集中度变体。仅缺失的规格需要执行。


# %%
def _artifact_matches_prediction_window(backtest_hash, predictions):
    artifact = backtest_dir(CASE_STUDY_ID, backtest_hash) / "daily_returns.parquet"
    if not artifact.exists():
        return False
    expected = predictions.select(pl.col("timestamp").cast(pl.Date).unique().sort())
    observed = pl.read_parquet(artifact).select(pl.col("timestamp").cast(pl.Date).unique().sort())
    return observed.equals(expected)


def _planned_backtests(pred_row):
    # 中文说明
    # 在运行之前，列出本轮扫描打算针对一组预测执行的每项回测。
    #
    # 身份只由预测哈希与规格决定，因此不读取任何预测 Parquet 文件，也能为整个网格确定身份。这才使得计划可以在执行前发布。
    """Every backtest this sweep intends for one prediction set, identified before it runs.

    The identity is a function of the prediction hash and the specification, so the whole grid
    is nameable without reading a single prediction parquet. That is what lets the plan be
    published before execution rather than after it.
    """
    planned = []
    pred_hash = pred_row["prediction_hash"]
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
            signal=signal,
            label=BACKTEST_LABEL,
        )
        backtest_hash = backtest_hash_from_parts(pred_hash, serializable_backtest_spec(spec))
        planned.append(
            {
                "prediction_hash": pred_hash,
                "source": pred_row["source"],
                "scheme": scheme,
                "spec": spec,
                "backtest_hash": backtest_hash,
            }
        )
    return planned


# %% [markdown]
# 将单项执行封装在共用辅助函数中，让扫描单元专注于编排。成功返回内容哈希，失败返回错误信息。


# %%
def _execute_one(pred_hash, spec, predictions, force_rebacktest):
    try:
        result = run_backtest(
            CASE_STUDY_ID,
            pred_hash,
            spec,
            prices=prices,
            predictions=predictions,
            label=BACKTEST_LABEL,
            register=True,
            force_rebacktest=FORCE_REBACKTEST or force_rebacktest,
            initial_cash=bt_config.initial_cash,
            calendar=bt_config.calendar,
        )
    except Exception as exc:
        return None, str(exc)
    return result.backtest_hash, None


# %% [markdown]
# 进度同时计入已缓存与新执行的组合。因此登记库完整时，可以很快完成，无须逐份读取预测 Parquet 文件。

# %% [markdown]
# 网格在执行*之前*发布为正式候选总体，完成后用 `require_complete` 检查。若事后才登记，就无法证明是否执行完整：中途停止的扫描不会登记新计划，此前较小而完整的计划仍然生效，下游冻结会把中断误认作完成。先发布，一旦中断，当前计划就会显出仍有成员未登记，`require_complete` 能报告这种状态。
#
# 名称包含网格原本针对的预测集，因此“是否已对现行预测运行基准”可直接查询，无须从成员推断。覆盖检查只保证每个已声明标签至少有一个可排名基准，能够发现某标签从未启动，却无法识别跑到一半就停下的网格。

# %%
planned_by_prediction = [
    (pred_row["prediction_hash"], _planned_backtests(pred_row))
    for pred_row in pred_index.iter_rows(named=True)
]
planned = [row for _, rows in planned_by_prediction for row in rows]
if len(planned) != total_backtests:
    raise RuntimeError(f"planned {len(planned)} backtests, expected {total_backtests}")

BASELINE_POPULATION = sweep_plan_name(
    CASE_STUDY_ID, BACKTEST_LABEL, "signal", predictions_identity(CURRENT_MEMBERS)
)
# 按候选总体名列出本次运行将停用的代次。若新增入场方案或增大 `TOP_N`，扩展网格就是在现行名称下改变总体，必须明确新代取代哪一代；拒绝信息会打印当前哈希。若库中从未有过该名称，则不填写；包括所有干净克隆以及每个标签首次运行。
SUPERSEDES_BASELINE_POPULATIONS: dict[str, str] = {}

_plan = None
try:
    _writable = (
        _workspace_study
        if _workspace_study is not None
        else open_study(CASE_STUDY_ID, entry_point="14_backtest")
    )
except PermissionError as exc:
    # 显示文字：此处未记录基准计划：`{exc}`
    print(f"Not recording the baseline plan here: {exc}")
else:
    # `storage_root` 是本次运行实际写入的登记库，并非总是 `root`。预览的 `root` 仍为案例目录，但会写入 `<workspace>/.preview/<case>`。标准运行无论是否指定工作区，均写入自身根目录。两种情况下，保护检查都将实际写入位置与上方扫描读取的目录比较；若读取一个登记库却把计划写入另一个，就拒绝操作。
    if _writable.storage_root(EXECUTION_TIER) != CASE_DIR:
        raise RuntimeError(
            f"14 ran its sweep against {CASE_DIR} but opened a study writing to {_writable.storage_root(EXECUTION_TIER)}. "
            "Recording the plan there would describe a registry this run did not write."
        )
    if EXECUTION_TIER != "canonical":
        # `OfficialPopulation.create` 会合理调用 `_refuse_preview_activation`：正式候选总体是关于案例公开成员的持久声明，而预览会随工作区丢弃。下方扫描仍执行并登记回测，跳过的只是覆盖这些回测的正式名称。`_plan` 保持 None，下方的执行证明逻辑已处理这种情况，因为研究完全不可写时也会产生同一状态。
        # 显示文字：`{EXECUTION_TIER}` 层级：扫描会执行并登记，但不会以 `{BASELINE_POPULATION}` 名称发布正式候选总体。
        print(
            f"{EXECUTION_TIER} tier: the sweep executes and registers, and publishes no "
            f"official population under {BASELINE_POPULATION}."
        )
    else:
        _plan = OfficialPopulation.create(
            _writable,
            name=BASELINE_POPULATION,
            member_kind="backtest",
            members=[row["backtest_hash"] for row in planned],
            supersedes=population_supersedes(
                _writable,
                name=BASELINE_POPULATION,
                declared=SUPERSEDES_BASELINE_POPULATIONS.get(BASELINE_POPULATION),
            ),
        )
        # 在任何成员开始执行前就建立尝试记录。若运行半途中止，就留下没有执行证明的尝试，冻结步骤随即暂缓。为何按尝试而非按计划记录，见 `sweep_attestation_name`。
        _attempt = open_sweep_attempt(_writable, _plan)
        # 显示文字：基准计划 `{BASELINE_POPULATION}`：`{_plan.hash}`，计划 `{len(planned)}` 项，尝试编号 `{_attempt}`
        print(
            f"Baseline plan {BASELINE_POPULATION}: {_plan.hash}, {len(planned)} planned, "
            f"attempt {_attempt}"
        )

# %%
t0 = time.time()
completed = failed = skipped = 0
failures: list[str] = []
existing_hashes = load_existing_backtest_hashes(CASE_STUDY_ID, stage="signal")
# 显示文字：登记库中已有的等权基准哈希：`{len(existing_hashes):,}`
print(f"Existing equal-weight baseline hashes in registry: {len(existing_hashes):,}")

for pred_hash, group in planned_by_prediction:
    predictions = normalize_prediction_columns(read_predictions(CASE_STUDY_ID, pred_hash))
    for row in group:
        backtest_hash = row["backtest_hash"]
        is_registered = backtest_hash in existing_hashes
        if is_registered and _artifact_matches_prediction_window(backtest_hash, predictions):
            skipped += 1
            continue
        _, error = _execute_one(pred_hash, row["spec"], predictions, is_registered)
        if error:
            failed += 1
            failures.append(f"{backtest_hash} ({row['source']} / {row['scheme']['name']}): {error}")
            print(f"  FAILED {row['source']} / {row['scheme']['name']}: {error}")
        else:
            completed += 1
            existing_hashes.add(backtest_hash)

        processed = completed + failed + skipped
        if processed % 20 == 0 or processed == total_backtests:
            elapsed = time.time() - t0
            rate = processed / elapsed if elapsed > 0 else 0
            # 显示文字：[`{processed}`/`{total_backtests}`] 每秒 `{rate:.1f}` 项回测｜失败 `{failed}` 项
            print(f"  [{processed}/{total_backtests}] {rate:.1f} bt/s | failed: {failed}")

elapsed = time.time() - t0
# 显示文字：扫描于 `{elapsed:.0f}` 秒内完成：`{reuse_disclosure(completed, skipped, failed)}`
print(f"\nSweep complete in {elapsed:.0f}s: {reuse_disclosure(completed, skipped, failed)}")

# 此处若失败，就停止笔记本，不能只计数并打印。下方 `require_complete` 检查不一定能发现问题：若已登记产物的预测窗口与当前窗口不一致，成员虽因而失败，在库内却仍是一项*已登记、内部完整*的回测。因此计划会通过完整性检查，尽管纳入的那行回测结果来自另一个预测窗口。若在这里放行，该结果就会进入冻结步骤，并被封存到不可变集合中。上方已经逐项打印失败及原因，此处保证只要有失败就不继续。
if failures:
    raise RuntimeError(
        f"{len(failures)} of the {total_backtests} planned baseline backtests failed and the "
        "plan is not accepted. The causes are printed above. A failure whose backtest is "
        "already registered does not show up as an incomplete plan - the registered row is "
        "complete on its own terms - so it has to stop the run here or it reaches the freeze "
        "as a current result. `immutable backtest artifact conflict` means an artifact "
        "directory exists for an identity the registry does not hold: check for a "
        "`backtest_runs` row, and where there is none the directory is debris from an "
        "interrupted sweep and belongs in a quarantine directory, not in the way of the "
        f"re-run. First five: {failures[:5]}"
    )

if _plan is not None:
    _plan.require_complete()
    # 执行到这一行本身就是要记录的事实：上方扫描遇到任何失败都会抛错，因此只有完整执行计划的运行才会生成证明。仅靠计划不能说明这一点；若成员因登记产物过时而失败，计划本身仍可能完整。冻结步骤位于后续的另一笔记本，看不到前面的异常，故需要独立记录。见 `sweep_attestation_name`。
    _attestation = attest_sweep(_writable, _plan, _attempt)
    # 显示文字：基准计划 `{BASELINE_POPULATION}` 已完成：`{len(planned)}` 项回测
    print(f"\nBaseline plan {BASELINE_POPULATION} complete: {len(planned)} backtests")
    # 显示文字：本轮扫描的执行证明为 `{_attestation.name}`
    print(f"Sweep attested as {_attestation.name}")

# %% [markdown]
# <a id="3-signal-evaluation"></a>
#
# ## 3. 信号评估
#
# 本节**只读**。它评估登记库中全部五种标签，上方默认扫描只覆盖 `fwd_ret_5d`。每个预测集必须达到其家族与标签内最大的验证日期覆盖才有资格。这样就不会让只在较少日期评分的检查点，凭不同评估样本夺冠。
#
# 本笔记本所有排名、区间和选择调整统计量均使用验证数据计算。留出期保留至策略确定后，供一次评估使用。

# %%
explorer = BacktestExplorer(CASE_STUDY_ID)
print(repr(explorer))

# %% [markdown]
# <a id="eligible-leaders"></a>
#
# ### 合格候选中的领先者
#
# 在同一家族和标签内，先要求覆盖最多的决策日期，可在排序前排除历史不完整的预测。当前第一名取决于这次运行，候选总体一经重拟合就可能改变，请从下表读取。本节更想回答的是家族之间是否真的拉开差距、相差多远，而非记住表首配置的名称。

# %%
all_baselines = explorer.best(
    stage="signal",
    top_n=9999,
    prediction_hashes=sorted(CURRENT_MEMBERS) if CURRENT_MEMBERS is not None else None,
)

# 此处查询为空反映的是登记库状态，没有可供汇总的结果。后面的除法最先用到这些数据；如果不提前判断，错误就会表现为 `ZeroDivisionError: division by zero`，看起来像分析代码有缺陷。重新生成测试夹具后就曾如此。实际候选总体已生效、成员均已登记，但这些成员没有一个有回测；只有列出数量才能说清。
if CURRENT_MEMBERS is not None and all_baselines.is_empty():
    _signal_rows = explorer.specs("signal").height
    raise RuntimeError(
        f"The populations in force publish {len(CURRENT_MEMBERS):,} prediction sets and not "
        f"one of them carries a signal backtest, so there is no baseline to rank. "
        f"Populations: {', '.join(CURRENT_POPULATIONS) or '(none named)'}. "
        f"The registry holds {_signal_rows:,} signal backtest(s), all against prediction "
        f"sets outside the populations, so this is a population and a set of backtests "
        f"describing different generations rather than an empty registry. A fixture "
        f"generated through a stage earlier than the backtest stage produces exactly this: "
        f"the model notebooks declare the population and nothing goes on to backtest its "
        f"members."
    )

search_context = {
    "total": len(all_baselines),
    "median_sharpe": all_baselines["sharpe"].median(),
    "pct_positive": 100 * all_baselines.filter(pl.col("sharpe") > 0).height / len(all_baselines),
}
top = all_baselines.head(10)

top_k = [
    explorer.inspect(backtest_hash).spec["strategy"]["signal"]["top_k"]
    for backtest_hash in top["backtest_hash"]
]
top = top.with_columns(pl.Series("top_k", top_k, dtype=pl.Int64))

leader_predictions = normalize_prediction_columns(
    read_predictions(CASE_STUDY_ID, top["prediction_hash"][0])
)
# 显示文字：合格基准：`{search_context['total']:,}` 个；夏普比率中位数：`{search_context['median_sharpe']:.3f}`；正值比例：`{search_context['pct_positive']:.1f}`%
print(
    f"Eligible baselines: {search_context['total']:,}; "
    f"median Sharpe: {search_context['median_sharpe']:.3f}; "
    f"positive: {search_context['pct_positive']:.1f}%"
)
# 显示文字：领先配置的覆盖：`{leader_predictions['symbol'].n_unique()}` 个证券代码，覆盖 `{leader_predictions['timestamp'].n_unique()}` 个验证日期
print(
    f"Leader coverage: {leader_predictions['symbol'].n_unique()} symbols across "
    f"{leader_predictions['timestamp'].n_unique()} validation dates"
)

top.select(
    "source",
    "label",
    "top_k",
    pl.col("sharpe").round(3),
    pl.col("ic_mean_daily").round(4).alias("daily_ic"),
    pl.col("cagr").round(3),
    pl.col("max_drawdown").round(3),
)

# %% [markdown]
# 下游按标签分别筛选，每个不同的模型配置仅允许一个检查点。主要标签保有独立的配置沿革，另一标签下排名靠前的配置不能取代它，因为策略针对的是一个具体目标，并非整个扫描中绝对数值最高的一格。

# %%
primary_advancing = resolve_best_predictions(
    CASE_STUDY_ID,
    BACKTEST_LABEL,
    split=SPLIT,
    top_n=10,
    stage="signal",
    prediction_hashes=CURRENT_MEMBERS,
)
primary_advancing.select(
    "family",
    "config_name",
    "checkpoint_value",
    pl.col("sharpe").round(3),
)

# %% [markdown]
# <a id="family-dispersion-and-ic-translation"></a>
#
# ### 模型家族间的离散程度，以及 IC 如何转化为组合表现
#
# 各家族的夏普比率中位数集中在窄幅区间，最高值却相距更远。所以某家族恰好拥有最佳单一配置，其证据并不如图条看起来那么强；发布十个检查点的家族有十次争取最大值的机会，只发布一个的家族只有一次。在全部合格基准中，按日汇集的 IC 与组合夏普比率只有中等程度的秩相关。因此，即使已经知道模型的排序质量，集中度、换手和收益路径差异仍然重要。图中给出当前登记库实测的相关系数。

# %%
families = (
    all_baselines.group_by("family")
    .agg(
        n=pl.len(),
        sharpe_median=pl.col("sharpe").median(),
        sharpe_max=pl.col("sharpe").max(),
        sharpe_q75=pl.col("sharpe").quantile(0.75),
        pct_positive=((pl.col("sharpe") > 0).sum() / pl.len() * 100),
    )
    .sort("sharpe_median", descending=True)
)
ic_sharpe_rho = all_baselines.select(
    pl.corr("ic_mean_daily", "sharpe", method="spearman").alias("rho")
).item()

family_plot = families.sort("sharpe_median")
y_pos = list(range(family_plot.height))
family_labels = [name.replace("_", " ").title() for name in family_plot["family"]]

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
# 显示文字：中位数
ax.barh(y_pos, family_plot["sharpe_median"], color=COLORS["blue"], label="Median")
ax.scatter(
    family_plot["sharpe_max"],
    y_pos,
    color=COLORS["amber"],
    marker="D",
    s=24,
    label="Maximum",
    zorder=3,
)
ax.set_yticks(y_pos, family_labels)
# 显示文字：验证期夏普比率
ax.set_xlabel("Validation Sharpe")
# 显示文字：模型族
ax.set_ylabel("Model family")
zero_line(ax, axis="x")
ax.legend(frameon=False, loc="lower right")
# 显示文字：各家族中位数相近，最高值差异较大
# 显示文字：条形为中位数，菱形为最大值；仅限合格等权基准
add_message_title(
    ax,
    "Family medians sit close together; the maxima do not",
    "Median bars and maximum diamonds; eligible equal-weight baselines",
)
# 显示文字：水平条形表示各模型家族的验证夏普比率中位数，标记表示该家族最佳单次运行。
show_with_alt(
    fig,
    "Horizontal bars of each model family's median validation Sharpe, with a marker for that "
    "family's best single run.",
)

# %% [markdown]
# 同一组评估结果也解释为何预测诊断和组合诊断不能互换：从得分分布的尾部选取标的，并纳入实际交易机制后，相近的 IC 可以对应相差很远的夏普比率。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
ax.scatter(
    all_baselines["ic_mean_daily"],
    all_baselines["sharpe"],
    color=COLORS["blue"],
    alpha=0.35,
    s=12,
)
ax.scatter(
    top["ic_mean_daily"][0],
    top["sharpe"][0],
    color=COLORS["amber"],
    edgecolor=COLORS["blue"],
    s=45,
    zorder=3,
    label=f"leader: {top['family'][0]}/{top['config_name'][0]}",
)
zero_line(ax, axis="x")
zero_line(ax, axis="y")
# 显示文字：按日汇集的 Spearman IC
ax.set_xlabel("Daily-pooled Spearman IC")
# 显示文字：验证期夏普比率
ax.set_ylabel("Validation Sharpe")
ax.legend(frameon=False, loc="lower right")
# 显示文字：IC 只能解释夏普比率的部分离散性
# 显示文字：Spearman 相关系数 rho = `{ic_sharpe_rho:.3f}`；共 `{len(all_baselines):,}` 项合格基准
add_message_title(
    ax,
    "IC explains only part of Sharpe dispersion",
    f"Spearman rho = {ic_sharpe_rho:.3f}; {len(all_baselines):,} eligible baselines",
)
# 显示文字：散点图比较验证夏普比率与按日汇集的 Spearman IC。每个淡色点对应一项合格基准，领先配置用更大且带标签的点标出。
show_with_alt(
    fig,
    "Scatter of validation Sharpe against daily-pooled Spearman IC, one faint point per eligible "
    "baseline, with the leading configuration drawn larger and labelled.",
)

# %% [markdown]
# <a id="selection-adjusted-uncertainty"></a>
#
# ### 经选择调整的不确定性
#
# 单一策略自助法检验各条收益路径能否独立高于零。按有效秩调整的折减夏普比率（DSR）还将同一模型家族与标签内尝试过的相关变体纳入考虑：
#
# $$DSR = \Phi\left[\frac{(\hat{SR} - SR^*) \sqrt{T-1}}{\sqrt{1 - \hat{\gamma}_3 \hat{SR} + \frac{\hat{\gamma}_4 - 1}{4} \hat{SR}^2}}\right].$$
#
# 以下三列要结合起来读，因为它们回答不同问题。**分块自助法夏普比率区间**衡量单条收益路径自身是否高于零。**有效秩 DSR** 进一步考虑同一家族和标签内试过的相关变体，检验调整搜索影响后是否仍然成立。**PBO** 衡量样本内领先者在样本外表现不佳的频率；仅有两个验证折时，分辨率很低。这些诊断只能支持一个验证候选，尚不能得出样本外结论。
#
# **三项中有两项来自 `cohort_metrics`，本阶段不负责填充该表。** `selection_adjusted_leader_table` 用 LEFT JOIN 连接这张表，因此在确实计算候选组指标的阶段运行前，`dsr_pvalue`、`k_variants` 和 `pbo` 均为空。本案例由 `20_strategy_analysis` 调用 `compute_cohort_metrics` 进行计算。下方检查会说明原因，避免三列空值让读者误以为已经完成调整。

# %%
family_leaders = selection_adjusted_leader_table(
    CASE_STUDY_ID,
    stage="signal",
    prediction_hashes=CURRENT_MEMBERS,
)
_adjustment_cols = ["dsr_pvalue", "k_variants", "pbo"]
_absent = [c for c in _adjustment_cols if family_leaders[c].null_count() == family_leaders.height]
if _absent:
    # 显示文字：本阶段尚无选择调整结果：`{', '.join(_absent)}` 全部为空，因为 cohort_metrics 尚未登记 `{CASE_STUDY_ID}` 的记录。下方自助法区间只能独立解读；搜索调整需待 20_strategy_analysis。
    print(
        f"selection adjustment not available at this stage: {', '.join(_absent)} are entirely "
        f"null because cohort_metrics holds no rows for {CASE_STUDY_ID} yet. The bootstrap "
        "interval below stands on its own; the search-adjusted reading arrives with "
        "20_strategy_analysis."
    )
family_leaders.select(
    "family",
    "config_name",
    "label",
    pl.col("sharpe").round(3),
    pl.col("sharpe_ci95_lo").round(3).alias("ci_lo"),
    pl.col("sharpe_ci95_hi").round(3).alias("ci_hi"),
    *[pl.col(c).round(4) if c == "dsr_pvalue" else pl.col(c) for c in _adjustment_cols],
)

# %% [markdown]
# 下方区间图表明哪些家族领先者的收益路径单独看高于零，哪些没有。这只是自助法结果；上方检查已说明，本阶段还不能提供进一步约束结论的搜索调整。

# %%
leader_plot = family_leaders.sort("sharpe")
leader_labels = [family.replace("_", " ") for family in leader_plot["family"]]

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
for i, row in enumerate(leader_plot.iter_rows(named=True)):
    focal = row["family"] == "latent_factors"
    color = COLORS["amber"] if focal else COLORS["blue"]
    ax.errorbar(
        row["sharpe"],
        i,
        xerr=[
            [row["sharpe"] - row["sharpe_ci95_lo"]],
            [row["sharpe_ci95_hi"] - row["sharpe"]],
        ],
        fmt="o",
        color=color,
        capsize=3,
        markersize=5,
    )
ax.set_yticks(range(leader_plot.height), leader_labels)
# 显示文字：验证期年化夏普比率（95% 分块自助法置信区间）
ax.set_xlabel("Annualized validation Sharpe (95% block-bootstrap CI)")
# 显示文字：家族领先配置
ax.set_ylabel("Family leader")
zero_line(ax, axis="x")
# 显示文字：哪些家族领先者在自身收益路径上的区间高于零
# 显示文字：每个模型家族在五个标签中最优的合格等权基准
add_message_title(
    ax,
    "Which family leaders clear zero on their own return path",
    "Best eligible equal-weight baseline per model family across five labels",
)
# 显示文字：每行代表一个模型家族的领先配置，点为验证期年化夏普比率，水平误差线为 95% 分块自助法区间。
show_with_alt(
    fig,
    "One row per family leader, each an annualized validation Sharpe point with its 95% "
    "block-bootstrap interval drawn as a horizontal whisker.",
)

# %% [markdown]
# <a id="downstream-preview"></a>
#
# ### 下游结果预览
#
# 针对同一预测集，每行分别列出相应研究阶段中登记的最佳变体。**这只能预览各阶段所达到的最佳结果，无法把增益直接归因为该阶段。** 因为每行都经过选择，相邻两个阶段的提高，既混有该阶段本身的贡献，又混有从多个变体中选择带来的贡献。要分开两者，需固定规格贯穿每个阶段，这张表并未如此处理。

# %%
stage_labels = {
    "signal": "equal-weight baseline",
    "allocation": "allocation",
    "cost_sensitivity": "cost sensitivity",
    "risk_overlay": "risk overlay",
}
best_pred = top["prediction_hash"][0]
progression = explorer.progression(best_pred)
progression.with_columns(
    pl.col("stage").replace_strict(stage_labels, default=pl.col("stage")).alias("pipeline_layer")
).select(
    "pipeline_layer",
    pl.col("sharpe").round(3),
    pl.col("cagr").round(3),
    pl.col("max_drawdown").round(3),
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **先按覆盖范围筛选，再作比较。** 如果一个预测集使用的验证日期比其他候选少，两者就不可直接比较，因此在任何夏普排名前先去掉不完整的历史。
#
# 2. **选择在本阶段进行，依据是验证回测夏普比率。** 上游没有按 IC 对候选排序，每个模型的每个检查点都进入本笔记本。谁能晋级取决于扣除成本后的收益表现，而非秩相关系数。
#
# 3. **单独看夏普比率高于零，还不等于经搜索调整后高于零。** 有效秩 DSR 纳入了同一模型家族及标签内试过的相关变体。旁列的两折 PBO 在这个样本上太粗，无法支持关于稳定或不稳定的结论。
#
# 4. **每种标签保留自身配置沿革。** 主要标签只能从本标签的候选中选出领先者，其他标签即便数值更高也不取代它。若混用，就等于在同一批验证数据上同时选标签和模型。
#
# 5. **IC 与夏普比率有关，但不可互换。** 组合构建会改变按 IC 排出的次序，因此研究流程要等到本阶段才选择。实测相关系数从图中读取，不在说明里写死。
#
# 6. **所有结果均来自验证期，股票池采用当前成份股名单。** 股票池自带幸存者偏差，因此这里提供的是研究证据，不能据此估计未来表现。
#
# **下一步：** [`15_portfolio_management`](15_portfolio_management.ipynb) 在各标签自己的配置沿革中比较已声明的分配器。
