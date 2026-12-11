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
# <a id="us-firm-characteristics-allocator-sweep"></a>
#
# # 美国公司特征：扫描资产配置器
#
# **第 17 章：投资组合构建**
#
# 回测笔记本为每只入选股票分配相同权重。等权本身也是一种选择：它舍弃入选集合内部的模型排名，理由是排名噪声太大，不宜据以配置资金。本笔记本以三种方式确定头寸并比较收益，检验这一理由。
#
# **配置器**将一组入选股票转换成权重。本案例声明了两种。**分数加权**按模型自身的预测分数定仓，信心较高的股票取得更多资金。**保形加权**按区间定仓：在模型未参与拟合的数据上校准各预测误差分布的宽度，对历史预测可靠性较低的股票减少配置。高分同时伴随宽区间时，两种方法会作出不同判断。
#
# 扫描把两种配置器与回测笔记本已测试的集中度水平交叉组合，因此可在相同集中度下比较定仓规则，避免混淆两种影响。
#
# 第 1–2 节将资产配置回测写入登记库。第 3 节只通过 `BacktestExplorer` 查询，可单独重跑，无需重新扫描。
#
# **书中对应内容：** 第 17 章，第 17.2–17.8 节。
#
# **前置条件：** 第 16 章的回测笔记本；它登记的基线决定哪些预测进入本阶段。

# %%
# 中文说明
# 美国公司特征：投资组合与配置器扫描。
"""US Firm Characteristics: Portfolio: Allocator Sweep."""

import time
from collections import Counter

import polars as pl

from case_studies.research import open_study, reuse_disclosure
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    build_backtest_spec,
    traded_universe_declaration,
)
from case_studies.utils.backtest_runner import run_backtest
from case_studies.utils.registry import (
    backtest_dir,
    load_existing_backtest_hashes,
    read_predictions,
    resolve_best_predictions,
)
from case_studies.utils.sweep_config import (
    get_allocators,
    get_checkpoints_per_config,
    get_top_k_values_for,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "us_firm_characteristics"
LABEL = ""
MAX_SYMBOLS = 0
TOP_N_PREDICTIONS = None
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
if TOP_N_PREDICTIONS is None:
    TOP_N_PREDICTIONS = get_top_n_predictions(CASE_STUDY_ID, "allocation")
CHECKPOINTS_PER_CONFIG = get_checkpoints_per_config(CASE_STUDY_ID)
if not LABEL:
    LABEL = bt_config.primary_label

# 显示文字：案例：`{CASE_STUDY_ID}`，标签：`{LABEL}`
print(f"Case study: {CASE_STUDY_ID}, label: {LABEL}")

# %% [markdown]
# <a id="1-which-predictions-advance"></a>
#
# ## 1. 哪些预测进入下一阶段
#
# 只对等权基线中排名靠前的预测继续做配置扫描，因为工作量会成倍增长：每个晋级预测都要乘上集中度网格大小，再乘上配置器数量。筛选本身也会带来过拟合，策略分析笔记本需要对此校正，所以这里明确记录这一选择步骤。

# %%
top_preds = resolve_best_predictions(
    CASE_STUDY_ID,
    LABEL,
    split="validation",
    stage="signal",
    top_n=TOP_N_PREDICTIONS,
    checkpoints_per_config=CHECKPOINTS_PER_CONFIG,
)
# 显示文字：按等权基线夏普比率排名前 `{len(top_preds)}` 的预测来源：
print(f"Top {len(top_preds)} prediction sources by equal-weight baseline Sharpe:")
print(top_preds.select(["source", "sharpe"]))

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

# %% [markdown]
# <a id="2-allocation-sweep"></a>
#
# ## 2. 资产配置扫描
#
# 网格中的每个格子对应一个预测、一个集中度和一个配置器，均经由与基线相同的 `run_backtest()` 运行。资产配置设定纳入策略规格，因此规格哈希会区别这些运行与等权基线，两阶段的结果都可并列读取。
#
# 下面打印集中度网格及用于确定网格的股票池。较小的取值把资金集中到排名靠前的股票，较大取值把资金摊给更多排名靠后的股票，因此该网格展示了集中押注与分散投资的取舍。
#
# 声明的选项为分数加权和保形加权。其他案例扫描的四个配置器在这里缺席，原因有两类，均见 `setup.yaml` 中 `execution:` 区块上方的说明。
#
# 层次风险平价和均值–方差优化都需要利用滚动窗口估计持有股票之间的相关或协方差矩阵。这里的窗口有十二个按月观测，矩阵的秩最多为十一；多空组合持股数为集中度设置的两倍，从最窄网格点的十只到最宽处的一百只。因此只有最窄点的两种估计可识别，其余三个点均不可识别。收缩估计也不改变这一点：案例的回看长度直接传给 MVO，所以其中也只有十二个观测。
#
# 逆波动率和风险平价加权不需要矩阵。这两种方法按个股的滚动标准差定权，十二个观测虽有较多噪声，仍能估计该值。它们缺席是主动选择：本案例只保留等权基线和两种完全不需要回看窗口的替代方案。
#
# 回测哈希涵盖完整策略规格。同规格的格子若已登记，就从登记库读取。下面分别报告该阶段包含多少结果（冷启动与已缓存时相同，是读者所需）以及本次实际做了多少工作（是维护者所需）。只给一个数字会混淆两者，甚至让一次缓存重跑声称执行了八十次它并未实际运行的回测。
#
# 三项执行计数之和等于尝试的格数。`n_done` 统计尝试次数，因此计算成功数要扣掉失败项，否则每次失败会在“已计算”和“失败”中各算一次。
#
# 复用计数以扫描开始前已经完成且磁盘上有对应收益文件的哈希为准，正是 `run_backtest` 从登记库提供结果前检查的两个条件。仅对已登记哈希做快照会把缺少收益文件、实际需要重算的行误报为复用，低估实际工作量。
#
# `run_backtest` 在调用内填入配置器默认值，例如保形规格会在此获得校准版本和最少校准观测数。因此要用运行器返回的实际登记哈希作为集合的键，而不能从笔记本当前持有的规格自行计算。

# %%
TOP_K_VALUES = get_top_k_values_for(CASE_STUDY_ID, LABEL, n_assets)
# 显示文字：TOP_K 网格：`{TOP_K_VALUES}`（股票池：`{n_assets}` 项资产）
print(f"TOP_K grid: {TOP_K_VALUES} (universe: {n_assets} assets)")

ALLOC_CONFIGS = get_allocators(CASE_STUDY_ID)
ADVANCED_HASHES = top_preds["prediction_hash"].to_list()

n_total = len(top_preds) * len(TOP_K_VALUES) * len(ALLOC_CONFIGS)
# 显示文字：回测总数：`{len(top_preds)}` 个预测 × `{len(TOP_K_VALUES)}` 个 top_k × `{len(ALLOC_CONFIGS)}` 个配置器 = `{n_total}`
print(
    f"Total backtests: {len(top_preds)} preds x {len(TOP_K_VALUES)} top_k x "
    f"{len(ALLOC_CONFIGS)} allocs = {n_total}"
)

# %%
n_done = 0
n_failed = 0
n_reused = 0
failures: Counter[str] = Counter()
reusable_before = {
    _hash
    for _hash in load_existing_backtest_hashes(CASE_STUDY_ID, stage="allocation")
    if (backtest_dir(CASE_STUDY_ID, _hash) / "daily_returns.parquet").exists()
}
sweep_start = time.monotonic()

for top_k in TOP_K_VALUES:
    print(f"\n--- TOP_K = {top_k} ---")
    for pred_row in top_preds.iter_rows(named=True):
        pred_hash = pred_row["prediction_hash"]
        source = pred_row["source"]

        predictions = read_predictions(CASE_STUDY_ID, pred_hash)

        for alloc in ALLOC_CONFIGS:
            alloc_name = alloc["method"]
            n_done += 1

            spec = build_backtest_spec(
                CASE_STUDY_ID,
                bt_config,
                prices=prices,
                traded_universe=TRADED_UNIVERSE,
                prediction_hash=pred_hash,
                initial_cash=bt_config.initial_cash,
                chapter="ch17",
                label=LABEL,
                signal={
                    "method": "equal_weight_top_k",
                    "top_k": top_k,
                    "long_short": bt_config.long_short,
                },
                allocation={**alloc, "top_k": top_k, "long_short": bt_config.long_short},
            )

            try:
                result = run_backtest(
                    CASE_STUDY_ID,
                    pred_hash,
                    spec,
                    prices=prices,
                    predictions=predictions,
                    label=LABEL,
                    register=True,
                    initial_cash=bt_config.initial_cash,
                    calendar=bt_config.calendar,
                )

                if result.backtest_hash in reusable_before:
                    n_reused += 1
                # 显示文字：[`{n_done}`/`{n_total}`] k=`{top_k}`，`{source}` × `{alloc_name}`：夏普比率=`{result.metrics.get('sharpe', 0):.3f}`
                print(
                    f"  [{n_done}/{n_total}] k={top_k} {source} x {alloc_name}: "
                    f"Sharpe={result.metrics.get('sharpe', 0):.3f}"
                )
            except Exception as error:
                n_failed += 1
                failures[f"{type(error).__name__}: {error}"] += 1
                # 显示文字：[`{n_done}`/`{n_total}`] k=`{top_k}`，`{source}` × `{alloc_name}`：失败 — `{type(error).__name__}`：`{error}`
                print(
                    f"  [{n_done}/{n_total}] k={top_k} {source} x {alloc_name}: "
                    f"FAILED - {type(error).__name__}: {error}"
                )

stage_total = len(load_existing_backtest_hashes(CASE_STUDY_ID, stage="allocation"))
# 显示文字：配置阶段：已登记 `{stage_total}` 次回测。
print(f"\nAllocation stage: {stage_total} backtests registered.")
# 显示文字：本次执行：`{reuse_disclosure(n_done - n_reused - n_failed, n_reused, n_failed)}`，尝试 `{n_done}` 格，耗时 `{(time.monotonic() - sweep_start) / 60:.1f}` 分钟。
print(
    f"This execution: {reuse_disclosure(n_done - n_reused - n_failed, n_reused, n_failed)}, "
    f"over {n_done} cells attempted in "
    f"{(time.monotonic() - sweep_start) / 60:.1f} minutes."
)
for reason, count in failures.most_common():
    print(f"  {count:>4} x {reason[:150]}")

# %% [markdown]
# <a id="3-allocation-analysis"></a>
#
# ## 3. 资产配置分析
#
# 本节**只读**，通过 `BacktestExplorer` 查询登记库，可以单独重跑而无需重新扫描。
#
# 扫描要回答的是，按模型分数定仓能否胜过等权。若各配置器接近基线，表示入选后的内部排名几乎没有额外信息，等权是合理默认。若显著低于基线，则表明分数加权主动把资金集中到了排名中噪声最大的部分。

# %% [markdown]
# 下面所有查询都限定为当前标签和第 1 节晋级的十组预测。登记库里的数据会累积：第 16 章已在所有集中度上为每个预测登记基线，本案例还声明了三个标签。单独重跑本节不会增加数据，却会读取所有符合查询条件的数据。若不限定，表中会混入历史扫描，产生某个数值的扫描已被替换后还会继续报告该值。
#
# `best` 既不返回配置器，也不返回集中度，这正是本笔记本改变的两个维度。两者都在回测规格内，因此从中读回并按 `backtest_hash` 连接。等权基线也需要这两列，所以一次读取两个阶段。

# %%
from case_studies.utils.backtest_explorer import BacktestExplorer

explorer = BacktestExplorer(CASE_STUDY_ID)

grid = (
    explorer.specs(["signal", "allocation"])
    .with_columns(
        allocator=pl.col("spec_json").str.json_path_match("$.strategy.allocation.method"),
        names_per_side=pl.col("spec_json")
        .str.json_path_match("$.strategy.signal.top_k")
        .cast(pl.Int64),
    )
    .drop("spec_json")
)

# %% [markdown]
# 下面所有表格都来自两个数据框。等权基线除限定晋级预测外，也限定在本次扫描使用的集中度上，如此每次等权运行都与一对配置运行对应，而不是泛指第 16 章整轮扫描中的一个运行。
#
# 下面统一使用一个基线行标签。图标题把结果与此行比较，复制两份名称可能使它们日后指向不同的行。

# %%
EQUAL_WEIGHT_LABEL = "equal_weight (ch16 baseline)"

# %%
alloc_runs = explorer.best(
    stage="allocation", top_n=9999, label=LABEL, prediction_hashes=ADVANCED_HASHES
).join(grid.filter(pl.col("stage") == "allocation").drop("stage"), on="backtest_hash", how="inner")
baseline_runs = (
    explorer.best(stage="signal", top_n=9999, label=LABEL, prediction_hashes=ADVANCED_HASHES)
    .join(grid.filter(pl.col("stage") == "signal").drop("stage"), on="backtest_hash", how="inner")
    .filter(pl.col("names_per_side").is_in(TOP_K_VALUES))
    .with_columns(allocator=pl.lit(EQUAL_WEIGHT_LABEL))
)
every_run = pl.concat([baseline_runs, alloc_runs], how="vertical_relaxed")

# %% [markdown]
# <a id="how-many-paths-went-bankrupt"></a>
#
# ### 多少条路径破产
#
# 多空组合在一期之内就可能损失超过本金。多头损失最多为其成本，但集中空头若遭轧空，损失可能超过整个账户。引擎没有追加保证金机制，因此净值可以跌穿零，随后的各期都在负余额上复利，收益和损失的符号会颠倒。若 `max_drawdown` 显示亏损超过全部本金，正是谷值为负使其相对峰值的跌幅低于负一。
#
# 应先统计破产数，再计算任何均值，因为把破产路径混入平均，得出的数值无法描述其中任何一项运行。统计同时覆盖基线和两个配置器，从而能按集中度比较实测破产率；集中度正是读者可选的参数。这里覆盖 Polars 默认显示十行的限制，给出所有行：没有破产的水平也是结果，不能让无破产与该行未打印混为一谈。

# %% tags=["results"]
insolvency = (
    every_run.group_by("allocator", "names_per_side")
    .agg(runs=pl.len(), insolvent=(pl.col("max_drawdown") <= -1.0).sum())
    .sort("names_per_side", "allocator")
)
with pl.Config(tbl_rows=insolvency.height):
    print(insolvency)

# %% [markdown]
# <a id="by-allocator"></a>
#
# ### 按配置器比较
#
# 将各集中度和预测的夏普比率取平均，每个配置器一行，另列相同预测和相同集中度上的等权基线。等权不属于配置器，规格没有配置区块，因此不从配置器表读取，而在此以与上述计数完全相同的运行范围并列汇总。
#
# 重点在平均值。某一个高分格只能说明该组合恰好排名最高；均值才能说明这种定仓规则在整个网格中是否有帮助。行间差异若远小于任一行的内部离散程度，很难据此判断哪种规则更好。
#
# **以下统计只计算仍有偿付能力的运行**，同时单列破产次数。权益一旦跌穿零，后续期间在负余额上运算，盈亏的符号都会反转。此时序列不再具有通常的收益含义，均值、标准差及其比率也失去应有意义。回撤尤其明显：负谷值产生的比例没有下界，能压倒一起平均的其他结果。夏普比率同样没有经济意义，用它排名等于在比较实际上无法发生的交易。
#
# 把全部运行一并平均，事后在表下注明，也无法补救这个问题。脚注不能赋予数值意义，读者若照着方法做仍会重复错误的排名。无法衡量的运行应计数，不能参与平均。
#
# 因此应先看 `insolvent`。某配置器只有少数路径生存，按这几条路径得出的平均值与全部路径均生存的配置器基础不同；旁列的两项计数让读者看到这一点。

# %% tags=["results"]
SOLVENT = pl.col("max_drawdown") > -1.0
allocator_comparison = (
    every_run.group_by("allocator")
    .agg(
        n=pl.len(),
        insolvent=(~SOLVENT).sum(),
        avg_sharpe=pl.col("sharpe").filter(SOLVENT).mean(),
        best_sharpe=pl.col("sharpe").filter(SOLVENT).max(),
        avg_max_dd=pl.col("max_drawdown").filter(SOLVENT).mean(),
    )
    # 如果某个配置器的所有运行都已破产，它就没有可用于排名的均值。若排序时不专门处理这个空值，Polars 就会将它排在首位，使唯一没有测得任何结果的那一行成为比较中的第一名。
    .sort("avg_sharpe", descending=True, nulls_last=True)
)
print(allocator_comparison)

# %%
import matplotlib.pyplot as plt

# 只画出有均值可画的配置器。所有运行都破产的配置器此处取空值，绘成无长度的柱会与零值的柱无法区分。
plottable = allocator_comparison.filter(pl.col("avg_sharpe").is_not_null())
unplotted = allocator_comparison.height - plottable.height
if unplotted:
    # 显示文字：`{unplotted}` 个配置器无一运行保持偿付能力，因此未在图中显示
    print(f"{unplotted} allocator(s) had no solvent run and are absent from the chart")

if not plottable.is_empty():
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(
        plottable["allocator"].to_list(),
        plottable["avg_sharpe"].to_list(),
        color=COLORS["blue"],
    )
    # barh 从下往上绘制；若不调整，数据框的降序在图上会显示为升序，与上表矛盾。
    ax.invert_yaxis()
    # 显示文字：各集中度和预测的平均夏普比率
    ax.set_xlabel("Sharpe, averaged over concentration and prediction")
    # 从数据框生成标题，避免标题与排序发生偏离。数据框已排序，因此第一行就是领先者。
    leader = plottable["allocator"][0]
    # 显示文字：`{leader}` 在整个网格上的平均表现最高
    # 显示文字：两种定仓规则在整个网格的平均表现都未胜过等权
    # 显示文字：仅计仍有偿付能力的验证期运行，跨集中度与预测取平均，已扣除所声明的佣金和滑点
    add_message_title(
        ax,
        (
            f"{leader} averages highest across the grid"
            if leader != EQUAL_WEIGHT_LABEL
            else "Neither sizing rule averages above equal weighting across the grid"
        ),
        subtitle=(
            "Solvent validation runs only, averaged over concentration and prediction, "
            "net of the declared commission and slippage"
        ),
    )
    # 显示文字：横向柱状图显示各种入选股票定仓方式在未破产运行中的平均验证期夏普比率，最长柱位于最上方。请结合上表阅读，上表在相同均值旁列出了未计入均值的破产运行数。
    show_with_alt(
        fig,
        "Horizontal bar chart of average validation Sharpe over the solvent runs, for "
        "each way of sizing the selected names, longest bar at the top. The bars are "
        "read against the table above it, which carries the same averages beside the "
        "count of runs that went insolvent and are therefore not in them.",
    )

# %% [markdown]
# <a id="the-upper-tail-of-the-allocation-grid"></a>
#
# ### 配置网格的上尾
#
# 列出仍有偿付能力的运行中，配置阶段排名前十的夏普比率及对应集中度与配置器。结合上表解读：首行是八十次尝试中的最大值，会因尝试次数而偏高。值得看的是，一种配置器或集中度是否占据了上尾，呈现某种规律；若上尾杂陈，则说明网格没有找到可靠的排序。
#
# 这里也要排除破产运行，以预防错误，而非针对这张表作事后修正。跌穿零的路径在后续会颠倒盈亏，其夏普比率来自一个已经赔光的账户，可以落在任何位置，甚至名列第一。此类行能否闯入前十取决于具体运行，但上尾只需混入一项就可能严重失真，因此无论本次是否实际剔除记录，都执行过滤。网格先排序再筛选，只要有十个仍有偿付能力的运行就会显示十行。

# %% tags=["results"]
top10 = (
    explorer.best(stage="allocation", top_n=9999, label=LABEL, prediction_hashes=ADVANCED_HASHES)
    .join(
        grid.filter(pl.col("stage") == "allocation").drop("stage"),
        on="backtest_hash",
        how="left",
    )
    .filter(SOLVENT)
    .head(10)
)
print(top10.select("source", "allocator", "names_per_side", "sharpe", "cagr", "max_drawdown"))

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能确立什么，又有哪些问题仍待回答
#
# 扫描回答一个有限的问题：保持预测与集中度不变，按模型分数或保形区间定仓，收益是否超过等权？各个配置器面对完全相同的入选股票和集中度，因此在这个意义上可以公平比较。
#
# 不过，进入本阶段的是此前等权基线排名最高的预测，所以本阶段继承了那次筛选的影响，又加上了自己的网格。两阶段的尝试数都需纳入策略分析笔记本的选择偏差折减，而直接从表中读出的夏普比率看不出这两个计数。
#
# 这里每个夏普比率都已按每次再平衡的换手量扣除 `setup.yaml` 声明的佣金和滑点。尚未检验的是这个成本假设是否正确；这在此阶段尤其重要，因为各配置器交易量不同。每月调整每只股票的头寸，比只更换持仓股票产生更多换手。低估成本会特别有利于更活跃的规则，而单一成本水平下的比较揭示不了这一点。
#
# **下一步：** [`13_risk_management`](13_risk_management.ipynb) 测试提前退出头寸。随后的成本笔记本基于本案例最终报告的一个配置（从基线、本次网格及风险阶段共同选出），考察成本上升时夏普比率的衰减速度。
