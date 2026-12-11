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
# <a id="quantconnect-deployment-prediction-export-bridge"></a>
#
# # 在 QuantConnect 上部署：用预测导出文件连接研究与交易平台
#
# **Docker 镜像**：`ml4t`
#
# **书中对应章节**：第 25 章第 25.4 节（QuantConnect 与托管平台）
#
# 托管平台会运行回测并路由订单，但不会运行本书的特征处理流水线。如果用平台的编程语言重写这条流水线，就要为同一套逻辑维护第二份实现，而 [`01_unified_framework_demo`](01_unified_framework_demo.ipynb) 通篇都在说明为什么应避免这样做。
#
# 解决办法是调整研究与平台的分工。模型留在研究端，只把输出交给平台：预测文件为每个标的在每个日期提供一个评分，平台读取这些评分并据此构建投资组合。这样，平台只需运行几十行持仓规则，无需执行推理。调整阈值时，只需重新回测，无需重新训练。
#
# 代价是平台只能在预测文件覆盖的日期交易，因此实盘部署需要一个持续更新文件的任务。本笔记本将生成导出文件，编写读取该文件的算法，并说明各模式的适用边界。
#
# **学习目标**
# - 将模型预测导出为外部平台可读取的文件，并保留必要的溯源信息，以确定文件由哪次运行生成
# - 读懂只执行投资组合规则、不执行推理的平台算法
# - 说明何时适合以预计算预测作为研究与平台的分界，何时适合在算法内执行推理
#
# **前置知识**：ETF 案例研究生成了此处导出的预测，[`01_unified_framework_demo`](01_unified_framework_demo.ipynb) 则介绍了自托管方案。

# %% [markdown]
# <a id="1-load-predictions-from-the-etfs-pipeline"></a>
#
# ## 1. 从 ETF 流水线加载预测
#
# ETF 案例研究的注册库记录了该案例的每次训练运行、每个预测集和每次回测。要从中导出预测，首先得确定导出哪一组，而且这一选择必须可以复现。

# %%
# 中文说明
# 导出机器学习预测，供 LEAN 算法读取。
"""Export ML predictions for consumption by LEAN algorithms."""

import hashlib
import json
import sqlite3

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import polars as pl
from demo_artifacts import normalize_demo_predictions

from utils.paths import display_path, get_case_study_dir, get_output_dir, registry_readonly_uri
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% [markdown]
# <a id="settings"></a>
#
# ## 参数设置
#
# `PREDICTION_THRESHOLD` 是做多阈值，只有预测收益率高于该值的标的才会被纳入多头持仓。设为零时，所有预测收益率为正的标的都是候选，此时投资组合的覆盖面最广。下文的两幅图展示了调整阈值对持仓广度的影响。
#
# 固定两个校验值，就能复现此次导出。`EXPECTED_TRAINING_HASH` 标识下方注册库查询预期选中的配置，`EXPECTED_PREDICTIONS_SHA256` 是该配置生成的预测文件的摘要。两者结合，可以确认本次运行导出的内容与那次运行导出的内容逐字节一致。
#
# 这里特意没有固定注册库文件本身的摘要。案例研究每运行一次，注册库就会新增一行，所以只要有内容写入，文件摘要就会改变，无论选中的配置是否改变。因此，如果校验整个文件的摘要，即使导出的预测完全正确，校验也会失败。这是最糟糕的检查：明明没有问题，却触发了警报。如果有意为案例研究重新选定部署配置，可将相应的校验值设为 `None`，这样就会报告实测值，而不再断言它等于预期值。

# %% tags=["parameters"]
PREDICTION_THRESHOLD = 0.0
EXPECTED_TRAINING_HASH = "ab5300c0cda4"
EXPECTED_PREDICTIONS_SHA256 = "2efad22dbf40464939d143745116165c6447c3e4dfd154bd608dda8653b52925"
EXPORT_PATH = get_output_dir(25, "quantconnect_export") / "ml4t_qc_predictions.json"


# %% [markdown]
# `mode=ro` 以只读方式打开注册库。`immutable=1` 则另有一项承诺：数据库在打开期间不会改变，因此 SQLite 可以跳过加锁和预写日志（WAL）恢复。如果数据库的预写日志尚未通过检查点写回主文件，以不可变模式读取时，看到的就是尚未合入 WAL 的主文件。结果可能是悄无声息地选中了过时的配置，或者某张表看起来根本不存在。对于下载的产物包，这项承诺成立，因为其目录树保持不可写。对于参数扫描任务可能正在写入的案例工作目录，这项承诺则不成立。`registry_readonly_uri` 根据目录作出判断。

# %%
case_study_dir = get_case_study_dir("etfs")
registry_path = case_study_dir / "run_log" / "registry.db"
registry_hash_before = hashlib.sha256(registry_path.read_bytes()).hexdigest()

registry_uri = registry_readonly_uri(registry_path)
with sqlite3.connect(registry_uri, uri=True) as conn:
    winner = conn.execute(
        """SELECT ps.training_hash, br.backtest_hash, br.stage, bm.sharpe
           FROM backtest_runs br
           JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
           JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
           JOIN training_runs t ON t.training_hash = ps.training_hash
           WHERE br.stage IN ('signal', 'allocation', 'risk_overlay')
             AND ps.split = 'validation'
             AND EXISTS (
                 SELECT 1 FROM prediction_sets h
                 JOIN training_runs ht ON ht.training_hash = h.training_hash
                 WHERE h.split = 'holdout'
                   AND ht.family = t.family
                   AND ht.config_name = t.config_name
                   AND ht.label = t.label
             )
           ORDER BY bm.sharpe DESC LIMIT 1"""
    ).fetchone()
    if winner is None:
        raise RuntimeError("ETF registry has no eligible cross-stage backtest winner")
    selected_family, selected_config, selected_label = conn.execute(
        "SELECT family, config_name, label FROM training_runs WHERE training_hash = ?",
        (winner[0],),
    ).fetchone()
    holdout_rows = conn.execute(
        """SELECT h.prediction_hash FROM prediction_sets h
           JOIN training_runs ht ON ht.training_hash = h.training_hash
           WHERE h.split = 'holdout'
             AND (ht.family, ht.config_name, ht.label) = (
                 SELECT t.family, t.config_name, t.label
                 FROM training_runs t WHERE t.training_hash = ?
             )
           ORDER BY h.prediction_hash""",
        (winner[0],),
    ).fetchall()

assert EXPECTED_TRAINING_HASH in (None, winner[0]), (
    f"The registry now selects a different configuration: {winner[0]}"
)
assert len(holdout_rows) == 1, f"Expected one holdout prediction set, found {len(holdout_rows)}"
prediction_hash = holdout_rows[0][0]
prediction_path = (
    case_study_dir / "run_log" / "predictions" / prediction_hash / "predictions.parquet"
)
prediction_file_hash = hashlib.sha256(prediction_path.read_bytes()).hexdigest()
assert EXPECTED_PREDICTIONS_SHA256 in (None, prediction_file_hash), (
    f"Holdout prediction set provenance changed: {prediction_file_hash}"
)
predictions = normalize_demo_predictions(pl.read_parquet(prediction_path), "symbol")
registry_hash_after_load = hashlib.sha256(registry_path.read_bytes()).hexdigest()
assert registry_hash_after_load == registry_hash_before

horizon_days = int(selected_label.removeprefix("fwd_ret_").removesuffix("d"))
REBALANCE_RULES = {5: ("weekly", "week_start"), 21: ("monthly", "month_start")}
if horizon_days not in REBALANCE_RULES:
    raise ValueError(
        f"no rebalance cadence declared for a {horizon_days}-session horizon "
        f"(label {selected_label}); add one to REBALANCE_RULES"
    )
rebalance_cadence, rebalance_date_rule = REBALANCE_RULES[horizon_days]

print(f"Registry SHA256: {registry_hash_before}")
# 显示文字：预测 Parquet 文件的 SHA256：`{prediction_file_hash}`
print(f"Prediction parquet SHA256: {prediction_file_hash}")
# 显示文字：训练哈希值：`{winner[0]}` | 留出集预测哈希值：`{prediction_hash}`
print(f"Training hash: {winner[0]} | holdout prediction hash: {prediction_hash}")
# 显示文字：入选阶段：`{winner[2]}` | 回测哈希值：`{winner[1]}`
print(f"Selection stage: {winner[2]} | backtest hash: {winner[1]}")
# 显示文字：所选配置：`{selected_family}`/`{selected_config}`，标签为 `{selected_label}`
print(f"Selected configuration: {selected_family}/{selected_config} on {selected_label}")
# 显示文字：预测期：`{horizon_days}` 个交易日 -> `{rebalance_cadence}` 再平衡（LEAN date_rules.`{rebalance_date_rule}`）
print(
    f"Horizon: {horizon_days} sessions -> {rebalance_cadence} rebalance "
    f"(LEAN date_rules.{rebalance_date_rule})"
)

n_dates = predictions["timestamp"].n_unique()
n_symbols = predictions["symbol"].n_unique()

# 显示文字：已加载 `{len(predictions):,}` 条预测
print(f"Loaded {len(predictions):,} predictions")
# 显示文字：日期数：`{n_dates:,}`（`{predictions['timestamp'].min()}` 至 `{predictions['timestamp'].max()}`）
print(
    f"  Dates: {n_dates:,} ({predictions['timestamp'].min()} to {predictions['timestamp'].max()})"
)
print(f"  Symbols: {n_symbols}")

predictions.head(10)

# %% [markdown]
# 导出的各行都是**留出集**预测，而非验证集预测，这一选择正是此次导出的关键。我们已经用验证集预测从多个配置中选出了当前配置，因此，在这些预测上回测，衡量的既是模型表现，也是配置选择的效果。选择配置时并未读取留出窗口的数据，因此值得在这段窗口上进行部署回测。每一行都是一个模型对一个标的在某个日期给出的样本外评分。
#
# 将这些评分固定在文件中，就能把模型训练与投资组合实验两个循环分开。平台可以在使用同一份预测文件的情况下调整阈值、头寸限额和再平衡频率，因此测试投资组合规则只需运行一次回测，无需重新训练模型。

# %% [markdown]
# <a id="2-export-as-quantconnect-compatible-json"></a>
#
# ## 2. 导出为与 QuantConnect 兼容的 JSON
#
# QuantConnect 的对象存储支持 JSON。我们按 [QuantConnect 示例项目](https://www.quantconnect.cloud/backtest/37075c225715df9ef4477dc748b1cbf7/?theme=darkly)
# （可能需要账户访问权限）使用的格式整理预测：每个日期对应一条记录，其中包含从标的代码到预测值的映射。

# %%
# 按日期分组，生成与 QC 兼容的 JSON
date_groups = (
    predictions.sort("timestamp")
    .group_by("timestamp")
    .agg(
        [
            pl.col("symbol").alias("symbols"),
            pl.col("prediction").alias("predictions"),
        ]
    )
    .sort("timestamp")
)

qc_predictions = []
for row in date_groups.iter_rows(named=True):
    date_str = str(row["timestamp"])
    prediction_by_symbol = dict(zip(row["symbols"], row["predictions"], strict=False))
    qc_predictions.append(
        {
            "date": date_str,
            "prediction_by_symbol": prediction_by_symbol,
        }
    )

# 显示文字：已将每日预测整理为 `{len(qc_predictions)}` 条记录
print(f"Formatted {len(qc_predictions)} daily prediction entries")
# 显示文字：首个日期：`{qc_predictions[0]['date']}`，标的数：`{len(qc_predictions[0]['prediction_by_symbol'])}`
print(
    f"First date: {qc_predictions[0]['date']}, symbols: {len(qc_predictions[0]['prediction_by_symbol'])}"
)
# 显示文字：最后日期：  `{qc_predictions[-1]['date']}`，标的数：`{len(qc_predictions[-1]['prediction_by_symbol'])}`
print(
    f"Last date:  {qc_predictions[-1]['date']}, symbols: {len(qc_predictions[-1]['prediction_by_symbol'])}"
)

# %%
# 显示一条示例记录
sample = qc_predictions[-1]
sample_symbols = dict(list(sample["prediction_by_symbol"].items())[:5])
# 显示文字：示例记录（`{sample['date']}`）：
print(f"\nSample entry ({sample['date']}):")
for symbol, pred in sample_symbols.items():
    direction = "long" if pred > 0 else "short" if pred < 0 else "neutral"
    print(f"  {symbol}: {pred:+.4f} ({direction})")

# %% [markdown]
# **观察结果**：每条日期记录都将标的代码映射到预测值。预测值为正的标的是做多候选，阈值决定其中哪些标的最终进入投资组合。

# %%
# 写入磁盘
json_str = json.dumps(qc_predictions, indent=2)
EXPORT_PATH.write_text(json_str)

file_size_kb = EXPORT_PATH.stat().st_size / 1024
# 显示文字：已导出至 `{display_path(EXPORT_PATH)}`
print(f"Exported to {display_path(EXPORT_PATH)}")
# 显示文字：文件大小：`{file_size_kb:.0f}` KB
print(f"  File size: {file_size_kb:.0f} KB")
# 显示文字：记录数：共 `{len(qc_predictions)}` 个日期
print(f"  Entries: {len(qc_predictions)} dates")

# %% [markdown]
# **观察结果**：完整的历史预测可以导出为一个紧凑的 JSON 文件。在 QuantConnect 上，可以在研究笔记本中调用 `qb.object_store.save('research-to-backtest-factors.json', json_str)` 将文件上传到对象存储，文件名与第 3 节的 LEAN 算法读取的文件名一致。
#
# **对交易的意义**：文件小，迭代就快。更改阈值或添加风险过滤条件都无需重新上传预测。

# %% [markdown]
# <a id="3-the-lean-algorithm"></a>
#
# ## 3. LEAN 算法
#
# 算法文件刻意写得很短。所有特征工程和模型推理都已在研究阶段由我们的流水线完成。算法只需读取预测并执行再平衡。
#
# [QuantConnect 示例项目](https://www.quantconnect.cloud/backtest/37075c225715df9ef4477dc748b1cbf7/?theme=darkly) 实际采用的就是这种模式。

# %% [markdown]
# <a id="custom-universe-reading-predictions-from-object-store"></a>
#
# ### 自定义标的池：从对象存储读取预测
#
# `PredictionUniverse` 类定义了一个自定义数据源，用于读取我们导出的 JSON。LEAN 按日期将这些数据逐日传入算法。
#
# ```python
# class PredictionUniverse(PythonData):
#     def get_source(self, config, date, is_live_mode):
#         return SubscriptionDataSource(
#             'research-to-backtest-factors.json',
#             SubscriptionTransportMedium.OBJECT_STORE,
#             FileFormat.UNFOLDING_COLLECTION
#         )
#
#     def reader(self, config, line, date, is_live):
#         objects = []
#         for obj in json.loads(line):
#             end_time = datetime.strptime(obj["date"], "%Y-%m-%d")
#             for ticker, prediction in obj['prediction_by_symbol'].items():
#                 stock = PredictionUniverse()
#                 stock.symbol = Symbol.create(
#                     ticker, SecurityType.EQUITY, Market.USA
#                 )
#                 stock.end_time = end_time
#                 stock.value = prediction
#                 objects.append(stock)
#         return BaseDataCollection(
#             objects[-1].end_time, config.symbol, objects
#         )
# ```
#
# `UNFOLDING_COLLECTION` 格式指示 LEAN 每次只传入一个日期的数据，因此算法在回测的每一天都只能看到当时已经可用的数据。

# %% [markdown]
# <a id="algorithm-select-and-rebalance"></a>
#
# ### 算法：选择标的并执行再平衡
#
# 算法订阅预测值为正的资产，并构建等权重投资组合。再平衡频率取自获选部署配置的标签：配置生成的信号预测的是指定交易日数内的收益率，持仓一旦超过这个期限，就意味着在依据已经过期的预测交易。
#
# 下方代码根据这一频率生成，无需在此手写，因此不必在第二处注明预测期，也就避免了两处信息失去同步。预测期本身也由标签推导，原因相同：如果文字说明写的是每月再平衡，案例实际部署的却是预测期为五个交易日的信号，这样的错误不会让笔记本中的任何代码报错。

# %%
ALGORITHM_TEMPLATE = """class PredictionUniverseAlgorithm(QCAlgorithm):
    def initialize(self):
        self.set_start_date(2020, 1, 1)
        self.set_cash(100_000)
        self.settings.seed_initial_prices = True
        self._return_prediction_threshold = {threshold}

        self.universe_settings.resolution = Resolution.DAILY
        self._universe = self.add_universe(
            PredictionUniverse, self._select_assets
        )

        # Rebalance {cadence} to match the {horizon}-session prediction horizon.
        # The universe still streams daily; only the rebalance is throttled.
        self.schedule.on(
            self.date_rules.{date_rule}('SPY'),
            self.time_rules.at(8, 0),
            self._rebalance,
        )

    def _select_assets(self, data):
        return [
            stock.symbol for stock in data
            if stock.value > self._return_prediction_threshold
        ]

    def _rebalance(self):
        symbols = self._universe.selected
        if not symbols:
            return
        targets = [
            PortfolioTarget(symbol, 1 / len(symbols))
            for symbol in symbols
        ]
        self.set_holdings(targets, True)
"""

algorithm_source = ALGORITHM_TEMPLATE.format(
    threshold=PREDICTION_THRESHOLD,
    cadence=rebalance_cadence,
    horizon=horizon_days,
    date_rule=rebalance_date_rule,
)
algorithm_path = EXPORT_PATH.parent / "main.py"
algorithm_path.write_text(algorithm_source)
print(algorithm_source)
# 显示文字：已写入 `{display_path(algorithm_path)}`
print(f"Written to {display_path(algorithm_path)}")

# %% [markdown]
# 算法约有三十行，与预测文件一起交付。阈值、权重分配方式和再平衡频率都在算法中设定，调整其中任何一项都无需改动模型。
#
# 值得注意的是，再平衡频率由所选配置自身的标签推导，无需另行指定。对于预测期为五个交易日的信号，每周执行一次再平衡，以便在下一个信号形成之前平仓。如果在这里把频率写成常量，那么一旦选中了预测期不同的配置，算法仍会按原计划交易，即使交易频率已不再匹配信号，也不会有任何提示。

# %% [markdown]
# <a id="4-running-on-quantconnect"></a>
#
# ## 4. 在 QuantConnect 上运行
#
# <a id="cloud-path-no-local-setup"></a>
#
# ### 云端运行（无需本地配置）
#
# 以下示例项目展示了如何使用预计算预测：
#
# **[查看回测结果](https://www.quantconnect.cloud/backtest/37075c225715df9ef4477dc748b1cbf7/?theme=darkly)**
#
# 使用步骤如下：
# 1. 创建一个免费的 QuantConnect 账户
# 2. 如果账户有访问权限，打开或克隆该项目
# 3. 将预测 JSON 文件上传到对象存储，文件名设为
#    `research-to-backtest-factors.json`（算法读取的文件名）
# 4. 运行回测
#
# 项目中的研究笔记本演示了如何用 QuantConnect 自有的标普 500 数据训练模型并导出预测。上文的导出步骤生成的 JSON 格式相同，因此可以换用自己的预测。
#
# <a id="local-docker-path-optional"></a>
#
# ### 在本地使用 Docker 运行（可选）
#
# QuantConnect 在 [LEAN CLI 指南](https://www.quantconnect.com/docs/v2/lean-cli) 中介绍了其支持的本地工作流程。该命令行工具使用 Docker 初始化项目、运行 LEAN 并收集回测结果。最新的安装和身份验证命令请参阅该指南，对象存储的输入仍使用上文导出的文件。

# %% [markdown]
# <a id="5-prediction-signal-analysis"></a>
#
# ## 5. 预测信号分析
#
# 部署前，先检查预测值的分布是否合理。

# %%
# 分析已导出的预测
positive = predictions.filter(pl.col("prediction") > PREDICTION_THRESHOLD)
negative = predictions.filter(pl.col("prediction") <= PREDICTION_THRESHOLD)

# 显示文字：预测值分布：
print("Prediction Distribution:")
# 显示文字：总数：    `{len(predictions):,}`
print(f"  Total:    {len(predictions):,}")
print(f"  Long:     {len(positive):,} ({100 * len(positive) / len(predictions):.1f}%)")
print(f"  Excluded: {len(negative):,} ({100 * len(negative) / len(predictions):.1f}%)")
# 显示文字：均值：     `{predictions['prediction'].mean():.4f}`
print(f"  Mean:     {predictions['prediction'].mean():.4f}")
print(f"  Std:      {predictions['prediction'].std():.4f}")

# 计算每日平均持仓标的数
portfolio_sizes = (
    predictions.filter(pl.col("prediction") > PREDICTION_THRESHOLD)
    .group_by("timestamp")
    .agg(pl.col("symbol").count().alias("n_holdings"))
)

# 显示文字：持仓标的数（等权重，阈值=`{PREDICTION_THRESHOLD}`）：
print(f"\nPortfolio Size (equal-weight, threshold={PREDICTION_THRESHOLD}):")
# 显示文字：均值：   每日持有 `{portfolio_sizes['n_holdings'].mean():.1f}` 个标的
print(f"  Mean:   {portfolio_sizes['n_holdings'].mean():.1f} holdings/day")
print(f"  Min:    {portfolio_sizes['n_holdings'].min()}")
print(f"  Max:    {portfolio_sizes['n_holdings'].max()}")

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.hist(
    predictions["prediction"].to_numpy(),
    bins=50,
    color=COLORS["blue"],
    edgecolor=COLORS["silver"],
    linewidth=0.4,
)
# 显示文字：做多阈值
ax.axvline(PREDICTION_THRESHOLD, color=COLORS["amber"], linewidth=1.5, label="Long threshold")
# 显示文字：`{horizon_days}` 日预测收益率
# 显示文字：预测数量
ax.set(xlabel=f"Predicted {horizon_days}-day return", ylabel="Prediction count")
ax.legend(frameon=False)
# 显示文字：大多数预测收益率接近零
# 显示文字：ETF 留出集预测值，预测期取自获选部署配置，竖线表示做多阈值
add_message_title(
    ax,
    "Most predicted returns sit close to zero",
    subtitle="ETF holdout predictions at the promoted configuration's horizon; the vertical "
    "line is the long threshold",
)
# 显示文字：直方图展示了 `{len(predictions):,}` 个收益率预测值，预测期为 `{horizon_days}` 个交易日。预测值集中在零附近，分布大致对称。竖线标示做多阈值 `{PREDICTION_THRESHOLD:g}`。其中有 `{len(positive):,}` 个预测值高于该阈值。
show_with_alt(
    fig,
    f"Histogram of {len(predictions):,} predicted {horizon_days}-session returns, concentrated "
    f"near zero and roughly symmetric, with a vertical line at the long threshold of "
    f"{PREDICTION_THRESHOLD:g}. {len(positive):,} of them fall above it.",
)

# %%
portfolio_sizes = portfolio_sizes.sort("timestamp")
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.plot(
    portfolio_sizes["timestamp"].to_list(),
    portfolio_sizes["n_holdings"].to_list(),
    color=COLORS["blue"],
    linewidth=1.2,
)
# 显示文字：平均持仓标的数
ax.axhline(
    portfolio_sizes["n_holdings"].mean(),
    color=COLORS["amber"],
    linewidth=1.2,
    linestyle="--",
    label="Mean breadth",
)
# 显示文字：留出集日期
# 显示文字：多头头寸数
ax.set(xlabel="Holdout date", ylabel="Long positions")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.tick_params(axis="x", labelrotation=30)
for label in ax.get_xticklabels():
    label.set_horizontalalignment("right")
ax.legend(frameon=False)
# 显示文字：持仓标的数逐日波动，每天有多少标的入选取决于阈值
# 显示文字：每日预测值高于做多阈值的 ETF 数量
add_message_title(
    ax,
    "Breadth swings day to day, and the threshold is what decides it",
    subtitle="Daily count of ETF predictions above the long threshold",
)
# 显示文字：折线图展示了留出窗口内每日预测值为正的标的数，介于 `{portfolio_sizes['n_holdings'].min()}` 至 `{portfolio_sizes['n_holdings'].max()}` 个之间。虚线标示均值 `{portfolio_sizes['n_holdings'].mean():.1f}`。
show_with_alt(
    fig,
    "Line chart of the daily count of positive predictions across the holdout window, ranging "
    f"between {portfolio_sizes['n_holdings'].min()} and "
    f"{portfolio_sizes['n_holdings'].max()} names against a dashed line at the mean of "
    f"{portfolio_sizes['n_holdings'].mean():.1f}.",
)

# %% [markdown]
# 这两幅图说明的是同一点。直方图展示模型输出，折线图展示据此构建的投资组合，连接两者的只有阈值。提高阈值，第二幅图中的持仓数就会下降，大多数日期只剩少数几个标的。降低阈值，投资组合就会接近覆盖整个标的池。
#
# 这正是预计算预测模式实现的分工。阈值属于投资组合构建决策，由平台上读者可直接查看的代码设定。调整阈值时，用的始终是同一份预测文件。如果在模型内部设定阈值，每调整一次就得重新训练模型。

# %% [markdown]
# <a id="6-two-deployment-workflows-compared"></a>
#
# ## 6. 两种部署流程的比较
#
# 预计算预测是部署机器学习策略的两种方式之一。选择哪一种，取决于预测更新的频率，以及投资组合规则需要以多快的速度迭代。
#
# | 比较维度 | 预计算预测 | 算法内推理 |
# |--------|----------------------|------------------|
# | **流水线** | 离线训练，导出 JSON，再读取预测 | 离线训练，序列化模型，再调用 `predict()` |
# | **迭代速度** | 更改阈值或权重时可复用已固定的评分 | 阈值或权重只需在算法中调整，更改模型则需重新推理 |
# | **预测时效性** | 导出时即固定 | 始终使用最新预测 |
# | **可复现性** | 输入稳定：在有版本记录的引擎规则下使用同一份 JSON | 取决于模型和运行环境的版本 |
# | **最适用的场景** | 投资组合规则实验、滚动前推分析 | 使用流式数据的实盘交易 |
# | **本书的流水线** | 完成第 7-15 章的流程，导出预测，再运行第 25 章的 QC 笔记本 | 将模型序列化，并在 `Initialize()` 中加载 |
#
# 两种流程都可行。本书的流水线本身就会生成预计算预测（模型、标签和数据折的每种组合各运行一次），因此回测时采用导出方式更省事。对于实盘交易，QuantConnect 的[机器学习文档](https://www.quantconnect.com/docs/v2/writing-algorithms/machine-learning/key-concepts)
# 介绍了如何用序列化模型在算法内执行推理。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# 本笔记本演示了如何通过导出预测，连接本书的机器学习流水线与 QuantConnect 的 LEAN 引擎：
#
# 1. **加载** ETF 留出集预测，所用注册库由上文打印的哈希值精确标识，预测条数见输出
# 2. **导出**为与 QC 兼容的 JSON（对象存储格式）
# 3. **展示**读取预测的 LEAN 算法，代码约 30 行
# 4. **给出** QuantConnect Cloud 示例项目的链接
# 5. **比较**预计算预测与算法内推理两种部署流程
#
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **职责分离**：机器学习流水线（第 7–15 章）生成预测，部署平台（QuantConnect 或自托管平台）负责投资组合构建和交易执行。修改一方无需改动另一方。
# 2. **预计算预测支持快速迭代**：由于成本高昂的模型训练已经完成，测试不同的阈值、头寸限额或再平衡规则只需几秒钟。
# 3. **选择平台是一项基础设施决策**：QuantConnect 提供数据、交易执行和托管服务，自托管方案（`unified_framework_demo`、`ml4t-backtest`）则提供灵活性。预测格式可在两者之间通用。
#
# **下一步**：自托管方案参见 `unified_framework_demo` 和 `etfs_deployment_loop`，系统化的一致性测试参见 `pipeline_verification`。

# %%
registry_hash_final = hashlib.sha256(registry_path.read_bytes()).hexdigest()
assert registry_hash_final == registry_hash_before
# 显示文字：导出和分析后，注册库未发生变化：`{registry_hash_final}`
print(f"Registry unchanged after export and analysis: {registry_hash_final}")
