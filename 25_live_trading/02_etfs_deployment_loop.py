# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="etfs-deployment-loop"></a>
#
# # ETF 部署循环
#
# **Docker 镜像**：`ml4t`
#
# **书中对应章节**：第 25 章第 25.7 节（运行准备）
#
# 本笔记本是本章演示端到端部署循环的核心示例。书中其他部分都使用截至 2025-12-31 的冻结数据进行训练、评估和回测，只有本笔记本会将数据延伸到该日期之后。实盘部署必须刷新输入数据，用扩充后的历史数据重新拟合模型，对最近一个计划调仓日的横截面做出预测，并备好模拟交易订单。整个循环分七步：
#
# 1. **刷新** ETF K 线，通过 `ml4t-data` 的 `ETFDataManager.update()` 将数据更新到最近可获取的日期。
# 2. **重新计算**扩充后面板上的金融特征。
# 3. **重新训练**岭回归模型，采用案例研究确定的正则化强度，仅使用金融特征子集。
# 4. **持久化**部署产物，将其写入 `25_live_trading/output/etfs_deployment/`。
# 5. **预测**实盘窗口内的各个横截面。
# 6. **回放**实盘窗口，通过 `ml4t.backtest.Engine` 生成离线参考信号记录，即确定性历史回放本会生成的交易记录。
# 7. **备好**最近一个计划调仓日排名前 K 的一篮子标的，供已显式启用下单的 Alpaca 模拟交易会话使用，再将横截面、离线记录和各标的的执行情况保存为本次运行的 JSON 文件。
#
# **重要说明。** 本笔记本用于部署工程演练，不构成投资建议。提供 Alpaca 模拟交易凭据、刷新后的输入数据已是最新且显式启用下单时，笔记本可以通过 Alpaca 模拟交易会话提交计划中的一篮子订单。默认执行方式是对照参考信号记录进行离线演练。
#
# **相关章节**
# - 第 6 章：ETF 策略研究（案例设置）
# - 第 8 章：金融特征工程
# - 第 11 章：基于表格特征的线性模型
# - 第 25.3 节：接入 Alpaca
# - 第 25.6 节：通过验证流水线确保技术一致性
# - 第 26 章：周期性模型服务与监控
#
# **学习目标**
# - 使用真实 ETF 数据运行完整的重新训练和部署循环，全程不使用模拟组件。
# - 将部署产物与研究注册库中的运行记录分开保存。
# - 为 Alpaca 股票模拟交易备好一篮子标的，并将拟提交的篮子与 `ml4t.backtest.Engine` 生成的离线参考信号记录核对。
#
# **前提条件**
# - ETF 数据已下载到 `ML4T_DATA_PATH/etfs/market`。
# - `ML4T_DATA_PATH/macro` 下已有 FRED 宏观数据（用于构建收益率曲线状态特征）。
# - 已有 ETF 案例研究的远期收益率标签 Parquet 文件和注册库，默认路径分别为 `case_studies/etfs/labels/fwd_ret_21d.parquet` 和 `case_studies/etfs/run_log/registry.db`。
# - `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` 中已设置 Alpaca 模拟交易凭据（可在 <https://app.alpaca.markets/paper> 免费获取）。

# %%
# 中文说明
# 刷新数据，重新拟合模型，生成预测，备好一篮子模拟交易订单，并保存审计记录。
"""Refresh, refit, predict, stage a paper basket, and persist its audit record."""

import json
import logging
import os
import pickle
import sqlite3
import warnings
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from _etfs_features import build_yield_curve, compute_financial_features, feature_columns
from async_utils import run_async
from ml4t.backtest import (
    BacktestConfig,
    DataFeed,
    Engine,
    ExecutionMode,
    OrderSide,
    OrderStatus,
    Strategy,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from data import load_etfs, load_macro
from utils.paths import display_path, get_case_study_dir, get_output_dir, registry_readonly_uri
from utils.style import COLORS, add_message_title, show_with_alt

# 一旦已有日志处理器，basicConfig 就不起作用，而导入特征库时便会安装一个处理器。
# 如果在这里配置根日志记录器，就会同时挂载两个处理器，每行日志都会输出两次。
# 因此为本笔记本单独配置日志记录器和处理器，保留根日志记录器的原有配置。
logger = logging.getLogger("etfs_deployment")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(_handler)
for _noisy in ("ml4t", "mlquant", "mlquant.features"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# %% tags=["parameters"]
EXPECTED_RIDGE_CONFIG = "ridge_a1000000.0"  # 设为 None 时仅报告注册库选出的配置，不做断言检查
PRIMARY_LABEL = "fwd_ret_21d"
LIVE_WINDOW_START = "2025-01-01"  # 从该日期起，各横截面的预测均视为“实盘”预测
FORWARD_HORIZON_DAYS = 21  # fwd_ret_21d 标签的预测期限（交易日）
TOP_K = 5
CASH_BUFFER = 0.02  # 账户中预留不分配的资金比例，以便在下一根 K 线成交时有足够资金
REBALANCE_EVERY_N_DAYS = 21  # 与标签的预测期限一致
INITIAL_CASH = 100_000.0
COMMISSION_RATE = 0.0005
NOTIONAL_PER_LEG_USD = 5_000.0  # 实盘提交环节中每笔模拟订单的名义金额
SUBMIT_PAPER_ORDERS = False  # 须显式启用下单，默认进行离线演练
REFRESH_DATA = False  # 若为 True，则调用 ml4t-data 的更新功能获取 2025-12-31 之后的 K 线

# %% [markdown]
# <a id="1-refresh-data"></a>
#
# ## 1. 刷新数据
#
# 部署循环的第一步是更新本地 ETF 面板。`ml4t.data.etfs.ETFDataManager.update()` 读取现有的 Hive 分区 Parquet 文件，找出每个标的已有数据的最后日期，再从 Yahoo 仅获取该日期之后缺失的数据。本书附带的数据截至 2025-12-31，只有本笔记本有意使用该日期之后的数据。
#
# 当 `REFRESH_DATA=False` 时，会跳过这一步，直接使用现有面板。这样便可用书中的冻结数据复现笔记本后续部分的结果。

# %%
if REFRESH_DATA:
    from datetime import date

    from ml4t.data.etfs import ETFDataManager

    config_path = Path("data/etfs/market/config.yaml")
    manager = ETFDataManager.from_config(config_path)
    manager.config.storage_path = Path(os.environ["ML4T_DATA_PATH"]) / "etfs" / "market"
    manager.config.end = date.today().isoformat()
    update_stats = manager.update()
    manager._regenerate_combined()
    new_rows = sum(update_stats.values())
    # 显示文字：ml4t-data 更新：新增 `{new_rows:,}` 行，涉及 `{sum((1 for v in update_stats.values() if v))}` 个标的
    print(
        f"ml4t-data update: {new_rows:,} new rows across {sum(1 for v in update_stats.values() if v)} symbols"
    )
else:
    # 显示文字：已跳过数据刷新（REFRESH_DATA=False），使用现有的 2025-12-31 面板
    print("Data refresh skipped (REFRESH_DATA=False); using existing 2025-12-31 panel")

# %% [markdown]
# <a id="2-load-inputs-and-compute-features"></a>
#
# ## 2. 加载输入数据并计算特征
#
# 仅计算金融特征的流水线位于本笔记本同一目录下的 `_etfs_features.py` 中。它依次调用与案例研究相同的 `compute_*` 函数，略去基于模型的特征计算流程（HMM 市场状态、GARCH），返回一张可直接用于训练的面板。基于模型的特征会使特征列增加约 10 列，代价是每次重新训练时都要为每个标的重新拟合一个 HMM 和一个 GARCH 模型。部署时选择稍弱的特征集，换取重新拟合时间从几分钟缩短到几秒钟。

# %%
prices = (
    load_etfs()
    .select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    .sort(["symbol", "timestamp"])
)
# 显示文字：价格：`{len(prices):,}` 行 x `{prices['symbol'].n_unique()}` 个标的，`{prices['timestamp'].min()}` 至 `{prices['timestamp'].max()}`
print(
    f"Prices: {len(prices):,} rows x {prices['symbol'].n_unique()} symbols, "
    f"{prices['timestamp'].min()} to {prices['timestamp'].max()}"
)

yield_curve = build_yield_curve(load_macro())
# 显示文字：收益率曲线数据框：`{len(yield_curve):,}` 行
print(f"Yield-curve frame: {len(yield_curve):,} rows")

# %%
features = compute_financial_features(prices, yield_curve)
fc = feature_columns(features)
# 显示文字：特征：`{features.shape}`，共 `{len(fc)}` 个特征列
print(f"Features: {features.shape}, {len(fc)} feature columns")

# %% [markdown]
# <a id="3-build-training-matrix-and-refit"></a>
#
# ## 3. 构建训练矩阵并重新拟合
#
# 训练时，以 `(timestamp, symbol)` 为连接键，将特征与案例研究的 `fwd_ret_21d` 标签 Parquet 文件连接。标签的预测期限为 21 个交易日，因此最后一条训练记录比最新的特征记录早 21 个交易日。实盘窗口内的记录只有特征，没有标签，仅用于预测。
#
# 部署时在**扩充后的完整面板上只拟合一次岭回归模型**，不进行滚动前推交叉验证、逐折缩放或超参数搜索。正则化强度取自案例研究，无须在此搜索。由此，*研究产物*（存入注册库、经交叉验证评估并报告 IC）与*部署产物*（使用全部历史数据拟合一次，保存到受管路径）得以区分。
#
# <a id="where-the-regularisation-strength-comes-from"></a>
#
# ### 正则化强度的来源
#
# 如果把借用的超参数直接作为数值写在参数单元格里，就无从核验：下一轮搜索可能会改变注册库中的领先配置，而这里却察觉不到。下面的单元格查询注册库，找出该标签在验证集上 IC 最高的岭回归配置，从该次运行最终采用的配置中读取 alpha，并对照 `EXPECTED_RIDGE_CONFIG` 核验配置。若有意重新运行案例研究的参数搜索，应将这个固定值设为 `None`，这样只报告注册库选出的配置，不做断言检查。
#
# 这里固定的是**配置**，不是某次训练的哈希值。即使选中的配置相同，重新拟合也会产生新的哈希值。如果固定哈希值，配置毫无变化的运行也会触发断言。
#
# `registry_readonly_uri` 以 `mode=ro` 打开注册库，且仅在数据库确实不可变时才加上 `immutable=1`。运行中的注册库是 WAL 数据库，参数搜索任务会并发写入。以不可变模式打开的连接会忽略 -wal 文件，只读取尚未纳入 WAL 更新的主文件，因此这里可能显示过时的领先配置，甚至看起来像是某张表不存在。下载的产物包则是另一种情况：其目录树保持只读，WAL 读取器只有借助这个标志才能打开文件。

# %%
etfs_dir = get_case_study_dir("etfs")
labels_path = etfs_dir / "labels" / f"{PRIMARY_LABEL}.parquet"
registry_path = etfs_dir / "run_log" / "registry.db"
registry_uri = registry_readonly_uri(registry_path)
with sqlite3.connect(registry_uri, uri=True) as conn:
    winner = conn.execute(
        """SELECT tr.config_name, tr.spec_json, pm.ic_mean
           FROM training_runs tr
           JOIN prediction_sets ps ON ps.training_hash = tr.training_hash
           JOIN prediction_metrics pm ON pm.prediction_hash = ps.prediction_hash
           WHERE tr.family = 'linear'
             AND tr.label = ?
             AND tr.config_name LIKE 'ridge_%'
             AND ps.split = 'validation'
           ORDER BY pm.ic_mean DESC
           LIMIT 1""",
        (PRIMARY_LABEL,),
    ).fetchone()
if winner is None:
    raise RuntimeError(
        f"The ETFs registry holds no validated Ridge run for {PRIMARY_LABEL}; "
        "the case study's linear stage has to run before this notebook can borrow from it."
    )
SOURCE_CONFIG, source_spec_json, source_ic = winner
source_spec = json.loads(source_spec_json)

# 同一搜索配置的所有折都使用同一个 alpha 拟合。如果集合中有多个值，
# 就说明该配置名不再唯一对应一个正则化强度。
fold_alphas = {
    params["alpha"]
    for params in source_spec["computation"]["model"]["effective_params_by_fold"].values()
}
if len(fold_alphas) != 1:
    raise RuntimeError(f"{SOURCE_CONFIG} was fitted at more than one alpha: {sorted(fold_alphas)}")
RIDGE_ALPHA = float(fold_alphas.pop())

# 源运行读取的产物表明它实际使用了哪些特征集。“label”是预测目标，
# 不属于特征族。
SOURCE_FEATURE_SETS = sorted(set(source_spec["computation"]["feature_artifacts"]) - {"label"})

# `_etfs_features.compute_financial_features` 构建的正是金融特征族，因此这里指明的是
# 上文拟合实际使用的特征，而非重述原先的打算。
DEPLOYED_FEATURE_SETS = ["financial"]

assert EXPECTED_RIDGE_CONFIG in (None, SOURCE_CONFIG), (
    f"The registry now leads with {SOURCE_CONFIG}, not {EXPECTED_RIDGE_CONFIG}. "
    "Re-pin deliberately rather than following the leader silently."
)
# 显示文字：注册库中验证集 IC 最高的配置：`{SOURCE_CONFIG}`  （IC `{source_ic:.4f}`）
print(f"Registry leader on validation IC: {SOURCE_CONFIG}  (IC {source_ic:.4f})")
# 显示文字：alpha：        `{RIDGE_ALPHA:g}`
print(f"  alpha:        {RIDGE_ALPHA:g}")
# 显示文字：调参所用特征集：     `{SOURCE_FEATURE_SETS}`
print(f"  tuned on:     {SOURCE_FEATURE_SETS}")
# 显示文字：部署所用特征集：  `{DEPLOYED_FEATURE_SETS}`
print(f"  deployed on:  {DEPLOYED_FEATURE_SETS}")
dropped_feature_sets = sorted(set(SOURCE_FEATURE_SETS) - set(DEPLOYED_FEATURE_SETS))
# 显示文字：此处舍弃的特征集： `{dropped_feature_sets or 'none'}`
print(f"  dropped here: {dropped_feature_sets or 'none'}")

# %% [markdown]
# 运行时列出的所有舍弃项，就是迁移这项配置的代价。本笔记本仅用金融特征族拟合，因为部署时不打算在每次数据更新后都为每个标的重新拟合 HMM 和 GARCH 模型，而借用的配置当初是在哪些特征族上调优的，要以注册库的记录为准。针对一组特征选出的 alpha 并未针对另一组特征调优。因此，只要舍弃列表非空，下面的数值就只是从研究阶段沿用的起点，并非为此处实际拟合的模型调优后的值。本笔记本没有重新确定这个值。若部署时需要重新确定，就应当在部署所用的特征集上进行参数搜索。

# %%
labels = pl.read_parquet(labels_path)
panel = features.join(labels, on=["timestamp", "symbol"], how="inner")
# 显示文字：连接后的面板：`{len(panel):,}` 行，涵盖 `{panel['symbol'].n_unique()}` 个标的
print(f"Joined panel: {len(panel):,} rows over {panel['symbol'].n_unique()} symbols")

# %% [markdown]
# <a id="lookahead-guard"></a>
#
# ### 防止前视偏差
#
# 时间戳 `t` 处的 `fwd_ret_21d` 要用到未来 `t + 21 trading days` 时的价格。如果训练截止于 `t = LIVE_WINDOW_START - 1 day`，那么最后 21 个训练交易日的标签就用到了实盘窗口内的价格，而这些正是接下来要据以检验预测的价格。为确保训练严格先于实盘窗口，训练掩码将截止日期设为 `LABEL_AVAILABLE_AS_OF`，即远期标签能在 `LIVE_WINDOW_START` 之前兑现的最后一个交易日。

# %%
trading_days = panel.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
live_start_date = pl.Series([LIVE_WINDOW_START]).str.to_date()[0]
days_before_live = [d for d in trading_days if d < live_start_date]
if len(days_before_live) <= FORWARD_HORIZON_DAYS:
    raise ValueError(
        f"Panel has only {len(days_before_live)} trading days before LIVE_WINDOW_START "
        f"({LIVE_WINDOW_START}); cannot guarantee {FORWARD_HORIZON_DAYS}-day horizon margin."
    )
LABEL_AVAILABLE_AS_OF = days_before_live[-FORWARD_HORIZON_DAYS - 1]
FEATURE_CUTOFF_DATE = days_before_live[-1]
# 显示文字：特征截止日期：        `{FEATURE_CUTOFF_DATE}`
# 标签已可用的最后样本日期： `{LABEL_AVAILABLE_AS_OF}`  （比 `{LIVE_WINDOW_START}` 早 `{FORWARD_HORIZON_DAYS}` 个交易日）
print(
    f"Feature cutoff:        {FEATURE_CUTOFF_DATE}\n"
    f"Label available as of: {LABEL_AVAILABLE_AS_OF}  "
    f"({FORWARD_HORIZON_DAYS} trading days before {LIVE_WINDOW_START})"
)

# %%
train_mask = pl.col("timestamp") <= pl.lit(LABEL_AVAILABLE_AS_OF)
training = panel.filter(train_mask).drop_nulls(subset=[PRIMARY_LABEL])
assert training["timestamp"].max() <= LABEL_AVAILABLE_AS_OF
X_train = training.select(fc).to_numpy()
y_train = training[PRIMARY_LABEL].to_numpy()

imputer = SimpleImputer(strategy="median").fit(X_train)
scaler = StandardScaler().fit(imputer.transform(X_train))
model = Ridge(alpha=RIDGE_ALPHA).fit(scaler.transform(imputer.transform(X_train)), y_train)

# 显示文字：训练行数：`{len(X_train):,}` | 特征数：`{len(fc)}` | α = `{RIDGE_ALPHA:g}`
print(f"Training rows: {len(X_train):,} | features: {len(fc)} | α = {RIDGE_ALPHA:g}")
# 显示文字：系数 L2 范数：`{np.linalg.norm(model.coef_):.4f}`  截距：`{model.intercept_:.6f}`
print(f"Coefficient L2 norm: {np.linalg.norm(model.coef_):.4f}  intercept: {model.intercept_:.6f}")

# %% [markdown]
# <a id="4-persist-the-deployment-artefact"></a>
#
# ## 4. 持久化部署产物
#
# 部署产物写入本章专用的路径，以免混入案例研究的研究注册库。每次运行都会记录所用数据的日期范围、训练时间戳、源案例研究的配置以及特征列的顺序。列顺序是接口约定的一部分，因为预测时按列的位置对齐特征。

# %%
ARTIFACT_DIR = get_output_dir(25, "etfs_deployment")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR = ARTIFACT_DIR / "runs"
RUNS_DIR.mkdir(exist_ok=True)

with open(ARTIFACT_DIR / "model.pkl", "wb") as f:
    pickle.dump(model, f)
with open(ARTIFACT_DIR / "imputer.pkl", "wb") as f:
    pickle.dump(imputer, f)
with open(ARTIFACT_DIR / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open(ARTIFACT_DIR / "feature_columns.json", "w") as f:
    json.dump(fc, f, indent=2)

training_metadata = {
    "trained_at": datetime.now(UTC).isoformat(),
    "data_range": {
        "start": str(training["timestamp"].min()),
        "end": str(training["timestamp"].max()),
    },
    "feature_cutoff_date": str(FEATURE_CUTOFF_DATE),
    "label_available_as_of": str(LABEL_AVAILABLE_AS_OF),
    "forward_horizon_days": FORWARD_HORIZON_DAYS,
    "live_window_start": LIVE_WINDOW_START,
    "n_train_rows": int(len(X_train)),
    "n_features": len(fc),
    "label": PRIMARY_LABEL,
    "model_class": "sklearn.linear_model.Ridge",
    "ridge_alpha": RIDGE_ALPHA,
    "source_case_study": "etfs",
    "source_config_name": SOURCE_CONFIG,
    "source_config_feature_sets": SOURCE_FEATURE_SETS,  # 调优 alpha 时使用的特征集
    "deployed_feature_sets": DEPLOYED_FEATURE_SETS,  # 本次拟合使用的特征集
    "intercept": float(model.intercept_),
    "coef_l2_norm": float(np.linalg.norm(model.coef_)),
}
with open(ARTIFACT_DIR / "training_metadata.json", "w") as f:
    json.dump(training_metadata, f, indent=2)

# 显示文字：产物已写入 `{display_path(ARTIFACT_DIR)}`
print(f"Artefact written to {display_path(ARTIFACT_DIR)}")

# %% [markdown]
# <a id="5-predict-the-live-window"></a>
#
# ## 5. 对实盘窗口进行预测
#
# 预测覆盖从 `LIVE_WINDOW_START` 起的每个横截面。特征全部为空的行会被删除，其余空值由已保存的缺失值填补器处理。两个下游流程使用同一份预测记录：一是用 `Engine` 进行离线回放（§7），二是准备向 Alpaca 模拟账户提交订单（§8）。因此，两者的行为差异都可追溯到成交时点或券商端的细节，而非模型输出。

# %%
live_mask = pl.col("timestamp") >= pl.lit(LIVE_WINDOW_START).str.to_date()
# 只删除所有特征均为空的行（无信号）。若仅有少数列因预热尚未完成而缺值，
# 则由已保存的 SimpleImputer 用中位数填补，
# 与上述训练流程一致。
live_panel = features.filter(live_mask).select(["timestamp", "symbol", *fc])
live_panel = live_panel.filter(~pl.all_horizontal([pl.col(c).is_null() for c in fc]))
X_live = live_panel.select(fc).to_numpy()
preds = model.predict(scaler.transform(imputer.transform(X_live)))
predictions = live_panel.select(["timestamp", "symbol"]).with_columns(pl.Series("score", preds))
# 实盘窗口必须覆盖到特征面板的末尾。预测记录若提前结束，部署系统就会在不知情的情况下对过时的横截面评分。
# 如果用 `predictions` 自身作对照，就等于拿数据框与它自身一列的副本比较，
# 这样的检查永远不会失败。
assert predictions["timestamp"].max() == features["timestamp"].max(), (
    f"Predictions stop at {predictions['timestamp'].max()} but features run to "
    f"{features['timestamp'].max()}; the newest cross-section carries no score."
)
# 显示文字：实盘窗口预测：`{len(predictions):,}` 行，涵盖 `{predictions['timestamp'].n_unique()}` 个日期
print(
    f"Predictions over live window: {len(predictions):,} rows on {predictions['timestamp'].n_unique()} dates"
)

# %% [markdown]
# <a id="6-build-the-cross-sectional-strategy"></a>
#
# ## 6. 构建横截面策略
#
# 部署策略等权持有预测收益率排名前 `TOP_K` 的 ETF，每隔 `REBALANCE_EVERY_N_DAYS` 个交易日调仓一次。`on_data` 接口与本章其他策略完全相同：接收 K 线字典，按当前时间戳查询预测数据框，计算目标权重，然后发送订单。
#
# 确定头寸规模时，以券商账户的当前价值为基准，而非以 `INITIAL_CASH` 为基准。这样，随着盈亏累积，杠杆仍能保持恒定。实际分配的资金略低于账户总值。预留 `CASH_BUFFER` 是因为下单数量按当前 K 线的收盘价计算，订单却要到下一根 K 线才成交。如果价格隔夜向不利方向变动，再加上佣金，账户就可能无力买下按全部资金配置的篮子，此时券商会拒绝最后一笔订单，而不会缩量成交。百分之二的余量是根据这个窗口测得的，并无保证：如果篮子的价格隔夜跳高约百分之二，资金就又不够了。下面会检查各笔订单的处理结果，遇到这种情况便停止运行，以免篮子少了标的却无人察觉。


# %%
# 合规检查：跳过 cell_size - 由一个 Strategy 将预测、券商和信号日志关联起来
class CrossSectionalRidgeStrategy(Strategy):
    # 中文说明
    # 根据已保存的岭回归预测构建排名前 K 的等权篮子。
    """Top-K equal-weight basket from the persisted Ridge predictions."""

    def __init__(
        self,
        predictions: pl.DataFrame,
        top_k: int,
        rebalance_every: int,
        symbols: list[str],
        cash_buffer: float,
    ):
        self.predictions = predictions
        self.top_k = top_k
        self.rebalance_every = rebalance_every
        self.symbols = symbols
        self.cash_buffer = cash_buffer
        self._bars_seen = 0
        self.signal_log: list[dict] = []
        self.rebalance_log: list[dict] = []

    def on_start(self, broker):
        self._bars_seen = 0
        self.signal_log = []
        self.rebalance_log = []

    def on_data(self, timestamp, data, context, broker):
        self._bars_seen += 1
        if (self._bars_seen - 1) % self.rebalance_every != 0:
            return

        ts = timestamp.date() if hasattr(timestamp, "date") else timestamp
        ts = pl.lit(ts).cast(pl.Date)
        scores = self.predictions.filter(pl.col("timestamp") == ts).sort("score", descending=True)
        if len(scores) == 0:
            return

        targets = scores.head(self.top_k)["symbol"].to_list()
        target_set = set(targets)
        self.rebalance_log.append({"timestamp": timestamp, "targets": targets})
        prices = {s: data[s]["close"] for s in self.symbols if s in data}

        account_value = broker.get_account_value() * (1.0 - self.cash_buffer)

        for symbol in self.symbols:
            position = broker.get_position(symbol)
            qty = float(position.quantity) if position is not None else 0.0

            if symbol in target_set:
                # 若已持有的标的在本期没有 K 线，则在数据缺口期间继续持有，
                # 不要把数据缺失当作离场信号。
                if symbol not in prices:
                    continue
                weight = 1.0 / self.top_k
                cash_value = account_value * weight
                target_qty = round(cash_value / prices[symbol])
            else:
                target_qty = 0.0

            delta = target_qty - qty
            if abs(delta) < 1:
                continue

            side = OrderSide.BUY if delta > 0 else OrderSide.SELL
            broker.submit_order(symbol, abs(int(delta)), side=side)
            self.signal_log.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "side": side.value,
                    "delta": int(delta),
                    "target_qty": int(target_qty),
                    "score": float(scores.filter(pl.col("symbol") == symbol)["score"][0])
                    if symbol in target_set
                    else None,
                }
            )

    def on_end(self, broker):
        pass


# %% [markdown]
# <a id="7-offline-reference-tape-through-ml4tbacktestengine"></a>
#
# ## 7. 使用 `ml4t.backtest.Engine` 生成离线参考记录
#
# 通过 `ml4t.backtest.Engine` 以 `NEXT_BAR` 执行模式回放实盘窗口，便可生成离线参考信号记录。如果部署循环从 `LIVE_WINDOW_START` 起一直到最近有数据的日期都逐日实盘运行，这份记录就对应于期间本会执行的每次调仓。§9 核对时使用的就是这一确定性的反事实基准。要核对的不是“实盘券商的成交价是否与回测相同”（做不到，因为实盘按当时的市场价格成交），而是“在最近一个调仓日，实盘券商收到的篮子是否与离线回放生成的篮子相同”。

# %%
live_prices = prices.filter(pl.col("timestamp") >= pl.lit(LIVE_WINDOW_START).str.to_date())
backtest_input = live_prices
ALL_SYMBOLS = sorted(predictions["symbol"].unique().to_list())

feed_backtest = DataFeed(prices_df=backtest_input)
strategy_backtest = CrossSectionalRidgeStrategy(
    predictions=predictions,
    top_k=TOP_K,
    rebalance_every=REBALANCE_EVERY_N_DAYS,
    symbols=ALL_SYMBOLS,
    cash_buffer=CASH_BUFFER,
)
engine_backtest = Engine(
    feed=feed_backtest,
    strategy=strategy_backtest,
    config=BacktestConfig(
        initial_cash=INITIAL_CASH,
        execution_mode=ExecutionMode.NEXT_BAR,
        commission_rate=COMMISSION_RATE,
    ),
)
backtest_results = engine_backtest.run()
assert strategy_backtest.rebalance_log, "Offline replay produced no scheduled rebalances"
# 显示文字：回测期末账户价值：$`{backtest_results['final_value']:,.2f}`
print(f"Backtest final value: ${backtest_results['final_value']:,.2f}")
# 显示文字：回测总收益率：`{backtest_results['total_return_pct']:.2f}`%
print(f"Backtest total return: {backtest_results['total_return_pct']:.2f}%")
# 显示文字：回测信号数：`{len(strategy_backtest.signal_log)}`
print(f"Backtest signals: {len(strategy_backtest.signal_log)}")

# %% [markdown]
# 下文将回放结果视为部署策略本会如何交易的确定性记录。因此，只要回放发出的订单被券商拒绝，就不能再这样解读这份记录。实盘执行环节报告的四类情况在这里同样适用：策略记入日志的信号算作拟提交，只有已成交的订单才算作已接受。在引入 `CASH_BUFFER` 之前，以账户全部资金为基准分配各笔订单的规模，曾导致这个窗口内有八笔订单被拒，而笔记本对此没有任何检查。
#
# 最后一根 K 线上仍待成交的订单属于另一种情况，需单独计数。在 `NEXT_BAR` 模式下，引擎在下一根 K 线开始时撮合订单。最后一根 K 线之后已无数据，因此若恰好在窗口最后一天调仓，整篮订单都会保持未成交状态。原因是回放数据已经用尽，并非券商拒单。

# %%
last_bar_ts = engine_backtest.equity_curve[-1][0]
refused, pending_at_end = [], []
for order in engine_backtest.broker.orders:
    if order.status is OrderStatus.FILLED:
        continue
    if order.status is OrderStatus.PENDING and order.created_at == last_bar_ts:
        pending_at_end.append(order)
    else:
        refused.append(order)

# 显示文字：离线订单数：`{len(engine_backtest.broker.orders)}`
print(f"Offline orders: {len(engine_backtest.broker.orders)}")
print(f"  filled:              {len(engine_backtest.broker.fills)}")
# 显示文字：截至期末未成交：`{len(pending_at_end)}`
print(f"  unfilled at the end: {len(pending_at_end)}")
print(f"  refused:             {len(refused)}")
for order in refused[:5]:
    print(f"    {order.asset} {order.side.value} {order.quantity:g}: {order.rejection_reason}")
assert not refused, (
    f"The offline replay did not place the basket it logged: {len(refused)} order(s) refused. "
    "A refused order means the reference tape and the strategy's own signal log disagree, "
    "so the reconciliation below would compare an intended basket against one never held."
)

# %% [markdown]
# <a id="what-the-replay-looks-like-over-the-window"></a>
#
# ### 窗口内的回放表现
#
# 上面的收益率用一个数字概括全年，却掩盖了部署复核时首先要问的两个问题：策略是持续获利，还是收益集中在某一段时间？期间的回撤有多深？一张图就能回答这两个问题，汇总数字却无法回答其中任何一个。
#
# 这里展示的是离线参考记录，并非实盘结果。它反映了确定性回放实盘窗口本会得到的结果，用于与下文实际备好的篮子进行核对。

# %%
equity_dates = [ts for ts, _ in engine_backtest.equity_curve]
equity_values = np.asarray([value for _, value in engine_backtest.equity_curve], dtype=float)
drawdown = equity_values / np.maximum.accumulate(equity_values) - 1.0

fig, axes = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1])
axes[0].plot(equity_dates, equity_values, color=COLORS["blue"], linewidth=1.4)
axes[0].axhline(INITIAL_CASH, color=COLORS["neutral"], linestyle="--", linewidth=1)
# 显示文字：账户价值（美元）
axes[0].set_ylabel("Account value (USD)")
axes[1].fill_between(equity_dates, drawdown * 100, 0, color=COLORS["negative"], alpha=0.35)
# 显示文字：回撤（%）
axes[1].set_ylabel("Drawdown (%)")
# 显示文字：日期
axes[1].set_xlabel("Date")
# 显示文字：实盘窗口内的账户价值与回撤
# 显示文字：回测引擎的确定性回放，非实盘结果
add_message_title(
    axes[0],
    "Account value and drawdown over the live window",
    subtitle="Deterministic replay through the backtest engine, not a live result",
)
# 显示文字：上下两幅图共用实盘窗口的日期轴。上图展示账户价值的变化，虚线标示期初余额，
# 显示文字：期末账户价值高于该线
# 显示文字：期末账户价值低于该线
# 显示文字：。下图用阴影表示账户价值相对此前峰值的回撤。每次创下新高，回撤便归零。最大回撤出现在 `{equity_dates[int(np.argmin(drawdown))]:%B %Y}`。
show_with_alt(
    fig,
    "Two panels sharing a date axis over the live window. The upper panel traces account value "
    "against a dashed line at the starting balance, "
    + ("ending above it" if backtest_results["final_value"] >= INITIAL_CASH else "ending below it")
    + ". The lower panel shades the drawdown from the running peak, which returns to zero at each "
    "new high; its deepest point falls in "
    f"{equity_dates[int(np.argmin(drawdown))]:%B %Y}.",
)

# %% [markdown]
# <a id="8-live-submission-through-alpaca-paper-equities"></a>
#
# ## 8. 通过 Alpaca 股票模拟账户实时提交订单
#
# 执行环节为 Alpaca 股票模拟交易备好**最近一个计划调仓日**的篮子。§7 的离线记录已经显示了部署策略在整个实盘窗口内本会采取的行动。这一步只回答一个更具体的问题：*拟提交的篮子是否与按调仓日程生成的离线参考篮子一致？*
#
# 只有三个条件同时满足才会开启券商会话：数据已刷新、已显式启用下单，并且已提供 Alpaca 模拟交易凭据。默认流程是离线演练，全程不会连接券商。

# %%
ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY")
HAS_ALPACA = bool(ALPACA_API_KEY and ALPACA_SECRET_KEY)
latest_prediction_ts = predictions["timestamp"].max()

# 调仓日期以策略的调仓日志为准，
# 其中也包括因持仓不变而未生成订单的调仓。
latest_rebalance = strategy_backtest.rebalance_log[-1]
deployment_ts = latest_rebalance["timestamp"]
deployment_ts = deployment_ts.date() if hasattr(deployment_ts, "date") else deployment_ts
SUBMISSION_ELIGIBLE = bool(
    HAS_ALPACA and SUBMIT_PAPER_ORDERS and REFRESH_DATA and deployment_ts == latest_prediction_ts
)

if SUBMISSION_ELIGIBLE:
    from ml4t.live.brokers.alpaca import AlpacaBroker

    broker = AlpacaBroker(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        paper=True,
    )
    # 显示文字：已为本次计划调仓启用 Alpaca 模拟交易下单。
    print("Alpaca paper execution armed for the current scheduled rebalance.")
else:
    broker = None
    # 显示文字：当前执行方式为离线演练，不会连接券商。
    print("Execution plane is an offline dry run; no broker connection will be opened.")


# 选择最近一个计划调仓日的横截面，
# 不要在两个调仓日之间任意选取日期。
latest_ts = deployment_ts
latest_cross_section = (
    predictions.filter(pl.col("timestamp") == latest_ts).sort("score", descending=True).head(TOP_K)
)
latest_prices = live_prices.filter(pl.col("timestamp") == latest_ts).select(["symbol", "close"])
basket = latest_cross_section.join(latest_prices, on="symbol", how="left")
# 显示文字：最近一个计划调仓日的横截面：`{latest_ts}`
print(f"Latest scheduled cross-section: {latest_ts}")
# 显示文字：排名前 `{TOP_K}` 的标的篮子：
print(f"Top-{TOP_K} basket:")

# %%
basket

# %% [markdown]
# <a id="submission-routine"></a>
#
# ### 订单提交流程
#
# `submit_basket` 遍历最近一个计划调仓日横截面中排名前 K 的标的，根据 `NOTIONAL_PER_LEG_USD` 计算股数，并将每笔订单作为市价单异步提交。每笔订单有以下状态之一：`submitted`（券商已接受）、`submit_failed`（券商拒单，错误记录在 `error` 中）、`no_ref_price`（该标的缺少参考价格）或 `dry_run`。下游按这些状态分成四类（`intended / attempted / accepted / failed`），以便运行记录按第 26 章监控层要求的粒度反映篮子的执行情况。


# %%
# 合规检查：跳过 cell_size - 在同一个异步循环中向券商提交订单并记录每笔订单的状态
async def submit_basket(rows: list[dict]) -> list[dict]:
    if broker is not None:
        await broker.connect()
    results = []
    try:
        for row in rows:
            sym = row["symbol"]
            ref_price = float(row["close"]) if row.get("close") is not None else 0.0
            record = {
                "symbol": sym,
                "predicted_return": row["score"],
                "ref_price": ref_price,
            }
            if not SUBMISSION_ELIGIBLE:
                record["status"] = "dry_run"
                results.append(record)
                continue
            if ref_price <= 0:
                record["status"] = "no_ref_price"
                results.append(record)
                continue
            qty = max(int(NOTIONAL_PER_LEG_USD // ref_price), 1)
            try:
                order = await broker.submit_order_async(
                    asset=sym,
                    quantity=qty,
                    side=OrderSide.BUY,
                )
                record["status"] = "submitted"
                record["qty"] = qty
                # 在券商客户端的某些状态下，``order.id`` 取 0 是合法的。
                # 使用 ``or`` 会导致此时退回到 ``str(order)``。
                oid = getattr(order, "id", None)
                record["order_id"] = oid if oid is not None else str(order)
            except Exception as exc:
                record["status"] = "submit_failed"
                record["error"] = repr(exc)[:200]
                logger.warning("Alpaca submit failed for %s: %s", sym, exc)
            results.append(record)
    finally:
        if broker is not None:
            await broker.disconnect()
    return results


exec_results = run_async(submit_basket(basket.to_dicts()))

# %% [markdown]
# <a id="four-buckets-not-one-status"></a>
#
# ### 分四类记录，不能只看一种状态
#
# 篮子中每个标的的处理情况需要分四类记录，合并后就会丢失值得监控的信息。**拟提交**包括策略选中的全部标的。**已尝试提交**是其中订单实际送达券商的标的，不包括离线演练或缺少参考价格的标的。**已接受**表示券商确认接单，**失败**表示券商拒单。
#
# 拟提交与已接受之间的差距，正是部署结果悄然偏离研究策略之处。一次运行若拟提交五个标的，而券商只接受三个，实际执行就比原定策略少了两个标的。单看权益曲线无法发现这种差异。

# %%
SUBMIT_ATTEMPTED_STATUSES = {"submitted", "submit_failed"}
intended_basket = sorted(r["symbol"] for r in exec_results)
attempted_basket = sorted(
    r["symbol"] for r in exec_results if r["status"] in SUBMIT_ATTEMPTED_STATUSES
)
accepted_basket = sorted(r["symbol"] for r in exec_results if r["status"] == "submitted")
failed_basket = sorted(r["symbol"] for r in exec_results if r["status"] == "submit_failed")

status_counts: dict[str, int] = {}
for r in exec_results:
    status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
# 显示文字：执行摘要：
print("Execution summary:", dict(sorted(status_counts.items())))
# 显示文字：拟提交=`{len(intended_basket)}` / 已尝试提交=`{len(attempted_basket)}` / 已接受=`{len(accepted_basket)}` / 失败=`{len(failed_basket)}`
print(
    f"intended={len(intended_basket)} / attempted={len(attempted_basket)} / "
    f"accepted={len(accepted_basket)} / failed={len(failed_basket)}"
)

# %%
exec_summary = pl.DataFrame(
    [
        {
            "symbol": r["symbol"],
            "predicted_return": round(r["predicted_return"], 6),
            "status": r["status"],
            "qty": r.get("qty"),
            "order_id": (str(r["order_id"])[:20] if "order_id" in r else None),
            "error": (r["error"][:60] if "error" in r else None),
        }
        for r in exec_results
    ]
)
exec_summary

# %% [markdown]
# <a id="9-reconcile-live-basket-against-offline-reference"></a>
#
# ## 9. 将实盘篮子与离线参考记录核对
#
# §7 的离线参考信号记录通过 `NEXT_BAR` 模式的历史回放，确定性地记录了部署策略在实盘窗口内本会执行的每次调仓。§8 的实时提交流程根据最近一个计划调仓日的横截面（`latest_ts`），重新选出排名前 K 的标的构成篮子。下面将这个拟提交的篮子与策略当天记录的目标篮子核对。
#
# 核对时必须对齐调仓日期：将按计划执行的离线调仓与任意一个交易日的横截面比较，无法检验一致性。策略的调仓日志记录了每次调仓的目标篮子，包括持仓不变、没有生成订单的情况。

# %% [markdown]
# <a id="flattening-the-offline-tape"></a>
#
# ### 将离线记录展平
#
# 策略的信号日志是一个字典列表，每个字典都含有时间戳对象。下文按日期核对篮子，因此将时间戳简化为日期字符串，把日志展平为日期、标的代码、买卖方向和股数变动量。排序后，就能比较同一窗口内的两次运行，无须依赖引擎发出信号时的先后顺序。


# %%
def _normalise(records: list[dict]) -> list[tuple]:
    out = []
    for r in records:
        ts = r["timestamp"]
        ts_key = ts.date().isoformat() if hasattr(ts, "date") else str(ts)[:10]
        out.append((ts_key, r["symbol"], r["side"], int(r["delta"])))
    return sorted(out)


# %%
offline_tape = _normalise(strategy_backtest.signal_log)
# 显示文字：离线参考记录：实盘窗口内共 `{len(offline_tape)}` 个信号
print(f"Offline reference tape: {len(offline_tape)} signals over the live window")

latest_ts_key = latest_ts.date().isoformat() if hasattr(latest_ts, "date") else str(latest_ts)[:10]
live_basket_symbols = intended_basket
last_offline_date = latest_ts_key
last_offline_basket = sorted(latest_rebalance["targets"])
shared = sorted(set(last_offline_basket) & set(live_basket_symbols))
only_offline = sorted(set(last_offline_basket) - set(live_basket_symbols))
only_live = sorted(set(live_basket_symbols) - set(last_offline_basket))
basket_overlap = len(shared) / max(len(last_offline_basket), len(live_basket_symbols), 1)
# 显示文字：核对日期：`{latest_ts_key}`（计划调仓日）
print(f"Reconciliation date: {latest_ts_key} (scheduled rebalance)")
# 显示文字：离线目标篮子：`{last_offline_basket}`
print(f"Offline target basket: {last_offline_basket}")
# 显示文字：为模拟交易备好的篮子：   `{live_basket_symbols}`
print(f"Staged paper basket:   {live_basket_symbols}")
# 显示文字：标的重合情况：`{len(shared)}`/`{max(len(last_offline_basket), len(live_basket_symbols))}`（`{basket_overlap:.0%}`）
print(
    f"Symbol overlap: {len(shared)}/"
    f"{max(len(last_offline_basket), len(live_basket_symbols))} "
    f"({basket_overlap:.0%})"
)
assert not only_offline and not only_live, (
    f"Basket mismatch: only_offline={only_offline}, only_staged={only_live}"
)

# %% [markdown]
# <a id="10-persist-run-metadata"></a>
#
# ## 10. 持久化运行元数据
#
# 部署循环的最后一步是写入运行记录。每条记录都包含第 26 章的监控层持续分析部署情况所需的信息：数据范围、部署产物的位置、最新横截面、离线参考信号记录，以及实盘执行环节中各笔订单的处理结果。

# %%
run_record = {
    "run_started_at": datetime.now(UTC).isoformat(),
    "live_window": {"start": LIVE_WINDOW_START},
    "data_range": training_metadata["data_range"],
    "feature_cutoff_date": str(FEATURE_CUTOFF_DATE),
    "label_available_as_of": str(LABEL_AVAILABLE_AS_OF),
    "forward_horizon_days": FORWARD_HORIZON_DAYS,
    "artefact_dir": display_path(ARTIFACT_DIR),
    "config": {
        "ridge_alpha": RIDGE_ALPHA,
        "top_k": TOP_K,
        "rebalance_every_n_days": REBALANCE_EVERY_N_DAYS,
        "primary_label": PRIMARY_LABEL,
        "notional_per_leg_usd": NOTIONAL_PER_LEG_USD,
    },
    "n_predictions": int(len(predictions)),
    "n_offline_signals": len(offline_tape),
    "backtest_final_value": float(backtest_results["final_value"]),
    "backtest_total_return_pct": float(backtest_results["total_return_pct"]),
    "execution_plane": {
        "venue": "Alpaca paper equities",
        "credentials_present": HAS_ALPACA,
        "submit_enabled": SUBMISSION_ELIGIBLE,
        "mode": "alpaca_paper" if SUBMISSION_ELIGIBLE else "offline_dry_run_replay",
    },
    "latest_cross_section_ts": str(latest_ts),
    "intended_basket": intended_basket,
    "attempted_basket": attempted_basket,
    "accepted_basket": accepted_basket,
    "failed_basket": failed_basket,
    "offline_last_basket": last_offline_basket,
    "offline_last_rebalance_date": last_offline_date,
    "basket_overlap": basket_overlap,
    "execution": exec_results,
}
run_path = RUNS_DIR / f"run_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
with open(run_path, "w") as f:
    json.dump(run_record, f, indent=2, default=str)
# 显示文字：运行元数据：`{display_path(run_path)}`
print(f"Run metadata: {display_path(run_path)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **有 Alpaca 凭据时不使用模拟组件，否则执行环节
#   采用离线回放进行演练。** 两种模式共用同一份
#   预测记录和离线参考记录，只有券商会话
#   不同。
# - **训练的截止点是 `LABEL_AVAILABLE_AS_OF`，而非 `LIVE_WINDOW_START - 1`。**
#   实盘窗口边界处的 `fwd_ret_21d` 标签会用到未来 21 天的价格，
#   而这些价格就在预测窗口内。将训练掩码的截止点设为
#   `LABEL_AVAILABLE_AS_OF`，可确保拟合所用的信息
#   严格限于实盘窗口之前。`feature_cutoff_date` 和
#   `label_available_as_of` 都保存在 `training_metadata.json` 中。
# - **将篮子分为四类（`intended / attempted / accepted / failed`）
#   是第 26 章监控层的接口约定。** 运行记录分别保存各类标的，
#   因此可以直接针对 `failed_basket` 设置告警，无需
#   重新解析每一笔订单的状态。
# - **部署产物与案例研究的研究注册表
#   分开管理。** 部署时沿用研究阶段的超参数，
#   但不沿用训练得到的权重。部署模型在扩展后的面板数据上
#   只拟合一次，不采用案例研究中的
#   滚动前推交叉验证。
# - **只保留金融特征是为了简化运维，
#   但这样做也有代价。** 去掉基于模型的特征族，
#   可将重新拟合的耗时从分钟级缩短到秒级。
#   这也意味着，本笔记本沿用的 alpha 可能是基于
#   部署时未采用的特征集选出的。运行时会明确列出
#   被去掉的特征族。这里没有衡量这一取舍对预测质量的影响。
#   要衡量这一影响，需要在部署实际使用的特征集上
#   进行超参数搜索。
# - **本笔记本每次运行只重新拟合一次，运行频率
#   则由外部决定。** 可以每天使用已保存的部署产物重新生成预测
#   和离线参考记录，而以低得多的频率重新拟合模型。
#   这里没有实现这种分开调度的机制。部署产物保存了
#   `trained_at`，供调度器实现分开调度。第 26 章将继续讨论
#   如何分别安排这些任务的运行频率。
