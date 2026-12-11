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
# <a id="trade-shap-diagnostics-model-to-trading-feedback"></a>
#
# # 用 SHAP 诊断交易：模型与交易之间的反馈
# **Docker 镜像**：`ml4t`
#
# **目的**：演示 `TradeShapAnalyzer` 的工作流程：事后分析表现最差的交易，
# 对其 SHAP 分解结果进行聚类，据此提出可指导模型改进的假设。
#
# **学习目标**：
# 1. 根据已拟合的模型构建交易记录，并生成与记录对齐的 SHAP 解释。
# 2. 端到端运行 `TradeShapAnalyzer.explain_worst_trades()`。
# 3. 解读聚类得到的错误模式以及库据此生成的假设。
# 4. 利用 SHAP 诊断结果指导特征工程或有关市场状态的决策。
#
# **书中对应内容**：§19.5（分解因子、行业和宏观风险敞口）中的
# “用交易级 SHAP 进行诊断”。
#
# **预备知识**：熟悉 SHAP 值（Lundberg & Lee 2017）、基于横截面特征的梯度提升，
# 以及 ML4T 的交易记录接口约定
# （`ml4t.diagnostic.integration.backtest_contract.TradeRecord`）。
#
# **数据**：将真实的 SPY 日频 OHLCV 数据（`load_etfs`）与固定的本地 FRED
# 快照合并（`load_macro`：10Y-2Y 收益率曲线斜率和由 VIX 确定的波动状态）。
# 预测下一交易日的 SPY 收益率之前，先将各预测变量滞后一个交易日。
# 宏观快照采用最终定稿的数据，并非各时点当时可获得的版本，
# 因此本例用于演示诊断方法，不能视为无偏的宏观回测。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 将交易结果与决策时点的 SHAP 解释关联起来。
"""Connect trade outcomes to their decision-time SHAP explanations."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import polars as pl
import shap
from IPython.display import Markdown, display
from ml4t.diagnostic.config import TradeConfig
from ml4t.diagnostic.config.trade_analysis_config import ExtractionSettings
from ml4t.diagnostic.evaluation import TradeAnalysis, TradeShapAnalyzer
from ml4t.diagnostic.integration.backtest_contract import TradeRecord

from data import load_etfs, load_macro
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
START_DATE = "2006-01-01"
END_DATE = "2025-12-31"
N_ESTIMATORS = 100
MAX_BIN = 255
TRAIN_FRACTION = 0.70
WORST_N = 20
MIN_EXPECTED_RETURN_BPS = 5
STRESS_VIX_LEVEL = 25
MOMENTUM_WINDOW = 20
VOLATILITY_WINDOW = 20
VOLUME_WINDOW = 60
SEED = 42
LGB_DEVICE = "cpu"

# %%
FEATURE_COLS = ["momentum", "volatility", "volume_zscore", "regime", "yield_slope"]
LABEL_HORIZON = 1
MIN_EXPECTED_RETURN = MIN_EXPECTED_RETURN_BPS / 10_000

# %%
set_global_seeds(SEED)

# %% [markdown]
# 各项设置的作用：
#
# - `TRAIN_FRACTION` 按时间顺序划分样本。分界点之前的所有数据用于拟合模型，
#   分界点之后的所有数据构成诊断所用的总体，模型在训练时从未见过
#   其中的任何数据。
# - `MIN_EXPECTED_RETURN_BPS` 指定预测收益率必须超过的开仓门槛。没有这个门槛，
#   只要某个交易日的预测值略高于零，就会触发交易，表现最差的交易中也就会充斥
#   实际上没人会建立的头寸。这个门槛代替 `18_transaction_costs` 衡量的成本，
#   这里并未实际扣除这些成本。
# - `WORST_N` 指定 SHAP 分析要剖析多少笔亏损交易。这个数量既要足够小，便于逐簇解读，
#   也要足够大，能够形成聚类。
# - `STRESS_VIX_LEVEL` 指定波动率指数的阈值，超过该值的交易日标记为压力状态，
#   由此得到 `regime` 特征。这个阈值取的是整数，并非拟合得到的分界值。
# - `MOMENTUM_WINDOW`、`VOLATILITY_WINDOW` 和 `VOLUME_WINDOW` 分别指定计算三个
#   量价衍生特征所用的回看窗口。
# - `N_ESTIMATORS` 限定模型容量，`MAX_BIN` 指定搜索分裂点之前每个特征
#   要划分的箱数。255 是 LightGBM 自身的默认值。
# - `LGB_DEVICE` 指定要求 LightGBM 使用的后端。这里使用所有安装版本均支持的 `cpu`，
#   拟合后还会核对提升模型实际使用的后端是否与这一设置一致。

# %% [markdown]
# <a id="1-build-a-real-single-asset-feature-panel"></a>
#
# ## 1. 用真实数据构建单资产特征面板
#
# 我们将真实的 OHLCV 数据与真实的宏观特征合并，构建 SPY 单资产特征面板，
# 并用下一交易日的收益率训练 LGBM 回归模型。面板只包含一种资产
# （每个时间戳一行），因此 `TradeShapAnalyzer` 对齐数据时没有歧义：
# 每笔交易恰好对应一个 SHAP 向量。实际应用中，可以输入使用
# `(timestamp, symbol)` 复合键的多资产面板，也可以先将数据聚合为每笔交易一行，
# 再调用分析器。所有预测变量均滞后一个交易日。因此，
# $t$ 收盘时的信号仅使用截至 $t-1$ 收盘的信息，
# 对应的标签是从 $t$ 收盘到下一交易日收盘的收益率。

# %%
# 加载指定日期范围内无重复记录的 SPY 面板和所需的两个宏观字段。
spy = load_etfs(symbols=["SPY"], start_date=START_DATE, end_date=END_DATE).sort("timestamp")
macro = load_macro(series=["t10y2y", "vixcls"], start_date=START_DATE, end_date=END_DATE).sort(
    "timestamp"
)
macro = macro.rename({column: column.lower() for column in macro.columns})
macro = macro.select(
    "timestamp",
    yield_slope="t10y2y",
    regime=(pl.col("vixcls") > STRESS_VIX_LEVEL).cast(pl.Int8),
)
assert spy.n_unique(["symbol", "timestamp"]) == spy.height
assert macro["timestamp"].n_unique() == macro.height

# %% [markdown]
# 这一步为交易台账保留实际入场价格和下一交易日的实际出场价格，
# 直接用这两个价格计算未来收益率标签，然后将所有预测变量滞后一个交易日，
# 最后删除数据不完整的行。

# %%
features_df = (
    spy.with_columns(
        _ret=pl.col("close").pct_change(),
        exit_timestamp=pl.col("timestamp").shift(-1),
        exit_price=pl.col("close").shift(-1),
    )
    .with_columns(
        momentum=(pl.col("close") / pl.col("close").shift(MOMENTUM_WINDOW) - 1),
        volatility=pl.col("_ret").rolling_std(VOLATILITY_WINDOW),
        volume_zscore=(
            (pl.col("volume") - pl.col("volume").rolling_mean(VOLUME_WINDOW))
            / pl.col("volume").rolling_std(VOLUME_WINDOW)
        ),
        fwd_return=(pl.col("exit_price") / pl.col("close") - 1),
    )
    .join_asof(macro, on="timestamp", strategy="backward")
    .with_columns(pl.col(FEATURE_COLS).shift(1))
    .select(
        pl.col("timestamp").cast(pl.Datetime("us")),
        pl.col("exit_timestamp").cast(pl.Datetime("us")),
        pl.col("close").alias("entry_price"),
        "exit_price",
        "fwd_return",
        *FEATURE_COLS,
    )
    .drop_nulls()
    .sort("timestamp")
)

# %% tags=["results"]
np.testing.assert_allclose(
    features_df["fwd_return"],
    features_df["exit_price"] / features_df["entry_price"] - 1,
    rtol=0,
    atol=1e-15,
)
assert features_df["timestamp"].n_unique() == features_df.height
assert features_df["exit_timestamp"].n_unique() == features_df.height
assert features_df.select((pl.col("exit_timestamp") > pl.col("timestamp")).all()).item()

# 显示文字：滞后特征面板包含 **`{features_df.height:,}` 个交易日**，从 `{features_df['timestamp'].min().date()}` 到 `{features_df['timestamp'].max().date()}`。每行都记录了下一交易日出场的确切时间戳。
display(
    Markdown(
        f"The lagged feature panel contains **{features_df.height:,} sessions** from "
        f"{features_df['timestamp'].min().date()} through {features_df['timestamp'].max().date()}. "
        "Each row carries its exact next-market-session exit timestamp."
    )
)

# %% [markdown]
# <a id="2-train-ml-model"></a>
#
# ## 2. 训练机器学习模型
#
# 我们按时间划分模型拟合样本和诊断样本。
# 由于每个标签跨越一个交易日，需要剔除紧邻测试集起点的前一行：
# 该行收益率的计算区间结束于测试集的第一个决策日。

# %%
features_df = features_df.sort("timestamp")
split_idx = int(len(features_df) * TRAIN_FRACTION)
train_df = features_df[: split_idx - LABEL_HORIZON]
embargo_df = features_df[split_idx - LABEL_HORIZON : split_idx]
test_df = features_df[split_idx:]
assert embargo_df.height == LABEL_HORIZON
assert train_df["exit_timestamp"].max() < test_df["timestamp"].min()

X_train = train_df.select(FEATURE_COLS).to_numpy()
y_train = train_df["fwd_return"].to_numpy()
X_test = test_df.select(FEATURE_COLS).to_numpy()
y_test = test_df["fwd_return"].to_numpy()

# %% [markdown]
# LightGBM 使用单个 CPU 线程拟合，并固定所有随机种子，因此提升树的结果可以逐位复现：
# 每次运行都得到相同的预测、相同的交易和相同的 SHAP 向量。
# 逐位可复现性取决于后端，仅靠固定种子无法保证。即使使用相同的种子，
# CUDA 拟合也做不到这一点，因为直方图归约结果会随显卡的调度方式而变化。
# 如果请求的后端未编译进当前的 LightGBM，程序会在 `fit()` 处抛出异常，
# 不会悄悄改用其他后端。因此，下方的断言并非用于检测后端回退，
# 而是读取提升模型实际保存的设备设置。如果请求的设置未传递给模型，
# 不做这项检查便无从察觉。

# %% tags=["results"]
model = lgb.LGBMRegressor(
    n_estimators=N_ESTIMATORS,
    max_depth=3,
    learning_rate=0.1,
    max_bin=MAX_BIN,
    device_type=LGB_DEVICE,
    random_state=SEED,
    data_random_seed=SEED,
    feature_fraction_seed=SEED,
    bagging_seed=SEED,
    n_jobs=1,
    verbose=-1,
)
model.fit(X_train, y_train)
fitted_device = str(model.booster_.params.get("device_type", "")).lower()
assert fitted_device == LGB_DEVICE, (
    f"LightGBM device mismatch: required {LGB_DEVICE}, observed {fitted_device or 'unset'}"
)

predictions = model.booster_.predict(X_test)
# 显示文字：LightGBM 用 **`{len(X_train):,}` 行训练数据**在 `{fitted_device.upper()}` 上拟合模型，并对**随后 `{len(X_test):,}` 行数据**进行诊断。剔除一个交易日的数据后，训练标签的计算区间均在测试集起点 `{test_df['timestamp'].min().date()}` 之前结束。
display(
    Markdown(
        f"LightGBM fits **{len(X_train):,} training rows** on {fitted_device.upper()} "
        f"and diagnoses **{len(X_test):,} later rows**. The one-session purge ends training "
        f"labels before the test boundary at {test_df['timestamp'].min().date()}."
    )
)

# %% [markdown]
# <a id="3-construct-model-directed-trade-records"></a>
#
# ## 3. 根据模型预测构建交易记录
#
# 交易日 $t$ 的收盘市价单由截至 $t-1$ 的预测变量决定。
# 只有当预测收益率超过为交易执行和噪声预留的固定缓冲值时，
# 才在 $t$ 收盘时建立 100 股的多头头寸。在这个仅持仓一个交易日的例子中，
# 较小的正预测收益率在经济意义上可以忽略。交易在下一个有行情记录的交易日
# 收盘时平仓。使用确切的时间戳，就不必在遇到周末和节假日时
# 按自然日推算出场日期。

# %%
entry_timestamps = test_df["timestamp"].to_list()
exit_timestamps = test_df["exit_timestamp"].to_list()
entry_prices = test_df["entry_price"].to_numpy()
exit_prices = test_df["exit_price"].to_numpy()
test_returns = y_test
SYMBOL = "SPY"
QUANTITY = 100

# %%
trade_dicts = []
for row_id, (entry_time, exit_time, entry_price, exit_price, pred, actual) in enumerate(
    zip(
        entry_timestamps,
        exit_timestamps,
        entry_prices,
        exit_prices,
        predictions,
        test_returns,
        strict=True,
    )
):
    if pred > MIN_EXPECTED_RETURN:
        pnl = (exit_price - entry_price) * QUANTITY
        trade_dicts.append(
            {
                "row_id": row_id,
                "entry_time": entry_time,
                "exit_time": exit_time,
                "symbol": SYMBOL,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl": pnl,
                "return": actual,
                "predicted_return": pred,
            }
        )

# %%
trade_records = [
    TradeRecord(
        timestamp=trade["exit_time"],
        symbol=trade["symbol"],
        entry_price=float(trade["entry_price"]),
        exit_price=float(trade["exit_price"]),
        pnl=float(trade["pnl"]),
        duration=trade["exit_time"] - trade["entry_time"],
        direction="long",
        quantity=QUANTITY,
        entry_timestamp=trade["entry_time"],
        metadata={
            "row_id": trade["row_id"],
            "predicted_return": float(trade["predicted_return"]),
            "actual_return": float(trade["return"]),
        },
    )
    for trade in trade_dicts
]

# %% tags=["results"]
trades_df = pl.DataFrame(trade_dicts)
winning_trades = int((trades_df["pnl"] > 0).sum())
losing_trades = int((trades_df["pnl"] < 0).sum())
flat_trades = trades_df.height - winning_trades - losing_trades
# 显示文字：预测收益率超过 **`{MIN_EXPECTED_RETURN_BPS}` 个基点的固定缓冲值**时触发交易，共产生 **`{trades_df.height:,}` 笔多头交易**：**`{winning_trades:,}` 笔盈利**，**`{losing_trades:,}` 笔亏损**，**`{flat_trades:,}` 笔持平**。
display(
    Markdown(
        f"Forecasts above the fixed **{MIN_EXPECTED_RETURN_BPS} bp buffer** produce "
        f"**{trades_df.height:,} long trades**: "
        f"**{winning_trades:,} profitable**, **{losing_trades:,} at a loss**, and "
        f"**{flat_trades:,} flat**."
    )
)

# %% [markdown]
# <a id="4-identify-worst-trades-with-tradeanalysis"></a>
#
# ## 4. 用 TradeAnalysis 找出表现最差的交易
#
# TradeAnalysis 提取表现最差的交易以供诊断。

# %%
analyzer = TradeAnalysis(trade_records)
worst_trades = analyzer.worst_trades(n=WORST_N)
assert len(worst_trades) == min(WORST_N, len(trade_records))
assert all(
    left.pnl <= right.pnl for left, right in zip(worst_trades, worst_trades[1:], strict=False)
)

worst_summary = pl.DataFrame(
    [
        {
            "rank": i,
            "entry": trade.entry_timestamp,
            "symbol": trade.symbol,
            "pnl_usd": round(trade.pnl, 2),
            "return_pct": round(trade.return_pct * 100, 2),
        }
        for i, trade in enumerate(worst_trades[:5], 1)
    ]
)
worst_summary

# %% [markdown]
# <a id="5-compute-decision-time-shap-values"></a>
#
# ## 5. 计算决策时点的 SHAP 值
#
# TreeSHAP 解释每行诊断数据对应的模型输出。可加性检查用于验证
# 基准值加上各特征的贡献后，能否还原每个预测值。
# 为符合库的数据对齐方式，每个入场时的特征向量都以该笔交易的确切出场时间戳
# 作为索引，因为接口约定中的 `TradeRecord.timestamp` 是出场时间字段。

# %% tags=["results"]
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
np.testing.assert_allclose(
    expected_value + shap_values.sum(axis=1),
    predictions,
    rtol=1e-7,
    atol=1e-9,
)
assert shap_values.shape == X_test.shape

test_features = test_df.select(pl.col("exit_timestamp").alias("timestamp"), *FEATURE_COLS)
assert test_features["timestamp"].n_unique() == test_features.height
# 显示文字：TreeSHAP 在数值容差范围内还原了全部 **`{shap_values.shape[0]:,}` 个预测值**，每个预测值都基于 **`{shap_values.shape[1]}` 个特征**。
display(
    Markdown(
        f"TreeSHAP reconstructs all **{shap_values.shape[0]:,} predictions** across "
        f"**{shap_values.shape[1]} features** within numerical tolerance."
    )
)

# %% [markdown]
# <a id="6-run-tradeshapanalyzer"></a>
#
# ## 6. 运行 TradeShapAnalyzer
#
# 现在将 SHAP 解释与交易结果关联起来。

# %%
config = TradeConfig(
    extraction=ExtractionSettings(n_worst=WORST_N),
)

shap_analyzer = TradeShapAnalyzer(
    model=model,
    features_df=test_features,
    shap_values=shap_values,
    config=config,
)
assert shap_analyzer.feature_names == FEATURE_COLS

# %% [markdown]
# <a id="7-full-pipeline-explain_worst_trades"></a>
#
# ## 7. 完整流程：explain_worst_trades()
#
# 调用一次 `explain_worst_trades()` 即可运行完整的 SHAP 诊断流程：
# 对齐时间戳、提取 SHAP 向量、对错误模式进行聚类、描述各簇特征，
# 并生成假设。

# %% tags=["results"]
result = shap_analyzer.explain_worst_trades(worst_trades)
assert result.n_trades_analyzed == len(worst_trades)
assert result.n_trades_explained == len(worst_trades)
assert result.n_trades_failed == 0
# 显示文字：表现最差的 **`{result.n_trades_explained}` 笔交易**全部与各自决策时点的 SHAP 向量对齐。库返回**层次聚类算法得到的 `{len(result.error_patterns)}` 个簇**，然后为各簇标注分离度得分和校正后的特征检验结果。
display(
    Markdown(
        f"All **{result.n_trades_explained} worst trades** align to their decision-time SHAP "
        f"vectors. The library returns **{len(result.error_patterns)} algorithmic hierarchical "
        "clusters**, then annotates them with separation scores and corrected feature tests."
    )
)

# %% [markdown]
# <a id="8-inspect-individual-explanations"></a>
#
# ## 8. 查看逐笔交易的解释
#
# 库使用稳定的交易 ID 将每条解释关联回对应的交易，
# 从不按列表位置匹配。这样，即使分析器返回的子集顺序发生变化，损益、预测值、
# 入场信息和 SHAP 值也始终对应同一笔已完成的交易。

# %%
worst_by_id = {f"{trade.symbol}_{trade.timestamp.isoformat()}": trade for trade in worst_trades}
assert set(worst_by_id) == {explanation.trade_id for explanation in result.explanations}
feature_rows_by_exit = {
    row["timestamp"]: np.array([row[feature] for feature in FEATURE_COLS])
    for row in test_features.iter_rows(named=True)
}

explanation_rows = []
for explanation in result.explanations:
    trade = worst_by_id[explanation.trade_id]
    metadata = trade.metadata or {}
    np.testing.assert_allclose(
        np.array([explanation.feature_values[feature] for feature in FEATURE_COLS]),
        feature_rows_by_exit[trade.timestamp],
        rtol=0,
        atol=0,
    )
    explanation_rows.append(
        {
            "trade_id": explanation.trade_id,
            "entry_time": trade.entry_timestamp,
            "exit_time": trade.timestamp,
            "pnl": trade.pnl,
            "predicted_return": metadata["predicted_return"],
            "actual_return": metadata["actual_return"],
            "top_feature": explanation.top_features[0][0],
            "top_shap": explanation.top_features[0][1],
        }
    )

explanation_df = pl.DataFrame(explanation_rows).sort("actual_return")
explanation_df.head(5)

# %% [markdown]
# <a id="9-error-pattern-clustering"></a>
#
# ## 9. 对错误模式进行聚类
#
# 库对归一化的 SHAP 向量进行层次聚类，以找出反复出现的错误模式。
# 算法返回的每个簇都会得到描述并列入报告。
# 分离度得分和经错误发现率校正的特征检验结果仅供诊断和标注，
# 不决定一个簇是列入报告还是被剔除。如果所有受检特征均未达到
# 统计显著性，描述程序就改用排名靠前的特征
# 来描述该簇。

# %%
if result.error_patterns:
    pattern_summary = pl.DataFrame(
        [
            {
                "cluster": pattern.cluster_id,
                "trades": pattern.n_trades,
                "separation": pattern.separation_score,
                "distinctiveness": pattern.distinctiveness,
                "hypothesis": pattern.hypothesis,
            }
            for pattern in result.error_patterns
        ]
    )
    display(pattern_summary)
else:
    # 显示文字：流程已解释**表现最差的 `{len(result.explanations)}` 笔交易**，但由于聚类未运行或聚类时出现错误，没有返回错误模式。这并不表示某个模式因未达到统计阈值或分离度阈值而被剔除。
    display(
        Markdown(
            f"With **{len(result.explanations)} explained worst trades**, the pipeline returned no "
            "error pattern because clustering did not run or raised a clustering error. This does "
            "not represent rejection by a statistical or separation threshold."
        )
    )

# %% [markdown]
# <a id="10-visualize-prediction-failures"></a>
#
# ## 10. 用图表展示预测失误
#
# 分组条形图对比了表现最差的十笔交易的预测收益率与实际收益率，
# 使微小的正预测值在与大得多的实际亏损并列时仍清晰可见。

# %%
explanation_pd = explanation_df.to_pandas()
explanation_pd["predicted_pct"] = explanation_pd["predicted_return"] * 100
explanation_pd["actual_pct"] = explanation_pd["actual_return"] * 100
worst_miss = explanation_pd.loc[
    (explanation_pd["actual_pct"] - explanation_pd["predicted_pct"]).idxmin()
]
forecast_plot = explanation_pd.nsmallest(10, "actual_pct").copy()
forecast_plot["trade_label"] = [
    f"#{rank:02d} | {entry_time:%Y-%m-%d}"
    for rank, entry_time in enumerate(forecast_plot["entry_time"], 1)
]
forecast_long = forecast_plot.melt(
    id_vars=["trade_label", "pnl"],
    value_vars=["predicted_pct", "actual_pct"],
    var_name="series",
    value_name="return_pct",
)
forecast_long["series"] = forecast_long["series"].map(
    {"predicted_pct": "Predicted", "actual_pct": "Realized"}
)
entry_order = forecast_plot.sort_values("actual_pct", ascending=False)["trade_label"].tolist()

# %%
# 显示文字：表现最差的每笔交易都预测会上涨，实际却全部下跌
fig = px.bar(
    forecast_long,
    x="return_pct",
    y="trade_label",
    color="series",
    orientation="h",
    barmode="group",
    color_discrete_map={"Predicted": COLORS["blue"], "Realized": COLORS["amber"]},
    category_orders={"trade_label": entry_order},
    title="Every worst trade was forecast to rise and every one fell",
    labels={
        "return_pct": "Next-session return (%)",
        "trade_label": "",
        "series": "Return",
    },
)
fig.add_vline(x=0, line_color=COLORS["neutral"], line_dash="dot")
fig.update_yaxes(automargin=True)
fig.update_layout(
    height=520,
    margin=dict(l=150, r=30, t=85, b=55),
    legend=dict(orientation="h", y=1.08),
)
# 显示文字：表现最差的每笔交易对应一对水平条，分别表示下一交易日的预测收益率和实际收益率。所有预测收益率条都指向正值，所有实际收益率条都指向负值，幅度各异。
show_plotly_with_alt(
    fig,
    "Paired horizontal bars per worst trade, forecast against realized next-session return. Every forecast bar points positive and every realized bar points negative, by varying amounts.",
)

# %% [markdown]
# <a id="11-inspect-attribution-variability"></a>
#
# ## 11. 考察特征归因的变动情况
#
# 保留正负号的 SHAP 值分布既显示贡献方向，也显示贡献在不同交易间的离散程度。
# 特征按贡献绝对值的均值排序，贡献大小以预测的下一交易日收益率的
# 基点数表示。

# %%
shap_vectors = shap_analyzer.extract_shap_vectors(result.explanations, normalization=None)
mean_abs_shap = np.abs(shap_vectors).mean(axis=0)
feature_order = [FEATURE_COLS[index] for index in np.argsort(mean_abs_shap)[::-1]]
dominant_feature = feature_order[0]

shap_long = pd.DataFrame(shap_vectors, columns=FEATURE_COLS).melt(
    var_name="feature", value_name="shap_value"
)
shap_long["shap_bps"] = shap_long["shap_value"] * 10_000
fig = px.box(
    shap_long,
    x="shap_bps",
    y="feature",
    category_orders={"feature": feature_order},
    points="all",
    title="Which feature drove each losing forecast, and how consistently",
    labels={"shap_bps": "SHAP contribution to predicted return (bps)", "feature": "Feature"},
)
fig.update_traces(marker_color=COLORS["blue"], line_color=COLORS["blue"], opacity=0.75)
fig.add_vline(x=0, line_color=COLORS["neutral"], line_dash="dash")
fig.update_layout(height=470, showlegend=False)
# 显示文字：箱线图展示了各特征在表现最差的交易中的 SHAP 贡献分布，图上叠加了逐笔交易的数据点，零值处用虚线标出。多个特征的分布横跨零值，说明在这些预测失误中，同一特征的贡献有时为正，有时为负。
show_plotly_with_alt(
    fig,
    "Box plots of SHAP contribution per feature across the worst trades, with individual points overlaid and a dashed line at zero. Several features straddle zero, so their contributions ran in both directions across the failures.",
)

# %% [markdown]
# 预测与实际收益率之间的差距证实，选出的这些交易确实是模型预测失误，
# 而不只是损益较低。保留正负号的分布进一步显示了哪些特征推动了每次预测，
# 以及这些特征的贡献在不同失误案例间有多不稳定。
# SHAP 给出的是预测归因，不能解释因果关系。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结

# %% tags=["results"]
top_feature_counts = explanation_df.group_by("top_feature").len().sort("len", descending=True)
top_feature_name = top_feature_counts["top_feature"][0]
top_feature_trades = top_feature_counts["len"][0]
# 显示文字：在已解释的 `{len(result.explanations)}` 笔表现最差的交易中，**`{top_feature_name}`** 在 **`{top_feature_trades}`** 笔交易中的贡献绝对值最大。诊断流程将这些交易分为 **`{len(result.error_patterns)}` 个簇**。这些交易选自**模型触发的 `{trades_df.height:,}` 笔多头交易**，其中 **`{losing_trades:,}`** 笔亏损。
display(
    Markdown(
        f"Of the {len(result.explanations)} worst trades explained, **{top_feature_name}** was the "
        f"largest absolute contributor on **{top_feature_trades}**. The pipeline grouped them into "
        f"**{len(result.error_patterns)} clusters**. The trades came from "
        f"**{trades_df.height:,} model-directed longs**, of which "
        f"**{losing_trades:,}** lost money."
    )
)

# %% [markdown]
# 1. **将解释与决策关联，而非与结果所在行关联。** 一笔交易所用的 SHAP 向量，
#    必须根据模型开仓时实际看到的特征计算。如果按出场日期关联，或在两个删去了不同数据行的
#    数据框之间按行位置关联，得到的就会是另一个决策的解释，
#    而程序不会报错。
#
# 2. **先筛掉实际不会做的交易，再找出表现最差的交易。** 如果不设最低预期收益率，
#    只要某个交易日的预测收益率略高于零，就会触发交易，
#    表现最差的交易中也就会充斥实际根本不会建立的头寸。
#    这里用缓冲值代替成本。如果扣除 `18_transaction_costs` 中衡量的实际成本，
#    还会筛掉更多交易。
#
# 3. **解读特征归因时，既要看均值，也要看离散程度。** 在一组预测失误中，某个特征的
#    SHAP 值绝对值的均值可能最大，但它在不同交易中的贡献方向可能相反。
#    此时均值指出的特征并不对应单一的失误机制，
#    因此这里绘制的是保留正负号的分布图，而非均值条形图。
#
# 4. **SHAP 解释的是预测，而非交易结果。** 它分解的是模型根据给定输入计算出的预测值。
#    它不能说明某个特征导致了亏损，也不能说明模型给这个特征赋予权重是错的，
#    更无法识别从未作为特征输入的变量，而遗漏这样的变量
#    往往正是一批交易同时失败的原因。
#
# 5. **交易失误聚成的簇代表待检验的假设，而非定论。** 对任何一组向量，这套流程都能返回
#    聚类结果。只有当某个簇能对应到具体可辨的情形，例如某种市场状态、某个数据问题
#    或某项缺失的特征时，才值得据此采取行动。这一点需要在聚类过程之外
#    加以验证。
#
# 6. **可复现性取决于后端，仅靠固定随机种子无法保证。** 这里的拟合结果可以逐位复现，
#    因为拟合在单个 CPU 线程上运行，而且所有随机种子均已固定。相同代码在 CUDA 版本上运行，
#    可以复现结论，却无法逐位复现数值，因为直方图归约结果取决于显卡完成运算的顺序。
#    任何依赖预测值最后一位小数的操作，例如缓存预测解释或计算交易集合的哈希值，
#    都必须知道当前使用的是这两种后端中的
#    哪一种。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只有一种资产、一个交易方向，持仓期为一个交易日。每笔交易都是隔夜持有的 SPY 多头头寸，
#   因此聚类反映的是影响 SPY 隔夜走势的因素，无法反映投资组合层面会遇到的问题。
# - 宏观输入来自最终定稿的快照，并非各时点当时可获得的数据版本。
#   收益率曲线斜率和波动率指数虽然都很少修订，但面板并非按历史时点构建，
#   因而不应据此得出宏观结论。
# - 未扣除交易成本。预期收益率缓冲值可以筛掉预测收益率过低的交易，却不能充当成本模型，
#   而 620 笔隔夜往返交易的实际成本会高得多。
# - 表现最差的交易按实际亏损筛选，而实际亏损是事后结果。这样选出的交易既包括
#   模型真正预测失误的交易，也包括模型判断正确却因运气不佳而亏损的交易，SHAP
#   无法区分这两类情况。
# - 市场状态特征以波动率指数是否超过某个整数阈值来定义。改用其他阈值会改变这个特征，
#   也很可能产生不同的簇。
#
# **上一节**：`04_factor_exposure` 分解投资组合层面的因子风险与收益。
#
# **下一节**：`06_stress_testing` 从诊断单笔交易转向考察投资组合
# 在特定历史危机中会有怎样的表现。
#
# **书中对应内容**：第 19 章第 19.5 节。
