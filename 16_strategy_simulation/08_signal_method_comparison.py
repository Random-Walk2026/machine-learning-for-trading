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
# <a id="turning-prediction-scores-into-trading-signals"></a>
#
# # 将预测得分转换为交易信号
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 用来预测收益的模型输出一个数，投资组合需要的则是一个决定。中间那条将得分转换成“持有还是不持有”的规则，往往只用一行代码就写完，很少受到仔细审视；但在任何成本模型介入之前，它就决定了策略交易有多频繁。
#
# 这里用两组真实预测比较三种规则：一组是 ETF 的日度预测，一组是加密资产永续合约每八小时的预测。三种规则的差别在于得分的比较对象，分别为固定常数、同一品种近期的得分，以及当日所有品种的得分。对每种规则衡量两件事：它有多经常发出持仓信号，一个品种又有多经常切换状态。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 用三种方法将同一组模型得分转换为持仓，在计算任何收益前，衡量所得信号流有多大差异。
# - 解释为什么对未经校准的回归得分设置固定阈值，实际依赖的是模型任意的得分尺度。
# - 为滚动百分位规则选择回看窗口和阈值，并说明各自控制什么。
# - 区分持仓变动的频率与实际成交量，说明前者为什么不能替代后者。
#
# <a id="book-reference"></a>
#
# ## 对应书中内容
#
# 第 16 章第 16.2 节（制定交易约定）。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# - 两个案例研究分别提供一组已登记的梯度提升模型验证集预测，资产为 ETF 与加密资产。本例直接从登记表读取预测得分，无须拟合模型。
#
# 这些得分预测的是可正可负的收益，不是概率。因此零阈值有直接含义：在模型预测收益为正时持有。即便固定阈值表现不佳也值得纳入比较，因为它为何失效是可以解释的。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 比较固定阈值、滚动百分位与横截面三种信号转换方法。
"""Compare fixed, rolling-percentile, and cross-sectional signal conversion."""

import sqlite3
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import yaml
from plotly.subplots import make_subplots

# %%
from case_studies.utils.signals import (
    cross_sectional_percentile_signal,
    fixed_threshold_signal,
    rolling_percentile_signal,
)
from utils.paths import get_case_study_dir, get_output_dir
from utils.style import COLORS, show_plotly_with_alt

CASE_STUDIES = {
    "crypto_perps_funding": "Crypto perpetuals",
    "etfs": "ETFs",
}
CASE_STUDY_COLORS = {
    "crypto_perps_funding": COLORS["blue"],
    "etfs": COLORS["amber"],
}

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置决定什么
#
# **回看窗口。** 滚动百分位规则需要一个历史得分窗口，从中计算百分位数。短窗口能紧跟不断漂移的得分分布，信号却更容易反复；长窗口更稳定，对分布移动的反应也更慢。参数网格覆盖约一个月至一个季度的交易观测数，使两端的取舍都能显现。
#
# **百分位数。** 控制相对规则的筛选严格程度。第 75 百分位只让近期得分最高的四分之一通过，第 95 百分位则只让最高的二十分之一通过。这项设置最直接地控制策略有多经常持仓。
#
# **用于并列比较的百分位数。** 选择一个阈值来并列比较三种方法。它必须是上述网格中的值，程序会用断言验证这一点。
#
# 回看窗口按观测数而非天数计算。对于日度 ETF 预测，一个观测对应一天；对于每八小时一次的加密资产预测，一天包含三个观测。

# %% tags=["parameters"]
ROLLING_WINDOWS = [21, 42, 63]
PERCENTILES = [75, 80, 85, 90, 95]
OPERATING_PERCENTILE = 90

# %%
OPERATING_WINDOW = max(ROLLING_WINDOWS)
assert OPERATING_PERCENTILE in PERCENTILES, "the operating percentile must be one of the grid"

# 显示文字：用于比较的滚动回看窗口：`{ROLLING_WINDOWS}` 个观测
print(f"Trailing lookbacks compared: {ROLLING_WINDOWS} observations")
# 显示文字：用于比较的百分位阈值：`{PERCENTILES}`
print(f"Percentile cutoffs compared: {PERCENTILES}")
# 显示文字：并列比较所用的设置：`{OPERATING_WINDOW}` 个观测，第 `{OPERATING_PERCENTILE}` 百分位
print(f"Side-by-side operating point: {OPERATING_WINDOW} observations, p{OPERATING_PERCENTILE}")
# 显示文字：在最短回看窗口下分析百分位敏感性：`{min(ROLLING_WINDOWS)}`
print(f"Percentile sensitivity read at the shortest lookback: {min(ROLLING_WINDOWS)}")


# %% [markdown]
# 每个案例研究自行决定预测哪个标签，并将决定记录在自己的 `setup.yaml` 中。因此这里直接读取，避免重复定义。如果在本笔记本中写死标签，案例一旦重命名预测目标或删除某个变体，这里的设置就会过时；届时只会收到“找不到预测”的错误，难以看出真正原因。


# %%
def primary_label(case_study: str) -> str:
    # 中文说明
    # 从案例研究自身的配置读取其声明的主标签。
    """Read the case study's declared primary label from its own configuration."""
    setup_path = get_case_study_dir(case_study, create=False) / "config" / "setup.yaml"
    return str(yaml.safe_load(setup_path.read_text())["labels"]["primary"])


LABELS = {case_study: primary_label(case_study) for case_study in CASE_STUDIES}


# %% [markdown]
# <a id="pick-one-registered-prediction-set-per-case-study"></a>
#
# ### 为每个案例研究选择一组已登记的预测
#
# 每个案例研究提供其验证期内的一组梯度提升预测。选哪一组必须依据明确的规则：如果笔记本暗中挑选有利配置，测到的就会包含偏爱的影响，难以判断方法本身。
#
# 本例选择日期覆盖范围最广的一组，并以预测哈希决定同等覆盖范围下的先后。规则刻意不考虑预测表现。如果按信息系数为候选排序，就会用本应与这次比较无关的指标进行筛选。评价信号转换规则应当看它怎样处理*一条*给定的预测序列，而不是看交给它的是否恰好是最强的一条。本比较真正需要的是数据足够长，因为短序列无法计算长窗口的滚动百分位。

# %%
SELECTOR_SQL = """
    SELECT t.config_name, p.prediction_hash, p.checkpoint_value, pm.ic_n_days
    FROM training_runs AS t
    JOIN prediction_sets AS p USING (training_hash)
    JOIN prediction_metrics AS pm USING (prediction_hash)
    WHERE t.family = ? AND t.label = ? AND p.split = 'validation'
      AND pm.ic_n_days IS NOT NULL
    ORDER BY pm.ic_n_days DESC, p.prediction_hash
    LIMIT 1
"""


# %%
def select_registered_prediction(db_path: Path, family: str, label: str) -> dict[str, object]:
    # 中文说明
    # 选择覆盖期最广的验证预测集；覆盖期相同时按哈希决定。
    """Select the widest-coverage validation prediction set, ties broken by hash."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        row = connection.execute(SELECTOR_SQL, (family, label)).fetchone()
    if row is None:
        raise RuntimeError(f"No registered {family} validation predictions for {label}")

    keys = ["config_name", "prediction_hash", "checkpoint_value", "registered_n_days"]
    return dict(zip(keys, row, strict=True))


# %% [markdown]
# 运行信号规则之前，先检查预测文件是否具备所需条件。下面三项检查关乎完整性：列齐全、时间戳与品种的组合不重复、所需字段无空值。另两项是分析本身的前提。要使用最长回看窗口，每个品种都必须至少有相应数量的观测；要做横截面排名，同一日期至少要有两个报价品种。否则会得到空信号或恒定信号，比较也就失去意义。
#
# 这里还会从预测文件本身计算每日秩信息系数（秩 IC），并与登记表记录的覆盖信息并列报告。两处记录来自同一轮生产运行，本应一致。如果不一致，说明磁盘上的文件并非登记表所描述的那份；并列输出能使这一问题显现。


# %%
def validate_prediction_set(
    pred_path: Path, metadata: dict[str, object], min_observations: int
) -> pl.DataFrame:
    # 中文说明
    # 检查完整性与分析前提，并计算预测文件的秩 IC。
    """Check integrity and the analysis's preconditions, and measure the artifact's rank IC."""
    raw_predictions = pl.read_parquet(pred_path)
    required = {"timestamp", "symbol", "fold", "prediction", "actual"}
    if not required.issubset(raw_predictions.columns):
        raise RuntimeError(f"Prediction schema is incomplete in {pred_path}")
    predictions = raw_predictions.rename(
        {"prediction": "y_score", "actual": "y_true", "fold": "fold_id"}
    )
    if predictions.select("timestamp", "symbol").is_duplicated().any():
        raise RuntimeError(f"Duplicate timestamp-symbol rows in {pred_path}")
    if (
        predictions.select("timestamp", "symbol", "y_score", "y_true", "fold_id")
        .null_count()
        .sum_horizontal()
        .item()
        != 0
    ):
        raise RuntimeError(f"Null required values in {pred_path}")
    shortest_symbol = predictions.group_by("symbol").len()["len"].min()
    if shortest_symbol < min_observations:
        raise RuntimeError(
            f"{pred_path} has a symbol with {shortest_symbol} observations; a "
            f"{min_observations}-observation trailing window needs at least that many"
        )
    thinnest_date = predictions.group_by("timestamp").len()["len"].min()
    if thinnest_date < 2:
        raise RuntimeError(
            f"{pred_path} has a date carrying {thinnest_date} symbol; a cross-sectional "
            "rank needs at least two"
        )
    daily_ic = (
        predictions.group_by("timestamp")
        .agg(pl.corr("y_score", "y_true", method="spearman").alias("rank_ic"))
        .filter(pl.col("rank_ic").is_not_null())
    )
    metadata["artifact_n_days"] = daily_ic.height
    metadata["daily_rank_ic"] = float(daily_ic["rank_ic"].mean())
    return predictions


# %% [markdown]
# 每个案例仅以只读方式打开登记表一次，将一个哈希解析为一条文件路径。笔记本不会扫描案例目录寻找文件，也不会写入运行日志。


# %%
def load_registered_predictions(
    case_study: str, label: str, family: str = "gbm"
) -> tuple[pl.DataFrame, dict[str, object]]:
    # 中文说明
    # 加载每日秩 IC 最高的完整验证预测集。（原函数说明如此；上文与实际选择逻辑按日期覆盖范围选择，再以哈希打破平局。）
    """Load the complete validation prediction set with the highest daily rank IC."""
    run_log = get_case_study_dir(case_study, create=False) / "run_log"
    db_path = run_log / "registry.db"
    metadata = select_registered_prediction(db_path, family, label)
    pred_path = run_log / "predictions" / str(metadata["prediction_hash"]) / "predictions.parquet"
    predictions = validate_prediction_set(pred_path, metadata, max(ROLLING_WINDOWS))
    return predictions, metadata


# %% [markdown]
# 每个案例用一行准确记录本比较使用的是哪一份预测文件，因此下文所有数字都能追溯到对应哈希。`registered_n_days` 是生成预测时登记表记录的信息，`artifact_n_days` 是目前磁盘文件中的实际值。


# %%
def prediction_summary(
    case_study: str, predictions: pl.DataFrame, metadata: dict[str, object]
) -> dict[str, object]:
    # 中文说明
    # 汇总本次比较所用的确切已登记预测集。
    """Summarize the exact registered prediction set used by the comparison."""
    return {
        "case_study": case_study,
        "label": LABELS[case_study],
        "config": metadata["config_name"],
        "prediction_hash": metadata["prediction_hash"],
        "daily_rank_ic": metadata["daily_rank_ic"],
        "registered_n_days": metadata["registered_n_days"],
        "artifact_n_days": metadata["artifact_n_days"],
        "rows": predictions.height,
        "symbols": predictions["symbol"].n_unique(),
        "dates": predictions["timestamp"].n_unique(),
    }


# %% [markdown]
# <a id="1-three-ways-to-turn-a-score-into-a-position"></a>
#
# ## 1. 将得分转换为持仓的三种方法
#
# 模型为每个日期、每个品种输出一个数值。组合需要知道是否持有该品种。从前者到后者必须作出选择，下面三种方法分别采用不同的比较对象。
#
# | | 得分的比较对象 | 适用条件 | 容易失效的情形 |
# |---|---|---|---|
# | 固定阈值 | 一个常数 | 得分已校准到固定尺度，常数有明确含义 | 得分分布漂移，规则悄然变成永远触发或从不触发 |
# | 滚动百分位 | 同一品种近期的得分 | 得分尺度漂移，但分布形状稳定 | 品种历史太短，或近期历史不能代表当前情况 |
# | 横截面 | 同一天所有品种的得分 | 资产池足够大，可以排名 | 只有一个品种，或整个横截面同步变化 |
#
# 这里度量的是信号流本身：每条规则有多经常发出持仓信号，以及一个品种有多经常切换状态。下文没有计算收益，也没有计收成本，因此无法说明哪条规则赚得更多。

# %% [markdown]
# <a id="2-load-one-prediction-set-per-case-study"></a>
#
# ## 2. 为每个案例研究加载一组预测

# %%
predictions = {}
summary_rows = []

for case_study, label in LABELS.items():
    frame, metadata = load_registered_predictions(case_study, label)
    predictions[case_study] = {"data": frame, "metadata": metadata}
    summary_rows.append(prediction_summary(case_study, frame, metadata))

prediction_sets = pl.DataFrame(summary_rows).sort("case_study")
prediction_sets

# %% [markdown]
# <a id="3-the-two-diagnostics"></a>
#
# ## 3. 两个诊断指标


# %%
def signal_diagnostics(signals: pl.DataFrame) -> dict[str, float | int]:
    # 中文说明
    # 计算信号触发频率以及各品种的状态切换频率。
    """Compute signal frequency and per-symbol state-transition frequency."""
    ordered = signals.sort("symbol", "timestamp").with_columns(
        (pl.col("signal") != pl.col("signal").shift(1).over("symbol"))
        .fill_null(False)
        .alias("changed")
    )
    return {
        "n_signals": ordered.filter(pl.col("signal") != 0).height,
        "signal_rate": ordered["signal"].ne(0).mean(),
        "transition_rate": ordered["changed"].mean(),
        "n_dates": ordered["timestamp"].n_unique(),
    }


# %% [markdown]
# 对带正负号的收益预测而言，固定阈值取零有经济上的中性含义：当预期收益为正时触发信号。


# %%
def fixed_threshold_rows(predictions: pl.DataFrame, case_study: str) -> list[dict]:
    # 中文说明
    # 对一组预测评估取零的固定阈值。
    """Evaluate the zero fixed threshold for one prediction set."""
    diagnostics = signal_diagnostics(fixed_threshold_signal(predictions, threshold=0.0))
    return [
        {
            "case_study": case_study,
            "method": "fixed_threshold",
            "threshold": 0.0,
            "window": None,
            "percentile": None,
            **diagnostics,
        }
    ]


# %% [markdown]
# 滚动规则读取品种自身近期的得分，判断今天的得分在其中排到哪里。这样阈值便会随该品种自己的得分分布移动，这是固定阈值做不到的。相应地，它也不看横截面：同一天可以有两个品种都处于各自历史的最高十分位，也可以一个都没有。


# %%
def rolling_percentile_rows(predictions: pl.DataFrame, case_study: str) -> list[dict]:
    # 中文说明
    # 对一组预测评估滚动百分位规则。
    """Evaluate trailing percentile rules for one prediction set."""
    rows = []
    for window in ROLLING_WINDOWS:
        for percentile in PERCENTILES:
            signals = rolling_percentile_signal(
                predictions, window=window, percentile=float(percentile)
            )
            rows.append(
                {
                    "case_study": case_study,
                    "method": "rolling_percentile",
                    "threshold": None,
                    "window": window,
                    "percentile": percentile,
                    **signal_diagnostics(signals),
                }
            )
    return rows


# %% [markdown]
# 横截面规则为同一时点的资产池排序，因此无须拟合时间序列阈值。


# %%
def cross_sectional_rows(predictions: pl.DataFrame, case_study: str) -> list[dict]:
    # 中文说明
    # 对一组预测评估横截面百分位规则。
    """Evaluate cross-sectional percentile rules for one prediction set."""
    rows = []
    for percentile in PERCENTILES:
        signals = cross_sectional_percentile_signal(predictions, percentile=float(percentile))
        rows.append(
            {
                "case_study": case_study,
                "method": "cross_sectional",
                "threshold": None,
                "window": None,
                "percentile": percentile,
                **signal_diagnostics(signals),
            }
        )
    return rows


# %% [markdown]
# 三组结果采用相同的数据结构，便于比较，同时避免把信号状态切换与组合换手混为一谈。


# %%
def compare_signal_methods(predictions: pl.DataFrame, case_study: str) -> pl.DataFrame:
    # 中文说明
    # 合并固定阈值、滚动百分位与横截面方法的诊断结果。
    """Combine fixed, rolling, and cross-sectional diagnostics."""
    rows = [
        *fixed_threshold_rows(predictions, case_study),
        *rolling_percentile_rows(predictions, case_study),
        *cross_sectional_rows(predictions, case_study),
    ]
    return pl.DataFrame(rows)


# %% [markdown]
# <a id="4-evaluate-the-whole-grid"></a>
#
# ## 4. 评估整个参数网格

# %%
all_results = []

for case_study, pred_info in predictions.items():
    preds = pred_info["data"]
    all_results.append(compare_signal_methods(preds, case_study))

comparison_df = pl.concat(all_results)
comparison_df.group_by("case_study", "method").len().sort("case_study", "method")

# %% [markdown]
# <a id="5-the-fixed-threshold"></a>
#
# ## 5. 固定阈值

# %%
fixed_results = (
    comparison_df.filter(pl.col("method") == "fixed_threshold")
    .select(["case_study", "threshold", "signal_rate", "transition_rate", "n_signals"])
    .sort("case_study")
)

# %% [markdown]
# 阈值为零意味着预测收益为正时发出持仓信号。两个预测集的触发比例不同，因为已登记模型的预测尺度与预测期限不同。

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=[CASE_STUDIES[cs] for cs in fixed_results["case_study"]],
        y=(fixed_results["signal_rate"] * 100).to_list(),
        marker_color=[CASE_STUDY_COLORS[case_study] for case_study in fixed_results["case_study"]],
        text=[f"{value:.1f}%" for value in fixed_results["signal_rate"] * 100],
        textposition="outside",
        showlegend=False,
    )
)

# 显示文字：各预测集在零阈值下的信号触发率
# 显示文字：已登记预测集
# 显示文字：信号触发率（%）
fig.update_layout(
    title="Signal rate under a zero cutoff, by prediction set",
    xaxis_title="Registered prediction set",
    yaxis_title="Signal rate (%)",
    height=400,
)
# 显示文字：柱状图显示固定阈值为零时的信号触发率，每组已登记预测对应一根柱。触发率表示规则会对多少比例的观测采取行动。这是后文的参照，说明在应用任何百分位或回看规则之前，固定阈值会产生什么结果。
show_plotly_with_alt(
    fig,
    (
        "Bar chart of signal rate, one bar per registered prediction set, for a fixed cutoff "
        "at zero. Signal rate is the share of observations the rule would act on. Drawn as a "
        "baseline for the rest of the notebook: this is what a fixed cutoff produces before "
        "any percentile or lookback rule is applied."
    ),
)

# %% [markdown]
# <a id="6-trailing-rules-across-the-grid"></a>
#
# ## 6. 参数网格上的滚动规则
#
# 网格中每组“回看窗口、百分位数”对应一个点。横轴表示规则处于激活状态的频率，纵轴表示单个品种在激活与非激活之间转换的频率。将光标悬停在点上，可以看到对应的参数组合。
#
# 应关注整幅图的形状。规则处于激活状态的次数越多，通常也有越多机会改变状态，因此两个比率往往一同上升。对于具体的候选规则，要问的是它位于整体趋势之上还是之下：如果切换次数比按其触发率预期的更多，说明预测得分在阈值附近反复穿越。

# %%
fig = go.Figure()

for case_study in CASE_STUDIES:
    data = comparison_df.filter(
        (pl.col("case_study") == case_study) & (pl.col("method") == "rolling_percentile")
    )
    fig.add_trace(
        go.Scatter(
            x=(data["signal_rate"] * 100).to_list(),
            y=(data["transition_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            mode="markers",
            marker=dict(size=10, color=CASE_STUDY_COLORS[case_study]),
            text=[
                f"window={window}, percentile={percentile}"
                for window, percentile in zip(data["window"], data["percentile"], strict=True)
            ],
            hovertemplate="%{text}<br>Signal: %{x:.1f}%<br>Transitions: %{y:.1f}%",
        )
    )


# 显示文字：状态切换率与信号触发率的关系，每条规则对应一个点
# 显示文字：触发持仓信号的观测比例（%）
# 显示文字：发生状态切换的观测比例（%）
fig.update_layout(
    title="State-transition rate against signal rate, one point per rule",
    xaxis_title="Share of observations with a signal (%)",
    yaxis_title="Share of observations that change state (%)",
    height=450,
)
# 显示文字：散点图以信号触发率为横轴，以发生状态切换的观测比例为纵轴。网格中每条规则对应一个点，不同预测集用不同颜色表示。两轴均以同一观测数为分母，可从点的位置同时看到规则触发和切换的频率。这里选用散点图是因为参数网格同时改变两项设置，坐标轴显示的则是结果指标。
show_plotly_with_alt(
    fig,
    (
        "Scatter plot with signal rate on the horizontal axis and the share of observations "
        "that change state on the vertical, one point per rule in the grid and one colour per "
        "prediction set. Both axes are shares of the same observation count, so a point's "
        "position says how often a rule fires against how often it switches. Drawn as a "
        "scatter because the grid sweeps two settings at once and neither is the axis."
    ),
)

# %% [markdown]
# <a id="7-the-three-methods-at-one-cutoff"></a>
#
# ## 7. 在同一阈值设置下比较三种方法
#
# 若让每种方法各挑自己最有利的设置，结果便缺乏可比性。这里按上方配置中输出的同一个工作百分位数比较：滚动规则采用网格内最长窗口，在各品种自己的历史中取该百分位；横截面规则对当天有报价的资产池取该百分位；固定阈值法没有百分位参数，只要预期收益为正就触发。
#
# 这些诊断都在验证集预测上计算。这里没有筛选策略，也未触及留出测试集。


# %%
operating_points = comparison_df.filter(
    (pl.col("method") == "fixed_threshold")
    | (
        (pl.col("method") == "rolling_percentile")
        & (pl.col("window") == OPERATING_WINDOW)
        & (pl.col("percentile") == OPERATING_PERCENTILE)
    )
    | ((pl.col("method") == "cross_sectional") & (pl.col("percentile") == OPERATING_PERCENTILE))
).select("case_study", "method", "signal_rate", "transition_rate", "n_dates")

# %% [markdown]
# 两幅图共用方法轴，可同时读出同一方法的触发率与切换率。并列展示揭示了单独看一个比率会遗漏的差别：两条规则触发的频率可以完全相同，改变持仓的频率却可能截然不同。

# %%
method_order = ["fixed_threshold", "rolling_percentile", "cross_sectional"]
method_labels = [
    "Fixed > 0",
    f"Trailing p{OPERATING_PERCENTILE}",
    f"Cross-sectional p{OPERATING_PERCENTILE}",
]
operating_plot_data = {
    case_study: (
        operating_points.filter(pl.col("case_study") == case_study)
        .with_columns(pl.col("method").replace_strict(method_order, [0, 1, 2]).alias("order"))
        .sort("order")
    )
    for case_study in CASE_STUDIES
}

# %% [markdown]
# 绘图时统一排序，使每种方法在两幅图中的位置一致。

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["Signal rate", "State-transition rate"])

for case_study in CASE_STUDIES:
    data = operating_plot_data[case_study]
    fig.add_trace(
        go.Bar(
            x=method_labels,
            y=(data["signal_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            marker_color=CASE_STUDY_COLORS[case_study],
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=method_labels,
            y=(data["transition_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            marker_color=CASE_STUDY_COLORS[case_study],
            showlegend=False,
        ),
        row=1,
        col=2,
    )
# 显示文字：各种信号方法的触发率与状态切换率
fig.update_layout(
    title="Signal rate and state-transition rate by signal method",
    barmode="group",
    height=430,
    margin=dict(t=100, r=140),
    legend=dict(x=1.02, y=1.0, xanchor="left", yanchor="top"),
)
# 显示文字：信号方法
fig.update_xaxes(title_text="Signal method", row=1, col=1)
fig.update_xaxes(title_text="Signal method", row=1, col=2)
# 显示文字：信号触发率（%）
fig.update_yaxes(title_text="Signal rate (%)", row=1, col=1)
# 显示文字：状态切换率（%）
fig.update_yaxes(title_text="State-transition rate (%)", row=1, col=2)
# 显示文字：两幅柱状图在预先配置的同一组比较设定下展示三种信号方法。不同预测集使用不同颜色，左图为触发率，右图为状态切换率。固定阈值法取零，另两种方法取第 `{OPERATING_PERCENTILE}` 百分位，其中滚动法使用 `{OPERATING_WINDOW}` 个观测的窗口。这些都是预先指定的设置，并非搜索到触发率相等为止。右图统计的是状态改变的频率，不代表组合的实际成交量。
show_plotly_with_alt(
    fig,
    (
        "Two bar panels comparing the three signal methods at one configured operating point, "
        "one colour per prediction set, signal rate on the left and state-transition rate on "
        "the right. The operating point is the fixed zero cutoff for the threshold method "
        f"and percentile {OPERATING_PERCENTILE} for the two percentile methods, with the "
        f"rolling one at a {OPERATING_WINDOW}-observation window - a declared choice, not a "
        "search for equal activation. The right panel counts how often a rule changes state "
        "rather than how much a portfolio would trade."
    ),
)

# %% [markdown]
# <a id="8-what-the-lookback-length-buys"></a>
#
# ## 8. 改变回看窗口能得到什么？
#
# 固定百分位数并改变回看窗口，就能单独观察这一项设置的影响。左图显示触发频率，右图显示单个品种改变状态的频率。
#
# 两个指标都不等于换手。换手取决于实际交易名义金额，必须先知道头寸大小，而这里从未分配具体头寸规模：状态切换只说明持仓发生变化。两条规则即使切换率完全相同，如果一条按信号确信程度定仓，另一条等额分配，换手也可能相差一个数量级。

# %%
lookback_plot_data = {
    case_study: comparison_df.filter(
        (pl.col("case_study") == case_study)
        & (pl.col("method") == "rolling_percentile")
        & (pl.col("percentile") == OPERATING_PERCENTILE)
    ).sort("window")
    for case_study in CASE_STUDIES
}

# %% [markdown]
# 两幅图对每组预测都使用相同且排序一致的回看窗口网格。

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["Signal rate", "State-transition rate"])
for case_study in CASE_STUDIES:
    data = lookback_plot_data[case_study]
    fig.add_trace(
        go.Scatter(
            x=data["window"].to_list(),
            y=(data["signal_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            mode="lines+markers",
            line=dict(color=CASE_STUDY_COLORS[case_study]),
            marker=dict(color=CASE_STUDY_COLORS[case_study]),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data["window"].to_list(),
            y=(data["transition_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            mode="lines+markers",
            line=dict(color=CASE_STUDY_COLORS[case_study]),
            marker=dict(color=CASE_STUDY_COLORS[case_study]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
# 显示文字：信号触发率和状态切换率随回看窗口长度的变化
fig.update_layout(
    title="Signal rate and state-transition rate by lookback length",
    height=400,
    margin=dict(t=100, r=140),
    legend=dict(x=1.02, y=1.0, xanchor="left", yanchor="top"),
)
# 显示文字：回看窗口（观测数）
fig.update_xaxes(title_text="Lookback (observations)", row=1, col=1)
fig.update_xaxes(title_text="Lookback (observations)", row=1, col=2)
# 显示文字：信号触发率（%）
fig.update_yaxes(title_text="Signal rate (%)", row=1, col=1)
# 显示文字：状态切换率（%）
fig.update_yaxes(title_text="State-transition rate (%)", row=1, col=2)
# 从实际绘图的数据表读取，而不写死某次运行的结果：ROLLING_WINDOWS 是 papermill 参数，因此测试运行与正式生成图表时的横轴可能不同。
_ends = {
    CASE_STUDIES[cs]: (
        lookback_plot_data[cs]["signal_rate"].to_list(),
        lookback_plot_data[cs]["transition_rate"].to_list(),
    )
    for cs in CASE_STUDIES
}
# 使用 `if sig`，不假定一定存在某行：网格是可配置参数；如果某个预测集过短，无法支持任何一个回看窗口，那么图中便没有相应的线，这里也无须生成说明语句。
_sentences = " ".join(
    f"{name}: signal rate {sig[0] * 100:.1f} to {sig[-1] * 100:.1f} percent across the grid, "
    f"state-transition rate {tr[0] * 100:.1f} to {tr[-1] * 100:.1f} percent."
    for name, (sig, tr) in _ends.items()
    if sig and tr
)
# 显示文字：两幅折线图的横轴均为按观测数计的回看窗口长度，每组预测对应一条线。左图显示触发率，右图显示状态切换率。只画出滚动百分位法，并将百分位数固定在 `{OPERATING_PERCENTILE}`，因此只改变窗口。窗口是计算该百分位数所依据的历史范围，改变它就能看出规则以多长的历史作为相对基准会带来什么差异。
show_plotly_with_alt(
    fig,
    (
        "Two line panels against lookback length in observations, one line per prediction "
        "set, signal rate on the left and state-transition rate on the right. Only the "
        "trailing-percentile method is plotted, with its percentile pinned at "
        f"{OPERATING_PERCENTILE} so the sweep varies the window alone. The lookback is the "
        "window that percentile is taken over, so this sweeps how much history the rule "
        "re-centres on."
    ),
)

# %% [markdown]
# <a id="9-what-the-cutoff-buys"></a>
#
# ## 9. 改变阈值能得到什么？
#
# 这次沿另一个方向考察：将回看期固定为网格中最短的窗口，改变百分位数。最短回看期的阈值变动最明显，因此这组设置会展现出最广泛的行为差异。

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["Signal rate", "State-transition rate"])

for case_study in CASE_STUDIES:
    data = comparison_df.filter(
        (pl.col("case_study") == case_study)
        & (pl.col("method") == "rolling_percentile")
        & (pl.col("window") == min(ROLLING_WINDOWS))
    ).sort("percentile")

    fig.add_trace(
        go.Scatter(
            x=data["percentile"].to_list(),
            y=(data["signal_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            mode="lines+markers",
            line=dict(color=CASE_STUDY_COLORS[case_study]),
            marker=dict(color=CASE_STUDY_COLORS[case_study]),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data["percentile"].to_list(),
            y=(data["transition_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            mode="lines+markers",
            line=dict(color=CASE_STUDY_COLORS[case_study]),
            marker=dict(color=CASE_STUDY_COLORS[case_study]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

# 显示文字：信号触发率和状态切换率随百分位阈值的变化
fig.update_layout(
    title="Signal rate and state-transition rate by percentile cutoff",
    height=400,
    margin=dict(t=100, r=140),
    legend=dict(x=1.02, y=1.0, xanchor="left", yanchor="top"),
)
fig.update_xaxes(title_text="Percentile", row=1, col=1)
fig.update_xaxes(title_text="Percentile", row=1, col=2)
# 显示文字：信号触发率（%）
fig.update_yaxes(title_text="Signal rate (%)", row=1, col=1)
# 显示文字：状态切换率（%）
fig.update_yaxes(title_text="State-transition rate (%)", row=1, col=2)
_pct_ends = {}
for case_study in CASE_STUDIES:
    _row = comparison_df.filter(
        (pl.col("case_study") == case_study)
        & (pl.col("method") == "rolling_percentile")
        & (pl.col("window") == min(ROLLING_WINDOWS))
    ).sort("percentile")
    _pct_ends[CASE_STUDIES[case_study]] = (
        _row["signal_rate"].to_list(),
        _row["transition_rate"].to_list(),
    )
_pct_sentences = " ".join(
    f"{name}: signal rate {sig[0] * 100:.1f} down to {sig[-1] * 100:.1f} percent, "
    f"state-transition rate {tr[0] * 100:.1f} down to {tr[-1] * 100:.1f} percent."
    for name, (sig, tr) in _pct_ends.items()
    if sig and tr
)
# 显示文字：两幅折线图以百分位阈值为横轴，从 `{min(PERCENTILES)}` 变到 `{max(PERCENTILES)}`，每个预测集对应一条线。左图显示触发率，右图显示切换率。只画滚动百分位法，并将窗口固定在网格中最短的 `{min(ROLLING_WINDOWS)}` 个观测，因此变化的只有阈值。得分须高于历史窗口的相应百分位数才会触发信号。与回看窗口的图并列展示，方便用同样方式解读规则的两项设置。
show_plotly_with_alt(
    fig,
    (
        f"Two line panels against the percentile cutoff, swept from {min(PERCENTILES)} to "
        f"{max(PERCENTILES)}, one line per prediction set, signal rate on the left and "
        "state-transition rate on the right. Only the trailing-percentile method is plotted, "
        f"with its window pinned at the shortest in the grid, {min(ROLLING_WINDOWS)} "
        "observations, so the sweep varies the cutoff alone. The cutoff is the percentile of "
        "that trailing window a score must exceed to fire. Drawn beside the lookback sweep "
        "so the rule's two settings can be read the same way."
    ),
)

# %% [markdown]
# <a id="10-the-grid-summarized"></a>
#
# ## 10. 参数网格小结
#
# 在整个参数网格上取平均，描述的是网格本身：均值取决于网格包含哪些设置。相比之下，结果的离散程度可以用来判断哪一种方法的行为对自身参数最为敏感，这才是方法本身的特性。

# %%
method_summary = (
    comparison_df.group_by("method")
    .agg(
        [
            pl.col("signal_rate").mean().alias("avg_signal_rate"),
            pl.col("signal_rate").std().alias("std_signal_rate"),
            pl.col("transition_rate").mean().alias("avg_transition_rate"),
            pl.col("transition_rate").std().alias("std_transition_rate"),
            pl.len().alias("n_settings"),
        ]
    )
    .sort("method")
)
method_summary

# %%
rolling_at_operating_point = operating_points.filter(pl.col("method") == "rolling_percentile")
# 显示文字：滚动规则使用 `{OPERATING_WINDOW}` 个观测、第 `{OPERATING_PERCENTILE}` 百分位时，在
print(f"Trailing rule at {OPERATING_WINDOW} observations, p{OPERATING_PERCENTILE}, across the")
# 显示文字：两个预测集上的结果范围如下：
print("two prediction sets:")
# 显示文字：信号触发率：`{rolling_at_operating_point['signal_rate'].min():.1%}` 至 `{rolling_at_operating_point['signal_rate'].max():.1%}`
print(
    f"  signal rate      {rolling_at_operating_point['signal_rate'].min():.1%}"
    f" to {rolling_at_operating_point['signal_rate'].max():.1%}"
)
# 显示文字：状态切换率：`{rolling_at_operating_point['transition_rate'].min():.1%}` 至 `{rolling_at_operating_point['transition_rate'].max():.1%}`
print(
    f"  transition rate  {rolling_at_operating_point['transition_rate'].min():.1%}"
    f" to {rolling_at_operating_point['transition_rate'].max():.1%}"
)

# %% [markdown]
# 同一条规则、同一组参数，应用到两组预测时所得比率却相差很远。这正是不能把一个策略的信号转换参数直接搬到另一个策略上的原因。百分位数描述的是特定的得分分布，不同资产、不同预测期限上训练出的两个模型并不共享同一分布。

# %% [markdown]
# <a id="11-save-the-diagnostics-for-the-backtest-that-follows"></a>
#
# ## 11. 保存诊断结果，供后续回测使用
#
# 将比较结果写入下游笔记本会读取的位置。这样将来选择某项规则时，仍能追溯到当初用于评估信号流的各项测量结果。

# %%
OUTPUT_DIR = get_output_dir(16, "signal_method_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

comparison_df.write_parquet(OUTPUT_DIR / "method_comparison.parquet")
method_summary.write_parquet(OUTPUT_DIR / "method_summary.parquet")
# 显示文字：已写入 `{comparison_df.height}` 行方法及参数组合结果和 `{method_summary.height}` 项汇总
print(f"Wrote {comparison_df.height} method-setting rows and {method_summary.height} summaries")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **转换规则是策略的一部分。** 同一组预测可以产生激活频率和切换频率均不同的信号流。回测报告的收益属于实际使用的信号流，不能脱离转换规则直接归给预测模型。
# 2. **在未经校准的得分上设置固定阈值，就是押注于得分尺度。** 回归训练本身并不保证某个特定位置一定对应得分零，因此即便使用相同的数据训练，某个模型可能永远发出信号，另一个却从不发出信号。相对规则通过构造方式回避这一点：百分位数按相对占比筛选。
# 3. **滚动规则与横截面规则使用不同的参照系。** 这会实质影响持仓。如果所有品种的当前得分相对自身历史都很强，滚动规则可以同时持有全部品种；横截面规则则始终只持有资产池中固定的一部分，无论整个市场如何变化。
# 4. **一次状态转换并不等于一定数量的成交。** 它只说明持仓发生了变化，无法告诉我们买卖了多少。估算成本需要名义成交金额，后者取决于本笔记本之后才确定的头寸规模。把切换率直接当作换手，会高估集中型策略的换手，低估分散型策略的换手。
# 5. **同一设置不能在不同策略间直接照搬。** 相同的回看窗口和阈值在两个预测集上产生了截然不同的触发率。应在自己的得分上重新测量，而非沿用某个笔记本的现成数字。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 本例没有收益与成本，因而不能证明哪条规则更赚钱。即使诊断指标好看，实际交易后仍可能亏损。
# - 两个预测集均为同一模型家族在验证窗口的输出。这里有意固定模型，无法据此判断得分分布不同的模型采用这些规则后会有什么表现。
# - 信号只有开、关两种状态。如果按预测确信程度决定头寸规模，研究对象就变了，切换率的含义也会随之改变。
#
# **下一步：** `09_performance_reporting` 在信号、头寸规模及成本约定都已固定后评估已实现收益。第 16.2 节介绍将信号转换为头寸所需的交易约定。
