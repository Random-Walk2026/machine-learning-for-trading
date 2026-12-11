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
# <a id="safe-model-rollout-a-promotion-gate-a-challenger-has-to-clear"></a>
#
# # 模型安全上线：挑战者必须通过的晋级审查
#
# **第 26 章：MLOps 与治理**
# **执行环境**：本地 `uv`，仅使用 CPU
# **本书对应章节**：第 26 章第 26.4 节
# **前置知识**：第 25 章的部署验证，以及
# 第 26.2-26.3 节的监控流程。
#
# **学习目标**：
# - 让候选模型与已部署模型并行运行，不向候选模型分配资金，并评估
#   它本会持有的投资组合。
# - 在评估开始前写下晋级规则，固定各项阈值，让规则决定结果，
#   而不取决于谁来解读结果。
# - 检查候选模型交易的组合是否仍与它要替换的模型属于同一类型，
#   而不只看业绩数字是否更好。
# - 解读候选模型未通过的晋级审查，指出哪些方面需要改变
#   才能通过。
#
# **影子模式**让候选模型在实时数据上运行，记录它产生的交易，但不分配资金。
# 要用模型从未见过的数据做评估，这是成本最低的办法，付出的代价是时间：
# 影子观察窗口必须足够长，统计量才有意义。
#
# 这里已部署的是案例研究中的普通最小二乘模型，候选模型则是同一参数网格中的岭回归模型。
# 在计算任何业绩指标之前，就已确定两者的角色。两个模型的预测也都从已保存的预测集中读取，
# 因此比较结果完全不受笔记本中各项计算先后顺序的影响。
#
# 下面的晋级审查包含六项标准，候选模型必须全部通过。这里要学的正是这种规则设计：
# 任何一项标准单独来看，都可能被不该部署的模型满足。只看一个数字的规则，
# 终有一天会因为噪声而让模型晋级。

# %%
# 中文说明
# 模型安全上线：在影子模式下，按预先固定的晋级标准评估候选模型。
"""Safe Model Rollout: score a candidate model in shadow mode against a fixed promotion gate."""

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# **比较对象。** `INCUMBENT_CONFIG` 和 `CANDIDATE_CONFIG` 使用注册表中保存的名称，指定案例研究线性模型参数网格中的两种配置。预测哈希按内容寻址，每次重新拟合案例模型都会变化，而配置名称保持不变。因此，笔记本若将哈希值写死，下次上游发生变化时就无法运行。
#
# **评估时段。** `HISTORICAL_START` 和 `HISTORICAL_END` 界定的时段仅用于在评估开始前描述两个模型。`ROLLOUT_START` 和 `ROLLOUT_END` 界定影子评估取样的年份，`SHADOW_SESSIONS` 则指定其中多少个交易日用于观察候选模型。六十三个交易日相当于一个季度，短到交易团队愿意等，也长到足以让夏普比率的估计不至于全是噪声。这里始终不读取案例研究的留出集。
#
# **交易标的。** `TOP_K` 指定每个交易日多空组合每一侧持有的股票数。每侧各持有一百只股票，就需要每个交易日至少对两百只股票排名，否则多空两侧选中的资产会重叠，各期多空收益差都会降至接近零。下面的组合构建程序遇到这种情况会抛出异常。
#
# **晋级要求。** 六项阈值都在这里固定，然后才逐项评估。
#
# `MIN_SHARPE_IMPROVEMENT` 是最小效应量，即年化夏普比率至少要提高多少，才值得承担替换在用模型的成本和风险。它表明多大的改善才有实际意义，取值依据的是这项判断，而非评估数据。
#
# `MAX_P_VALUE` 考察另一个问题：能否将观测到的改善与噪声区分开来。这里要看的是在相同交易日上测得的两个夏普比率之差中的噪声。在六十三个交易日内，单看任一比率，其标准误都接近 `sqrt(252/63)`，约为 2。但如果两个组合对同一股票池的排名几乎相同，它们的大部分噪声也是共有的，取差时便会抵消。因此，检验对两个日收益率序列一起重采样，保持每个交易日一一配对。`N_BOOTSTRAP` 是重采样次数。候选模型可能单凭噪声就达到最小效应量，也可能在统计上显著更好，但改善幅度小到不值得采取行动，因此晋级必须同时满足这两项要求。
#
# `MIN_OBSERVATION_SESSIONS` 是作出晋级决定所需的最短观察窗口，防止候选模型仅凭两周的好表现就提前晋级。
#
# `MIN_SIGNAL_CORRELATION` 和 `MIN_POSITION_AGREEMENT` 用于判断候选模型是否仍与现用模型属于同一类型。如果候选模型的评分与现用模型不相关，或者两个组合的大部分持仓都不同，那么候选模型即使表现更好，采用的也是另一种策略。用它替换现用模型会改变交易团队的风险敞口，这需要由人来决定，不能仅凭夏普比率的比较作出判断。
#
# `MAX_DRAWDOWN_RATIO` 限定候选模型从峰值到谷底的最大损失最多可以比现用模型大多少。候选模型可能靠承担更多风险来提高夏普比率，这项标准就用于识别这种情况。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_1d"
INCUMBENT_CONFIG = "ols"
CANDIDATE_CONFIG = "ridge_a100.0"
HISTORICAL_START = "2010-01-01"
HISTORICAL_END = "2014-12-31"
ROLLOUT_START = "2015-01-01"
ROLLOUT_END = "2015-12-31"
SHADOW_SESSIONS = 63
TOP_K = 100
MIN_SHARPE_IMPROVEMENT = 0.20
MAX_P_VALUE = 0.10
N_BOOTSTRAP = 2_000
MIN_OBSERVATION_SESSIONS = 63
MIN_SIGNAL_CORRELATION = 0.30
MIN_POSITION_AGREEMENT = 0.30
MAX_DRAWDOWN_RATIO = 1.25
TRADING_DAYS_PER_YEAR = 252
MIN_SESSIONS_PER_YEAR = 240
SEED = 42

# %%
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from IPython.display import Markdown, display

from case_studies.utils.uncertainty import compute_paired_uncertainty
from utils.paths import get_case_study_dir, registry_readonly_uri
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, format_pct_axis, show_with_alt

set_global_seeds(SEED)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP_PATH = CASE_DIR / "config" / "setup.yaml"
REGISTRY_DB = Path(os.environ.get("ML4T_REGISTRY_SNAPSHOT", CASE_DIR / "run_log" / "registry.db"))

INCUMBENT = f"linear/{INCUMBENT_CONFIG}"
CANDIDATE = f"linear/{CANDIDATE_CONFIG}"


# %% [markdown]
# <a id="1-fix-who-is-deployed-and-who-is-applying"></a>
#
# ## 1. 事先确定现用模型和候选模型
#
# 在计算任何统计量之前，先在这里分配角色，并为每个角色找到注册表中对应配置的确切预测集。先分配角色，笔记本后续的评估才构成检验。如果看过业绩数字再挑挑战者，挑出来的就已经是筛选结果了。


# %%
@dataclass(frozen=True)
class PredictionIdentity:
    # 中文说明
    # 注册表中记录的某一配置的验证集预测。
    """One configuration's validation predictions, as the registry records them."""

    config_name: str
    training_hash: str
    prediction_hash: str


# %% [markdown]
# 在 URI 中指定 `mode=ro`，并对连接设置 `PRAGMA query_only`，以只读方式打开连接。审查候选模型需要读取案例研究的结果记录，且必须禁止写入。经过这样的设置，SQLite 就会强制执行这一限制。
#
# 这里不能在 URI 中加入 `immutable=1`，因为它作出的是另一项保证：数据库在打开期间不会发生变化。每轮参数扫描都会写入注册表，而以不可变模式打开的连接会跳过加锁并忽略预写日志，因此读到的是最近几次写入之前主文件中的内容：有的行已经被取代，有的表看起来根本不存在。只有下载的产物包中的注册表符合这项保证：`scripts/download_artifacts.py` 验证目录树后，会将其保持为不可写状态。此时还必须设置该标志，因为除非明确告知文件不会变化，否则 WAL 读取器就得创建 `-shm` 辅助文件。`registry_readonly_uri` 通过检查该目录是否仍可被写入，在两种模式之间作出选择。


# %%
def open_registry_readonly(path: Path) -> sqlite3.Connection:
    # 中文说明
    # 打开一个只读且仅允许查询的 SQLite 连接。
    """Open a read-only, query-only SQLite connection."""
    connection = sqlite3.connect(registry_readonly_uri(path), uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


# %% [markdown]
# 仅有注册表记录还不够，预测数据也必须已写入磁盘。如果某条记录对应的 Parquet 文件从未写入，笔记本仍能为角色找到对应记录，直到后续步骤才报错，届时已难以看出原因。


# %%
def load_prediction_identity(config_name: str) -> PredictionIdentity:
    # 中文说明
    # 查找磁盘上与指定线性模型配置对应的验证集预测。
    """Resolve one linear configuration to the validation predictions on disk."""
    query = """
        SELECT tr.config_name, tr.training_hash, ps.prediction_hash
        FROM training_runs tr
        JOIN prediction_sets ps ON tr.training_hash = ps.training_hash
        WHERE tr.family = 'linear'
          AND tr.label = ?
          AND tr.config_name = ?
          AND ps.split = 'validation'
        ORDER BY tr.created_at DESC
    """
    predictions_dir = CASE_DIR / "run_log" / "predictions"
    with open_registry_readonly(REGISTRY_DB) as connection:
        rows = connection.execute(query, (PRIMARY_LABEL, config_name)).fetchall()
    for row in rows:
        if (predictions_dir / row[2] / "predictions.parquet").is_file():
            return PredictionIdentity(*row)
    raise RuntimeError(
        f"{CASE_STUDY_ID} has no validation predictions on disk for linear/{config_name} "
        f"on {PRIMARY_LABEL}."
    )


# %% [markdown]
#
# %%
incumbent = INCUMBENT
candidate = CANDIDATE
INCUMBENT_IDENTITY = load_prediction_identity(INCUMBENT_CONFIG)
CANDIDATE_IDENTITY = load_prediction_identity(CANDIDATE_CONFIG)

identity_summary = pd.DataFrame(
    [
        {
            "role": role,
            "configuration": identity.config_name,
            "training_hash": identity.training_hash,
            "prediction_hash": identity.prediction_hash,
        }
        for role, identity in (
            ("incumbent", INCUMBENT_IDENTITY),
            ("candidate", CANDIDATE_IDENTITY),
        )
    ]
)
identity_summary


# %% [markdown]
# <a id="2-reconstruct-historical-context-and-shadow-streams"></a>
#
# ## 2. 重建历史参照与影子评估数据流
#
# 交易成本取配置中单侧成本区间的中点。两个模型采用相同的成本规则。


# %%
def load_cost_bps(setup_path: Path) -> float:
    # 中文说明
    # 读取交易成本区间的中点，以基点为单位。
    """Load the midpoint transaction cost in basis points."""
    setup = yaml.safe_load(setup_path.read_text())
    low, high = setup["costs"]["per_leg_cost_bps_range"]
    return float((low + high) / 2)


# %% [markdown]
# 加载预测数据时，保留 `symbol` 和 `timestamp` 的标准字段结构，并在拼接数据前标明各自所属的模型。


# %%
def load_run_predictions(run_hash: str, model_label: str) -> pl.LazyFrame:
    # 中文说明
    # 加载一个按内容寻址的预测集。
    """Load one content-addressed prediction set."""
    from case_studies.utils.registry import read_predictions

    frame = read_predictions(CASE_STUDY_ID, run_hash, case_dir=CASE_DIR)
    score_col = "prediction" if "prediction" in frame.columns else "y_score"
    actual_col = "actual" if "actual" in frame.columns else "y_true"
    return frame.lazy().select(
        pl.col("timestamp").cast(pl.Date).alias("timestamp"),
        "symbol",
        pl.col(score_col).alias("score"),
        pl.col(actual_col).alias("actual"),
        pl.lit(model_label).alias("model"),
    )


# %% [markdown]
# 对两个模型的预测流应用相同的指定日期区间。


# %%
def load_predictions(start: str, end: str) -> pd.DataFrame:
    # 中文说明
    # 加载两种配置在同一时段内的预测流。
    """Load both configurations' prediction streams over one interval."""
    date_filter = (pl.col("timestamp") >= pl.lit(pd.Timestamp(start).date())) & (
        pl.col("timestamp") <= pl.lit(pd.Timestamp(end).date())
    )
    frames = [
        load_run_predictions(INCUMBENT_IDENTITY.prediction_hash, INCUMBENT).filter(date_filter),
        load_run_predictions(CANDIDATE_IDENTITY.prediction_hash, CANDIDATE).filter(date_filter),
    ]
    result = pl.concat(frames).collect().to_pandas()
    result["timestamp"] = pd.to_datetime(result["timestamp"])
    return result


# %% [markdown]
# 覆盖范围检查要求两个模型覆盖相同的观测交易日，且覆盖的时段几乎贯穿指定的整个日历区间。


# %%
def validate_coverage(frame: pd.DataFrame, start: str, end: str) -> None:
    # 中文说明
    # 模型数据流未覆盖指定区间时，报错并停止处理。
    """Fail closed when model streams do not cover the requested interval."""
    coverage = frame.groupby("model")["timestamp"].agg(["min", "max", "nunique"])
    assert coverage["min"].nunique() == 1 and coverage["max"].nunique() == 1

    observed_start = coverage["min"].iloc[0]
    observed_end = coverage["max"].iloc[0]
    requested_start = pd.Timestamp(start)
    requested_end = pd.Timestamp(end)
    expected_sessions = MIN_SESSIONS_PER_YEAR * (requested_end.year - requested_start.year + 1)
    assert requested_start <= observed_start <= requested_start + pd.Timedelta(days=7)
    assert requested_end - pd.Timedelta(days=7) <= observed_end <= requested_end
    assert coverage["nunique"].min() >= expected_sessions


# %% [markdown]
# 两个模型按相同规则构建组合：每个交易日做多评分最高的 `TOP_K` 只股票，每只权重为 `1/TOP_K`，同时以相同的头寸规模做空评分最低的 `TOP_K` 只股票，因此多空两侧的美元金额相等。交易成本按换手率计收，换手率按各模型相对于自身上一期持仓的变化计算，因此每个模型只承担自己的调仓成本。
#
# 要使组合符合上述定义，必须满足三个条件。任一条件不满足，程序都会抛出异常，以免组合在不知不觉中偏离定义：
#
# - **至少有 `2 * TOP_K` 只股票参与排名。** 少于这个数量，多空两侧选出的资产就会重叠，多头权重会覆盖空头权重。组合不再保持美元中性，各期多空收益差都会降至接近零，下面的晋级审查会据此判定候选模型没有优势。
# - **同一侧不能重复持有同一只股票。** 权重逐项写入字典，同一只股票的第二行记录会覆盖第一行。这样一来，该侧持有的股票少于 `TOP_K` 只，每只的权重仍为 `1/TOP_K`，而计算收益率时却会把重复记录算两次。
# - **多空两侧不能持有同一只股票。** 同时做多和做空一只股票，其净敞口为零，却仍在两侧各占一个名额。


# %%
def build_portfolio_stream(predictions: pd.DataFrame, top_k: int, cost_bps: float) -> pd.DataFrame:
    # 中文说明
    # 根据预测排名构建多空组合的每日净收益率序列。
    """Construct daily net long-short returns from ranked predictions."""
    rows: list[dict[str, object]] = []
    previous_weights: dict[str, dict[str, float]] = {}

    for (model_name, timestamp), frame in predictions.groupby(["model", "timestamp"], sort=True):
        ranked = frame.sort_values("score")
        if ranked["symbol"].nunique() < 2 * top_k:
            raise ValueError(
                f"{model_name} on {timestamp:%Y-%m-%d} ranks {ranked['symbol'].nunique()} "
                f"symbols, fewer than the {2 * top_k} a top-{top_k} against bottom-{top_k} "
                f"book needs. Lower TOP_K or widen the universe."
            )
        short = ranked.head(top_k)
        long = ranked.tail(top_k)
        for leg_name, leg in (("short", short), ("long", long)):
            if leg["symbol"].nunique() != top_k:
                raise ValueError(
                    f"{model_name} on {timestamp:%Y-%m-%d}: the {leg_name} leg holds "
                    f"{leg['symbol'].nunique()} distinct symbols across {len(leg)} rows."
                )
        if set(short["symbol"]) & set(long["symbol"]):
            raise ValueError(f"{model_name} on {timestamp:%Y-%m-%d}: long and short legs overlap.")
        weights = {symbol: -1 / top_k for symbol in short["symbol"]}
        weights.update({symbol: 1 / top_k for symbol in long["symbol"]})
        previous = previous_weights.get(model_name, {})

        turnover = 0.5 * sum(
            abs(weights.get(symbol, 0.0) - previous.get(symbol, 0.0))
            for symbol in set(weights) | set(previous)
        )
        rows.append(
            {
                "model": model_name,
                "timestamp": timestamp,
                "net_return": float(long["actual"].mean() - short["actual"].mean())
                - turnover * cost_bps / 10_000,
                "long_assets": set(long["symbol"]),
                "short_assets": set(short["symbol"]),
            }
        )
        previous_weights[model_name] = weights

    return pd.DataFrame(rows).sort_values(["model", "timestamp"]).reset_index(drop=True)


# %% [markdown]
# <a id="describe-both-models-before-the-evaluation-starts"></a>
#
# ### 在评估开始前描述两个模型
#
# 这里的信息系数是每个交易日的评分与所预测收益率之间的秩相关系数，先逐日计算，再在历史区间内取平均。采用秩相关而非常规相关，是因为多空组合只使用排名。逐日计算，是因为模型的任务是对同一天有报价的股票进行相对排名，而逐日相关系数衡量的正是这种横截面关系。
#
# 这个指标只用于描述两个模型，不参与决策：前面已确定各自的角色，后面的晋级审查也只依据影子窗口内的表现。


# %%
historical_predictions = load_predictions(HISTORICAL_START, HISTORICAL_END)
rollout_predictions = load_predictions(ROLLOUT_START, ROLLOUT_END)
validate_coverage(historical_predictions, HISTORICAL_START, HISTORICAL_END)
validate_coverage(rollout_predictions, ROLLOUT_START, ROLLOUT_END)

historical_daily_ic = (
    pl.from_pandas(historical_predictions)
    .group_by(["model", "timestamp"])
    .agg(pl.corr("score", "actual", method="spearman").alias("ic"))
    .filter(pl.col("ic").is_finite())
    .to_pandas()
)
historical_ic_context = (
    historical_daily_ic.groupby("model", as_index=False)["ic"]
    .mean()
    .rename(columns={"ic": "mean_daily_spearman_ic"})
    .assign(role=lambda frame: frame["model"].map({incumbent: "incumbent", candidate: "candidate"}))
    .sort_values("model")
    .reset_index(drop=True)
)
historical_ic_context[["role", "model", "mean_daily_spearman_ic"]]


# %% [markdown]
# <a id="3-run-the-candidate-without-capital"></a>
#
# ## 3. 在不分配资金的情况下运行候选模型
#
# 影子窗口取上线评估年度内两个模型共同覆盖的前 `SHADOW_SESSIONS` 个交易日。交易日 $t$ 收盘后生成的评分与 `fwd_ret_1d` 配对。`02_labels` 用相邻两个*复权收盘价*计算这一远期收益率，因此评估评分时，考察的是从当日收盘到下一交易日收盘的价格变动。任何评分都不会用生成它的那根 K 线来评估，否则就相当于按模型不可能成交的价格给它计算业绩。
#
# 值得指出的错位发生在另一端。案例策略在收盘时作出决策，在下一交易日开盘时入场，而收盘到收盘的标签包含这一入场方式无法获取的隔夜价格变动。因此，下文的每个收益率都是根据标签对这类组合收益率作的近似估计，并非实测值。
#
# 这既影响收益率水平，也影响模型之间的比较。两个模型持有的股票不同，计入标签的隔夜涨跌也不同，从两者中各自扣除这部分收益，调整幅度不会相同。因此，晋级审查中的夏普比率差是两个代理值之差。要测量实际差值，需要开盘价以及用开盘价构建的标签，这就要修改案例研究的标签构建方法，而非修改本笔记本。


# %%
rollout_dates = sorted(rollout_predictions["timestamp"].unique())
shadow_dates = rollout_dates[:SHADOW_SESSIONS]
assert len(shadow_dates) == SHADOW_SESSIONS

shadow_predictions = rollout_predictions[rollout_predictions["timestamp"].isin(shadow_dates)].copy()
shadow_stream = build_portfolio_stream(shadow_predictions, TOP_K, load_cost_bps(SETUP_PATH))
shadow_pivot = shadow_stream.pivot(
    index="timestamp", columns="model", values="net_return"
).reset_index()

assert len(shadow_pivot) == SHADOW_SESSIONS
shadow_pivot.head()


# %% [markdown]
# 计算年化夏普比率时，先用日收益率的均值除以其标准差，再乘以每年交易日数的平方根。这里采用样本标准差，这也符合用六十三个观测值进行估计的要求。


# %%
def annualized_sharpe(returns: pd.Series) -> float:
    # 中文说明
    # 根据日收益率计算年化夏普比率。
    """Compute annualized Sharpe from daily returns."""
    standard_deviation = returns.std(ddof=1)
    if standard_deviation == 0:
        return 0.0
    return float(np.sqrt(TRADING_DAYS_PER_YEAR) * returns.mean() / standard_deviation)


# %% [markdown]
# 这里的回撤是净收益率复利累积后，从峰值到随后谷底的最大跌幅。


# %%
def max_drawdown(returns: pd.Series) -> float:
    # 中文说明
    # 计算收益率序列的最大回撤。
    """Compute the maximum drawdown of a return stream."""
    equity = (1 + returns).cumprod()
    return float((equity / equity.cummax() - 1).min())


# %% [markdown]
# <a id="measure-how-far-the-candidate-has-moved-from-the-incumbent"></a>
#
# ### 衡量候选模型与现用模型的差异
#
# 晋级审查使用两个指标。*信号相关性*是两个模型评分之间的秩相关系数，先在每个交易日内计算，再取平均，反映两个模型在一个典型交易日对股票的排序是否一致。*持仓一致度*是当日两个组合共同持有的股票数占至少一个组合持有的股票总数的比例，反映根据排名选取两端的股票后，得到的敞口是否相同。
#
# 先逐日计算相关系数再取平均，而不把所有股票和交易日合并起来计算一个相关系数，才能衡量排名的一致性。合并计算的相关系数主要受两个模型评分水平是否随日期同步变化的影响。即使两个模型的每日评分水平走势非常接近，它们在每个交易日内的排序仍可能不同，而多空组合用到的只有当日的排序。
#
# 两项指标衡量的内容不同。即使两个模型的排名几乎完全相同，在为一侧选取一百只股票时，也可能在入选边界处选中不同的股票。反过来，即使秩相关性一般，只要两个模型在排名两端的判断一致，持仓仍可能高度重叠。


# %%
shadow_pair = shadow_predictions.pivot_table(
    index=["timestamp", "symbol"], columns="model", values="score"
).dropna()
per_session_rank_correlation = shadow_pair.groupby("timestamp").apply(
    lambda frame: frame[incumbent].corr(frame[candidate], method="spearman"),
    include_groups=False,
)
signal_correlation = float(per_session_rank_correlation.mean())

shadow_positions = shadow_stream.pivot(
    index="timestamp", columns="model", values=["long_assets", "short_assets"]
)
position_agreement = []
for timestamp in shadow_positions.index:
    incumbent_assets = (
        shadow_positions.loc[timestamp, ("long_assets", incumbent)]
        | shadow_positions.loc[timestamp, ("short_assets", incumbent)]
    )
    candidate_assets = (
        shadow_positions.loc[timestamp, ("long_assets", candidate)]
        | shadow_positions.loc[timestamp, ("short_assets", candidate)]
    )
    position_agreement.append(
        len(incumbent_assets & candidate_assets) / len(incumbent_assets | candidate_assets)
    )


# %% [markdown]
# <a id="score-the-shadow-books"></a>
#
# ### 评估影子组合的业绩
#
# 这里列出的是各组合本会取得的收益率。由于没有分配资金，这些盈亏都没有实际发生。回撤取窗口内净收益率复利累积后从峰值到随后谷底的最大跌幅。


# %%
shadow_stats = pd.DataFrame(
    [
        {
            "model": model,
            "shadow_sharpe": annualized_sharpe(shadow_pivot[model]),
            "shadow_total_return": (1 + shadow_pivot[model]).prod() - 1,
            "shadow_max_drawdown": max_drawdown(shadow_pivot[model]),
        }
        for model in (incumbent, candidate)
    ]
)
shadow_stats


# %% [markdown]
# <a id="test-the-difference-on-paired-sessions"></a>
#
# ### 按交易日配对检验差异
#
# 配对检验以连续交易日为块进行重采样，对两个组合使用相同的索引，因此每次都在相同的交易日比较两个模型，并记录夏普比率之差。这些差值的离散程度反映晋级审查中这项比较的不确定性。这里使用双侧 p 值：将重采样得到的差值减去其均值以进行中心化，再计算其中与零的距离至少达到观测差值绝对值的比例。


# %%
paired_test = compute_paired_uncertainty(
    shadow_pivot[candidate].to_numpy(),
    shadow_pivot[incumbent].to_numpy(),
    periods_per_year=TRADING_DAYS_PER_YEAR,
    label=PRIMARY_LABEL,
    n_boot=N_BOOTSTRAP,
    seed=SEED,
)
# 显示文字：夏普比率差 `{paired_test['sharpe_diff']:+.3f}`，配对 95% 区间 [`{paired_test['sharpe_diff_ci95_lo']:+.3f}`, `{paired_test['sharpe_diff_ci95_hi']:+.3f}`]，p = `{paired_test['p_value']:.3f}`（块长度为 `{paired_test['bootstrap_block_length']:.0f}` 个交易日）
print(
    f"Sharpe difference {paired_test['sharpe_diff']:+.3f}, paired 95% interval "
    f"[{paired_test['sharpe_diff_ci95_lo']:+.3f}, {paired_test['sharpe_diff_ci95_hi']:+.3f}], "
    f"p = {paired_test['p_value']:.3f} "
    f"(block length {paired_test['bootstrap_block_length']:.0f} sessions)"
)
# 显示文字：两个组合的日收益率相关系数：`{shadow_pivot[candidate].corr(shadow_pivot[incumbent]):.3f}`
print(
    "Daily return correlation between the two books: "
    f"{shadow_pivot[candidate].corr(shadow_pivot[incumbent]):.3f}"
)


# %% [markdown]
# <a id="4-apply-the-promotion-gate"></a>
#
# ## 4. 执行晋级审查
#
# 在上述任何数字算出之前，六项阈值就已在设置单元格中固定。六项都达标，候选模型才能晋级。之所以要求同时满足各项标准，而不计算综合得分，是因为有些模型即使通过其他检查，也不该部署，每项标准都针对一种这样的情况：夏普比率的提高可能是靠承担更多风险换来的，可能落在估计本身的噪声范围内，也可能确有改善，但所用策略已不再是交易团队批准的策略。


# %%
@dataclass(frozen=True)
class PromotionCriteria:
    # 中文说明
    # 候选模型退出影子模式必须满足的条件。
    """What a candidate has to clear to leave shadow mode."""

    min_sharpe_improvement: float = MIN_SHARPE_IMPROVEMENT
    max_p_value: float = MAX_P_VALUE
    min_observation_sessions: int = MIN_OBSERVATION_SESSIONS
    min_signal_correlation: float = MIN_SIGNAL_CORRELATION
    min_position_agreement: float = MIN_POSITION_AGREEMENT
    max_drawdown_ratio: float = MAX_DRAWDOWN_RATIO


# %% [markdown]
# 将每项观测值与预先为其设定的阈值比较。六行必须全部通过才能晋级，因此下表就是完整的审计记录：读者可以看出哪项标准决定了结果，以及观测值距离阈值有多远。


# %%
criteria = PromotionCriteria()
candidate_row = shadow_stats.loc[shadow_stats["model"] == candidate].iloc[0]
incumbent_row = shadow_stats.loc[shadow_stats["model"] == incumbent].iloc[0]
sharpe_improvement = float(candidate_row["shadow_sharpe"] - incumbent_row["shadow_sharpe"])
drawdown_ratio = float(
    abs(candidate_row["shadow_max_drawdown"]) / max(abs(incumbent_row["shadow_max_drawdown"]), 1e-6)
)
mean_position_agreement = float(np.mean(position_agreement))


# %% [markdown]
# 审计表保留了观测值、预先固定的要求和逐项检查结果，据此可以追溯最终决定的依据。


# %%
promotion_checks = pd.DataFrame(
    [
        (
            "Sharpe improvement",
            sharpe_improvement,
            criteria.min_sharpe_improvement,
            sharpe_improvement >= criteria.min_sharpe_improvement,
        ),
        (
            "Sharpe difference p-value",
            paired_test["p_value"],
            criteria.max_p_value,
            paired_test["p_value"] <= criteria.max_p_value,
        ),
        (
            "Observation sessions",
            len(shadow_dates),
            criteria.min_observation_sessions,
            len(shadow_dates) >= criteria.min_observation_sessions,
        ),
        (
            "Signal correlation",
            signal_correlation,
            criteria.min_signal_correlation,
            signal_correlation >= criteria.min_signal_correlation,
        ),
        (
            "Position agreement",
            mean_position_agreement,
            criteria.min_position_agreement,
            mean_position_agreement >= criteria.min_position_agreement,
        ),
        (
            "Drawdown ratio",
            drawdown_ratio,
            criteria.max_drawdown_ratio,
            drawdown_ratio <= criteria.max_drawdown_ratio,
        ),
    ],
    columns=["criterion", "observed", "required", "passed"],
)
promotion_checks


# %% [markdown]
# 最终决定由表中的六行结果共同确定。决定直接从表中得出，无须预先写死，因此重建案例研究后再运行笔记本，报告的就是重建后实际得到的结果。
#
# 在看最终决定之前，表中有两点值得留意。信号相关性和持仓一致度都很高，说明这个候选模型只是对现用模型的小幅调整，并未换成另一类模型，因此这两项标准都没有左右本次结果。这是常见的情况：这两项标准针对的是来自不同模型族的候选模型，同族候选模型通过这两项检查并不需要付出额外代价。
#
# 此外，两个组合在这个窗口内都出现了亏损。两个负夏普比率之间的改善，仍然是比率本身的改善，却不能证明其中任何一个模型值得部署。这套晋级标准没有考察现用模型是否应该继续运行，那是一个独立的问题，不适合用晋级审查来回答。


# %%
promotion_passed = bool(promotion_checks["passed"].all())
failed = promotion_checks.loc[~promotion_checks["passed"], "criterion"].tolist()

# 显示文字：**决定：`{('promote' if promotion_passed else 'hold in shadow')}`。**
# 在 `{len(shadow_dates)}` 个影子交易日内，``{incumbent}`` 的年化夏普比率为
# `{incumbent_row['shadow_sharpe']:.2f}`，``{candidate}`` 的年化夏普比率为
# `{candidate_row['shadow_sharpe']:.2f}`，差值为 `{sharpe_improvement:+.2f}`，要求的改善幅度为
# `{criteria.min_sharpe_improvement:.2f}`。
# `{('Every criterion is met, so the candidate leaves shadow mode.' if promotion_passed else 'Unmet: ' + ', '.join(failed) + '. The candidate receives no capital.')}`
display(
    Markdown(
        f"""
**Decision: {"promote" if promotion_passed else "hold in shadow"}.**
Over {len(shadow_dates)} shadow sessions, `{incumbent}` records an annualized Sharpe of
{incumbent_row["shadow_sharpe"]:.2f} and `{candidate}` records
{candidate_row["shadow_sharpe"]:.2f}, a difference of {sharpe_improvement:+.2f} against a
required {criteria.min_sharpe_improvement:.2f}.
{
            "Every criterion is met, so the candidate leaves shadow mode."
            if promotion_passed
            else "Unmet: " + ", ".join(failed) + ". The candidate receives no capital."
        }
"""
    )
)


# %% [markdown]
# <a id="5-look-at-what-the-gate-decided-on"></a>
#
# ## 5. 查看晋级决定的依据
#
# 两幅图回答不同的问题。第一幅图展示两个组合在影子窗口内的业绩走势。读者在采信由这段数据算出的任何汇总统计量之前，都需要先了解这段走势。第二幅图将观测到的夏普比率差及其配对区间与晋级阈值放在一起比较，因为晋级审查看的并不是哪条收益曲线的终点更高。


# %%
shadow_growth = shadow_pivot.assign(
    **{
        incumbent: (1 + shadow_pivot[incumbent]).cumprod() - 1,
        candidate: (1 + shadow_pivot[candidate]).cumprod() - 1,
    }
)

# %% [markdown]
# 第一幅图展示两个影子组合扣除成本后按复利计算的累计收益率。


# %%
def draw_shadow_panel(ax) -> None:
    # 中文说明
    # 绘制两个组合在影子窗口内的累计净收益率。
    """Draw both books' cumulative net return over the shadow window."""
    ax.plot(
        shadow_growth["timestamp"],
        shadow_growth[incumbent],
        color=COLORS["neutral"],
        label=f"{incumbent} (incumbent)",
    )
    ax.plot(
        shadow_growth["timestamp"],
        shadow_growth[candidate],
        color=COLORS["blue"],
        linestyle="--",
        label=f"{candidate} (candidate)",
    )
    # 显示文字：累计影子收益率：现用模型与候选模型对比
    # 显示文字：自 `{ROLLOUT_START}` 起的 `{SHADOW_SESSIONS}` 个交易日；做多排名前 `{TOP_K}` 只股票，做空排名后 `{TOP_K}` 只股票，已扣除成本
    add_message_title(
        ax,
        "Cumulative shadow return, incumbent against candidate",
        subtitle=(
            f"{SHADOW_SESSIONS} sessions from {ROLLOUT_START}; "
            f"top-{TOP_K} against bottom-{TOP_K}, net of costs"
        ),
    )
    # 显示文字：影子评估日期
    ax.set_xlabel("Shadow date")
    # 显示文字：累计净收益率 (%)
    ax.set_ylabel("Cumulative net return (%)")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    format_pct_axis(ax)
    ax.legend()


# %% [markdown]
# 第二幅图将观测到的夏普比率改善幅度直接与晋级门槛比较。
# 误差线表示上文输出的配对区间。如果区间延伸至零以下，数据就不能排除候选模型表现更差的可能。


# %%
def draw_hurdle_panel(ax) -> None:
    # 中文说明
    # 绘图比较观测到的夏普比率改善幅度与固定的晋级门槛。
    """Draw observed Sharpe improvement against the fixed promotion hurdle."""
    interval = (paired_test["sharpe_diff_ci95_lo"], paired_test["sharpe_diff_ci95_hi"])
    ax.barh(
        ["Observed lift"],
        [sharpe_improvement],
        xerr=[[sharpe_improvement - interval[0]], [interval[1] - sharpe_improvement]],
        color=COLORS["blue"],
        ecolor=COLORS["neutral"],
        capsize=6,
        height=0.45,
    )
    ax.axvline(
        criteria.min_sharpe_improvement,
        color=COLORS["negative"],
        linestyle="--",
        linewidth=1.5,
        label=f"Required: {criteria.min_sharpe_improvement:.2f}",
    )
    ax.annotate(
        f"{sharpe_improvement:.3f}",
        (sharpe_improvement, 0.3),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        color=COLORS["blue"],
    )
    # 显示文字：观测到的夏普比率差与晋级阈值的比较
    # 显示文字：影子窗口内候选模型减去现用模型的年化夏普比率差及其配对 95% 区间
    add_message_title(
        ax,
        "Observed Sharpe difference against the required threshold",
        subtitle=(
            "Candidate minus incumbent, annualized over the shadow window, "
            "with its paired 95% interval"
        ),
    )
    # 显示文字：年化夏普比率改善幅度
    ax.set_xlabel("Annualized Sharpe improvement")
    low = min(0.0, interval[0])
    high = max(criteria.min_sharpe_improvement, interval[1])
    margin = 0.1 * (high - low)
    ax.set_xlim(low - margin, high + margin)
    ax.axvline(0.0, color=COLORS["neutral"], linewidth=0.8)
    ax.set_ylim(-0.7, 0.7)
    ax.legend(loc="upper right")


# %% [markdown]
# 将两幅图绘在同一页，便于对照业绩走势与以此为依据的晋级决定。


# %%
# 一根水平条只需占三分之一的高度，无须占一半。
fig, axes = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["dual_v"],
    gridspec_kw={"height_ratios": [3, 1]},
    constrained_layout=True,
)
draw_shadow_panel(axes[0])
draw_hurdle_panel(axes[1])
# 显示文字：两幅图上下排列。上图以日期为横轴，以百分比表示影子窗口内的累计净收益率，灰色实线代表现用模型，蓝色虚线代表候选模型。下图用一根水平条表示候选模型相对于现用模型的年化夏普比率改善幅度，并标出具体数值。误差线表示配对自助法得到的 95% 区间，零值处有一条细竖线，晋级阈值处有一条竖向虚线。
show_with_alt(
    fig,
    "Two stacked panels. Upper: cumulative net return over the shadow window for the "
    "incumbent as a solid grey line and the candidate as a dashed blue line, both as "
    "percentages against a date axis. Lower: a single horizontal bar giving the candidate's "
    "annualized Sharpe improvement over the incumbent, annotated with its value, with an "
    "error bar spanning its paired-bootstrap 95% interval, a thin vertical line at zero and a "
    "dashed vertical line at the threshold promotion requires.",
)


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. 在评估运行之前写下晋级规则。看过结果才选定的阈值起不到门槛作用；在本笔记本中，唯有先定阈值、后做评估的执行顺序，才能将两种做法区分开来。
# 2. 要求改善幅度足够大，并且能与噪声区分开来，将这两点分开检查。最小效应量规定多大的改善才值得更换模型。噪声检验应针对配对差值：如果两个组合对相同股票的排序几乎一致，大部分抽样误差就是共有的，因此两个夏普比率之差所含的噪声远少于任一比率自身的噪声。若对未配对的估计值做检验，几乎检测不出差异。
# 3. 检查候选模型是否仍在执行同一策略。评分与现用模型相关、持仓也有重叠，才称得上模型升级。如果缺少这两点，同样的业绩数字描述的就是另一种敞口，是否接受需要由人决定。
# 4. 按每个模型自身的换手率计收成本。交易更频繁的候选模型可能毛收益更高，净收益反而更低，晋级审查必须看净收益。
# 5. 让候选模型留在影子模式，本身就是完整的决定，并非推迟决定。只要有一项标准未满足，就不进入分阶段上线或 A/B 测试。候选模型继续在不分配资金的情况下运行，直至通过审查或被撤回。
#
# **已知局限**
#
# - 用已保存的验证集预测划出的影子窗口不同于实时影子模式。候选模型没有经历过订单排队、成交或数据中断，而发现这类问题正是影子模式的用途之一。
# - 这里的收益率全部来自收盘到收盘的标签，而案例策略在下一交易日开盘时入场。两个模型持有的股票不同，计入的隔夜涨跌也不同，因此无论各自的收益率水平还是两者的差异，都只是代理值。
# - 六十三个交易日只覆盖一个股票池在某一年中的一个季度。晋级阈值的设计有其依据，但具体数值未经校准。交易团队应根据自身以往的晋级决定及其结果来设定阈值。
# - 这里的组合是简单的等权多空组合，按排名选股，每侧使用固定费率。案例研究回测的是另一种策略，不能把这里的收益率当作那种策略的收益率。
# - 持仓一致度按两个组合所持股票的并集计算，因此即使一个模型做多某只股票、另一个模型做空同一只股票，也会计为一致。
#
# **下一步**：参见 `04_circuit_breakers`，了解模型取得实盘运行资格后，系统如何通过控制措施保护它们。
