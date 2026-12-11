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
#     display_name: Python 3.12 (BSTS, quiet)
#     language: python
#     name: bsts-quiet
# ---

# %% [markdown]
# <a id="fed-announcement-event-study-with-bsts"></a>
#
# # 使用贝叶斯结构时间序列研究美联储公告事件
#
# **第 15 章：因果机器学习**
# **Docker 镜像**：`ml4t-py312`
# **对应章节**：BSTS 理论与事件研究方法见第 15.5 节。
#
# > **需要 `ml4t-py312` 镜像。** `tfcausalimpact` 是基于 TensorFlow Probability 的 BSTS 包，不支持主镜像 `ml4t` 所用的 Python 版本，因此本笔记本改在 `py312` 镜像中运行：
# >
# > ```bash
# > docker compose --profile py312 run --rm py312 \
# >     /opt/bsts/bin/python 15_causal_estimation/06_fed_announcement_bsts.py
# > ```
#
# <a id="purpose"></a>
#
# ## 目的
# 本笔记本通过**贝叶斯结构时间序列（BSTS）**事件研究，衡量美联储公告对债券 ETF 的因果影响，完整展示构建反事实、选择对照序列以及使用安慰剂检验进行验证的过程。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - LO1：用 BSTS 模型从数据中构建反事实。
# - LO2：选择能避免溢出污染的适当对照序列。
# - LO3：衡量累积效应，解读后验可信区间。
# - LO4：用安慰剂检验验证事件研究结果。
#
# <a id="cross-references"></a>
#
# ## 相关内容
# - **上游**：ETF 资产范围数据（第 3 章）、宏观数据（第 5 章）。
# - **下游**：策略评估（第 16 章）、风险事件（第 19 章）。
# - **相关笔记本**：[`01_library_overview`](01_library_overview.ipynb)（工具库选择）、[`07_tigramite_time_series`](07_tigramite_time_series.ipynb)（时间序列）。
#
# <a id="key-concepts"></a>
#
# ## 核心概念
# 1. **反事实构建**：构造一个“合成对应序列”，估计如果事件没有发生，市场原本会怎样。
# 2. **对照序列选择**：选择与目标相关、又不受事件影响的时间序列。
# 3. **因果影响衡量**：比较实际结果与反事实的差值。
# 4. **安慰剂验证**：检查模型是否会产生假阳性。
#
# **前置条件**：工具背景见 [`01_library_overview`](01_library_overview.ipynb)；ETF 的 OHLCV 数据来自第 2 章流水线。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 用 BSTS 衡量联邦公开市场委员会（FOMC）公告对债券 ETF 的因果影响。
"""Measure the causal impact of FOMC announcements on bond ETFs with BSTS."""

import importlib
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.patches import Patch

from data.etfs.loader import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

_saved_stderr_fd = os.dup(2)
_null_fd = os.open(os.devnull, os.O_WRONLY)
os.dup2(_null_fd, 2)
try:
    tf = importlib.import_module("tensorflow")
    CausalImpact = importlib.import_module("causalimpact").CausalImpact
finally:
    os.dup2(_saved_stderr_fd, 2)
    os.close(_null_fd)
    os.close(_saved_stderr_fd)

tf.config.set_visible_devices([], "GPU")
tf.get_logger().setLevel("ERROR")


# %%
# 实际运行的默认参数；持续集成时由 Papermill 注入替代值

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# <a id="window-length-justification-brodersen-et-al-2015"></a>
#
# ### 选择窗口长度的依据（Brodersen 等，2015）
#
# **事件前窗口（60 个交易日，约 3 个月）**：
# - 足够长，可以学习稳定的目标与对照关系。
# - 也足够短，可减少市场状态改变的影响（美联储政策周期约 6 个月）。
# - 本笔记本仅报告 60 天基准。由于 BSTS 的 MCMC 拟合耗时较长，留给读者自行考察 pre_days ∈ {45, 60, 90} 与 post_days ∈ {10, 20, 30} 的敏感性。
#
# **事件后窗口（20 个交易日，约 1 个月）**：
# - 给债券市场留出 2–3 周重新定价。
# - 捕捉政策向收益率的完整传导。
# - 兼顾捕捉影响与避免后续事件污染两项目标。
#
# <a id="causal-design-contract"></a>
#
# ## 因果分析设计
#
# | 要素 | 本笔记本的设定 |
# |---|---|
# | 观测单位 | IEF 与对照 ETF 所构成面板中的一个交易日 |
# | 处理 | 事件日期的 FOMC 公告（离散事件） |
# | 结果 | IEF 在事件后 20 个交易日窗口内的累计异常对数收益 |
# | 控制变量 | 将 VEA、EFA、DBC 的日对数收益作为 BSTS 反事实模型的输入 |
# | 效应修饰变量 | 无，为每个 FOMC 日期单独做事件研究 |
# | 识别假设 | 事件前对照序列与 IEF 联动，同时在事件后窗口中*不受 FOMC 事件影响* |
# | 主要失效情形 | 对照序列受溢出影响（美联储会冲击美元与全球风险，国际 ETF 并非不受影响）；其他宏观数据发布污染安慰剂日期；日线混合公告前后的交易 |
# | 估计目标 | 可归因于 FOMC 事件的累计异常对数收益，并报告 BSTS 后验可信区间 |
#
# 面板实际由参数单元中的 `TARGET_ETF` 和 `CONTROL_ETFS` 决定。表格描述的是已提交运行采用的正式默认设置：将 IEF 与 VEA、EFA、DBC 比较。改变这些参数后，观测单位、结果和控制变量也会随之改变。
#
# FOMC 决议在收盘前公布，所以事件日从上一日收盘到当日收盘的收益，既有公告前当日的交易，也有公告发布后的反应。这种时间口径是估计目标的一部分，不能据此认为公告发生时就已经知道当日完整收益。
#
# <a id="control-selection-rationale"></a>
#
# ### 对照选择的依据
#
# 美联储决议可能影响广泛的美国金融市场。用 SPY 或 VNQ 作对照会有问题，因为它们也可能对同一公告做出反应。选择逻辑依赖国际资产和商品两类资产，而不局限于具体代码，因此 `CONTROL_ETFS` 应同时覆盖两类。默认设置和持续集成运行采用的替代面板，都使用两个国际资产对照和一个商品对照。默认的选择为：
# - **国际 ETF**（VEA、EFA）：因全球风险因素而与目标相关，但受 FOMC 的影响较间接，因为后者针对美国政策利率。
# - **商品**（DBC）：受美元影响，但传导机制不同。
#
# **注意：对照确实可能受影响。** 这个对照集只是*较为合理*，不能保证完全不受影响。FOMC 公告可通过跨境资本流动与美元融资渠道，推动美元、全球风险偏好、全球收益率及商品价格。下文的安慰剂检验与逐事件溢出检验有助于界定残余污染。更保守的设计可采用非美国主权债券 ETF，或采用不含 ETF 控制变量的局部水平模型，并使用更长的事件前窗口。

# %% tags=["parameters"]
# 实际运行的默认参数；持续集成时由 Papermill 注入替代值
SEED = 42
PRE_PERIOD_DAYS = 60
POST_PERIOD_DAYS = 20
START_DATE = "2020-01-01"
END_DATE = "2024-06-01"
TARGET_ETF = "IEF"
# 对照 ETF：国际资产与商品（选择依据见上文）
CONTROL_ETFS = ["VEA", "EFA", "DBC"]
# 零表示使用配置的全部日期；持续集成会注入较小的正数上限。
MAX_FOMC_EVENTS = 0
MAX_PLACEBO_DATES = 0

# %%
set_global_seeds(SEED)
tf.random.set_seed(SEED)

# 选定的 FOMC 公告日期
FOMC_EVENTS = [
    ("2023-03-22", "25bp hike amid banking stress"),
    ("2023-07-26", "25bp hike"),
    ("2023-11-01", "Hold decision"),
    ("2024-03-20", "Hold, revised projections"),
]

# 选定的没有 FOMC 公告的交易日
PLACEBO_DATES = [
    "2023-02-15",
    "2023-04-12",
    "2023-05-10",
    "2023-06-07",
    "2023-08-16",
    "2023-09-13",
    "2023-10-11",
    "2023-12-06",
    "2024-01-17",
    "2024-02-14",
    "2024-04-10",
    "2024-05-08",
]

if MAX_FOMC_EVENTS > 0:
    FOMC_EVENTS = FOMC_EVENTS[:MAX_FOMC_EVENTS]
if MAX_PLACEBO_DATES > 0:
    PLACEBO_DATES = PLACEBO_DATES[:MAX_PLACEBO_DATES]

# %% [markdown]
# <a id="1-load-etf-price-data"></a>
#
# ## 1. 加载 ETF 价格数据
#
# 需要目标 ETF 与对照 ETF 的日度价格。默认比较 IEF 与 VEA、EFA、DBC。数据从本书流水线整理的 ETF 资产范围加载。

# %%

tickers = [TARGET_ETF] + CONTROL_ETFS

# 显示文字：正在从整理好的 ETF 资产范围载入 `{tickers}`……
print(f"Loading {tickers} from curated ETF universe...")
# 显示文字：日期范围：`{START_DATE}` 至 `{END_DATE}`
print(f"Date range: {START_DATE} to {END_DATE}")

# 加载并筛选数据
df = load_etfs(symbols=tickers, start_date=START_DATE, end_date=END_DATE).select(
    ["symbol", "timestamp", "close"]
)

# 在 CausalImpact 所要求的 pandas 接口处，将数据透视为宽表。
raw_prices = (
    df.pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
)

# %% [markdown]
# 目标和控制变量均取日对数收益，将事件后逐点效应相加，所估计的就是累计异常对数收益。若改用对数价格*水平*建模，累加的将是各日水平差，单位为“对数点 × 天”，与上文声明的估计目标不同。

# %%
data = np.log(raw_prices).diff().dropna()

# %%
# 确认所有必需列均存在
missing = [t for t in tickers if t not in data.columns]
if missing:
    raise ValueError(f"Curated ETF data is missing required symbols: {missing}")
DATA_AVAILABLE = True
# 显示文字：已加载数据的形状：`{data.shape}`
print(f"Loaded data shape: {data.shape}")
# 显示文字：日期范围：`{data.index.min()}` 至 `{data.index.max()}`
print(f"Date range: {data.index.min()} to {data.index.max()}")
print(data.tail())

# %% [markdown]
# <a id="2-bsts-event-study-functions"></a>
#
# ## 2. BSTS 事件研究函数
#
# 事件研究分三步：
# 1. **计算窗口**：从事件日期确定事件前、后的时段。
# 2. **BSTS 估计**：运行 `tfcausalimpact` 贝叶斯结构时间序列模型。
# 3. **调度与汇总**：把各事件的结果整理成可以比较的汇总表。
#
# `tfcausalimpact`（Willian Fuks，2025）是原版 Google R 包在 TensorFlow Probability 上的移植版，仍在维护。它实现 BSTS，并提供下文所需的后验结果列。

# %% [markdown]
# <a id="the-analysis-window"></a>
#
# ### 分析窗口
#
# 确定事件前、后时段，并筛选分析窗口内的数据。


# %%
def _compute_analysis_window(data, target, controls, event_date, pre_days, post_days):
    # 中文说明
    # 按交易日索引位置精确计算事件前、后窗口。
    """Compute exact pre/post windows by trading-day index position."""
    event_dt = pd.to_datetime(event_date).normalize()
    cols = [target] + controls
    available = data[cols].dropna()
    # 将索引统一为不带时区的日历日期，使带时区的 K 线或时间戳并非午夜的 K 线仍能匹配不含时区的事件日期。这样后续切片与比较使用相同的日历日期尺度。
    cal_index = available.index
    if cal_index.tz is not None:
        cal_index = cal_index.tz_localize(None)
    available = available.set_axis(cal_index.normalize(), axis=0)
    idx = available.index

    event_pos = idx.searchsorted(event_dt)
    if event_pos >= len(idx):
        return None, None, None, f"Event date {event_date} is after the data range"
    if idx[event_pos] != event_dt:
        return None, None, None, f"Event date {event_date} is not a trading day in the data"

    pre_start_pos = max(0, event_pos - pre_days)
    post_end_pos = min(len(idx), event_pos + post_days)

    analysis_data = available.iloc[pre_start_pos:post_end_pos]
    pre_period_data = analysis_data[analysis_data.index < event_dt]
    post_period_data = analysis_data[analysis_data.index >= event_dt]

    if len(pre_period_data) < 20 or len(post_period_data) < 3:
        return None, None, None, f"Insufficient pre/post data for {event_date}"

    pre_period = [str(pre_period_data.index.min().date()), str(pre_period_data.index.max().date())]
    post_period = [
        str(post_period_data.index.min().date()),
        str(post_period_data.index.max().date()),
    ]

    return analysis_data, pre_period, post_period, None


# %% [markdown]
# <a id="running-bsts-with-tfcausalimpact"></a>
#
# ### 使用 `tfcausalimpact` 运行 BSTS
#
# 该贝叶斯 BSTS 引擎遵循原版 Google R 包的实现，提供后验可信区间，可对参数本身作概率陈述；这与频率学派的置信区间有别。


# %% [markdown]
# <a id="extracting-the-posterior-effect"></a>
#
# #### 提取后验效应
#
# 统一 `tfcausalimpact` 不同版本间的列名差异。

# %%
TFP_EFFECT_COLUMNS = {
    "point": ["point_effects_means", "point_effects", "point_effect"],
    "cum_mean": [
        "post_cum_effects_means",
        "post_cum_effects",
        "point_effect_cumulative",
    ],
    "cum_lower": ["post_cum_effects_lower", "point_effect_cumulative_lower"],
    "cum_upper": ["post_cum_effects_upper", "point_effect_cumulative_upper"],
}


# %%
def _extract_tfp_effect_stats(impact_data, post_start):
    # 中文说明
    # 提取效应估计，以及根据可信区间判断的显著性。
    #
    # 判断依据是事件后累计效应的 95% 可信区间是否排除零。逐行点估计为正的样本比例并非贝叶斯后验，不能据此做有效的显著性检验。
    """Extract effect estimates and credible-interval-based significance.

    Significance is determined by whether the 95% credible interval on the
    cumulative post-period effect excludes zero. The sample fraction of
    positive point-estimate rows is not a Bayesian posterior and cannot drive
    a valid significance test.
    """
    post_impact = impact_data.loc[pd.to_datetime(post_start) :]

    def _resolve(key, reducer):
        for name in TFP_EFFECT_COLUMNS[key]:
            if name in post_impact.columns:
                series = post_impact[name].dropna()
                if not series.empty:
                    return reducer(series)
        return None

    impact_mean = _resolve("point", lambda s: float(s.mean()))
    cumulative = _resolve("cum_mean", lambda s: float(s.iloc[-1]))
    cum_lower = _resolve("cum_lower", lambda s: float(s.iloc[-1]))
    cum_upper = _resolve("cum_upper", lambda s: float(s.iloc[-1]))

    required = [impact_mean, cumulative, cum_lower, cum_upper]
    if any(value is None for value in required):
        raise KeyError(f"Unsupported tfcausalimpact inference columns: {list(impact_data.columns)}")

    significant = (
        cum_lower is not None and cum_upper is not None and (cum_lower > 0 or cum_upper < 0)
    )

    return {
        "impact_mean": impact_mean,
        "cumulative_impact": cumulative,
        "cumulative_lower": cum_lower,
        "cumulative_upper": cum_upper,
        "significant": significant,
    }


# %% [markdown]
# <a id="the-bsts-runner"></a>
#
# #### BSTS 执行函数
#
# 执行 BSTS 推断，统一输出格式供后续验证使用。


# %%
def _run_bsts(
    analysis_data,
    pre_period,
    post_period,
    event_date,
    pre_period_data,
    post_period_data,
):
    # 中文说明
    # 通过 tfcausalimpact 运行一次 BSTS 事件研究。
    """Run a single BSTS event study via tfcausalimpact."""
    ci_data = analysis_data.copy()
    ci_data.index = pd.to_datetime(ci_data.index)
    ci = CausalImpact(ci_data, pre_period, post_period)

    summary = ci.summary()
    report = ci.summary(output="report")

    impact_data = ci.inferences
    if impact_data is None:
        raise RuntimeError("tfcausalimpact returned no inference data")

    effect_stats = _extract_tfp_effect_stats(impact_data, post_period[0])

    return {
        "library": "tfcausalimpact",
        "event_date": event_date,
        "pre_period": pre_period,
        "post_period": post_period,
        "pre_days": len(pre_period_data),
        "post_days": len(post_period_data),
        "impact_mean": effect_stats["impact_mean"],
        "cumulative_impact": effect_stats["cumulative_impact"],
        "cumulative_lower": effect_stats["cumulative_lower"],
        "cumulative_upper": effect_stats["cumulative_upper"],
        "significant": effect_stats["significant"],
        "summary": summary,
        "report": report,
        "ci_object": ci,
    }


# %% [markdown]
# <a id="the-event-study-dispatcher"></a>
#
# ### 事件研究调度函数


# %%
def run_event_study(data, target, controls, event_date, pre_days=60, post_days=20):
    # 中文说明
    # 用 `controls` 作为对照，对 `target` 进行 BSTS 事件研究。
    """Run a BSTS event study on `target` with `controls`."""
    analysis_data, pre_period, post_period, error = _compute_analysis_window(
        data,
        target,
        controls,
        event_date,
        pre_days,
        post_days,
    )
    if error:
        raise ValueError(error)

    event_dt = pd.to_datetime(event_date)
    pre_data = analysis_data[analysis_data.index < event_dt]
    post_data = analysis_data[analysis_data.index >= event_dt]

    return _run_bsts(
        analysis_data,
        pre_period,
        post_period,
        event_date,
        pre_data,
        post_data,
    )


# %% [markdown]
# <a id="3-spillover-validation"></a>
#
# ## 3. 验证溢出效应
#
# 反事实来自对照序列，因此若对照本身会对公告作出反应，用作比较基准的反事实就已混入一部分待测效应。本节保持 BSTS 设定不变，轮流把每个对照当成目标，以其余对照预测它；若该对照事件后效应的区间排除零，就标记它可能受到污染。
#
# **检验能够发现什么？** 每个对照都是与其他对照相比较，所以只有它的变化*不同于*其余对照才会触发标记。若美联储公告经同一美元与全球风险渠道同时推动三个对照，每个对照所用的预测变量也会跟着动，三者可能一个都不触发标记，而这恰是对目标反事实最重要的污染。结果干净只能表明“未发现对照间的差异反应”，不能说明“所有对照都不受影响”。要回答更强的问题，需要一组完全没有合理美国政策利率暴露的对照；上文对照选择依据中的说明指出了这种设计的代价。


# %%
def validate_control_spillover(data, controls, event_date, pre_days=60, post_days=20):
    # 中文说明
    # 检查对照序列是否对干预作出反应（溢出）。
    #
    # 若将某个对照自身作为目标时，其 BSTS 事件后累计效应的 95% 可信区间不含零，就将该对照标记为可能受污染。
    """
    Check whether control series respond to the intervention (spillover).

    A control is flagged as contaminated when its own BSTS post-period
    cumulative effect has a 95% credible interval that excludes zero.
    """
    spillover_results = {}

    for control in controls:
        other_controls = [c for c in controls if c != control]

        if len(other_controls) < 1:
            raise ValueError("Spillover validation requires at least two controls")

        result = run_event_study(data, control, other_controls, event_date, pre_days, post_days)
        impact = result["impact_mean"]
        significant = result["significant"]
        spillover_results[control] = {
            "impact": impact,
            "significant": significant,
            "has_spillover": significant,
        }

    return spillover_results


# %%
if DATA_AVAILABLE:
    print("\n" + "=" * 60)
    print("SPILLOVER VALIDATION (PER EVENT)")
    print("=" * 60)
    # 显示文字：正在检查各对照序列是否对每个 FOMC 事件作出反应。
    print("Checking whether control series respond to each FOMC event.")
    # 显示文字：规则：如果某个对照在事件后累计效应的 95% 可信区间不含零，就标记该对照。
    print(
        "Rule: a control is flagged when its post-period cumulative-effect "
        "95% credible interval excludes zero."
    )
    # 显示文字：按事件分别报告对照有效性，因为关于某次公告的溢出判断不能套用于其他公告日期。
    print(
        "We report control validity per event because a spillover verdict does "
        "not transfer across announcement dates."
    )

    spillover_per_event = {}
    event_control_status = []

# %%
if DATA_AVAILABLE:
    for event_date, description in FOMC_EVENTS:
        spillover = validate_control_spillover(
            data, CONTROL_ETFS, event_date, PRE_PERIOD_DAYS, POST_PERIOD_DAYS
        )
        spillover_per_event[event_date] = spillover

        contaminated_for_event = []
        for control, result in spillover.items():
            has_spillover = result["has_spillover"]
            if has_spillover:
                contaminated_for_event.append(control)
            event_control_status.append(
                {
                    "event_date": event_date,
                    "control": control,
                    "mean_daily_effect": result["impact"],
                    "significant_ci": result["significant"],
                    "status": "SPILLOVER" if has_spillover else "OK",
                }
            )
        if contaminated_for_event:
            # 显示文字：`{event_date}`：发现溢出，对照为 `{contaminated_for_event}`（`{description}`）
            print(f"  {event_date}: spillover on {contaminated_for_event} ({description})")
        else:
            # 显示文字：`{event_date}`：未发现溢出（`{description}`）
            print(f"  {event_date}: no spillover ({description})")

# %%
if DATA_AVAILABLE:
    spillover_df = pd.DataFrame(event_control_status)
    display(spillover_df)

    # 汇总规则：只要某个对照在任一 FOMC 事件上出现溢出，就将其列为警示项。下游代码引用 `spillover_warnings`。
    spillover_warnings = sorted(
        {row["control"] for row in event_control_status if row["status"] == "SPILLOVER"}
    )

    if spillover_warnings:
        # 显示文字：至少一次事件中被标记的对照：`{spillover_warnings}`
        print(f"\nControls flagged on at least one event: {spillover_warnings}")
        # 显示文字：对相应事件，可以移除受影响的对照后重新估计，也可以将该事件标记为可信度不足。
        print(
            "Event estimates can be re-estimated without the affected controls "
            "for those events, or the events marked as not credible."
        )
    else:
        # 显示文字：所有事件均未触发基于区间的溢出标记。
        print("\nNo interval-based spillover flag on any event.")
else:
    spillover_warnings = []
    spillover_df = pd.DataFrame()
    spillover_per_event = {}
    event_control_status = []

# %% [markdown]
# <a id="4-analyze-key-fomc-events"></a>
#
# ## 4. 分析关键 FOMC 事件
#
# 考察债券 ETF 如何响应选定的美联储公告。

# %%
if DATA_AVAILABLE:
    event_results = []

    print("\n" + "=" * 60)
    print("FOMC EVENT ANALYSIS")
    print("=" * 60)

    for event_date, description in FOMC_EVENTS:
        result = run_event_study(
            data,
            TARGET_ETF,
            CONTROL_ETFS,
            event_date,
            pre_days=PRE_PERIOD_DAYS,
            post_days=POST_PERIOD_DAYS,
        )

        result["description"] = description
        event_results.append(result)

# %%
if DATA_AVAILABLE:
    event_rows = [
        {
            "event_date": r["event_date"],
            "description": r["description"],
            "mean_daily_effect": r["impact_mean"],
            "cum_impact": r["cumulative_impact"],
            "cum_lower": r["cumulative_lower"],
            "cum_upper": r["cumulative_upper"],
            "significant": r["significant"],
        }
        for r in event_results
    ]
    event_df = pd.DataFrame(event_rows)
    display(event_df)
else:
    # 显示文字：跳过事件分析：所需 ETF 数据不可用
    print("Skipping event analysis - required ETF data not available")
    event_results = []
    event_df = pd.DataFrame()

# %% [markdown]
# 本图用对数收益单位报告估计目标。区间跨零时，无法将事件反应与后验不确定性区分开；即使区间排除零，结论仍以没有溢出为前提。

# %%
if not event_df.empty:
    _event_values = event_df["cum_impact"].to_numpy()
    _event_errors = np.vstack(
        [
            _event_values - event_df["cum_lower"].to_numpy(),
            event_df["cum_upper"].to_numpy() - _event_values,
        ]
    )
    _event_colors = [
        COLORS["amber"] if flag else COLORS["blue"] for flag in event_df["significant"]
    ]
    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
    _event_bars = ax.bar(event_df["event_date"], _event_values, color=_event_colors, width=0.65)
    for bar, flag in zip(_event_bars, event_df["significant"], strict=True):
        bar.set_hatch("//" if flag else "")
    ax.errorbar(
        event_df["event_date"],
        _event_values,
        yerr=_event_errors,
        fmt="none",
        color=COLORS["neutral"],
        capsize=4,
    )
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
    # 显示文字：累计异常对数收益
    ax.set_ylabel("Cumulative abnormal log return")
    # 显示文字：FOMC 公告日期
    ax.set_xlabel("FOMC announcement date")
    # 显示文字：各 FOMC 公告前后的累计异常对数收益
    ax.set_title(
        "Cumulative abnormal log return around each FOMC announcement",
        loc="left",
        color=COLORS["blue"],
        fontweight="bold",
    )
    ax.legend(
        handles=[
            Patch(facecolor=COLORS["amber"], hatch="//", label="Interval excludes zero"),
            Patch(facecolor=COLORS["blue"], label="Interval includes zero"),
        ],
        frameon=False,
    )
    # 显示文字：每个 FOMC 公告日对应一根柱，表示 BSTS 反事实模型归于该事件的累计异常对数收益，垂直区间线表示可信区间。区间不含零的柱用琥珀色并加斜纹，其余为蓝色，图例解释两种样式。
    show_with_alt(
        fig,
        "Bar chart with one bar per FOMC announcement date, showing the cumulative abnormal "
        "log return the BSTS counterfactual assigns to that event, each with a vertical "
        "credible-interval bar. Bars whose interval excludes zero are drawn in amber with "
        "diagonal hatching, the rest in blue, and a legend states which is which.",
    )

# %% [markdown]
# **解读**：上方 FOMC 事件结果先用对照构建反事实，再考察目标 ETF（默认 IEF）在利率决议后是否出现显著变动。因果影响估计衡量超出相关资产所预测变动、可归于公告的*额外*部分。模型能否将事件反应与全市场风险区分，应根据不确定性区间判断，不能仅凭每个日期的宏观叙事。可信区间包含零时，表示模型无法将事件效应与噪声区分。

# %% [markdown]
# <a id="5-placebo-test-validation"></a>
#
# ## 5. 用安慰剂检验验证
#
# 在 12 个没有美联储公告的日期运行相同分析。只要其中任何一个日期出现“显著”的累计影响，就意味着模型设定有误。安慰剂日期很少，经验比率只能用于粗略诊断，难以精确估计第一类错误率。每多标记一个窗口，比率就会大幅跳动。分母是通过下文 FOMC 筛选的实际日期数，可能少于列出的十二个日期；比率旁会打印这个实际计数。因此，这里报告的是*安慰剂假阳性率*，并非多重检验中的错误发现率（FDR）。
#
# **注意：宏观事件可能污染安慰剂日期。** “没有 FOMC 公告”是必要条件，却不充分。研究美联储公告对债券市场的影响时，干净的安慰剂日期还应避开 CPI 数据发布、非农就业数据发布、美国财政部再融资公告、FOMC 会议纪要发布、银行业承压的重大消息，以及其他会推动利率曲线变动的宏观数据或消息发布。下面的 12 个日期仅供演示，未针对这些事件进行筛选。要达到发表标准，应先根据宏观事件日历中的排除清单筛选安慰剂日期，再计算比率。

# %%
if DATA_AVAILABLE:
    placebo_results = []

    print("\n" + "=" * 60)
    print("PLACEBO TESTS")
    print("=" * 60)
    # 显示文字：正在检验 `{len(PLACEBO_DATES)}` 个没有美联储公告的安慰剂日期。
    print(f"Testing {len(PLACEBO_DATES)} placebo dates with no Fed announcement.")

    for placebo_date in PLACEBO_DATES:
        result = run_event_study(
            data,
            TARGET_ETF,
            CONTROL_ETFS,
            placebo_date,
            pre_days=PRE_PERIOD_DAYS,
            post_days=POST_PERIOD_DAYS,
        )

        placebo_results.append(result)

# %% [markdown]
# 只有事件后窗口没有包含本笔记本研究的公告，某个日期才真正算安慰剂。窗口长达二十个交易日，而 FOMC 每六至八周召开一次会议。即使所选当日没有公告，也可能恰好在某次公告前两周，那所谓的“假阳性”就可能是从错误起点测得的真实效应。下方只针对 `FOMC_EVENTS` 中本笔记本研究的四次公告进行筛选，没有核对上文所说的更广宏观日历，因此这里所谓干净只表示没有这四个日期。


# %%
def post_window_events(date, index, post_days, event_dates):
    # 中文说明
    # 返回以 `date` 为事件日期时，落在该研究事件后窗口内的 FOMC 日期。
    """FOMC dates falling inside the post-window a study of `date` would use."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    pos = idx.searchsorted(pd.to_datetime(date))
    window = idx[pos : pos + post_days]
    return [d for d in event_dates if pd.to_datetime(d) in window]


# %%
if DATA_AVAILABLE and placebo_results:
    _fomc_dates = [d for d, _ in FOMC_EVENTS]
    placebo_df = pd.DataFrame(
        [
            {
                "placebo_date": r["event_date"],
                "mean_daily_effect": r["impact_mean"],
                "cum_impact": r["cumulative_impact"],
                "cum_lower": r["cumulative_lower"],
                "cum_upper": r["cumulative_upper"],
                "significant": r["significant"],
                "window_events": ", ".join(
                    post_window_events(r["event_date"], data.index, POST_PERIOD_DAYS, _fomc_dates)
                ),
            }
            for r in placebo_results
        ]
    )
    placebo_df["clean_window"] = placebo_df["window_events"] == ""

    clean = placebo_df[placebo_df["clean_window"]]
    n_false_positives = int(clean["significant"].sum())
    n_total = len(clean)
    placebo_false_positive_rate = n_false_positives / n_total if n_total else None
    n_contaminated = len(placebo_df) - n_total

    if n_contaminated:
        # 显示文字：`{len(placebo_df)}` 个安慰剂窗口中，`{n_contaminated}` 个含有本笔记本事件列表中的 FOMC 日期，下方计算比率时已排除这些窗口。
        print(
            f"{n_contaminated} of {len(placebo_df)} placebo windows contain an FOMC date "
            f"from this notebook's own event list; the rate below excludes them."
        )
    if n_total:
        # 显示文字：安慰剂假阳性率：`{n_false_positives}`/`{n_total}` = `{placebo_false_positive_rate:.1%}`
        print(
            f"Placebo false-positive rate: "
            f"{n_false_positives}/{n_total} = {placebo_false_positive_rate:.1%}"
        )
    else:
        # 显示文字：所有安慰剂窗口都含有本笔记本的 FOMC 日期，因此没有可报告的比率。
        print("No placebo window is clear of this notebook's FOMC dates; no rate to report.")
elif DATA_AVAILABLE:
    placebo_false_positive_rate = None
    placebo_df = pd.DataFrame()
else:
    placebo_results = []
    placebo_false_positive_rate = None
    placebo_df = pd.DataFrame()

# %% [markdown]
# 有效设计在没有 FOMC 公告的日期应很少得到排除零的可信区间。本图同时展示假阳性次数及各个安慰剂估计背后的不确定性。

# %%
if not placebo_df.empty:
    _placebo_values = placebo_df["cum_impact"].to_numpy()
    _placebo_errors = np.vstack(
        [
            _placebo_values - placebo_df["cum_lower"].to_numpy(),
            placebo_df["cum_upper"].to_numpy() - _placebo_values,
        ]
    )
    _placebo_colors = [
        COLORS["negative"] if flag else COLORS["blue"] for flag in placebo_df["significant"]
    ]
    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
    _placebo_bars = ax.bar(
        placebo_df["placebo_date"], _placebo_values, color=_placebo_colors, width=0.7
    )
    for bar, flag, clean in zip(
        _placebo_bars, placebo_df["significant"], placebo_df["clean_window"], strict=True
    ):
        bar.set_hatch("//" if flag else "")
        if not clean:
            # 含 FOMC 日期的窗口不算安慰剂，但仍保留在图上，使筛选过程可见。该类窗口绘为空心轮廓，计入比率的日期则用实心填充。
            bar.set_alpha(0.35)
            bar.set_edgecolor(COLORS["neutral"])
            bar.set_linewidth(1.5)
    ax.errorbar(
        placebo_df["placebo_date"],
        _placebo_values,
        yerr=_placebo_errors,
        fmt="none",
        color=COLORS["neutral"],
        capsize=3,
    )
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
    ax.tick_params(axis="x", rotation=45)
    # 显示文字：累计异常对数收益
    ax.set_ylabel("Cumulative abnormal log return")
    # 显示文字：安慰剂日期
    ax.set_xlabel("Placebo date")
    # 显示文字：各安慰剂日期前后的累计异常对数收益
    ax.set_title(
        "Cumulative abnormal log return around each placebo date",
        loc="left",
        color=COLORS["blue"],
        fontweight="bold",
    )
    # 显示文字：每个安慰剂日期对应一根柱，表示用同一套 BSTS 设定在没有 FOMC 公告的日期估得的累计异常对数收益，垂直区间线表示可信区间。区间不含零的柱用红色并加斜纹，其余为蓝色；若窗口内含有本笔记本研究的 FOMC 日期，该柱以淡色和轮廓标出，因为计算假阳性率时排除了它。
    show_with_alt(
        fig,
        "Bar chart with one bar per placebo date, showing the cumulative abnormal log return "
        "the same BSTS specification assigns to a date with no FOMC announcement, each with a "
        "vertical credible-interval bar. Bars whose interval excludes zero are drawn in red "
        "with diagonal hatching, the rest in blue, and bars for windows that contain one of "
        "the notebook's FOMC dates are faded and outlined because they are excluded from the "
        "false-positive rate.",
    )

# %% [markdown]
# <a id="6-results-summary"></a>
#
# ## 6. 结果汇总

# %%
n_events_significant = sum(1 for r in event_results if r.get("significant", False))
# 比率的分母来自筛选后的窗口，因此旁边列出的计数也必须采用相同口径。
n_placebo_screened = int(placebo_df["clean_window"].sum()) if not placebo_df.empty else 0
n_placebo_significant = (
    int(placebo_df.loc[placebo_df["clean_window"], "significant"].sum())
    if not placebo_df.empty
    else 0
)

results_summary = {
    "library_used": "tfcausalimpact",
    "target_etf": TARGET_ETF,
    "control_etfs": CONTROL_ETFS,
    "pre_period_days": PRE_PERIOD_DAYS,
    "post_period_days": POST_PERIOD_DAYS,
    "events_analyzed": len(event_results),
    "events_significant": n_events_significant,
    "placebo_tests_run": len(placebo_results),
    "placebo_windows_clear_of_fomc": n_placebo_screened,
    "placebo_false_positives": n_placebo_significant,
    "placebo_false_positive_rate": placebo_false_positive_rate,
    "spillover_warnings": spillover_warnings if "spillover_warnings" in dir() else [],
}

pfpr_str = (
    f"{placebo_false_positive_rate:.1%}" if placebo_false_positive_rate is not None else "N/A"
)

# %%
print("\n" + "=" * 60)
print("SUMMARY: FED ANNOUNCEMENT BSTS EVENT STUDY")
print("=" * 60)

print(f"""
CONFIGURATION:
  Pre-period: {PRE_PERIOD_DAYS} trading days (~3 months)
  Post-period: {POST_PERIOD_DAYS} trading days (~1 month)
  Target: {TARGET_ETF}
  Controls: {", ".join(CONTROL_ETFS)}

VALIDATION:
  Spillover check: {"FLAG: " + str(spillover_warnings) if spillover_warnings else "No interval-based flag"}
  Placebo tests: {len(placebo_results)} run, {n_placebo_screened} clear of the FOMC dates
  Placebo false-positive rate: {pfpr_str}

EVENT RESULTS:
  Events analyzed: {len(event_results)}
  Significant impacts: {n_events_significant}

INTERPRETATION GUIDANCE:
  - Interpret event results only when placebo false positives are rare
    and no interval-based control spillover is detected
  - Passing these diagnostics does not prove that controls are unaffected
  - Credible intervals capture posterior uncertainty
  - Consider sensitivity to window length choices
""")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **BSTS 构建反事实**：利用事件前目标与对照序列的关系，报告事件后的差异及其后验不确定性。
# 2. **累积估计目标以收益为单位**：模型使用日对数收益，将事件后各点效应相加得到累计异常对数收益。
# 3. **安慰剂检验及把对照当目标的检验都属于诊断**：即使通过区间判据，也不能据此证明全球对照资产不受影响。
# 4. **日度时点仍有限制**：公告日的收盘到收盘收益混合了下午公告前后的交易。
# 5. **安慰剂日期是否有效，取决于整个窗口。** 这里仅筛查本笔记本研究的四次公告，没有排除其他事件；部分窗口仍含 CPI、就业数据和财政部再融资公告。而且事件前、后窗口均只使用了一种长度，没有检验长度敏感性。
#
# 继续学习时间序列因果发现可参阅 `07_tigramite_time_series`。BSTS 的识别假设及事件研究的解读见第 15.5 节。
