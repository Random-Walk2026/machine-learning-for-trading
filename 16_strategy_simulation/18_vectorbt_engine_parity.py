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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="vectorbt-pro-and-oss-on-current-case-study-strategies"></a>
#
# # 当前案例策略在 VectorBT Pro 与开源版上的表现
#
# 本篇给出本轮真实策略核验中 VectorBT Pro 和 VectorBT OSS 的比较结果。只要指定的 VectorBT 版本支持相应资产与记账方式，就要求在 ETF、CME 期货、美元报价外汇和美国股票面板的目标流上进行核对。
#
# **学习目标**
#
# - 在支持的真实数据工作负载上，将 VectorBT Pro 和 OSS 与 ML4T 比较。
# - 区分成交记录的精度与账户价值采用的货币单位。
# - 理解为什么 CME 期货合约未使用 VectorBT OSS。
# - 解读纯引擎耗时，同时明确其适用范围。
#
# **书中对应内容**：第 16 章第 16.3 节。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 当前 VectorBT 的一致性验证证据。
"""Current VectorBT parity evidence."""

import json

import polars as pl
from IPython.display import display

from utils.paths import get_chapter_dir

# %% tags=["parameters"]
# 正式运行的默认设置；Papermill 在此单元之后注入覆盖值
ROUND_SECONDS = 3

# %%
AUDIT_PATH = get_chapter_dir(16) / "resources" / "framework_parity_audit.json"
audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
FRAMEWORKS = ["vectorbt_pro", "vectorbt_oss"]
FRAMEWORK_NAMES = {
    key: f"{audit['frameworks'][key]['display_name']} {audit['frameworks'][key]['version']}"
    for key in FRAMEWORKS
}
CASE_NAMES = {
    "etfs": "ETF allocation",
    "cme_futures": "CME futures",
    "crypto_perps_funding": "Crypto perpetual funding",
    "fx_pairs": "FX allocation (USD-quoted pairs)",
    "us_equities_panel": "US equity panel",
}

# %% [markdown]
# <a id="1-required-comparisons"></a>
#
# ## 1. 必须进行的比较

# %% tags=["results"]
results = (
    pl.DataFrame(audit["real_strategy_records"])
    .filter(pl.col("framework").is_in(FRAMEWORKS))
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
    )
    .select(
        "strategy",
        "engine",
        "status",
        "fills",
        "valuations",
        "valuation_timestamps_match",
        "equity_gap",
        "equity_raw_gap",
        "terminal_gap",
        "terminal_raw_gap",
    )
    .sort("strategy", "engine")
)

assert results.height == 7
assert results.filter(pl.col("status") == "pass").height == 7
assert results["valuation_timestamps_match"].all()

display(results)

# %% [markdown]
# VectorBT 的两个版本都参加 ETF、美元报价外汇和美国股票面板的比较。VectorBT Pro 还为 CME 比较提供合约乘数及期货式杠杆。成交价保留八位小数、数量保留五位小数，账户货币价值则必须四舍五入至同一美分。

# %% [markdown]
# <a id="2-unsupported-asset-models"></a>
#
# ## 2. 不支持的资产模型

# %% tags=["results"]
unsupported = (
    pl.DataFrame(audit["unsupported_records"])
    .filter(pl.col("framework").is_in(FRAMEWORKS))
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
    )
    .select("strategy", "engine", "reason")
    .sort("strategy", "engine")
)
display(unsupported)

# %% [markdown]
# VectorBT OSS 不提供 CME 输入包要求的原生合约乘数与保证金账户模型。两个版本都未用于模拟加密货币永续合约的资金费和保证金核算。

# %% [markdown]
# <a id="3-engine-only-timing"></a>
#
# ## 3. 纯引擎耗时
#
# 每一行通过正确性核验的 VectorBT 结果都有一条纯引擎耗时记录。

# %% tags=["results"]
timing = (
    pl.DataFrame(audit["performance_records"])
    .filter(pl.col("framework").is_in(FRAMEWORKS))
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
        pl.col("framework_median_seconds").round(ROUND_SECONDS).alias("vectorbt_seconds"),
        pl.col("ml4t_median_seconds").round(ROUND_SECONDS).alias("ml4t_seconds"),
        pl.col("framework_to_ml4t_ratio").round(2).alias("vectorbt_div_ml4t"),
    )
    .select("strategy", "engine", "vectorbt_seconds", "ml4t_seconds", "vectorbt_div_ml4t")
)

assert timing.height == 7
display(timing)

# %% [markdown]
# 计时范围排除数据载入、目标构造、适配器准备和结果提取。测得的比率不能证明其他数据集、策略机制或机器上存在同样的快慢关系。

# %% [markdown]
# <a id="4-synthetic-stress-evidence"></a>
#
# ## 4. 合成压力测试证据

# %% tags=["results"]
stress = (
    pl.DataFrame(audit["synthetic_stress"]["records"])
    .filter(pl.col("framework").is_in(FRAMEWORKS))
    .with_columns(pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"))
    .select("engine", "intents", "fills", "trades", "terminal_value", "status")
)
display(stress)

# %% [markdown]
# VectorBT Pro 和 OSS 都在与匹配的 ML4T 配置比较时通过了生成数据的压力测试。这验证了固定目标订单流程扩大规模后的相容性，并没有使此前排除的资产模型变得可用。
