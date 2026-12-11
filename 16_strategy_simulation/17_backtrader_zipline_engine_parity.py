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
# <a id="backtrader-and-zipline-on-current-case-study-strategies"></a>
#
# # 当前案例策略在 Backtrader 和 Zipline 中的表现
#
# 本篇报告真实策略核验中 Backtrader 与 Zipline Reloaded 的结果。能否支持一种资产，必须看外部引擎与冻结输入能否表达相同的原生合约，不能从 ML4T 能否配置来推断。只有符合条件的组合才纳入比较。
#
# **学习目标**
#
# - 在支持的真实策略上比较 Backtrader、Zipline 与 ML4T。
# - 对账户价值采用货币最小比较单位，同时保留成交比较的精度。
# - 理解实测的纯引擎耗时覆盖哪些环节。
# - 将合成压力测试证据用作辅助的一致性结果。
#
# **书中对应内容**：第 16 章第 16.3 节。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 当前 Backtrader 和 Zipline 的一致性验证证据。
"""Current Backtrader and Zipline parity evidence."""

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
FRAMEWORKS = ["backtrader", "zipline"]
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

assert results.height == 6
assert results.filter(pl.col("status") == "pass").height == 6
assert results["valuation_timestamps_match"].all()

display(results)

# %% [markdown]
# Backtrader 和 Zipline 都参与 ETF 与美国股票面板的比较。Backtrader 还参加 CME 期货与美元报价外汇的比较。核对成交流时，价格保留八位小数，数量保留五位；账户价值则要求四舍五入到美分后相同。由于冻结输入无法映射至 Zipline 的原生资产模型，CME 或现货外汇并非 Zipline 的必测项目。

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
# 两个引擎都未原生提供加密货币永续合约的资金费机制，因此都没有被记为支持该项。不支持的行从通过率的分母中剔除。

# %% [markdown]
# <a id="3-engine-only-timing"></a>
#
# ## 3. 纯引擎耗时
#
# 只为正确性核验通过的各行保留耗时记录，并且只计引擎调用。

# %% tags=["results"]
timing = (
    pl.DataFrame(audit["performance_records"])
    .filter(pl.col("framework").is_in(FRAMEWORKS))
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
        pl.col("framework_median_seconds").round(ROUND_SECONDS).alias("external_seconds"),
        pl.col("ml4t_median_seconds").round(ROUND_SECONDS).alias("ml4t_seconds"),
        pl.col("framework_to_ml4t_ratio").round(2).alias("external_div_ml4t"),
    )
    .select("strategy", "engine", "external_seconds", "ml4t_seconds", "external_div_ml4t")
)

assert timing.height == 6
display(timing)

# %% [markdown]
# 计时不包括数据和适配器的准备工作。这里的耗时比不能直接套用到其他策略或机器上。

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
# 两项合成压力测试均在与各自匹配的 ML4T 配置对照时通过。它们的期末价值不同，因为两套配置重现的是不同框架的约定。检验是成对进行的，即 ML4T 对 Backtrader、ML4T 对 Zipline。压力测试验证规模和事件处理约定，真实数据的比较则以上述必测行为依据。
