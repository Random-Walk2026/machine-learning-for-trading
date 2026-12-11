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
# <a id="lean-parity-on-current-case-study-strategies"></a>
#
# # LEAN 对当前案例策略的回测一致性
#
# 本篇单独查看本轮真实策略核验中与 LEAN 有关的各行。结果取自原生 LEAN 引擎与匹配的 ML4T Backtest 配置之前运行并保存的记录。在执行引擎之前，两侧共用的输入已冻结。
#
# **学习目标**
#
# - 识别哪些资产类别具备与 LEAN 正式比较的条件。
# - 从成交、估值与期末账户价值三个角度解读 LEAN 的一致性结果。
# - 解读为这些策略实测的纯引擎耗时。
# - 区分合成数据的压力测试与真实策略的一致性证据。
#
# **书中对应内容**：第 16 章第 16.3 节。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 当前 LEAN 引擎的一致性验证证据。
"""Current LEAN parity evidence."""

import json

import polars as pl
from IPython.display import Markdown, display

from utils.paths import get_chapter_dir

# %% tags=["parameters"]
# 正式运行的默认设置；Papermill 在此单元之后注入覆盖值
ROUND_SECONDS = 3

# %% tags=["results"]
AUDIT_PATH = get_chapter_dir(16) / "resources" / "framework_parity_audit.json"
audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
lean = audit["frameworks"]["lean"]
LEAN_NAME = f"{lean['display_name']} {lean['version']}"
CASE_NAMES = {
    "etfs": "ETF allocation",
    "cme_futures": "CME futures",
    "crypto_perps_funding": "Crypto perpetual funding",
    "fx_pairs": "FX allocation (USD-quoted pairs)",
    "us_equities_panel": "US equity panel",
}

# %% tags=["results"]
# 显示文字：**固定的引擎版本：** `{LEAN_NAME}`，使用 ML4T 配置 ``{lean['profile']}``
display(Markdown(f"**Pinned engine:** {LEAN_NAME} with ML4T profile `{lean['profile']}`"))

# %% [markdown]
# <a id="1-supported-real-strategies"></a>
#
# ## 1. 可比较的真实策略
#
# ETF、加密货币永续合约、以美元报价的外汇，以及美国股票面板策略均需要与 LEAN 比较。本次冻结的数据包不支持 CME 这一行：包内有期货品种的连续价格序列，却缺少带到期日的具体合约链和换月映射，无法建立原生 LEAN 期货订阅。

# %% tags=["results"]
lean_results = (
    pl.DataFrame(audit["real_strategy_records"])
    .filter(pl.col("framework") == "lean")
    .with_columns(pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"))
    .select(
        "strategy",
        "status",
        "fills",
        "valuations",
        "valuation_timestamps_match",
        "equity_gap",
        "equity_raw_gap",
        "terminal_gap",
        "terminal_raw_gap",
        "negative_control_detected",
    )
)

assert lean_results.height == 4
assert lean_results["status"].to_list() == ["pass"] * 4
assert lean_results["valuation_timestamps_match"].all()
assert lean_results["negative_control_detected"].all()

display(lean_results)

# %% tags=["results"]
lean_unsupported = (
    pl.DataFrame(audit["unsupported_records"])
    .filter(pl.col("framework") == "lean")
    .with_columns(pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"))
    .select("strategy", "reason")
)
display(lean_unsupported)

# %% [markdown]
# 表中列出每种可比策略的完整成交数和估值数。LEAN 使用其原生的股票、加密货币期货和外汇证券类型。核验中不会仅仅为多列一行 LEAN 结果，就将连续 CME 品种替换成另一种交易工具。

# %% [markdown]
# <a id="2-engine-only-timing"></a>
#
# ## 2. 仅对引擎调用计时
#
# 在调用引擎前立即开始计时，调用返回时结束。先预热一次，再做十次进程相互隔离的测量。输入载入、模型推理、目标构造、适配器准备、结果提取和报告均在计时范围以外。

# %% tags=["results"]
lean_timing = (
    pl.DataFrame(audit["performance_records"])
    .filter(pl.col("framework") == "lean")
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework_median_seconds").round(ROUND_SECONDS).alias("lean_seconds"),
        pl.col("ml4t_median_seconds").round(ROUND_SECONDS).alias("ml4t_seconds"),
        pl.col("framework_to_ml4t_ratio").round(2).alias("lean_div_ml4t"),
    )
    .select("strategy", "lean_seconds", "ml4t_seconds", "lean_div_ml4t")
)
display(lean_timing)

# %% [markdown]
# 耗时结果只适用于这里固定的版本、输入包与引擎调用边界，不能推广成有关 LEAN 整体性能的结论。

# %% [markdown]
# <a id="3-synthetic-stress-remains-diagnostic"></a>
#
# ## 3. 合成压力测试用于诊断

# %% tags=["results"]
lean_stress = (
    pl.DataFrame(audit["synthetic_stress"]["records"])
    .filter(pl.col("framework") == "lean")
    .select("intents", "fills", "trades", "terminal_value", "status")
)
display(lean_stress)

# %% [markdown]
# 保存的压力测试结果使用生成的数据，验证规模扩大时的表现及校准后的 LEAN 配置。真实数据的证据来自上方可比较的策略。
