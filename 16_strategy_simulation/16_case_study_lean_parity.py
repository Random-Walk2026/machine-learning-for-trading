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
# <a id="real-strategy-cross-framework-audit"></a>
#
# # 真实策略的跨框架核验
#
# 本篇报告不同框架在 ETF 配置、CME 期货、含资金费的加密货币永续合约、外汇和广泛的美股面板上的本轮比较。每个必须比较的引擎组合都接收相同的、按内容寻址的行情数据和已冻结的模型目标。对不支持的组合明确披露，不用另一种资产或记账方式近似替代。
#
# 这项结果有明确边界。它检验的是，在真实历史输入上按共同协议重放目标时，各框架能否一致。两侧均关闭交易成本和仓位规则，因此这项核验不会重现每个案例完整的生产结果。
#
# **学习目标**
#
# - 通过成交、估值时间戳、权益与期末价值解读一致性结果。
# - 识别哪些比较具有可比性，以及各框架不提供哪些资产模型。
# - 在实测的策略与机器范围内解释纯引擎耗时。
# - 区分真实策略证据、合成数据的约定检验和压力测试。
#
# **书中对应内容**：第 16 章第 16.3 节。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 当前真实策略的跨框架核验。
"""Current real-strategy cross-framework audit."""

import json

import matplotlib.pyplot as plt
import polars as pl
from IPython.display import Markdown, display

from utils.paths import get_chapter_dir
from utils.style import FIGSIZE, show_with_alt

# %% tags=["parameters"]
# 正式运行的默认设置；Papermill 在此单元之后注入覆盖值
ROUND_SECONDS = 3

# %% tags=["results"]
AUDIT_PATH = get_chapter_dir(16) / "resources" / "framework_parity_audit.json"
audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

assert audit["schema_version"] == 2
assert audit["scope"]["required_pairs"] == 17
assert audit["scope"]["unsupported_pairs"] == 8

FRAMEWORK_NAMES = {
    key: f"{value['display_name']} {value['version']}" for key, value in audit["frameworks"].items()
}
CASE_NAMES = {
    "etfs": "ETF allocation",
    "cme_futures": "CME futures",
    "crypto_perps_funding": "Crypto perpetual funding",
    "fx_pairs": "FX allocation (USD-quoted pairs)",
    "us_equities_panel": "US equity panel",
}

# 显示文字：**证据日期：** `{audit['audit_generated_at'][:10]}`
# **库中证据对应的提交：** `{audit['library_commit'][:12]}`
display(
    Markdown(
        f"**Evidence date:** {audit['audit_generated_at'][:10]}  \n"
        f"**Library evidence commit:** `{audit['library_commit'][:12]}`"
    )
)

# %% [markdown]
# <a id="1-what-is-compared"></a>
#
# ## 1. 比较哪些内容？
#
# 拟合模型和构造目标均在任何一个引擎运行前完成。比较两侧通过输入包的哈希标识同一张冻结目标表。因此这里检验的是回测执行是否一致，避免把两条建模流程是否恰好给出相近信号混进比较中。
#
# 通过核验必须同时满足：
#
# - 将完整成交流排序后，时间戳、资产、买卖方向、数量、价格和佣金逐项相符。
# - 两个引擎给出的估值时间戳集合相同。
# - 每次估值的账户价值以及期末价值，四舍五入到美分后必须相同。
# - 阴性对照必须被检出：将第一笔成交的价格改动一个成交记录精度下的最小单位，比较应当识别出差异。
#
# 这里的“精确”不要求浮点数的内部状态逐位相同。

# %% tags=["results"]
bundle_table = (
    pl.DataFrame(audit["real_strategy_records"])
    .select("case_study", "input_bundle_sha256")
    .unique()
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("input_bundle_sha256").str.slice(0, 12).alias("bundle_sha256_prefix"),
    )
    .select("strategy", "bundle_sha256_prefix")
    .sort("strategy")
)
display(bundle_table)

# %% [markdown]
# 输入包哈希覆盖准备好的行情数据、已冻结的目标、策略规格，以及该案例需要的合约或资金费数据。

# %% [markdown]
# <a id="2-current-correctness-result"></a>
#
# ## 2. 本轮正确性结果

# %% tags=["results"]
results = (
    pl.DataFrame(audit["real_strategy_records"])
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
        "negative_control_detected",
    )
    .sort("strategy", "engine")
)

passing = results.filter(pl.col("status") == "pass").height
assert passing == audit["scope"]["required_pairs"] == 17
assert results["valuation_timestamps_match"].all()
assert results["negative_control_detected"].all()

display(results)

# %% tags=["results"]
# 显示文字：**结果：** `{passing}`/`{results.height}` 个必须比较的组合通过了约定的核验。
display(
    Markdown(f"**Result:** {passing}/{results.height} required pairs pass the comparison contract.")
)

# %% [markdown]
# 成交价格保留八位小数，数量保留五位小数。账户价值代表货币余额，按美分比较。核验资源中保留原始权益差额和期末差额，读者可分辨是算术上完全相同，还是在约定货币单位上相同。外汇行只使用冻结目标流中以美元报价的货币对，为每个必测引擎提供相同的原生美元估值基础。

# %% [markdown]
# <a id="3-unsupported-pairs"></a>
#
# ## 3. 不支持的组合
#
# 只有当外部引擎和冻结输入都能准确表示该资产合约并保留其原有含义时，才要求进行比较。例如，本次冻结的 CME 数据包包含按期货品种构建的连续序列，但既没有列明各合约到期日的合约链，也没有换月映射，因此该数据包无法作为 LEAN 或 Zipline 的有效期货输入。

# %% tags=["results"]
unsupported = (
    pl.DataFrame(audit["unsupported_records"])
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
    )
    .select("strategy", "engine", "reason")
    .sort("strategy", "engine")
)
display(unsupported)

# %% [markdown]
# 这些行既不判为失败，也不计为通过。它们标出了本次核验没有有效对照的范围。

# %% [markdown]
# <a id="4-engine-only-runtime"></a>
#
# ## 4. 纯引擎耗时
#
# 只报告通过正确性核验的组合。每行先预热一次，再做十次进程隔离的正式运行。计时仅覆盖引擎调用，不计入数据载入、模型推理、目标构造、适配器准备、输出提取、序列化和报告。

# %% tags=["results"]
performance = (
    pl.DataFrame(audit["performance_records"])
    .with_columns(
        pl.col("case_study").replace_strict(CASE_NAMES).alias("strategy"),
        pl.col("framework").replace_strict(FRAMEWORK_NAMES).alias("engine"),
    )
    .with_columns(
        pl.col("framework_median_seconds").round(ROUND_SECONDS).alias("external_seconds"),
        pl.col("ml4t_median_seconds").round(ROUND_SECONDS).alias("ml4t_seconds"),
        pl.col("framework_to_ml4t_ratio").round(2).alias("external_div_ml4t"),
    )
    .select(
        "strategy",
        "engine",
        "external_seconds",
        "ml4t_seconds",
        "external_div_ml4t",
    )
)
display(performance)

# %% tags=["results"]
plot_data = performance.to_pandas()
labels = [f"{row.strategy}\n{row.engine}" for row in plot_data.itertuples()]
y = list(range(len(plot_data)))
height = 0.36

# 高度随行数变化，宽度固定。各刻度标签占两行，如果高度固定，核验项目一多就会挤在一起。项目中保存的结果含十七个通过正确性验证的组合；宽度仍与排版栏宽相同。
_fig_height = 0.32 * len(plot_data) + 0.9
fig, ax = plt.subplots(figsize=(FIGSIZE["single_tall"][0], _fig_height), layout="constrained")
ax.barh(
    [value + height / 2 for value in y], plot_data["external_seconds"], height, label="External"
)
ax.barh([value - height / 2 for value in y], plot_data["ml4t_seconds"], height, label="ML4T")
ax.set_yticks(y, labels)
ax.set_xscale("log")
# 显示文字：引擎调用耗时中位数（秒，对数刻度）
ax.set_xlabel("Median engine-call seconds (log scale)")
# 显示文字：通过正确性核验的组合的实测耗时
ax.set_title("Measured runtime for correctness-passing pairs")
ax.legend()
ax.grid(axis="x", alpha=0.25)
# 替代文本按实际结果描述比较方向。哪一方更快会随数据行改变，若直接指定某个赢家，换台机器就可能不成立。
_ml4t_faster = int((plot_data["ml4t_seconds"] < plot_data["external_seconds"]).sum())
# 显示文字：成对的水平柱以对数秒数为横轴，每个策略和引擎组合各占一对，外部引擎在上方，ML4T 在下方。对数轴使数量级相差很大的耗时可以共用同一尺度。按策略成对展示而不按引擎汇总，使每一对柱都衡量同一种策略。
show_with_alt(
    fig,
    (
        "Paired horizontal bars on a logarithmic seconds axis, one pair per strategy and "
        "engine, with the external engine above and ML4T below in each pair. The axis is "
        "logarithmic so that runtimes of very different magnitude share one scale. Paired "
        "rather than grouped by engine so each comparison is between two bars measuring the "
        "same strategy."
    ),
)

# %% [markdown]
# 比值小于一表示该行外部引擎更快，大于一表示 ML4T 更快。VectorBT 各种工作负载上的快慢关系会变化。在本次运行中，Backtrader、Zipline 和 LEAN 各行的比值均大于一。这些是在特定日期、案例与机器上的测量，不能据此给整个框架排出稳定的速度名次。

# %% [markdown]
# <a id="5-what-the-evidence-supports"></a>
#
# ## 5. 这些证据支持什么结论？
#
# 证据支持在固定的引擎版本、配置及冻结输入下，表中列出的目标重放结果具有可比性。对于不支持的资产与框架组合，以及协议中关闭的生产交易成本和仓位规则，这里无法给出结论。单独的合成场景和压力测试套件用于检验约定覆盖范围与规模表现，不能取代真实数据比较。
