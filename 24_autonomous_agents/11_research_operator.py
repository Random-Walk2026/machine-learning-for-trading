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
# <a id="the-ml4t-research-operator-one-autonomous-iteration-on-a-real-case-study"></a>
#
# # ML4T 研究操作员：在真实案例中自主完成一轮迭代
#
# **Docker 镜像**：`ml4t`
#
# 笔记本 04 至 09 的预测流程为大语言模型（LLM）限定了类型明确的动作：发出 `search` 查询，或通过 `forecast` 提交概率，智能体返回经过校准的数值时即停止。如果实验空间的边界由库作者划定，这样的接口很合适。在真实案例中继续推进一条研究线索则是另一种工作：每个后续实验都需要写少量代码，将本章的库与实际运行日志登记库接起来。若想预先列举九个案例的所有后续动作，要么清单会无止境地增长，要么会挡住真正值得做的实验。
#
# 本笔记本采用生产环境中的编码智能体逐渐形成的**操作员**模式：一个精简的编排器向 LLM 提供一小组**通用工具**，用来读取、写入和编辑文件、运行 bash、查询 SQLite 登记库、检查 parquet 文件。下一步做什么由模型判断。具体任务知识位于操作员之外：**ml4t-data / ml4t-engineer / ml4t-diagnostic / ml4t-backtest** 提供运行环境，配套的 **[ml4t/skills](https://github.com/ml4t/skills)** 仓库提供方法规范。该仓库中的 `SKILL.md` 文件有版本记录，包含 `WRONG/CORRECT` 正误对照和相应的库调用指引。技能是本书的一项重要设计：前面章节用长篇正文讲授的方法被整理成智能体可以按需查阅的知识库。操作员把 LLM、各个库和技能连接起来。
#
# 这里让操作员研究 ETF 案例，请它执行 **§20.9 中的下一步建议**，原意如下：
#
# > *将 GBM、表格深度学习模型和 CAE 配置组合成集成模型，评估组合信号能否让留出集上的夏普比率更稳定。*
#
# **学习目标**：
#
# - 检查操作员提供的十种工具，并了解智能体如何通过 `list_skills` 和 `read_skill` 按需发现和阅读技能。
# - 针对 ETF 案例登记库完整回放一次操作员运行，包括它对 §20.9 集成实验中 IC 与夏普比率出现分歧的诊断。
# - 直接在本笔记本中并排查看两次运行的摘要：ETF 实验得到负面结果，`us_firm_characteristics` 案例则量化了容量筛选带来的影响。
# - 区分操作员、技能和库的责任：操作员提供精简的循环，技能承载方法，库负责计算。
#
# **前置知识**：[`04_research_agent`](04_research_agent.ipynb) 介绍智能体循环，[`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) 介绍评估，第 20 章 §20.9 给出各案例的后续研究建议。熟悉 `ml4t-diagnostic` 的 API（`cross_sectional_ic_series`、`compute_ic_hac_stats`）会有帮助，但不是必需条件；可以从智能体轨迹中看到其具体用法。
#
# 本笔记本默认重新显示已保存的轨迹。发布版本使用 `RUN_LIVE = False`，不会调用 API，也不会执行由模型提供的 shell 命令。

# %%
# 中文说明
# 回放（或运行）ML4T 研究操作员对 ETF 案例 §20.9 建议的一轮实验。
"""Replay (or run) one iteration of the ML4T Research Operator on ETFs §20.9."""

from __future__ import annotations

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import json
import re

import matplotlib.pyplot as plt
import polars as pl
import research_operator as ro
from IPython.display import Markdown, display

from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# 将 `RUN_LIVE` 保持为 `False` 会回放两次已保存的操作员运行，不调用 API，也不运行模型给出的 shell 命令。设为 `True` 则实时启动操作员；需要 `OPENROUTER_API_KEY`，而且会执行模型决定发出的命令。下文的安全说明专门针对这种实时运行路径。
#
# `PRICE_IN_PER_MTOK` 和 `PRICE_OUT_PER_MTOK` 分别是截至 2026 年 5 月 DeepSeek v4 Pro 在 OpenRouter 上每百万输入、输出 token 的美元价格。两者用于把存档的 token 数换算为近似费用。模型定价比本章其他内容变化得都快，应把所得金额当作量级参考；更新价格时只需调整这两个参数，计算公式不变。

# %% tags=["parameters"]
RUN_LIVE = False
PRICE_IN_PER_MTOK = 0.50
PRICE_OUT_PER_MTOK = 1.50

# %%
NOTEBOOK_DIR = get_chapter_dir(24)
ARTIFACTS_DIR = NOTEBOOK_DIR / "operator_artifacts"
ETFS_TRACE = ARTIFACTS_DIR / "run_etfs_20260504T223150.json"
US_FIRMS_TRACE = ARTIFACTS_DIR / "run_us_firm_characteristics_20260504T225521.json"
DEFAULT_TRACE = ETFS_TRACE

# %% [markdown]
# <a id="tool-surface"></a>
#
# ## 工具接口
#
# 一个精简的操作员提供十项工具。七项是编码智能体常用的通用操作，涵盖文件、bash、SQL 和 parquet；两项（`list_skills`、`read_skill`）让它在运行时检索独立的技能仓库；最后一项（`done`）用结构化摘要结束循环。

# %%
for schema in ro.TOOL_SCHEMAS:
    fn = schema["function"]
    desc = " ".join(fn["description"].split())
    print(f"  {fn['name']:18s}: {desc[:96]}")

# %% [markdown]
# <a id="skills-as-task-specific-knowledge"></a>
#
# ## 用技能提供任务所需的专门知识
#
# 技能仓库是**承载任务专门知识的一层**。每份 `SKILL.md` 都是一篇从概念出发的短教程：提出问题，给出 WRONG/CORRECT 正误示例，再用 `## Production Implementation` 小节指出该调用的 `ml4t-*` 库函数。操作员不会把这些文件预先塞进提示词；智能体在需要时主动*查找*它们。
#
# 技能库位于独立的配套仓库。可以克隆到代码仓库旁边（操作员的默认位置），也可以放在其他位置并让环境变量 `RESEARCH_OPERATOR_SKILLS_ROOT` 指向它：
#
# ```bash
# git clone https://github.com/ml4t/skills    # alongside the code repo
# # or: export RESEARCH_OPERATOR_SKILLS_ROOT=/path/to/skills
# ```
#
# <!-- ml4t-zh-fence:0074c062c0d6f8a4 -->
# **代码注释（中文对照）**
#
# - 第 1 行：将技能仓库克隆到代码仓库旁边。
# - 第 2 行：也可以设置 RESEARCH_OPERATOR_SKILLS_ROOT，让它指向技能库所在路径，具体命令见原行。
# <!-- /ml4t-zh-fence -->
#
# 若找不到技能库，`list_skills` 和 `read_skill` 会返回清晰的处理提示，其余部分仍可正常运行。

# %%
res = ro.tool_list_skills(category="validation")
if "error" in res:
    print(res["error"])
    print(res.get("hint", ""))
else:
    # 显示文字：验证类技能（`{res['n_skills']}` 项）：
    print(f"validation skills ({res['n_skills']}):")
    for s in res["skills"]:
        print(
            f"  {s['name']:32s} | library: {s['library'] or '(none)':18s} | {s['description'][:60]}"
        )

# %%
out = ro.tool_read_skill("walk-forward-cv")
if "error" in out:
    print(out["error"])
    print(out.get("hint", ""))
else:
    display(Markdown(out["content"][:1200] + "\n\n*…(truncated)*"))

# %% [markdown]
# <a id="the-task"></a>
#
# ## 任务
#
# 系统提示向智能体逐字提供 §20.9 的建议以及它要超越的基准：下方按智能体收到的原样打印 LSTM 在验证集和留出集上的夏普比率及其区间。提示还给出一个决定实验形态的事实：登记库中只有 LSTM 有留出集预测。智能体须决定是只在验证集上比较，还是重新训练另外三个模型族，补齐它们的留出集预测。给出约束并让它权衡，才能从它最后的选择中看出研究思路。
#
# 下方英文任务的具体要求是：围绕未来 21 个交易日的收益标签，分别找出 GBM、表格深度学习和条件自编码器排名第一的预测集；选择平均秩或标准分数平均法，并引用技能说明理由。用诊断库计算每日 IC、各折 IC 的稳定性和经 HAC 修正的标准误，与三个成分模型及排名第一的 LSTM 逐一比较。如果集成信号稳定，则按同样的计入成本、月度调仓、仅做多前若干名的回测口径报告夏普比率差值。基准提示同时给出验证和留出窗口的 IC、夏普比率及其区间；原始数字可逐项对照下方保留的英文提示。

# %%
print(ro.CASE_STUDY_TASKS["etfs"])

# %% [markdown]
# <a id="run-vs-replay"></a>
#
# ## 实时运行与回放
#
# 本笔记本默认回放 2026 年 5 月 4 日保存的轨迹。设置 `RUN_LIVE = True` 会发起新运行（环境中需要 `OPENROUTER_API_KEY`；使用 DeepSeek v4 Pro 的预算约为 \$1）。
#
# **以下安全说明仅适用于实时运行。** 实时模式允许模型通过 `shell=True` 在宿主机上执行任意 `bash` 命令。`ML4T_OUTPUT_DIR` 重定向和目录白名单是为了方便配合规则的模型工作，并不提供沙箱隔离。受诱导或判断出错的模型可以利用 shell 重定向（`> ~/anything`）、`rm -rf …` 或对外网络连接，超出预定目录范围，使用宿主机用户的权限。实时使用时应隔离宿主环境，例如在限制文件系统和网络访问的容器或 firejail 内运行。轨迹回放（`RUN_LIVE = False`）从不执行模型给出的命令，是这里唯一完全规避此风险的选项。

# %%
if not RUN_LIVE:
    trace_path = DEFAULT_TRACE
    # 显示文字：正在回放保存的轨迹：`{trace_path.name}`
    print(f"Replaying saved trace: {trace_path.name}")
    result = json.loads(trace_path.read_text())
else:
    # 显示文字：正在实时运行操作员，本次运行会产生费用。
    print("Running the operator live. This will spend money.")
    result = ro.run_operator()
    # 按固定轨迹所采用的、可直接提交的形式保存：将宿主机用户主目录规范化为 ``~``，从而可以把轨迹提交为回放资料，同时避免泄露采集主机上的用户名。
    out_path = ARTIFACTS_DIR / "run_etfs_live.json"
    out_path.write_text(
        json.dumps(ro.sanitize_operator_trace_for_commit(result), indent=2, default=str)
    )
    # 显示文字：轨迹已保存至 `{out_path}`
    print(f"Trace saved to: {out_path}")

# %% [markdown]
# 下方数字从轨迹中读取。操作员自己的比较脚本为每个模型打印结构固定的结果块，通过解析它，表格才能与采集记录保持一致：重新采集轨迹，表格会随之更新；如果新轨迹已不含所需内容，代码会在此处报错，避免悄悄显示上一次的数字。


# %%
_METRIC_BLOCK = re.compile(
    r"^\s*(?P<model>\S.*?):\s*\n"
    r"\s*IC=(?P<ic>-?[\d.]+), IC_IR=(?P<ic_ir>-?[\d.]+), t\(HAC\)=(?P<t>-?[\d.]+), p=[\d.]+\s*\n"
    r"\s*IC CI95=\[(?P<ic_lo>-?[\d.]+), (?P<ic_hi>-?[\d.]+)\], pct_pos=[\d.]+\s*\n"
    r"\s*Sharpe=(?P<sharpe>-?[\d.]+), CI95=\[(?P<sr_lo>-?[\d.]+), (?P<sr_hi>-?[\d.]+)\], "
    r"PSR p=(?P<psr>[\d.]+)\s*\n"
    r"\s*MaxDD=(?P<mdd>-?[\d.]+),",
    re.MULTILINE,
)


def _matched_comparison(trace: dict) -> tuple[str, dict[str, dict[str, float]]]:
    # 中文说明
    # 返回最后一次在同一运行中为两个模型评分时的表头和结果块。
    #
    # 运行过程中，操作员先后在不同配置方案下为多组模型评分。只有同时包含基准和集成模型的那一组才是使用同一配置方案得到的可比结果。如果对整条轨迹中的每个模型分别取最后一个结果块，就会把来自不同资产配置器的夏普比率并列在同一张表里。
    """Return the header and blocks of the last run that scored both models together.

    The operator scored several model sets during the session under different
    allocation configurations. Only a set containing both the baseline and the
    ensemble was scored under one allocation, so only that one is a comparison;
    taking the last block per model across the whole trace would put Sharpe
    figures from different allocators in the same table.
    """
    matched: tuple[str, dict[str, dict[str, float]]] | None = None
    for entry in trace["trace"]:
        result = entry.get("result")
        if not isinstance(result, dict):
            continue
        stdout = result.get("stdout_tail") or ""
        blocks: dict[str, dict[str, float]] = {}
        for match in _METRIC_BLOCK.finditer(stdout):
            row = match.groupdict()
            model = row.pop("model")
            blocks[model] = {k: float(v) for k, v in row.items()}
        has_pair = any(k.startswith("LSTM") for k in blocks) and any(
            k.startswith("ENSEMBLE") for k in blocks
        )
        if has_pair:
            header = next(
                (line.strip() for line in stdout.splitlines() if line.startswith("===")),
                "(allocation not recorded in the captured output)",
            )
            matched = (header, blocks)
    if matched is None:
        raise RuntimeError("the trace holds no run that scored both models under one allocation")
    return matched


# %%
allocation_header, etf_blocks = _matched_comparison(result)
baseline_key = next(k for k in etf_blocks if k.startswith("LSTM"))
ensemble_key = next(k for k in etf_blocks if k.startswith("ENSEMBLE"))
baseline, ensemble = etf_blocks[baseline_key], etf_blocks[ensemble_key]
# 显示文字：比较时使用的配置：`{allocation_header}`
print(f"Comparison scored under: {allocation_header}")


# %% [markdown]
# <a id="run-summary"></a>
#
# ## 运行摘要


# %%
def _run_cost(run: dict) -> float:
    # 中文说明
    # 按参数单元中声明的价格估算一次运行的费用。
    """Approximate what a run cost, at the rates declared in the parameters cell."""
    cost = (
        run["total_in_tokens"] * PRICE_IN_PER_MTOK + run["total_out_tokens"] * PRICE_OUT_PER_MTOK
    ) / 1e6
    return round(cost, 2)


def _human_money(run: dict) -> str:
    # 中文说明
    # 将 `_run_cost` 的结果格式化，以便打印摘要。
    """Format `_run_cost` for a printed summary."""
    return f"~${_run_cost(run):.2f}"


# 显示文字：模型：          `{result['model']}`
print(f"model:          {result['model']}")
# 显示文字：案例：          `{result.get('case_study', '(unset)')}`
print(f"case study:     {result.get('case_study', '(unset)')}")
print(f"turns:          {result['iterations']}")
# 显示文字：输入 token：    `{result['total_in_tokens']:>12,}`
print(f"tokens (in):    {result['total_in_tokens']:>12,}")
# 显示文字：输出 token：    `{result['total_out_tokens']:>12,}`
print(f"tokens (out):   {result['total_out_tokens']:>12,}")
# 显示文字：耗时：          `{result['elapsed_s']:.0f}` 秒
print(f"elapsed:        {result['elapsed_s']:.0f}s")
# 显示文字：估算费用：      `{_human_money(result)}`
print(f"approx cost:    {_human_money(result)}")
# %% [markdown]
# 智能体自己的收尾摘要把一个只覆盖验证窗口的实验说成了留出集结论。为保留审计记录的真实性，原始产物中的这段文字保持原样。下文在本次运行实际取得的证据范围内表述同一结果。正是这两段话之间的差别，说明为什么根据摘要采取行动前仍需有人审读。

# %%
# 显示文字：### 已保存的这次运行证实了什么
#
# 标准分数集成把平均截面 IC 从 `{baseline['ic']:.4f}` 提高到 `{ensemble['ic']:.4f}`，却把验证集夏普比率从 `{baseline['sharpe']:.3f}` 降到 `{ensemble['sharpe']:.3f}`。集成模型在若干折的 IC 为负，基准在相应折保持为正。运行观察到了这种关联，却没有单独识别出作用机制；实验也没有产生任何集成模型的留出集结果。
display(
    Markdown(
        "### What the captured run established\n\n"
        "The z-score ensemble raises mean cross-sectional IC from "
        f"{baseline['ic']:.4f} to {ensemble['ic']:.4f} and lowers validation Sharpe from "
        f"{baseline['sharpe']:.3f} to {ensemble['sharpe']:.3f}. Several ensemble folds carry "
        "negative IC where the baseline's stay positive. That is an association the run "
        "observed, not a mechanism it isolated, and the experiment produced no ensemble "
        "holdout result at all."
    )
)

# %% [markdown]
# <a id="where-the-turns-went"></a>
#
# ## 各轮调用花在了哪里
#
# 轨迹记录每一次工具调用。下方直方图展示这次运行实际把轮次花在了哪里。应关注分布的形状：先检查登记库和文件、发现并阅读技能，然后循环编写、修改和运行同一份实验脚本。如果主要时间一直在读，实验还没开始；如果主要时间都在运行，就已经顾不上检查自己产出了什么。
#
# 看到这样的次数统计，还应该问：分布在多大程度上由智能体决定？它只能在操作员提供的十种工具中选择。每次 `read_skill` 只能读一项技能，查阅五项就要调用五次；bash 工具又足够通用，整个实验可以压缩到一次调用里。同一个智能体换一套接口，直方图就会不同。这些次数适合比较使用这套接口的不同运行，不能泛化为智能体通常如何分配精力。

# %%
calls = [
    {"turn": e["turn"], "tool": e["name"]} for e in result["trace"] if e.get("type") == "tool_call"
]
hist = (
    pl.DataFrame(calls)
    .group_by("tool")
    .agg(pl.len().alias("n_calls"))
    .sort("n_calls", descending=True)
)

fig, ax = plt.subplots()
ax.barh(
    hist["tool"].to_list(),
    hist["n_calls"].to_list(),
    color=COLORS["blue"],
)
ax.invert_yaxis()
ax.bar_label(ax.containers[0], padding=3)
# 显示文字：工具调用次数
ax.set_xlabel("Tool calls")
# 显示文字：操作员工具
ax.set_ylabel("Operator tool")
# 显示文字：固定 ETF 回放中各项操作员工具的调用次数
# 显示文字：每项工具对应一根柱，按调用次数排序，柱旁标有实际次数
add_message_title(
    ax,
    "Tool calls by operator tool, in the pinned ETFs replay",
    subtitle="One bar per tool, sorted by call count; each bar carries its own count",
)
# 显示文字：水平柱状图显示各操作员工具在本次运行中的调用次数，按柱长从大到小排列，并逐一标出次数。前三项是
# 显示文字：，其余工具的调用次数明显较少。
show_with_alt(
    fig,
    "Horizontal bar chart of how many times the run called each operator tool, sorted longest "
    "bar first and labelled with its own count. The top three bars are "
    + ", ".join(row["tool"] for row in hist.head(3).iter_rows(named=True))
    + ", and the remaining tools trail well behind them.",
)

# %%
skill_reads = [
    e["args"].get("name_or_path")
    for e in result["trace"]
    if e.get("type") == "tool_call" and e.get("name") == "read_skill"
]
# 显示文字：查阅过的技能：
print("Skills consulted:")
for s in skill_reads:
    print(f"  {s}")

# %% [markdown]
# <a id="result-vs-the-209-baseline"></a>
#
# ## 与 §20.9 基准的比较
#
# 第 20 章按留出集夏普比率排列本案例的模型，LSTM 居首。智能体只在验证窗口测试集成模型，并说明了原因：登记库只有 LSTM 的留出集预测，要得到其他三个模型族的留出集预测，必须重新训练三者，成本比它实际运行的实验高一个数量级。随后，它沿用 LSTM 基准的回测规范，使两行结果只有构建组合所用的信号不同，并用 `ml4t.diagnostic.api` 计算 IC 和夏普比率。规范中指定的资产配置方案会打印在表格上方。

# %%
comparison = pl.DataFrame(
    [
        {
            "model": name,
            "eval_basis": "validation",
            "ic_mean": row["ic"],
            "ic_ir": row["ic_ir"],
            "val_sharpe": row["sharpe"],
            "val_sharpe_ci_lo": row["sr_lo"],
            "val_sharpe_ci_hi": row["sr_hi"],
            "psr_pvalue": row["psr"],
            "max_drawdown": row["mdd"],
        }
        for name, row in etf_blocks.items()
    ]
)
comparison

# %% [markdown]
# 表中区间是本次运行从回测得到的夏普比率区间。IC 列还存在表格未呈现的另一类不确定性。操作员脚本计算 IC 的 t 统计量时使用五阶滞后的 HAC 修正，标签却是未来 21 个交易日收益，相邻观测值有二十个交易日重叠；五阶滞后覆盖不了这种重叠。HAC 修正没有覆盖需要处理的依赖长度，修正并不充分；本次运行也没有测量偏差究竟有多大。
#
# 登记库中有基准模型按 20 阶滞后计算的结果，下方将其与操作员的数值并列。整条轨迹却没有集成模型在 20 阶滞后下的相应结果。因此无法用同一口径比较两者 IC 的不确定性，比较所依据的是点估计。

# %%
registry_lstm = next(
    row
    for entry in result["trace"]
    if entry.get("name") == "query_registry"
    for row in (entry.get("result") or {}).get("rows", [])
    if isinstance(row, dict)
    and row.get("config_name") == "lstm_h64"
    and row.get("split") == "validation"
    and "ic_t_hac" in row
)
# 显示文字：登记库中的 LSTM，20 阶滞后 HAC：t = `{registry_lstm['ic_t_hac']:.4f}`
print(f"Registry LSTM, 20-lag HAC:  t = {registry_lstm['ic_t_hac']:.4f}")
print(
    f"                            95% CI [{registry_lstm['ic_ci_lo']:.5f}, "
    f"{registry_lstm['ic_ci_hi']:.5f}]"
)
# 显示文字：操作员脚本，5 阶滞后 HAC：t = `{baseline['t']:.4f}`
print(f"Operator script, 5-lag HAC: t = {baseline['t']:.4f}")

# %% [markdown]
# 两个面板分别呈现秩相关和投资组合业绩，这正是本次运行要区分的问题。夏普比率误差棒表示操作员脚本记录的区间。

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])
model_labels = [name.split(" (")[0].split("_")[0] for name in comparison["model"].to_list()]
axes[0].bar(
    model_labels,
    comparison["ic_mean"].to_list(),
    color=COLORS["blue"],
)
# 显示文字：平均截面 IC
axes[0].set_ylabel("Mean cross-sectional IC")
axes[0].set_ylim(bottom=0)
axes[1].bar(
    model_labels,
    comparison["val_sharpe"].to_list(),
    color=COLORS["amber"],
)
axes[1].errorbar(
    model_labels,
    comparison["val_sharpe"].to_list(),
    yerr=[
        (comparison["val_sharpe"] - comparison["val_sharpe_ci_lo"]).to_list(),
        (comparison["val_sharpe_ci_hi"] - comparison["val_sharpe"]).to_list(),
    ],
    fmt="none",
    color=COLORS["neutral"],
    capsize=3,
)
# 显示文字：验证集夏普比率
axes[1].set_ylabel("Validation Sharpe ratio")
# 画出夏普比率区间的意义，正在于能看见其下限是否低于零。如果坐标轴从零开始，这部分区间就会被裁掉。
zero_line(axes[1])
axes[1].set_ylim(bottom=min(comparison["val_sharpe_ci_lo"].min(), 0) - 0.1)
for ax in axes:
    ax.tick_params(axis="x", labelrotation=30)
# 显示文字：各模型的秩相关与验证集夏普比率
# 显示文字：仅覆盖验证窗口；夏普比率的柱形标有本次运行记录的区间
add_message_title(
    axes[0],
    "Rank correlation and validation Sharpe, by model",
    subtitle="Validation window only; Sharpe bars carry the intervals the run recorded",
)
# 显示文字：两幅柱状图比较同一组模型。左图显示平均截面 IC，两根柱中集成模型较高。右图显示验证集夏普比率及其置信区间，以虚线标出零点。集成模型的柱较低，区间跨过零线，基准模型的区间则完全位于零线上方。
show_with_alt(
    fig,
    "Two bar charts over the same models. On the left, mean cross-sectional IC, where the "
    "ensemble bar is the taller of the two. On the right, validation Sharpe ratio with "
    "confidence intervals against a dashed line at zero, where the ensemble bar is the shorter "
    "and its interval crosses that line while the baseline's stays above it.",
)

# %%
# 显示文字：**运行结果。** 集成模型的秩相关较高，达到 `{ensemble['ic']:.4f}`，基准为 `{baseline['ic']:.4f}`；夏普比率较低，为 `{ensemble['sharpe']:.2f}`，基准为 `{baseline['sharpe']:.2f}`，两者相差 `{ensemble['sharpe'] - baseline['sharpe']:+.2f}`。集成模型的夏普比率区间 [`{ensemble['sr_lo']:.2f}`, `{ensemble['sr_hi']:.2f}`] 跨过零，基准的区间则没有。
display(
    Markdown(
        f"**What the run found.** The ensemble reaches the higher rank correlation, "
        f"{ensemble['ic']:.4f} against the baseline's {baseline['ic']:.4f}, and the "
        f"lower Sharpe, {ensemble['sharpe']:.2f} "
        f"against {baseline['sharpe']:.2f}, a difference of "
        f"{ensemble['sharpe'] - baseline['sharpe']:+.2f}. Its Sharpe interval "
        f"[{ensemble['sr_lo']:.2f}, {ensemble['sr_hi']:.2f}] spans zero; the baseline's does "
        f"not."
    )
)

# %% [markdown]
# 智能体在轨迹中给出的诊断是：集成模型各折 IC 在负值与较大的正值之间摆动，基准 IC 则一直较小且为正；`score_weighted_top_k` 配置器根据信号分数决定仓位大小，从而将这种不稳定性转化为组合损失。这是运行中观察到的关联，尚未通过实验单独识别其机制。它也呼应了第 20 章的结论：秩相关最高的模型族并非投资组合夏普比率最高的模型族，两者是在配置器把信号变成仓位时产生分歧的。这些判断都没有预先告诉操作员。
#
# **本次运行无法证实什么。** 实验只覆盖验证窗口，而本章的排名基于留出集，因此不能据此推翻原排名。要取得集成模型的留出集结果，必须有三个成分模型的留出集预测；登记库里没有。另一种做法是重新训练三个模型族，但成本比已做实验高一个数量级。智能体选择了成本低的路径，如实说明选择，最后报告了负面结果。这正是希望智能体具备的行为。

# %% [markdown]
# <a id="second-case-study-us-firm-characteristics-209-mcap-quartile-filter"></a>
#
# ## 第二个案例：美国公司特征与 §20.9 的市值四分位筛选
#
# 第二次运行研究另一个案例，操作员、技能仓库和库接口都相同。只改动 `RESEARCH_OPERATOR_CASE_STUDY` 和 `CASE_STUDY_TASKS` 中对应的任务条目。§20.9 对美国公司案例给出的后续建议是：
#
# > *按市值保留最高的三个四分位组，再次运行，看看在较为现实的策略容量约束下，夏普比率如何变化。*
#
# §20.1 指出，不论验证集还是留出集，夏普比率最高的策略，其多头和空头都集中在小市值股票上。这样一来，报告的亮眼数字依赖于策略可能无法大额交易的股票。本实验的假设是：剔除市值最低的四分之一股票，会明显削弱夏普比率。
#
# 英文任务要求在登记库中连接预测指标和回测指标，选择一个排名第一的预测集并说明理由。核对数据模式后，用滞后股票市值作为代理变量，在每个调仓日按当月完整股票池计算四分位界限。只对现有预测应用市值掩码，不重新训练；从登记库取出原回测规范，严格匹配多空十分位组合、月度调仓和分时期的成本。用诊断库计算 IC 及 HAC 修正，用案例回测器比较夏普比率、IC、最大回撤、换手率以及多空各端名义敞口，检验容量筛选对表现和成本敏感性的影响。

# %%
us_firms = json.loads(US_FIRMS_TRACE.read_text())

# 显示文字：模型：          `{us_firms['model']}`
print(f"model:          {us_firms['model']}")
# 显示文字：案例：          `{us_firms.get('case_study', '(unset)')}`
print(f"case study:     {us_firms.get('case_study', '(unset)')}")
print(f"turns:          {us_firms['iterations']}")
# 显示文字：输入 token：    `{us_firms['total_in_tokens']:>12,}`
print(f"tokens (in):    {us_firms['total_in_tokens']:>12,}")
# 显示文字：输出 token：    `{us_firms['total_out_tokens']:>12,}`
print(f"tokens (out):   {us_firms['total_out_tokens']:>12,}")
# 显示文字：耗时：          `{us_firms['elapsed_s']:.0f}` 秒
print(f"elapsed:        {us_firms['elapsed_s']:.0f}s")
# 显示文字：估算费用：      `{_human_money(us_firms)}`
print(f"approx cost:    {_human_money(us_firms)}")

# %% [markdown]
# 保留原始操作员产物，供审计查核。其文字解释高估了在信号层面筛选股票池能识别的效应，因此读者看到的回放会按实际评估范围为实验标注名称。

# %%
# 显示文字：### 存档记录中的验证集敏感性
#
# 本次存档中的操作员只保留最高三个市值四分位组已有的验证预测，并用相同规范重新回测。它没有重新训练模型，也没有估计市场冲击。因此，下列结果衡量的是信号对面向容量的筛选有多敏感，不能解释为可大规模实施的策略实际能取得的收益。
display(
    Markdown(
        "### Captured validation sensitivity\n\n"
        "The pinned operator filtered existing validation predictions to the "
        "top three market-cap quartiles and reran the same backtest specification. "
        "It did not retrain the model or estimate market impact. The following "
        "results therefore measure sensitivity to a capacity-oriented signal "
        "screen, not the return of a scalable implementation."
    )
)

# %% [markdown]
# 智能体以 Markdown 表格在摘要中报告比较结果。下方数字通过解析这张表取得，因而与存档一致。操作员脚本虽然打印了全部结果，但是部分内容超出了所采集标准输出的末尾，所以摘要是唯一完整的记录。若手工把数字录入笔记本，就会在原始产物之外再造一份没有同步保障的副本。


# %%
def _summary_table(summary: str) -> dict[str, tuple[float, float]]:
    # 中文说明
    # 读取智能体的 Markdown 结果表，整理为 {metric: (baseline, filtered)}，即“指标 →（基准值，筛选后值）”。
    """Read the agent's markdown results table as {metric: (baseline, filtered)}."""
    parsed: dict[str, tuple[float, float]] = {}
    for line in summary.splitlines():
        cells = [c.replace("*", "").replace("\u2212", "-").strip() for c in line.split("|")]
        if len(cells) < 5:
            continue
        numbers = [re.match(r"-?[\d,.]+", c) for c in cells[2:4]]
        if all(numbers) and cells[1]:
            parsed[cells[1]] = tuple(float(m.group().replace(",", "")) for m in numbers)
    return parsed


# %%
us_metrics = _summary_table(us_firms["final_summary"])
us_firms_comparison = pl.DataFrame(
    [
        {
            "metric": metric,
            "baseline_full_universe": before,
            "top3_quartile_mcap": after,
            "change_pct": round((after - before) / abs(before) * 100, 1) if before else None,
        }
        for metric, (before, after) in us_metrics.items()
    ]
)
us_firms_comparison

# %%
us_panels = ["Sharpe", "IC mean (HAC)", "Assets/period"]
fig, axes = plt.subplots(len(us_panels), 1, figsize=FIGSIZE["grid_3x2"])
for ax, metric in zip(axes, us_panels, strict=True):
    before, after = us_metrics[metric]
    ax.barh(
        ["Full universe", "Top 3 quartiles"],
        [before, after],
        color=[COLORS["neutral"], COLORS["blue"]],
    )
    ax.bar_label(ax.containers[0], padding=3)
    ax.set_xlabel(metric)
    ax.set_xlim(left=0)
    ax.invert_yaxis()
# 显示文字：完整股票池与市值最高三个四分位组的比较
# 显示文字：在验证窗口对信号进行筛选；没有重新训练或估计冲击成本
add_message_title(
    axes[0],
    "Full universe against the top three market-cap quartiles",
    subtitle="Validation-window signal filter; no retraining and no impact-cost estimate",
)
# 显示文字：纵向排列的三个面板分别按一项指标对比完整股票池和市值最高的三个四分位组：
# 显示文字：。每个面板中，筛选后的柱都较短，两根柱都标有对应数值。
show_with_alt(
    fig,
    "Three stacked panels, each comparing the full universe against the top three market-cap "
    "quartiles on one measure: " + ", ".join(us_panels) + ". In each panel the filtered bar is "
    "the shorter of the two, and both bars carry their own value as a label.",
)

# %%
# 显示文字：**筛选的影响。** 剔除市值最低的四分位组后，股票池缩小 `{abs((us_metrics['Assets/period'][1] - us_metrics['Assets/period'][0]) / us_metrics['Assets/period'][0]):.0%}`。夏普比率从 `{us_metrics['Sharpe'][0]:.2f}` 降至 `{us_metrics['Sharpe'][1]:.2f}`，平均 IC 从 `{us_metrics['IC mean (HAC)'][0]:.3f}` 降至 `{us_metrics['IC mean (HAC)'][1]:.3f}`，最大回撤从 `{us_metrics['Max Drawdown'][0]:.0%}` 加深到 `{us_metrics['Max Drawdown'][1]:.0%}`。换手率几乎没有变化。
display(
    Markdown(
        "**What the filter did.** Removing the smallest quartile takes "
        f"{abs((us_metrics['Assets/period'][1] - us_metrics['Assets/period'][0]) / us_metrics['Assets/period'][0]):.0%}"
        f" of the universe with it. Sharpe falls from {us_metrics['Sharpe'][0]:.2f} to "
        f"{us_metrics['Sharpe'][1]:.2f}, mean IC from {us_metrics['IC mean (HAC)'][0]:.3f} to "
        f"{us_metrics['IC mean (HAC)'][1]:.3f}, and maximum drawdown deepens from "
        f"{us_metrics['Max Drawdown'][0]:.0%} to {us_metrics['Max Drawdown'][1]:.0%}. Turnover "
        "barely moves."
    )
)

# %% [markdown]
# 策略的验证结果相当依赖那些筛选后已不允许持有的股票。这正是 §20.9 的建议试图弄清的问题。智能体也说出了两点限制，读者在解读时应一并记住。
#
# 筛选的是信号，模型没有重新训练，因此无法从这里推断只用较大市值股票拟合出的模型会发现什么。整个实验也没有估计市场冲击，所以测量的是对容量筛选的敏感性，并非具有可扩展性的实际策略能够实现的收益。换手率几乎不变就是一个线索：筛选信号只改变候选股票名单，并没有改变组合构建方式。
#
# 这里容易让人想到主动管理基本定律，但必须厘清它实际说了什么。它把投资组合的信息比率与信号的 IC 及独立押注的数量联系起来；在 IC *固定*时，缩小股票池会降低信息比率。定律并不预测 IC 本身会下降，也没有涉及回撤。本例中二者都变动了，这是两个独立的实证结果：筛选既缩小了股票池，也改变了包含哪些企业，本实验没有分离这两种变化的影响。
#
# 智能体提出的自然延伸是：**在筛选后的股票池上重新训练**，而不仅是筛选已有预测，观察模型能否在较大市值股票中找到先前被小盘股信号稀释的超额收益来源。

# %% [markdown]
# <a id="two-case-studies-side-by-side"></a>
#
# ## 并排比较两个案例
#
# 相同的操作员循环、技能和库处理了这两个案例。只有 `RESEARCH_OPERATOR_CASE_STUDY` 和任务配置发生变化。两次运行得出的结果不同，操作员如实记录了两者。

# %% [markdown]
# 每行的一对夏普比率分别对应相应调整前后的验证表现。ETF 案例比较基准与集成模型，美国公司案例比较完整股票池与筛选后的股票池。两对数字均取自前文解析过的同一份原始记录，表中没有手工再抄一遍的数值。

# %%
us_sharpe_before, us_sharpe_after = us_metrics["Sharpe"]
runs = [
    {
        "case_study": "etfs",
        "next_step": "Ensemble GBM+TabDL+CAE",
        "turns": result["iterations"],
        "tokens_in": result["total_in_tokens"],
        "tokens_out": result["total_out_tokens"],
        "elapsed_s": result["elapsed_s"],
        "cost_usd": _run_cost(result),
        "val_sharpe_before": round(baseline["sharpe"], 2),
        "val_sharpe_after": round(ensemble["sharpe"], 2),
        "outcome": "no improvement; diagnosed the gap between IC and Sharpe",
    },
    {
        "case_study": "us_firm_characteristics",
        "next_step": "Top-3-quartile mcap filter",
        "turns": us_firms["iterations"],
        "tokens_in": us_firms["total_in_tokens"],
        "tokens_out": us_firms["total_out_tokens"],
        "elapsed_s": us_firms["elapsed_s"],
        "cost_usd": _run_cost(us_firms),
        "val_sharpe_before": round(us_sharpe_before, 2),
        "val_sharpe_after": round(us_sharpe_after, 2),
        "outcome": "Sharpe falls once the smallest quartile is excluded",
    },
]
pl.DataFrame(runs)

# %% [markdown]
# <a id="what-this-demonstrates-for-chapter-24"></a>
#
# ## 这个例子为第 24 章说明了什么
#
# 1. **库本身就是工具。** 操作员从不直接导入 `ml4t.*` 下的模块。LLM 在认为需要时通过 `run_bash` 执行导入。它之所以用到 `cross_sectional_ic_series` 和 `compute_ic_hac_stats`，是因为它阅读了 `validation/evaluate-factor` 及 `concepts/information-coefficient`，并依照其中 `## Production Implementation` 小节的建议操作。
# 2. **技能承载专门知识。** `list_skills` 给出每个文件的一行摘要，智能体挑选了五项，分别调用 `read_skill`。系统提示词中没有嵌入技能正文，内容都是按需取得的；驱动智能体的运行框架与这层知识各有其职。
# 3. **操作员只是一个精简的循环。** `ro.run_operator()` 主要负责按工具模式分派调用、记录结果。领域逻辑留在技能和库中。在明确的任务与工具约束内，LLM 根据登记库、技能和库提供的证据，决定做什么实验、怎样集成、沿用哪个回测规范。
# 4. **负面结果同样值得记录。** 智能体没有虚构改进，而是诊断 IC 与夏普比率的分歧，并调用 `done()` 给出有依据的否定结论，符合 §20.9 提倡的实务研究规范。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **操作员可以通用，知识具有领域针对性。** 同一个循环处理了两个案例，只更换任务描述。技能承载方法，库执行计算，两者都没有塞进操作员的提示词中。
# 2. **当实验空间开放时，通用工具比预先列举动作更合适。** 本章前面的预测智能体只设两种动作，是因为两种就够。后续研究实验却是一个小程序，没有人能预先列完九个案例中所有值得编写的程序。
# 3. **按需查阅的知识可以扩充，全部塞进提示词则难以扩展。** 智能体先查看技能清单，再挑少数相关的精读。知识库增长时，系统提示词不必随之增长。
# 4. **应检验智能体能否如实报告负面结果。** 两次运行得到的都不及原先希望找到的，它们如实记录了这一点。一个虚构改进的智能体比没有智能体还糟，因为它的输出恰好长得像你希望看到的答案。
# 5. **用智能体自己的证据审读它的结论。** ETF 摘要把验证窗口的实验说成留出集结论。数字本身正确，叠加其上的主张却不成立。这类过度解读能通过各项自动检查，直到有人真正读过才会暴露。
# 6. **运行轨迹就是交付物。** 每条命令、每项输出和每个决定都已存盘。正因为如此，自主运行的实验既可重复，也可供人复核。
#
# **本实现的局限。** 两次运行、一个模型、两个案例，这些结果无法说明操作员多大比例的运行能产出有价值的发现。两项实验都没有重新训练模型，衡量的只是已有信号对变动的敏感性，无法说明为新环境重新拟合后模型会如何表现。实时运行使用宿主机用户的权限执行模型给出的 shell 命令，上述限制仅为便利措施，无法提供沙箱隔离。
#
# **读者可继续尝试**：
#
# - **换一个案例。** 设置 `RESEARCH_OPERATOR_CASE_STUDY=us_firm_characteristics`（也可选九个案例中的任意一个），在 `CASE_STUDY_TASKS` 中用一段话加入 §20.9 的任务。
# - **换一个模型。** 将 `RESEARCH_OPERATOR_MODEL` 设为任意兼容 OpenAI 的端点。本例中的模型费用只用于说明，而且会很快过时。
# - **增加一项技能。** 在 `~/ml4t/skills/{category}/` 下放一份带标准前置元数据的新 `SKILL.md`；`list_skills` 会在运行时发现它，无须改动代码。
# - **将成功的做法纳入正式配置。** 若实验取得经过验证的改进（本例并未取得），智能体轨迹就是更新案例登记库中主配置时可供查验的设计记录。
#
# **书中对应内容**：第 24 章 §24.8 将这种操作员视为 §24.6–§24.7 预测流程在生产环境中的对应实现。
