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
# <a id="experiment-tracking-with-mlflow-and-the-case-study-registry"></a>
#
# # 使用 MLflow 和案例研究登记表跟踪实验
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **对应书中内容**：第 26 章第 26.1、26.2、26.4、26.6 节。
# **预备知识**：基本的模型评估、验证流程，以及第 25 章的部署验证。
#
# **学习目标**：
# - 将运行日志作为实验跟踪工具来阅读：了解每行记录什么、如何标识一次运行，以及如何从结果追溯到生成它的文件。
# - 利用流水线写入的表重建一个可检索的模型运行目录，查明试过哪些方案、哪些尚未尝试。
# - 将同一份目录写入 MLflow，并核验其查询返回相同答案，从而区分跟踪工具带来的便利和实验记录规范本身带来的价值。
#
# **实验跟踪工具**应该能让人事后回答三个问题：运行过什么、得到了什么、能否复现。本书的案例已经能够回答这些问题：一份 SQLite 数据库记录各次运行，旁边的目录保存按内容寻址的文件包。本笔记本先读取这份登记表，手工组装答案，才能看清 MLflow 自动化的是哪一部分。
#
# **按内容寻址**意味着一次运行的标识符是生成该运行所用规格的哈希。因此相同规格总得到相同标识符，日志也就具备幂等性：重跑流水线，要么找到已经存在的一行，要么得到不同的哈希，不会出现同一次运行被重复记录成两行的第三种情况。

# %%
# 中文说明
# 使用 MLflow 与案例研究登记表跟踪实验：用两种方式读取同一份目录。
"""Experiment Tracking with MLflow and the Case-Study Registry: one catalog, read two ways."""

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `PRIMARY_LABEL` 和 `SECONDARY_LABEL` 指定运行目录要读取哪两个收益预测期限。案例会声明多个期限，读取其中两个就足以展示目录如何按标签分组，避免混合不同预测期的结果。
#
# `MAX_MLFLOW_RUNS` 限制写入 MLflow 的目录行数。在生产中会记录每次运行，但在笔记本中这样会拖慢演示。由于有上限，后面必须有意识地构造样本，不能简单截取目录开头。
#
# `PARITY_TOLERANCE` 规定两个系统报告的指标允许相差多少。两者读取同一份已存储数值，因此超出浮点噪声的偏差意味着至少一边报告了不同的运行。
#
# `BACKTEST_PANEL_ROWS` 和 `HASH_PREFIX_CHARS` 控制图中显示多少行回测数据，以及每根条形标签截取哈希的多长片段。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_1d"
SECONDARY_LABEL = "fwd_ret_5d"
MAX_MLFLOW_RUNS = 50
PARITY_TOLERANCE = 1e-8
BACKTEST_PANEL_ROWS = 6
HASH_PREFIX_CHARS = 4

# %%
import json
import sqlite3
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display

from utils.paths import get_case_study_dir, get_output_dir
from utils.style import COLORS, FIGSIZE, add_message_title, ml4t_palette, show_with_alt, zero_line

# 只按名称过滤指定警告。若笼统地忽略全部警告，读者需要看到的收敛与数值问题也会被掩盖。
warnings.filterwarnings("ignore", category=FutureWarning, module="mlflow")

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY_PATH = CASE_DIR / "run_log" / "registry.db"
TRAINING_DIR = CASE_DIR / "run_log" / "training"
PREDICTIONS_DIR = CASE_DIR / "run_log" / "predictions"

# 显示文字：使用 MLflow 与案例研究登记表跟踪实验
print("Experiment Tracking with MLflow and the Case-Study Registry")
print("=" * 60)


# %% [markdown]
# <a id="1-what-the-registry-records"></a>
#
# ## 1. 登记表记录什么？
#
# 运行日志要能回答上述三个问题，必须记录五类信息：运行的来源与沿革、所用数据及评估协议、配置、产物，以及实际采用的决策门槛。第 11 至 16 章的案例流水线分三个层次记录这些信息，每一层对应同一实验的一个阶段：
#
# $$\textrm{training run} \rightarrow \textrm{prediction set} \rightarrow \textrm{backtest run}$$
#
# 一次训练运行对应一个在给定配置下拟合的模型。一份预测集是该模型在一个数据划分上产生的预测。一次回测运行记录用这些预测构建的策略表现如何。每一层都以自身规范化规格的哈希作为标识符，并保存上一级的标识符。因此，从底层的一个夏普比率，可以一直追溯到顶层实际使用的确切配置和数据。

# %%
from case_studies.utils.registry import REGISTRY_SCHEMA_SQL, canonical_json, compute_hash

# 显示文字：登记表结构（数据表及索引）：
print("Registry schema (tables and indexes):")
for line in REGISTRY_SCHEMA_SQL.strip().split("\n"):
    stripped = line.strip()
    if stripped.startswith("CREATE TABLE") or stripped.startswith("CREATE INDEX"):
        print(f"  {stripped.split('(')[0]}")

# %% [markdown]
# <a id="the-hash-is-the-identifier"></a>
#
# ### 用哈希作标识符
#
# 先将规格规范化，再计算哈希，才能使标识符稳定。同一组设置不论以什么顺序写入，都会序列化为相同字节。因此，同一实验的两次运行会有意命中同一个标识，而不会不断积累成两行不同的记录。

# %%
example_config = {
    "family": "gbm",
    "label": "fwd_ret_1d",
    "config_name": "leaves_31_mae",
    "seed": 42,
}
example_hash = compute_hash(canonical_json(example_config))
print(f"Config:  {canonical_json(example_config)}")
print(f"Hash:    {example_hash}")
print(f"Stable:  {example_hash == compute_hash(canonical_json(example_config))}")

# %% [markdown]
# MLflow 的跟踪数据库以不同名称保存同类信息：参数、指标、文件位置和运行沿革。区别在于接口。下面先直接加载登记表，使第 7 节比较的是两个真正计算出的答案，而不是拿一个结果与一项未经证实的假设对照。


# %% [markdown]
# <a id="2-load-the-registry-tables"></a>
#
# ## 2. 加载登记表中的数据表
#
# 登记表将实验跟踪的核心数据存储在五张表中：`training_runs`、`prediction_sets`、`prediction_metrics`、`backtest_runs` 和 `backtest_metrics`。


# %%
def query_table(query: str, params: tuple[object, ...] = ()) -> pd.DataFrame:
    with sqlite3.connect(REGISTRY_PATH) as conn:
        return pd.read_sql_query(query, conn, params=params)


# %%
training_runs = query_table(
    """
    SELECT training_hash, family, label, config_name, created_at, spec_json
    FROM training_runs
    WHERE label IN (?, ?)
    """,
    (PRIMARY_LABEL, SECONDARY_LABEL),
)

backtest_runs = query_table(
    """
    SELECT br.backtest_hash, br.prediction_hash, br.spec_json, br.created_at,
           tr.label, tr.family, tr.config_name
    FROM backtest_runs br
    JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
    JOIN training_runs tr ON ps.training_hash = tr.training_hash
    WHERE tr.label IN (?, ?)
    """,
    (PRIMARY_LABEL, SECONDARY_LABEL),
)

# 显示文字：已加载训练运行：`{len(training_runs):,}` 次
print(f"Training runs loaded: {len(training_runs):,}")
# 显示文字：已加载回测运行：`{len(backtest_runs):,}` 次
print(f"Backtest runs loaded: {len(backtest_runs):,}")


# %% [markdown]
# <a id="3-build-the-searchable-experiment-catalog"></a>
#
# ## 3. 构建可检索的实验目录
#
# 将训练运行与各自的预测指标连接，重建通常在实验跟踪工具用户界面中看到的实验目录。


# %%
run_catalog = query_table(
    """
    SELECT
        tr.training_hash,
        tr.family,
        tr.label,
        tr.config_name,
        tr.created_at,
        ps.prediction_hash,
        ps.split,
        pm.ic_mean_daily AS ic_mean
    FROM training_runs tr
    JOIN prediction_sets ps ON tr.training_hash = ps.training_hash
    LEFT JOIN prediction_metrics pm
        ON ps.prediction_hash = pm.prediction_hash
    WHERE tr.label IN (?, ?)
      AND ps.split = 'validation'
      AND pm.ic_mean_daily IS NOT NULL
      AND pm.ic_n_days > 0
    ORDER BY tr.label, tr.family, pm.ic_mean_daily DESC
    """,
    (PRIMARY_LABEL, SECONDARY_LABEL),
)

# 显示文字：验证集预测集合数：`{len(run_catalog):,}`
print(f"Validation prediction sets: {len(run_catalog):,}")
run_catalog.head(10)


# %%
best_validation = (
    run_catalog.sort_values("ic_mean", ascending=False)
    .groupby(["label", "family"], as_index=False)
    .first()
    .sort_values(["label", "ic_mean"], ascending=[True, False])
)
best_validation


# %% [markdown]
# 目录回答了实验复核中的第一个问题：试过哪些配置，每个配置的得分如何？
#
# 它不能直接回答该部署哪个配置。信息系数（IC）是模型得分与其所预测收益的秩相关系数，按它排序可以说明哪个模型给横截面排得最好，描述的是预测质量。本流水线实际按验证期回测夏普比率选择，因为模型排序效果即使很好，计入换手和成本后也可能形成无人愿意持有的组合。目录负责排名，选择则在其他环节完成。


# %% [markdown]
# <a id="4-what-the-predictions-did-as-a-portfolio"></a>
#
# ## 4. 将预测用于组合后表现如何？
#
# 回测表记录了每一份预测集形成策略后的结果，这正是上一节无法给出的证据。读取它还能让目录揭示缺口：有预测集却没有回测行，意味着该运行已拟合，却从未作为策略评估。如果跟踪工具只列出现成的结果，就看不出哪里缺测。
#
# 查询限制在登记表以 `stage='signal'` 记录的等权基准上。其他阶段是在这一基准上改变配置器、成本假设或附加风险控制，因此跨阶段比较会把这些附加层的影响混入模型比较。


# %%
backtest_pivot = query_table(
    """
    SELECT
        tr.family,
        tr.label,
        tr.config_name,
        br.backtest_hash,
        bm.sharpe,
        bm.cagr,
        bm.max_drawdown,
        bm.total_return
    FROM backtest_runs br
    JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
    JOIN training_runs tr ON ps.training_hash = tr.training_hash
    JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
    WHERE tr.label IN (?, ?)
      AND br.stage = 'signal'
    """,
    (PRIMARY_LABEL, SECONDARY_LABEL),
)

if "sharpe" in backtest_pivot.columns:
    backtest_pivot = backtest_pivot.sort_values("sharpe", ascending=False)

backtest_pivot.head(10)


# %% [markdown]
# <a id="5-trace-one-run-back-to-its-files"></a>
#
# ## 5. 将一次运行追溯到文件
#
# 这是第三个问题：能否复现？表格里的一项指标无法独自回答。通过文件清单，可以从目录中的一行找到控制模型拟合的规格及其产生的预测文件，两者都使用该行记录的哈希寻址。如果这里缺少所指向的文件，“能够复现”的说法就无法成立。


# %%
selected = best_validation.iloc[0]
selected_training_hash = selected["training_hash"]
selected_prediction_hash = selected["prediction_hash"]

training_dir = TRAINING_DIR / selected_training_hash
prediction_dir = PREDICTIONS_DIR / selected_prediction_hash
run_log_display = Path("case_studies") / CASE_STUDY_ID / "run_log"

manifest = pd.DataFrame(
    [
        {
            "artifact": "training spec",
            "path": str(run_log_display / "training" / selected_training_hash / "spec.json"),
            "exists": (training_dir / "spec.json").exists(),
        },
        {
            "artifact": "predictions",
            "path": str(
                run_log_display / "predictions" / selected_prediction_hash / "predictions.parquet"
            ),
            "exists": (prediction_dir / "predictions.parquet").exists(),
        },
    ]
)
manifest


# %%
if (training_dir / "spec.json").exists():
    spec = json.loads((training_dir / "spec.json").read_text())
    # 显示文字：选定的训练运行：`{selected_training_hash}`
    print(f"Selected training run: {selected_training_hash}")
    # 显示文字：模型家族：`{spec.get('family')}`；配置：`{spec.get('config_name')}`
    print(f"Family: {spec.get('family')}, Config: {spec.get('config_name')}")
    # 显示文字：标签：`{spec.get('label')}`；随机种子：`{spec.get('seed')}`
    print(f"Label: {spec.get('label')}, Seed: {spec.get('seed')}")
    # 显示文字：标识版本：`{spec.get('identity_version')}`；层级：`{spec.get('execution_tier')}`
    print(f"Identity version: {spec.get('identity_version')}, Tier: {spec.get('execution_tier')}")
    # 显示文字：完整规格：
    # `{json.dumps(spec, indent=2)}`
    print(f"\nFull spec:\n{json.dumps(spec, indent=2)}")

if (prediction_dir / "predictions.parquet").exists():
    sample = pl.read_parquet(prediction_dir / "predictions.parquet").head(5)
    # 显示文字：预测样例（`{selected_prediction_hash}`）：
    print(f"\nSample predictions ({selected_prediction_hash}):")
    display(sample)


# %% [markdown]
# <a id="6-the-catalog-as-a-picture"></a>
#
# ## 6. 将目录画出来
#
# 目录中有两类信息需要从整体形状阅读，而非查看某一行。第一类是同一家族的得分分布：最佳运行是否位于紧密的集群内，或是远高于其他分散结果？家族间的差距相对各自内部的分散程度有多大？第二类是不同配置下基准夏普比率的变化范围。
#
# 这两类图能提示该调查什么，不能直接给出答案。每个配置的得分并非独立抽样。同一家族内的配置共享特征、时间折以及许多拟合状态，因此一个紧密集群可能只是同一过拟合结果的多个版本，一项孤立的高分也可能是真改进。读分布能帮助确定下一步要验证哪一种解释。真正的检验依靠留出评估，而留出集仅应使用一次。


# %%
family_counts = run_catalog.groupby(["label", "family"]).size().reset_index(name="run_count")

# %%
FAMILY_DISPLAY = {
    "deep_learning": "deep learning",
    "latent_factors": "latent factors",
    "linear": "linear",
    "tabular_dl": "tabular DL",
    "gbm": "GBM",
}


def family_label(name: str) -> str:
    return FAMILY_DISPLAY.get(name, name)


# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h"], constrained_layout=True)

# 使用经验累积分布代替点带图：各模型家族的运行次数可相差一个数量级。累积曲线可以对比分布形状，不会让样本较密的家族遮住较稀的家族。
ax1 = axes[0]
family_order = run_catalog.groupby("family")["ic_mean"].median().sort_values().index.tolist()
family_colors = dict(zip(family_order, ml4t_palette(len(family_order), categorical=True)))
for family_name in family_order:
    values = run_catalog.loc[run_catalog["family"] == family_name, "ic_mean"].sort_values()
    share = np.arange(1, len(values) + 1) / len(values)
    ax1.step(
        values,
        share,
        where="post",
        linewidth=2,
        color=family_colors[family_name],
        label=f"{family_label(family_name)} (n={len(values)})",
    )
zero_line(ax1, axis="x")
ax1.set_ylim(0, 1.02)
# 显示文字：各模型家族的验证期信息系数分布
# 显示文字：各家族运行得分不高于各取值的比例
add_message_title(
    ax1,
    "Distribution of validation information coefficient by family",
    subtitle="Share of a family's runs at or below each value",
)
# 显示文字：日均 IC
ax1.set_xlabel("Mean daily IC")
# 显示文字：运行占比
ax1.set_ylabel("Share of runs")
ax1.legend(loc="lower right", fontsize=8, frameon=False)

ax2 = axes[1]
if backtest_pivot.empty or "sharpe" not in backtest_pivot.columns:
    # 显示文字：对于本笔记本读取的标签，
    # 登记表中没有基准回测记录
    ax2.text(
        0.5,
        0.5,
        "No baseline backtest rows in the registry\nfor the labels this notebook reads",
        ha="center",
        va="center",
        transform=ax2.transAxes,
    )
    ax2.set_xticks([])
    ax2.set_yticks([])
    # 显示文字：各配置的基准回测夏普比率
    add_message_title(ax2, "Baseline backtest Sharpe by configuration")
else:
    shown = backtest_pivot.head(BACKTEST_PANEL_ROWS).sort_values("sharpe")
    ax2.barh(
        shown["config_name"] + " / " + shown["backtest_hash"].str[:HASH_PREFIX_CHARS],
        shown["sharpe"].fillna(0),
        color=COLORS["positive"],
    )
    # 显示文字：从高到低，最多显示 `{BACKTEST_PANEL_ROWS}` 个配置
    add_message_title(
        ax2,
        "Baseline backtest Sharpe by configuration",
        subtitle=f"Highest first, at most {BACKTEST_PANEL_ROWS} configurations",
    )
    # 显示文字：年化夏普比率
    ax2.set_xlabel("Annualized Sharpe ratio")
    ax2.tick_params(axis="y", labelsize=7)

# 显示文字：左图为各模型家族的阶梯曲线：横轴为日均验证 IC，纵轴为该家族运行中 IC 小于或等于该值的比例；零点以竖虚线标出，各图例标签列出运行次数。右图按配置绘制基准回测夏普比率的水平条形图；如果登记表在这些标签下没有基准回测行，就显示说明文字。
show_with_alt(
    fig,
    "Two panels. Left: one step curve per model family giving the share of that family's "
    "runs whose mean daily validation information coefficient is at or below each value, "
    "against a dashed vertical line at zero, with the run count in each legend entry. "
    "Right: a horizontal bar chart of baseline backtest Sharpe by configuration, or a note "
    "that the registry holds no baseline backtest rows for these labels.",
)


# %% [markdown]
# <a id="best-validation-runs"></a>
#
# ### 验证期表现最佳的运行

# %%
best_validation[["training_hash", "family", "label", "config_name", "ic_mean"]]

# %% [markdown]
# 每个家族与标签组合保留一行，记录其中日均验证 IC 最高的运行。先分组再排名，目录扩大后表格仍然可读；如果直接把全部运行放在一起排序，靠前结果往往只是同一家族参数网格的多个变体。

# %% [markdown]
# <a id="training-run-counts-by-family-and-label"></a>
#
# ### 各家族和标签的训练运行计数

# %%
family_counts

# %% [markdown]
# 按标签统计每个家族实际尝试多少种配置，这就是实验预算，值得单独记录。一个家族试了一百种方式，另一个只试两种，仅对比最佳得分并不公平：即使没有任何改进，抽得越多，最大值也容易更高。究竟高多少取决于配置之间的相关程度，计数本身无法告诉我们答案；但它能让这种不对称显现，而每家族只列最佳运行的目录会将其隐去。

# %% [markdown]
# <a id="selected-run-manifest"></a>
#
# ### 选定运行的文件清单

# %%
manifest


# %% [markdown]
# <a id="7-mlflow-experiment-tracking"></a>
#
# ## 7. 使用 MLflow 跟踪实验
#
# 上方结果全部来自针对该结构编写的 SQL。MLflow 将相同操作作为库接口提供，包括 `log_params`、`log_metrics`、`log_artifact` 与 `search_runs`，并配有自有数据结构与 Web 界面。
#
# 下面将目录写入本地 MLflow 存储，再通过其 API 查询。关键在于最后的核对：如果两边返回同一批运行、顺序也相同，便能看到跟踪器提供的是接口与基础设施；真正使两套系统都值得信任的性质——确定性哈希、能落实到具体文件的清单，以及已记录的规格——来自最初写入这些运行的流水线。

# %%
import logging

import mlflow

# MLflow 使用自己的记录器以 INFO 级别报告结构与实验的创建，这些消息会作为 stderr 出现在仓库保存的渲染中。这里仅按名称将该记录器提高到 WARNING，因此 MLflow 报告的实际问题仍能被读者看到。
logging.getLogger("mlflow").setLevel(logging.WARNING)

# 显示文字：MLflow `{mlflow.__version__}` 可用
print(f"MLflow {mlflow.__version__} available")


# %% [markdown]
# <a id="set-up-a-local-file-backed-tracking-store"></a>
#
# ### 建立以本地文件为后端的跟踪存储
#
# MLflow 可以直接写入本地目录而不启动服务器，因此适合在笔记本中使用。存储位于本章的输出目录下，避免在源码旁写入文件。

# %%
import shutil

MLFLOW_DIR = get_output_dir(26, "mlflow_tracking")
# 如果保留了上次中断运行的存储，search_runs 也会返回其中的旧运行；下方一致性检查就会错误地与本次从未记录的行比较。
shutil.rmtree(MLFLOW_DIR, ignore_errors=True)
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}")
experiment = mlflow.set_experiment(CASE_STUDY_ID)
# 显示文字：跟踪 URI：`{MLFLOW_DIR}`
print(f"Tracking URI : {MLFLOW_DIR}")
# 显示文字：实验：`{experiment.name}`（id=`{experiment.experiment_id}`）
print(f"Experiment   : {experiment.name} (id={experiment.experiment_id})")


# %% [markdown]
# <a id="log-catalog-runs-into-mlflow"></a>
#
# ### 将目录运行写入 MLflow
#
# 样本是有意构造的。每个“家族—标签”组的第一名先入选，剩余名额再从其他运行中按 IC 由高到低填充。
#
# 这样才能让最终核对有意义。若仅在全目录简单截取前 N 名，某组的最佳运行可能不在全局前 `MAX_MLFLOW_RUNS` 名，在手工目录中存在却不会进入 MLflow。比较报告出的差异就只是抽样造成的。


# %%
def log_catalog_to_mlflow(catalog: pd.DataFrame, max_runs: int = MAX_MLFLOW_RUNS) -> int:
    # 中文说明
    # 将目录各行写成 MLflow 运行，返回已写入的数量。
    #
    # 生产流水线会在每个训练任务结束时记录一次运行。这里设置上限仅为让笔记本尽快运行完。
    """Log catalog rows as MLflow runs, returning how many were logged.

    A production pipeline logs one run as each training job finishes, so the cap exists
    only to keep this notebook fast.
    """
    logged = 0
    for row in catalog.itertuples(index=False):
        if logged >= max_runs:
            break
        ic = row.ic_mean
        if ic is None or (isinstance(ic, float) and pd.isna(ic)):
            continue

        with mlflow.start_run(run_name=row.training_hash):
            params = {"family": str(row.family), "label": str(row.label)}
            if row.config_name is not None:
                params["config_name"] = str(row.config_name)
            mlflow.log_params(params)

            metrics = {"ic_mean_daily": float(ic)}
            mlflow.log_metrics(metrics)

            spec_path = TRAINING_DIR / row.training_hash / "spec.json"
            if spec_path.exists():
                mlflow.log_artifact(str(spec_path))

        logged += 1
    return logged


leader_hashes = set(best_validation["training_hash"])
leaders = run_catalog[run_catalog["training_hash"].isin(leader_hashes)]
remaining = run_catalog[~run_catalog["training_hash"].isin(leader_hashes)].sort_values(
    "ic_mean", ascending=False
)
catalog_sample = pd.concat([leaders, remaining], ignore_index=True).head(MAX_MLFLOW_RUNS)
assert leader_hashes.issubset(set(catalog_sample["training_hash"]))
n_logged = log_catalog_to_mlflow(catalog_sample, max_runs=len(catalog_sample))
assert n_logged == len(catalog_sample)
# 显示文字：已将 `{n_logged}` 次运行写入 MLflow 实验“`{CASE_STUDY_ID}`”
print(f"Logged {n_logged} runs into MLflow experiment '{CASE_STUDY_ID}'")


# %% [markdown]
# <a id="query-runs-with-search_runs"></a>
#
# ### 使用 `search_runs` 查询运行
#
# `search_runs` 返回 DataFrame，其列名分别带有 `params.` 和 `metrics.` 前缀，反映 MLflow 的存储约定：参数是它不会解释的字符串，指标则是可以排序及筛选的数值。记录时由调用方决定如何区分二者，这一建模决定将影响今后能够怎样查询。

# %%
all_runs = mlflow.search_runs(
    experiment_names=[CASE_STUDY_ID],
    order_by=["metrics.ic_mean_daily DESC"],
)
# 显示文字：已跟踪运行总数：`{len(all_runs)}`
print(f"Total runs tracked: {len(all_runs)}")
all_runs[
    [
        "run_id",
        "tags.mlflow.runName",
        "params.family",
        "params.label",
        "metrics.ic_mean_daily",
    ]
].head(10)


# %% [markdown]
# <a id="filter-by-family"></a>
#
# ### 按模型家族筛选
#
# `filter_string` 支持对相同的参数和指标使用类似 SQL 的谓词；第 3 节分组排名以 `GROUP BY` 实现的就是这一操作。

# %%
gbm_runs = mlflow.search_runs(
    experiment_names=[CASE_STUDY_ID],
    filter_string="params.family = 'gbm'",
    order_by=["metrics.ic_mean_daily DESC"],
)
# 显示文字：GBM 家族运行数：`{len(gbm_runs)}`
print(f"GBM runs: {len(gbm_runs)}")
gbm_runs[
    [
        "tags.mlflow.runName",
        "params.label",
        "params.config_name",
        "metrics.ic_mean_daily",
    ]
].head(10)


# %% [markdown]
# <a id="verify-ranking-parity-with-the-manual-catalog"></a>
#
# ### 核验排名是否与手工目录一致
#
# 按家族与标签做外连接。若某一系统有一个组而另一系统没有，差异应使测试失败，不能让缺组在连接中消失。还要同时核对每组最佳运行的身份及其指标，因为数值相同、产生数值的运行却不同，是一种更值得关注的故障。

# %%
mlflow_best = (
    all_runs.sort_values("metrics.ic_mean_daily", ascending=False)
    .groupby(["params.label", "params.family"], as_index=False)
    .first()
)
mlflow_best_compact = mlflow_best.rename(
    columns={
        "tags.mlflow.runName": "training_hash",
        "params.family": "family",
        "params.label": "label",
        "metrics.ic_mean_daily": "ic_mean",
    }
)[["training_hash", "family", "label", "ic_mean"]].sort_values(
    ["label", "ic_mean"], ascending=[True, False]
)

manual_best_compact = best_validation[["training_hash", "family", "label", "ic_mean"]].sort_values(
    ["label", "ic_mean"], ascending=[True, False]
)

comparison = mlflow_best_compact.merge(
    manual_best_compact,
    on=["family", "label"],
    how="outer",
    suffixes=("_mlflow", "_manual"),
    indicator=True,
)
comparison["ic_match"] = (
    comparison["ic_mean_mlflow"] - comparison["ic_mean_manual"]
).abs() < PARITY_TOLERANCE
comparison["hash_match"] = comparison["training_hash_mlflow"] == comparison["training_hash_manual"]
assert (comparison["_merge"] == "both").all()
assert comparison[["ic_match", "hash_match"]].all().all()
# 显示文字：排名一致性检查（MLflow 与手工目录）：
print("Ranking parity check (MLflow vs manual catalog):")
comparison

# %% [markdown]
# 上面的断言会检查两边的结果。只要任一侧缺少某个分组，或两边查出的组内第一名不是同一次运行，或该运行的指标值之差超出允许范围，笔记本就会停止执行。
#
# 核对通过，只能说明 MLflow 的查询能返回先前写入的目录。这里检验的是记录和查询两个环节。至于在选择部署模型时，是否应按这个指标给候选模型排序，第 3 节已经给出了否定的答案。


# %% [markdown]
# <a id="clean-up"></a>
#
# ### 清理
#
# 跟踪存储写入了本章输出目录，这里将其移除。生产存储则需要持久化并由多人共享，这也是跟踪工具区别于单份日志文件的重要功能。

# %%
shutil.rmtree(MLFLOW_DIR, ignore_errors=True)
# 显示文字：已清理跟踪存储：`{MLFLOW_DIR}`
print(f"Cleaned up tracking store: {MLFLOW_DIR}")


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 实验跟踪工具应能回答三个问题：运行过什么？得到了什么？能否复现？第三个问题是指标表本身回答不了的。一条记录能否解析到具体的规格与文件，决定了它是可核查的记录还是一句主张。
# 2. 以实验规格的哈希标识一次运行。这让日志具备幂等性：重跑不会产生重复描述同一实验的两行；配置改变会生成新的标识，而不是改写旧记录。
# 3. 除实验结果外，还要记录实验预算。一个家族尝试一百种方式，另一个只尝试两种，不能单凭最好成绩直接比较，因为抽样更多时，即使毫无改进，最大值也容易更高。计数无法说明会高多少，却能揭示这种不对称，而每家族只报最佳值会掩盖它。
# 4. 保持排名与选择的区别。按信息系数排列目录，回答的是哪个模型的横截面排序效果最好；它不决定是否部署。如果跟踪界面只展示一种排序，很容易使人将前者当作后者。
# 5. 工具提供接口与基础设施，可信度来自记录规范。确定性标识符、有对应文件的清单及已记录的规格，都是写入实验的流水线本身所具备的性质。正因为这些基础已经存在，MLflow 才能精确重现该目录。
#
# **已知局限**
#
# - 一致性检查只涵盖单一案例中实际写入的运行，并使用一个指标。它能证明查询返回给定目录，不能证明任一系统对不同结构的目录也已正确配置。
# - 跟踪存储仅在本地供单用户使用，结束时即删除。多用户协作、访问控制与持久化 Web 界面是选择 MLflow 的重要理由，本例未检验这些功能。
# - 目录仅读取一个案例中的两个标签。如果要构建覆盖所有案例的视图，还需协调各自独立登记表中的运行。
#
# **下一步**：这是第 26 章的最后一本笔记本。本章正文结尾以检测、响应、自动化安全三个治理层次收束；它们与这些笔记本中的 MLOps 组件相配合，使已部署策略可被审计。
