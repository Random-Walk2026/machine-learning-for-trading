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
# <a id="option-analytics-five-ways-to-say-the-cross-section-moves-together"></a>
#
# # 期权分析：刻画股票横截面联动的五种方法
#
# 此前的每个模型都用股票自身的特征预测其收益率。潜在因子模型族的出发点不同：假设任一股票一周内的波动，大部分来自它所暴露于的少数几种共同变动。那么，值得估计的就是这些共同变动，以及每只股票对它们的暴露程度，预测值则由这些暴露推得。
#
# **这一思路可以用多种估计量实现，本案例拟合了其中五种。** 每种估计量的结果都在单独的笔记本中发布，因为它们能使用的信息和拟合目标各不相同。如果把结果混在一张表里，恰恰会掩盖最值得关注的差异：
#
# | 笔记本 | 模型 | 因子暴露的来源 | 拟合目标 |
# | --- | --- | --- | --- |
# | [`11a_pca`](11a_pca.ipynb) | `pca` | 仅使用收益率面板 | 描述面板 |
# | [`11b_ipca`](11b_ipca.ipynb) | `ipca` | 特征的线性映射 | 描述面板 |
# | [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) | `cae` | 以特征为输入的神经网络 | 描述面板 |
# | [`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) | `sdf` | 无因子暴露，使用定价核 | 为横截面上的资产定价 |
# | [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) | `sae` | 以特征为输入的神经网络 | 描述面板*并*进行预测 |
#
# **先自上而下读第三列，再对照第四列。** 前三行的差别仅在于同一个映射的函数形式，顺序很清楚：不加条件、线性条件映射、非线性条件映射。第四行改变的是问题本身，而非映射形式。第五行在第三行的损失函数中加入了未来收益率，因此 `11c` 和 `11e` 构成了这个模型族中唯一一组可作受控比较的模型。
#
# **本笔记本不给这些模型排名。** 它读取同组笔记本发布的五组预测集，检查它们合起来是否覆盖训练清单声明的每个模型，并将各模型的验证集 IC 并列展示，以便一览整个模型族。模型选择在 [`14_backtest`](14_backtest.ipynb) 中进行，考察所有模型的所有检查点，依据是验证集回测的夏普比率，而非这里展示的 IC。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 说明五种估计量的共同点，以及它们在哪两个维度上有所不同。
# - 检查分散在多个笔记本中的模型族是否涵盖清单中声明的全部模型，并在覆盖不全时发现遗漏。
# - 解读模型族层面的 IC 比较，而不把它当作模型选择的结果。
#
# **本书参考章节**：第 14 章（潜在因子模型），第 14.2 至 14.6 节。
#
# **前提条件**：同组的五个笔记本均已运行，并各自发布了一组预测集。本笔记本只读取注册表，不拟合模型。
#
# **写入内容**：无。本笔记本只读展示同组五个笔记本已登记的内容。

# %%
# 中文说明
# 读取已发布的五组潜在因子模型预测集，统一展示整个模型族。
"""Read the five published latent-factor populations as one family view."""

import re

import plotly.graph_objects as go
import polars as pl

from case_studies.research import PredictionCatalog, configured_model_menu, open_study
from case_studies.utils.notebook_contracts import declared_population_members
from utils.paths import REPO_ROOT
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-does-the-familys-split-cover-its-menu"></a>
#
# ## 1. 拆分后的模型族是否覆盖清单中的全部模型？
#
# 如果在同一个笔记本中拟合整个模型族，就不会悄无声息地漏掉某个模型：笔记本会加载清单并逐一拟合其中的模型。拆分到五个笔记本后，就可能发生遗漏，因为每个笔记本只指定自己发布的那个模型，而没有任何环节检查它们的并集。如果训练清单新增了一个模型，却没有笔记本负责发布它，这个模型就始终不会被拟合。下游唯一能看到的迹象是，模型族看起来比实际规模小。
#
# 因此，这里要检查并集。同组每个笔记本都在参数单元格中声明 `MODEL_NAME`。这里从代码仓库中读取笔记本的**源文件**，而不去案例的数据目录查找，因为 `ML4T_OUTPUT_DIR` 会重定向数据目录，届时文件名通配模式将匹配不到任何文件。如果没有匹配到文件，就抛出异常，而不是把所有已声明的模型都报告为无人负责发布。这是两种不同的故障，否则表现出来会一模一样。

# %%
notebook_dir = REPO_ROOT / "case_studies" / CASE_STUDY_ID
siblings = sorted(notebook_dir.glob("11[a-z]_*.py"))
if not siblings:
    raise RuntimeError(f"no latent-factor sibling notebooks found under {notebook_dir}")

claimed: dict[str, str] = {}
for path in siblings:
    match = re.search(r'^MODEL_NAME\s*=\s*"([^"]+)"', path.read_text(), re.MULTILINE)
    if match is None:
        raise RuntimeError(f"{path.name} declares no MODEL_NAME in its parameters cell")
    claimed[match.group(1)] = path.name

menu = configured_model_menu(CASE_STUDY_ID).filter(pl.col("family") == "latent_factors")
declared_models = set(menu.get_column("config_name"))
if declared_models != set(claimed):
    raise RuntimeError(
        f"the training menus declare {sorted(declared_models)} but the notebooks publish "
        f"{sorted(claimed)}; unclaimed {sorted(declared_models - set(claimed))}, "
        f"unmenued {sorted(set(claimed) - declared_models)}"
    )
pl.DataFrame(
    {"config_name": sorted(claimed), "published_by": [claimed[name] for name in sorted(claimed)]}
)

# %% [markdown]
# <a id="2-what-the-five-populations-hold"></a>
#
# ## 2. 五组预测集包含什么
#
# `PredictionCatalog` 是整个案例共用的注册表读取接口，因此本表展示的正是 [`13_model_analysis`](13_model_analysis.ipynb) 读取的那些记录，无须另行推导。
#
# 模型族成员之间的差异体现在 `checkpoints` 这一列。PCA 和 IPCA 通过求解得到结果，每一折得到一个解，因此各自只发布一个检查点。两个自编码器按预先声明的训练轮次安排进行训练。随机折现因子模型既发布预定轮次的检查点，也发布其程序库根据验证集记录的模型状态。因此，它的检查点数与其他模型不同，[`11d`](11d_stochastic_discount_factor.ipynb) 也据此区分这两类检查点。

# %% [markdown]
# **目录保留了历代记录，因此这个视图必须指明展示的是哪一代。** 每组预测集一经发布便不可更改：用修正后的估计量重新拟合相同配置时，会发布一个新快照来取代旧快照，两者都仍可读取。`PredictionCatalog.table()` 不按版本状态筛选，会同时返回已停用的成员和当前成员。因此，直接从目录汇总整个模型族，会对每个重新拟合过的配置重复计数。由于被取代的预测集也是完整的，`all_complete` 检查仍会通过。
#
# 这五个名称各自解析到当前有效的快照，即版本链中唯一未被后续版本取代的成员。如果版本链出现分叉，解析就会报错，不会猜测该用哪一个。本笔记本报告的就是这些当前成员。按名称而非哈希值查找，就能在重新拟合后自动读到新结果，无须修改笔记本。
#
# **按成员名单筛选目录，并不等于核实这些成员都已入目录。** 每组预测集在其成员拟合完成之前就已创建，因此运行中断会导致某个成员在目录中缺失，而不会留下标记为不完整的记录。下方的 `all_complete` 只对已入目录的行进行计算，因而仍会通过。下方求差集时看的是反方向：目录中没有列出任何未在这些组中声明的成员。

# %% tags=["results"]
catalog = (
    PredictionCatalog(study)
    .table(include_preview=EXECUTION_TIER == "preview")
    .filter((pl.col("family") == "latent_factors") & (pl.col("split") == "validation"))
)
if catalog.is_empty():
    raise RuntimeError(
        "no latent-factor validation rows are registered; run the five sibling notebooks first"
    )

# 这五个名称均根据本研究正在读取的注册表解析。预览运行和全新克隆都没有发布任何一组预测集，`activate()` 创建的预览注册表是空的。这与已声明的名称无法解析是两种不同的状态，后者意味着版本链已断。
# `declared_population_members` 会区分这两种情况：遇到前者时先报告该状态，随后仅依据目录生成视图；遇到后者时，只要模型族已有登记记录，就会报错。
declared, population_notes = declared_population_members(
    study,
    # 这里使用本研究读取的注册表，而不是打开研究时所用的案例目录。预览模式下，两者不同：`study.root` 仍指向正式目录，该目录确实发布了成组的预测集。因此，先前查询该目录时，程序进入了处理版本链断裂的分支。随后，解析器在预览注册表中找不到任何已声明的名称，因而报错，尽管下方注释说明这种状态是允许的。实测于 2026-09-06，冒烟测试任务 59。
    study.storage_root(EXECUTION_TIER),
    {model: f"{CASE_STUDY_ID}-{model}-validation-v1" for model in sorted(declared_models)},
    produced={model: catalog.height for model in declared_models},
)
for note in population_notes:
    print(note)

if declared:
    current_members: set[str] = set().union(*declared.values())
    absent = sorted(current_members - set(catalog["prediction_hash"].to_list()))
    if absent:
        raise RuntimeError(
            f"{len(absent)} member(s) of the populations in force are not in the catalog: "
            f"{', '.join(absent[:5])}. A population is published before its members finish "
            "fitting, so an interrupted run leaves the summary below short without saying so."
        )
    retired = (
        catalog.height - catalog.filter(pl.col("prediction_hash").is_in(current_members)).height
    )
    catalog = catalog.filter(pl.col("prediction_hash").is_in(current_members))
    # 显示文字：当前有效的五组预测集共含 `{catalog.height}` 个预测集；已排除目录中 `{retired}` 条被取代的记录
    print(
        f"{catalog.height} prediction sets in the five populations in force; "
        f"{retired} superseded rows in the catalog are excluded"
    )
    if catalog.is_empty():
        raise RuntimeError(
            "the current latent-factor populations name no prediction set in the catalog"
        )
else:
    # 显示文字：已登记 `{catalog.height}` 个潜在因子模型预测集，均未在组内声明
    print(f"{catalog.height} registered latent-factor prediction sets, none of them declared")

coverage = (
    catalog.group_by("config_name")
    .agg(
        labels=pl.col("label").n_unique(),
        checkpoints=pl.col("checkpoint_value").n_unique(),
        prediction_sets=pl.len(),
        all_complete=pl.col("complete").all(),
        scored_dates=pl.col("ic_n_days").max(),
    )
    .sort("config_name")
)
if not coverage.get_column("all_complete").all():
    raise RuntimeError("a partial latent-factor prediction set cannot pass to backtesting")
coverage

# %% [markdown]
# <a id="3-the-family-side-by-side"></a>
#
# ## 3. 模型族成员的并列比较
#
# 每个模型与标签的组合对应一个数据点：在该模型发布的所有检查点中，取它在该标签上达到的最高验证集 IC。**这确实做了一次选择，但目的仅仅是绘图。** 有十个检查点的模型有十次机会取得高值，只有一个检查点的模型则只有一次机会。因此，图中各模型的条件并不对等，同一列内各数值在纵向上相差多少，比不同列之间的排序更值得关注。
#
# 看这张图是为了观察整体形态：让因子暴露取决于期权曲面，究竟是否改变了这组模型的表现？是否有模型在某个预测目标上的 IC 高于零？这两个问题都可以通过看图回答，单凭排名则都无法回答。
#
# **这里的 `peak_ic` 是 `ic_mean` 的最大值；对这个模型族而言，后者是按折而非按日计算的均值。** 注册表的指标层说明了这一计算口径，也指明了用于统计推断的指标：按折计算的 `ic_t` 是诊断指标，用于推断的是 `ic_t_hac`，它与相应的置信区间都基于每日 IC 序列计算。这两种读法确实可能得出不同结论。`cme_futures/12_model_analysis` 记录了同一模型族中的一个实例：按 `ic_mean` 排名选出了一个 SDF 检查点，但汇总各日 IC 后得到的 HAC 置信区间横跨零。
#
# `PredictionCatalog` 不提供 `ic_mean_daily` 或 `ic_t_hac`，因此除非扩展接口，否则这张图无法改用这两项指标。应把它读作按统一口径对模型族的比较，而不是选择结果：下游没有任何环节据此做选择，`14_backtest` 使用的是验证集回测的夏普比率。

# %% tags=["results"]
peaks = (
    catalog.group_by("config_name", "label")
    .agg(
        peak_ic=pl.col("ic_mean").max(),
        checkpoints=pl.col("checkpoint_value").n_unique(),
    )
    .sort("config_name", "label")
)
peaks

# %%
model_order = ["pca", "ipca", "cae", "sdf", "sae"]
present_models = [name for name in model_order if name in set(peaks.get_column("config_name"))]
present_models += sorted(set(peaks.get_column("config_name")) - set(present_models))
labels_present = sorted(set(peaks.get_column("label")))

fig = go.Figure()
for index, label in enumerate(labels_present):
    rows = peaks.filter(pl.col("label") == label)
    ordered = pl.DataFrame({"config_name": present_models}).join(rows, on="config_name", how="left")
    fig.add_trace(
        go.Bar(
            x=ordered.get_column("config_name").to_list(),
            y=ordered.get_column("peak_ic").to_list(),
            name=label,
            marker_color=[COLORS["blue"], COLORS["slate"], COLORS["recede"]][index % 3],
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：达到的最高验证集 IC
fig.update_yaxes(title_text="Highest validation IC reached")
# 显示文字：模型（按各笔记本的介绍顺序排列）
fig.update_xaxes(title_text="Model, in the order the notebooks introduce them")
# 显示文字：以期权曲面为条件确定因子暴露
fig.update_layout(
    barmode="group",
    title="Conditioning the exposures on the option surface",
    height=460,
    width=900,
    margin=dict(t=90),
)
# 每根柱位于零线哪一侧由当前数据框决定，因此替代文本根据数据统计数量，以免把下次运行未必能重现的图形描述为定论。
above = (
    peaks.filter(pl.col("peak_ic") > 0).group_by("config_name").agg(n=pl.len()).sort("config_name")
)
counted = "; ".join(
    f"{row['config_name']} above zero on {row['n']}" for row in above.iter_rows(named=True)
)
# 显示文字：分组柱状图展示各模型达到的最高验证集信息系数。每组柱对应一个模型，按各笔记本介绍模型的顺序排列；组内每根柱对应一个标签，虚线表示零线。根据数据框统计，在 `{len(labels_present)}` 个标签中：`{counted or 'no model is above zero on any label'}`。
show_plotly_with_alt(
    fig,
    "Grouped bar chart of the highest validation information coefficient each model reached, one "
    "group of bars per model in the order the notebooks introduce them and one bar per label "
    f"within each group, with a dashed zero line. Counted from the frame, of the {len(labels_present)} "
    f"labels: {counted or 'no model is above zero on any label'}.",
)

# %% [markdown]
# <a id="4-what-to-notice"></a>
#
# ## 4. 读图时应关注什么
#
# **三个以描述面板为目标的模型构成一个递进序列，应当放在一起看。** PCA 完全不使用期权曲面，IPCA 将期权曲面线性映射为因子暴露，条件自编码器则通过神经网络完成映射。在这个横截面上，引入条件信息有多大作用，可以从第一根柱与后两根柱各自的高度差看出；在此基础上引入非线性又有多大作用，则体现在第二根柱与第三根柱的高度差上。这两类差距都没有预设，都可以直接从图中读出。
#
# **其余两个模型各自沿不同方向跳出了这一序列。** 随机折现因子模型把问题从*这些资产如何联动*改为*什么为这些资产定价*，因此它对应的柱并不代表沿同一维度再进一步。监督自编码器保留了条件自编码器的架构，并在损失函数中加入未来收益率，因此这两个模型是整个模型族中唯一一对仅相差一个损失项的模型。
#
# **这里的高柱不代表交易信号，柱的数量也不代表排名。** IC 在两折验证中衡量预测值能否正确排列横截面上的股票，而多日收益率的计算区间相互重叠，使相邻日期的观测值存在依赖关系。同组的每个笔记本都在报告自身结果的同时给出 HAC 统计量，并作出相同说明：它用于诊断，不构成统计检验。哪些模型能够进入策略，由 [`14_backtest`](14_backtest.ipynb) 根据计入成本和换手影响后的验证集回测夏普比率决定。
#
# **已知局限。** 同组笔记本中的所有注意事项在这里同样适用，不再逐一展开：只有两折，其中一折使用 2020 年的数据验证；因子个数预先指定，未通过搜索确定；IC 未针对序列依赖性作调整。这个视图本身还有两项局限。如上所述，在各检查点中取峰值，有利于发布更多检查点的模型。此外，五个模型分别由五个笔记本拟合，无法保证使用的代码版本相同。每组预测集都带有各自的训练标识，因此可以核查这一点，无须凭空假定。
#
# **下一步**：[`12_causal_dml`](12_causal_dml.ipynb) 从预测转向另一个问题：单个特征发生变化会怎样影响收益率，而非各项特征合起来能预测什么。[`13_model_analysis`](13_model_analysis.ipynb) 将这个模型族与各监督学习模型族并列比较。
