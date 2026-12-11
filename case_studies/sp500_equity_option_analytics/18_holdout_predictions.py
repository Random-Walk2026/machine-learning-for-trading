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
# <a id="sp-500-equityoptions-holdout-predictions"></a>
#
# # 标普 500 股票与期权：留出期预测
#
# 第 14 至 17 本笔记本中的每个指标都来自验证期。这一本将四个阶段最终选出的唯一配置，在 2021 年以前所有可用历史上重新拟合，预测 2021 年留出期。这里只发布预测。用它们运行策略能赚多少，见 [`19_holdout_backtest`](19_holdout_backtest.ipynb)；整个案例的结论见 [`20_strategy_analysis`](20_strategy_analysis.ipynb)。
#
# **学习目标**
#
# 1. 根据已声明的设置推导留出重训区间，明确每个边界的来源。
# 2. 理解为何训练起点受特征实际覆盖的历史限制，不能简单使用日历上允许的最早日期。
# 3. 将留出预测集解读为对一个配置的测量，避免把它用作多个配置之间的比较。
#
# **对应书中章节：** 第 20 章，第 20.2 节。
#
# **先修要求：** [`17_costs`](17_costs.ipynb)，它对本笔记本要重新拟合的配置进行成本压力测试。信号在周五收盘后形成，在下一次可交易的开盘时执行。使用当前成份股名单仍会引入幸存者偏差。

# %% [markdown]
# <a id="the-holdout-is-used-deliberately-not-once"></a>
#
# ### 有意、可追溯地使用留出期，并允许纠错重跑
#
# 本案例的早期版本用生命周期锁管理留出期，只能最终确认一次；即便最初推导有误，此后也只能反复读取那个错误结果。对一本书而言，这种取舍并不合理：若所评估的配置已不再是研究流程选出的配置，所得结果就无法作为当前问题的样本外证据。一味阻止重跑，只会保存陈旧的答案。
#
# 因此，这个笔记本与其他阶段一样可以重跑。替代锁的做法是消除手动挑选：按 `17_costs` 所用的同一规则从登记库读取配置，再由 `config/setup.yaml`、验证折集合和特征产物推导重训区间的各项边界。有意义的纪律是，在选择时绝不参考留出窗口。第 14 至 17 本仅依据验证期排序，正是在选择发生的环节贯彻这条要求。
#
# 有一点始终不变：如果每次看完留出结果就修改选择并再次查看，那么这个窗口实际上已经变成验证集。上游选择可从登记库复现，为读者提供保障；只要此处的结果改变，读者就能追踪是哪个选择发生了变化，而非任由个人偏好决定。

# %%
# 中文说明
# 标普 500 股票与期权：重拟合所选配置并预测留出期。
"""S&P 500 Equity+Options: refit the selected configuration and predict the holdout."""

import hashlib
import sqlite3
from pathlib import Path

import polars as pl

from case_studies.research import open_selection_field, open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import (
    reconstruct_locked_model_request,
    validate_locked_model_run,
)
from case_studies.utils.backtest_loaders import get_backtest_config
from case_studies.utils.backtest_presets import strategy_view
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import resolve_best_backtest_runs
from case_studies.utils.registry.specs import training_hash_from_spec
from case_studies.utils.strategy_analysis import (
    holdout_generations_to_retire,
    refuse_a_second_look,
    resolve_solvent_carrier,
)

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_equity_option_analytics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
# 当留出窗口已有另一配置的重拟合结果时，这里列出本次运行同意停用的预测集。默认清单为空，因此默认拒绝替换。刻意按代次点名，而不设一个布尔开关，因为开关一旦长期停在允许状态，保护机制就会形同虚设。明确写出预测集，就要求有人先查明某个具体窗口的记录；若所指的预测集与登记不符，运行会失败。清单非空时，第 2.1 节打印被停用的项目。
RETIRE_HOLDOUT_GENERATIONS: list[str] = []

# %% [markdown]
# <a id="what-is-asked-for-and-what-it-resolves-to"></a>
#
# ### 请求了哪些参数，实际解析出什么
#
# 以上参数是请求，实际运行使用的解析值另行命名，避免覆盖产生这些值的原始请求。显式传入的参数优先，否则采用本案例的声明。
#
# 这里要写入登记库，因此需要打开研究。`open_study` 激活相应层级，使拟合能够在其中发布训练运行和预测集；前四本笔记本使用的只读 `Study.at` 没有这个能力。
#
# **在此次调用前不先解析任何配置。** 激活决定本次运行读写哪个案例目录。若在它之前解析路径、获取登记句柄或读取配置，这些值会指向发布版案例，而其后的操作则指向工作区。以下所有值都从已打开的研究推导，并打印最终解析到的登记库。

# %%
study = open_study(
    CASE_STUDY_ID,
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="18_holdout_predictions",
)
CASE_DIR = study.root
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"
bt_config = get_backtest_config(CASE_STUDY_ID)
# 本阶段使用哪个标签取决于筛选结果，因此在下方解析。`labels.primary` 恰好是胜出者的标签只是巧合：候选集覆盖所有已声明标签，而筛选后的各环节，包括价格窗口、决策计划抽稀以及收益计算约定，都必须按获胜标签确定。
REQUESTED_LABEL = LABEL
# 显示文字：案例研究：`{CASE_STUDY_ID}`
print(f"Case study: {CASE_STUDY_ID}")
print(f"Registry: {REGISTRY_DB}")
# %% [markdown]
# <a id="1-read-the-selection-out-of-the-frozen-candidate-set"></a>
#
# ## 1. 从冻结候选集中读取选中配置
#
# 在此重拟合的配置并非参数，也不在这里另选。[`16_risk_management`](16_risk_management.ipynb) 是最后一个进行排序的阶段，会把实际参与排序的范围写成不可变候选集。本笔记本读取该集合中验证夏普比率最高的配置。
#
# 这里的区别会影响可追溯性。今天重新推导排序也许得到同样答案，但若上游将来改变，它仍会给出一个答案，可能悄悄改为拟合与案例报告不同的配置。冻结集不会随之变化。若它已不能描述当前流程，解析会明确失败；应重新运行第 16 本并检查前后差异。

# %%
CANDIDATE_SET_NAME = f"{CASE_STUDY_ID}:holdout-candidates"
# 若已有冻结集就读取，否则按相同方法实时构造。16_risk_management 通过打开研究来写出该集合，而标准重建要求生成目录是符号链接，因此在读者的干净克隆和测试夹具中均会拒绝。发布的运行日志中保存了集合，其他环境则没有。读取冻结集的证据更强，因为集合不可变，不会跟随上游变化。实时推导使用相同规则，却察觉不了上游是否发生变化。程序会打印采用的路径。
#
# 两条路径均经过 `open_selection_field`，这也是第 16 本用于冻结候选集的函数。以前分开维护的两份代码不一致：冻结路径覆盖所有已声明标签，回退路径却只覆盖一个。读者最终选中哪个配置，竟取决于登记库是否有 `candidate_sets` 表。
# 这里打印附带说明，因为返回值的第二项交代了筛掉哪些候选。在本登记库的 947 个生效成员中，筛掉 143 个，即全部 `deep_learning` 与 `pca` 拟合；它们覆盖的横截面小于各自特征面板所能提供的范围。若只取 `[0]`，筛选仍然执行，却会直接基于幸存者发布留出配置，读者无从得知谁从未真正参与选择。`14_backtest`、`19_holdout_backtest` 及 `20_strategy_analysis` 都会打印这份说明。
MEMBERS_IN_FORCE, _population_notes = prediction_members_in_force(study)
for _note in _population_notes:
    print(_note)
FIELD = open_selection_field(
    study,
    case_study=CASE_STUDY_ID,
    name=CANDIDATE_SET_NAME,
    prediction_hashes=MEMBERS_IN_FORCE,
    resolve_best_backtest_runs=resolve_best_backtest_runs,
)
CANDIDATES = FIELD.candidate_set
FIELD_HASHES = list(FIELD.members)
FIELD_NAME = f"frozen candidate set {CANDIDATES.hash}" if CANDIDATES is not None else "live ranking"
SELECTION_SOURCE = FIELD.source
# 候选集界定可供选择的回测，解析器决定实际选中哪一个。传给解析器的是该集合，并非整个登记库。`SelectionField.selected` 对应 `CandidateSet.best_validation_sharpe`，只按登记的夏普比率排序，以哈希打破平局，不在候选共同拥有的时间戳上重排，不限制标签或股票池，也不拒绝净值曾降至零的运行。本案例包含一个保形分配器，预热期空仓并将收益记为严格的零，所以两种排序观察的样本不同。它们在此登记库选中同一回测，但存储的夏普比率为 2.6087，而共同交易日上的数值为 2.6329。`20_strategy_analysis` 也按相同方式解析，因此三本笔记本描述同一配置。
CARRIER = resolve_solvent_carrier(CASE_STUDY_ID, admitted=frozenset(FIELD_HASHES))
SELECTED = study.results.open(CARRIER["val_backtest_hash"])
# 显示文字：`{FIELD_NAME}` 有 `{len(FIELD_HASHES)}` 个成员；解析器选中 `{SELECTED.hash}`，按登记夏普比率选中 `{FIELD.selected.hash}`
print(
    f"{FIELD_NAME}: {len(FIELD_HASHES)} members, resolver picks {SELECTED.hash}, "
    f"stored-Sharpe pick {FIELD.selected.hash}"
)

# 筛选后的各阶段采用胜出配置的标签，案例的主标签不决定这些阶段使用哪个标签。显式传入 LABEL 表示请求改用指定标签，该值必须与胜出标签一致，否则留出重拟合所依据的收益约定就与筛选结果指定的约定不符。
HOLDOUT_LABEL = CARRIER["label"]
if REQUESTED_LABEL and REQUESTED_LABEL != HOLDOUT_LABEL:
    raise RuntimeError(
        f"LABEL={REQUESTED_LABEL!r} was requested but the selection carried forward is "
        f"{SELECTED.hash} on {HOLDOUT_LABEL!r}. Running the holdout refit under another "
        "label's contract would report a different strategy from the one selected."
    )
# 显示文字：所选配置使用的标签：`{HOLDOUT_LABEL}`
print(f"Label carried by the selection: {HOLDOUT_LABEL}")
# 显示文字：筛选结果读取自 `{SELECTION_SOURCE}`
print(f"Selection read from the {SELECTION_SOURCE}")

_why = SELECTED.completeness()
if _why is not None:
    raise RuntimeError(
        f"the selected validation backtest {SELECTED.hash} is incomplete: {_why}. "
        f"It was chosen from the {SELECTION_SOURCE}."
    )
if SELECTED.execution_tier != "canonical":
    raise RuntimeError(f"the selected validation backtest {SELECTED.hash} is not canonical")

selected_record = SELECTED.registry_record()
selected_prediction = study.results.open(selected_record["prediction_hash"])
validation_training = study.results.open(selected_prediction.registry_record()["training_hash"])
VALIDATION_SPEC = validation_training.spec()
_prediction_record = selected_prediction.registry_record()
CHECKPOINT_KIND = _prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = _prediction_record["checkpoint_value"]

_strategy = strategy_view(SELECTED.spec())
# 显示文字：`{FIELD_NAME}` 共有 `{len(FIELD_HASHES)}` 个成员，选中 `{VALIDATION_SPEC['family']}`/`{VALIDATION_SPEC.get('config_name')}`；分配方法 `{(_strategy.get('allocation') or {}).get('method', 'equal_weight')}`，取前 `{(_strategy.get('signal') or {}).get('top_k')}` 个，
# 显示文字：风险控制层为 `{(_strategy.get('risk') or {}).get('name')}`
# 显示文字：无风险控制层
print(
    f"{FIELD_NAME} with {len(FIELD_HASHES)} members selects "
    f"{VALIDATION_SPEC['family']}/{VALIDATION_SPEC.get('config_name')} with "
    f"{(_strategy.get('allocation') or {}).get('method', 'equal_weight')} allocation, "
    f"top-{(_strategy.get('signal') or {}).get('top_k')}, "
    + (
        f"risk overlay {(_strategy.get('risk') or {}).get('name')}"
        if (_strategy.get("risk") or {}).get("name")
        else "no risk overlay"
    )
)

# %% [markdown]
# <a id="the-artifacts-the-selected-fit-pinned-must-be-the-artifacts-on-disk"></a>
#
# ### 所选拟合锁定的产物必须与磁盘文件一致
#
# 训练身份按内容哈希锁定输入产物。如果候选集在一个后来退役的特征产物上冻结，解析仍可能成功，数分钟后重拟合才失败，报错只会说规格不符，而不会指出文件已过时。在此检查每个产物只需计算一次哈希，还能点明变动的是哪一个输入角色。


# %%
def _sha256(path: Path) -> str:
    # 中文说明
    # 训练身份为某个输入文件记录的内容哈希。
    """The content hash a training identity records for one input file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


# 这里有意不区分产物角色。要把记录中的角色重新映射为文件路径，需要原先拟合所属模型家族的解析器，而本笔记本必须能承接任意胜出的家族。不依赖这种映射也可以检验一个较弱但够用的命题：拟合锁定的每个哈希都对应磁盘上当前某个产物的哈希。已退役的产物会在此失败，正是本检查要捕捉的情形。
_on_disk = {
    _sha256(_path): _path
    for _pattern in ("features/*.parquet", "labels/*.parquet", "config/setup.yaml")
    for _path in sorted(CASE_DIR.glob(_pattern))
    if _path.is_file()
}
# 登记库中的 `feature_artifacts` 有两种格式，当前均可能遇到，差异有两处。旧记录保存 `{"role": ..., "sha256": "sha256:<hex>"}` 的列表；较新记录是从角色到 `{"sha256": "<hex>", "size": ...}` 的映射，哈希没有前缀。本案例前一种有 15 条，后一种有 175 条，事先无法判断所选拟合使用哪种。把映射当作列表读取会抛出 `TypeError: string indices must be
# integers`，因为迭代映射得到的是键。更隐蔽的错误是读取时未补回前缀，这会导致下方比较把磁盘上字节完全一致的产物误报为退役。
_artifacts = VALIDATION_SPEC["computation"].get("feature_artifacts") or {}
if isinstance(_artifacts, dict):
    _entries = [{"role": _role, **_value} for _role, _value in _artifacts.items()]
else:
    _entries = list(_artifacts)
_pinned = {
    _entry["role"]: _entry["sha256"]
    if str(_entry["sha256"]).startswith("sha256:")
    else f"sha256:{_entry['sha256']}"
    for _entry in _entries
}
_moved = [
    f"{_role} (pinned {_sha[:19]}...)" for _role, _sha in _pinned.items() if _sha not in _on_disk
]
if _moved:
    raise RuntimeError(
        f"the selected fit {validation_training.hash} pins artifacts that are not among the "
        f"{len(_on_disk)} on disk, so a refit would not be the configuration that was "
        "selected. Re-run the stage that produces them, then 16_risk_management to re-freeze "
        "the candidate set:\n  " + "\n  ".join(_moved)
    )
# 显示文字：全部 `{len(_pinned)}` 个已锁定的输入产物均与磁盘文件相符
print(f"All {len(_pinned)} pinned input artifacts match the files on disk")

# %%
pl.DataFrame(
    {
        "field": [
            "candidate set",
            "candidate count",
            "selected validation backtest",
            "family",
            "configuration",
            "label",
            "validation training",
            "validation prediction",
            "checkpoint",
        ],
        "value": [
            FIELD_NAME,
            str(len(FIELD_HASHES)),
            SELECTED.hash,
            str(VALIDATION_SPEC["family"]),
            str(VALIDATION_SPEC.get("config_name") or ""),
            str(VALIDATION_SPEC["label"]),
            validation_training.hash,
            selected_prediction.hash,
            f"{CHECKPOINT_KIND}={CHECKPOINT_VALUE}",
        ],
    }
)

# %% [markdown]
# <a id="2-where-the-retraining-interval-comes-from"></a>
#
# ## 2. 重训区间来自哪里
#
# 以下边界均有既定来源。`build_holdout_training_spec` 接收验证阶段的训练规格，返回在另一个区间上执行相同计算的规格。该区间的四个边界分别按以下方式确定。
#
# - **留出窗口**的起止日期来自 `config/setup.yaml` 中的 `evaluation.holdout_start` 和 `evaluation.holdout_end`。读取窗口与切分回测使用同一个 `canonical_window`，因此推导出的边界与实际切片一致。
# - **训练结束日**在留出窗口开始前一个标签缓冲期的位置。这个缓冲期沿面板自身的日期序列按*观测数*计量。若把 `10D` 按自然日计数，就只隔开约七个交易日，达不到十个交易日，最后一个训练标签的结果就要到留出期内才会确定。这段越界时间很短，程序不会报错，结果看起来也容易让人忽略这个问题。
# - **训练起点**取各验证折中最早的训练起点，对应该配置原本可以利用的最长历史，同时受特征实际覆盖范围的下限约束。这个下限值得仔细看，下一单元格会将其打印出来。
#
# 拟合验证配置所用的折集合按从新到旧排列，因此*第一项*的训练起点最晚。若直接取第一项，留出重训用到的历史就会最短。

# %%
OBSERVATIONS = (
    pl.read_parquet(study.root / "labels" / f"{VALIDATION_SPEC['label']}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
HOLDOUT_SPEC = build_holdout_training_spec(
    study, VALIDATION_SPEC, timeline=OBSERVATIONS, case_study=CASE_STUDY_ID
)
HOLDOUT_TRAINING_HASH = training_hash_from_spec(HOLDOUT_SPEC)

# 窗口只应在既定选择下评估一次。`refuse_a_second_look` 将该窗口已有的登记情况分成三类，只要任何一类有记录就拒绝。若选中配置不变，重跑具有幂等性：推导是确定性的，并且结果包含在训练身份内，因此会解析到同一身份，三个类别中都不会出现需拒绝的记录。
#
# 值得保留检查，是因为留出期已被使用后，登记库仍会加入更多回测。新增记录未必改变第 1 名；只要第 1 名不变，重跑就具有幂等性。若不检查，一旦排名改变，就没有保护措施阻止对同一窗口做第二次评估。
RETIRED_GENERATIONS = refuse_a_second_look(
    holdout_generations_to_retire(
        CASE_DIR,
        this_generation=(HOLDOUT_TRAINING_HASH, (CHECKPOINT_KIND, CHECKPOINT_VALUE)),
    ),
    # 与第 227 行的汇总一样使用 `.get`：缺少该键的规格也应进入保护检查，再依据登记状态拒绝，而不应在检查运行前就崩溃。
    this_configuration=str(VALIDATION_SPEC.get("config_name")),
    this_training_hash=HOLDOUT_TRAINING_HASH,
    checkpoint=(CHECKPOINT_KIND, CHECKPOINT_VALUE),
    retiring=RETIRE_HOLDOUT_GENERATIONS,
)
if RETIRED_GENERATIONS:
    # 在笔记本中明确打印，不只留在启动命令里：登记库会显示窗口已被评估两次，笔记本也应传达同一事实，否则读者只会看到其中一次。
    # 显示文字：本次运行停用了启动时明确点名的一项旧留出评估：
    # 显示文字：该窗口现已测量多次，两次记录均保留在登记库中。
    print(
        "This run retired an earlier evaluation of the holdout window, named at launch:\n"
        + "\n".join(
            f"  {row['prediction_hash']}  {row['config_name']}  training {row['training_hash']}"
            for row in RETIRED_GENERATIONS
        )
        + "\nThe window has now been measured more than once, and the registry carries both."
    )

holdout_cv = HOLDOUT_SPEC["computation"]["cv"]
holdout_fold = holdout_cv["folds"][0]
cv_request = holdout_cv["request"]

validation_folds = VALIDATION_SPEC["computation"]["cv"]["folds"]
pl.DataFrame(
    {
        "boundary": ["train_start", "train_end", "holdout_start", "holdout_end"],
        "value": [
            holdout_fold["train_start"][:10],
            holdout_fold["train_end"][:10],
            holdout_fold["val_start"][:10],
            holdout_fold["val_end"][:10],
        ],
        "derived from": [
            "earliest validation fold start, bounded by the feature artifact",
            f"{cv_request['label_buffer']} "
            f"({cv_request['label_buffer_steps']} observations) before the window opens",
            "evaluation.holdout_start in config/setup.yaml",
            "evaluation.holdout_end in config/setup.yaml",
        ],
    }
)

# %% [markdown]
# <a id="why-the-training-start-is-not-simply-the-earliest-date-available"></a>
#
# ### 为什么训练起点不能直接取日历上的最早日期
#
# “全部可用历史”取决于特征实际覆盖范围。本配置读取的模型衍生特征按折、按滚动窗口生成。在留出拟合所关联的那一折之前，特征列虽已存在，数值却全为空。若在这些日期拟合，估计器就会使用缺失行，而所有验证折中的对应数据都已填全，因此这不再是当初参与排序的配置。
#
# 模型家族报告其特征从何时起可用；区间推导取两个起点中较晚者。若实际触发下限，会将之写入规格。它改变了训练区间，读者必须能看到哪条边界起了作用。

# %%
earliest_validation_start = min(str(fold["train_start"])[:10] for fold in validation_folds)
# 先转换类型再比较。标签 Parquet 把交易日存为 `date`，推导出的边界是 ISO 字符串，两者直接用 `<` 比较会报错，不会自动转换。
observation_dates = pl.Series("timestamp", OBSERVATIONS).cast(pl.Date)
if "train_start_floor" in cv_request:
    _unclamped = pl.Series([earliest_validation_start]).str.to_date().item()
    _clamped = pl.Series([holdout_fold["train_start"][:10]]).str.to_date().item()
    _lost = int(((observation_dates >= _unclamped) & (observation_dates < _clamped)).sum())
    # 显示文字：日历允许从 `{earliest_validation_start}` 开始；特征产物始于 `{cv_request['train_start_floor'][:10]}`，因此拟合从该日开始，排除了缺少特征覆盖的 `{_lost}` 个观测
    print(
        f"Calendar would allow {earliest_validation_start}; the feature artifact starts "
        f"{cv_request['train_start_floor'][:10]}, so the fit begins there and "
        f"{_lost} observation(s) the features do not cover are excluded"
    )
else:
    # 显示文字：没有特征起点下限：拟合从所有验证折中最早的起点 `{earliest_validation_start}` 开始
    print(
        f"No feature floor applies: the fit begins at {earliest_validation_start}, the earliest "
        "start across the validation folds"
    )
# 显示文字：留出训练身份 `{HOLDOUT_TRAINING_HASH}` 与验证拟合 `{validation_training.hash}` 不同，因为两者的训练区间不同
print(
    f"Holdout training identity {HOLDOUT_TRAINING_HASH}, distinct from the validation fit "
    f"{validation_training.hash} because the interval differs"
)

# %% [markdown]
# <a id="3-refit-and-predict"></a>
#
# ## 3. 重新拟合并预测
#
# 重拟合只发布选中的检查点。若某个模型按训练计划写出十个检查点，全部发布就会留下十组留出预测，供后续笔记本挑选。设立留出窗口，正是为了防止根据留出表现挑选检查点。
#
# 若重跑推导出相同的规格，程序就会解析到已登记的结果，无须再次拟合。这是一种缓存机制。上游选择改变，训练身份也随之改变，此时就会重新拟合。无论重新拟合还是复用结果，都要核验拟合状态，因为复用的预测取自先前进程保存在磁盘上的状态，登记记录本身也是待核验的对象，不能充当凭证。
#
# <a id="what-a-second-holdout-lineage-would-mean-and-why-nothing-here-prevents-one"></a>
#
# ### 出现第二条留出训练沿革意味着什么，为什么这里允许它出现
#
# 在查看留出窗口之前完成选择，然后用该窗口对选中的配置评估一次，得到的是样本外结果。如果看过首次结果并据此修改选择，再用同一窗口评估新选中的配置，这次评估就失去了样本外资格。此时留出窗口实际上已经用作验证集，无论本笔记本在后续操作中多么谨慎，都无法使这次评估重新成为独立的样本外检验。
#
# 早期设计在这里获取并消耗一次性授权锁，阻止第二次读取。但这样也会把一次*错误*的留出评估永久固定下来。发现拟合使用了已被替代的训练身份后，本应重新训练才能纠正，授权锁却禁止重训，导致案例继续发布明知已过时的结果。
#
# 因此，本笔记本允许重跑，并在真正进行选择的环节落实约束。上游的 [`16_risk_management`](16_risk_management.ipynb) 冻结选择结果，本笔记本直接从冻结集中读取。下方的计数会显示是否出现第二条训练沿革。如果读者看到同一标签有多个留出训练身份，就说明这个窗口被查看过多次，应相应降低对样本外结论的信任。笔记本展示证据，由读者作出判断。
#
# 这也是登记库保留已被替代的训练沿革的原因。删除记录只能消除警示，无法改变窗口已经被查看过的事实，还会抹去它曾被查看的唯一记录。若一个标签有三次留出拟合，登记库如实保留三次记录，比让页面看起来整洁更重要。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    _lineages = db.execute(
        "SELECT DISTINCT p.training_hash FROM prediction_sets p "
        "JOIN training_runs t USING(training_hash) "
        "WHERE p.split = 'holdout' AND t.label = ?",
        (VALIDATION_SPEC["label"],),
    ).fetchall()
HOLDOUT_LINEAGES = {row[0] for row in _lineages} | {HOLDOUT_TRAINING_HASH}
if len(HOLDOUT_LINEAGES) == 1:
    # 显示文字：`{VALIDATION_SPEC['label']}` 只有一个留出训练身份，即当前身份
    print(f"One holdout training identity for {VALIDATION_SPEC['label']}: this one")
else:
    # 显示文字：`{VALIDATION_SPEC['label']}` 共有 `{len(HOLDOUT_LINEAGES)}` 个留出训练身份：`{', '.join(sorted(HOLDOUT_LINEAGES))}`。2021 年窗口已针对多个选择拟合过，因此下文每项结果都是对已见窗口的第二次或更晚的读取，均不能视为纯粹的样本外数字。应如实报告，不要为了消除提示而删除其他沿革；它们是窗口曾被多次查看的唯一记录。
    print(
        f"{len(HOLDOUT_LINEAGES)} holdout training identities exist for "
        f"{VALIDATION_SPEC['label']}: {', '.join(sorted(HOLDOUT_LINEAGES))}. The 2021 window has "
        "been fitted against more than one selection. Every result below is therefore a "
        "second-or-later read of a window that has already been seen, and none of them is a "
        "clean out-of-sample number. Report it as what it is, and do not delete the other "
        "lineages to make this message go away - they are the only record that the window was "
        "read more than once."
    )

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    existing = db.execute(
        "SELECT prediction_hash FROM prediction_sets WHERE training_hash = ? AND split = 'holdout'",
        (HOLDOUT_TRAINING_HASH,),
    ).fetchall()
if len(existing) > 1:
    raise RuntimeError(
        f"{HOLDOUT_TRAINING_HASH} carries {len(existing)} holdout prediction sets; a holdout fit "
        "publishes exactly the selected checkpoint, so this registry has rows from an older rule"
    )

# 两条路径都要重建，不能只在确实需要重拟合时重建。复用预测取自旧进程的持久化状态，若仅因存在登记行便予以接受，就跳过了最重要的检查：磁盘权重是否确实由当前规格产生。运行器遇到完整身份会复用，无须重新拟合，因此这里只付出解析成本。
request = reconstruct_locked_model_request(
    study,
    HOLDOUT_SPEC,
    checkpoint_kind=CHECKPOINT_KIND,
    checkpoint_value=CHECKPOINT_VALUE,
)
model_run = request.run()
if model_run.training.hash != HOLDOUT_TRAINING_HASH:
    raise RuntimeError(
        f"the refit produced training {model_run.training.hash}, not the derived identity "
        f"{HOLDOUT_TRAINING_HASH}"
    )
if len(model_run.predictions) != 1:
    raise RuntimeError(
        f"the refit published {len(model_run.predictions)} prediction sets; the holdout fit "
        "must publish exactly the selected checkpoint"
    )
HOLDOUT_PREDICTION = model_run.predictions[0]
FITTED_NOW = not existing
FITTED_STATE_DIGEST = validate_locked_model_run(request, model_run)
if not FITTED_STATE_DIGEST:
    raise RuntimeError("the holdout model produced no fitted-state digest")
if existing and existing[0][0] != HOLDOUT_PREDICTION.hash:
    raise RuntimeError(
        f"holdout prediction {existing[0][0]} was already registered for training "
        f"{HOLDOUT_TRAINING_HASH}, but this run resolved {HOLDOUT_PREDICTION.hash}"
    )
# 显示文字：留出预测 `{HOLDOUT_PREDICTION.hash}`
# 显示文字：已完成拟合并登记
# 显示文字：；拟合状态 `{FITTED_STATE_DIGEST[:12]}`
print(
    f"Holdout prediction {HOLDOUT_PREDICTION.hash} "
    + ("fitted and registered" if FITTED_NOW else "reused")
    + f"; fitted state {FITTED_STATE_DIGEST[:12]}"
)

holdout_record = HOLDOUT_PREDICTION.registry_record()
if holdout_record["training_hash"] != HOLDOUT_TRAINING_HASH:
    raise RuntimeError("the holdout prediction does not belong to the derived training identity")
if holdout_record["split"] != "holdout":
    raise RuntimeError(f"the refit published a {holdout_record['split']!r} prediction set")
if (holdout_record["checkpoint_kind"], holdout_record["checkpoint_value"]) != (
    CHECKPOINT_KIND,
    CHECKPOINT_VALUE,
):
    raise RuntimeError(
        "the holdout prediction is at a different checkpoint from the one selection was made on"
    )
if not HOLDOUT_PREDICTION.complete:
    raise RuntimeError("the holdout prediction set is registered but incomplete")

# %% [markdown]
# <a id="4-what-was-produced"></a>
#
# ## 4. 生成了什么
#
# 开始回测之前，先查看两件事：预测是否确实覆盖它声称覆盖的窗口，以及估计器的排序能力在样本外是否依然存在。后者不能代替策略结果，因为它没有衡量投资组合赚了多少；配置即使保持了信息系数，考虑集中度、换手和成本后仍可能亏损。`19_holdout_backtest` 才测量这项表现。

# %%
predictions = HOLDOUT_PREDICTION.load()
# 显示文字：共 `{predictions.height:,}` 行，`{predictions['symbol'].n_unique()}` 个证券代码，`{predictions['timestamp'].n_unique()}` 个交易日，从 `{predictions['timestamp'].min()}` 至 `{predictions['timestamp'].max()}`
print(
    f"{predictions.height:,} rows, {predictions['symbol'].n_unique()} symbols, "
    f"{predictions['timestamp'].n_unique()} sessions from "
    f"{predictions['timestamp'].min()} to {predictions['timestamp'].max()}"
)

with sqlite3.connect(REGISTRY_DB) as db:
    coverage = db.execute(
        "SELECT n_expected, n_actual, n_missing, n_extra, n_null, status "
        "FROM prediction_coverage WHERE prediction_hash = ?",
        (HOLDOUT_PREDICTION.hash,),
    ).fetchone()
if coverage is None:
    raise RuntimeError("the holdout prediction registered no coverage record")
n_expected, n_actual, n_missing, n_extra, n_null, coverage_status = coverage
if coverage_status != "complete" or n_missing or n_extra:
    raise RuntimeError(
        f"holdout coverage is {coverage_status!r}: {n_missing} missing, {n_extra} extra "
        f"against {n_expected:,} expected keys"
    )
# 显示文字：覆盖状态 `{coverage_status}`：预期 `{n_expected:,}` 个键，实际覆盖 `{n_actual:,}` 个，预测为空的有 `{n_null:,}` 个
print(
    f"Coverage {coverage_status}: {n_actual:,} of {n_expected:,} expected keys, "
    f"{n_null:,} null prediction(s)"
)

# %% [markdown]
# 信息系数（IC）是预测值与标签实际值之间的秩相关系数。比较同一配置在留出期和验证期的 IC，可以看出信号是否衰减，以及衰减了多少。不过，不能仅凭其中任何一个数值单独下结论。筛选配置时依据的是验证期回测的夏普比率，从未使用信息系数（`reference/CASE_STUDY_PIPELINE.md` 第 5 节）。因此，下表验证期一行列出的是胜出配置的 IC，筛选时用于排序的指标则是夏普比率。这个验证期 IC 仍然偏乐观，因为它对应的是搜索中验证期回测夏普比率最高的配置。

# %%
with sqlite3.connect(REGISTRY_DB) as db:
    ic_rows = db.execute(
        "SELECT prediction_hash, ic_mean, ic_t, n_folds FROM prediction_metrics "
        "WHERE prediction_hash IN (?, ?)",
        (HOLDOUT_PREDICTION.hash, selected_prediction.hash),
    ).fetchall()
ic_by_hash = {row[0]: row[1:] for row in ic_rows}
_holdout_ic = ic_by_hash.get(HOLDOUT_PREDICTION.hash)
_validation_ic = ic_by_hash.get(selected_prediction.hash)
if _holdout_ic is None:
    raise RuntimeError("the holdout prediction registered no information coefficient")

split_table = pl.DataFrame(
    {
        "split": ["validation (selected configuration)", "holdout (2021)"],
        "prediction": [selected_prediction.hash, HOLDOUT_PREDICTION.hash],
        "ic_mean": [
            None if _validation_ic is None else _validation_ic[0],
            _holdout_ic[0],
        ],
        "ic_t": [
            None if _validation_ic is None else _validation_ic[1],
            _holdout_ic[1],
        ],
        "folds": [
            None if _validation_ic is None else _validation_ic[2],
            _holdout_ic[2],
        ],
    }
)
split_table

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 在此重新拟合的配置由第 14 至 17 本笔记本仅基于验证期选出。本笔记本从登记库读取选择，不依赖另行指定。
# 2. 重训区间的各边界均有声明来源：窗口来自 `config/setup.yaml`，隔离期按标签自身缓冲期的观测数计量，训练起点来自验证折集合，并受实际可用特征历史限制。
# 3. 留出拟合与验证拟合按设计属于不同训练运行。时间区间不同，计算也不同，两者共享配置但训练身份不同。
# 4. 只发布已选中的检查点。若留出期有十个检查点可供挑选，它就成了验证集。
# 5. 信息系数无法代表策略结果。该信号是否值得交易，由下一本笔记本检验。
#
# **下一步：** [`19_holdout_backtest`](19_holdout_backtest.ipynb) 在这些预测上运行选中的策略规格，沿用原有分配器、集中度与风险控制层。
