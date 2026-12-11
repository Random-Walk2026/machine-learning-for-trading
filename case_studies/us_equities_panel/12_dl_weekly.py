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
# <a id="us-equities-panel-predicting-a-week-ahead-instead-of-five-days-ahead"></a>
#
# # 美国股票面板：预测下一周与预测未来五天有什么不同？
#
# 此前的三个序列模型笔记本 [`09_dl_nlinear`](09_dl_nlinear.ipynb)、[`10_dl_lstm`](10_dl_lstm.ipynb) 和 [`11_dl_tsmixer`](11_dl_tsmixer.ipynb)（最后一本仅提供方案，未实际运行）读取一个日频窗口并预测未来五个交易日的收益。这是一个**多步**问题：预测量横跨模型输入网格上的五个时间单位。本笔记本保留模型，改变时间网格，考察单凭这一改变是否有价值。
#
# **只在周五采样，能把同一个标签变成单步问题。** `fwd_ret_5d` 是未来五个*交易日*的收益，完整交易周恰好包含五个交易日，所以在仅含周五的网格上，每行的标签大致到下一行就实现。标签本身没变，变化的是它在模型自身网格上横跨的步数。由此产生两个相反作用。单步目标避免了多步预测中误差不断累积、结果越来越模糊的问题，理论上有利于预测。但每五日只取一日会舍弃五分之四的记录，序列模型在更小样本上的拟合能力较弱。哪种效应更大并不明显，这也是实验值得运行的原因。
#
# **比较同一任务的两种表述方式。** 两种方法都读取一只股票最近十二个周度特征向量组成的**回看**窗口，约三个月，并以相同行和相同期限评分。
#
# - **直接回归**把时间窗口当作定长输入，输出一个数值，即收益。`lstm_h64` 是一个两层循环网络，逐周读取窗口并向前传递隐藏状态；`nlinear` 用窗口最后一个值作归一化，然后应用单次线性映射。两个模型都不要求自己的输出是某项输入的未来值。
# - **单步预测**把标签本身作为时间序列，预测尚未观测到的下一个值。Darts 库的 `NBEATSModel` 就是为这种问题设计的：堆叠多个模块，每个模块拟合部分信号，再把剩余部分传给下一个。读入的序列把每个周五的 `fwd_ret_5d` 向后移动两个观测位置，因为标记为某周五的收益要到下一周才确定；要求模型输出两步组成的区块，就能让预测终点重新与要预测的那个周五对齐。
#
# 因此两者是在比较同一预测任务的不同表述，而周频使第二种表述适切。在日频网格上就没有这一性质：要求 N-BEATS 预测五天时，它会将自身输出反复反馈四次，累积误差。
#
# **值得带走的是如何重新表述问题。** 周频网格是否有益，取决于面板的历史长度以及信号衰减多快，这两个条件都随市场而变，本面板的具体数字无法直接推广。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说明单步和多步预测的判别标准，以及为什么这取决于采样网格，而非标签本身。
# - 列出从日频面板抽样成周频的两项代价，并说明增加历史长度可以缓解其中哪一项。
# - 区分对同一个预测问题采用直接回归与时间序列预测两种表述，并说明两者各自对输入和输出的关系作何假设。
# - 解释为什么向前滚动验证折必须从标签文件解析，在笔记本中手写窗口又可能引入什么问题。
# - 说明运行要被认定为已经完成从而跳过时，训练标识必须涵盖什么，并解释特征集合若不在标识内会出现什么问题。
#
# **书中对应内容**：第 13 章第 13.9 节。表 13.5 报告本笔记本
# 生成的结果。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`02_labels`](02_labels.ipynb) 已写入 `fwd_ret_5d`。
#
# **写入内容**：每种配置包含一次训练运行和一套验证预测，记录于
# `run_log/registry.db` 以及 `run_log/training/` 下。预测建立在周五网格上，故意**不**加入 [`16_backtest`](16_backtest.ipynb) 排名的正式回测池。该池中的日频模型在每个交易日评分；即使标签相同，若只在周五评分的序列与它们比赛，差异也可能来自决策日期不同，无法仅归因于模型。

# %%
# 中文说明
# 周频序列模型：对照直接回归与单步预测。
"""Weekly-frequency sequence models: direct regression against one-step forecasting."""

# %%
import gc
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import torch
from IPython.display import display

from case_studies.utils.cv_window import modeling_fold_boundaries
from case_studies.utils.deep_learning import run_dl_cv
from case_studies.utils.registry import (
    load_prediction_metrics,
    load_prediction_sets,
    load_training_runs,
)
from utils.artifact_specs import load_setup_config, resolve_label_buffer
from utils.modeling import (
    RANDOM_SEED,
    build_modeling_input_lineage,
    load_configs,
    reduce_to_top_entities,
    seed_everything,
)
from utils.paths import get_case_study_dir
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    ml4t_palette,
    show_with_alt,
)

# %% [markdown]
# <a id="the-values-a-run-can-be-given"></a>
#
# ## 运行可接收的参数
#
# 各参数的作用如下：
#
# - **`LOOKBACK`** 决定模型在预测前看到多少个周度观测。十二周约为三个月，足以包含一个季度的动量，又短到一只股票只需十二周历史就能贡献第一个训练窗口。
# - **`N_EPOCHS`** 指训练数据需要遍历的轮数。这里采用五十轮，比日频笔记本的安排短，因为周五网格只有日频五分之一的行数，每轮的梯度更新步数也只有五分之一。
# - **`MAX_FOLDS`** 从案例既有的向前滚动验证折中等间距选取指定数量，始终包括最早与最近一折。这里取四折，而非全部十六折：本笔记本要拟合四个序列模型，检验重新表述的效果需要覆盖整个样本跨度，不必沿途密集设置验证折。
# - **`MAX_TRAIN_SEQUENCES`** 限制一折贡献的回看窗口数。对于有三千只股票的面板，这个上限可以控制每折的内存使用；周频本来就产生较少窗口，所以这里的上限比日频笔记本更低。
# - **`BATCH_SIZE`** 是一次梯度更新所平均的窗口数量。它影响速度与单次梯度更新的噪声，不改变模型能够表达的关系。
# - **`MAX_SYMBOLS`** 限制股票池规模，优先选行数最多的股票。默认为零，即保留所有股票。
# - **`FORCE_RETRAIN`** 丢弃已有拟合状态，对登记库已标记完成的配置重新拟合。除非下面的标识发生了登记库无法察觉的变化，否则应保持关闭。

# %%
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_5d"
NOTEBOOK = "12_dl_weekly"

MAX_TRAIN_SEQUENCES = 200_000
# 标签往前看的交易日数量，正是周五网格构成单步预测的原因。直接从标签名称读取，无需另行手填，以免期限变化后这里仍使用旧值。
LABEL_HORIZON_SESSIONS = int(PRIMARY_LABEL.rsplit("_", 1)[1].rstrip("d"))

# %% tags=["parameters"]
BATCH_SIZE = 2048
LOOKBACK = 12
MAX_SYMBOLS = 0
FORCE_RETRAIN = False
PREDICTION_SPLIT = "validation"
N_EPOCHS = 50
MAX_FOLDS = 4

# %%
seed_everything(RANDOM_SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SAVE_ROOT = CASE_DIR / "run_log" / "training" / "deep_learning" / NOTEBOOK
PYTORCH_SAVE_DIR = SAVE_ROOT / "pytorch"
DARTS_SAVE_DIR = SAVE_ROOT / "darts"
if FORCE_RETRAIN and SAVE_ROOT.exists():
    shutil.rmtree(SAVE_ROOT)
PYTORCH_SAVE_DIR.mkdir(parents=True, exist_ok=True)
DARTS_SAVE_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="subsampling-the-panel-to-a-friday-grid"></a>
#
# ## 将面板抽样到周五网格
#
# 从日频特征和标签中仅选周五，于是 `fwd_ret_5d` 成为向前一步的目标：每行的收益窗口大致延伸至下一行的日期。
#
# **大部分窗口不重叠，但也有例外，原因在于标签的定义。** `02_labels` 按向前五个*交易日*来确定 `fwd_ret_5d`。完整交易周恰好有五个交易日，因此本周五的窗口到下周五收盘为止。若某周因市场假日只有四个交易日，第五个交易日便是下周五之后的周一，于是与下一个观测的窗口重叠一个交易日。下面的单元直接用标签文件中的交易日索引逐种计数，不采用写死的比例；该比例取决于交易所日历，也会随样本跨度而变。
#
# 重叠通常只有一个交易日，但并非始终如此。一周休市一次会把第五个交易日推到下周五之后的周一；如果这段时间休市两次，就可能推得更远。值得读取实际分布，因为重叠持续多长，决定了它引入多少依赖关系。
#
# 这里报告重叠而不消除它，是因为恰好避开重叠的方法是每五个交易日采样一次。这样采样日会在一周各天间漂移，形成交易者实际不会采用的节奏。周五网格接近交易者使用的自然周，为此付出的代价就是上面计量的重叠。
#
# 在单元所报告的那部分周里，窗口重叠会机械地产生自相关。这个比例低到不足以推翻单步问题的表述，又高到无法把全部窗口描述为互不重叠。
#
# 即便窗口完全不重叠，也不等于观测相互独立。收益的波动会集聚，横截面股票还共享市场因子；无重叠只能消除构造方法本身强加的相关性，消除不了数据已有的依赖。
#
# 下面的单元统计每种情况出现的频率。每个周五窗口在其后的第五个交易日结束，要比较它相对于下一个有记录的周五的位置。距离为零表示恰好对齐；正数表示重叠了相应数量的交易日；负数表示窗口先于下一个周五观测结束，例如紧随其后的周五休市，标签文件中没有当天记录。这里报告整个距离分布，因为重叠多长就会引入相应程度的依赖。交易日索引取自标签文件，所以描述的是本笔记本实际读取的数据。

# %% tags=["results"]
_sessions = (
    pl.scan_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
    .select("timestamp")
    .unique()
    .sort("timestamp")
    .collect()
    .get_column("timestamp")
    .to_list()
)
_position = {session: index for index, session in enumerate(_sessions)}
_fridays = [session for session in _sessions if session.weekday() == 4]
_gaps: dict[int, int] = {}
for _this_friday, _next_friday in zip(_fridays, _fridays[1:]):
    _close_index = _position[_this_friday] + LABEL_HORIZON_SESSIONS
    if _close_index >= len(_sessions):
        continue
    _gap = _close_index - _position[_next_friday]
    _gaps[_gap] = _gaps.get(_gap, 0) + 1
_pairs = sum(_gaps.values())
_exact = _gaps.get(0, 0)
_after = sum(count for gap, count in _gaps.items() if gap > 0)
_before = sum(count for gap, count in _gaps.items() if gap < 0)
# 显示文字：从 `{_sessions[0]}` 到 `{_sessions[-1]}`，共 `{len(_sessions):,}` 个交易日，`{_pairs:,}` 对相邻周五观测：
print(
    f"{_sessions[0]} to {_sessions[-1]}, {len(_sessions):,} sessions, {_pairs:,} consecutive "
    "Friday pairs:"
)
# 显示文字：`{_exact:,}`（`{_exact / _pairs:.1%}`）恰好在下一个周五结束
print(f"  {_exact:,} ({_exact / _pairs:.1%}) close exactly on the next Friday")
# 显示文字：`{_after:,}`（`{_after / _pairs:.1%}`）在该周五之后结束，与下一观测重叠
print(f"  {_after:,} ({_after / _pairs:.1%}) close after it, overlapping the next observation")
# 显示文字：`{_before:,}`（`{_before / _pairs:.1%}`）在该周五之前结束，紧接着的周五没有记录
print(f"  {_before:,} ({_before / _pairs:.1%}) close before it, the next Friday carrying no row")
# 显示文字：窗口终点相对于下一个周五的交易日距离及其出现频数：
print("  distance in sessions from the close to the next Friday, and how often:")
for _gap in sorted(_gaps):
    print(f"    {_gap:+d}: {_gaps[_gap]:,}")

# %% [markdown]
# 先从三个 parquet 文件中筛出周五记录，再进行连接，因为内存容纳不下这个面板的完整日频连接结果。
#
# **`model_based.parquet` 仅以 `(symbol, timestamp)` 为键。** 文件中的每项估计都由重新拟合的时间安排限定，与验证折无关。因此，无论哪一折读取，同一只股票在同一交易日都只有一个值，连接不会使行数倍增。代码用断言核实这两项性质。若键重复，每条周度观测都会扩展为多行，每个重复键对应一行，导致序列构建器连一个有效折也构造不出来。直到几个单元之后才会报出“No valid folds created”，距离引发错误的连接操作已经很远。
#
# **时间特征列在 `feature_names` 中列明。** `prepare_fold_sequence_stores` 根据这份清单构建 `use_cols`。如果某列在这里参与了连接，却没有列入清单，随后就会被丢弃，模型会在没有提示的情况下只用金融特征训练。
#
# **限制股票池规模时，选取行数最多的股票**，行数相同则按名称排序。序列模型需要历史数据。在某折中途上市的股票无法为该折贡献一个完整的回看窗口。案例中所有缩小运行规模的笔记本都采用这条规则，因此在相同的数量上限下，本笔记本选出的股票池与其他笔记本一致。

# %%
# 显示文字：正在加载周度特征……
print("Loading weekly features...")
weekly_filter = pl.col("timestamp").dt.weekday() == 5

feat = (
    pl.scan_parquet(CASE_DIR / "features" / "financial.parquet")
    .filter(weekly_filter)
    .collect(streaming=True)
)
# 显示文字：周度金融特征：`{feat.shape[0]:,}` 行，`{feat.shape[1]}` 列
print(f"  Weekly financial features: {feat.shape[0]:,} rows, {feat.shape[1]} cols")

mb = (
    pl.scan_parquet(CASE_DIR / "features" / "model_based.parquet")
    .filter(weekly_filter)
    .collect(streaming=True)
)
# 显示文字：周度模型特征：`{mb.shape[0]:,}` 行，`{mb.shape[1]}` 列
print(f"  Weekly model-based features: {mb.shape[0]:,} rows, {mb.shape[1]} cols")

assert mb.select("symbol", "timestamp").is_duplicated().sum() == 0, (
    "model_based.parquet repeats a symbol and timestamp; the sequence builder would see "
    "duplicate dates per symbol and create no folds"
)
assert "fold" not in mb.columns, (
    "model_based.parquet carries a fold column, which this stage has no key to read it by: "
    "a stock-session is expected to carry one value"
)

feat_cols = [c for c in feat.columns if c not in ("symbol", "timestamp")]
temporal_feature_names = [c for c in mb.columns if c not in ("symbol", "timestamp")]
temporal_by_fold = None
features = feat.join(mb, on=["symbol", "timestamp"], how="left")
feature_names = feat_cols + temporal_feature_names
# 显示文字：基础特征：`{features.shape[0]:,}` 行，`{len(feat_cols)}` 个金融特征 + `{len(temporal_feature_names)}` 个时间特征 = `{len(feature_names)}` 个特征
print(
    f"  Base features: {features.shape[0]:,} rows, {len(feat_cols)} financial "
    f"+ {len(temporal_feature_names)} temporal = {len(feature_names)} features"
)

labels = (
    pl.scan_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
    .filter(weekly_filter)
    .collect(streaming=True)
)
# 显示文字：周度标签：`{labels.shape[0]:,}` 行
print(f"  Weekly labels: {labels.shape[0]:,} rows")

dataset = features.join(labels, on=["symbol", "timestamp"], how="inner")
del feat, mb, features, labels
gc.collect()

if MAX_SYMBOLS > 0:
    dataset = reduce_to_top_entities(dataset, "symbol", MAX_SYMBOLS)
    # 显示文字：筛选后保留 `{MAX_SYMBOLS}` 只股票，共 `{dataset.shape[0]:,}` 行
    print(f"  Filtered to {MAX_SYMBOLS} symbols: {dataset.shape[0]:,} rows")

# 转换为 pandas（该流程要求 pandas 格式）
n_symbols = dataset["symbol"].n_unique()
# 显示文字：周度数据（周五）：`{dataset.shape[0]:,}` 行，`{n_symbols}` 只股票
print(f"  Weekly (Friday): {dataset.shape[0]:,} rows, {n_symbols} symbols")
dataset_pd = dataset.to_pandas()
dataset_pd["timestamp"] = pd.to_datetime(dataset_pd["timestamp"])
del dataset
gc.collect()

# %% [markdown]
# <a id="the-walk-forward-folds-this-run-is-scored-on"></a>
#
# ## 本次运行在哪些向前滚动验证折上评分
#
# 采用案例自身的验证折，通过 `modeling_fold_boundaries` 从标签文件解析。这与 [`04_model_based_features`](04_model_based_features.ipynb) 和 `load_modeling_dataset` 所用的调用相同，因此此处第 *k* 折与其他阶段的第 *k* 折一致。沿折序列等间距选取 `MAX_FOLDS` 折，并始终包括最早与最近的一折。本笔记本要在周频网格上拟合四个序列模型，若使用全部十六折，成本会达到此项比较所需的四倍。
#
# 验证折必须解析，而非手写。在笔记本中另填窗口，相当于对验证设计作第二份声明，它可能与其他阶段读取的定义冲突，也可能越过留出期而无人察觉。由标签文件推导的窗口可以避免这一点，下面的断言会实际加以核实。

# %%
SETUP = load_setup_config(CASE_STUDY_ID)
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
HOLDOUT_START = pd.Timestamp(str(SETUP["evaluation"]["holdout_start"]))

canonical = sorted(
    modeling_fold_boundaries(CASE_STUDY_ID, PRIMARY_LABEL), key=lambda f: f["val_start"]
)
chosen = sorted(
    {round(i) for i in np.linspace(0, len(canonical) - 1, min(MAX_FOLDS, len(canonical)))}
)
splits = [
    {
        "fold": canonical[i]["fold"],
        "train_start": pd.Timestamp(canonical[i]["train_start"]),
        "train_end": pd.Timestamp(canonical[i]["train_end"]),
        "val_start": pd.Timestamp(canonical[i]["val_start"]),
        "val_end": pd.Timestamp(canonical[i]["val_end"]),
    }
    for i in chosen
]

for split in splits:
    assert split["val_end"] < HOLDOUT_START, (
        f"fold {split['fold']} is scored through {split['val_end'].date()}, inside the holdout "
        f"opening {HOLDOUT_START.date()}"
    )

# 显示文字：交叉验证划分：从案例的 `{len(canonical)}` 折中等间距选取 `{len(splits)}` 折
print(f"CV splits: {len(splits)} of the case study's {len(canonical)} folds, evenly spaced")
for s in splits:
    n_train = dataset_pd[
        (dataset_pd["timestamp"] >= s["train_start"]) & (dataset_pd["timestamp"] <= s["train_end"])
    ].shape[0]
    n_val = dataset_pd[
        (dataset_pd["timestamp"] >= s["val_start"]) & (dataset_pd["timestamp"] <= s["val_end"])
    ].shape[0]
    # 显示文字：第 `{s['fold']}` 折：训练期 `{s['train_start'].date()}` 至 `{s['train_end'].date()}`（`{n_train:,}` 行周度数据），评分期 `{s['val_start'].date()}` 至 `{s['val_end'].date()}`（`{n_val:,}`）
    print(
        f"  Fold {s['fold']}: trained on {s['train_start'].date()} to {s['train_end'].date()} "
        f"({n_train:,} weekly rows), scored over {s['val_start'].date()} to "
        f"{s['val_end'].date()} ({n_val:,})"
    )

# %% [markdown]
# <a id="the-identity-these-runs-register-under"></a>
#
# ## 这些运行以什么标识登记
#
# `run_dl_cv` 会跳过训练哈希已标记为完成的配置，所以重跑能否发现变化，全由哈希涵盖的内容决定。如果没有输入来源记录，哈希只含模型族、配置、标签、折数、轮数和特征*名称*。而阶段 04 的产物即使按另一套估计日程重新生成，列名也可能全部不变。这样，校正后的数值永远到不了模型，笔记本却会在新输入的名义下报告上一次运行的数字。空白登记库会掩盖这个问题，因为首次总是全部重训。
#
# `build_modeling_input_lineage` 与 `load_modeling_dataset` 为其他同系列笔记本构建的载荷相同。它对本笔记本读取的三个 parquet 文件和实际采用的验证折窗口计算摘要。因此只要数据产物或窗口变化，运行标识也会随之改变。

# %%
INPUT_LINEAGE = build_modeling_input_lineage(
    artifacts={
        "financial": CASE_DIR / "features" / "financial.parquet",
        "model_based": CASE_DIR / "features" / "model_based.parquet",
        "label": CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet",
    },
    feature_names=feature_names,
    splits=splits,
    label_buffer=LABEL_BUFFER,
    task_type="regression",
    eval_label_col=None,
    max_symbols=MAX_SYMBOLS,
    symbols=None,
)
# 显示文字：输入来源指纹 `{INPUT_LINEAGE['fingerprint'][:12]}`，涵盖
print(f"Input lineage fingerprint {INPUT_LINEAGE['fingerprint'][:12]} over")
for name, record in INPUT_LINEAGE["artifacts"].items():
    print(f"  {name}: {record['sha256'][:12]}, {record['size'] / 1e9:.2f} GB")

# %% [markdown]
# <a id="the-direct-regression-arm"></a>
#
# ## 直接回归这一路
#
# 两种配置读取相同的十二周窗口，都输出一个数，即收益。两者都不要求该数是某项输入的未来值。`lstm_h64` 逐周处理窗口，向前传递隐藏状态，概括已经见过的信息。`nlinear` 则每次单独处理一个特征：先减去该特征最后一个值，用线性层把十二周映射为一个数，再加回最后一个值。各特征就这样分别得到摘要，最终再由一个线性层将它们组合成预测。减去再加回只是对每个输入列作归一化，不意味着对输出作了特殊假设。
#
# 输出用作同一日期给股票排序的信号，无需把数值直接当成应会实现的收益预测，因此下文使用秩相关系数评分。
#
# 两种架构与 [`09_dl_nlinear`](09_dl_nlinear.ipynb) 和 [`10_dl_lstm`](10_dl_lstm.ipynb) 中相同，但改为周频训练安排：读十二个周度观测，而非六十个日度观测；训练五十轮，而非一百轮。因架构相同，继续沿用日频预设的名称。登记库仍能区分两者，因为训练标识包含回看长度、轮数和输入来源，所以周频的 `lstm_h64` 与日频对应模型会分占两行。

# %%
pytorch_configs = []
for name, arch in [("lstm_h64", "lstm"), ("nlinear", "nlinear")]:
    cfg = {
        "config_name": name,
        "family": "deep_learning",
        "library": "pytorch",
        "n_epochs": N_EPOCHS,
        "batch_size": BATCH_SIZE,
        "checkpoint_interval": 5,
        "params": {
            "architecture": arch,
            "lookback": LOOKBACK,
            "dropout": 0.1,
        },
    }
    if arch == "lstm":
        cfg["params"]["hidden_size"] = 64
        cfg["params"]["n_layers"] = 2
    pytorch_configs.append(cfg)

# 显示文字：正在 `{device}` 上运行 `{len(pytorch_configs)}` 个 PyTorch 配置……
print(f"Running {len(pytorch_configs)} PyTorch configs on {device}...")

# %%
pytorch_result = run_dl_cv(
    dataset_pd,
    splits,
    configs=pytorch_configs,
    n_features=len(feature_names),
    feature_names=feature_names,
    temporal_by_fold=temporal_by_fold,
    temporal_keys=["symbol", "timestamp"],
    temporal_feature_names=temporal_feature_names,
    label_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    device=device,
    save_dir=PYTORCH_SAVE_DIR,
    max_train_sequences=MAX_TRAIN_SEQUENCES,
    register=True,
    force_retrain=FORCE_RETRAIN,
    prediction_split=PREDICTION_SPLIT,
    # 特征集既要传给训练调用，也必须进入训练标识。如果登记库中相应训练哈希已标记为完成，流程就会跳过运行；因此凡是不在哈希内的变化，重跑都无法察觉。
    identity_params={"feature_names": feature_names},
    input_data_spec=INPUT_LINEAGE,
    case_study=CASE_STUDY_ID,
    notebook=NOTEBOOK,
)

# %%
# 显示文字：直接回归：各配置 IC 最高的检查点
print("\nDirect regression, highest-IC checkpoint per configuration:")
print(f"  configuration: {pytorch_result['best_config_name']}")
print(f"  epoch: {pytorch_result['best_epoch']}")
# 显示文字：验证集平均 IC：`{pytorch_result['best_ic']:.4f}`
print(f"  mean validation IC: {pytorch_result['best_ic']:.4f}")

# %% [markdown]
# <a id="the-forecasting-arm"></a>
#
# ## 时间序列预测这一路
#
# `NBEATSModel` 把目标视为时间序列并预测其后续取值。每个模块拟合一部分信号，将剩余部分交给下一模块，因此拟合是由多个部分相加形成的，无需从窗口到输出一次性完成映射。
#
# **序列使用标签本身，并将其放在所属周五之后两个观测位置。** 标记为某个周五的 `fwd_ret_5d` 到下一个周五才确定，如果把每个收益放在所属周五的位置，决策时就会读到当时还看不到的数值。`darts_target:
# lagged_label` 会把它向后推迟：在给定周五，序列中最近的值于前一个周五才确定，而 `darts_output_chunk_length: 2` 请求一个包含两步的输出区块，其远端即是给定周五对应的收益。特征则是单独的输入，作为过去协变量可以一直读到决策周五当日。滞后的是目标的历史值，而非特征窗口。
#
# **两步输出来自一次前向传播。** 若在日频上要求未来五步，而模型每次只输出一步，它就要把自身预测反馈四次，每次都将误差传向下一步。这里的两步一次即可输出，因此周频网格从构造上消除了这种递归误差累积，无须依靠换用更好的模型。
#
# 两条建模路线使用相同的行、预测期限和回看窗口，因此唯一差别是问题的表述方式。

# %%
# 配置取自案例自身。目标模式、预测长度和采样节奏共同使序列与标签对齐；若在本笔记本另抄一份配置，就可能与其他读者看到的案例声明产生分歧。
NBEATS_CONFIG_NAME = "nbeats_weekly"
_declared = {
    cfg["config_name"]: cfg for cfg in load_configs(CASE_STUDY_ID, PRIMARY_LABEL, "deep_learning")
}
if NBEATS_CONFIG_NAME not in _declared:
    raise ValueError(
        f"{NBEATS_CONFIG_NAME!r} is not declared under deep_learning in "
        f"config/training/{PRIMARY_LABEL}.yaml; declared: {sorted(_declared)}"
    )
_preset = _declared[NBEATS_CONFIG_NAME]
darts_configs = [
    {
        **_preset,
        # 这里设置的是本笔记本参数控制的运行级参数值。决定模型本身的各项设置，包括架构、目标模式、预测长度、采样频率和模块形状，均原样沿用预设配置。
        "n_epochs": N_EPOCHS,
        "batch_size": BATCH_SIZE,
        "checkpoint_interval": 5,
        "params": {
            **_preset["params"],
            "lookback": LOOKBACK,
            "darts_input_chunk_length": LOOKBACK,
        },
    }
]
# 显示文字：`{NBEATS_CONFIG_NAME}`：`{darts_configs[0]['library']}` `{darts_configs[0]['params']['architecture']}`，目标 `{darts_configs[0]['params']['darts_target']}`，在 `{darts_configs[0]['params']['decision_cadence']}` 网格上预测 `{darts_configs[0]['params']['darts_output_chunk_length']}` 步
print(
    f"{NBEATS_CONFIG_NAME}: {darts_configs[0]['library']} "
    f"{darts_configs[0]['params']['architecture']}, target "
    f"{darts_configs[0]['params']['darts_target']}, forecast "
    f"{darts_configs[0]['params']['darts_output_chunk_length']} steps on a "
    f"{darts_configs[0]['params']['decision_cadence']} grid"
)

# 显示文字：正在 `{device}` 上运行 DARTS N-BEATS（周频单步预测）……
print(f"Running DARTS N-BEATS (weekly one-step forecasting) on {device}...")

# %%
darts_result = run_dl_cv(
    dataset_pd,
    splits,
    configs=darts_configs,
    n_features=len(feature_names),
    feature_names=feature_names,
    temporal_by_fold=temporal_by_fold,
    temporal_keys=["symbol", "timestamp"],
    temporal_feature_names=temporal_feature_names,
    label_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    device=device,
    save_dir=DARTS_SAVE_DIR,
    max_train_sequences=MAX_TRAIN_SEQUENCES,
    register=True,
    force_retrain=FORCE_RETRAIN,
    # 特征集既要传给训练调用，也必须进入训练标识。如果登记库中相应训练哈希已标记为完成，流程就会跳过运行；因此凡是不在哈希内的变化，重跑都无法察觉。
    identity_params={"feature_names": feature_names},
    input_data_spec=INPUT_LINEAGE,
    case_study=CASE_STUDY_ID,
    notebook=NOTEBOOK,
    prediction_split=PREDICTION_SPLIT,
)

# %%
# 显示文字：单步预测：IC 最高的检查点
print("\nOne-step forecasting, highest-IC checkpoint:")
print(f"  epoch: {darts_result['best_epoch']}")
# 显示文字：验证集平均 IC：`{darts_result['best_ic']:.4f}`
print(f"  mean validation IC: {darts_result['best_ic']:.4f}")

# %% [markdown]
# <a id="what-more-training-does-to-each-formulation"></a>
#
# ### 延长训练对两种建模方式各有何影响
#
# 每条线对应一个配置，显示样本外信息系数随训练轮数的变化。这正是本笔记本要做的比较，单看训练结束时的一个数值无法看出这种变化。
#
# 先升后降的曲线在首尾之间有一个最优点。模型起初还在学习，随后开始贴合训练窗口，验证折上的表现因而下降。若曲线始终在零附近无趋势地游走，就说明模型从一开始便没有可学习的信号，最高点只是噪声碰巧达到峰值的位置。两种情形都会给出看似不错的最大值，因此要看整条曲线才能区分它们。
#
# 图中将两条直接回归曲线和一条时间序列预测曲线画在一起，因为要检验的正是预测问题的表述方式。曲线从哪些轮次开始分开，以及差距是否随训练继续而扩大，反映了重新表述问题有何影响。

# %%
curves = pl.concat(
    [
        frame.select("config", "epoch", "ic_mean")
        for frame in (
            pytorch_result.get("all_learning_curves"),
            darts_result.get("all_learning_curves"),
        )
        if frame is not None and frame.height > 0
    ],
    how="vertical",
).sort("config", "epoch")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
config_names = curves.get_column("config").unique(maintain_order=True).to_list()
# `ml4t_palette` 返回一个含指定数量颜色的列表，因此只调用一次，再按索引选取颜色。
palette = ml4t_palette(len(config_names), categorical=True)
for index, config_name in enumerate(config_names):
    series = curves.filter(pl.col("config") == config_name)
    ax.plot(
        series.get_column("epoch").to_list(),
        series.get_column("ic_mean").to_list(),
        lw=1.4,
        color=palette[index],
        label=config_name,
    )
ax.axhline(0.0, color=COLORS["neutral"], ls="--", lw=1.0)
# 显示文字：训练轮次
ax.set_xlabel("Training epochs")
# 显示文字：验证集平均 IC
ax.set_ylabel("Mean validation IC")
ax.legend(frameon=False, fontsize=7)
# 显示文字：周频模型各训练轮次的验证集平均 IC
# 显示文字：样本外信息系数随训练轮次的变化；每个模型一条线
add_message_title(
    ax,
    "Mean validation IC against training epoch, weekly models",
    subtitle="Out-of-sample information coefficient against training epoch, one line per model",
)
# 替代文本根据实际数据描述曲线形状。若曲线并未在中途转折，却被描述为存在转折，数据会推翻这种说法。
_peaks = (
    curves.group_by("config")
    .agg(
        peak_epoch=pl.col("epoch").sort_by("ic_mean", descending=True).first(),
        last_epoch=pl.col("epoch").max(),
        first_epoch=pl.col("epoch").min(),
    )
    .with_columns(
        interior=pl.col("peak_epoch").is_between(
            pl.col("first_epoch"), pl.col("last_epoch"), closed="none"
        )
    )
)
_n_interior = int(_peaks.get_column("interior").sum())
# 显示文字：折线图以训练轮次为横轴、验证集平均信息系数为纵轴，每个周频配置各一条线，零值处有虚线。由底层数据计数，`{_peaks.height}` 个配置中有 `{_n_interior}` 个在既非第一轮也非最后一轮时取得最高信息系数，这就是内部最优点。
show_with_alt(
    fig,
    "Line chart of mean validation information coefficient against training epoch, one line per "
    "weekly configuration, with a dashed line at zero. Counted from the underlying frame, "
    f"{_n_interior} of {_peaks.height} configurations reach their highest information "
    "coefficient at an epoch that is neither the first nor the last, which is what an interior "
    "optimum looks like.",
)

# %% [markdown]
# <a id="reading-the-summary-table"></a>
#
# ## 解读汇总表
#
# **表中每个数字都是最大值。** 每次拟合在十个检查点上评分，每行显示该配置表现最好的检查点。日频笔记本恰恰不愿把这种值单独报告为最终结果，因为即使模型什么都没学到，十次取最大也会比单独取一次偏高。上图显示了选择最大值所依据的完整曲线，是更忠实的观察对象。用表格看某配置最高达到了哪里，再用曲线判断这个高度是否真有意义。
#
# 下面有两项比较，回答的是不同问题。
#
# **在周频网格内部**，直接回归与单步预测之争是本笔记本原本要比较的问题：相同的行、期限和回看窗口，对预测采用两种表述。但汇总表不足以裁决。双方的每行都是从各自十个检查点取出的最大值，对两边施加相同操作并不意味着偏差会抵消。十次取最大会比底层水平高多少，取决于十个分数的变异程度和相互相关性；循环模型、归一化窗口上的线性映射和堆叠预测模块的模型在这两点上没有理由相同。所以表中排名不能证明表述方式有效。要建立证据，必须在相同决策日期上进行配对比较，并给差异配上区间。这是 `15_model_analysis` 对日频模型族所做的事，而本笔记本没有计算。
#
# **与日频模型族比较**时还多了两重差别。日频模型每个交易日都评分，周频只在周五评分，评估使用的决策日期不同；下方的日频数值是验证期均值，周频却是检查点最大值，统计量也不同。两块结果有差异，首先说明实验不同，然后才可能涉及模型差异。这也是周频预测不进入正式回测池的原因。
#
# **能够推广的是重新表述问题的方法。** 采用更粗的网格是否划算，取决于面板历史长度以及信号的衰减速度。在读者自己的数据中，这两方面代价之间的取舍很可能不同。

# %%
print("\n" + "=" * 60)
# 显示文字：周频序列模型：按问题表述方式比较验证集 IC
print("Weekly sequence models: validation IC by formulation")
print("=" * 60)

# 收集深度学习结果
all_results = []
for r in pytorch_result["grid_results"]:
    all_results.append(
        {
            "model": r["config_name"],
            "approach": "direct regression",
            "ic": r["best_ic"],
            "epoch": r["best_epoch"],
        }
    )
all_results.append(
    {
        "model": f"{NBEATS_CONFIG_NAME} (DARTS)",
        "approach": "1-step forecasting",
        "ic": darts_result["best_ic"],
        "epoch": darts_result["best_epoch"],
    }
)

results_df = pl.DataFrame(all_results).sort("ic", descending=True).rename({"ic": "best_ic"})
display(results_df)

# 日频模型族通过登记库自身的读取接口取得。这里需要的三张表正是 `load_training_runs`、`load_prediction_sets` 和 `load_prediction_metrics` 的返回值，`ic_mean_daily` 是指标表中已经保存的均值。

# %%
daily_runs = [
    frame
    for family in ("linear", "gbm", "tabular_dl")
    if (frame := load_training_runs(CASE_STUDY_ID, family=family, label=PRIMARY_LABEL)).height
]
if daily_runs:
    runs = pl.concat(daily_runs, how="vertical_relaxed")
    sets = load_prediction_sets(CASE_STUDY_ID, split="validation")
    metrics = load_prediction_metrics(CASE_STUDY_ID)
    if sets.height and metrics.height and "ic_mean_daily" in metrics.columns:
        baselines = (
            runs.select("training_hash", "family", "config_name", "label")
            .join(sets.select("training_hash", "prediction_hash"), on="training_hash", how="inner")
            .join(
                metrics.select("prediction_hash", "ic_mean_daily"),
                on="prediction_hash",
                how="inner",
            )
            .drop_nulls("ic_mean_daily")
            .sort("ic_mean_daily", descending=True)
            .head(5)
            .select("family", "config_name", "label", "ic_mean_daily")
        )
    else:
        baselines = pl.DataFrame()
else:
    baselines = pl.DataFrame()

if baselines.height:
    # 显示文字：同一标签下的日频模型族：整个验证期的平均 IC
    print("\nDaily families on the same label, mean validation IC over the period:")
    display(baselines)
else:
    # 如果没有结果，应明确说明。上面的段落已告诉读者会有这项比较；若日频模型族尚未登记，而单元什么都不输出，读者就会寻找一张根本不会出现的表。
    # 显示文字：此运行日志中尚未为 `{PRIMARY_LABEL}` 登记日频 linear、gbm 或 tabular_dl 运行，因此无法进行上面的第二项比较。请先运行 06_linear、07_gbm 和 08_tabular_dl。
    print(
        "\nNo daily linear, gbm or tabular_dl runs are registered for "
        f"{PRIMARY_LABEL} in this run log, so the second comparison above has nothing to make. "
        "Run 06_linear, 07_gbm and 08_tabular_dl first."
    )
