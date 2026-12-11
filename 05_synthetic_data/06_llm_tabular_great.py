# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# <a id="chapter-5-llm-based-tabular-data-generation-great-framework"></a>
#
# # 第 5 章：用大语言模型生成表格数据（GReaT 框架）
#
# **第 5 章：合成数据生成**
# **对应小节**：第 5.7 节（面向结构化金融数据的大语言模型）
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本笔记本用 PyTorch/CUDA 训练模型。CPU 也可运行，但训练可能很慢。使用以下命令启用 GPU 加速：
# > ```bash
# > docker compose run --rm ml4t-gpu python 05_synthetic_data/06_llm_tabular_great.py
# > ```
#
# <a id="purpose"></a>
#
# ## 目的
#
# 使用真正的 `be-great` 库实现 **GReaT（Generate Realistic Tabular Data，生成逼真的表格数据）**，通过大语言模型生成合成金融表格数据。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 理解大语言模型处理表格时为什么要把行序列化。
# - 用 GReaT 在序列化的金融记录上微调 GPT-2。
# - 生成合成表格数据并评估保真度。
# - 比较大语言模型与传统生成方法（GAN、VAE）。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **书中内容**：第 5.7 节讨论 GReaT 和基于大语言模型的表格生成。
# - **相关笔记本**：[`02_tailgan_tail_risk`](02_tailgan_tail_risk.ipynb)，可与基于 GAN 的时间序列生成比较。
#
# ---
#
# <a id="key-concepts"></a>
#
# ## 关键概念
#
# 1. **序列化**：把表中的每一行转换成自然语言句子。
# 2. **微调**：在序列化金融数据上训练 GPT-2。
# 3. **生成**：让模型生成新的“句子”，再解析回表格行。
# 4. **混合类型**：自然地处理类别、数值和文本特征。
#
# <a id="why-llms-for-tabular-data"></a>
#
# ## 为什么用大语言模型处理表格？
#
# - 用注意力机制捕捉复杂的特征依赖关系。
# - 无需明确指定分布假设。
# - 能自然地处理混合类型。
# - 预训练得到的语言知识有助于理解特征名称。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - GReaT 框架使用 `be-great` 库（`uv add be-great`）。
# - `transformers` 库（安装 `be-great` 时会作为依赖一并安装）。
# - 用第 2 章的 `load_etfs()` 获取 ETF 数据。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Borisov 等（2023），“Language Models are Realistic Tabular Data Generators”（《语言模型可以生成逼真的表格数据》）。
# - https://github.com/kathrinse/be_great

# %%
# 中文说明
# 用大语言模型生成表格数据：以 GReaT 框架合成金融数据。
"""LLM-Based Tabular Data Generation - GReaT framework for synthetic financial data."""

# 金融数据使用时间切分，不使用 train_test_split 随机分割。
import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import transformers
from be_great import GReaT
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, plot_fidelity_comparison, show_plotly_with_alt, show_with_alt

# 抑制 transformers 的警告。
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
# be_great 每次重跑都会覆盖自身的检查点目录，这符合本例需要。
warnings.filterwarnings("ignore", category=UserWarning, module="be_great")
# transformers 通过 logging 而非 warnings 发出提示。下方关于填充标记对齐的消息是预期行为，因为 GPT-2 原本没有填充标记，是 GReaT 新增了一个。
transformers.logging.set_verbosity_error()

# %% tags=["parameters"]
# GReaT 框架参数（Borisov 等，2023）。
N_SAMPLES = 2000  # ETF 数据中的训练样本数。
N_GENERATE = 500  # 要生成的合成样本数。
EPOCHS = 50  # 微调轮数。
BATCH_SIZE = 16  # 训练批量大小。
TRAIN_FRACTION = 0.7  # 样本最早的一段用于训练，其余留出测试。
TSTR_DRAWS = 5  # 用多次合成抽样衡量 TSTR 结果的差异，模型仅微调一次。
SEED = 42

# %%
set_global_seeds(SEED)

# %%
# 配置。
CONFIG = {
    "symbols": None,  # 载入全部 ETF。
    "start_date": "2015-01-01",
    "n_samples": N_SAMPLES,
    "n_generate": N_GENERATE,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
}

# 检查点配置。
RETRAIN = False  # 设为 True 时，即使已有检查点也会重新训练。
CHECKPOINT_DIR = get_output_dir(5, "great") / "checkpoints" / "great_model"

# %% [markdown]
# <a id="1-load-real-etf-data"></a>
#
# ## 1. 载入真实 ETF 数据
#
# 使用实际 ETF 数据构建适合 GReaT 的表格。下方函数构造收益率、波动率等数值型特征，以及方向、动量状态等类别型特征，以展示它处理混合数据类型的能力。

# %% [markdown]
# <a id="build-tabular-feature-set"></a>
#
# ### 构建表格特征集
#
# 每行代表一条观测，包括回看特征（收益率、波动率、成交量比）及未来收益目标。类别列记录方向、动量强弱和波动状态。这些类型给 GAN 带来困难，但大语言模型可通过序列化自然处理。


# %%
def load_etf_tabular_data(
    symbols: list[str] | None, start_date: str, n_samples: int
) -> pd.DataFrame:
    # 中文说明
    # 载入 ETF 数据并为 GReaT 建立表格特征。
    #
    # 混合生成数值特征（收益率、波动率）和类别特征（方向、市场状态），用于生成逼真的表格。
    """
    Load ETF data and create tabular features for GReaT.

    Creates features that mix numerical (returns, volatility) and
    categorical (direction, regime) for realistic tabular generation.
    """
    df = load_etfs()

    # 确定日期列并按开始日期筛选。
    date_col = "timestamp" if "timestamp" in df.columns else "date"
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")

    # 转成日期类型，以便不同数据模式按同一口径比较。
    df = df.filter(pl.col(date_col).cast(pl.Date) >= start_dt.date())

    if symbols:
        df = df.filter(pl.col("symbol").is_in(symbols))

    df = df.sort(["symbol", date_col])

    # 为每条观测构建表格特征。
    records = []

    # `Series.unique` 没有规定顺序，各进程会以不同次序返回证券代码。这种差异会改变实际入选的行：下方按时间排序时，每个交易日都有大量并列，`head(n_samples)` 在最后一个有并列的交易日中间截断，70/30 切分也穿过另一个并列日。因此，不同运行纳入测试集的证券会改变。2026-09-19 用同一份未改动的 Parquet 实测，一个进程的测试集正例占比为 0.0467，下一个进程则为 0.0533。
    for symbol in sorted(df["symbol"].unique().to_list()):
        symbol_df = df.filter(pl.col("symbol") == symbol).sort(date_col)

        if len(symbol_df) < 30:
            continue

        close = symbol_df["close"].to_numpy()
        volume = symbol_df["volume"].to_numpy()
        dates = symbol_df[date_col].to_list()

        for i in range(20, len(close) - 5):
            # 回看特征。
            ret_1d = (close[i] - close[i - 1]) / close[i - 1]
            ret_5d = (close[i] - close[i - 5]) / close[i - 5]
            ret_20d = (close[i] - close[i - 20]) / close[i - 20]
            # 波动率：20 日窗口内日收益率的标准差。
            window = close[i - 20 : i]
            daily_rets = window[1:] / window[:-1] - 1.0
            vol_20d = daily_rets.std()
            vol_ratio = volume[i] / np.mean(volume[i - 20 : i])

            # 未来收益率（目标）。
            fwd_ret_5d = (close[i + 5] - close[i]) / close[i]

            # 类别特征。
            direction = "up" if ret_1d > 0 else "down"
            momentum = (
                "strong" if abs(ret_20d) > 0.05 else "weak" if abs(ret_20d) > 0.02 else "flat"
            )
            vol_regime = "high" if vol_20d > 0.02 else "normal" if vol_20d > 0.01 else "low"

            # 为极端涨跌分类计算未来收益率的绝对值。
            abs_fwd_ret_5d = abs(fwd_ret_5d)

            records.append(
                {
                    "timestamp": dates[i],  # 用于时间切分。
                    "symbol": symbol,
                    "ret_1d": round(ret_1d * 100, 2),  # 百分比。
                    "ret_5d": round(ret_5d * 100, 2),
                    "ret_20d": round(ret_20d * 100, 2),
                    "volatility": round(vol_20d * 100, 2),
                    "volume_ratio": round(vol_ratio, 2),
                    "direction": direction,
                    "momentum": momentum,
                    "vol_regime": vol_regime,
                    "fwd_ret_5d": round(fwd_ret_5d * 100, 2),
                    "abs_fwd_ret_5d": round(abs_fwd_ret_5d * 100, 2),  # 用于极端涨跌。
                    "target": None,  # 等全部行建好后再计算。
                }
            )

    result_df = pd.DataFrame(records)

    # 按日期排序以正确切分金融时间序列；时间相同时按证券代码区分，并使用稳定排序。上百只证券共享同一时间戳，而 pandas 默认的快速排序不稳定。若只按时间戳排序，同日顺序仍取决于输入，下方的两处切分也会随之改变。
    result_df = result_df.sort_values(["timestamp", "symbol"], kind="stable").reset_index(drop=True)

    # 计算极端涨跌目标：|fwd_ret| > 第 90 百分位。这样可以利用确有预测信息的波动率聚集现象。
    threshold = result_df["abs_fwd_ret_5d"].quantile(0.90)
    result_df["target"] = (result_df["abs_fwd_ret_5d"] > threshold).astype(int)

    # 若样本过多则截取，保留时间顺序。
    if len(result_df) > n_samples:
        result_df = result_df.head(n_samples)

    return result_df.reset_index(drop=True)


# %% [markdown]
# <a id="load-and-inspect"></a>
#
# ### 载入并检查
#
# 读取 ETF 特征表，确认同时含有数值型和类别型列。

# %%
# 显示文字：正在载入真实 ETF 数据……
print("Loading real ETF data...")
df = load_etf_tabular_data(CONFIG["symbols"], CONFIG["start_date"], CONFIG["n_samples"])
# 显示文字：已载入 `{len(df)}` 个样本，含 `{len(df.columns)}` 个特征
print(f"Loaded {len(df)} samples with {len(df.columns)} features")
# 显示文字：特征类型：
# `{df.dtypes}`
print(f"\nFeature types:\n{df.dtypes}")
# 显示文字：样本行：
print("\nSample rows:")
print(df.head())

# %% [markdown]
# <a id="2-great-llm-based-generation"></a>
#
# ## 2. GReaT：基于大语言模型的生成
#
# 使用真正的 `be-great` 库，以 distilgpt2 为骨干以便快速训练。

# %%
# 准备训练数据，删除证券代码和日期，以免模型直接记住这些标识。
train_df = df.drop(columns=["symbol", "timestamp"])

# 检查是否已有检查点。
checkpoint_exists = CHECKPOINT_DIR.exists() and (CHECKPOINT_DIR / "config.json").exists()

if checkpoint_exists and not RETRAIN:
    # 显示文字：正从检查点载入 GReaT 模型：`{CHECKPOINT_DIR}`
    print(f"\nLoading GReaT model from checkpoint: {CHECKPOINT_DIR}")
    great = GReaT.load_from_dir(str(CHECKPOINT_DIR))
    # 显示文字：已成功载入检查点！
    print("Checkpoint loaded successfully!")
else:
    if RETRAIN and checkpoint_exists:
        # 显示文字：RETRAIN=True，即使有检查点也重新训练……
        print("\nRETRAIN=True, retraining despite existing checkpoint...")
    else:
        # 显示文字：未发现检查点，从头训练……
        print("\nNo checkpoint found, training from scratch...")

    # 显示文字：正以 distilgpt2 初始化 GReaT……
    print("Initializing GReaT with distilgpt2...")

    # 使用 distilgpt2（82M 参数），使 CPU 或单张 GPU 也能负担微调。换用 GPT-2 medium/large 或 LLaMA 等更大骨干模型，可以更多算力换取保真度，但不会改变 GReaT 的序列化流程。
    great = GReaT(
        llm="distilgpt2",
        batch_size=CONFIG["batch_size"],
        epochs=CONFIG["epochs"],
        experiment_dir=str(get_output_dir(5, "great") / "trainer_great"),
        save_steps=5000,  # 不保存中间检查点。
        logging_steps=100,
    )

    # 显示文字：正在 `{len(train_df)}` 个样本上训练……
    print(f"Training on {len(train_df)} samples...")
    # 显示文字：轮数：`{CONFIG['epochs']}`；批量大小：`{CONFIG['batch_size']}`
    print(f"Epochs: {CONFIG['epochs']}, Batch size: {CONFIG['batch_size']}")

    # 训练模型。
    great.fit(train_df)

    # 保存检查点。
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    great.save(str(CHECKPOINT_DIR))
    # 显示文字：检查点已保存至 `{CHECKPOINT_DIR}`
    print(f"\nCheckpoint saved to: {CHECKPOINT_DIR}")

    # 显示文字：训练完成！
    print("\nTraining complete!")

# %% [markdown]
# <a id="3-generate-synthetic-data"></a>
#
# ## 3. 生成合成数据

# %% [markdown]
# 引导采样逐行强制执行列模式。微调较短时尤其重要，因为未充分训练的模型在无引导采样时容易遗漏列，生成的行随后可能无法解析。对于已充分训练的检查点，`guided_sampling=False` 更快，质量也相当。

# %%
# 显示文字：正在生成 `{CONFIG['n_generate']}` 个合成样本……
print(f"\nGenerating {CONFIG['n_generate']} synthetic samples...")

synthetic_df = great.sample(
    n_samples=CONFIG["n_generate"],
    max_length=500,
    guided_sampling=True,
)

# 显示文字：已生成 `{len(synthetic_df)}` 个样本
print(f"Generated {len(synthetic_df)} samples")
# 显示文字：合成行示例：
print("\nSample synthetic rows:")
print(synthetic_df.head())

# 检查解析错误。模型若以文字写出某个数值，行解析器留在表中的是字符串，并非空值，因此只统计空值会漏掉这个单元要找的错误。逐个数值列统计有多少值可转成数字，同时检查采样器完全没有返回哪些模式列。后续各节都读取 synthetic_df，因此在此一次性统计。
numerical_cols = ["ret_1d", "ret_5d", "ret_20d", "volatility", "volume_ratio", "fwd_ret_5d"]
absent_cols = [c for c in numerical_cols if c not in synthetic_df.columns]
parsed_counts = {
    c: int(pd.to_numeric(synthetic_df[c], errors="coerce").notna().sum())
    for c in numerical_cols
    if c in synthetic_df.columns
}

nan_counts = synthetic_df.isna().sum()
if nan_counts.sum() > 0:
    # 显示文字：解析后的空值：
    # `{nan_counts[nan_counts > 0]}`
    print(f"\nNull values after parsing:\n{nan_counts[nan_counts > 0]}")
if absent_cols:
    # 显示文字：采样器未返回的模式列：`{absent_cols}`
    print(f"\nSchema columns the sampler did not return: {absent_cols}")
if parsed_counts:
    # 显示文字：在生成的 `{len(synthetic_df)}` 行中，各列可解析为数值的个数：
    print(f"\nParseable numeric values per column, of {len(synthetic_df)} generated rows:")
    for col, count in parsed_counts.items():
        print(f"  {col:<14} {count}")

# %% [markdown]
# **观察**：合成行应具有合理的特征值：收益大部分接近零，偶有较大变动；波动率在合理范围内；类别标签有效。可先查看上方逐列的可解析值数量。某列少于总行数，表示模型写入了不能转成数字的内容。只统计空值会低估错误，例如单元格内容是“not the case”（“并非如此”），解析器会保留这个字符串。自回归生成模型可能“幻觉”出破坏列解析的词元，微调较短时尤其常见。增加训练轮数、使用更大的基础模型（GPT-2 medium/large）能显著减少此类错误。如果各列可解析数均为零，下面的比较就没有可用数据。

# %% [markdown]
# <a id="4-fidelity-visual-comparison-with-pca-and-t-sne"></a>
#
# ## 4. 保真度：用 PCA 与 t-SNE 直观比较
#
# 只使用数值特征，将真实数据与合成数据都投影到二维（2D），观察生成器是否覆盖真实数据所在的数据流形区域。

# %%
# 提取要绘图的数值列。
numerical_cols = ["ret_1d", "ret_5d", "ret_20d", "volatility", "volume_ratio", "fwd_ret_5d"]
available_cols = [c for c in numerical_cols if c in df.columns and c in synthetic_df.columns]

# 转为 NumPy 数组，并处理大语言模型解析错误可能带来的 NaN。
real_data = df[available_cols].dropna().values
synth_data = synthetic_df[available_cols].apply(pd.to_numeric, errors="coerce").dropna().values

if len(synth_data) >= 50:  # 需要有足够样本，图形才有意义。
    fig = plot_fidelity_comparison(
        real_data,
        synth_data,
        title="GReaT: Real vs Synthetic Distribution",
        n_samples=min(500, len(synth_data)),
    )
    # 显示文字：两幅散点图比较真实行与合成行。PCA 投影中，合成点集中在中心左侧，且有一团特别密集；真实点向右延伸更远。t-SNE 投影中两组样本占据明显不同的区域，合成样本偏左、真实样本偏右，只在局部重叠。
    show_with_alt(
        fig,
        "Two scatter panels comparing real and synthetic rows. In the PCA projection "
        "the synthetic points concentrate to the left of centre, including a dense "
        "knot, while the real points spread further right. In the t-SNE projection the "
        "two sets occupy visibly different areas, synthetic toward the left and real "
        "toward the right, overlapping only in places rather than throughout.",
    )
else:
    # 显示文字：有效合成样本不足（`{len(synth_data)}`），无法绘制保真度比较图
    print(f"Insufficient valid synthetic samples ({len(synth_data)}) for fidelity visualization")

# %% [markdown]
# **解读**：两团点云并未重合。在 PCA 面板中，合成行集中于一侧，还有一团特别稠密，而真实行在平面上分布更广；在 t-SNE 面板中，两组各占一片区域，仅局部重叠。在本次预算下，小型骨干网络经过短暂微调，GReaT 没能覆盖真实数据行占据的区域。
#
# 这描述的是此次运行。方法倚重的两个因素是模型规模与微调时长，这里均未对它们作对照实验。降维会混合所有特征，因此无法指出究竟哪些特征缺乏覆盖。接下来的边际分布比较可以补上这一点。

# %% [markdown]
# <a id="5-compare-real-vs-synthetic-distributions"></a>
#
# ## 5. 比较真实与合成分布

# %%
numerical_cols = ["ret_1d", "ret_5d", "ret_20d", "volatility", "volume_ratio", "fwd_ret_5d"]
categorical_cols = ["direction", "momentum", "vol_regime"]

numerical_rows = []
for col in numerical_cols:
    if col in synthetic_df.columns:
        real_vals = df[col].dropna()
        synth_vals = pd.to_numeric(synthetic_df[col], errors="coerce").dropna()
        if len(synth_vals) > 0:
            numerical_rows.append(
                {
                    "feature": col,
                    "real_mean": real_vals.mean(),
                    "synth_mean": synth_vals.mean(),
                    "real_std": real_vals.std(),
                    "synth_std": synth_vals.std(),
                }
            )
if numerical_rows:
    numerical_comparison = pd.DataFrame(numerical_rows).set_index("feature").round(3)
else:
    # 空列表不是列缺失，而是没有任何数值列成功解析。短暂微调后可能出现这种情况，生成后打印的计数正是为此而设。若把空数据表的 "feature" 设为索引，只会抛出提及目标列的 KeyError，并不能说明错误背后的原因。
    # 显示文字：无法比较数值分布：生成的 `{len(synthetic_df)}` 行中，`{numerical_cols}` 各列均无可解析的值。
    print(
        f"No numerical comparison: no parseable value in any of {numerical_cols} "
        f"across the {len(synthetic_df)} generated rows."
    )
    if absent_cols:
        # 显示文字：生成的数据表完全缺少以下列：`{absent_cols}`
        print(f"  Absent from the generated frame entirely: {absent_cols}")
    # 显示文字：增加 EPOCHS 或 N_GENERATE；短暂微调可能生成无法还原到表格中的行。
    print("  Raise EPOCHS or N_GENERATE - a short fine-tune emits rows the parser cannot map back.")
    numerical_comparison = pd.DataFrame(
        columns=["real_mean", "synth_mean", "real_std", "synth_std"]
    ).rename_axis("feature")
numerical_comparison

# %%
categorical_rows = []
for col in categorical_cols:
    if col in synthetic_df.columns:
        real_dist = df[col].value_counts(normalize=True)
        synth_dist = synthetic_df[col].value_counts(normalize=True)
        for cat in real_dist.index:
            categorical_rows.append(
                {
                    "feature": col,
                    "category": cat,
                    "real_pct": real_dist.get(cat, 0) * 100,
                    "synth_pct": synth_dist.get(cat, 0) * 100,
                }
            )
categorical_comparison = pd.DataFrame(categorical_rows).round(1)
if categorical_comparison.empty:
    # 此处只会渲染空表而不会报错，两种结果都不能说明比较情况。
    # 显示文字：无法比较类别分布：生成的 `{len(synthetic_df)}` 行中没有 `{categorical_cols}` 的任何一列。
    print(
        f"No categorical comparison: none of {categorical_cols} is present in the "
        f"{len(synthetic_df)} generated rows."
    )
categorical_comparison

# %% [markdown]
# <a id="6-visualize-distributions"></a>
#
# ## 6. 绘制分布

# %%
# 数值分布。
fig = make_subplots(
    rows=2,
    cols=3,
    subplot_titles=[
        "1-Day Return",
        "5-Day Return",
        "20-Day Return",
        "Volatility",
        "Volume Ratio",
        "Fwd 5D Return",
    ],
)

plot_cols = ["ret_1d", "ret_5d", "ret_20d", "volatility", "volume_ratio", "fwd_ret_5d"]
positions = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]

for idx, (col, (row, col_num)) in enumerate(zip(plot_cols, positions, strict=False)):
    if col in synthetic_df.columns:
        synth_vals = pd.to_numeric(synthetic_df[col], errors="coerce").dropna()
        showlegend = idx == 0  # 每组序列只添加一项图例。
        fig.add_trace(
            go.Histogram(
                x=df[col],
                name="Real",
                opacity=0.6,
                marker_color=COLORS["blue"],
                nbinsx=30,
                histnorm="probability density",
                showlegend=showlegend,
                legendgroup="real",
            ),
            row=row,
            col=col_num,
        )
        fig.add_trace(
            go.Histogram(
                x=synth_vals,
                name="Synthetic",
                opacity=0.6,
                marker_color=COLORS["amber"],
                nbinsx=30,
                histnorm="probability density",
                showlegend=showlegend,
                legendgroup="synthetic",
            ),
            row=row,
            col=col_num,
        )

# 显示文字：概率密度
fig.update_yaxes(title_text="Probability density")
# 显示文字：特征值
fig.update_xaxes(title_text="Feature value")
# 显示文字：按特征比较真实与合成边际分布
fig.update_layout(
    title="Real and synthetic marginal distributions by feature",
    height=500,
    showlegend=True,
    barmode="overlay",
    template="ml4t",
)
# 显示文字：六幅叠加直方图各对应一个特征，在同一图上比较真实与合成分布。四幅收益相关面板中，合成分布在零点形成又高又窄的尖峰，而真实分布宽得多。在波动率面板中，合成分布的峰位低于真实峰位；在成交量比面板中，合成样本几乎全挤在左端附近单个狭窄的尖峰里。
show_plotly_with_alt(
    fig,
    "Six overlaid histogram panels, one per feature, each showing the real and "
    "synthetic distributions together. In the four return panels the synthetic "
    "distribution is a tall narrow spike at zero against a much wider real "
    "distribution. In the volatility panel the synthetic mass peaks at a lower value "
    "than the real one rather than on top of it, and in the volume ratio panel it is "
    "concentrated in a single narrow spike near the left edge.",
)

# %% [markdown]
# <a id="7-tstr-evaluation-train-synthetic-test-real"></a>
#
# ## 7. TSTR 评估：用合成数据训练，在真实数据上测试
#
# 关键检验是：在 GReaT 合成数据上训练的模型能否预测真实结果？
#
# **任务**：对极端涨跌进行分类，判断未来五日收益率的绝对值是否超过其自身分布的某个高分位数。这项任务利用了波动率聚集现象所包含的预测信息，因此分类器的表现可以明显优于随机猜测。预测涨跌方向则无法明显优于随机猜测，因此不适合作为评估标尺：如果两个模型的表现都接近随机猜测，就很难区分它们的优劣。

# %% [markdown]
# <a id="prepare-features-and-temporal-split"></a>
#
# ### 准备特征并按时间切分
#
# 我们按时间切分，以样本中较早的部分训练，较晚的部分测试（`TRAIN_FRACTION`）。这样可避免未来观测泄漏到训练集中，是处理金融时间序列的要求。

# %%
print("\n" + "=" * 70)
print("TRAIN-SYNTHETIC-TEST-REAL (TSTR) EVALUATION")
# 显示文字：任务：极端涨跌分类（|fwd_ret_5d| > 第 90 百分位）
print("Task: Extreme move classification (|fwd_ret_5d| > 90th percentile)")
print("=" * 70)

# 准备特征。
feature_cols = ["ret_1d", "ret_5d", "ret_20d", "volatility", "volume_ratio"]
target_col = "target"

# 对真实金融数据按时间切分。按证券代码排列，保证各组内保留时间顺序。取最早 70% 训练、最后 30% 测试。
X_real = df[feature_cols].values
y_real = df[target_col].values

# 时间切分：避免在训练集和测试集混用未来与过去的观测。
n_train = int(len(X_real) * TRAIN_FRACTION)
X_train_real, X_test = X_real[:n_train], X_real[n_train:]
y_train_real, y_test = y_real[:n_train], y_real[n_train:]


# 合成数据可能存在解析问题。用 reindex 而非 [] 选择列，采样器未返回的列就会变成全空列，让后面的保护分支处理，避免此行直接抛出缺列错误。
def synthetic_training_set(frame):
    # 中文说明
    # 将生成器的一次原始抽样转换成 TSTR 分类器训练所需的 (X, y)。
    #
    # 统一写成一个函数，因为后文衡量跨抽样差异时，必须与前面的单次抽样使用完全相同的管线。若复制一套解析规则，二者可能悄悄变得不可比。
    """The (X, y) a TSTR classifier trains on, from one raw sample of the generator.

    One function because the spread below has to be measured over exactly the pipeline
    the single draw above uses; a second copy of the parsing rules would make the two
    incomparable without saying so.
    """
    synth_frame = frame.reindex(columns=[*feature_cols, target_col])
    synth_features = synth_frame[feature_cols].apply(pd.to_numeric, errors="coerce")
    synth_target = pd.to_numeric(synth_frame[target_col], errors="coerce")
    # 删除含 NaN 的行，并将目标转为二元变量。
    valid_mask = ~(synth_features.isna().any(axis=1) | synth_target.isna())
    return (
        synth_features[valid_mask].values,
        np.clip(np.round(synth_target[valid_mask].values), 0, 1).astype(int),
    )


X_synth, y_synth = synthetic_training_set(synthetic_df)

# 显示文字：真实训练样本：`{len(X_train_real)}`
print(f"\nReal training samples: {len(X_train_real)}")
# 显示文字：合成训练样本：`{len(X_synth)}`
print(f"Synthetic training samples: {len(X_synth)}")
# 显示文字：测试样本：`{len(X_test)}`
print(f"Test samples: {len(X_test)}")

# %% [markdown]
# <a id="train-and-compare-models"></a>
#
# ### 训练并比较模型
#
# 训练两个完全相同的梯度提升分类器，一个以真实数据训练（TRTR 基准），另一个以合成数据训练（TSTR），比较在真实测试集上的排序能力。标签为“极端涨跌”：`|fwd_ret_5d|` 超过**全样本**的第 90 百分位。因此正例虽是少数，但测试集有自己的正例率，未必为 10%，本次实际是 5%。即使每行都回答“否”，准确率也有 `1 - base_rate`，在这里为 0.95，却没有提供任何排序信息。因此在准确率旁同时输出正例基率，并用 AUC 之比作效用判定。无论发生率如何，AUC 都没有由多数类带来的准确率下限。


# %%
def tstr_utility_verdict(auc_trtr: float, auc_tstr: float) -> str:
    # 中文说明
    # 以模型的排序能力评价合成数据的效用，而不以准确率为依据。
    #
    # 少数类占比很低时，两个模型的准确率之比最容易接近 1.0 的情形，恰恰是用合成数据训练的模型已经退化为一律预测多数类。这正是效用判定要识别的问题。AUC 衡量的是策略实际依赖的排序能力。无论正例占比是多少，随机排序的 AUC 都是 0.5。
    #
    # 只要 TSTR AUC 小于或等于 0.5，就直接判为无效用，不再计算比值。如果模型对每一行都给出相同的预测概率，其 AUC 就恰好等于 0.5。这已经是模型退化为常数预测，并非难以判断的临界情形。若真实数据基准的 AUC 仅略高于 0.5，此时仍按比值判定，就会得出“高效用”的结论。
    """Score synthetic-data utility on ranking ability rather than on accuracy.

    Two accuracies on a small minority class divide to something near 1.0 most reliably
    when the synthetic-trained model has collapsed onto the majority class, which is the
    failure the verdict exists to catch. AUC measures the ranking the strategy would
    actually use, and 0.5 is chance whatever the prevalence.

    The refusal is at or below 0.5, not below it. A model that emits one constant
    probability for every row scores exactly 0.5 - that is the collapse itself, not a
    borderline case - and against a baseline barely above chance it would otherwise
    divide to a "HIGH utility" verdict.
    """
    level = tstr_utility_level(auc_trtr, auc_tstr)
    if level == "NONE":
        return (
            f"TSTR AUC {auc_tstr:.3f} is at or below chance: a classifier trained on the "
            "synthetic data ranks real test rows no better than a coin flip, so the synthetic "
            "data carries NO usable signal for model training."
        )
    if level == "NO BASELINE":
        return (
            f"TRTR AUC {auc_trtr:.3f} is at or below chance, so the real-data baseline ranks "
            "nothing and there is no utility for the synthetic data to preserve."
        )
    return (
        f"TSTR AUC ratio: {auc_tstr / auc_trtr:.1%} - GReaT synthetic data has {level} utility "
        "for model training."
    )


def tstr_utility_level(auc_trtr: float, auc_tstr: float) -> str:
    # 中文说明
    # 单独给出效用等级词，便于比较不同抽样的判定。
    #
    # 将等级从句子中分离，是为了让下面的跨抽样结果直接显示*判定本身*如何变化，而非只给出底层数值。若每次抽样只给一句话，读者就得自己推回各阈值才能发现等级变化。
    """The verdict word alone, so one draw's verdict can be compared against another's.

    Split out of the sentence because the spread below has to show that the *verdict*
    moves between draws and not only the number under it. A reader given one sentence
    per draw would have to re-derive the thresholds to see that.
    """
    if auc_tstr <= 0.5:
        return "NONE"
    if auc_trtr <= 0.5:
        return "NO BASELINE"
    ratio = auc_tstr / auc_trtr
    if ratio > 0.95:
        return "HIGH"
    if ratio > 0.85:
        return "MODERATE"
    return "LIMITED"


def tstr_level_tally(levels: list[str]) -> str:
    # 中文说明
    # 每种判定词只计一次，按它首次出现在各次抽样中的顺序列出。
    #
    # 用 ``dict.fromkeys`` 去重，不用 ``set``，因为集合不规定顺序。此行要让读者看到不同抽样之间判定如何变化。若按次数排序，占多数的等级就会遮住那一次异常判定。
    """Count each verdict word once, in the order the draws first earned it.

    Deduplicated with ``dict.fromkeys`` rather than ``set``: a set defines no order, and
    the point of the line is that the reader can see the verdict move from draw to draw.
    Ordering it by count would hide a single outlying draw behind the majority word.
    """
    return ", ".join(f"{level} x{levels.count(level)}" for level in dict.fromkeys(levels))


# %%
# 检查合成样本数是否足够，并确认其中包含两个类别。
synth_classes = np.unique(y_synth)
has_both_classes = len(synth_classes) >= 2
# 显示文字：合成数据出现的类别：`{synth_classes}`；是否含两类：`{has_both_classes}`
print(f"Synthetic classes present: {synth_classes}, both classes: {has_both_classes}")

# %%
# 在分支之前先绑定变量。若跳过该分支，后面的重复抽样单元就能说明缺少基准，而不会因引用尚未创建的变量而报错。
auc_trtr = None

if len(X_synth) > 10 and has_both_classes:
    # TRTR：用真实数据训练，在真实数据上测试（基准）。
    model_real = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
    model_real.fit(X_train_real, y_train_real)
    y_pred_trtr = model_real.predict(X_test)
    y_prob_trtr = model_real.predict_proba(X_test)[:, 1]

    # TSTR：用合成数据训练，在真实数据上测试。
    model_synth = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
    model_synth.fit(X_synth, y_synth)
    y_pred_tstr = model_synth.predict(X_test)
    y_prob_tstr = model_synth.predict_proba(X_test)[:, 1]

    # 评估指标。
    print(f"\n{'Metric':<20} {'TRTR (Real)':<15} {'TSTR (Synth)':<15}")
    print("-" * 50)

    acc_trtr = accuracy_score(y_test, y_pred_trtr)
    acc_tstr = accuracy_score(y_test, y_pred_tstr)
    print(f"{'Accuracy':<20} {acc_trtr:<15.3f} {acc_tstr:<15.3f}")

    # 输出测试集的正例比例，以便将上方准确率与一律回答“否”的得分对照。
    base_rate = float(np.mean(y_test))
    print(f"{'(positive base rate)':<20} {base_rate:<15.3f} {base_rate:<15.3f}")

    try:
        auc_trtr = roc_auc_score(y_test, y_prob_trtr)
        auc_tstr = roc_auc_score(y_test, y_prob_tstr)
        print(f"{'AUC-ROC':<20} {auc_trtr:<15.3f} {auc_tstr:<15.3f}")

        print(f"\n{tstr_utility_verdict(auc_trtr, auc_tstr)}")
    except ValueError as e:
        # 显示文字：AUC 计算错误：`{e}`
        print(f"AUC calculation error: {e}")
else:
    # 显示文字：有效合成样本不足，无法进行 TSTR 评估。
    print("\nInsufficient valid synthetic samples for TSTR evaluation.")
    if not has_both_classes:
        # 显示文字：合成数据中只有 `{len(synth_classes)}` 个类别：`{synth_classes}`
        print(f"Synthetic data has only {len(synth_classes)} class(es): {synth_classes}")
        # 显示文字：分类需要两类（0 和 1），请增加 n_generate。
        print("Need both classes (0 and 1) for classification - increase n_generate.")
    else:
        # 显示文字：微调极短时可能出现这种情况，可增加训练轮数。
        print("This can happen with very short training - increase epochs.")

# %% [markdown]
# <a id="the-single-auc-above-is-a-draw-not-a-measurement"></a>
#
# ### 上面的单个 AUC 来自一次抽样
#
# `great.sample()` 使用温度参数采样。一次 500 行的样本不能代表整个生成器，其 AUC 也不能直接视为方法本身的表现。早期版本用同一随机种子执行时，TSTR AUC 曾分别为 0.70、0.30、0.78。这个区间宽到既容纳“合成训练数据保留了下游效用”的判断，也容纳相反的判断。
#
# 上述三次执行无法复现，原因并非采样温度。加载器遍历不规定顺序的 `Series.unique`，又只按上百只 ETF 共用的时间戳排序，导致每次运行所取的真实样本都不同。把样本固定之后，`set_global_seeds(SEED)` 就足够了：同一机器连续两次运行，得到的五次抽样结果逐位相同，只有进度条打印的耗时字符串不同。因此下面的变异属于读者可以复现的生成器性质。
#
# 下方单元将两种变异分开：固定真实样本和已微调模型，只重复生成器的抽样 `TSTR_DRAWS` 次，所得差异仅反映抽样方差。若 `RETRAIN` 为 False 且已有磁盘检查点，拟合单元耗时不到两秒，笔记本的大部分运行时间花在抽样上。若没有现成检查点，则拟合主导耗时，抽样相对便宜。估计运行成本时要看属于哪种情形，还要考虑机器同时在做什么。2026-09-19 的三次执行都用了已有检查点，输出内容相同，耗时却分别为 1,603 秒、1,658 秒和 3,481 秒。最后一次还同时运行了多个案例笔记本。空闲机器上的单次耗时应理解为下限。
#
# `be_great` 在 `sample()` 上并未提供单次指定种子或生成器的参数，无法分别锁定每次抽样。能锁定抽样序列的是上方设置的全局 torch 随机种子，前提是所有上游环节也已确定。这里报告五次抽样，因为无论单个数字是否可复现，都不能区分多少表现来自方法、多少来自那一次偶然抽到的样本。


# %%
def tstr_auc_for_draw(frame):
    # 中文说明
    # 以一次合成抽样训练分类器，在真实测试集上计算 AUC。
    #
    # 若样本不能解析，或只包含一个类别，返回 ``None``。这是该次抽样的性质，下面会如实报告。若五次中有两次生成无法使用的样本，这本身就是结果的一部分。
    """AUC on the real test split for a classifier trained on one synthetic draw.

    ``None`` where the draw does not survive parsing or carries one class only. That is
    a property of the draw and is reported as such below, not skipped: a generator that
    returns an unusable sample two runs in five is part of the answer.
    """
    X_draw, y_draw = synthetic_training_set(frame)
    if len(X_draw) <= 10 or len(np.unique(y_draw)) < 2:
        return None
    model = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
    model.fit(X_draw, y_draw)
    try:
        return float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    except ValueError:
        # 上方的单次抽样单元已对同一个 `y_test` 的相同调用做了保护。若测试集只含一类，上面会打印“AUC 计算错误”，这里同样不应导致笔记本中止。当 N_SAMPLES 太小，而 N_GENERATE 仍达到上方门槛时，就可能出现这种情况。
        return None


# 第一次抽样已在上方生成，仅其余抽样需重新生成。
draw_frames = [synthetic_df]
for _ in range(max(TSTR_DRAWS - 1, 0)):
    draw_frames.append(
        great.sample(n_samples=CONFIG["n_generate"], max_length=500, guided_sampling=True)
    )
draw_aucs = [tstr_auc_for_draw(frame) for frame in draw_frames]

print("\n" + "=" * 70)
# 显示文字：`{len(draw_frames)}` 次合成抽样的 TSTR AUC（同一次微调、同一测试集划分）
print(f"TSTR AUC ACROSS {len(draw_frames)} SYNTHETIC DRAWS (one fine-tune, one test split)")
print("=" * 70)
for index, auc in enumerate(draw_aucs, start=1):
    if auc is None:
        # 显示文字：第 `{index}` 次抽样：样本不可用
        print(f"  draw {index}: unusable sample")
    elif auc_trtr is None:
        print(f"  draw {index}: {auc:.3f}")
    else:
        print(f"  draw {index}: {auc:.3f}  ({tstr_utility_level(auc_trtr, auc)})")

usable = [auc for auc in draw_aucs if auc is not None]
if usable:
    # 显示文字：中位数 `{float(np.median(usable)):.3f}`，范围 `{min(usable):.3f}` 至 `{max(usable):.3f}`，`{len(draw_aucs)}` 次中有 `{len(usable)}` 次可用
    print(
        f"\nmedian {float(np.median(usable)):.3f}, "
        f"range {min(usable):.3f} to {max(usable):.3f}, "
        f"{len(usable)} of {len(draw_aucs)} draws usable"
    )
    if auc_trtr is None:
        # 显示文字：上方未计算 TRTR 基准，因此无法按比值判定效用。
        print("\nNo TRTR baseline was computed above, so no ratio verdict is available.")
    else:
        levels = [tstr_utility_level(auc_trtr, auc) for auc in usable]
        # 显示文字：同一测试集上的 TRTR 基准：`{auc_trtr:.3f}`
        print(f"TRTR baseline on the same test split: {auc_trtr:.3f}")
        # 显示文字：`{len(usable)}` 次可用抽样得到的效用等级：
        print(
            f"\nVerdicts earned across the {len(usable)} usable draws: " + tstr_level_tally(levels)
        )
        # 显示文字：效用判定本身也随抽样而变。如果只报告中位数对应的等级，其他抽样会与之矛盾。因此笔记本报告结果的范围，书中对效用的表述也要结合这个范围来读。
        print(
            "The verdict is a draw too. Reporting the one the median earns would publish "
            "a reading the other draws contradict, so the notebook reports the spread and "
            "the book's sentence has to be read against it."
        )
else:
    # 显示文字：没有任何抽样产生可用训练集，因此无法衡量结果范围。
    print("\nNo draw produced a usable training set, so the spread cannot be measured.")

# %% [markdown]
# **观察**：解读结果时要看各次抽样所得 AUC 的范围，不能只看中位数。重复抽样可以看出，TSTR 结果在多大程度上反映方法本身，又在多大程度上取决于某一次抽到的样本。如果 AUC 的取值范围横跨 0.5，那么无论上面那次抽样的表现多好，都不能据此断言合成数据在这项任务中保留了下游效用。如果整个范围都高于 0.5，就可以得出这一结论。这里的范围确实横跨 0.5，而且各次抽样的结果都可以复现，说明这种波动是生成器本身的特性。两种做法有助于缩小这一范围：延长微调时间，以及每次抽样生成超过 500 行数据，让每个下游分类器都能用更大的训练集进行训练。

# %% [markdown]
# <a id="8-statistical-tests"></a>
#
# ## 8. 统计检验

# %%
print("\n" + "=" * 70)
print("STATISTICAL FIDELITY TESTS")
print("=" * 70)

for col in numerical_cols:
    if col in synthetic_df.columns:
        real_vals = df[col].dropna().values
        synth_vals = pd.to_numeric(synthetic_df[col], errors="coerce").dropna().values

        if len(synth_vals) > 10:
            # KS 检验。
            ks_stat, ks_pval = stats.ks_2samp(real_vals, synth_vals)
            print(f"\n{col}:")
            # 显示文字：KS 统计量：`{ks_stat:.4f}`（p 值：`{ks_pval:.4f}`）
            print(f"  KS statistic: {ks_stat:.4f} (p-value: {ks_pval:.4f})")

            # 均值差。
            mean_diff = abs(real_vals.mean() - synth_vals.mean())
            # 显示文字：均值差：`{mean_diff:.4f}`
            print(f"  Mean difference: {mean_diff:.4f}")

# %% [markdown]
# **解读**：KS 统计量是两条累积分布函数之间最大的差距，值越大，边际分布的拟合越差。阅读上方表格时，可以分特征组考察。
#
# 三个收益率特征的表现最差。直方图说明，合成收益大量堆积在零附近的窄峰，真实收益则更加分散。模型大致学会了收益围绕什么位置波动，却没学会其波动范围。尺度特征的 KS 表现较好，但也没有简单地匹配真实分布。合成波动率的峰值位置低于真实峰值。
#
# 类别列的偏差不在 KS 数值覆盖范围内：合成样本的方向标签几乎一边倒，真实数据近乎均衡；最强动量一组的生成数量也不足。上方已输出这两项结果。
#
# 下游分数看不出这些偏差。这次抽样的 TSTR AUC 为 0.764，TRTR 基准为 0.736，比例 103.8%。合成数据训练的分类器对真实测试集的排序甚至*略优于*使用真实数据训练的分类器。但这只是一次抽样。保持模型与测试集不变，重复五次抽样得到 0.764、0.720、0.495、0.681 和 0.750，分别使 HIGH（高）出现三次、MODERATE（中等）一次、NONE（无效用）一次。最先展示的恰是五次中的最高值。
#
# 值得记住的是，一个模型的下游分数可以看起来不错，甚至超过基准，同时底层分布依然错误，而且同一模型下一次抽样就可能跌回随机水平。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **关键在序列化。** GReaT 将表格行转换为自然语言句子，让预训练大模型在不预设分布形式的前提下学习混合类型特征的联合分布。
# 2. **处理混合类型是 GReaT 的相对优势。** GAN 通常需要为类别列设计单独的编码器，大语言模型通过序列化，可把连续数值和类别统一当作文本词元处理。
# 3. **TSTR 效用取决于训练预算。** 本笔记本用 2,000 行 ETF 数据微调 distilgpt2 共 50 轮。对应的 TSTR 准确率比值见上方评估单元。Borisov 等（2023）报告，更大的骨干模型和更长的微调可获得更高的 TSTR 比值。本例没有遍历轮数或模型规模。
# 4. **解析失败是主要故障。** 自回归生成器可能输出无法被列解析器接受的词元，短暂微调尤为常见，可表现为生成结果中的 NaN。
# 5. **边际分布保真度并不一致。** 尺度特征拟合较好，收益分布却被压缩到零附近。TSTR 评估能检验特征间依赖是否在下游任务中仍有用；即使边际分布不理想，TSTR 也可能看起来尚可。
#
# | 生成器 | 优点 | 局限 |
# |-----------|----------|----------|
# | GReaT（大语言模型） | 支持混合类型，无需预设分布 | 较慢、成本高 |
# | TimeGAN | 时间动态 | 仅连续数据 |
# | Tail-GAN | 侧重尾部风险 | 设置复杂 |
# | Copula | 快速、简单 | 需作分布假设 |
#
# **下一步**：参见 [`07_dp_gan`](07_dp_gan.ipynb)，为合成数据生成添加差分隐私保证。训练数据包含敏感记录时尤其重要。
#
# **书中内容**：第 5.7 节深入讨论序列化的原理，包括预训练所得的特征名称语义如何改善生成质量，以及 GReaT 与基于 GAN 的表格生成器（CTGAN、TVAE）有何异同。

# %%
# 保存合成数据，与其他生成器的做法一致。
output_dir = get_output_dir(5, "great")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "great_etf_features.parquet"
synthetic_df.to_parquet(output_path)
# 显示文字：GReaT 合成数据已保存至 `{output_path}`
print(f"\nSaved GReaT synthetic data to {output_path}")

# 显示文字：GReaT 笔记本完成！
print("\nGReaT notebook complete!")
