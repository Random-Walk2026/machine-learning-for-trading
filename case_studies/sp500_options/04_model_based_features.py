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
# <a id="sp-500-options-features-that-are-model-outputs"></a>
#
# # 标普 500 期权：以模型输出作为特征
#
# `03_financial_features` 写出的每一列都遵循观察数据前就已确定的规则，例如取一个窗口、计算差值，或在同一交易日内对各标的排名。本笔记本写入的四列不同：其中两列是*拟合后*的波动率模型对次日波动率的预测，另外两列衡量各项预测与期权市场为同一天定价时所隐含的波动率之间的差距。
#
# 两种模型都按日程重新拟合。先用截至某个交易日可获得的历史数据拟合，在随后一个月或一个季度内保持参数不变，再用届时可获得的历史数据重新拟合。生成任一特征值时，估计所用参数的数据都不包含该值所描述的交易日。
#
# 两种模型分别为：
#
# 1. **GJR-GARCH**：在这一方差递推模型中，每日方差由前一日方差和前一日收益平方加权决定。若前一日收益为负，则对该收益的平方另加权重。模型的五个参数通过极大似然法估计。
# 2. **随机波动率模型**：对数方差本身是无法直接观测的随机游走。模型唯一的自由参数是随机游走每步增量的标准差，用马尔可夫链蒙特卡洛法估计，再用粒子滤波器推断未观测到的每日波动率。
#
# **学习目标**。学完本笔记本后，你将能够：
#
# - 用某一时点可获得的历史数据拟合波动率模型，固定参数向后续日期逐日推进，再按日程重新拟合。对训练日和后续日期都这样处理，使生成各值时所用的参数均未利用该值所描述日期的数据。
# - 将一组候选值逐日向前推进，并根据每天的收益重新赋予权重，从而逐日估计模型无法直接观测的量。
# - 将模型预测波动率与期权市场隐含波动率之间的差值写成特征，并解释该特征取正值的含义。
# - 测量更换参数时拟合特征的变动幅度，据此判断采用这一重估频率是否有益。
# - 用实际交易结果检验特征在截面上的排序能力，并针对相邻仓位持有期重叠的情况校正检验。
#
# **读取内容**：通过加载器读取跨式组合报价面板和标的日线数据。从 [`03_financial_features`](03_financial_features.ipynb) 读取 `features/financial.parquet`，取得前滚划分所用的交易日历，并在 F 节将该文件中的特征列用作评估新列的参照。仅在 F 节从 [`02_labels`](02_labels.ipynb) 读取主标签。
#
# **写入内容**：`features/model_based.parquet`，每个日期、每个标的一行，另在同一目录写入一个小型 JSON 文件。文件没有 `fold` 列：各值拟合时使用哪些历史数据，由 `setup.yaml` 中的重估日程决定，与读取该值的是哪一折无关。
#
# **书中对应内容**：第 9 章第 9.3 节（波动率特征）
#
# **前置笔记本**：[`02_labels`](02_labels.ipynb)、[`03_financial_features`](03_financial_features.ipynb)

# %%
# 中文说明
# 标普 500 期权：来自 GJR-GARCH 及粒子滤波随机波动率模型的特征。
"""S&P 500 options: model-based features from GJR-GARCH and a particle-filtered SV model."""

import hashlib
import logging
from datetime import date, timedelta

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
import pytensor.tensor as pt
import yaml
from arch import arch_model
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.sp500_options._underlying_returns import reconcile_underlying_log_returns
from case_studies.utils.artifact_digest import read_digest, value_digest
from case_studies.utils.temporal import (
    garch11_conditional_volatility,
    refit_boundaries,
    walk_forward_feature,
    write_model_based,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_straddles
from utils.artifact_specs import resolve_label_buffer_unit
from utils.cv_splits import generate_cv_splits, load_evaluation_config
from utils.data_quality import top_entities
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, show_with_alt

apply_notebook_warning_policy()
logging.getLogger("pymc").setLevel(logging.ERROR)

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 七项设置决定本笔记本中随机波动率部分的计算量，每项都涉及精度与耗时的取舍。
#
# 马尔可夫链蒙特卡洛环节估计一个全市场共用的参数，因此无须对每个标的运行。它选取训练窗口内期权有报价的日期最多的十个标的，分别估计，再对十个估计值取平均。这一步的成本随标的池大小线性增长：每次重估拟合十个标的需要几分钟，拟合全部标的则需要数天。取十个估计值的均值也能避免由某一家公司的波动率决定该参数。每次拟合使用四条从不同起点启动的链，每条链丢弃采样器适应期间的前两千次抽样，保留接下来的两千次。之所以分开启动多条链，是因为它们得出一致结果才是采样器已收敛的唯一可靠证据。这里设定的目标接受率促使采样器采用较小而审慎的步长。该模型的随机游走参数化数值条件较差，采用采样器通常的设置会出现发散转移，即已知采样器未能正确完成的采样步。某个标的首次拟合未通过 C.2 节的收敛检查时，按重试设置进行第二次、耗时更长的拟合。
#
# 粒子滤波器沿每个标的的历史逐日向前推进一千个未观测波动率的候选值。这个数量决定滤波器能多精细地刻画状态。候选值太少，估计中就会出现与市场无关的噪声。
#
# 每次随机抽样都使用随机种子。C.2 节解释为何要将种子与标的代码组合使用。

# %% tags=["parameters"]
SEED = 42
SV_POOL_SIZE = 10  # 每次重新拟合用于估计波动率之波动参数的标的数量
SV_N_PARTICLES = 1000  # 粒子滤波器传递的候选波动率状态数
SV_DRAWS = 2000  # 每个标的保留的后验抽样次数
SV_TUNE = 2000  # 采样器适应期间丢弃的抽样次数
SV_CHAINS = 4  # 从不同起点独立启动的链数
SV_TARGET_ACCEPT = 0.99  # 用于控制步长的目标接受率；值越高，步长越小、越审慎
SV_RETRY_DRAWS = 4000  # 首次未通过收敛检查的标的所用的第二次尝试
SV_RETRY_TUNE = 4000
# 每隔多少个交易日重新估计 sigma_eta。`None` 表示沿用 setup.yaml，这是正式运行的做法。上方参数减小每次采样器运行的成本，此参数减少运行次数；本笔记本由按折执行三遍改为按日程重估后，真正增长的是后者。显式设置它的运行不属于正式运行，因为它不在 `notebook_provenance.PRODUCTION_SAFE_PARAMETERS` 中；不能把缩减版渲染标为正式结果。
SV_REFIT_EVERY_OVERRIDE = None
# 保留多少标的，优先保留观测次数最多者。0 表示正式运行，不缩减。前述参数降低单次采样成本，此参数缩减整个面板，这是冒烟测试真正需要的；否则即使标记为缩减运行，仍会对所有标的拟合 GARCH，预览成本将与完整运行相同。
MAX_SYMBOLS = 0

# %%
CASE_DIR = get_case_study_dir("sp500_options")
FEATURES_DIR = CASE_DIR / "features"
LABELS_DIR = CASE_DIR / "labels"

STRATEGY_ID = "sp500_options"
set_global_seeds(SEED)

# %% [markdown]
# <a id="what-the-models-read"></a>
#
# ### 模型读取什么
#
# 两个面板和一个特征文件。对于每个标的、每个日期，跨式组合面板提供一条收盘报价，对应期限最接近目标期限的平值跨式组合，其中包括根据两条期权腿反解出的隐含波动率。日线面板提供经拆股和股息调整的标的收盘价，两种模型都依据这些价格拟合。`financial.parquet` 提供前滚划分所用的交易日历，该日历必须与本案例其余部分使用的日历相同。F 节还以该文件中的特征列为参照来评估新增列。

# %%
prices = load_sp500_options_straddles()
features = pl.read_parquet(FEATURES_DIR / "financial.parquet")
if MAX_SYMBOLS > 0:
    # 缩减应基于真正进入模型的标的池，即跨式面板与特征矩阵的交集，不能只取单边。若只在跨式报价中取观测最多者，选出的是整个期权标的池的高频报价标的，缩减好的特征矩阵可能根本没有其中大多数的特征。在持续集成测试样本中，报价最多的 14 个跨式标的仅有 7 个属于阶段 03 写出的 22 个标的，低于 F 节截面 IC 要求的 10 个标的下限，结果是所有日期都被跳过，最后抛错。
    #
    # 使用 `top_entities` 并在平局时按名称排序，规则与 `05_evaluation` 相同，使缩减版 04 和 05 看到同一标的池。
    common = pl.Series(sorted(set(prices["symbol"].unique()) & set(features["symbol"].unique())))
    kept_symbols = top_entities(
        prices.filter(pl.col("symbol").is_in(common)), MAX_SYMBOLS, entity_col="symbol"
    )
    prices = prices.filter(pl.col("symbol").is_in(kept_symbols))
    features = features.filter(pl.col("symbol").is_in(kept_symbols))
    # 显示文字：缩减运行：同时具有报价和特征的 `{len(common)}` 个标的中保留 `{len(kept_symbols)}` 个
    print(
        f"Reduced run: {len(kept_symbols)} of {len(common)} symbols carrying both quotes and features"
    )
underlying = load_sp500_daily_bars(symbols=prices["symbol"].unique().sort().to_list())

# 显示文字：跨式组合报价：`{prices.height:,}` 行，`{prices['symbol'].n_unique()}` 个标的
print(f"Straddle quotes:  {prices.height:,} rows, {prices['symbol'].n_unique()} symbols")
# 显示文字：标的日线：`{underlying.height:,}` 行，`{underlying['symbol'].n_unique()}` 个标的
print(f"Underlying bars:  {underlying.height:,} rows, {underlying['symbol'].n_unique()} symbols")
# 显示文字：特征日历：`{features['timestamp'].n_unique():,}` 个交易日
print(f"Feature calendar: {features['timestamp'].n_unique():,} sessions")

# %% [markdown]
# <a id="the-walk-forward-split"></a>
#
# ### 前滚划分
#
# `generate_cv_splits` 将日历划分为各折。每折都有供参数估计的训练窗口和供评分的验证窗口，两者之间留足间隔，使最后一个训练日期开立的仓位早在验证开启前就已结束。这个间隔是 `setup.yaml` 声明的标签缓冲，根据本案例卖出的跨式合约距离到期的时长设定。留出窗口在同一文件中声明，没有任何验证折会伸进去。
#
# `hold_sessions` 表示该到期期限相当于多少个纽约证券交易所交易日。下方两处用到它：换算日度波动率的年化口径，以及确定 F 节标准误需回溯多远，以涵盖重叠仓位诱发的序列相关。

# %%
_setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
_eval = load_evaluation_config(STRATEGY_ID)
holdout_start = str(_eval["holdout_start"])
holdout_end = str(_eval["holdout_end"])
label_buffer = str(_setup["labels"]["buffer"])
# 明确缓冲的计量单位。`ret_to_expiry` 在特定到期日才实现，因此 `setup.yaml` 声明 `labels.buffer_unit: calendar`。`generate_cv_splits` 默认按交易日计。若调用方不传入声明的单位，便会悄悄生成与 `utils/modeling.py` 拟合所用边界不一致的划分。
label_buffer_unit = resolve_label_buffer_unit(STRATEGY_ID, str(_setup["labels"]["primary"]), _setup)
LABEL_HORIZON_TRADING_DAYS = int(_setup["features"]["hold_sessions"])
PERIODS_PER_YEAR = int(_eval["periods_per_year"])
# 重估日程声明在 setup.yaml 中。日程属于产物本身的定义，即使列名相同，不同日程也会生成不同的值。`05_evaluation` 及以后的笔记本读取同一文件，才能说明收到的究竟是什么。
_schedule = _setup["model_based"]
GARCH_BURNIN = int(_schedule["garch"]["burnin"])
GARCH_REFIT_EVERY = int(_schedule["garch"]["refit_every"])
SV_BURNIN = int(_schedule["stochastic_volatility"]["burnin"])
SV_REFIT_EVERY = int(SV_REFIT_EVERY_OVERRIDE or _schedule["stochastic_volatility"]["refit_every"])
SV_CALIBRATION_WINDOW = int(_schedule["stochastic_volatility"]["calibration_window"])
# 出于与日程相同的理由，从配置读取 GARCH 规范。`o=1` 是本案例相较共享 GARCH(1,1)-Normal 默认模型的明确偏离；setup.yaml 说明标的的哪种性质为此提供依据。
GARCH_KW = {k: _schedule["garch"][k] for k in ("mean", "vol", "p", "o", "q", "dist", "rescale")}
cv_folds = generate_cv_splits(
    features.select("timestamp"),
    case_study_id=STRATEGY_ID,
    label_buffer=label_buffer,
    buffer_unit=label_buffer_unit,
)
data_start = features["timestamp"].min()
holdout_train_end = (date.fromisoformat(holdout_start) - timedelta(days=1)).isoformat()

# 此处读取折只有一个目的：F 节在验证窗口对新列评分，这是折仍发挥作用的地方。C 至 E 节均不使用折，特征的训练来源由重估日程决定。这也是 `model_based.parquet` 不含折编号列的原因。
# 显示文字：训练与验证之间的标签缓冲：`{label_buffer}`（`{label_buffer_unit}`）
print(f"Label buffer between training and validation: {label_buffer} ({label_buffer_unit})")
# 显示文字：持有期：`{LABEL_HORIZON_TRADING_DAYS}` 个纽约证券交易所交易日
print(f"Holding period: {LABEL_HORIZON_TRADING_DAYS} NYSE sessions")
# 显示文字：GARCH：预热 `{GARCH_BURNIN}` 个交易日，每 `{GARCH_REFIT_EVERY}` 个交易日重估
print(f"\nGARCH: {GARCH_BURNIN}-session burn-in, refit every {GARCH_REFIT_EVERY}")
# 显示文字：SV：预热 `{SV_BURNIN}` 个交易日，每 `{SV_REFIT_EVERY}` 个交易日重估，使用最近 `{SV_CALIBRATION_WINDOW}` 个交易日校准
print(
    f"SV:    {SV_BURNIN}-session burn-in, refit every {SV_REFIT_EVERY}, "
    f"calibrated on the trailing {SV_CALIBRATION_WINDOW}"
)
# 显示文字：交叉验证折数，仅 F 节使用：`{len(cv_folds)}`
print(f"\nCross-validation folds, used by section F only: {len(cv_folds)}")
for fold in cv_folds:
    # 显示文字：折 `{fold['fold']}`：训练 `{fold['train_start'].date()}` 至 `{fold['train_end'].date()}`，验证 `{fold['val_start'].date()}` 至 `{fold['val_end'].date()}`
    print(
        f"  Fold {fold['fold']}: train {fold['train_start'].date()}..{fold['train_end'].date()}, "
        f"validation {fold['val_start'].date()}..{fold['val_end'].date()}"
    )
# 显示文字：留出期：`{holdout_start}` 至 `{holdout_end}`，期间不估计任何参数
print(f"  Holdout: {holdout_start}..{holdout_end}, no parameter estimated inside it")

# %% [markdown]
# 跨留出期写入特征有一个容易忽略的后果：若不另行处理，笔记本打印或绘制的均值、离散度、中位数等摘要也会使用这些行。任何从留出值计算的数字都等于已查看留出集。模型可以在那里写特征，本笔记本不能用其取值做分析。
#
# 界线在于数字是描述文件结构，还是描述值的内容。面板行数、标的数和日期范围属于结构，由加载器和折窗口决定；为了让读者理解全篇，可以完整展示。凡由观测值计算的量，例如均值、离散度、中位数、列缺失次数、分期统计，都要先通过这里定义的筛选。


# %%
HOLDOUT_START = date.fromisoformat(holdout_start)


def before_holdout(frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 返回日期严格早于留出期起点的行。
    """Return the rows dated before the holdout begins."""
    return frame.filter(pl.col("timestamp") < HOLDOUT_START)


# %% [markdown]
# <a id="the-universe-the-models-are-fitted-across"></a>
#
# ### 模型拟合覆盖的标的池
#
# 标的池规模并不恒定。标普 500 的成分会变化，期权会上下市，而某标的只有在某日确实存在接近目标期限的跨式报价时才出现。下方逐年列出交易日数、至少报价过一次的标的数、当日有报价标的数的中位数，以及覆盖最少的那个交易日有多少标的。
#
# 最后两项关系到 F 节的截面检验：秩相关的含金量取决于参与排名的标的数，而最稀疏交易日的覆盖要与检验所接受的最低门槛比较。面板本身延伸至留出年份，基于上文原因不展示该年的覆盖统计。

# %%
coverage_by_year = (
    before_holdout(prices)
    .group_by(["timestamp", pl.col("timestamp").dt.year().alias("year")])
    .agg(pl.col("symbol").n_unique().alias("quoted"))
    .group_by("year")
    .agg(
        pl.len().alias("sessions"),
        pl.col("quoted").median().round(0).cast(pl.Int64).alias("median_quoted_per_day"),
        pl.col("quoted").min().alias("thinnest_day"),
    )
    .join(
        before_holdout(prices)
        .group_by(pl.col("timestamp").dt.year().alias("year"))
        .agg(pl.col("symbol").n_unique().alias("symbols_in_year")),
        on="year",
    )
    .select("year", "sessions", "symbols_in_year", "median_quoted_per_day", "thinnest_day")
    .sort("year")
)
coverage_by_year


# %% [markdown]
# <a id="a-why-a-fitted-feature-is-different"></a>
#
# ## A. 为什么拟合产生的特征有所不同
#
# `03_financial_features` 中的特征是过去价格的函数。例如，3 月 3 日的二十一个交易日实现波动率只使用截至 3 月 3 日的二十一个交易日的收益。文件中的其他数据都无法影响它。
#
# 这里的特征既是过去价格的函数，*也是*从价格中估计出的参数的函数。因此，数据通过两条路径进入特征值，两条路径所用的数据都必须截止于该值所描述的交易日或更早。第一条是**条件信息集**，即计算特征值用了哪些观测；第二条是**参数**，即估计 theta 用了哪些观测。单看 3 月 3 日的条件波动率，用 2017–2021 年数据拟合参数算出的值，与用 2017–2019 年数据拟合参数算出的值看起来并无区别。前一种计算已经读入了未来四年的数据，后一种没有。
#
# 下方的递推封住了第一条泄漏路径，本笔记本一直都做到了这一点。此前敞开的是第二条路径。过去，每个交叉验证折用该折的整个训练窗口估计一次参数，再**从同一个训练窗口的起点**开始向前运行模型。因此，每个训练行使用的参数都利用了该行之后的数据。对一折中最早的那些行来说，这甚至包括未来数年的数据。相比之下，每个验证行所用的参数都只由该行以前的数据估计。模型训练时用的是这一列的一个版本，评分时用的却是另一个版本。代码没有报错，也无从报错，因为每一折内的各行彼此自洽，产物又没有记录参数估计窗口。
#
# <a id="b-the-refit-schedule"></a>
#
# ## B. 重新拟合日程
#
# 现在由日程决定何时重新拟合。每个区段先经历一段完全没有特征值的预热期，再用截至该时点的所有数据拟合。得到的参数用于随后一个月，不回填任何更早的交易日。到下一个重估时点，再用届时可得的全部数据拟合。因此，交易日 $t$ 的特征值所用的参数，均由截止于 $t$ 或更早的交易日数据估计。对每一个 $t$ 都是如此，训练行也不例外。
#
# 这样一来，文件无须按折反复生成。每个交易日只有**一个**条件波动率，`model_based.parquet` 中每个标的、每个交易日只有一行，没有 `fold` 列。以后无论哪一折选中该交易日，读到的都是同一个值。因此，模型跨折训练时，这一列的含义始终一致。
#
# 日程在 `setup.yaml` 的 `model_based:` 下声明，由本笔记本在开头读取，因为它是产物*自身定义*的一部分。按不同日程运行两次，即使列名相同，生成的特征列也不同。
#
# 下图用一条线说明这一点。横轴是日历中的各个交易日，纵轴是生成当日特征值的参数在估计时见到的最后一个交易日，由此可见参数有多新。阶梯线每逢重估便上升一级，在两次重估之间保持水平，并始终位于对角线下方。这表明没有哪个特征值使用了已经见过该日数据的拟合结果。右侧的水平段对应留出期：前滚过程停止重新估计，继续应用封存前最后一次拟合的参数。

# %%
_calendar = sorted(features["timestamp"].unique().to_list())
# `freeze_after` 是步进过程允许的最大拟合结束界限，采用**右端排除**，因此应传留出前交易日的总数，而非最后一日的索引。若传索引，便会错误禁止恰好看完所有留出前交易日、没有多看一天的那次拟合，冻结在更早一次估计上，白白丢弃最多一个月的有效历史。
FREEZE_AFTER = next(
    (i for i, session in enumerate(_calendar) if session >= HOLDOUT_START), len(_calendar)
)

_blocks = refit_boundaries(len(_calendar), GARCH_BURNIN, GARCH_REFIT_EVERY)
_steps = []
# 记录各区块首次使用新参数的交易日。不能计入所有输出日，也不能计入冻结区块的第一日。冻结区块沿用上一区块的参数，边界处没有变化；若将其算作重估，D 节测出的效应会被参数完全未动的日子稀释。
_refit_sessions: list = []
_frozen_fit_end = None
for _fit_end, _emit_end in _blocks:
    if _fit_end > FREEZE_AFTER:
        if _frozen_fit_end is None:
            continue
        _effective = _frozen_fit_end
    else:
        _effective = _fit_end
        _frozen_fit_end = _fit_end
        _refit_sessions.append(_calendar[_fit_end])
    for _i in range(_fit_end, _emit_end):
        _steps.append((_calendar[_i], _calendar[_effective - 1]))

# 用断言核实：生成某个值的参数最后见到的交易日，绝不晚于该值所描述的交易日。
assert _steps, "the refit schedule emits no session at all"
assert all(fit_end < session for session, fit_end in _steps), (
    "a session is described by parameters that had already seen it"
)
# 显示文字：日历交易日数：`{len(_calendar):,}`
print(f"Calendar sessions: {len(_calendar):,}")
# 显示文字：预热期，各段均无特征值：`{GARCH_BURNIN}`
print(f"  Burn-in, no value on any segment: {GARCH_BURNIN}")
# 显示文字：任何参数估计所用的最后一个交易日：`{_calendar[FREEZE_AFTER - 1]}`
print(f"  Last session any parameter is fitted on: {_calendar[FREEZE_AFTER - 1]}")
# 显示文字：留出期前重估次数：`{sum((1 for (f, _) in _blocks if f <= (FREEZE_AFTER or 0)))}`
print(f"  Refits before the holdout: {sum(1 for f, _ in _blocks if f <= (FREEZE_AFTER or 0))}")
# 显示文字：输出交易日数：`{len(_steps):,}`
print(f"  Sessions emitted: {len(_steps):,}")
# 这里是全日历日程。实际每段根据自身的观测重新拟合，所以晚于面板起点上市的标的，首次重估日期会不同。上图画日历日程，D 节则按各段分类。
# 显示文字：完整交易日历上的重估次数：`{len(_refit_sessions):,}`
print(f"  Refits on the full calendar: {len(_refit_sessions):,}")

# %%
fig, ax = plt.subplots(figsize=(11, 3.6))
_x = [session for session, _ in _steps]
_y = [fit_end for _, fit_end in _steps]
# 显示文字：交易日本身
ax.plot(_x, _x, color=COLORS["neutral"], linestyle=":", linewidth=1.0, label="the session itself")
# 显示文字：参数见到的最后一个交易日
ax.step(
    _x,
    _y,
    where="post",
    color=COLORS["blue"],
    linewidth=1.2,
    label="last session the parameters saw",
)
ax.axvline(HOLDOUT_START, color=COLORS["negative"], linestyle="--", linewidth=1.2)
# 显示文字：特征值所描述的交易日
# 显示文字：其参数见到的最后一个交易日
ax.set(xlabel="Session the value is for", ylabel="Last session its parameters saw")
ax.legend(loc="upper left", frameon=False, fontsize=8)
# 显示文字：生成每个值的参数均在其所描述交易日以前停止估计
# 显示文字：GARCH 日程：预热 `{GARCH_BURNIN}` 个交易日，每 `{GARCH_REFIT_EVERY}` 个交易日重估。红线标记 `{holdout_start}` 开始的留出期，之后停止重估
add_message_title(
    ax,
    "Every value's parameters stop before the session it describes",
    subtitle=(
        f"GARCH schedule: {GARCH_BURNIN}-session burn-in, refit every {GARCH_REFIT_EVERY}. "
        f"The red rule marks the holdout at {holdout_start}, past which the walk stops refitting"
    ),
)
# 显示文字：折线图横轴为特征值所描述的交易日，纵轴为其参数估计所用的最后交易日。点状对角线表示两日相同。蓝色阶梯线全程低于对角线，每月重估时上升，其间保持平坦。两线纵向间距即参数年龄，始终非负。红色竖虚线标记留出开始，自此直到样本末端，阶梯不再上升，说明留出期内未重新估计任何参数。
show_with_alt(
    fig,
    "Line chart whose horizontal axis is the session a feature value is for and whose vertical "
    "axis is the last session the parameters behind that value were estimated from. A dotted "
    "diagonal marks where the two would be equal. A blue staircase runs below that diagonal for "
    "the whole sample, stepping up at each monthly refit and flat in between, so the vertical "
    "gap between the two lines is the age of the parameters and is never negative. A dashed red "
    "vertical rule marks the start of the holdout, after which the staircase stops rising and "
    "runs flat to the end, showing that no parameter is re-estimated once the holdout opens.",
)

# %% [markdown]
# 有意将特征写到整个留出期，因为后续须在留出期给模型评分，而波动率列若未定义则无法评分。安全性来自图中的水平段：生成这些值的参数均在封存前拟合，红线右侧没有观测进入参数拟合。

# %% [markdown]
# <a id="the-returns-both-models-read"></a>
#
# ### 两种模型读取的收益
#
# 两种模型均以标的每日对数收益拟合，并先乘以一百，使典型交易日的数值接近一而不是很小的小数。在这个尺度上优化器和采样器都更稳定，写入前再撤销缩放。
#
# 股票代码不等于公司。退市后代码可能分配给他人，公司也可能重组后沿用原代码，因此加载器赋予**证券身份标识**，即 `sec_id` 列。代码背后的价格序列改变，身份随之改变。跨越身份变化计算的收益只是代码重分配造成的假象，没有任何投资者实际经历这段变动，故须剔除。下方每个模型每次只在一个**（股票代码，证券身份）**上拟合，收益、参数和滤波后的波动率状态一概不跨越身份边界。为简便，下文称这样的标识对为一个*区段*。
#
# 一个区段至少要有一百条收益观测，才值得拟合任一模型。

# %%
reconciled_returns = reconcile_underlying_log_returns(underlying)
identity_boundaries = reconciled_returns.filter(pl.col("identity_boundary"))

returns_df = (
    reconciled_returns.with_columns((pl.col("clean_log_return") * 100).alias("log_ret_pct"))
    .filter(pl.col("log_ret_pct").is_not_null())
    .select(["timestamp", "symbol", "sec_id", "log_ret_pct"])
)

# 显示文字：收益：`{returns_df.height:,}` 行，`{returns_df['symbol'].n_unique()}` 个标的
print(f"Returns: {returns_df.height:,} rows, {returns_df['symbol'].n_unique()} symbols")
# 显示文字：已剔除跨越证券身份变化的收益：`{identity_boundaries.height:,}`
print(f"Returns spanning a security identity change, dropped: {identity_boundaries.height:,}")

# %%
segment_returns: dict[tuple[str, int], pd.Series] = {}
for segment in returns_df.partition_by(["symbol", "sec_id"], maintain_order=True):
    symbol = segment["symbol"].item(0)
    sec_id = int(segment["sec_id"].item(0))
    segment_pd = segment.sort("timestamp").to_pandas().set_index("timestamp")
    if len(segment_pd) >= 100:
        segment_returns[(symbol, sec_id)] = segment_pd["log_ret_pct"]

# 显示文字：至少有 100 条收益观测的区段：`{len(segment_returns)}` 个，涉及 `{len({key[0] for key in segment_returns})}` 个标的
print(
    f"Segments with at least 100 returns: {len(segment_returns)} "
    f"across {len({key[0] for key in segment_returns})} symbols"
)

# %% [markdown]
# <a id="c-one-section-per-model"></a>
#
# ## C. 分模型说明
#
# ### C.1 GJR-GARCH
#
# GARCH 把今日方差写成昨日方差及昨日收益平方的加权和。GJR 变体（Glosten、Jagannathan 和 Runkle，1993）加入了仅在昨日收益为负时生效的一项：
#
# $$h_t = \omega + \alpha \varepsilon_{t-1}^2 + \gamma \varepsilon_{t-1}^2 \mathbf{1}[\varepsilon_{t-1} < 0] + \beta h_{t-1}$$
#
# 之所以需要额外项，是因为相同幅度的下跌比上涨更能推高后续波动。这正是股票指数期权定价围绕的不对称性，也解释了为何对称 GARCH 会在卖出波动率仓位正在亏损时低估波动。
#
# 每次重估用当时可得收益，通过极大似然法估计四个方差参数和一个常数均值。随后固定参数逐日向前递推，每日只读前一日方差和收益平方，直到下次重估替换参数。每个区段每二十一个交易日用当时全部可得历史重估，从不使用延伸至待描述日期以后的窗口。
#
# 递推使用 `garch11_conditional_volatility`，不交给拟合程序库本身。这里有一种很难靠普通代码审查发现的泄漏：将拟合结果交回 `arch`，要求它过滤更长的序列，它会根据新传入序列的残差重算用于截断方差路径的界限。由于新序列已含后续日期，截断范围就会依赖未来。这里的缩放尺度、起始值、截断界限等全部递推输入都只从训练收益推导，再显式传入。


# %% [markdown]
# 现在看拟合本身。方差递推的极大似然优化较困难，优化器有时未收敛便会停止。这时从停止位置重新启动并收紧容差，既保留第一次尝试的进展，又使第二次可复现。仍不收敛的区段记录后排除，不采用其结果。


# %%
def fit_garch_with_retry(train_returns: pd.Series):
    # 中文说明
    # 先拟合一次 GJR-GARCH，若优化器未收敛，按确定性规则重试。
    """Fit GJR-GARCH once, then retry a nonconverged optimizer deterministically."""
    model = arch_model(train_returns, **GARCH_KW)
    result = model.fit(disp="off", show_warning=False)
    retried = result.convergence_flag != 0
    if retried:
        result = model.fit(
            starting_values=result.params.to_numpy(),
            disp="off",
            show_warning=False,
            tol=1e-9,
            options={"maxiter": 2_000, "ftol": 1e-9},
        )
    return result, retried


# %%
def summarize_garch_fit(result, train_returns: pd.Series, retried: bool) -> dict:
    # 中文说明
    # 为一次优化器结果创建完整诊断记录。
    """Create one complete diagnostic record for an optimizer result."""
    persistence = (
        result.params.get("alpha[1]", 0)
        + result.params.get("beta[1]", 0)
        + result.params.get("gamma[1]", 0) / 2
    )
    return {
        "converged": result.convergence_flag == 0,
        "retried": retried,
        "convergence_flag": int(result.convergence_flag),
        "persistence": float(persistence),
        "log_likelihood": float(result.loglikelihood),
        "fit_start": train_returns.index.min(),
        "fit_end": train_returns.index.max(),
        "n_fit": len(train_returns),
        "error_type": None,
        "error_message": None,
    }


# %% [markdown]
# 这就是本节开头所说的单元。递推还需要三个容易忽略的非参数量：拟合库选用的缩放尺度、没有更早历史可供计算时方差序列的初始值，以及截断方差所用的上下界。此处三者都只根据训练残差推导，再原样向前传递，确保前向滤波所依据的标定仅来自训练窗口。


# %%
def training_garch_filter_state(result, train_returns: pd.Series) -> tuple[float, float, tuple]:
    # 中文说明
    # 仅用训练数据推导缩放尺度、初始条件及静态截断界限。
    """Derive scale, initialization, and static bounds from training data only."""
    fit_scale = float(result.model.scale)
    mu = float(result.params.get("mu", result.params.get("Const", 0.0)))
    train_residuals = train_returns.to_numpy(dtype=float) * fit_scale - mu
    backcast = float(result.model.volatility.backcast(train_residuals))
    train_bounds = result.model.volatility.variance_bounds(train_residuals)
    static_bounds = (
        float(train_bounds[:, 0].min()),
        float(train_bounds[:, 1].max()),
    )
    return fit_scale, backcast, static_bounds


# %%
def failed_garch_diagnostic(train_returns: pd.Series, retried: bool, exc: Exception) -> dict:
    # 中文说明
    # 为符合拟合条件但报错的尝试创建诊断记录，确保它仍计入分母。
    """Create a denominator-preserving diagnostic for an eligible errored fit."""
    return {
        "converged": False,
        "retried": retried,
        "convergence_flag": None,
        "persistence": None,
        "log_likelihood": None,
        "fit_start": train_returns.index.min(),
        "fit_end": train_returns.index.max(),
        "n_fit": len(train_returns),
        "error_type": type(exc).__name__,
        "error_message": str(exc),
    }


# %% [markdown]
# 上方四个环节组合成一次完整的前滚过程。`walk_forward_feature` 先经过预热，再利用第一次重估前的全部历史拟合，输出随后一个月的值；到下一次重估，再使用届时可用的全部历史，直至区段结束。`fit` 接收训练前缀，返回五个参数及递推所需的三个非参数量；`apply` 接收拟合对象和截至当前的收益前缀，对其滤波，但只保留当前区块的输出行。
#
# 两处设计保证时间上的因果顺序。估计窗口不断扩展，所以拟合所见的最后一个观测位于区段的 `len(train) - 1` 索引。下方诊断将这一点记作 `fit_end`，B 节通过断言核实它不会晚于所描述的交易日。`freeze_after` 又让参数重估止于留出开启前的最后交易日。留出仍有特征值，但由留出前最后一次拟合的参数生成；即使周围的递推只向前，若系数曾利用留出期交易日重新估计，仍属在留出集上估计参数。
#
# 优化器未收敛的区块保持为空，不用上月参数填补，同时记入统计。在抛出拒绝前先写记录，使该区块中退出的区段仍保留在分母里。


# %%
class GarchBlockRejected(RuntimeError):
    # 中文说明
    # 当优化器结果不能用于输出区块时抛出此异常。
    """Raised for an optimizer result that must not be used to emit a block."""


def garch_walk_segment(
    ret_series: pd.Series,
    burnin: int,
    refit_every: int,
    freeze_after: int | None,
) -> tuple[pd.Series, list[dict]]:
    # 中文说明
    # 按重估日程对一个区段进行滤波，返回特征值以及每次拟合各自对应的一条记录。
    """Filter one segment on the refit schedule, returning values and one record per fit."""
    diagnostics: list[dict] = []
    observations = ret_series.to_numpy(dtype=float).reshape(-1, 1)

    def fit(train: np.ndarray) -> dict:
        # 前滚估计采用扩展窗口，训练前缀始终从该区段的第一条收益开始，长度等于拟合可见的最后交易日索引加一。
        train_returns = ret_series.iloc[: len(train)]
        try:
            result, retried = fit_garch_with_retry(train_returns)
        except Exception as exc:
            # 再次抛错前先记录，使优化器出错的区块仍进入分母。`walk_forward_feature` 会让该区块保持空值，直到下个边界再重新拟合。
            failure = failed_garch_diagnostic(train_returns, False, exc)
            failure["emit_start"] = ret_series.index[len(train)]
            diagnostics.append(failure)
            raise
        record = summarize_garch_fit(result, train_returns, retried)
        # 本次拟合第一次适用的交易日。前滚日程基于区段自身的观测，所以它并非 `calendar[fit_end]`。开始较晚或缺少部分日历交易日的区段，其重估日期与其他区段不同。因此 D 节按各个区段自身的这个日期识别变动。
        record["emit_start"] = ret_series.index[len(train)]
        if not record["converged"]:
            diagnostics.append(record)
            raise GarchBlockRejected(f"optimizer flag {record['convergence_flag']}")
        fit_scale, backcast, static_bounds = training_garch_filter_state(result, train_returns)
        record.update(
            {
                "fit_scale": fit_scale,
                "backcast": backcast,
                "variance_lower_bound": static_bounds[0],
                "variance_upper_bound": static_bounds[1],
            }
        )
        diagnostics.append(record)
        return {
            "mu": float(result.params.get("mu", result.params.get("Const", 0.0))),
            "omega": float(result.params["omega"]),
            "alpha": float(result.params["alpha[1]"]),
            "gamma": float(result.params["gamma[1]"]),
            "beta": float(result.params["beta[1]"]),
            "scale": fit_scale,
            "backcast": backcast,
            "bounds": static_bounds,
        }

    def apply(model: dict, prefix: np.ndarray) -> np.ndarray:
        # `arch` 在缩放后的收益上估计，因此 mu、omega 和截断界限都采用缩放后的单位，递推也必须在同一尺度上运行。再除以原缩放因子，将波动率还原为百分数，最后年化。
        scale = model["scale"]
        sigma = (
            garch11_conditional_volatility(
                prefix[:, 0] * scale,
                mu=model["mu"],
                omega=model["omega"],
                alpha=model["alpha"],
                gamma=model["gamma"],
                beta=model["beta"],
                backcast=model["backcast"],
                bounds=model["bounds"],
            )
            / scale
        )
        return (sigma / 100 * np.sqrt(PERIODS_PER_YEAR)).reshape(-1, 1)

    values = walk_forward_feature(
        observations,
        timestamps=ret_series.index.to_numpy(),
        burnin=burnin,
        refit_every=refit_every,
        fit=fit,
        apply=apply,
        n_features=1,
        window=None,
        freeze_after=freeze_after,
        on_fit_error="skip",
    )
    return pd.Series(values[:, 0], index=ret_series.index), diagnostics


# %% [markdown]
# 每个区段只对自己的完整历史执行一次前滚，不再反复按折运行。每个交易日只对应一项条件波动率，由该日以前最后拟合的参数生成。后来任何验证折选到这一天，读到的都是同一值。
#
# 若整个区段比预热期还短，不产生特征值，但应计数。这描述的是区段的数据条件。例如某股票到面板结束前十八个月才上市，其交易生涯中的大部分时段都不够拟合波动率模型。下方覆盖报告会展示这一点。


# %%
def count_before(index: pd.Index, boundary: pd.Timestamp) -> int:
    # 中文说明
    # 计算严格早于 *boundary* 的条目数。
    #
    # 这就是 ``walk_forward_feature`` 的 ``freeze_after`` 所需输入：准许使用的最大右开拟合终点，使封存前最后一次估计能覆盖全部封存前交易日，又不会看到任何之后的数据。
    """How many entries fall strictly before *boundary*.

    This is what ``walk_forward_feature`` wants for ``freeze_after``: the largest exclusive
    fit end it may use, so that the last estimate before the seal is fitted on every session
    before it and on no session after.
    """
    return int(index.searchsorted(boundary, side="left"))


# %%
garch_results = []
garch_diagnostics = []
garch_short = 0

for (symbol, sec_id), ret_series in segment_returns.items():
    freeze_after = count_before(ret_series.index, pd.Timestamp(HOLDOUT_START))
    cond_vol, segment_diagnostics = garch_walk_segment(
        ret_series,
        burnin=GARCH_BURNIN,
        refit_every=GARCH_REFIT_EVERY,
        freeze_after=freeze_after,
    )
    for record in segment_diagnostics:
        garch_diagnostics.append({"symbol": symbol, "sec_id": sec_id, **record})
    emitted = cond_vol.dropna()
    if emitted.empty:
        garch_short += 1
        continue
    garch_results.append(
        pl.DataFrame(
            {
                "timestamp": emitted.index.values,
                "symbol": symbol,
                "sec_id": sec_id,
                "garch_cond_vol": emitted.values,
            }
        )
    )

# 显示文字：输出了 GARCH 值的区段：`{len(garch_results)}`／`{len(segment_returns)}`
print(f"Segments emitting a GARCH value: {len(garch_results)} of {len(segment_returns)}")
# 显示文字：始终未达到 `{GARCH_BURNIN}` 个交易日预热要求的区段：`{garch_short}`
print(f"  Segments that never clear the {GARCH_BURNIN}-session burn-in: {garch_short}")
# 显示文字：所有区段和重估时点合计尝试拟合次数：`{len(garch_diagnostics):,}`
print(f"  Fits attempted across every segment and refit: {len(garch_diagnostics):,}")


# %%
def validate_segment_feature_panel(frame: pl.DataFrame, value_col: str) -> None:
    # 中文说明
    # 核验证券身份来源、输出键唯一性及数值覆盖情况。
    """Validate identity provenance, output uniqueness, and numeric coverage."""
    if frame.is_empty():
        raise RuntimeError(f"No {value_col} features were generated")

    key_cols = ["timestamp", "symbol"]
    duplicate_keys = int(frame.select(key_cols).is_duplicated().sum())
    if duplicate_keys:
        raise RuntimeError(f"{value_col} contains {duplicate_keys} duplicate output keys")

    identity_cols = ["timestamp", "symbol", "sec_id"]
    valid_identities = returns_df.select(identity_cols).unique()
    unknown_identities = (
        frame.select(identity_cols).unique().join(valid_identities, on=identity_cols, how="anti")
    )
    if not unknown_identities.is_empty():
        raise RuntimeError(
            f"{value_col} contains {unknown_identities.height} rows outside its security segment"
        )

    invalid_values = frame.filter(pl.col(value_col).is_null() | ~pl.col(value_col).is_finite())
    if not invalid_values.is_empty():
        raise RuntimeError(f"{value_col} contains {invalid_values.height} invalid values")

    # 显示文字：覆盖核查：`{frame.select(['symbol', 'sec_id']).unique().height}` 个区段，`{frame['symbol'].n_unique()}` 个标的，输出键唯一
    print(
        f"  Coverage guard: {frame.select(['symbol', 'sec_id']).unique().height} "
        f"segments, {frame['symbol'].n_unique()} symbols, unique output keys"
    )


# %%
if not garch_results:
    raise RuntimeError("No GARCH fit produced a feature panel")
garch_df = pl.concat(garch_results).with_columns(pl.col("timestamp").cast(pl.Date))
validate_segment_feature_panel(garch_df, "garch_cond_vol")
# 显示文字：GARCH 面板：`{garch_df.height:,}` 行，`{garch_df['symbol'].n_unique()}` 个标的
print(f"\nGARCH panel: {garch_df.height:,} rows, {garch_df['symbol'].n_unique()} symbols")
# 显示文字：日期范围：`{garch_df['timestamp'].min()}` 至 `{garch_df['timestamp'].max()}`
print(f"  Date range: {garch_df['timestamp'].min()} to {garch_df['timestamp'].max()}")
# 显示文字：留出期前平均年化条件波动率：`{before_holdout(garch_df)['garch_cond_vol'].mean():.4f}`
print(
    "  Mean annualized conditional volatility before the holdout: "
    f"{before_holdout(garch_df)['garch_cond_vol'].mean():.4f}"
)

# %% [markdown]
# <a id="what-the-burn-in-costs-this-panel"></a>
#
# #### 预热期使本面板损失多少覆盖
#
# 预热是有代价的，在本案例中尤其明显。日历包含 1,238 个交易日，但只有当标的存在接近目标期限的跨式报价时才会出现，因此区段长度中位数远短于完整日历，最短区段甚至不足预热期。总收益记录从未达到 252 条的区段完全不产生 GARCH 值；很晚才达标的，只在其后续存续时段产生数值。
#
# 使用该列之前应先看下面两个数字：有多少区段完成预热，以及在标的实际发生交易的日子中多少比例有值。与其他测量相同，两者均只用留出期前资料。第二个比例如果很低，说明这种形状的面板限制了逐标的波动率拟合的覆盖，不能靠调小参数粉饰。252 已是足以让 GJR 递推杠杆项还有资料可估的最短预热期。

# %%
_eligible = before_holdout(returns_df).select(["timestamp", "symbol", "sec_id"])
_covered = before_holdout(garch_df).select(["timestamp", "symbol", "sec_id"])
_segment_lengths = (
    _eligible.group_by(["symbol", "sec_id"]).agg(pl.len().alias("n")).sort("n", descending=True)
)
coverage = {
    "segments_eligible": _segment_lengths.height,
    "segments_with_a_value": _covered.select(["symbol", "sec_id"]).unique().height,
    "rows_eligible": _eligible.height,
    "rows_with_a_value": _covered.height,
    "median_segment_sessions": int(_segment_lengths["n"].median()),
    "p10_segment_sessions": int(_segment_lengths["n"].quantile(0.10)),
}
# 显示文字：完成 `{GARCH_BURNIN}` 个交易日预热的区段：`{coverage['segments_with_a_value']}`／`{coverage['segments_eligible']}`（`{coverage['segments_with_a_value'] / coverage['segments_eligible']:.1%}`）
print(
    f"Segments clearing the {GARCH_BURNIN}-session burn-in: "
    f"{coverage['segments_with_a_value']} of {coverage['segments_eligible']} "
    f"({coverage['segments_with_a_value'] / coverage['segments_eligible']:.1%})"
)
# 显示文字：具有 GARCH 值的交易日记录：`{coverage['rows_with_a_value']:,}`／`{coverage['rows_eligible']:,}`（`{coverage['rows_with_a_value'] / coverage['rows_eligible']:.1%}`）
print(
    f"Sessions carrying a GARCH value: {coverage['rows_with_a_value']:,} of "
    f"{coverage['rows_eligible']:,} ({coverage['rows_with_a_value'] / coverage['rows_eligible']:.1%})"
)
# 显示文字：留出期前区段长度：中位数 `{coverage['median_segment_sessions']}` 个交易日，第十百分位 `{coverage['p10_segment_sessions']}`
print(
    f"Segment length before the holdout: median {coverage['median_segment_sessions']} sessions, "
    f"tenth percentile {coverage['p10_segment_sessions']}"
)

# %% [markdown]
# <a id="figure-f2-one-series-per-symbol-and-where-it-starts"></a>
#
# ### 图 F2：每个标的一条序列，以及它从哪里开始
#
# 旧设计中每折一条线：若两折覆盖同一天，同一标的就有两个条件波动率，是同一批收益经两组不同参数计算而成。两线垂直距离正是现在已消除的问题的大小。如今只有一个值，因而只有一条线。
#
# 现在值得绘制的是起点。将历史最长的标的与处在区段长度中位数的标的放在同一坐标系比较：前者在预热结束不久便开始输出，几乎贯穿样本；后者开始晚得多，较能代表截面中大部分标的。竖点线标记任何区段理论上最早可能有值的交易日。
#
# 两条线都在留出期前结束。程序虽继续写值，下方图表及摘要均不读取封存部分。

# %%
_drawn = before_holdout(garch_df)
_lengths = _drawn.group_by("symbol").len().sort(["len", "symbol"], descending=[True, False])
_longest = _lengths["symbol"][0]
_median = _lengths["symbol"][_lengths.height // 2]
fig, ax = plt.subplots(figsize=(11, 3.6))
for _symbol, _color in ((_longest, COLORS["blue"]), (_median, COLORS["copper"])):
    _path = _drawn.filter(pl.col("symbol") == _symbol).sort("timestamp")
    ax.plot(
        _path["timestamp"].to_list(),
        _path["garch_cond_vol"].to_list(),
        color=_color,
        linewidth=1.0,
        label=f"{_symbol} ({_path.height} sessions)",
    )
ax.axvline(_calendar[GARCH_BURNIN], color=COLORS["neutral"], linestyle=":", linewidth=0.9)
ax.axvline(HOLDOUT_START, color=COLORS["negative"], linestyle="--", linewidth=1.2)
# 显示文字：日期
# 显示文字：年化条件波动率
ax.set(xlabel="Date", ylabel="Annualized conditional volatility")
ax.legend(loc="upper left", frameon=False, fontsize=8)
# 显示文字：每个交易日仅有一个值，而大多数标的仅在样本的部分时段有值
# 显示文字：最长区段与中位长度区段的比较。点线标出任何区段可能首次产生数值的最早交易日，红线标出 `{holdout_start}` 开始的留出期
add_message_title(
    ax,
    "One value per session, and most symbols get one for only part of the sample",
    subtitle=(
        "The longest segment against the median one. The dotted rule is the earliest session any "
        f"segment can carry a value; the red rule marks the holdout at {holdout_start}"
    ),
)
# 显示文字：折线图按日期展示两个标的的年化条件波动率，分别取历史最长与长度居中的标的。每个标的仅画一条连续曲线，而不按折分开，因为现在每个交易日恰有一个值。长序列在标示预热结束的竖点线后不久开始，贯穿图幅；中位长度序列晚得多，只覆盖右侧，更能代表大部分截面。两线都有尖峰，长时间处于 0.2 附近，偶尔急升至 1.0 以上，最大几次集中在 2020 年 3 月。红色虚线标记留出开始，两条曲线都不跨越该线。
show_with_alt(
    fig,
    "Line chart of annualized conditional volatility against date for two symbols, the one with "
    "the longest history and the one at the median length. Each symbol is drawn as a single "
    "continuous line rather than one line per fold, because every session now carries exactly "
    "one value. The longer series begins shortly after a dotted vertical rule marking the end of "
    "the burn-in and runs the width of the chart; the median-length series begins much later and "
    "covers only the right-hand part of it, which is the shape most of the cross-section has. "
    "Both are spiky, sitting near 0.2 for long stretches with sharp excursions above 1.0, the "
    "largest clustered around March 2020. A dashed red rule marks the holdout, which neither "
    "line crosses.",
)

# %% [markdown]
# <a id="c2-stochastic-volatility"></a>
#
# ### C.2 随机波动率
#
# 在 GARCH 中，给定昨日状态与收益，今日方差由递推式确定。随机波动率模型放松了这一点：对数方差按自身的随机游走演变，不能直接观察，收益则围绕这一潜在状态随机产生。
#
# $$h_{t} = h_{t-1} + \eta_t, \quad \eta_t \sim \mathcal{N}(0, \sigma_\eta^2)$$
# $$r_t \sim \mathcal{N}(0, \exp(h_t))$$
#
# 唯一自由参数 $\sigma_\eta$ 控制波动率水平从一天到下一天可以漂移多远。取值小时波动率变化缓慢，取值大时则可为单日大幅收益而跳跃。
#
# 模型比 GARCH 更费计算有两重原因，也决定了下方实现。每个不可观测的 $h_t$ 都须积分消去，似然无闭式解，因此通过马尔可夫链蒙特卡洛从后验中抽样估计 $\sigma_\eta$。给定 $\sigma_\eta$ 后，要恢复每日的 $h_t$ 还需第二种算法，即粒子滤波器：逐日传播一组候选状态，再按当天收益调整各自权重。
#
# 估计与应用的划分遵守和 GARCH 相同的纪律。$\sigma_\eta$ 描述股票波动率的一般行为，并非某一家公司的特性，因此在每次重估时从小规模标的池估一次，随后在该次重估负责的交易日内过滤每个区段时保持固定。
#
# <a id="which-symbols-the-parameter-is-estimated-on"></a>
#
# #### 用哪些标的估计参数
#
# 按*校准窗口内部*的期权报价覆盖选择标的池，即截至重估日的一年中，具有跨式报价的日期最多的标的。不能根据全样本覆盖率来选，那恰好属于本笔记本要防的泄漏：哪些标的后来一直有流动性，是未来才知道的事实。


# %%
def option_coverage_in_window(
    option_panel: pl.DataFrame,
    identity_panel: pl.DataFrame,
    start_date: date,
    end_date: date,
) -> pl.DataFrame:
    # 中文说明
    # 计算一个训练窗口内每个证券身份有期权报价的日期数。
    """Count observed option dates per identity inside one training window."""
    in_training = pl.col("timestamp").is_between(start_date, end_date, closed="both")
    return (
        option_panel.filter(in_training)
        .select(["timestamp", "symbol"])
        .unique()
        .join(
            identity_panel.select(["timestamp", "symbol", "sec_id"]).unique(),
            on=["timestamp", "symbol"],
            how="inner",
        )
        .group_by(["symbol", "sec_id"])
        .agg(pl.len().alias("n_option_days"))
    )


# %%
def return_coverage_in_window(
    return_panel: pl.DataFrame, start_date: date, end_date: date
) -> pl.DataFrame:
    # 中文说明
    # 计算一个训练窗口内每个证券身份符合要求的收益观测数。
    """Count eligible return observations per identity inside a training window."""
    return (
        return_panel.filter(pl.col("timestamp").is_between(start_date, end_date, closed="both"))
        .group_by(["symbol", "sec_id"])
        .agg(pl.len().alias("n_return_days"))
        .filter(pl.col("n_return_days") >= 252)
    )


# %%
def select_sv_pool(
    option_panel: pl.DataFrame,
    identity_panel: pl.DataFrame,
    return_panel: pl.DataFrame,
    train_start: date,
    train_end: date,
    pool_size: int,
) -> list[tuple[str, int]]:
    # 中文说明
    # 按训练窗口内的期权报价覆盖和收益资格选择区段。
    """Select segments by training-window option coverage and return eligibility."""
    start_date, end_date = pd.Timestamp(train_start).date(), pd.Timestamp(train_end).date()
    option_coverage = option_coverage_in_window(option_panel, identity_panel, start_date, end_date)
    return_coverage = return_coverage_in_window(return_panel, start_date, end_date)
    selected = (
        option_coverage.join(return_coverage, on=["symbol", "sec_id"], how="inner")
        .sort(
            ["n_option_days", "n_return_days", "symbol", "sec_id"],
            descending=[True, True, False, False],
        )
        .head(pool_size)
    )
    if selected.height < pool_size:
        raise RuntimeError(
            f"Only {selected.height} security segments have 252 training observations"
        )
    return [(row["symbol"], int(row["sec_id"])) for row in selected.iter_rows(named=True)]


# %% [markdown]
# 采样器和滤波器都需要随机数。最直观的做法是在循环中按顺序推进同一生成器，但这会使每个区段的结果取决于它之前跑过多少区段。标的池增加一个代码，循环中随后每个标的的滤波路径都会改变，而这些变化在代码 diff 中均不可见。按各区段自身身份推导随机流种子即可消除依赖：无论同批还跑了哪些标的，它的随机数都相同。


# %%
def stable_segment_seed(base_seed: int, namespace: str, symbol: str, sec_id: int) -> int:
    # 中文说明
    # 由模型和证券身份生成稳定的 32 位无符号种子。
    """Derive a stable unsigned 32-bit seed from model and security identity."""
    payload = f"{base_seed}|{namespace}|{symbol}|{sec_id}".encode()
    return int.from_bytes(hashlib.blake2s(payload, digest_size=4).digest(), "big")


# %% [markdown]
# <a id="estimating-the-parameter"></a>
#
# #### 估计参数
#
# 池中每个标的提供校准窗口内的收益，采样器返回 $\sigma_\eta$ 的后验分布，而非点估计。滤波器使用的估计值是各标的后验均值的等权平均。因此，即使某个标的在第二次较长的尝试中产生了更多抽样值，其权重也与首次尝试即收敛的标的相同。
#
# 蒙特卡洛采样器即使尚未收敛，也能返回看似正常的抽样值。以下四项检查决定是否采用某个标的的后验。如果延长采样重试一次后仍未通过检查，笔记本就会停止运行，不会悄悄剔除该标的。
#
# - **R-hat** 比较链间方差与链内方差。当各链探索同一分布时，其值为 1。下方的检查会拒绝明显高于 1 的结果。
# - **有效样本量**分别在后验分布的主体和尾部计算。相邻抽样值彼此相关，因此两千次抽样提供的信息少于两千次独立抽样。只有有效样本量至少相当于四百次独立抽样，才采信后验均值。
# - **发散次数**记录采样器的积分器已知出错的步数。只要出现一次发散，就意味着后验分布中有一部分区域从未被访问。
# - **触及最大树深的次数**记录采样器在走完一条轨迹之前就用尽允许步数的情况。这会使已经取得的样本缺乏代表性。


# %%
def fit_sv_calibration_symbol(
    train_returns: np.ndarray,
    n_draws: int,
    n_tune: int,
    n_chains: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, float]]:
    # 中文说明
    # 为一个证券区段抽取 SV 校准参数后验，并计算诊断指标。
    """Sample one security segment's SV calibration posterior and diagnostics."""
    with pm.Model():
        sigma_eta = pm.Exponential("sigma_eta", lam=2)
        h0 = pm.Normal("h0", mu=0, sigma=1)
        innovations = pm.Normal("innovations", mu=0, sigma=1, shape=len(train_returns) - 1)
        h = pm.Deterministic(
            "h",
            pt.concatenate([h0[None], h0 + sigma_eta * pt.cumsum(innovations)]),
        )
        volatility = pm.Deterministic("volatility", pm.math.exp(h / 2))
        pm.Normal("obs", mu=0, sigma=volatility, observed=train_returns)
        trace = pm.sample(
            n_draws,
            tune=n_tune,
            chains=n_chains,
            cores=n_chains,
            progressbar=False,
            random_seed=seed,
            target_accept=SV_TARGET_ACCEPT,
        )

    return trace.posterior["sigma_eta"].values.flatten(), summarize_sv_trace(trace)


# %%
def summarize_sv_trace(trace) -> dict[str, float]:
    # 中文说明
    # 从一份候选采样轨迹提取所有必须通过的诊断指标。
    """Extract every hard-gate diagnostic from one accepted trace candidate."""
    sample_stats = trace.sample_stats
    if "reached_max_treedepth" in sample_stats:
        max_treedepth_hits = int(sample_stats["reached_max_treedepth"].values.sum())
    else:
        max_treedepth_hits = int((sample_stats["tree_depth"].values >= 10).sum())
    return {
        "rhat": float(az.rhat(trace, var_names=["sigma_eta"], method="rank")["sigma_eta"].item()),
        "ess_bulk": float(
            az.ess(trace, var_names=["sigma_eta"], method="bulk")["sigma_eta"].item()
        ),
        "ess_tail": float(
            az.ess(trace, var_names=["sigma_eta"], method="tail")["sigma_eta"].item()
        ),
        "divergences": int(sample_stats["diverging"].values.sum()),
        "max_treedepth_hits": max_treedepth_hits,
    }


# %%
def sv_diagnostics_pass(diagnostics: dict[str, float]) -> bool:
    # 中文说明
    # 返回一个 SV 后验是否通过全部硬性校准检查。
    """Return whether one SV posterior clears every hard calibration gate."""
    return bool(
        diagnostics["rhat"] <= 1.01
        and diagnostics["ess_bulk"] >= 400
        and diagnostics["ess_tail"] >= 400
        and diagnostics["divergences"] == 0
        and diagnostics["max_treedepth_hits"] == 0
    )


# %%
def run_sv_calibration_attempt(
    train_data: pd.Series,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    attempt: int,
) -> tuple[np.ndarray | None, dict[str, float] | None, dict]:
    # 中文说明
    # 执行一次 SV 校准尝试并保存失败证据。
    """Run one SV calibration attempt and retain failure evidence."""
    try:
        pool, diagnostics = fit_sv_calibration_symbol(
            train_data.to_numpy(), draws, tune, chains, seed
        )
        return pool, diagnostics, {"attempt": attempt, "draws": draws, "tune": tune, **diagnostics}
    except Exception as exc:
        record = {
            "attempt": attempt,
            "draws": draws,
            "tune": tune,
            "error": f"{type(exc).__name__}: {exc}",
        }
        return None, None, record


# %%
def accepted_sv_calibration(
    symbol: str,
    train_data: pd.Series,
    n_draws: int,
    n_tune: int,
    n_chains: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, float], list[dict]]:
    # 中文说明
    # 允许重试一次，只有所有 SV 诊断通过才继续。
    """Retry once and fail closed unless every SV diagnostic passes."""
    pool, diagnostics, first = run_sv_calibration_attempt(
        train_data, n_draws, n_tune, n_chains, seed, 1
    )
    attempts = [first]
    if pool is None or diagnostics is None or not sv_diagnostics_pass(diagnostics):
        # 显示文字：`{symbol}`：SV 首次检查失败；以 `{SV_RETRY_TUNE:,}` 次调适加 `{SV_RETRY_DRAWS:,}` 次正式抽样重试
        print(
            f"    {symbol}: initial SV gate failed; retrying with "
            f"{SV_RETRY_TUNE:,} tune + {SV_RETRY_DRAWS:,} draws"
        )
        pool, diagnostics, retry = run_sv_calibration_attempt(
            train_data, SV_RETRY_DRAWS, SV_RETRY_TUNE, n_chains, seed, 2
        )
        attempts.append(retry)
    if pool is None or diagnostics is None:
        raise RuntimeError(f"SV retry failed for {symbol}: {attempts}")
    if not sv_diagnostics_pass(diagnostics):
        raise RuntimeError(f"SV convergence gate failed after retry for {symbol}: {attempts}")
    return pool, diagnostics, attempts


# %%
def sv_training_window(
    segment_returns: dict[tuple[str, int], pd.Series],
    segment_key: tuple[str, int],
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    calibration_window: int,
) -> pd.Series:
    # 中文说明
    # 返回一个区段在拟合期内末尾的校准窗口。
    """Return one segment's trailing calibration window inside the fit window."""
    if segment_key not in segment_returns:
        raise RuntimeError(f"Missing returns for SV calibration segment {segment_key}")
    returns = segment_returns[segment_key]
    train_data = returns[(returns.index >= train_start) & (returns.index <= train_end)].tail(
        calibration_window
    )
    if len(train_data) < calibration_window:
        raise RuntimeError(
            f"SV calibration segment {segment_key} has only {len(train_data)} training observations"
        )
    return train_data


# %%
def sv_calibration_diagnostic(
    symbol: str,
    sec_id: int,
    train_data: pd.Series,
    pool: np.ndarray,
    diagnostics: dict[str, float],
    attempts: list[dict],
) -> dict:
    # 中文说明
    # 记录一项通过检查的区段校准及其完整审计轨迹。
    """Record one accepted segment calibration with its complete audit trail."""
    segment_mean = float(np.mean(pool))
    return {
        "symbol": symbol,
        "sec_id": sec_id,
        "fit_start": train_data.index.min(),
        "fit_end": train_data.index.max(),
        "n_fit": len(train_data),
        "sigma_eta": segment_mean,
        "retried": len(attempts) == 2,
        "attempts": attempts,
        **diagnostics,
    }


# %% [markdown]
# 调用方同时传入估计窗口的起止点。如果默认取截止日期之前的全部资料，就会悄悄把滚动校准窗口变成扩展窗口，改变参数估计根据和重估成本，却无法从某个单独数值上看出发生过这种变更。


# %%
def calibrate_sigma_eta(
    pool_segments: list[tuple[str, int]],
    segment_returns: dict[tuple[str, int], pd.Series],
    train_start: date,
    train_end: date,
    calibration_window: int,
    n_draws: int = 500,
    n_tune: int = 300,
    n_chains: int = 2,
) -> tuple[float, list[dict]]:
    # 中文说明
    # 在一个训练窗口内按区段等权估计 sigma_eta。
    """Estimate equal-segment-weighted sigma_eta in one training window."""
    diagnostics = []
    train_start_ts = pd.Timestamp(train_start)
    train_end_ts = pd.Timestamp(train_end)
    calibration_namespace = f"calibration:{train_start_ts.date()}:{train_end_ts.date()}"
    for symbol, sec_id in pool_segments:
        segment_key = (symbol, sec_id)
        train_data = sv_training_window(
            segment_returns, segment_key, train_start_ts, train_end_ts, calibration_window
        )
        seed = stable_segment_seed(SEED, calibration_namespace, symbol, sec_id)
        pool, diag, attempts = accepted_sv_calibration(
            symbol, train_data, n_draws, n_tune, n_chains, seed
        )
        record = sv_calibration_diagnostic(symbol, sec_id, train_data, pool, diag, attempts)
        diagnostics.append(record)
        # 显示文字：`{symbol}`：sigma_eta=`{record['sigma_eta']:.4f}`，R-hat=`{diag['rhat']:.4f}`，主体 ESS=`{diag['ess_bulk']:.0f}`，尾部 ESS=`{diag['ess_tail']:.0f}`，发散次数=`{diag['divergences']}`，尝试次数=`{len(attempts)}`
        print(
            f"    {symbol}: sigma_eta={record['sigma_eta']:.4f}, "
            f"R-hat={diag['rhat']:.4f}, bulk ESS={diag['ess_bulk']:.0f}, "
            f"tail ESS={diag['ess_tail']:.0f}, divergences={diag['divergences']}, "
            f"attempts={len(attempts)}"
        )
    if not diagnostics:
        raise RuntimeError("All SV calibration fits failed")
    pooled = float(np.mean([record["sigma_eta"] for record in diagnostics]))
    # 显示文字：合并的 sigma_eta：`{pooled:.4f}`（`{len(diagnostics)}` 个成功区段）
    print(f"  Pooled sigma_eta: {pooled:.4f} ({len(diagnostics)} successful segments)")
    return pooled, diagnostics


# %% [markdown]
# <a id="recovering-the-daily-volatility"></a>
#
# #### 恢复每日波动率
#
# 固定 $\sigma_\eta$ 后，滤波器沿一个区段的收益逐日运行，维护一千个潜在对数方差的候选值。每一天依次做三件事：按各候选使当日观测收益出现的可能性评分；根据评分重采样，使善于解释当日收益的候选在新群体中出现得更多；再让每个候选沿随机游走前进一步。
#
# 写入的是使用当日收益评分**之前**候选波动率的平均值，即以截至昨天的收益为条件的期望。它与 GARCH 条件方差使用相同的信息集，因此两列可比，也保证策略在当天作决策时就能使用该值。


# %%
def particle_filter_sv(
    returns: np.ndarray,
    sigma_eta: float,
    n_particles: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    # 中文说明
    # 使用截至 t-1 的信息返回年化的一步前瞻波动率。
    """Return annualized one-step-ahead volatility using information through t-1."""
    rng = np.random.default_rng(seed)
    T = len(returns)
    particles = rng.normal(0, 1, size=n_particles)
    predicted_vol = np.empty(T)
    for t in range(T):
        # 一步前瞻预测：E[exp(h_t/2) | r_{1:t-1}]
        # （在观察 r_t 之前，粒子表示预测分布）
        predicted_vol[t] = np.mean(np.exp(particles / 2))

        log_w = -0.5 * particles - 0.5 * returns[t] ** 2 * np.exp(-particles)
        log_w -= log_w.max()
        w = np.exp(log_w)
        w_sum = w.sum()
        if w_sum == 0:
            w[:] = 1.0 / n_particles
        else:
            w /= w_sum

        cumsum = np.cumsum(w)
        positions = (rng.random() + np.arange(n_particles)) / n_particles
        indices = np.searchsorted(cumsum, positions).clip(0, n_particles - 1)
        particles = particles[indices]

        particles += rng.normal(0, sigma_eta, size=n_particles)
    return predicted_vol / 100 * np.sqrt(PERIODS_PER_YEAR)


# %% [markdown]
# <a id="the-same-schedule-as-garch-at-a-quarter-of-the-cadence"></a>
#
# #### 沿用 GARCH 的重估日程机制，频率为其四分之一
#
# 译注：原文标题写作“四分之一”。按下文所述，GARCH 每月重估一次，SV 每季度重估一次，后者的重估频率实际为前者的三分之一。
#
# $\sigma_\eta$ 是各标的共享的参数，无须针对每个区段分别前滚估计。在主交易日历的每个重估日，从截至该日拥有最多期权报价日期的一组标的估计一次参数。随后对每个区段做滤波时，各交易日均采用当时有效的估计值。
#
# 这里每季度重估一次，GARCH 每月重估一次，原因在于计算成本。每次重估都要对池中每个标的运行四条采样链，而且采样器要为每条观测维护一个潜在状态。若改为月度重估，计算成本将增至三倍，而所估计的仅是一个描述不同股票波动率共同演变特征的标量。校准窗口取过去一年，与采样器此前使用的历史长度相同。这是本笔记本中唯一采用滚动估计窗口的地方。若采用扩展窗口，为估计同一个标量，最后一次重估的成本将是第一次的五倍。
#
# `refit_boundaries` 执行的日程计算与 `walk_forward_feature` 为 GARCH 在内部执行的计算相同。这里直接调用它，因为拟合的是共享参数，拟合对象并非随后应用该参数的某一条序列。


# %%
def sigma_eta_schedule(
    calendar: list[date],
    burnin: int,
    refit_every: int,
    calibration_window: int,
    freeze_after: int | None,
) -> list[dict]:
    # 中文说明
    # 在每次重估时估计 sigma_eta，并记录各估计适用的交易日。
    """Estimate sigma_eta at each refit, and say which sessions each estimate speaks for."""
    schedule: list[dict] = []
    frozen: float | None = None
    frozen_from: date | None = None
    for fit_end, emit_end in refit_boundaries(len(calendar), burnin, refit_every):
        fit_end_date = calendar[fit_end - 1]
        if freeze_after is not None and fit_end > freeze_after:
            if frozen is None:
                continue
            schedule.append(
                {
                    "fit_end": frozen_from,
                    "emit_start": calendar[fit_end],
                    "emit_end": calendar[emit_end - 1],
                    "sigma_eta": frozen,
                    "pool_symbols": None,
                    "retried": None,
                    "frozen": True,
                }
            )
            continue
        window_start = calendar[max(0, fit_end - calibration_window)]
        pool = select_sv_pool(
            prices, reconciled_returns, returns_df, window_start, fit_end_date, SV_POOL_SIZE
        )
        # 显示文字：--- 截至 `{fit_end_date}` 的 sigma_eta：校准池含 `{len(pool)}` 个标的 ---
        print(f"\n--- sigma_eta through {fit_end_date}: {len(pool)} pool symbols ---")
        estimate, records = calibrate_sigma_eta(
            pool,
            segment_returns,
            window_start,
            fit_end_date,
            calibration_window=calibration_window,
            n_draws=SV_DRAWS,
            n_tune=SV_TUNE,
            n_chains=SV_CHAINS,
        )
        frozen, frozen_from = estimate, fit_end_date
        schedule.append(
            {
                "fit_end": fit_end_date,
                "emit_start": calendar[fit_end],
                "emit_end": calendar[emit_end - 1],
                "sigma_eta": estimate,
                "pool_symbols": len(pool),
                "retried": sum(record["retried"] for record in records),
                "frozen": False,
            }
        )
    return schedule


# %% [markdown]
# 有了日程，就对所有区段按区块滤波。每次从区段第一条可用收益开始，而非从区块起点开始，因为粒子群需要先观察一段历史才能集中到有用的状态区域。最终每个区块只保留自身日期的输出，之前的预运行部分不保存。
#
# 每个区块都从区段首条收益重新滤波，使某交易日的值只取决于在同一 $\sigma_\eta$ 下读入的自身历史，避免把不同参数下的路径拼接起来。种子由区段身份推导，共用前缀使用相同随机流，只有后续延伸的部分会变化。


# %%
def filter_sv_segment(
    ret_series: pd.Series,
    schedule: list[dict],
    symbol: str,
    sec_id: int,
) -> pd.Series:
    # 中文说明
    # 对一个区段运行粒子滤波，每个区块使用其所含交易日当时有效的 sigma_eta。
    """Particle-filter one segment, each block under the sigma_eta current on its sessions."""
    values = pd.Series(np.nan, index=ret_series.index, dtype=float)
    for block in schedule:
        emit_start, emit_end = pd.Timestamp(block["emit_start"]), pd.Timestamp(block["emit_end"])
        prefix = ret_series[ret_series.index <= emit_end]
        if prefix.empty:
            continue
        path = particle_filter_sv(
            prefix.to_numpy(dtype=float),
            block["sigma_eta"],
            SV_N_PARTICLES,
            seed=stable_segment_seed(SEED, "sv-walk", symbol, sec_id),
        )
        block_rows = (prefix.index >= emit_start) & (prefix.index <= emit_end)
        values.loc[prefix.index[block_rows]] = path[block_rows]
    return values


# %%
sv_schedule = sigma_eta_schedule(
    _calendar,
    burnin=SV_BURNIN,
    refit_every=SV_REFIT_EVERY,
    calibration_window=SV_CALIBRATION_WINDOW,
    freeze_after=FREEZE_AFTER,
)
sv_calibration = pl.DataFrame(sv_schedule)
assert all(block["fit_end"] < block["emit_start"] for block in sv_schedule), (
    "a sigma_eta estimate speaks for a session it was fitted on"
)
# 显示文字：sigma_eta 重估：实际估计 `{sum((not b['frozen'] for b in sv_schedule))}` 次，留出期沿用 `{sum((b['frozen'] for b in sv_schedule))}` 个区块
print(
    f"\nsigma_eta refits: {sum(not b['frozen'] for b in sv_schedule)} estimated, "
    f"{sum(b['frozen'] for b in sv_schedule)} carried across the holdout"
)

# %%
sv_results = []
sv_short = 0
for (symbol, sec_id), ret_series in segment_returns.items():
    filtered = filter_sv_segment(ret_series, sv_schedule, symbol, sec_id).dropna()
    if filtered.empty:
        sv_short += 1
        continue
    sv_results.append(
        pl.DataFrame(
            {
                "timestamp": filtered.index.values,
                "symbol": symbol,
                "sec_id": sec_id,
                "sv_vol": filtered.values,
            }
        )
    )
# 显示文字：产生 SV 值的区段：`{len(sv_results)}`／`{len(segment_returns)}`
print(f"Segments emitting an SV value: {len(sv_results)} of {len(segment_returns)}")
# 显示文字：没有任何区块覆盖的区段：`{sv_short}`
print(f"  Segments no block reaches: {sv_short}")

# %%
if not sv_results:
    raise RuntimeError("No stochastic-volatility filter produced a feature panel")
sv_df = pl.concat(sv_results).with_columns(pl.col("timestamp").cast(pl.Date))
validate_segment_feature_panel(sv_df, "sv_vol")
# 显示文字：SV 面板：`{sv_df.height:,}` 行，`{sv_df['symbol'].n_unique()}` 个标的
print(f"\nSV panel: {sv_df.height:,} rows, {sv_df['symbol'].n_unique()} symbols")
# 显示文字：留出期前年化波动率均值：`{before_holdout(sv_df)['sv_vol'].mean():.4f}`
print(
    f"  Mean annualized volatility before the holdout: {before_holdout(sv_df)['sv_vol'].mean():.4f}"
)

# %% [markdown]
# <a id="d-fit-stability-across-refits"></a>
#
# ## D. 各次重估之间的拟合稳定性
#
# 只有估计确实发生变化，按月重估的成本才值得。但变化也是一种风险：如果前后两次拟合结果剧烈摆动，同一列会在一折之内改变含义。相比旧版只在折间变化，这更加糟糕，也更难发现。
#
# 以下按由间接到直接的顺序看三项结果。首先，优化器多常收敛，它限制整段分析能覆盖多少面板。其次，拟合参数在重估间是否变化。最后，也是最关键的，参数被替换时实际输出的特征值是否跳动；知道第二项并不能回答第三项。

# %%
garch_fits = pl.DataFrame(garch_diagnostics).with_columns(
    pl.col("fit_end").cast(pl.Date), pl.col("emit_start").cast(pl.Date)
)
fit_summary = (
    garch_fits.group_by(pl.col("fit_end").dt.year().alias("year"))
    .agg(
        pl.len().alias("fits_attempted"),
        pl.col("converged").sum().alias("converged"),
        pl.col("retried").sum().alias("retried"),
        pl.col("persistence").median().alias("median_persistence"),
        pl.col("n_fit").median().cast(pl.Int64).alias("median_window_sessions"),
    )
    .sort("year")
)
fit_summary

# %% [markdown]
# <a id="figure-f3-do-the-fitted-parameters-move-as-the-window-grows"></a>
#
# ### 图 F3：估计窗口变长时，拟合参数会改变吗？
#
# 值得观察的 GARCH 参数组合是**持续性** $\alpha + \gamma/2 + \beta$，即今天方差中延续到明天的部分。持续性越低，波动冲击消退越快；趋近于一时冲击越来越持久，达到一时便不再衰减，模型隐含的有限长期方差也不再存在。虚线标出这一边界。
#
# 每个重估日历年画一个箱体，涵盖该年各个成功收敛区段的持续性估计。窗口不断扩展，后期重估使用的历史比早期更长，其中包含更多不同的波动状态；同一组参数只能以提高持续性来吸收这些差异。这是日程的性质，不能直接归于年份本身。因此上表在持续性中位数旁同时列出窗口长度中位数。

# %%
_persist = garch_fits.filter(pl.col("converged") & pl.col("persistence").is_not_null())
_years = sorted(_persist.filter(pl.col("fit_end") < HOLDOUT_START)["fit_end"].dt.year().unique())
_samples = [
    _persist.filter(pl.col("fit_end").dt.year() == y)["persistence"].to_list() for y in _years
]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.boxplot(_samples, tick_labels=[str(y) for y in _years], showfliers=False)
ax.axhline(1.0, color=COLORS["negative"], linestyle="--", linewidth=1)
# 显示文字：进行重估的年份
# 显示文字：持续性 $\alpha + \gamma/2 + \beta$
ax.set(xlabel="Year the refit was made in", ylabel=r"Persistence $\alpha + \gamma/2 + \beta$")
# 显示文字：估计窗口越长，持续性越高，其分布也越集中
# 显示文字：留出期前各收敛区段的 GARCH 持续性估计，各重估年份一个箱体；超过虚线意味着冲击不再衰减
add_message_title(
    ax,
    "A longer estimation window raises persistence and narrows its spread",
    subtitle=(
        "Fitted GARCH persistence per converged segment, one box per year of refits, before the "
        "holdout. Above the dashed line a shock would never decay"
    ),
)
# 显示文字：箱线图显示拟合的 GARCH 持续性，即 alpha 加 gamma 的一半再加 beta。留出期前每个有重估的日历年各一箱。各箱均处在较高位置，中位数从百分之八十几的高段到百分之九十几的高段；扩展窗口变长后，最晚年份的分布比最早年份更集中。红色虚线在 1.0，表示波动冲击不再衰减的边界，每一年上须都触及该线。
show_with_alt(
    fig,
    "Box plot of fitted GARCH persistence, alpha plus gamma over two plus beta, with one box per "
    "calendar year in which refits were made, covering the years before the holdout. The boxes "
    "sit high on the scale with medians in the upper eighties to upper nineties, and the spread "
    "narrows from the earliest year to the latest as the expanding estimation window lengthens. "
    "A dashed red line at 1.0 marks where a volatility shock would never decay; the upper "
    "whiskers reach it in every year.",
)

# %% [markdown]
# 旧设计能比较不同折对同一天给出的两个值。现在每天只有一个值，须换个方式问同一问题：计算区段在参数替换日的条件波动率跳动，再与区块内部普通单日变动比较。若重估没有带来变化，前者不应大于后者。
#
# 这个问题问得更直接。旧设计将同一天、两组参数得到的值相减，最多只能用作折身份可能影响多大的上界。这里测量的差异实际存在于文件中：读者使用这列时，在这个交易日确会看到这一步跳动。

# %%
# 按各区段自己的交易日判断。`garch_walk_segment` 依据各区段自身观测排期；上市较晚或欠缺部分交易日的区段，重估日期与其他区段不同。若用统一日历分类，会把普通变动算作重估，也会漏掉真正的重估。只标记收敛的拟合，因为被拒区块没有输出，也就没有变动可分类。
_refit_marks = (
    garch_fits.filter(pl.col("converged"))
    .select(
        "symbol",
        "sec_id",
        pl.col("emit_start").cast(pl.Date).alias("timestamp"),
        pl.lit(True).alias("is_refit_session"),
    )
    .unique()
)


# 只有两行确是该区段相邻交易日时，差值才代表单日变动。`garch_df` 只含成功输出的行，被拒绝的区块会留下最长 `refit_every` 个交易日的缺口，直接用 `diff()` 会跨过缺口：把恢复输出后的第一值和 22 个交易日以前的值相减，误算为一次重估跳动，于是整月累积变动都进入分子。
# 区段自身的交易日编号取自制定前滚日程所用的收益面板。因此判断相邻与否，要核对该区段实际具有的交易日，而非通用交易日历。
def one_session_moves(
    panel: pl.DataFrame,
    session_numbers: pl.DataFrame,
    refit_marks: pl.DataFrame,
) -> pl.DataFrame:
    # 中文说明
    # 对输出波动率计算单个交易日的绝对变化，并标记该日是否重估。
    #
    # 只保留上一行确实是该区段紧邻上一交易日的记录，避免将被拒区块形成的缺口纳入比较。
    """Absolute one-session changes in the emitted volatility, labelled by refit or not.

    Only rows whose predecessor is the segment's immediately preceding session survive, which
    is what keeps a rejected block's hole out of the comparison.
    """
    return (
        panel.join(session_numbers, on=["timestamp", "symbol", "sec_id"], how="left")
        .sort(["symbol", "sec_id", "timestamp"])
        .with_columns(
            pl.col("garch_cond_vol").diff().abs().over(["symbol", "sec_id"]).alias("move"),
            pl.col("session_no").diff().over(["symbol", "sec_id"]).alias("session_gap"),
        )
        .join(refit_marks, on=["symbol", "sec_id", "timestamp"], how="left")
        .with_columns(pl.col("is_refit_session").fill_null(False))
        .drop_nulls("move")
        .filter(pl.col("session_gap") == 1)
    )


_session_numbers = returns_df.select(
    "timestamp",
    "symbol",
    "sec_id",
    pl.col("timestamp").rank("ordinal").over(["symbol", "sec_id"]).alias("session_no"),
)
_moves = one_session_moves(before_holdout(garch_df), _session_numbers, _refit_marks)
# 大约每二十一个交易日只有一天使用新参数。若所谓重估组还混入另外二十天，实际是拿一个总体与其本身比较，无论重估产生何种变化，比值都会约为 1.0。因此显式断言两组已正确分开。
assert 0 < _moves["is_refit_session"].sum() < _moves.height, (
    "the refit sessions are not a proper subset of the sessions carrying a value"
)
_at_refit = _moves.filter(pl.col("is_refit_session"))["move"]
_within = _moves.filter(~pl.col("is_refit_session"))["move"]
refit_jump = float(_at_refit.median())
ordinary_move = float(_within.median())
persistence_iqr = float(
    np.median(
        [np.subtract(*np.percentile(sample, [75, 25])) for sample in _samples if len(sample) > 1]
    )
)
# 显示文字：跨越重估日的变动中位数：`{refit_jump:.4f}`（`{_at_refit.len():,}` 个交易日）
print(f"Median move across a refit session:      {refit_jump:.4f} ({_at_refit.len():,} sessions)")
# 显示文字：其他交易日的变动中位数：`{ordinary_move:.4f}`（`{_within.len():,}` 个交易日）
print(f"Median move on any other session:        {ordinary_move:.4f} ({_within.len():,} sessions)")
# 显示文字：比值：`{refit_jump / ordinary_move:.2f}` 倍
print(f"Ratio: {refit_jump / ordinary_move:.2f}x")
# 显示文字：持续性典型的年内四分位距：`{persistence_iqr:.3f}`
print(f"\nTypical within-year interquartile range of persistence: {persistence_iqr:.3f}")
# 显示文字：各次重估的 sigma_eta：`{sv_calibration['sigma_eta'].round(4).to_list()}`
print(f"Estimated sigma_eta by refit: {sv_calibration['sigma_eta'].round(4).to_list()}")

# %% [markdown] tags=["results"]
# 按上方单元的输出顺序解读三项结果。
#
# **真正限制这列特征的是覆盖，而非收敛率。** 几乎所有实际提交的区块都能收敛，限制面板的是有多少区段长到足以进入拟合。应记住“预热期使本面板损失多少覆盖”下面的两个百分数，尤其第二个，即合格交易日中实际有值的比例，它决定读取 `garch_cond_vol` 的模型实际上能看到多少横截面。
#
# **参数确实变化，而且方向可由日程解释。** 随着重估逐渐向后推进，持续性中位数上升、离散度下降。原因是扩展窗口容纳的市场状态越来越多，难以用单一参数组区分。上表并列给出的窗口长度中位数使读者能把它理解为日程性质，而非某个年份自身的性质。
#
# **数值在重估时跳动，并且文件里确实能看到这种跳动。** 上方比值将重估日的跳动与区块内普通的单日变化比较。旧设计也存在、甚至存在更大的不一致，只是分散于折之间而非交易日之间：不同折给同一天两个值，模型看到哪个取决于哪折选中这行。现在每一日恰有一个值，每次重估的跳动也可直接观察。

# %% [markdown]
# <a id="e-combine-and-emit"></a>
#
# ## E. 合并并写出
#
# 共写四列。两列是模型生成的波动率；另两列分别用同一标的、同一日期的平值隐含波动率减去各模型预测，表示**方差风险溢价**：衡量期权市场对未来一个月波动率的报价比根据标的自身历史拟合出的预期高多少。正值是卖出该跨式组合可收取的补偿，是否足以覆盖卖出的成本，是本案例后续要回答的问题。
#
# 两个波动率列按区段与交易日连接，报价按标的与日期连接。若模型覆盖某标的日而期权面板没有报价，两列溢价为空，仍保留这一行：波动率列有定义，后续步骤可能需要。
#
# GARCH 与 SV 列在不同区段内不一定从同一天开始。GARCH 必须等到该区段自身完成预热；SV 则要等主日历的重估区块开启。连接保留任一模型产生的全部行，因此某个交易日可能只有一项波动率有值。

# %%
temporal = (
    garch_df.join(
        sv_df.select(["timestamp", "symbol", "sec_id", "sv_vol"]),
        on=["timestamp", "symbol", "sec_id"],
        how="full",
        coalesce=True,
    )
    .join(prices.select(["timestamp", "symbol", "iv_atm"]), on=["timestamp", "symbol"], how="left")
    .with_columns(
        (pl.col("iv_atm") - pl.col("garch_cond_vol")).alias("garch_vrp"),
        (pl.col("iv_atm") - pl.col("sv_vol")).alias("sv_vrp"),
    )
    .drop(["iv_atm", "sec_id"])
    # 输出止于留出期最后一个交易日。前滚遍历覆盖区段完整收益历史，而标的日线可能延伸到评估窗口之后。过去按折输出，折窗口天然限定了范围，无须另行说明。留出之后的交易日不被本案例任何阶段评估；若特征产物超出使用期间，每个下游调用方都要自行协调这种差异。
    .filter(pl.col("timestamp") <= pl.lit(date.fromisoformat(holdout_end)))
    .sort(["timestamp", "symbol"])
)
assert temporal["timestamp"].max() <= date.fromisoformat(holdout_end), (
    "the artifact reaches past the last session the holdout covers"
)

# %% [markdown]
# 下游按列名和数据类型读文件，因此两项都在此固定，写入前核验。列悄悄改名或从 32 位升级到 64 位，可能到三份笔记本以后才表现为连接返回空值。


# %%
MODEL_BASED_SCHEMA = {
    "timestamp": pl.Date,
    "symbol": pl.String,
    "garch_cond_vol": pl.Float64,
    "sv_vol": pl.Float64,
    "garch_vrp": pl.Float64,
    "sv_vrp": pl.Float64,
}


def validate_public_temporal_schema(frame: pl.DataFrame) -> None:
    # 中文说明
    # 公共模式、列顺序或键发生偏移时，在写入前报错。
    """Fail before write when public schema, order, or keys drift."""
    if frame.columns != list(MODEL_BASED_SCHEMA):
        raise RuntimeError(f"Unexpected model_based columns: {frame.columns}")
    if dict(frame.schema) != MODEL_BASED_SCHEMA:
        raise RuntimeError(f"Unexpected model_based schema: {frame.schema}")
    duplicate_keys = int(frame.select(["timestamp", "symbol"]).is_duplicated().sum())
    if duplicate_keys:
        raise RuntimeError(f"Combined temporal panel contains {duplicate_keys} duplicate keys")


# %%
validate_public_temporal_schema(temporal)

feature_cols = [c for c in temporal.columns if c not in ("timestamp", "symbol")]
# 显示文字：已写入列：`{feature_cols}`
print(f"Columns written: {feature_cols}")

per_year = (
    temporal.group_by(pl.col("timestamp").dt.year().alias("year"))
    .agg(
        pl.len().alias("rows"),
        pl.col("symbol").n_unique().alias("symbols"),
    )
    .join(
        # 某列缺失的频率属于对数据内容的测量，因此和其他测量一样，只统计留出期之前。
        before_holdout(temporal)
        .group_by(pl.col("timestamp").dt.year().alias("year"))
        .agg(
            *[
                pl.col(c).null_count().alias(f"null_{c}")
                for c in ("garch_cond_vol", "sv_vol", "garch_vrp")
            ]
        ),
        on="year",
        how="left",
    )
    .sort("year")
)
per_year

# %% [markdown]
# 每年行数和标的数描述输出结构。三项缺失数属于测量，故只使用留出期之前的数据。
#
# `null_garch_vrp` 统计溢价列缺值的行：标的交易日若无跨式报价，就会缺失。现在两列波动率也可能缺值，这是本笔记本所揭示的变化：区段在自身预热完成前没有 GARCH 值，始终未达标则全期都没有。旧版每折每遍的每行都有值，是因为从折起点开始回填，而参数已经看过整个窗口；完整性源自用未来数据拟合。读取这些列的模型必须处理空值，具体方法留给下游。
#
# <a id="e1-writing-the-file"></a>
#
# ### E.1 写入文件
#
# 写出 parquet 并随附小型 JSON，记录 parquet 内容哈希、行数、列、键，以及每项输入自身的同类哈希。不同的值产生不同哈希，后续阶段因此能判断磁盘特征是否仍与模型训练时一致。哈希按内容计算，不按文件字节计算，因此仅变换行序、重写相同值不会改变它。
#
# 在此分别对实际读到的跨式面板和标的日线计算哈希。`financial.parquet` 不重新计算：`03_financial_features` 先前已将其哈希写在文件旁，沿用上游记录才能形成可追溯的链。

# %%
record = write_model_based(
    temporal,
    FEATURES_DIR / "model_based.parquet",
    keys=["timestamp", "symbol"],
    feature_columns=feature_cols,
    time_column="timestamp",
    # 无折编号列：两种波动率均按全局面板上的重估日程生成，一行只由自身键标识。显式传入 None，可让不应出现的 `expected_folds` 被拒绝，而非被默认行为悄悄忽略。
    fold_column=None,
    written_by="case_studies/sp500_options/04_model_based_features.py",
    inputs={
        "features/financial.parquet": read_digest(FEATURES_DIR / "financial.parquet")["digest"],
        "load_sp500_options_straddles": value_digest(
            prices.select(["timestamp", "symbol", "iv_atm"])
        ),
        "load_sp500_daily_bars": value_digest(returns_df),
    },
    # 将日程记录在随附文件中，因为它决定特征值的含义。哪怕只在 `refit_every` 上有差异，两次运行也会在同一列名下生成不同结果；若不记录，只有翻阅 setup.yaml 的 git 历史才知道磁盘上是哪一种。
    metadata={
        "refit_schedule": {
            "garch": {
                "burnin": GARCH_BURNIN,
                "refit_every": GARCH_REFIT_EVERY,
                "window": "expanding",
            },
            "stochastic_volatility": {
                "burnin": SV_BURNIN,
                "refit_every": SV_REFIT_EVERY,
                "calibration_window": SV_CALIBRATION_WINDOW,
                "window": "rolling",
            },
            "frozen_from": str(_calendar[FREEZE_AFTER - 1]) if FREEZE_AFTER else None,
        },
        "garch_burnin_coverage": coverage,
    },
)
# 显示文字：已写入 model_based.parquet：`{temporal.height:,}` 行，摘要 `{record['digest']}`
print(f"Wrote model_based.parquet: {temporal.height:,} rows, digest {record['digest']}")

# %% [markdown]
# <a id="f-incremental-evaluation"></a>
#
# ## F. 增量评估
#
# 无论评估结果如何，这四列都会写入文件。阶段 05 负责从全部候选特征中选出输入模型的特征。本节结合生成这四列的模型，只考察一个更具体的问题。仅看验证期内的日期，按其中一列给当日各标的排序，所得顺序与策略在这些标的上实际获得的收益排名有多一致？与阶段 03 已写入的特征相比，这一列的排序能力是否更强？
#
# 衡量指标是**信息系数**。对同一天有报价的各个标的，计算特征值与当日所开仓位最终收益之间的横截面秩相关系数。每天得到一个系数，由此形成的时间序列就是检验对象。阶段 03 的特征也在完全相同的数据行上接受相同的检验，因此可以直接从图中比较新旧特征各自的排序能力。留出集不参与这项评估。

# %%
label_col = _setup["labels"]["primary"]
primary_label_df = pl.read_parquet(LABELS_DIR / f"{label_col}.parquet")
# 显示文字：标签：`{label_col}`，`{primary_label_df.height:,}` 行
print(f"Label: {label_col}, {primary_label_df.height:,} rows")

# %% [markdown]
# 仅限制在验证日期内还不够，决定某行是否含留出信息的是仓位何时*结算*。验证窗口最后几周卖出的跨式可能在验证结束后到期；若越过留出起点，它的结果就包含留出信息，无论开仓多早。
#
# 因此按每行跨式合约自身的剩余日历天数计算端点，而不是对所有行统一扣除同一期限。各行合约寿命不同，用一个常数不能准确划界。下方计数用于核查：折的训练和验证之间已有标签缓冲，最后一个验证窗口本应足够早地结束。计算每笔端点是要证实这一点，无须假设它一定成立。


# %%
def seal_incremental_label_endpoints(
    frame: pl.DataFrame, holdout_start_date: date
) -> tuple[pl.DataFrame, int, date | None]:
    # 中文说明
    # 剔除实际结算端点进入留出期的验证标签。
    """Remove validation labels whose realized endpoint enters the holdout."""
    if frame["dte_calendar"].null_count():
        raise RuntimeError("Incremental evaluation contains null dte_calendar")
    with_endpoint = frame.with_columns(
        (pl.col("timestamp") + pl.duration(days=pl.col("dte_calendar"))).alias("label_endpoint")
    )
    purged_rows = with_endpoint.filter(pl.col("label_endpoint") >= holdout_start_date).height
    retained = with_endpoint.filter(pl.col("label_endpoint") < holdout_start_date)
    return retained, purged_rows, retained["label_endpoint"].max()


# %% [markdown]
# 每折提供自己的验证窗口。如今各交易日只有一个特征值，无须按折挑选某一遍输出，因此这里按窗口并集筛选，不拼接各折切片。若验证窗口重叠，重叠交易日只评分一次，旧版按折组织时做不到。
#
# 留出集不参与。

# %%
_validation_windows = [(_fold["val_start"].date(), _fold["val_end"].date()) for _fold in cv_folds]
temporal_eval = temporal.filter(
    pl.any_horizontal(
        [
            pl.col("timestamp").is_between(_start, _end, closed="both")
            for _start, _end in _validation_windows
        ]
    )
)

eval_data = temporal_eval.join(
    primary_label_df.select(["timestamp", "symbol", label_col, "dte_calendar"]),
    on=["timestamp", "symbol"],
    how="inner",
)
eval_data, n_endpoint_purged_rows, max_retained_label_endpoint = seal_incremental_label_endpoints(
    eval_data,
    date.fromisoformat(holdout_start),
)
# 显示文字：已评分验证行：`{eval_data.height:,}`（`{eval_data['symbol'].n_unique()}` 个标的）
# 因仓位在留出期内结算而剔除的行：`{n_endpoint_purged_rows:,}`
# 保留仓位中最晚结算日：`{max_retained_label_endpoint}`
print(
    f"Validation rows scored: {eval_data.height:,} "
    f"({eval_data['symbol'].n_unique()} symbols)\n"
    f"Rows dropped because the position resolved inside the holdout: "
    f"{n_endpoint_purged_rows:,}\n"
    f"Latest date any retained position resolves on: {max_retained_label_endpoint}"
)

# %% [markdown]
# <a id="two-corrections-the-test-needs"></a>
#
# ### 检验需要的两项修正
#
# **重叠。** 本策略相继开立的仓位往往同时存续：这周五卖出的仓位到下周五建下一仓时仍未结束，两者会受相同市场波动影响。因此即使没有其他原因，各仓位结果也相关，日度 IC 序列具有自相关。普通标准误把每一天当成新证据，会过小。Newey–West 标准误通过回看足够长的距离吸收这种相关，从而放宽区间。回看长度由 `setup.yaml` 内的持有期确定。下表并列两种标准误，使校正代价直接可见。
#
# **多重性。** 四项特征都针对同一标签检验。若逐一套用常规显著性门槛，随后只报告通过者，即使不存在效应，得到“发现”的频率也会远高于名义水平。Benjamini–Hochberg 方法根据整个检验族调整 p 值，以调整后数值统计发现数。未经调整的 p 值可描述各估计本身的证据强度，但不决定是否计为发现。


# %%
def summarize_temporal_ic(temporal_ic: dict[str, dict]) -> tuple[pl.DataFrame, int]:
    # 中文说明
    # 生成时间序列特征 IC 表，并对整个特征族作 BH-FDR 校正。
    """Build the temporal IC table with BH-FDR correction across the family."""
    feature_names = list(temporal_ic)
    p_values = [float(temporal_ic[feature]["p_value"]) for feature in feature_names]
    fdr_result = benjamini_hochberg_fdr(p_values, alpha=0.05, return_details=True)
    summary = pl.DataFrame(
        {
            "feature": feature_names,
            "ic_mean": [temporal_ic[feature]["mean_ic"] for feature in feature_names],
            "naive_se": [temporal_ic[feature]["naive_se"] for feature in feature_names],
            "hac_se": [temporal_ic[feature]["hac_se"] for feature in feature_names],
            "hac_tstat": [temporal_ic[feature]["t_stat"] for feature in feature_names],
            "hac_pval": p_values,
            "fdr_pval": [float(value) for value in fdr_result["adjusted_p_values"]],
            "significant_fdr05": [bool(value) for value in fdr_result["rejected"]],
        }
    ).sort(pl.col("ic_mean").abs(), descending=True)
    return summary, int(fdr_result["n_rejected"])


# %% [markdown]
# 当日至少要有十个标的报价才评分。若只有三四个标的，秩相关主要由当天恰巧有哪些标的有跨式报价决定，拼成一串数字虽像证据，实际信息很少。
#
# `cross_sectional_ic_series` 返回已按日期排序的序列，这一点比表面看起来更重要。`compute_ic_hac_stats` 将行序直接当作时间顺序，自己不排序；Polars 的 `group_by` 和 `partition_by` 均不保证按键顺序返回各组。简单分组拼成序列后直接传入，会在交易日历的任意排列上计算自相关修正。

# %%
MIN_SYMBOLS_PER_DATE = 10


def compute_temporal_ic(frame: pl.DataFrame, features: list[str], target: str) -> dict[str, dict]:
    # 中文说明
    # 对有足够观测支持的特征计算 HAC 修正的 IC 统计量。
    """Compute HAC-corrected IC statistics for each feature with adequate support."""
    temporal_ic = {}
    for feature in features:
        ic_series = cross_sectional_ic_series(
            frame,
            frame,
            pred_col=feature,
            ret_col=target,
            date_col="timestamp",
            entity_col="symbol",
            method="spearman",
            min_obs=MIN_SYMBOLS_PER_DATE,
        ).drop_nulls("ic")
        if ic_series.height < 10:
            continue
        hac_stats = compute_ic_hac_stats(
            ic_series,
            ic_col="ic",
            label_horizon=LABEL_HORIZON_TRADING_DAYS,
        )
        required = [hac_stats.get(key, float("nan")) for key in ("mean_ic", "t_stat", "p_value")]
        if all(np.isfinite(value) for value in required):
            temporal_ic[feature] = hac_stats
    return temporal_ic


# %%
def evaluate_incremental_temporal_features(
    frame: pl.DataFrame, features: list[str], target: str
) -> tuple[pl.DataFrame, int]:
    # 中文说明
    # 评估时间序列特征族，返回经 BH 校正的 IC 表。
    """Evaluate the temporal family and return its BH-corrected IC table."""
    if len(frame) < 20:
        raise RuntimeError(f"Incremental evaluation has only {len(frame)} overlapping rows")
    temporal_ic = compute_temporal_ic(frame, features, target)
    if not temporal_ic:
        raise RuntimeError("No temporal feature had enough non-null observations for IC")
    summary, discoveries = summarize_temporal_ic(temporal_ic)
    # 显示文字：q < 0.05 的发现数：`{discoveries}`／`{len(temporal_ic)}` 个特征
    print(f"Discoveries at q < 0.05: {discoveries} of {len(temporal_ic)} features")
    return summary, discoveries


# %%
ic_summary, n_temporal_discoveries_fdr05 = evaluate_incremental_temporal_features(
    eval_data, feature_cols, label_col
)
ic_summary

# %% [markdown]
# <a id="the-stage-03-features-on-the-same-rows"></a>
#
# ### 在相同记录上评估阶段 03 的特征
#
# “增量”只有相对某个基准才有含义，因此 `03_financial_features` 写出的特征也在完全相同的日期和标的上，针对同一标签用同一程序检验。文件标为仓位元数据的定价列不作为特征。价格本身不是这里提出交易的信号，把它混入只会无谓扩大参照集合。

# %%
_metadata_cols = set(_setup["features"]["metadata"])
financial_cols = [
    c
    for c in features.columns
    if c not in {"timestamp", "symbol", "instrument_id"} | _metadata_cols
]
financial_panel = features.select(["timestamp", "symbol", *financial_cols])
if financial_panel.select(["timestamp", "symbol"]).is_duplicated().any():
    raise RuntimeError("financial.parquet carries more than one row per symbol and date")

financial_eval = eval_data.select(["timestamp", "symbol", label_col]).join(
    financial_panel, on=["timestamp", "symbol"], how="inner"
)
financial_ic = compute_temporal_ic(financial_eval, financial_cols, label_col)
if not financial_ic:
    raise RuntimeError("No stage-03 feature had enough support to score on the validation rows")
financial_abs_ic = np.abs([stats["mean_ic"] for stats in financial_ic.values()])
IC_BAND_PERCENTILE = 90
# 显示文字：同一批记录上已评分的阶段 03 特征：`{len(financial_ic)}`／`{len(financial_cols)}`
# 其平均 IC 绝对值：中位数 `{np.median(financial_abs_ic):.4f}`，第 `{IC_BAND_PERCENTILE}` 百分位 `{np.percentile(financial_abs_ic, IC_BAND_PERCENTILE):.4f}`，最大值 `{financial_abs_ic.max():.4f}`
print(
    f"Stage-03 features scored on the same rows: {len(financial_ic)} of {len(financial_cols)}\n"
    f"Their absolute mean IC: median {np.median(financial_abs_ic):.4f}, "
    f"{IC_BAND_PERCENTILE}th percentile "
    f"{np.percentile(financial_abs_ic, IC_BAND_PERCENTILE):.4f}, "
    f"largest {financial_abs_ic.max():.4f}"
)

# %% [markdown]
# <a id="figure-f4-what-the-screen-found"></a>
#
# ### 图 F4：筛选发现了什么？
#
# 上表给出了四个新列的完整答案，但从表格判断估计能否与零区分，需要同时记住四个数。把估计与区间直接画出来，区间是否跨零一目了然。
#
# 灰色带表示阶段 03 的特征参照范围：十分之九的特征，其平均 IC 绝对值落在带内。若新列也位于带内，就不能说它作为独立排序指标优于案例现有特征，不论自身 p 值如何。实心标记为发现，空心标记表示没有通过检验，依据的是调整后的 $q$ 值；同页检验四项特征时，较小的原始 p 值还不能算一项发现。

# %%
_ic_ordered = ic_summary.sort("ic_mean")
fig, ax = plt.subplots(figsize=(8, 3.2))
_y = np.arange(_ic_ordered.height)
_band = float(np.percentile(financial_abs_ic, IC_BAND_PERCENTILE))
ax.axvspan(-_band, _band, color=COLORS["silver_muted"], alpha=0.35, zorder=0)
ax.errorbar(
    _ic_ordered["ic_mean"].to_numpy(),
    _y,
    xerr=1.96 * _ic_ordered["hac_se"].to_numpy(),
    fmt="none",
    ecolor=COLORS["neutral"],
    elinewidth=1.0,
    capsize=3,
)
ax.scatter(
    _ic_ordered["ic_mean"].to_numpy(),
    _y,
    s=45,
    facecolor=[
        COLORS["blue"] if significant else "white"
        for significant in _ic_ordered["significant_fdr05"].to_list()
    ],
    # 非发现项使用空心标记，边框与曲线同色。即使落在参照色带内，标记仍然可辨。
    edgecolor=COLORS["blue"],
    linewidths=1.4,
    zorder=3,
)
ax.axvline(0.0, color=COLORS["negative"], linestyle="--", linewidth=1)
ax.set_yticks(_y)
ax.set_yticklabels(_ic_ordered["feature"].to_list())
# 显示文字：平均截面 IC（95% Newey–West 区间）
ax.set(xlabel="Mean cross-sectional IC (95% Newey-West interval)")
# 显示文字：区间跨零意味着未能证实该列具有截面排序能力
# 显示文字：验证日期上针对 `{label_col}` 的平均截面 IC；实心标记代表发现，色带覆盖在相同行上计算的阶段 03 特征中的十分之九
add_message_title(
    ax,
    "An interval crossing zero is a column that did not rank the cross-section",
    subtitle=(
        f"Mean cross-sectional IC against {label_col} on validation dates; a filled marker is a "
        "discovery. The band holds nine in ten of the stage-03 features on the same rows"
    ),
)
# 显示文字：点与区间图展示四种模型特征针对 `{label_col}` 的平均截面信息系数。每项均标出百分之 95 的 Newey–West 区间。从上到下依次为 sv_vrp、garch_cond_vol、garch_vrp 和 sv_vol。所有点到零的距离都在约 0.01 以内，区间均跨过零值虚线，因此四个点全为空心，没有正式发现。约 -0.013 至 +0.013 的阴影带覆盖相同行上阶段 03 特征中的十分之九；四个标记全落在带内，未显示其独立排序能力有别于现有特征。
show_with_alt(
    fig,
    "Dot-and-interval chart of the mean cross-sectional information coefficient against "
    f"{label_col} for the four model-based columns, each with a 95 percent Newey-West "
    "interval, ordered sv_vrp, garch_cond_vol, garch_vrp and sv_vol from top to bottom. Every "
    "point sits within about 0.01 of zero and every interval crosses the dashed zero rule, so "
    "no marker is filled and none of the four is a discovery. A shaded band from about -0.013 "
    "to +0.013 marks where nine in ten of the stage-03 features fall on the same rows, and all "
    "four markers sit inside it, so these columns do not separate themselves from the features "
    "already written.",
)

# %% [markdown] tags=["results"]
# 筛选覆盖 **487** 个标的的 **124,689** 条验证记录。没有一行因仓位进入留出期才结算而需要剔除；折的训练与验证窗口之间已有标签缓冲，最后一笔保留仓位于 **2020-12-11** 结算，距留出开启还隔着三周。
#
# 四列中**没有一列**通过整个检验族的门槛。其中平均 IC 绝对值最大的是粒子滤波估出的波动率，约 **0.010**，其 Newey–West 标准误约是估计值的两倍，故估计小于周围噪声。四列均落在阶段 03 特征十分之九所处的带内，其上界为 **0.0128**。那些特征的平均 IC 绝对值中位数为 **0.0074**，最大为 **0.0349**。就这个标签、这个期限而言，两类单一特征的截面排序能力都弱，这四种并非例外。
#
# 上表两列标准误的比较可看出处理重叠的影响。若忽略重叠，所有图中区间都会缩短相应倍数。面对这么小的估计，这足以决定报告“没有发现”，还是误报一项发现。

# %% [markdown]
# 这项检验能说明什么，还有哪些问题尚无定论？未能拒绝 IC 为零的原假设，并不等于证实 IC 为零。区间较宽，某一列单独使用时即使没有排序能力，也可能在与其他特征合用时为模型提供信息。单特征筛选同样无法最终判定增量价值。为此，需要分别评估使用这些列和不使用这些列时的模型表现。本笔记本与下一份笔记本都没有进行这项消融实验。
#
# 本节确立了两点。一是在相同的数据行上用同样的方法衡量时，这四项特征相对于案例已有特征处于什么水平。二是在生成这四列时，用于某一日期评分的参数在估计时均未见过该日期的数据。
#
# **下一步**：[`05_evaluation`](05_evaluation.ipynb) 是第一份读取 `model_based.parquet` 的笔记本。它将这四列与阶段 03 的特征一同筛选，决定全部候选特征中哪些进入下一阶段。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **拟合型特征必须封住两条信息通道。** 条件信息集决定用哪些观测计算特征值，参数则取决于用哪些观测估计 theta。若只守住前者，就可能得到验证行符合时间顺序、训练行却偷看未来的一列；单看数值无法分辨。B 节的日程封住第二条通道，检查阶梯图比审计生成代码更省力。
#
# 2. **用重估日程为每个估计划界。** 按折只能约束用于评分的行，不能约束拟合时用的各行，还会使同一交易日在不同折具有不同含义。按日程约束时每行规则相同，产物因此只需每个交易日一个值，不必有折编号列。
#
# 3. **前向计算所需的所有量都应从训练窗口推导，包括程序库代算的部分。** 把拟合结果交回波动率程序库并要求过滤更长序列时，程序库可能悄悄根据长序列重新计算初始值和截断界限。若替代方案会造成没有明显症状的泄漏，亲自写下二十行递推代码是值得的。
#
# 4. **描述市场共性而非单一资产的参数，每次重估只估一次，然后共享。** 如此才能负担每标的需数分钟的采样成本。这也是逐标的模型每月重估、共享参数每季重估的原因；频率取决于参数描述什么以及估计成本，并在 `setup.yaml` 中明示。
#
# 5. **使用采样结果前先检查收敛。** 一条从未充分混合的链，抽样值看起来可以与已混合的链一样正常。这里用 R-hat、主体有效样本量、尾部有效样本量及发散次数等判别，未通过就停止运行，不能降低门槛。
#
# 6. **在真正交易的结果上检验特征，并按仓位重叠修正检验。** 本策略相邻仓位的持有期大部分重叠，普通标准误会严重偏小。若还同时筛选若干特征，是否计为发现应由检验族校正决定，不能看单项原始 p 值。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 粒子滤波输出是有限候选状态群体上的期望，含有自身的蒙特卡洛噪声。一千个粒子可使噪声远小于序列的日间波动，却不能完全消除；更换种子会得到略有差异的序列。
# - 两个模型都只看标的收益，均不读取期权曲面。若市场报价改变而标的尚未波动，模型不会立即响应。两列溢价正是要捕捉这个时差，它也是模型响应慢的原因。
# - 各区段必须完成自身预热才有波动率值，从未达到 252 条收益的区段全期无值。在本面板里这种情况并不罕见，区段长度中位数远短于日历，C.1 节的覆盖报告量化了实际覆盖范围。旧版之所以没有缺口，只因用整个折拟合了参数后又倒回去输出历史。
# - 两个溢价列还要求当日存在跨式报价，无报价则为空。读取它们的模型必须处理缺失，如何处理不由当前阶段代为决定。
