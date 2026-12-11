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
# <a id="path-signatures-for-time-series-feature-engineering"></a>
#
# # 用路径签名构建时间序列特征
#
# **第 9 章｜第 9.2 节**
#
# **Docker 镜像**：`ml4t-py312`
#
# > **需要 Docker**：本笔记本使用仅支持 x86、不含在默认环境中的 `esig`。
# > 请用以下方式运行：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 09_model_based_features/06_path_signatures.py
# > ```
#
# 一段价格历史有先后顺序，但均值、标准差与总收益等多数特征并不保留这一点。**路径签名**可以在概括序列时保留顺序，将任意长度窗口转换为固定长度的向量。即便统计摘要相同，只要路径形状不同，仍可以得到不同的向量。
#
# **学习目标**
#
# - 说明路径签名计算什么，为什么一阶项是各坐标的总变化，而二阶项能反映坐标变化的先后。
# - 构造用于计算签名的路径，加入时间坐标，使先涨后跌与先跌后涨可分辨。
# - 选择截断深度与签名形式，并从产生的特征列数说明各自代价。
# - 在同一批窗口上跨资产比较签名与手工形状特征，避免过度解读一次数据划分。
#
# **对应书中内容**
#
# 第 9 章第 9.2 节（通过信号变换揭示潜在结构）。
#
# **先修知识**
#
# 本章另外两种概括序列的方法见 `04_kalman_filter` 和 `05_spectral_features`。为什么在重叠窗口之间划分样本需要隔离带，见 `06_strategy_definition/02_cv_foundations`。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 路径签名：构建保留窗口内先后顺序的序列特征。
"""Path Signatures - sequence features that keep the order of a window."""

import warnings

# py312 镜像使用 kaleido 0.2.1 与 plotly 6 的组合，导入时会发出六条弃用提示。每次运行都会重复，和数据无关，且原本会进入首个单元的输出。因此按警告类别和发出提示的两个模块加以屏蔽。
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module=r"(plotly\.io\._kaleido|kaleido\.scopes\.plotly)",
)

import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from ml4t.diagnostic.metrics import pooled_ic
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"
WINDOW_SIZE = 20
FORECAST_HORIZON = 5
SIGNATURE_DEPTH = 3
SEED = 42

# %%
set_global_seeds(SEED)

try:
    esig = importlib.import_module("esig")
except ImportError as exc:
    raise ImportError(
        "`esig` is not available in the current image.\n"
        "This notebook runs in the `ml4t-py312` image:\n"
        "  docker compose --profile py312 run --rm py312 \\\n"
        "      python 09_model_based_features/06_path_signatures.py"
    ) from exc

# %% [markdown]
# <a id="what-a-signature-is"></a>
#
# ## 什么是路径签名？
#
# 取一条在某区间运动、含 $d$ 个坐标的路径 $X$。它的**签名**是沿该路径的所有迭代积分：
#
# $$S(X)^{i_1, \ldots, i_k} = \int_{0 < t_1 < \cdots < t_k < T} dX_{t_1}^{i_1} \cdots dX_{t_k}^{i_k}$$
#
# 这个定义很短，即使不展开公式，也能直观解读前两阶。
#
# **一阶**含 $d$ 个项，每个坐标一个，表示相应坐标在窗口内的总变化。对于这里的价格坐标，它对应窗口收益。
#
# **二阶**含 $d^2$ 个项。$S^{i,j}$ 和顺序颠倒的 $S^{j,i}$ 之差，等于路径在 $i$、$j$ 两个坐标张成的平面内扫过的有向面积的两倍。面积符号反映路径绕行的方向。分别对各个坐标做单变量统计根本看不见这个环，因此二阶项带来了单坐标统计所不含的信息。
#
# **三阶及更高阶**携带更精细的路径几何信息，但代价按 $d^k$ 增长。
#
# 两项性质对构建特征很重要。首先，沿相同几何路径走得快或慢不会改变签名，因此其定义不取决于窗口碰巧包含多少次观测。其次，签名能够区分不同形状的路径，构造它的目的就是保留这些几何信息，有限阶截断则会舍去高阶细节。

# %% [markdown]
# <a id="depth-and-the-two-forms"></a>
#
# ## 截断深度与两种形式
#
# | 深度 | $d$ 维路径在该层的项数 | 该层新增的信息 |
# |---|---|---|
# | 1 | $d$ | 各坐标的总变化 |
# | 2 | $d^2$ | 哪个坐标先变，以及变动多大 |
# | 3 | $d^3$ | 三次移动的顺序，可描述反转与加速 |
#
# `esig` 还返回常数的零阶（level-0）项，故一条 $d$ 维路径截到 $K$ 阶时，总共有 $1 + \sum_{k=1}^{K} d^k$ 项。若 $d = 3$、深度为 3，则为 40 项；若 $d = 5$，则为 156 项。
#
# **对数签名**用更少的项保存相同的信息。完整签名的各项满足代数恒等式，许多项可由其他项确定。对数签名对每个独立方向只保留一项，删去冗余。建模时应优先用这一形式，因为冗余项只会增加列数，没有新增的可学信息。

# %% [markdown]
# <a id="why-the-path-needs-a-time-coordinate"></a>
#
# ## 为什么路径要加入时间坐标？
#
# 若没有时间坐标，一段涨到高点后又落回起点的窗口，和完全不动的窗口，其一阶签名都为零，因为各坐标的总变化为零。加入随窗口进展从零均匀增至一的坐标即可解决。将时间与价格配对得到的两个二阶项之差，是价格路径与首尾连线之间有向面积的两倍。这个量是相对弦线偏移的积分，能区分主要位于直线上方或下方的窗口，也反映偏离有多远、维持多久。
#
# 它却不能单独判断变化在何时发生。若三角形路径起终点相同、峰高固定，不论峰在较早还是较晚出现，围成的面积都一样，二阶项也相同。时机差异在三阶才显现，这也解释了在某些情形下为何值得增加列数、取高于二阶的深度。
#
# 以下路径有三个坐标：时间、相对窗口起点的价格，以及相对窗口起点的成交量。后两项都在各自窗口内部归一化，不读窗口外的值。价格与成交量构成的二阶项，可用于研究两者变动的先后关系。

# %% [markdown]
# <a id="reading-one-term-out-of-a-signature"></a>
#
# ## 从签名中取出指定项
#
# `esig` 将深度二的签名返回为一维数组：先是常数一，再是 $d$ 个一阶项，最后是按行优先排列的 $d^2$ 个二阶项。因此先取坐标 $i$、再取 $j$ 的项位于 $1 + d + i\,d + j$，`esig.sigkeys` 可将相同的排列打印成标签。下方辅助函数按坐标对取项，本笔记本对二阶项的判断都通过它完成。

# %%
TIME, PRICE, VOLUME = 0, 1, 2  # 后面所构建路径的坐标
PATH_DIMENSION = 3


def level_two(signature: np.ndarray, first: int, second: int, dimension: int) -> float:
    # 中文说明
    # 取先沿 *first* 再沿 *second* 的二阶项。
    """The level-two term pairing coordinate *first* then *second*."""
    return float(signature[1 + dimension + first * dimension + second])


def signed_area(signature: np.ndarray, first: int, second: int, dimension: int) -> float:
    # 中文说明
    # 路径在两个坐标所在平面内扫过的有向面积的两倍。
    #
    # 符号取决于两坐标合绘闭环的绕行方向，因而既包含移动的先后，也包含各自的升降方向。如果将单调时间坐标作为*第二个*参数，解读会简单些：第一个坐标在窗口中整体位于其首尾连线之上时，结果为正。
    """Twice the signed area the path sweeps in the plane of the two coordinates.

    The sign is the orientation of the loop the two coordinates trace together, so it
    combines the order of their moves with their directions. Paired with a monotone time
    coordinate as the *second* argument, that reduces to something simpler: positive when
    the first coordinate spent the window above the straight line joining its own endpoints.
    """
    return level_two(signature, first, second, dimension) - level_two(
        signature, second, first, dimension
    )


# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据

# %%
SYMBOLS = ["SPY", "QQQ", "IWM", "EFA"]

etfs = (
    load_etfs(symbols=SYMBOLS)
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort(["symbol", "timestamp"])
)
print(f"Symbols: {etfs['symbol'].unique().sort().to_list()}")
# 显示文字：交易日：`{etfs['timestamp'].min()}` 至 `{etfs['timestamp'].max()}`，共 `{etfs.height:,}` 行
print(f"Sessions: {etfs['timestamp'].min()} to {etfs['timestamp'].max()}, {etfs.height:,} rows")


# %%
def build_paths(
    frame: pl.DataFrame, window_size: int, horizon: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 中文说明
    # 将重叠窗口构成（时间、价格、成交量）路径，并附上每个窗口的前瞻收益。
    #
    # 每个坐标均相对于**自身窗口内**的首个观测归一化，所以路径只使用本窗口数据。如果用全样本的统计量，例如成交量的全样本 z 分数，就会把后续所有日期的信息带入早期路径。
    """Overlapping windows as (time, price, volume) paths, with each window's forward return.

    Every coordinate is normalised against the first observation *inside* its own window,
    so a path uses that window and nothing else. A statistic taken over the whole sample,
    such as a z-score of volume, would put every later session into every earlier path.
    """
    frame = frame.sort("timestamp").with_columns(
        forward_return=pl.col("close").pct_change(horizon).shift(-horizon)
    )

    closes = frame["close"].to_numpy()
    volumes = frame["volume"].to_numpy().astype(float)
    forward = frame["forward_return"].to_numpy()
    stamps = frame["timestamp"].to_numpy()

    time_axis = np.linspace(0, 1, window_size).reshape(-1, 1)
    paths, targets, ends = [], [], []

    for start in range(len(frame) - window_size - horizon + 1):
        stop = start + window_size
        price = closes[start:stop]
        volume = np.maximum(volumes[start:stop], 1.0)  # 成交量为零时无法取对数

        paths.append(
            np.hstack(
                [
                    time_axis,
                    ((price - price[0]) / price[0]).reshape(-1, 1),
                    (np.log(volume) - np.log(volume[0])).reshape(-1, 1),
                ]
            )
        )
        targets.append(forward[stop - 1])
        ends.append(stamps[stop - 1])

    paths, targets, ends = np.array(paths), np.array(targets), np.array(ends)
    usable = ~np.isnan(targets)
    return paths[usable], targets[usable], ends[usable]


spy_paths, spy_targets, spy_ends = build_paths(
    etfs.filter(pl.col("symbol") == "SPY"), WINDOW_SIZE, FORECAST_HORIZON
)
# 显示文字：SPY：`{len(spy_paths):,}` 个窗口，形状为 `{spy_paths.shape[1:]}`
print(f"SPY: {len(spy_paths):,} windows of shape {spy_paths.shape[1:]}")
# 显示文字：前瞻收益：均值 `{spy_targets.mean():.4f}`，标准差 `{spy_targets.std():.4f}`
print(f"Forward returns: mean {spy_targets.mean():.4f}, standard deviation {spy_targets.std():.4f}")

# %% [markdown]
# <a id="two-paths-that-end-in-the-same-place"></a>
#
# ## 两条首尾相同、途中不同的路径
#
# 要看清签名新增了什么，可以画两个起终点近似相同、中途却相反的窗口，再比较一阶与二阶项。这里用真实 SPY 窗口。在收尾与起始差异不超过 `FLAT_RETURN` 的窗口中，分别挑出中点相对起点向上和向下走得最远者。

# %%
window_returns = np.array(
    [path[-1, 1] for path in spy_paths]
)  # 窗口收益，即价格坐标的一阶项
midpoint_returns = np.array([path[WINDOW_SIZE // 2, 1] for path in spy_paths])

FLAT_RETURN = 0.002  # 入选窗口的收尾与起点之间所允许的最大差距

flat = np.where(np.abs(window_returns) < FLAT_RETURN)[0]
# 在候选窗口中取中点向上和向下走得最远的两个，以展示差异，而非随手取最先符合条件的一对。
example = {
    "Rose then fell": spy_paths[flat[np.argmax(midpoint_returns[flat])]],
    "Fell then rose": spy_paths[flat[np.argmin(midpoint_returns[flat])]],
}

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"], sharey=True)

for ax, (label, path) in zip(axes, example.items()):
    ax.plot(path[:, 0], path[:, 1] * 100, linewidth=1.5, color=COLORS["blue"])
    # 显示文字：连接窗口起点与终点的直线
    ax.plot(
        [path[0, 0], path[-1, 0]],
        [path[0, 1] * 100, path[-1, 1] * 100],
        linestyle="--",
        linewidth=1,
        color=COLORS["negative"],
        label="Straight line from open to close",
    )
    ax.set_title(label)
    # 显示文字：在窗口中的位置
    ax.set_xlabel("Position in the window")
# 显示文字：相对窗口起点的价格变动（百分比）
axes[0].set_ylabel("Price relative to the window open, percent")
axes[0].legend(fontsize=7, loc="lower left")

# 显示文字：起点相同、终点相近，二阶项方向相反
fig.suptitle("Same start, same end, opposite level-two terms")
# 显示文字：两幅图共用纵轴，各绘一个二十个交易日窗口的价格相对起点的变化。两者都从零附近出发，结束也接近零，虚线连接窗口首尾。左侧路径在窗口中段高出直线几个百分点后回落，右侧路径先更大幅度跌到线下，随后回升。
show_with_alt(
    fig,
    "Two panels showing the price path of one twenty-session window each, measured "
    "relative to where the window opened, on a shared vertical scale. Both start and end "
    "at about zero, marked by a dashed line joining each window's open to its close. The "
    "left path rises several percent above that line through the middle of the window and "
    "comes back; the right path falls further below it and comes back.",
)

# %%
comparison = []
for label, path in example.items():
    depth_two = esig.stream2sig(path, 2)
    comparison.append(
        {
            "window": label,
            "level one, price": float(esig.stream2sig(path, 1)[1 + PRICE]),
            "time then price": level_two(depth_two, TIME, PRICE, PATH_DIMENSION),
            "price then time": level_two(depth_two, PRICE, TIME, PATH_DIMENSION),
            "signed area": signed_area(depth_two, PRICE, TIME, PATH_DIMENSION),
        }
    )
display(pd.DataFrame(comparison))

# %% [markdown]
# 两条路径的一阶项都接近零，所以单凭窗口收益无法区分。但时间与价格组成的两个二阶项在两窗口中互换次序。两项之差，即图中路径与虚线之间有向面积的两倍，在主要位于连线上方的窗口为正，主要位于下方的窗口为负。

# %% [markdown]
# <a id="computing-the-features"></a>
#
# ## 计算特征


# %%
def signature_features(paths: np.ndarray, depth: int, log_form: bool) -> np.ndarray:
    # 中文说明
    # 计算普通签名或对数签名，每条路径一行。
    """Signatures, or log-signatures, one row per path."""
    transform = esig.stream2logsig if log_form else esig.stream2sig
    return np.array([transform(path, depth) for path in paths])


spy_signatures = signature_features(spy_paths, SIGNATURE_DEPTH, log_form=False)
spy_logsignatures = signature_features(spy_paths, SIGNATURE_DEPTH, log_form=True)

# 显示文字：深度 `{SIGNATURE_DEPTH}` 的完整签名：每个窗口 `{spy_signatures.shape[1]}` 项
print(f"Full signature at depth {SIGNATURE_DEPTH}: {spy_signatures.shape[1]} terms per window")
# 显示文字：深度 `{SIGNATURE_DEPTH}` 的对数签名：每个窗口 `{spy_logsignatures.shape[1]}` 项
print(f"Log-signature at depth {SIGNATURE_DEPTH}: {spy_logsignatures.shape[1]} terms per window")

# %% [markdown]
# <a id="what-to-compare-against"></a>
#
# ## 用什么作比较基准？
#
# 只有与人们原本会从同一窗口手工提取的特征比较，才知道签名是否带来额外价值。下面七项涵盖总收益、波动程度、方向变化、路径走过的累计距离，以及距离窗口极值有多远。


# %%
def shape_features(paths: np.ndarray) -> np.ndarray:
    # 中文说明
    # 从同一批窗口手工构造七种摘要，作为对照。
    """Seven hand-built summaries of the same windows, for comparison."""
    rows = []
    for path in paths:
        price = path[:, 1]
        steps = np.diff(price)
        midpoint = len(price) // 2
        rows.append(
            [
                price[-1] - price[0],  # 窗口收益
                np.std(steps),  # 每日变动的离散程度
                (price[-1] - price[midpoint]) - (price[midpoint] - price[0]),  # 变化节奏的改变
                np.max(price) - price[-1],  # 低于窗口最高点的距离
                price[-1] - np.min(price),  # 高于窗口最低点的距离
                np.mean(price) - np.median(price),  # 路径所经各水平的不对称程度
                np.sum(np.abs(steps)),  # 累计走过的距离
            ]
        )
    return np.array(rows)


spy_shape = shape_features(spy_paths)
# 显示文字：手工特征：每个窗口 `{spy_shape.shape[1]}` 项
print(f"Hand-built features: {spy_shape.shape[1]} per window")

# %% [markdown]
# <a id="splitting-overlapping-windows"></a>
#
# ## 如何划分重叠窗口
#
# 相邻窗口除一个观测外全部重叠，每个目标还延伸到窗口末尾之后 `FORECAST_HORIZON` 个交易日。若仅在一个索引位置直接切开，训练侧一些窗口的目标就会用到测试侧日期。应在每处分界删去「窗口长度加前瞻期限再减一」这么多个窗口样本作为隔离带，以消除跨界重叠。

# %%
PURGE = WINDOW_SIZE + FORECAST_HORIZON - 1
TRAIN_SHARE, VALIDATION_SHARE = 0.7, 0.15


def split_indices(n: int) -> dict[str, slice]:
    # 中文说明
    # 为训练、验证和测试分别划段，并在每处分界设置剔除间隔。
    """Training, validation and test slices with a purge gap at each boundary."""
    train_end = int(TRAIN_SHARE * n)
    validation_start = train_end + PURGE
    validation_end = validation_start + int(VALIDATION_SHARE * n)
    return {
        "train": slice(0, train_end),
        "validation": slice(validation_start, validation_end),
        "test": slice(validation_end + PURGE, n),
    }


spy_splits = split_indices(len(spy_paths))
# 显示文字：SPY 窗口：
# 显示文字：两处分界共剔除 `{2 * PURGE}` 个
print(
    "SPY windows: "
    + ", ".join(
        f"{name} {len(range(*part.indices(len(spy_paths)))):,}" for name, part in spy_splits.items()
    )
    + f"; {2 * PURGE} dropped at the two boundaries"
)

# %% [markdown]
# <a id="the-comparison-over-four-symbols"></a>
#
# ## 在四只证券上比较
#
# 对一只证券只划分一次，会得到三个分数，却没有可衡量其波动的参照，因此两个分数的差异很难解释。在四只证券上重复可得到四个配对差值，数量虽少，至少可以观察差值的离散程度。
#
# 学习器采用固定参数的梯度提升树集成，用来测量特征携带的信息，不作为可直接上线的模型。调参是第 12 章的主题。


# %%
def evaluate(features: np.ndarray, targets: np.ndarray, splits: dict[str, slice]) -> dict:
    # 中文说明
    # 在训练段拟合，报告测试段的拟合表现与排序一致程度。
    """Fit on the training slice; report fit and rank agreement on the test slice."""
    model = GradientBoostingRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.1, random_state=SEED
    )
    model.fit(features[splits["train"]], targets[splits["train"]])
    predictions = model.predict(features[splits["test"]])
    return {
        "train_r2": r2_score(targets[splits["train"]], model.predict(features[splits["train"]])),
        "test_r2": r2_score(targets[splits["test"]], predictions),
        "test_ic": pooled_ic(predictions, targets[splits["test"]]),
        "model": model,
    }


# %%
FEATURE_SETS = ["hand-built", "log-signature", "both"]

per_symbol = []
fitted = {}
for symbol in SYMBOLS:
    paths, targets, _ = build_paths(
        etfs.filter(pl.col("symbol") == symbol), WINDOW_SIZE, FORECAST_HORIZON
    )
    hand = shape_features(paths)
    signature = signature_features(paths, SIGNATURE_DEPTH, log_form=True)
    splits = split_indices(len(paths))

    for name, matrix in zip(FEATURE_SETS, [hand, signature, np.hstack([hand, signature])]):
        outcome = evaluate(matrix, targets, splits)
        per_symbol.append(
            {
                "symbol": symbol,
                "features": name,
                "train R2": outcome["train_r2"],
                "test R2": outcome["test_r2"],
                "test IC": outcome["test_ic"],
            }
        )
        fitted[(symbol, name)] = outcome["model"]

results = pd.DataFrame(per_symbol)
display(results.pivot(index="symbol", columns="features", values="test IC").round(4))

# %%
paired = results.pivot(index="symbol", columns="features", values="test IC")
difference = paired["both"] - paired["hand-built"]
# 显示文字：测试 IC 的增量：两组特征合用减去仅用手工特征。
print("Test IC, both feature sets minus the hand-built ones alone:")
# 显示文字：各证券：`{', '.join((f'{s} {d:+.4f}' for (s, d) in difference.items()))}`
print(f"  per symbol: {', '.join(f'{s} {d:+.4f}' for s, d in difference.items())}")
# 显示文字：均值 `{difference.mean():+.4f}`，差值标准差 `{difference.std():.4f}`
print(
    f"  mean {difference.mean():+.4f}, standard deviation of the differences {difference.std():.4f}"
)
# 显示文字：加入签名后 IC 提高的证券数：共 `{len(difference)}` 只，其中 `{(difference > 0).sum()}` 只
print(
    f"  symbols where adding signatures raised the IC: {(difference > 0).sum()} of {len(difference)}"
)

# %% [markdown]
# 先看最后一行，再看均值。这次比较只能说明，在四只证券、每只一次划分中，加入签名使排序一致程度提高了几次；差值的离散程度则说明单只证券的结果与四者平均值可能相距多远。这不能证明两组特征的普遍优劣。四个差值本来就分散，即使专门设计来区分两组也未必足够，何况每只证券只贡献一次划分，没有多次划分结果的分布。
#
# 拟合指标揭示另一面。各证券和特征组合的样本外 $R^2$ 都接近或低于零，这正是预测日收益的常见状态，也解释了为什么更值得读的是排序一致程度。

# %%
display(results.pivot(index="symbol", columns="features", values="test R2").round(4))

# %% [markdown]
# <a id="where-the-model-looks"></a>
#
# ## 模型主要用到了哪些列？
#
# 不纯度重要性是某列在各次分裂中让分裂准则下降的累计量，每次按到达该节点的样本数加权。它不等于分裂次数，在根节点只用一次的列可能超过在深层用了十次的列。它只描述当前拟合模型和这些窗口，不能说明哪些特征导致了收益。如果其他列包含相同信息，一列也可能分数很低。

# %%
combined_model = fitted[("SPY", "both")]
n_hand = spy_shape.shape[1]
importances = combined_model.feature_importances_
labels = [f"hand {i}" for i in range(n_hand)] + [
    f"signature {i}" for i in range(spy_logsignatures.shape[1])
]

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

ax = axes[0]
ax.bar(
    ["Hand-built", "Log-signature"],
    [importances[:n_hand].sum(), importances[n_hand:].sum()],
    color=[COLORS["blue"], COLORS["copper"]],
)
# 显示文字：不纯度下降总量
ax.set_ylabel("Total impurity reduction")
# 显示文字：各特征族占不纯度下降总量的比例
ax.set_title("Share of the impurity reduction by family")

ax = axes[1]
TOP_TERMS = 15
order = np.argsort(importances)[-TOP_TERMS:]
ax.barh(
    [labels[i] for i in order],
    importances[order],
    color=[COLORS["blue"] if i < n_hand else COLORS["copper"] for i in order],
)
# 显示文字：不纯度下降量
ax.set_xlabel("Impurity reduction")
# 显示文字：重要性最高的 `{TOP_TERMS}` 列
ax.set_title(f"The {TOP_TERMS} highest-importance columns")
ax.tick_params(axis="y", labelsize=6)

# 显示文字：两组特征均有贡献，重要性没有集中在单一组
fig.suptitle("Both families are used, and neither dominates the importance")
per_column = {
    "hand-built": importances[:n_hand].sum() / n_hand,
    "log-signature": importances[n_hand:].sum() / (len(importances) - n_hand),
}
# 显示文字：两图展示同时使用两组特征拟合的 SPY 模型。左图各族一根柱，高度相近，签名族略高；右图按重要性列出前十五个特征，手工列与签名列交错出现。
show_with_alt(
    fig,
    "Two panels for the SPY model fitted on both feature families. The left panel has two "
    "bars, one per family, of comparable height with the signature family somewhat taller. "
    "The right panel is a horizontal bar chart of the fifteen highest-importance columns, "
    "with hand-built and signature columns interleaved rather than separated.",
)

# %%
# 显示文字：每列平均带来的不纯度下降量：
print(
    "Mean impurity reduction per column: "
    + ", ".join(f"{name} {value:.4f}" for name, value in per_column.items())
)

# %% [markdown]
# 把左图读成排名之前，应先看两组各有多少列。对数签名的列数为手工特征的两倍，因此占总量份额较大，部分可能只是因为列多。上方的每列平均值排除了这种数量影响。

# %% [markdown]
# <a id="across-assets-not-just-across-time"></a>
#
# ## 从跨时间扩展到跨资产
#
# 将同样方法用于多个资产时，让各资产的累计收益各占一个坐标。在二阶上为两资产配对，同样的有向面积就能描述这对资产在累计收益平面内共同画出的环。
#
# 符号不能简单解释为哪个资产先动。环的方向既取决于两次移动的顺序，也取决于各自的涨跌方向。即使都是第一只先动、第二只后动，如果前者先跌而后者后涨，绕行方向就与两者先后都上涨的情况相反。下面用四种情况具体说明，所以后文统计的是有向面积为正的窗口数，不是某资产领先的窗口数。

# %%
CASE_STEPS = 40
case_time = np.linspace(0, 1, CASE_STEPS).reshape(-1, 1)


def two_step_path(first_move: float, second_move: float) -> np.ndarray:
    # 中文说明
    # 构造前半段仅第一坐标移动、后半段仅第二坐标移动的路径。
    """A path where coordinate one moves over the first half and coordinate two over the second."""
    half = CASE_STEPS // 2
    one, two = np.zeros(CASE_STEPS), np.zeros(CASE_STEPS)
    one[:half] = np.linspace(0, first_move, half)
    one[half:] = first_move
    two[half:] = np.linspace(0, second_move, CASE_STEPS - half)
    return np.hstack([case_time, one.reshape(-1, 1), two.reshape(-1, 1)])


display(
    pd.DataFrame(
        [
            {
                "first coordinate moves": "up" if a > 0 else "down",
                "second coordinate moves": "up" if b > 0 else "down",
                "order": "first, then second",
                "signed area": signed_area(
                    esig.stream2sig(two_step_path(a, b), 2), 1, 2, PATH_DIMENSION
                ),
            }
            for a in (0.05, -0.05)
            for b in (0.05, -0.05)
        ]
    )
)


# %%
def cross_asset_paths(frame: pl.DataFrame, symbols: list[str], window_size: int):
    # 中文说明
    # 构造由时间以及每个证券各自累计收益作为坐标的窗口。
    """Windows whose coordinates are time and one cumulative return per symbol."""
    wide = (
        frame.pivot(on="symbol", index="timestamp", values="close").sort("timestamp").drop_nulls()
    )
    wide = wide.with_columns(
        [(pl.col(symbol).pct_change()).alias(f"{symbol}_return") for symbol in symbols]
    ).drop_nulls()

    returns = wide.select([f"{symbol}_return" for symbol in symbols]).to_numpy()
    stamps = wide["timestamp"].to_numpy()
    time_axis = np.linspace(0, 1, window_size).reshape(-1, 1)

    paths, ends = [], []
    for start in range(len(wide) - window_size + 1):
        block = returns[start : start + window_size]
        paths.append(np.hstack([time_axis, np.cumsum(block, axis=0)]))
        ends.append(stamps[start + window_size - 1])
    return np.array(paths), np.array(ends)


CROSS_ASSET_DEPTH = 2  # 领先滞后项位于二阶，此处路径维数 d 也较大

cross_paths, cross_ends = cross_asset_paths(etfs, SYMBOLS, WINDOW_SIZE)
# 显示文字：跨资产窗口数：`{len(cross_paths):,}`，路径维数：`{cross_paths.shape[2]}`
print(f"Cross-asset windows: {len(cross_paths):,}, path dimension {cross_paths.shape[2]}")

# %%
cross_dimension = cross_paths.shape[2]
# 坐标 0 表示时间，各证券的坐标编号为其在 SYMBOLS 中的位置加一。
LEADER, FOLLOWER = SYMBOLS.index("QQQ") + 1, SYMBOLS.index("SPY") + 1

lead_lag = np.array(
    [
        signed_area(esig.stream2sig(path, CROSS_ASSET_DEPTH), LEADER, FOLLOWER, cross_dimension)
        for path in cross_paths
    ]
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(cross_ends, lead_lag, linewidth=0.6, color=COLORS["blue"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
# 显示文字：QQQ 相对 SPY 的有向面积
ax.set_ylabel("Signed area, QQQ against SPY")
# 显示文字：窗口结束的交易日
ax.set_xlabel("Session the window ends")
# 显示文字：有向面积频繁变号，没有持续方向
ax.set_title("The signed area changes sign constantly and has no persistent direction")
# 显示文字：单条序列覆盖整个样本，表示每个二十个交易日窗口内 QQQ 与 SPY 累计收益路径形成的有向面积。该量围绕零波动，没有明显趋势，2020 年初摆动最大。
show_with_alt(
    fig,
    "A single series over the whole sample showing the signed area between the QQQ and SPY "
    "cumulative return paths inside each twenty-session window. It oscillates around zero "
    "with no visible trend, with its widest swings in early 2020.",
)

# %%
# 显示文字：有向面积为正的窗口：共 `{len(lead_lag):,}` 个，其中 `{(lead_lag > 0).sum():,}` 个
print(f"Windows with a positive signed area: {(lead_lag > 0).sum():,} of {len(lead_lag):,}")
# 显示文字：有向面积均值 `{lead_lag.mean():+.5f}`，标准差 `{lead_lag.std():.5f}`
print(f"Mean signed area: {lead_lag.mean():+.5f}, standard deviation {lead_lag.std():.5f}")

# %% [markdown]
# 正负面积几乎各占一半，均值也接近零，符合两个联动的宽基股票指数的特征：两条路径不断交叉，而非长期只向同一方向绕行。这个项可作为随窗口变号的条件输入。若要把某个窗口的符号读为「QQQ 领先」，还须知道两资产分别朝哪个方向移动，而符号本身不含完整信息。

# %% [markdown]
# <a id="when-a-signature-is-worth-the-trouble"></a>
#
# ## 哪些情况下值得计算签名？
#
# **路径的形状必须有意义。** 签名按几何形态区分窗口，适用于形态本身就是信号的场景。例如选择日内执行时机、辨认形成特定日内轮廓的对冲订单流，或区分终点虽相同的缓慢趋势与剧烈反转。
#
# **窗口既要长到足以形成形态，又要短到仍可视为一个形态。** 二十个日频交易日已属较短一端。该方法通常更多用于日内窗口。
#
# **主要成本在维数。** 随坐标增多，签名项数按 $d^K$ 增长，几乎不随观测数量增加。给路径添一只资产较贵，添加观测相对便宜。由于对重新参数化不变，非等间距观测也不是根本障碍。
#
# **从二阶对数签名起步。** 加入三阶会显著增加列数，很多项却难以解释，常见结果是模型面前的列超过它能有效利用的数量。
#
# **了解签名解决不了什么。** 如果信号本就在水平或总收益中，签名不过是把已有的一个数写得更长，而且各项通常比移动平均难解释得多。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本笔记本生成的特征
#
# | 列组 | 内容 | 是否只用当时及此前信息 |
# |---|---|---|
# | `log-signature` 项 | 回看窗口的形状，各坐标在窗口内归一化 | 是 |
# | 二阶时间与价格项 | 相对首尾弦线偏离多远、持续多久 | 是 |
# | 二阶价格与成交量项 | 价格与成交量共同画出的环的方向 | 是 |
# | 跨资产二阶项 | 两项资产共同画出的环的方向 | 是 |
#
# 每一项均由历史窗口计算，且所有坐标都以该窗口首个观测归一化。因此标在某个交易日的特征，到该日收盘时即可算出。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **路径签名保留了汇总统计量丢失的联合几何信息。** 一阶项是每个坐标的总变化，这是普通特征集已经包含的信息。二阶项刻画坐标对之间的有向面积，单独对各坐标计算特征无法得到这种信息。
# 2. **时间坐标不可省略。** 如果不加入时间坐标，单一价格路径先上涨再跌回起点，其签名就与价格始终未动的路径相同。
# 3. **使用对数签名。** 完整签名的各项满足一些恒等式，其中大部分项都是冗余的，因此对数签名用少得多的列就能保留相同的信息。
# 4. **增加深度所需的额外列数随坐标数呈指数增长。** 两个坐标、深度为三时，计算代价很小；五个坐标、深度为三时，每个窗口就有 156 列。
# 5. **单只证券上的一次数据划分不足以判定两组特征的优劣。** 四只证券给出四个配对差值，可以结合差值的分散程度解读结果。这足以说明一组特征在这四次比较中有几次带来了改善，却不足以断言它通常都有效。
#
# **已知局限。** 比较只使用一个参数固定的学习器，因此衡量的是该学习器能从特征中提取多少信息，无法据此判断特征包含的全部信息。四只证券来自同一资产类别，每只证券只做一次划分，样本量小且样本之间相关。由于窗口重叠，拟合统计量和排序一致性都不具备显著性检验所需的独立性。比较也没有计入交易成本、换手率或策略容量，因此无法据此判断排序一致性的差异是否值得交易。
#
# **上一篇**：`04_kalman_filter` 和 `05_spectral_features` 介绍另外两种概括序列的方法。
# **下一篇**：`07_arima_features` 在窗口内拟合模型，而非对窗口内的序列做变换。
