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
# <a id="preprocessing-pipeline"></a>
#
# # 数据预处理流程
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应小节**：7.1 数据预处理与编码
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本篇为需要清洗的数据集动手实施**数据清洗**，并演示**遵守数据切分边界的预处理**。核心教学示例是 `SplitAwarePreprocessor` 类，它可以防止前视偏差。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 应用取值约束过滤、尖峰检测和缩尾处理。
# 2. 理解预处理为何只能在训练数据上拟合。
# 3. 实现可复用的 `SplitAwarePreprocessor` 类。
# 4. 清洗美国股票与 ETF 数据集，并保留可供审计的记录。
# 5. 对齐采样频率不同的数据集。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# §7.1 强调**预处理选择会影响模型的有效性**。在全量数据上拟合缩放器或编码器会引入前视偏差。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `01_data_quality_diagnostics` 给出初始覆盖率和异常值计数，说明本篇各清洗步骤的依据。
# - 熟悉考虑信息泄漏的数据切分方法（第 6 章 §6.3）。
# - 了解 Polars 表达式和 Jupytext 的百分号格式笔记本。
#
# <a id="data-contract"></a>
#
# ## 数据约定
#
# - **输入**：加载器提供的原始数据集。
# - **输出**：内存中经过清洗的 DataFrame（供教学演示，不写入持久化存储）。

# %%
# 中文说明
# 数据预处理流程：在清洗数据集时遵守训练与测试的切分边界。
"""Preprocessing Pipeline - Clean datasets with split-aware processing."""

from __future__ import annotations

import pickle
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import display
from ml4t.engineer.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

from data import (
    load_crypto_perps,
    load_crypto_premium,
    load_etfs,
    load_firm_characteristics,
    load_us_equities,
)
from utils.reproducibility import set_global_seeds
from utils.style import show_with_alt

# %% tags=["parameters"]
# 生产环境默认值
SEED = 42
US_EQUITIES_START_DATE = "1970-01-01"
ETF_START_DATE = "2015-01-01"
CRYPTO_START_DATE = "2021-01-01T00:00:00+00:00"
FIRM_CHARACTERISTICS_START_DATE = "1990-01-01"

# %%
set_global_seeds(SEED)


# %%
def ensure_symbol_alias(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 需要时以证券代码列名提供规范资产标识符。
    """Expose canonical asset identifiers under the symbol name when needed."""
    if "asset" in df.columns and "symbol" not in df.columns:
        return df.with_columns(pl.col("asset").alias("symbol"))
    return df


# %%
def filter_from_start(df: pl.DataFrame, time_col: str, start_value: str) -> pl.DataFrame:
    # 中文说明
    # 按起始日期过滤，避免时间单位或时区不匹配。
    """Apply a start-date filter without timezone/unit mismatches."""
    start_date = datetime.fromisoformat(start_value).date()
    dtype = df.schema[time_col]
    if dtype == pl.Date:
        return df.filter(pl.col(time_col) >= pl.lit(start_date).cast(pl.Date))
    return df.filter(pl.col(time_col).dt.date() >= pl.lit(start_date).cast(pl.Date))


# %% [markdown]
# <a id="preprocessing-utilities"></a>
#
# ## 预处理工具
#
# 用于常见数据清洗操作的可复用函数。


# %% [markdown]
# <a id="remove-duplicates"></a>
#
# ### 删除重复记录
#
# 通过可配置策略处理完全重复和近似重复的行。


# %%
def remove_duplicates(
    df: pl.DataFrame,
    key_cols: list[str],
    strategy: Literal["keep_first", "keep_last", "drop_all"] = "keep_last",
) -> tuple[pl.DataFrame, int]:
    # 中文说明
    # 按键列删除重复记录。
    #
    # 参数：
    #     df：输入 DataFrame。
    #     key_cols：确定唯一性的列。
    #     strategy：处理重复记录的方式。
    #         - keep_first：保留首次出现的记录。
    #         - keep_last：保留最后一次出现的记录。
    #         - drop_all：重复键对应的记录一律删除。
    #
    # 返回：
    #     元组（清洗后的 DataFrame，删除的行数）。
    """Remove duplicate rows based on key columns.

    Args:
        df: Input DataFrame
        key_cols: Columns that define uniqueness
        strategy: How to handle duplicates
            - keep_first: Keep first occurrence
            - keep_last: Keep last occurrence
            - drop_all: Remove all duplicates

    Returns:
        Tuple of (cleaned DataFrame, number of rows removed)
    """
    original_len = len(df)

    if strategy == "keep_first":
        result = df.unique(subset=key_cols, keep="first")
    elif strategy == "keep_last":
        result = df.unique(subset=key_cols, keep="last")
    else:  # drop_all：删除重复键的所有记录
        # 统计出现次数，仅保留只出现一次的记录
        counts = df.group_by(key_cols).len()
        unique_keys = counts.filter(pl.col("len") == 1).drop("len")
        result = df.join(unique_keys, on=key_cols, how="inner")

    n_removed = original_len - len(result)
    return result, n_removed


# %% [markdown]
# <a id="fill-expected-gaps"></a>
#
# ### 填补预期缺口
#
# 区分可预期的缺口（周末、节假日）与非预期缺口。


# %%
def fill_expected_gaps(
    df: pl.DataFrame,
    time_col: str,
    symbol_col: str | None,
    method: Literal["ffill", "interpolate", "flag_only"] = "flag_only",
    max_gap_days: int = 5,
) -> pl.DataFrame:
    # 中文说明
    # 处理时间序列数据中的缺口。
    #
    # 参数：
    #     df：输入 DataFrame。
    #     time_col：时间列名。
    #     symbol_col：证券代码列，单资产时为 None。
    #     method：缺口处理方法。
    #         - ffill：用前一个值填充。
    #         - interpolate：线性插值。
    #         - flag_only：添加标记列，不做填充。
    #     max_gap_days：允许填充的最大缺口天数，更长的缺口予以标记。
    #
    # 返回：
    #     经过缺口处理的 DataFrame。
    """Handle gaps in time series data.

    Args:
        df: Input DataFrame
        time_col: Time column name
        symbol_col: Symbol column (None for single asset)
        method: How to handle gaps
            - ffill: Forward fill
            - interpolate: Linear interpolation
            - flag_only: Add flag column without filling
        max_gap_days: Maximum gap to fill (longer gaps are flagged)

    Returns:
        DataFrame with gaps handled
    """
    # 添加缺口标记列
    if symbol_col and symbol_col in df.columns:
        result = df.sort([symbol_col, time_col]).with_columns(
            prev_date=pl.col(time_col).shift(1).over(symbol_col),
        )
    else:
        result = df.sort(time_col).with_columns(
            prev_date=pl.col(time_col).shift(1),
        )

    # 以天数计算缺口
    result = result.with_columns(gap_days=(pl.col(time_col) - pl.col("prev_date")).dt.total_days())

    # 标记非预期缺口（日频数据超过 1 天，同时考虑周末）
    result = result.with_columns(
        is_gap=(pl.col("gap_days") > max_gap_days) & pl.col("prev_date").is_not_null()
    )

    # 清理临时列
    result = result.drop(["prev_date", "gap_days"])

    return result


# %% [markdown]
# <a id="apply-domain-filters"></a>
#
# ### 应用取值约束过滤器
#
# 删除包含不可能值的行，例如价格为负、成交量为零等。


# %%
def apply_domain_filters(
    df: pl.DataFrame,
    rules: dict[str, Callable[[pl.Expr], pl.Expr]],
) -> tuple[pl.DataFrame, dict[str, int]]:
    # 中文说明
    # 根据取值约束验证数据，过滤无效记录。
    #
    # 参数：
    #     df：输入 DataFrame。
    #     rules：以 {rule_name: filter_expression} 为结构的字典。表达式返回 True 表示该行应当保留。
    #
    # 返回：
    #     元组（过滤后的 DataFrame，各条规则删除的行数）。
    #
    # 示例：
    #     >>> rules = {
    #     ...     "positive_close": lambda c: pl.col("close") > 0,
    #     ...     "non_negative_volume": lambda c: pl.col("volume") >= 0,
    #     ... }
    #     >>> clean_df, removed = apply_domain_filters(df, rules)
    """Apply domain validation rules and filter invalid rows.

    Args:
        df: Input DataFrame
        rules: Dictionary of {rule_name: filter_expression}
               Expression should return True for rows to KEEP

    Returns:
        Tuple of (filtered DataFrame, counts of removed rows per rule)

    Example:
        >>> rules = {
        ...     "positive_close": lambda c: pl.col("close") > 0,
        ...     "non_negative_volume": lambda c: pl.col("volume") >= 0,
        ... }
        >>> clean_df, removed = apply_domain_filters(df, rules)
    """
    removed_counts = {}
    result = df

    for rule_name, filter_fn in rules.items():
        pre_len = len(result)
        result = result.filter(filter_fn(None))
        removed_counts[rule_name] = pre_len - len(result)

    return result, removed_counts


# %% [markdown]
# <a id="spike-filter"></a>
#
# ### 尖峰过滤器
#
# 检测并标记单根行情柱上的价格反转，这些反转可能是数据错误。


# %%
def spike_filter(
    df: pl.DataFrame,
    price_col: str = "close",
    threshold: float = 0.5,
    symbol_col: str | None = "symbol",
    time_col: str = "timestamp",
    action: Literal["flag", "remove", "replace"] = "flag",
) -> pl.DataFrame:
    # 中文说明
    # 检测和处理价格尖峰（单根行情柱上的反转）。
    #
    # 尖峰的定义：
    # - 收益率 > threshold（例如上涨 50%）。
    # - 紧接着的收益率 < -threshold/(1+threshold)，价格随即回落。
    #
    # 参数：
    #     df：输入 DataFrame。
    #     price_col：待检查的价格列。
    #     threshold：认定尖峰的最低收益率。
    #     symbol_col：面板数据的证券代码列。
    #     time_col：用于排序的时间列。
    #     action：尖峰处理方式。
    #         - flag：添加 is_spike 标记列。
    #         - remove：删除尖峰所在行。
    #         - replace：用插值替代尖峰值。
    #
    # 返回：
    #     已处理尖峰的 DataFrame。
    """Detect and handle price spikes (single-bar reversals).

    A spike is defined as:
    - Return > threshold (e.g., 50% up)
    - Followed by return < -threshold/(1+threshold) (reverting back)

    Args:
        df: Input DataFrame
        price_col: Price column to check
        threshold: Minimum return to be considered a spike
        symbol_col: Symbol column for panel data
        time_col: Time column for sorting
        action: How to handle spikes
            - flag: Add is_spike column
            - remove: Remove spike rows
            - replace: Replace spike with interpolated value

    Returns:
        DataFrame with spikes handled
    """
    # 计算收益率
    if symbol_col and symbol_col in df.columns:
        result = df.sort([symbol_col, time_col]).with_columns(
            ret=pl.col(price_col).pct_change().over(symbol_col),
            ret_next=pl.col(price_col).pct_change().shift(-1).over(symbol_col),
        )
    else:
        result = df.sort(time_col).with_columns(
            ret=pl.col(price_col).pct_change(),
            ret_next=pl.col(price_col).pct_change().shift(-1),
        )

    # 检测尖峰（价格剧烈变化后迅速反转）
    reversion_threshold = -threshold / (1 + threshold)
    result = result.with_columns(
        is_spike=((pl.col("ret") > threshold) & (pl.col("ret_next") < reversion_threshold))
        | ((pl.col("ret") < -threshold / (1 + threshold)) & (pl.col("ret_next") > threshold))
    )

    if action == "remove":
        result = result.filter(~pl.col("is_spike"))
    elif action == "replace":
        # 以前后两个价格的几何平均数替换
        if symbol_col and symbol_col in df.columns:
            result = result.with_columns(
                pl.when(pl.col("is_spike"))
                .then(
                    (
                        pl.col(price_col).shift(1).over(symbol_col)
                        * pl.col(price_col).shift(-1).over(symbol_col)
                    ).sqrt()
                )
                .otherwise(pl.col(price_col))
                .alias(price_col)
            )
        else:
            result = result.with_columns(
                pl.when(pl.col("is_spike"))
                .then((pl.col(price_col).shift(1) * pl.col(price_col).shift(-1)).sqrt())
                .otherwise(pl.col(price_col))
                .alias(price_col)
            )

    # 清理临时列
    result = result.drop(["ret", "ret_next"])

    return result


# %% [markdown]
# <a id="winsorize-panel"></a>
#
# ### 面板数据缩尾
#
# 在保持面板结构的前提下，将各百分位阈值之外的极端值截到边界上。


# %%
def winsorize_panel(
    df: pl.DataFrame,
    fields: list[str],
    limits: tuple[float, float] = (0.01, 0.99),
    by_period: bool = True,
    period_col: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 按百分位上下界对极端值做缩尾（截断）。
    #
    # 参数：
    #     df：输入 DataFrame。
    #     fields：要进行缩尾的列。
    #     limits：以 (lower_percentile, upper_percentile) 表示的上下界。
    #     by_period：为 True 时按时段分别计算界限（横截面缩尾）。
    #     period_col：横截面缩尾所用的分组列。
    #
    # 返回：
    #     含缩尾后数值的 DataFrame。
    """Winsorize (clip) extreme values at percentile bounds.

    Args:
        df: Input DataFrame
        fields: Columns to winsorize
        limits: (lower_percentile, upper_percentile) bounds
        by_period: If True, compute bounds per time period (cross-sectional)
        period_col: Column to group by for cross-sectional winsorization

    Returns:
        DataFrame with winsorized values
    """
    result = df

    for col_name in fields:
        if col_name not in df.columns:
            continue

        if by_period:
            # 横截面缩尾（逐日期）
            bounds = df.group_by(period_col).agg(
                [
                    pl.col(col_name).quantile(limits[0]).alias("lower"),
                    pl.col(col_name).quantile(limits[1]).alias("upper"),
                ]
            )
            result = result.join(bounds, on=period_col, how="left")
            result = result.with_columns(
                pl.when(pl.col(col_name) < pl.col("lower"))
                .then(pl.col("lower"))
                .when(pl.col(col_name) > pl.col("upper"))
                .then(pl.col("upper"))
                .otherwise(pl.col(col_name))
                .alias(col_name)
            ).drop(["lower", "upper"])
        else:
            # 全局缩尾
            lower = df[col_name].quantile(limits[0])
            upper = df[col_name].quantile(limits[1])
            result = result.with_columns(pl.col(col_name).clip(lower, upper))

    return result


# %% [markdown]
# ## SplitAwarePreprocessor
#
# 本篇的核心教学示例是一个预处理类：它**只在训练数据上学习参数**，再将这些参数应用于验证集和测试集。
#
# 这样可防止下列操作产生前视偏差：
# - 缩放（均值和标准差只从训练集计算）。
# - 填补（中位数或众数只从训练集计算）。
# - 编码（类别词表只用训练集构建）。


# %%
@dataclass
class SplitAwarePreprocessor:
    # 中文说明
    # 只在训练数据上拟合的预处理器，用于防止前视偏差。
    #
    # 基本原则：预处理用到的任何统计量（均值、标准差、中位数及编码器的类别词表）都必须仅由训练数据确定。
    #
    # 示例：
    #     >>> preprocessor = SplitAwarePreprocessor(
    #     ...     scale_cols=["returns", "volume"],
    #     ...     winsorize_cols=["returns"],
    #     ... )
    #     >>> preprocessor.fit(train_df)
    #     >>> train_processed = preprocessor.transform(train_df)
    #     >>> test_processed = preprocessor.transform(test_df)
    """Preprocessor that fits on training data only to prevent lookahead bias.

    Key principle: Any statistic used for preprocessing (mean, std, median,
    encoder vocabulary) must be computed on training data only.

    Example:
        >>> preprocessor = SplitAwarePreprocessor(
        ...     scale_cols=["returns", "volume"],
        ...     winsorize_cols=["returns"],
        ... )
        >>> preprocessor.fit(train_df)
        >>> train_processed = preprocessor.transform(train_df)
        >>> test_processed = preprocessor.transform(test_df)
    """

    # 配置
    scale_cols: list[str] = field(default_factory=list)
    winsorize_cols: list[str] = field(default_factory=list)
    winsorize_limits: tuple[float, float] = (0.01, 0.99)
    impute_cols: list[str] = field(default_factory=list)
    impute_strategy: Literal["median", "mean", "zero"] = "median"
    rank_cols: list[str] = field(default_factory=list)

    # 拟合所得参数（由 fit 设置）
    _fitted: bool = field(default=False, init=False)
    _scale_params: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _winsorize_params: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _impute_params: dict[str, float] = field(default_factory=dict, init=False)

    def fit(self, train_df: pl.DataFrame) -> SplitAwarePreprocessor:
        # 中文说明
        # 从训练数据中学习预处理参数。
        #
        # 参数：
        #     train_df：训练集 DataFrame。
        #
        # 返回：
        #     实例自身，以支持链式调用。
        """Learn preprocessing parameters from training data.

        Args:
            train_df: Training DataFrame

        Returns:
            Self (for method chaining)
        """
        # 学习缩放参数
        for col in self.scale_cols:
            if col in train_df.columns:
                col_data = train_df[col].drop_nulls()
                self._scale_params[col] = {
                    "mean": float(col_data.mean()),
                    "std": float(col_data.std()),
                }

        # 学习缩尾上下界
        for col in self.winsorize_cols:
            if col in train_df.columns:
                col_data = train_df[col].drop_nulls()
                self._winsorize_params[col] = {
                    "lower": float(col_data.quantile(self.winsorize_limits[0])),
                    "upper": float(col_data.quantile(self.winsorize_limits[1])),
                }

        # 学习用于填补缺失的值
        for col in self.impute_cols:
            if col in train_df.columns:
                col_data = train_df[col].drop_nulls()
                if self.impute_strategy == "median":
                    self._impute_params[col] = float(col_data.median())
                elif self.impute_strategy == "mean":
                    self._impute_params[col] = float(col_data.mean())
                else:
                    self._impute_params[col] = 0.0

        self._fitted = True
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        # 中文说明
        # 将已学得的预处理变换应用于任意 DataFrame。
        #
        # 参数：
        #     df：待转换的 DataFrame。
        #
        # 返回：
        #     转换后的 DataFrame。
        """Apply learned preprocessing to any DataFrame.

        Args:
            df: DataFrame to transform

        Returns:
            Transformed DataFrame
        """
        if not self._fitted:
            raise ValueError("Preprocessor not fitted. Call fit() first.")

        result = df

        # 填补缺失值
        for col, fill_value in self._impute_params.items():
            if col in result.columns:
                result = result.with_columns(pl.col(col).fill_null(fill_value))

        # 应用缩尾
        for col, bounds in self._winsorize_params.items():
            if col in result.columns:
                result = result.with_columns(pl.col(col).clip(bounds["lower"], bounds["upper"]))

        # 应用缩放
        for col, params in self._scale_params.items():
            if col in result.columns and params["std"] > 0:
                result = result.with_columns(
                    ((pl.col(col) - params["mean"]) / params["std"]).alias(col)
                )

        # 在横截面内排名（无须拟合）
        for col in self.rank_cols:
            if col in result.columns and "timestamp" in result.columns:
                result = result.with_columns(
                    pl.col(col).rank().over("timestamp").alias(f"{col}_rank")
                )

        return result

    def fit_transform(self, train_df: pl.DataFrame) -> pl.DataFrame:
        # 中文说明
        # 一步完成拟合和变换。
        """Fit and transform in one step."""
        return self.fit(train_df).transform(train_df)

    def save(self, path: Path) -> None:
        # 中文说明
        # 将拟合后的预处理器保存到磁盘。
        """Save fitted preprocessor to disk."""
        if not self._fitted:
            raise ValueError("Cannot save unfitted preprocessor.")
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> SplitAwarePreprocessor:
        # 中文说明
        # 从磁盘载入已拟合的预处理器。
        """Load fitted preprocessor from disk."""
        with open(path, "rb") as f:
            return pickle.load(f)


# %% [markdown]
# <a id="us-equities-deep-clean"></a>
#
# ## 深度清洗美国股票数据
#
# 这是本篇最复杂的数据集，也是每个清洗步骤都能找到待处理记录的一个。依次执行四步：过滤低价股、检查取值约束、去除极端收益率，以及检测价格尖峰。

# %%
us_equities = None
try:
    us_equities = ensure_symbol_alias(load_us_equities())
    us_equities = filter_from_start(us_equities, "timestamp", US_EQUITIES_START_DATE)
    # 显示文字：已加载 `{len(us_equities):,}` 行，`{us_equities['symbol'].n_unique()}` 个证券代码
    print(f"Loaded {len(us_equities):,} rows, {us_equities['symbol'].n_unique()} symbols")
except Exception as e:
    # 显示文字：未能加载美国股票数据：`{type(e).__name__}`
    print(f"Could not load US Equities: {type(e).__name__}")

# %% [markdown]
# <a id="step-1-remove-penny-stocks"></a>
#
# ### 第 1 步：剔除低价股
#
# 价格低于 $1 的股票会引入微观结构噪声，足以主导横截面模型，应尽早过滤。

# %%
if us_equities is not None:
    original_rows = len(us_equities)
    cleaned = us_equities.filter(pl.col("close") >= 1.0)
    penny_removed = original_rows - len(cleaned)
    # 显示文字：已剔除低价股记录 `{penny_removed:,}` 行（`{100 * penny_removed / original_rows:.1f}`%）
    print(
        f"Penny stocks removed: {penny_removed:,} rows ({100 * penny_removed / original_rows:.1f}%)"
    )

# %% [markdown]
# <a id="step-2-domain-filters"></a>
#
# ### 第 2 步：取值约束过滤
#
# 剔除违反基本约束的行，例如价格为负、成交量为负，以及 OHLC 关系矛盾（最高价低于最低价等）。

# %%
if us_equities is not None:
    domain_rules = {
        "positive_prices": lambda _: (
            (pl.col("open") > 0)
            & (pl.col("high") > 0)
            & (pl.col("low") > 0)
            & (pl.col("close") > 0)
        ),
        "non_negative_volume": lambda _: pl.col("volume") >= 0,
        "ohlc_consistency": lambda _: (
            (pl.col("low") <= pl.col("open"))
            & (pl.col("low") <= pl.col("close"))
            & (pl.col("high") >= pl.col("open"))
            & (pl.col("high") >= pl.col("close"))
        ),
    }
    cleaned, removed_counts = apply_domain_filters(cleaned, domain_rules)
    for rule, count in removed_counts.items():
        if count > 0:
            # 显示文字：`{rule}`：删除 `{count:,}` 行
            print(f"{rule}: removed {count:,} rows")

# %% [markdown]
# <a id="step-3-implausibly-large-one-day-moves"></a>
#
# ### 第 3 步：大到不合理的单日涨跌
#
# 原始收益率的下界为 $-1$，所以对 $|r|$ 设定大于 1 的阈值只能在上涨时触发。`01_data_quality_diagnostics` 已用同一面板展开了这一分析：该规则捕获大多数并股，但几乎抓不到正向拆股，而正向拆股占绝大多数。
#
# 这里需要分别看两个推断方向，它们的答案不同。此步骤删除的大部分行*确实*出现在拆股日；单元通过 `split_ratio` 直接统计并打印具体数量。因此就删掉的记录而言，规则有相当的精确度。但它不能用于发现拆股，因为降低每股价格的正向拆股永远过不了阈值。不能作为事件检测器的规则，仍然可以作为过滤器；这一步只是在拟合任何缩放器之前，删掉大到不合理的向上跳跃。只要阈值大于或等于 1，被删的最小收益率就不可能是负数，而这里的阈值远高于 1。

# %%
MAX_ABS_DAILY_RETURN = 2.0

if us_equities is not None:
    cleaned = cleaned.sort(["symbol", "timestamp"]).with_columns(
        returns=pl.col("close").pct_change().over("symbol")
    )
    extreme_returns = cleaned.filter(pl.col("returns").abs() > MAX_ABS_DAILY_RETURN)
    on_a_split_day = extreme_returns.filter(
        (pl.col("split_ratio") != 1) & pl.col("split_ratio").is_not_null()
    ).height
    smallest_removed = extreme_returns["returns"].min()
    # 显示文字：|return| > `{MAX_ABS_DAILY_RETURN}` 的行数：`{len(extreme_returns):,}`
    print(f"Rows with |return| > {MAX_ABS_DAILY_RETURN}: {len(extreme_returns):,}")
    # 显示文字：其中 split_ratio 记录为拆股的行数：`{on_a_split_day:,}`
    print(f"  that split_ratio records as a split: {on_a_split_day:,}")
    if smallest_removed is None:
        # 显示文字：删除的最小收益率：无，过滤器没有删除记录
        print("  smallest return removed:             none, the filter removed nothing")
    else:
        # 显示文字：删除的最小收益率：`{smallest_removed:+.4f}`
        print(f"  smallest return removed:             {smallest_removed:+.4f}")
    cleaned = cleaned.filter(
        pl.col("returns").is_null() | (pl.col("returns").abs() <= MAX_ABS_DAILY_RETURN)
    )

# %% [markdown]
# <a id="step-4-spike-detection"></a>
#
# ### 第 4 步：尖峰检测
#
# 单根行情柱发生反转（价格剧烈变化后立即回到原位），更可能是数据错误，而非真正的价格变化。

# %%
if us_equities is not None:
    cleaned = spike_filter(cleaned, "close", threshold=0.5, action="flag")
    n_spikes = cleaned["is_spike"].sum()
    # 显示文字：标记的尖峰：`{n_spikes}`
    print(f"Flagged spikes: {n_spikes}")
    # 显示文字：最终结果：`{len(cleaned):,}` 行，`{cleaned['symbol'].n_unique()}` 个证券代码
    print(f"\nFinal: {len(cleaned):,} rows, {cleaned['symbol'].n_unique()} symbols")
    print(f"Retention: {100 * len(cleaned) / original_rows:.1f}%")
    us_equities_cleaned = cleaned

# %% [markdown]
# <a id="winsorization-effect"></a>
#
# ### 缩尾的影响
#
# 保存前，画图观察缩尾如何压缩收益率分布的尾部。这也是 §7.1 讨论稳健缩放的出发点。

# %%
if us_equities is not None:
    raw_returns = us_equities_cleaned["returns"].drop_nulls().to_numpy()
    winsorized = winsorize_panel(
        us_equities_cleaned.filter(pl.col("returns").is_not_null()),
        fields=["returns"],
        limits=(0.01, 0.99),
        by_period=False,
    )["returns"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    bin_edges = np.linspace(-0.15, 0.15, 201)
    axes[0].hist(raw_returns, bins=bin_edges, alpha=0.8)
    # 显示文字：原始收益率
    axes[0].set_title("Raw Returns")
    # 显示文字：日收益率
    axes[0].set_xlabel("Daily Return")
    axes[0].set_ylabel("Count")

    axes[1].hist(winsorized, bins=bin_edges, alpha=0.8)
    # 显示文字：缩尾后的收益率（第 1 / 99 百分位）
    axes[1].set_title("Winsorized Returns (1st/99th)")
    axes[1].set_xlabel("Daily Return")

    # 显示文字：美国股票日收益率：原始分布与在第 1 / 99 百分位缩尾后的分布
    fig.suptitle("US equities daily returns, raw and winsorized at the 1st/99th")
    # 显示文字：两张日收益率直方图并列，分箱相同，共用频数坐标轴：左侧为原始值，右侧在第 1 和第 99 百分位缩尾。两图的分布均在零附近形成尖峰，恰好为零的位置都有一个很高很窄的峰。左图稀薄的尾部延伸到绘图区边缘；右图的尾部在那里之前就止住，两个截断边界处各出现一条窄峰，来自堆到边界上的尾部观测。两图中央的大部分分布看不出差异。
    show_with_alt(
        fig,
        alt=(
            "Two histograms of daily returns side by side on identical bins and a shared "
            "count axis, raw on the left and winsorized at the 1st and 99th percentiles "
            "on the right. Both are sharply peaked at zero with a very tall narrow spike "
            "exactly at zero. The left panel's thin tails run out to the edges of the "
            "range; in the right panel they stop, and a narrow spike stands at each "
            "clipping bound where that tail mass has been piled up. The central bulk is "
            "indistinguishable between the two."
        ),
    )

# %% [markdown]
# 分布主体未受影响，变化发生在远端尾部，也不是因为删除了观测。缩尾将低于第 1 或高于第 99 百分位的每行记录重新赋值为相应的百分位数。因此左图两端的稀薄尾部在右图变成边界上的窄峰。厚尾形态在界限*以内*得以保留，界限以外的部分被两个点质量替代。这就是该方法的取舍：在截断后的序列上拟合缩放器，不会再被少数极端交易日牵动，但也无法从这个序列知道那些日子原本有多极端。
#
# 两图在恰好为零处都出现了高峰，代表收盘价完全没有变化的日子。这是原始面板本身的性质，并非缩尾所致。

# %% [markdown]
# <a id="cleaned-us-equities-summary"></a>
#
# ### 清洗后的美国股票概况
#
# 上述清洗流程用于教学演示。下游案例研究笔记本通过加载器和特征工程实施各自需要的清洗。

# %%
if us_equities is not None:
    save_cols = [
        c for c in us_equities_cleaned.columns if c not in ["returns", "is_spike", "is_gap"]
    ]
    cleaned = us_equities_cleaned.select(save_cols)
    # 显示文字：清洗后的美国股票：`{len(cleaned):,}` 行，`{cleaned['symbol'].n_unique()}` 个证券代码
    print(f"Cleaned US Equities: {len(cleaned):,} rows, {cleaned['symbol'].n_unique()} symbols")
    # 显示文字：日期范围：`{cleaned['timestamp'].min()}` 至 `{cleaned['timestamp'].max()}`
    print(f"Date range: {cleaned['timestamp'].min()} to {cleaned['timestamp'].max()}")


# %% [markdown]
# <a id="etf-universe-cleanup"></a>
#
# ## 清洗 ETF 证券池
#
# Yahoo Finance 数据有其特有的问题，包括拆股和收益分配引起的复权伪迹、证券代码变更，以及偶发的数据缺口。

# %%
etfs = None
try:
    etfs = ensure_symbol_alias(load_etfs())
    if "timestamp" in etfs.columns:
        etfs = etfs.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))
    etfs = filter_from_start(etfs, "timestamp", ETF_START_DATE)
    # 显示文字：已加载 `{len(etfs):,}` 行，`{etfs['symbol'].n_unique()}` 个证券代码
    print(f"Loaded {len(etfs):,} rows, {etfs['symbol'].n_unique()} symbols")
except Exception as e:
    # 显示文字：未能加载 ETF 数据：`{type(e).__name__}`
    print(f"Could not load ETFs: {type(e).__name__}")

# %%
if etfs is not None:
    original_rows = len(etfs)

    # 检测与常见拆股比例相符的隔夜价格跳跃
    etfs_sorted = etfs.sort(["symbol", "timestamp"]).with_columns(
        overnight_return=(pl.col("open") / pl.col("close").shift(1).over("symbol") - 1)
    )
    split_ratios = [0.5, 0.333, 0.25, 2.0, 3.0, 4.0]
    tolerance = 0.01
    potential_issues = etfs_sorted.filter(
        pl.any_horizontal(
            [(pl.col("overnight_return") - (ratio - 1)).abs() < tolerance for ratio in split_ratios]
        )
    )
    # 显示文字：复权伪迹：发现 `{len(potential_issues)}` 个疑似拆股的跳跃
    print(f"Adjustment artifacts: {len(potential_issues)} potential split-like jumps")

    # 取值约束过滤
    domain_rules = {
        "positive_prices": lambda _: pl.col("close") > 0,
        "non_negative_volume": lambda _: pl.col("volume") >= 0,
    }
    etfs_cleaned, removed_counts = apply_domain_filters(etfs_sorted, domain_rules)
    for rule, count in removed_counts.items():
        if count > 0:
            # 显示文字：`{rule}`：删除 `{count:,}` 行
            print(f"{rule}: removed {count:,} rows")

    # 缺口检查
    etfs_cleaned = fill_expected_gaps(
        etfs_cleaned, "timestamp", "symbol", method="flag_only", max_gap_days=5
    )
    n_gaps = etfs_cleaned["is_gap"].sum()
    # 显示文字：非预期缺口（>5 天）：`{n_gaps}`
    print(f"Unexpected gaps (>5 days): {n_gaps}")
    # 显示文字：最终结果：`{len(etfs_cleaned):,}` 行（保留 `{100 * len(etfs_cleaned) / original_rows:.1f}`%）
    print(
        f"Final: {len(etfs_cleaned):,} rows ({100 * len(etfs_cleaned) / original_rows:.1f}% retained)"
    )

    etfs_cleaned = etfs_cleaned.drop(["overnight_return"])

# %%
if etfs is not None:
    save_cols = [c for c in etfs_cleaned.columns if c not in ["is_gap"]]
    cleaned = etfs_cleaned.select(save_cols)
    # 显示文字：清洗后的 ETF：`{len(cleaned):,}` 行，`{cleaned['symbol'].n_unique()}` 个证券代码
    print(f"Cleaned ETFs: {len(cleaned):,} rows, {cleaned['symbol'].n_unique()} symbols")
    # 显示文字：日期范围：`{cleaned['timestamp'].min()}` 至 `{cleaned['timestamp'].max()}`
    print(f"Date range: {cleaned['timestamp'].min()} to {cleaned['timestamp'].max()}")

# %% [markdown]
# 这里的证券池经过筛选，只包含 100 只流动性较好的 ETF，因此清洗工作比美国股票轻。主要问题是 Yahoo Finance 的复权伪迹，以及节假日或代码变更附近偶发的数据缺口。


# %% [markdown]
# <a id="cross-dataset-alignment-demo"></a>
#
# ## 跨数据集对齐示例
#
# 合并不同频率的数据（如日频股票数据和月频公司特征，或 8 小时加密资产行情柱）时，对齐操作仍须确保每个时点只能见到当时可获得的信息。


# %% [markdown]
# <a id="crypto-spot-and-perps-alignment"></a>
#
# ### 加密资产现货与永续合约的对齐
#
# 对齐 8 小时行情柱以计算基差。溢价指数反映现货与永续期货之间的资金费率之差。
#
# 译注：原文将溢价指数描述为资金费率之差。实际上，溢价指数衡量永续合约价格相对现货指数价格的溢价或折价，并参与资金费率的计算。

# %%
crypto_perps = None
crypto_premium = None

try:
    crypto_perps = ensure_symbol_alias(load_crypto_perps(frequency="8h"))
    crypto_premium = ensure_symbol_alias(load_crypto_premium(frequency="8h"))
    crypto_perps = filter_from_start(crypto_perps, "timestamp", CRYPTO_START_DATE)
    crypto_premium = filter_from_start(crypto_premium, "timestamp", CRYPTO_START_DATE)
    # 显示文字：永续合约：`{len(crypto_perps):,}` 行 | 溢价指数：`{len(crypto_premium):,}` 行
    print(f"Perps: {len(crypto_perps):,} rows | Premium: {len(crypto_premium):,} rows")
except Exception as e:
    # 显示文字：未能加载加密资产数据：`{type(e).__name__}`
    print(f"Could not load crypto data: {type(e).__name__}")

# %%
if crypto_perps is not None and crypto_premium is not None:
    aligned = crypto_perps.join(
        crypto_premium.select(
            ["timestamp", "symbol", pl.col("premium_index_close").alias("premium")]
        ),
        on=["timestamp", "symbol"],
        how="inner",
    )
    aligned = aligned.with_columns(basis=pl.col("premium") * 100)

    # 显示文字：对齐后：`{len(aligned):,}` 行，`{aligned['symbol'].n_unique()}` 个证券代码
    print(f"Aligned: {len(aligned):,} rows, {aligned['symbol'].n_unique()} symbols")
    display(aligned.select("basis").describe())

# %% [markdown]
# 内连接确保只保留两个数据集都含有观测的时间戳。基差（溢价 × 100）把原始溢价指数换算为百分点，便于阅读。

# %% [markdown]
# <a id="equity-and-firm-characteristics-as-of-join"></a>
#
# ### 股票与公司特征的时点连接
#
# 月度特征与每日价格要按时点可得性连接，每条日度观测只取截至当时最近的一份月度快照。

# %%
firm_char = None
try:
    firm_char = load_firm_characteristics()
    firm_char = firm_char.filter(
        pl.col("timestamp") >= datetime.fromisoformat(FIRM_CHARACTERISTICS_START_DATE)
    )
    # 显示文字：公司特征：`{len(firm_char):,}` 行，`{len(firm_char.columns)}` 列
    print(f"Firm chars: {len(firm_char):,} rows, {len(firm_char.columns)} columns")
except Exception as e:
    # 显示文字：未能加载公司特征：`{type(e).__name__}`
    print(f"Could not load firm characteristics: {type(e).__name__}")

# %%
if firm_char is not None:
    char_cols = sorted(c for c in firm_char.columns if c not in ["timestamp", "split", "ret"])[:5]
    split_counts = firm_char.group_by("split").agg(pl.len().alias("n_obs")).sort("split")
    display(split_counts)
    # 显示文字：特征示例：`{char_cols}`
    print(f"Sample characteristics: {char_cols}")
    # 显示文字：日期范围：`{firm_char['timestamp'].min()}` 至 `{firm_char['timestamp'].max()}`
    print(f"Date range: {firm_char['timestamp'].min()} to {firm_char['timestamp'].max()}")

# %% [markdown]
# 月度特征的时点连接写法如下：
#
# ```python
# daily_df.with_columns(month=pl.col('timestamp').dt.truncate('1mo'))
# daily_df.join(monthly_chars, left_on=['permno', 'month'], right_on=['permno', 'timestamp'])
# ```
#
# 这样，每条日度观测只能看到当时已有的信息，防止未来发布的特征更新导致前视偏差。


# %% [markdown]
# <a id="categorical-encoding-demo"></a>
#
# ## 类别编码示例
#
# §7.1 讨论独热、序数和哈希等类别编码。关键约束是**只在训练数据上拟合编码器**，并妥善处理测试集中首次出现的类别。

# %%
# 创建带类别字段的样例数据（开头已为 NumPy 随机数生成器设定全局种子）
n_samples = 500
sectors = ["Technology", "Finance", "Healthcare", "Energy", "Consumer"]
train_sectors = np.random.choice(sectors, size=n_samples)
test_sectors = np.random.choice(sectors + ["Utilities"], size=100)  # 未见过的类别

cat_train = pl.DataFrame({"sector": train_sectors, "returns": np.random.randn(n_samples) * 0.02})
cat_test = pl.DataFrame({"sector": test_sectors, "returns": np.random.randn(100) * 0.02})

# 显示文字：训练集行业：`{sorted((str(s) for s in set(train_sectors)))}`
print(f"Train sectors: {sorted(str(s) for s in set(train_sectors))}")
# 显示文字：测试集行业：`{sorted((str(s) for s in set(test_sectors)))}`
print(f"Test sectors:  {sorted(str(s) for s in set(test_sectors))}")

# %%
# 只在训练集上拟合编码器
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
encoder.fit(cat_train.select("sector").to_pandas())

# 转换训练和测试两个子集
train_encoded = encoder.transform(cat_train.select("sector").to_pandas())
test_encoded = encoder.transform(cat_test.select("sector").to_pandas())

# 显示文字：编码后的列：`{encoder.get_feature_names_out().tolist()}`
print(f"Encoded columns: {encoder.get_feature_names_out().tolist()}")
# 显示文字：训练集形状：`{train_encoded.shape}`
print(f"Train shape: {train_encoded.shape}")
# 显示文字：测试集形状：`{test_encoded.shape}`
print(f"Test shape:  {test_encoded.shape}")

# %%
# 展示如何处理此前未见的“Utilities”（公用事业）类别
utilities_mask = cat_test["sector"] == "Utilities"
n_utilities = utilities_mask.sum()
utilities_encoded = test_encoded[utilities_mask.to_numpy()]
# 显示文字：未知类别“Utilities”的行数：`{n_utilities}`
print(f"\nUnseen 'Utilities' rows: {n_utilities}")
# 显示文字：编码（全零）：`{(utilities_encoded[0] if n_utilities > 0 else 'N/A')}`
print(f"Encoding (all zeros): {utilities_encoded[0] if n_utilities > 0 else 'N/A'}")

# %% [markdown]
# `handle_unknown="ignore"` 会把未见类别映射为全零向量。这符合按切分边界编码的要求：模型对训练时未见的类别接收到中性表示，程序不会崩溃，也不会在不提示的情况下编码错误。


# %% [markdown]
# <a id="split-aware-preprocessing-demo"></a>
#
# ## 遵守切分边界的预处理示例
#
# 重点在于**只能从训练数据学习预处理参数**。在全量数据上拟合会让未来信息泄漏进训练数据的表示之中。


# %% [markdown]
# <a id="correct-approach-fit-on-train-only"></a>
#
# ### 正确做法：只在训练集上拟合

# %%
n_train, n_test = 1000, 200

sample_data = pl.DataFrame(
    {
        "timestamp": pl.date_range(datetime(2020, 1, 1), datetime(2023, 12, 31), eager=True)[
            : n_train + n_test
        ],
        "returns": np.random.randn(n_train + n_test) * 0.02,
        "volume": np.random.exponential(1e6, n_train + n_test),
    }
)

# 加入依赖市场状态的极端值（三月设为高波动期）
sample_data = sample_data.with_columns(
    returns=pl.when(pl.col("timestamp").dt.month() == 3)
    .then(pl.col("returns") * 3)
    .otherwise(pl.col("returns"))
)

train_df = sample_data.head(n_train)
test_df = sample_data.tail(n_test)
# 显示文字：训练集：`{len(train_df)}` 行 | 测试集：`{len(test_df)}` 行
print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")

# %%
preprocessor = SplitAwarePreprocessor(
    scale_cols=["returns"],
    winsorize_cols=["returns"],
    winsorize_limits=(0.01, 0.99),
)
preprocessor.fit(train_df)

train_processed = preprocessor.transform(train_df)
test_processed = preprocessor.transform(test_df)

# 显示文字：从训练数据学到的参数：
print("Learned from training data:")
# 显示文字：均值：`{preprocessor._scale_params['returns']['mean']:.6f}`
print(f"  Mean: {preprocessor._scale_params['returns']['mean']:.6f}")
print(f"  Std:  {preprocessor._scale_params['returns']['std']:.6f}")
print(
    f"  Winsorize: [{preprocessor._winsorize_params['returns']['lower']:.4f}, "
    f"{preprocessor._winsorize_params['returns']['upper']:.4f}]"
)
# 显示文字：处理后的训练集：均值 `{train_processed['returns'].mean():.4f}`，标准差 `{train_processed['returns'].std():.4f}`
print(
    f"\nTrain processed: mean={train_processed['returns'].mean():.4f}, "
    f"std={train_processed['returns'].std():.4f}"
)
# 显示文字：处理后的测试集：均值 `{test_processed['returns'].mean():.4f}`，标准差 `{test_processed['returns'].std():.4f}`
print(
    f"Test processed:  mean={test_processed['returns'].mean():.4f}, "
    f"std={test_processed['returns'].std():.4f}"
)

# %% [markdown]
# 测试集的均值和标准差并非 0 和 1，因为缩放器用的是训练期的参数。这是正确结果：测试集代表此前未见的未来数据，其统计性质本就可能不同。


# %% [markdown]
# <a id="wrong-approach-fit-on-full-data-leakage-demo"></a>
#
# ### 错误做法：在全量数据上拟合（泄漏示例）
#
# 如果把测试集也拿来拟合，会发生什么？下面的预处理器与正确版本配置完全相同：缩尾界限相同，缩放的列也相同。唯一的差别是用于拟合的数据，因此比较测到的就是信息泄漏的效果。

# %%
full_data = pl.concat([train_df, test_df])
leaky_preprocessor = SplitAwarePreprocessor(
    scale_cols=["returns"],
    winsorize_cols=["returns"],
    winsorize_limits=(0.01, 0.99),
)
leaky_preprocessor.fit(full_data)  # 错误示例：包含了未来数据！

correct_mean = preprocessor._scale_params["returns"]["mean"]
leaky_mean = leaky_preprocessor._scale_params["returns"]["mean"]
correct_std = preprocessor._scale_params["returns"]["std"]
leaky_std = leaky_preprocessor._scale_params["returns"]["std"]

# 显示文字：正确均值：`{correct_mean:.6f}` | 有泄漏的均值：`{leaky_mean:.6f}` | 差值：`{abs(correct_mean - leaky_mean):.6f}`
print(
    f"Correct mean: {correct_mean:.6f} | Leaky mean: {leaky_mean:.6f} | Diff: {abs(correct_mean - leaky_mean):.6f}"
)
# 显示文字：正确标准差：`{correct_std:.6f}` | 有泄漏的标准差：`{leaky_std:.6f}` | 差值：`{abs(correct_std - leaky_std):.6f}`
print(
    f"Correct std:  {correct_std:.6f} | Leaky std:  {leaky_std:.6f} | Diff: {abs(correct_std - leaky_std):.6f}"
)

# 用存在泄漏的参数变换测试集，以便比较
leaky_test_processed = leaky_preprocessor.transform(test_df)

# %% [markdown]
# 在本合成数据示例里，参数差异看起来很小。但当模型涉及几十个特征和数千条测试观测时，未来信息泄漏的累积效果可能明显夸大表观业绩。更根本的是，这破坏了训练与测试之间的边界，而这个边界正是评估之所以有意义的前提。

# %% [markdown]
# <a id="leakage-comparison-figure"></a>
#
# ### 泄漏效果对比图
#
# 比较两种缩放方式下测试集的分布。两幅子图使用完全相同的分箱和两条坐标轴，因此两者的差异只能来自拟合用的数据，不会是分箱造成的。

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)

correct_vals = test_processed["returns"].to_numpy()
leaky_vals = leaky_test_processed["returns"].to_numpy()

bin_edges = np.linspace(
    min(correct_vals.min(), leaky_vals.min()),
    max(correct_vals.max(), leaky_vals.max()),
    51,
)

axes[0].hist(correct_vals, bins=bin_edges, alpha=0.8)
# 显示文字：均值 = `{correct_vals.mean():.3f}`
axes[0].axvline(
    correct_vals.mean(),
    color="C1",
    linestyle="--",
    linewidth=2,
    label=f"Mean={correct_vals.mean():.3f}",
)
# 显示文字：正确：只用训练集拟合
axes[0].set_title("Correct: Train-Only Fit")
# 显示文字：缩放后的收益率
axes[0].set_xlabel("Scaled Return")
axes[0].set_ylabel("Count")
axes[0].legend()

axes[1].hist(leaky_vals, bins=bin_edges, alpha=0.8)
# 显示文字：均值 = `{leaky_vals.mean():.3f}`
axes[1].axvline(
    leaky_vals.mean(),
    color="C1",
    linestyle="--",
    linewidth=2,
    label=f"Mean={leaky_vals.mean():.3f}",
)
# 显示文字：存在泄漏：全量数据拟合
axes[1].set_title("Leaky: Full-Data Fit")
axes[1].set_xlabel("Scaled Return")
axes[1].legend()

# 显示文字：分别用训练集和全量数据拟合缩放器后的测试集收益率
fig.suptitle("Scaled test returns under a train-only and a full-data scaler fit")
# 显示文字：两张缩放后测试收益率的直方图分箱相同、共用坐标轴，左图只在训练集上拟合，右图在全量数据上拟合。各图的垂直虚线标出各自均值，图例列出对应数值。两个分布的整体跨度相同，两条均值线都略高于零，彼此十分接近，需读图例才能察觉偏移。
show_with_alt(
    fig,
    alt=(
        "Two histograms of the scaled test returns on identical bins and shared axes, the "
        "train-only fit on the left and the full-data fit on the right, each with a dashed "
        "vertical line at its own mean and that mean in the legend. The two distributions "
        "have the same overall spread and the two mean lines both sit just above zero, "
        "close enough that the shift is visible only by reading the legend."
    ),
)

# %% [markdown]
# 两幅子图都做了缩尾，分箱和坐标轴也完全一样。当其他条件保持不变时，均值线的轻微位移就是信息泄漏本身的表现：用未来数据拟合缩放参数会推移测试集分布。此处效应不大，但在具有许多特征的生产环境里，这种系统性偏差会累积，足以显著抬高夏普比率和信息系数（IC）的估计值。


# %% [markdown]
# <a id="walk-forward-refit-demo"></a>
#
# ### 滚动向前评估中的重新拟合
#
# 滚动向前评估（第 6 章）要求**在每一折的边界重新拟合预处理器**，只使用截至当时已经可用的数据。数据分布会逐渐演变，参数也会随时间漂移。

# %%
# 简单的 3 折滚动向前循环
fold_size = len(sample_data) // 4
folds = [
    (sample_data[:fold_size], sample_data[fold_size : 2 * fold_size]),
    (sample_data[: 2 * fold_size], sample_data[2 * fold_size : 3 * fold_size]),
    (sample_data[: 3 * fold_size], sample_data[3 * fold_size :]),
]

fold_rows = []
for i, (fold_train, fold_test) in enumerate(folds, 1):
    fold_pp = SplitAwarePreprocessor(
        scale_cols=["returns"],
        winsorize_cols=["returns"],
        winsorize_limits=(0.01, 0.99),
    )
    fold_pp.fit(fold_train)
    params = fold_pp._scale_params["returns"]
    wparams = fold_pp._winsorize_params["returns"]
    fold_rows.append(
        {
            "fold": i,
            "n_train": len(fold_train),
            "n_test": len(fold_test),
            "mean": round(params["mean"], 6),
            "std": round(params["std"], 6),
            "winsor_lo": round(wparams["lower"], 4),
            "winsor_hi": round(wparams["upper"], 4),
        }
    )

fold_summary = pl.DataFrame(fold_rows)
fold_summary

# %% [markdown]
# 随扩展训练窗口纳入新的时段，参数在各折间有所变化。本例使用按构造平稳的合成数据，因此变化较小；在真实市场中，状态切换会使均值、方差和尾部界限有更大的波动。滚动向前方案确保每一测试折只接触从它之前的数据估计出的参数，所以漂移无论大小，都能得到正确处理。


# %% [markdown]
# <a id="preprocessor-serialization-demo"></a>
#
# ### 预处理器序列化示例
#
# 演示保存再载入的完整往返。为简明起见，这里使用 `pickle`；在生产系统中，建议使用 `ml4t-engineer` 的序列化功能。

# %%
with tempfile.NamedTemporaryFile(suffix=".pkl", delete=True) as tmp:
    preprocessor.save(tmp.name)
    loaded_preprocessor = SplitAwarePreprocessor.load(tmp.name)
    # 显示文字：保存再载入成功：拟合状态 = `{loaded_preprocessor._fitted}`
    print(f"Round-trip OK: fitted={loaded_preprocessor._fitted}")
    # 显示文字：缩放参数：`{loaded_preprocessor._scale_params}`
    print(f"  Scale params: {loaded_preprocessor._scale_params}")


# %% [markdown]
# <a id="production-alternative-ml4t-engineer"></a>
#
# ### 用于生产的替代方案：ml4t-engineer
#
# 上面手写的 `SplitAwarePreprocessor` 用于说明原理。实际使用时可采用经过测试的库实现：它同样遵守切分边界，性能和序列化支持更好。

# %%
# 将手写的纯缩放版本（不缩尾）与库实现比较
manual_scale_only = SplitAwarePreprocessor(scale_cols=["returns"])
manual_scale_only.fit(train_df)
manual_test_scaled = manual_scale_only.transform(test_df)

lib_scaler = StandardScaler(columns=["returns"])
train_lib = lib_scaler.fit_transform(train_df)
test_lib = lib_scaler.transform(test_df)

# 显示文字：库缩放器（训练集）：均值 `{train_lib['returns'].mean():.4f}`，标准差 `{train_lib['returns'].std():.4f}`
print(
    f"Library scaler (train): mean={train_lib['returns'].mean():.4f}, std={train_lib['returns'].std():.4f}"
)
# 显示文字：库缩放器（测试集）：均值 `{test_lib['returns'].mean():.4f}`，标准差 `{test_lib['returns'].std():.4f}`
print(
    f"Library scaler (test):  mean={test_lib['returns'].mean():.4f}, std={test_lib['returns'].std():.4f}"
)

manual_test_mean = manual_test_scaled["returns"].mean()
lib_test_mean = test_lib["returns"].mean()
# 显示文字：手写版本与库实现之差：`{abs(manual_test_mean - lib_test_mean):.6f}`
print(f"\nManual vs library difference: {abs(manual_test_mean - lib_test_mean):.6f}")

# %% [markdown]
# 比较未缩尾的手写缩放器和库实现，可验证两者的结果一致。少许差异来自标准差计算的细节，例如按样本还是按总体计算。

# %% [markdown]
# <a id="final-verification"></a>
#
# ## 最终验证
#
# 在内存中对清洗后的数据做快速质量检查，不持久化写入。

# %%
for name, df in [("US Equities", us_equities_cleaned), ("ETFs", etfs_cleaned)]:
    if df is not None:
        null_close = df["close"].is_null().sum()
        neg_close = (df["close"] < 0).sum()
        # 显示文字：`{name}`：`{len(df):,}` 行，`{df['symbol'].n_unique()}` 个证券代码，收盘价为空 null_close=`{null_close}`，收盘价为负 neg_close=`{neg_close}`
        print(
            f"{name}: {len(df):,} rows, {df['symbol'].n_unique()} symbols, "
            f"null_close={null_close}, neg_close={neg_close}"
        )

# %% [markdown]
# 两个清洗后的数据集都通过了基本质量检查，价格数据中已无空值或负值。本笔记本演示数据清洗方法；后续案例研究笔记本会通过加载器执行各自的清洗步骤。


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **预处理须尊重切分边界**：只在训练集上拟合参数。
# 2. **取值约束过滤能发现明显错误**：例如负价格或不可能成立的 OHLC 关系。
# 3. **尖峰检测能发现数据伪迹**：单根行情柱上的反转往往意味着错误。
# 4. **缩尾能处理异常值**，但上下界必须从训练数据确定。
# 5. **类别编码**必须能够处理测试期间才出现的类别。
# 6. **滚动向前重新拟合**可跟踪不同市场状态之间的参数漂移。
# 7. **跨数据集对齐需谨慎**：不同频率的数据使用时点连接。
#
# **接下来**：`05_signal_evaluation` 演示基于 IC 的信号质量评估。
# **书中内容**：§7.1 讨论预处理选择为何影响模型有效性。
