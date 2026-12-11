# 中文说明
# Fama-French 和 AQR 因子数据加载器。
"""Fama-French and AQR factor loaders."""

from pathlib import Path
from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH


def load_ff_factors(
    dataset: Literal["ff3", "ff5", "mom"] = "ff5",
    frequency: Literal["daily", "monthly"] = "monthly",
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 加载 Fama-French 因子收益率。
    #
    # 参数:
    #     dataset: "ff3"（3 因子模型）、"ff5"（5 因子模型）或 "mom"（动量因子）
    #     frequency: "daily" 或 "monthly"
    #     start_date: 用于筛选数据的可选起始日期（YYYY-MM-DD 格式）
    #     end_date: 用于筛选数据的可选结束日期（YYYY-MM-DD 格式）
    #
    # 返回值:
    #     包含因子收益率和一个时间戳/日期列的 DataFrame。
    """Load Fama-French factor returns.

    Args:
        dataset: "ff3" (3-factor), "ff5" (5-factor model), or "mom" (momentum factor)
        frequency: "daily" or "monthly"
        start_date: Optional start date filter (YYYY-MM-DD format)
        end_date: Optional end date filter (YYYY-MM-DD format)

    Returns:
        DataFrame with factor returns and a timestamp/date column.
    """
    filename = f"{dataset}_{frequency}.parquet"
    path = ML4T_DATA_PATH / "factors" / "fama-french" / filename
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Fama-French Factors",
            path=path,
            download_script="data/factors/ff_download.py",
            readme="data/factors/README.md",
        )

    df = pl.read_parquet(path)

    # 将数据转换为标准表结构
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"date": "timestamp"})
    if "timestamp" in df.columns and df["timestamp"].dtype != pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Date))

    if "timestamp" in df.columns:
        if start_date:
            df = df.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
        if end_date:
            df = df.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())

    return df


def load_aqr_factors(
    dataset: Literal["qmj", "bab", "hml_devil", "vme"] = "qmj",
) -> pl.DataFrame:
    # 中文说明
    # 加载 AQR 因子收益率。
    #
    # 参数:
    #     dataset: 因子数据集
    #         - "qmj": 优质股减劣质股
    #         - "bab": 押注低贝塔股跑赢高贝塔股
    #         - "hml_devil": HML Devil（经质量调整的价值因子）
    #         - "vme": 各市场的价值与动量因子
    #
    # 返回值:
    #     包含各地区因子收益率的 DataFrame
    """Load AQR factor returns.

    Args:
        dataset: Factor dataset
            - "qmj": Quality Minus Junk
            - "bab": Betting Against Beta
            - "hml_devil": HML Devil (quality-adjusted value)
            - "vme": Value-Momentum Everywhere

    Returns:
        DataFrame with factor returns across geographies
    """
    # 文件命名不统一，使用映射表查找文件名
    file_map = {
        "qmj": "qmj_factors.parquet",
        "bab": "bab_factors.parquet",
        "hml_devil": "hml_devil.parquet",
        "vme": "vme_factors.parquet",
    }
    filename = file_map[dataset]
    path = ML4T_DATA_PATH / "factors" / "aqr" / filename
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="AQR Research Factors",
            path=path,
            download_script="data/factors/aqr_download.py",
            readme="data/factors/README.md",
        )

    return pl.read_parquet(path)
