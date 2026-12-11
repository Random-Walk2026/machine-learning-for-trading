# 中文说明
# 第 16 章验证工作共用的信号转权重程序。
#
# 将机器学习生成的预测结果转换为目标权重时间序列，使 ml4t-backtest、VectorBT 和 Backtrader 三个框架都使用完全相同的目标。
#
# 这样可以排除生成信号的方法差异，单独检验执行引擎是否一致。
"""Shared signal-to-weight conversion for Chapter 16 validation.

Converts ML prediction artifacts into a target-weight time series that all
three frameworks (ml4t-backtest, VectorBT, Backtrader) consume identically.

This eliminates signal-generation differences and isolates execution-engine parity.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from utils import ML4T_DATA_PATH
from utils.paths import get_case_study_dir

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

COST_BPS: dict[str, float] = {
    "etfs": 10,
    "crypto_perps_funding": 3,
    "fx_pairs": 3,
    "cme_futures": 5,
    "sp500_equity_option_analytics": 7,
    "nasdaq100_microstructure": 5,
    "us_equities_panel": 12,
}

SKIP_CASE_STUDIES = {"sp500_options", "us_firm_characteristics"}


# --------------------------------------------------------------------------- #
# 载入价格，复用 run_linear_backtests.py 中的模式
# --------------------------------------------------------------------------- #
def _base_rename(df: pl.DataFrame, ts_col: str, asset_col: str) -> pl.DataFrame:
    # 中文说明
    # 将时间戳列和资产列重命名为标准名称。
    """Rename timestamp and asset columns to standard names."""
    renames = {}
    if ts_col != "timestamp":
        renames[ts_col] = "timestamp"
    if asset_col != "symbol":
        renames[asset_col] = "symbol"
    if renames:
        df = df.rename(renames)
    if df["timestamp"].dtype == pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    df = df.drop_nulls("close")
    return df


def _first_existing_path(*candidates: Path) -> Path:
    # 中文说明
    # 在当前与旧版目录布局中，返回找到的第一个现存结果文件的路径。
    """Return the first available artifact path from current and legacy layouts."""
    for candidate in candidates:
        if candidate.exists():
            return candidate

    checked = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(f"Artifact not found. Checked:\n{checked}")


def _resolve_column(df: pl.DataFrame, *candidates: str) -> str:
    # 中文说明
    # 从多个版本的表结构候选中返回第一个匹配的列名。
    """Return the first matching column name from a list of schema variants."""
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"None of the expected columns exist: {candidates}. Found: {df.columns}")


_LOADERS: dict[str, str] = {
    "etfs": "data.load_etfs",
    "crypto_perps_funding": "data.load_crypto_perps",
    "fx_pairs": "data.load_fx_pairs",
    "cme_futures": "data.load_cme_futures",
    "us_equities_panel": "data.load_us_equities",
    "nasdaq100_microstructure": "data.load_nasdaq100_bars",
    "sp500_equity_option_analytics": "data.load_sp500_daily_bars",
    "us_firm_characteristics": "data.load_firm_characteristics",
}


def load_prices(case_study: str) -> pl.DataFrame:
    # 中文说明
    # 载入 OHLCV 价格，列为 [timestamp, asset, open, high, low, close, volume]。
    """Load OHLCV prices with columns: [timestamp, asset, open, high, low, close, volume]."""
    case_dir = get_case_study_dir(case_study, create=False)
    candidates = [
        case_dir / "data" / "labels" / "prices.parquet",
        case_dir / "labels" / "prices.parquet",
        ML4T_DATA_PATH / "intermediates" / case_study / "labels" / "prices.parquet",
    ]

    prices_path = None
    for p in candidates:
        if p.exists():
            prices_path = p
            break

    if prices_path is not None:
        df = pl.read_parquet(prices_path)
    elif case_study in _LOADERS:
        # 缓存价格不存在时改从数据提供方载入
        import importlib

        module_name, func_name = _LOADERS[case_study].rsplit(".", 1)
        mod = importlib.import_module(module_name)
        df = getattr(mod, func_name)()
    else:
        checked = "\n".join(f"- {p}" for p in candidates)
        raise FileNotFoundError(
            f"No prices found for '{case_study}'. Checked:\n{checked}\n"
            f"No data loader registered. Run the labels pipeline first."
        )

    # CME 日线使用 `session_date`，而不是 `timestamp`。
    ts_col = _resolve_column(df, "timestamp", "date", "session_date")
    asset_col = _resolve_column(df, "symbol", "asset", "product", "stock_id")

    # 仅使用近月合约。缓存的标签文件将期限列命名为 `position`，标准加载器返回 `tenor`。若不作筛选，每个（日期，品种）会留下三行。
    if case_study == "cme_futures":
        tenor_col = next((c for c in ("position", "tenor") if c in df.columns), None)
        if tenor_col:
            df = df.filter(pl.col(tenor_col) == 0)

    if case_study == "us_equities_panel" and "adj_open" in df.columns:
        df = df.select(
            ts_col,
            asset_col,
            pl.col("adj_open").alias("open"),
            pl.col("adj_high").alias("high"),
            pl.col("adj_low").alias("low"),
            pl.col("adj_close").alias("close"),
            pl.col("adj_volume").alias("volume"),
        )
    elif case_study == "cme_futures" and "adj_close" in df.columns:
        # 回测成交使用换月调整后的价格序列，成交量不作调整。
        df = df.select(
            ts_col,
            asset_col,
            pl.col("adj_open").alias("open"),
            pl.col("adj_high").alias("high"),
            pl.col("adj_low").alias("low"),
            pl.col("adj_close").alias("close"),
            "volume",
        )
    elif case_study == "nasdaq100_microstructure" and "mid_close" in df.columns:
        df = df.select(
            ts_col,
            asset_col,
            pl.col("mid_close").alias("open"),
            pl.col("mid_close").alias("high"),
            pl.col("mid_close").alias("low"),
            pl.col("mid_close").alias("close"),
            pl.col("volume").cast(pl.Float64),
        )
    else:
        df = df.select(ts_col, asset_col, "open", "high", "low", "close", "volume")

    return _base_rename(df, ts_col, asset_col)


def _find_linear_predictions(case_study: str, label: str) -> Path:
    # 中文说明
    # 通过模型注册表查找线性预测结果的 Parquet 文件。
    #
    # 优先选择合并运行的文件（一个文件包含多个模型），其次才考虑每种配置单独运行的结果。如需使用后者，选择 IC 最高的配置。
    """Find linear prediction parquet via the model registry.

    Prefers consolidated runs (multiple models in one file) over per-config runs.
    Falls back to the per-config run with the highest IC.
    """
    case_dir = get_case_study_dir(case_study, create=False)
    run_log = case_dir / "run_log"

    # 当前结构：registry.db 中的 training_runs 与 prediction_sets
    registry_path = run_log / "registry.db"
    if registry_path.exists():
        db = sqlite3.connect(str(registry_path))
        try:
            # 查找线性模型预测集并按 IC 排序
            rows = db.execute(
                "SELECT ps.prediction_hash "
                "FROM training_runs tr "
                "JOIN prediction_sets ps ON tr.training_hash = ps.training_hash "
                "LEFT JOIN prediction_metrics pm ON ps.prediction_hash = pm.prediction_hash "
                "WHERE tr.family = 'linear' AND tr.label = ? "
                "ORDER BY pm.ic_mean DESC NULLS LAST, tr.created_at DESC",
                (label,),
            ).fetchall()
            for (pred_hash,) in rows:
                pred = run_log / "predictions" / pred_hash / "predictions.parquet"
                if pred.exists():
                    return pred
        finally:
            db.close()

    # 旧结构：models.db 中包含 model_runs 表
    for db_path in [run_log / "models.db", run_log / "models" / "models.db"]:
        if not db_path.exists():
            continue
        db = sqlite3.connect(str(db_path))
        try:
            rows = db.execute(
                "SELECT hash, config_json FROM model_runs "
                "WHERE family='linear' AND label=? AND config_json LIKE '%n_specs%' "
                "ORDER BY created_at DESC",
                (label,),
            ).fetchall()
            for run_hash, _ in rows:
                pred = run_log / "models" / "runs" / run_hash / "predictions.parquet"
                if pred.exists():
                    return pred

            rows = db.execute(
                "SELECT hash, ic_mean FROM model_runs "
                "WHERE family='linear' AND label=? "
                "ORDER BY ic_mean DESC",
                (label,),
            ).fetchall()
            for run_hash, _ in rows:
                pred = run_log / "models" / "runs" / run_hash / "predictions.parquet"
                if pred.exists():
                    return pred
        finally:
            db.close()

    # 旧路径回退选项（models/linear/{label}/predictions.parquet）
    legacy_candidates = [
        case_dir / "models" / "linear" / label / "predictions.parquet",
        REPO_ROOT
        / "case_studies"
        / case_study
        / "models"
        / "linear"
        / label
        / "predictions.parquet",
    ]
    for c in legacy_candidates:
        if c.exists():
            return c

    raise FileNotFoundError(
        f"No linear predictions found for {case_study}/{label}. "
        f"Run the linear model notebook first."
    )


def _detect_linear_labels(case_study: str) -> list[str]:
    # 中文说明
    # 从模型注册表发现可用的线性模型标签。
    """Detect available linear labels from the model registry."""
    case_dir = get_case_study_dir(case_study, create=False)
    run_log = case_dir / "run_log"

    # 当前结构：含 training_runs 的 registry.db
    registry_path = run_log / "registry.db"
    if registry_path.exists():
        db = sqlite3.connect(str(registry_path))
        try:
            rows = db.execute(
                "SELECT DISTINCT label FROM training_runs WHERE family='linear'"
            ).fetchall()
            if rows:
                return sorted(r[0] for r in rows)
        finally:
            db.close()

    # 旧结构：含 model_runs 的 models.db
    for db_path in [run_log / "models.db", run_log / "models" / "models.db"]:
        if not db_path.exists():
            continue
        db = sqlite3.connect(str(db_path))
        try:
            rows = db.execute(
                "SELECT DISTINCT label FROM model_runs WHERE family='linear'"
            ).fetchall()
            if rows:
                return sorted(r[0] for r in rows)
        finally:
            db.close()

    # 旧版回退方式：扫描 models/linear/ 目录
    linear_dir = REPO_ROOT / "case_studies" / case_study / "models" / "linear"
    if linear_dir.exists():
        return [d.name for d in sorted(linear_dir.iterdir()) if d.is_dir()]

    return []


def load_signals(case_study: str, label: str, best_model: str) -> pl.DataFrame:
    # 中文说明
    # 载入预测信号，列为 [timestamp, symbol, prediction]。
    """Load prediction signals with columns: [timestamp, symbol, prediction]."""
    pred_path = _find_linear_predictions(case_study, label)
    df = pl.read_parquet(pred_path)

    # 如果存在模型列（旧版合并文件），则按模型筛选
    if "model" in df.columns:
        df = df.filter(pl.col("model") == best_model)

    ts_col = _resolve_column(df, "timestamp", "date")
    asset_col = _resolve_column(df, "symbol", "asset", "product", "stock_id")
    score_col = _resolve_column(df, "prediction", "y_score")

    result = df.select(
        pl.col(ts_col).alias("timestamp"),
        pl.col(asset_col).cast(pl.String).alias("symbol"),
        pl.col(score_col).alias("prediction"),
    )
    if result["timestamp"].dtype == pl.Date:
        result = result.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    return result


def get_best_model(case_study: str, label: str) -> str:
    # 中文说明
    # 从注册表选最佳线性模型，并核对它在现有预测结果中可用。
    """Get best linear model from registry, validated against available predictions."""
    from case_studies.utils.analytics import load_best_ic_per_family

    best_model = "elastic_net"

    _best = load_best_ic_per_family(["linear"], case_studies=[case_study])
    if not _best.is_empty():
        _match = _best.filter(pl.col("label") == label)
        if not _match.is_empty():
            best_model = str(_match["config_name"][0])

    # 与预测文件中可用的模型核对
    try:
        pred_path = _find_linear_predictions(case_study, label)
    except FileNotFoundError:
        return best_model

    schema = pl.read_parquet_schema(pred_path)
    if "model" not in schema:
        return best_model

    available_models = (
        pl.read_parquet(pred_path, columns=["model"])["model"]
        .drop_nulls()
        .unique()
        .sort()
        .to_list()
    )
    if best_model in available_models:
        return best_model

    # 最佳模型未出现在预测文件中，改按注册表的 IC 选取可用模型中的最优者
    _all_linear = load_best_ic_per_family(["linear"], case_studies=[case_study])
    if not _all_linear.is_empty():
        ranked_available = sorted(
            (
                (m, float(_all_linear.filter(pl.col("config_name") == m)["ic_mean"][0]))
                for m in available_models
                if not _all_linear.filter(pl.col("config_name") == m).is_empty()
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        if ranked_available:
            fallback_model = ranked_available[0][0]
            # 显示文字：`{pred_path.name}` 中找不到最佳模型“`{best_model}`”，改用可用的模型“`{fallback_model}`”。
            print(
                f"Best model '{best_model}' missing from {pred_path.name}; "
                f"using available model '{fallback_model}' instead."
            )
            return fallback_model

    return best_model


# --------------------------------------------------------------------------- #
# 生成权重
# --------------------------------------------------------------------------- #
def predictions_to_weights(
    prices: pl.DataFrame,
    signals: pl.DataFrame,
    strategy: str = "top_quintile",
    long_only: bool = True,
    min_assets: int = 5,
) -> pd.DataFrame:
    # 中文说明
    # 将预测转换为目标权重 DataFrame。
    #
    # 返回值：
    #     使用 DatetimeIndex 的 pd.DataFrame，每个资产一列，单元格为目标权重。
    #     所有完全为 NaN 的行（没有足够信号的日期）都将删除。
    """Convert predictions to a target-weight DataFrame.

    Returns:
        pd.DataFrame with DatetimeIndex, one column per asset, values = target weights.
        All NaN rows (dates without enough signals) are dropped.
    """
    # 统一价格和信号的时区及时间单位
    signals = _align_timestamps(prices, signals)

    # 获取有信号的日期
    signal_dates = signals["timestamp"].unique().sort()

    # 获取所有资产
    all_assets = sorted(prices["symbol"].unique().to_list())

    rows = []
    dates = []

    for dt in signal_dates:
        sigs = signals.filter(pl.col("timestamp") == dt)
        if len(sigs) < min_assets:
            continue

        if strategy == "top_quintile":
            weights = _top_quintile_weights(sigs, all_assets, long_only)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        rows.append(weights)
        dates.append(dt)

    if not rows:
        return pd.DataFrame()

    # 将 Polars 日期时间转换为 pandas 格式
    dates_pd = pd.DatetimeIndex(
        [d.to_pydatetime() if hasattr(d, "to_pydatetime") else d for d in dates]
    )

    weights_df = pd.DataFrame(rows, index=dates_pd, columns=all_assets).fillna(0.0)

    # 四舍五入至小数点后 6 位，避免跨框架的浮点噪声
    weights_df = weights_df.round(6)

    return weights_df


def _top_quintile_weights(
    signals: pl.DataFrame, all_assets: list[str], long_only: bool
) -> dict[str, float]:
    # 中文说明
    # 计算排名最高五分之一标的的等权配置。
    """Compute top-quintile equal-weight allocation."""
    sorted_sigs = signals.sort("prediction", descending=True)
    n = len(sorted_sigs)
    top_n = max(1, n // 5)
    weight = round(1.0 / top_n, 6)

    top_assets = sorted_sigs["symbol"].head(top_n).to_list()
    return {a: weight if a in top_assets else 0.0 for a in all_assets}


def _align_timestamps(prices: pl.DataFrame, signals: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 对齐信号时间戳，使其与价格的 dtype 匹配。
    """Align signal timestamps to match prices dtype."""
    if prices["timestamp"].dtype != signals["timestamp"].dtype:
        if hasattr(prices["timestamp"].dtype, "time_zone") and prices["timestamp"].dtype.time_zone:
            prices_tz = prices["timestamp"].dtype.time_zone
        else:
            prices_tz = None
        if (
            hasattr(signals["timestamp"].dtype, "time_zone")
            and signals["timestamp"].dtype.time_zone
        ):
            signals = signals.with_columns(pl.col("timestamp").dt.replace_time_zone(None))
        if prices_tz:
            signals = signals.with_columns(pl.col("timestamp").dt.replace_time_zone(None))

        target_tu = (
            prices["timestamp"].dtype.time_unit
            if hasattr(prices["timestamp"].dtype, "time_unit")
            else "us"
        )
        signals = signals.with_columns(pl.col("timestamp").cast(pl.Datetime(target_tu)))
    return signals


# --------------------------------------------------------------------------- #
# 便捷入口：一次载入一个案例的所有输入
# --------------------------------------------------------------------------- #
def _truncate_to_common_end(
    prices: pl.DataFrame, weights: pd.DataFrame, coverage_pct: float = 0.90
) -> tuple[pl.DataFrame, pd.DataFrame]:
    # 中文说明
    # 将模拟截止到至少 coverage_pct 比例的加权资产仍有价格的最后一天。
    #
    # 资产数据结束日期不一致时，VBT 与 ml4t 对陈旧持仓的处理不同：VBT 遇到 NaN 会平仓，ml4t 则按最近已知价格继续持有。因此将日期截断至大部分资产仍有价格覆盖的最后时点。
    #
    # 资产提前数月或数年退市不是问题，两个引擎均能处理。真正的问题在于样本末尾，大多数资产结束后少数资产仍有记录，导致某些引擎无法为部分持仓估值。
    """Truncate simulation to last date where >=coverage_pct of weighted assets have prices.

    When assets have different end dates, VBT and ml4t handle stale positions
    differently (VBT closes on NaN, ml4t carries at last known price). This
    truncates to the point where most assets still have coverage.

    Delistments (assets ending months/years early) are fine — both engines handle
    them. The problem is the trailing edge where a few assets continue past the
    majority, leaving positions un-valued in some engines.
    """
    ever_weighted = set(c for c in weights.columns if (weights[c] != 0).any())
    if not ever_weighted:
        return prices, weights

    asset_ends = (
        prices.filter(pl.col("symbol").is_in(ever_weighted))
        .group_by("symbol")
        .agg(pl.col("timestamp").max().alias("end"))
    )
    n_assets = len(asset_ends)
    if n_assets < 2:
        return prices, weights

    # 将资产数据结束日期降序排序，找到覆盖比例达到 coverage_pct 的资产数对应的截止日期
    end_dates = asset_ends["end"].sort(descending=True).to_list()
    cutoff_idx = int(n_assets * coverage_pct) - 1
    cutoff_idx = max(0, min(cutoff_idx, n_assets - 1))
    cutoff_date = end_dates[cutoff_idx]

    max_end = end_dates[0]
    if cutoff_date == max_end:
        return prices, weights

    prices = prices.filter(pl.col("timestamp") <= cutoff_date)
    cutoff_pd = pd.Timestamp(cutoff_date)
    if cutoff_pd.tzinfo is not None:
        cutoff_pd = cutoff_pd.tz_localize(None)
    if weights.index.tz is not None:
        cutoff_pd = cutoff_pd.tz_localize(weights.index.tz)
    weights = weights.loc[:cutoff_pd]

    return prices, weights


def load_case_study_data(
    case_study: str,
    label: str | None = None,
    model: str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pd.DataFrame, dict]:
    # 中文说明
    # 载入案例的价格、信号和预先计算的权重。
    #
    # 返回值：
    #     (prices_pl, signals_pl, weights_pd, metadata)
    """Load prices, signals, and pre-computed weights for a case study.

    Returns:
        (prices_pl, signals_pl, weights_pd, metadata)
    """
    if case_study in SKIP_CASE_STUDIES:
        raise ValueError(f"Cannot backtest {case_study}")

    # 未提供标签时自动辨认
    if label is None:
        labels = _detect_linear_labels(case_study)
        if not labels:
            raise FileNotFoundError(
                f"No linear model labels found for {case_study}. "
                f"Run the linear model notebook first."
            )
        label = labels[0]

    if model is None:
        model = get_best_model(case_study, label)

    prices = load_prices(case_study)
    signals = load_signals(case_study, label, model)

    n_assets = signals["symbol"].n_unique()
    min_assets = min(5, max(2, n_assets // 5))

    weights = predictions_to_weights(
        prices, signals, strategy="top_quintile", min_assets=min_assets
    )

    # 截断样本末尾覆盖不足的日期，防止不同引擎的结果分歧
    prices, weights = _truncate_to_common_end(prices, weights)

    metadata = {
        "case_study": case_study,
        "label": label,
        "model": model,
        "cost_bps": COST_BPS.get(case_study, 10),
        "n_assets": n_assets,
        "n_signal_dates": len(weights),
        "min_assets": min_assets,
    }

    return prices, signals, weights, metadata
