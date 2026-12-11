# 中文说明
# 加载按时段划分的基准指标，用于案例分析。
#
# ``case_studies/{cs}/benchmark/`` 中的基准 Parquet 文件涵盖验证集
# 和留出集对应的时段。比较策略与基准在留出集上的表现等情况下，
# **调用方必须读取对应时段的指标块**。使用全时段指标进行特定时段的比较，
# 会混用不同的时间窗口。
#
# 这些数据作为发布所需的输入，纳入仓库版本控制。JSON 结构如下：
#
#     {
#       "case_study": "etfs",
#       "label": "fwd_ret_21d",
#       "method": "...",
#       "periods_per_year": 252,
#       "n_symbols_in_universe": 99,
#       "sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...,
#       "ts_min": "...", "ts_max": "...",
#       "by_period": {
#         "overall":    {"sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...},
#         "validation": {"sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...},
#         "holdout":    {"sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...},
#         "validation_window": ["...", "..."],
#         "holdout_window":    ["...", "..."]
#       }
#     }
"""Load period-stratified benchmark metrics for case-study analyses.

The benchmark parquets in ``case_studies/{cs}/benchmark/`` cover both validation
and holdout periods. **Consumers must pull the period-specific block** when
comparing strategy holdout to benchmark holdout, etc. Using the overall
metrics for a period-specific comparison would mix windows.

Tracked with the repository as a release input. JSON schema:

    {
      "case_study": "etfs",
      "label": "fwd_ret_21d",
      "method": "...",
      "periods_per_year": 252,
      "n_symbols_in_universe": 99,
      "sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...,
      "ts_min": "...", "ts_max": "...",
      "by_period": {
        "overall":    {"sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...},
        "validation": {"sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...},
        "holdout":    {"sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...},
        "validation_window": ["...", "..."],
        "holdout_window":    ["...", "..."]
      }
    }
"""

from __future__ import annotations

import json
from datetime import date as _date
from pathlib import Path
from typing import Literal

import polars as pl
import yaml

from utils.paths import get_case_study_dir

Period = Literal["overall", "validation", "holdout"]


def benchmark_dir(case_study: str) -> Path:
    return get_case_study_dir(case_study) / "benchmark"


def _to_date(v) -> _date:
    # 中文说明
    # 将以 YYYY-MM-DD 开头的字符串或日期值解析为 Python ``date`` 对象。
    #
    # 按 ``dt.date()`` 比较时无需考虑时区。这样可以完全避开
    # 无时区与带时区 Datetime 之间的类型转换风险（Polars 在转换时会
    # 默认将无时区的源数据视为 UTC，对使用非 UTC 时区的 Parquet 文件，
    # 这会导致日期边界偏移）。
    """Parse a YYYY-MM-DD-prefixed string/date to a Python ``date``.

    Comparing on ``dt.date()`` is tz-agnostic. It sidesteps the
    naive-vs-tz-aware-Datetime cast hazard entirely (Polars silently treats
    naive sources as UTC under cast, which would shift boundaries on a
    non-UTC tz-aware parquet).
    """
    if isinstance(v, _date):
        return v
    return _date.fromisoformat(str(v)[:10])


def load_benchmark_metrics(
    case_study: str,
    label: str,
    period: Period = "overall",
) -> dict | None:
    # 中文说明
    # 返回所请求时段的 {sharpe, cagr, vol, n_periods} 指标块。
    #
    # 如果 JSON 文件缺失或所请求的指标块尚未填充，则返回 None（例如，
    # 案例没有留出集窗口时请求留出集指标块）。
    """Return the {sharpe, cagr, vol, n_periods} block for the requested period.

    None if the JSON is missing or the requested block is not populated (e.g.
    holdout block when the case study has no holdout window).
    """
    p = benchmark_dir(case_study) / f"{label}.json"
    if not p.exists():
        return None
    meta = json.loads(p.read_text())
    bp = meta.get("by_period")
    if bp is None:
        # 旧版文件未按时段划分指标。只有 overall 有意义。
        if period == "overall":
            return {k: meta[k] for k in ("sharpe", "cagr", "vol", "n_periods") if k in meta}
        return None
    return bp.get(period)


def load_benchmark_returns(
    case_study: str,
    label: str,
    period: Period = "overall",
) -> pl.DataFrame:
    # 中文说明
    # 返回按所请求时段截取的每日 ``ew_return`` 序列。
    #
    # 窗口边界以 JSON 中的 ``by_period.{validation,holdout}_window`` 为准。
    # 只要 JSON 文件存在，
    # 就以其中的 ``by_period`` 为准。窗口缺失表示写入方
    # 未填充该时段的数据（例如 ``ho_df.height < 2``）。此时调用方
    # 得到空数据帧，程序不会自动根据 ``setup.yaml`` 重新推算边界。
    # 只有在 JSON 文件缺失时（旧版文件未按时段划分），
    # 才回退到 ``setup.yaml.evaluation.{holdout_start, holdout_end}``。
    """Return the daily ``ew_return`` series sliced to the requested period.

    Boundary source of truth is the JSON's ``by_period.{validation,holdout}_window``.
    When the JSON is present,
    its ``by_period`` is authoritative. A missing window means the period was
    not populated by the writer (e.g. ``ho_df.height < 2``), and the consumer
    gets an empty frame rather than silently re-deriving from ``setup.yaml``.
    Falls back to ``setup.yaml.evaluation.{holdout_start, holdout_end}`` only
    when the JSON is absent (legacy unstratified files).
    """
    p = benchmark_dir(case_study) / f"{label}.parquet"
    if not p.exists():
        return pl.DataFrame()
    df = pl.read_parquet(p)
    if period == "overall":
        return df
    if period not in ("validation", "holdout"):
        raise ValueError(
            f"Unknown period {period!r}. Expected one of: 'overall', 'validation', 'holdout'."
        )

    json_p = benchmark_dir(case_study) / f"{label}.json"
    if json_p.exists():
        # 以 JSON 为准，按写入方记录的内容处理。
        bp = json.loads(json_p.read_text()).get("by_period", {}) or {}
        window = bp.get(f"{period}_window")
        if not window:
            return pl.DataFrame()
        start = _to_date(window[0])
        end = _to_date(window[1])
        return df.filter(
            (pl.col("timestamp").dt.date() >= start) & (pl.col("timestamp").dt.date() <= end)
        )

    # 对旧版文件采用回退逻辑，根据 setup.yaml 推算边界。
    setup_path = get_case_study_dir(case_study) / "config" / "setup.yaml"
    if not setup_path.exists():
        return df
    setup = yaml.safe_load(setup_path.read_text())
    e = setup.get("evaluation", {})
    hs, he = e.get("holdout_start"), e.get("holdout_end")
    if hs is None or he is None:
        return df if period == "validation" else pl.DataFrame()
    hs_d = _to_date(hs)
    he_d = _to_date(he)
    if period == "validation":
        return df.filter(pl.col("timestamp").dt.date() < hs_d)
    return df.filter(
        (pl.col("timestamp").dt.date() >= hs_d) & (pl.col("timestamp").dt.date() <= he_d)
    )
