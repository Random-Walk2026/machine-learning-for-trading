# 中文说明
# 供各章教学笔记本使用的预测结果缓存。
#
# 以 spec 内容的哈希值为键缓存长格式预测数据框，
# 这样，重新运行可视化或结果解读单元格时，
# 就无需重新训练上游阶段的模型。缓存文件存放在以下路径：
#
#     {chapter_dir}/output/predictions/{notebook_id}/{spec_hash}.parquet
#
# Git 会忽略该路径。
#
# 数据框结构（必需列）：
#
#     date    -- 标识预测期的值
#     symbol  -- 标识资产的值
#     y_pred  -- 浮点数，模型预测值
#     y_true  -- 浮点数，预测期内实际实现的收益率
#
# 可选列：
#
#     forecaster -- 字符串标签，用于在同一笔记本将多个预测模型的结果纵向合并为一个数据框时
#                   标识各个模型（如 Constant / AR(1) / EWMA）。
#
# 典型用法::
#
#     from utils.predictions_cache import load_predictions, save_predictions
#
#     spec = {
#         "data": {"source": "etfs", "start": START_DATE, "end": END_DATE,
#                  "max_symbols": MAX_SYMBOLS},
#         "model": {"name": "rp_pca", "n_factors": N_FACTORS,
#                   "focus_gamma": focus_gamma},
#         "forecasters": ["Constant", "AR(1)", "EWMA"],
#     }
#     cached = load_predictions(chapter=14, notebook_id="rp_pca", spec=spec)
#     if cached is None:
#         # ... 执行阶段 1-3 的高开销计算，构建长格式数据框 `frame` ...
#         save_predictions(chapter=14, notebook_id="rp_pca", spec=spec, frame=frame)
#         cached = frame
#
#     # 下游代码使用 `cached` 绘图或汇总 IC。
#
# spec 字典规定了缓存复用的条件：任何会实质性改变预测结果的值
# 都必须包含在字典中。两次运行的 spec 哈希值相同，就会共用一个
# 缓存条目。因此，如果更改超参数却没有更新 spec，程序就会
# 在没有任何提示的情况下复用过时的预测结果。
"""Predictions cache for chapter teaching notebooks.

Cache long-form prediction frames keyed by a content-addressed spec hash so
re-running visualization / interpretation cells doesn't require re-training
the upstream stages. Cache files live under

    {chapter_dir}/output/predictions/{notebook_id}/{spec_hash}.parquet

which is gitignored.

Frame schema (required columns):

    date    -- value identifying the prediction period
    symbol  -- value identifying the asset
    y_pred  -- float, model prediction
    y_true  -- float, realised forward return

Optional column:

    forecaster -- string label, when one notebook stacks multiple forecasters
                  (e.g. Constant / AR(1) / EWMA) into a single frame.

Typical use::

    from utils.predictions_cache import load_predictions, save_predictions

    spec = {
        "data": {"source": "etfs", "start": START_DATE, "end": END_DATE,
                 "max_symbols": MAX_SYMBOLS},
        "model": {"name": "rp_pca", "n_factors": N_FACTORS,
                  "focus_gamma": focus_gamma},
        "forecasters": ["Constant", "AR(1)", "EWMA"],
    }
    cached = load_predictions(chapter=14, notebook_id="rp_pca", spec=spec)
    if cached is None:
        # ... expensive Stage 1-3 work, build long-form `frame` ...
        save_predictions(chapter=14, notebook_id="rp_pca", spec=spec, frame=frame)
        cached = frame

    # downstream code consumes `cached` for plotting / IC summaries.

The spec dict is the contract: any value that materially changes the
predictions must appear in it. Two runs that share a spec hash will share a
cache entry, so changing a hyperparameter without updating the spec will
silently reuse stale predictions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

from utils.paths import get_chapter_dir

REQUIRED_COLUMNS = ("date", "symbol", "y_pred", "y_true")
KEY_LENGTH = 12


def predictions_cache_key(spec: dict) -> str:
    # 中文说明
    # 取规范化后的 spec 的 SHA-1 哈希值的前 12 个十六进制数字。
    """SHA-1 hash of the canonicalised spec; first 12 hex digits."""
    payload = json.dumps(spec, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:KEY_LENGTH]


def predictions_cache_path(chapter: int | str, notebook_id: str, spec: dict) -> Path:
    # 中文说明
    # 返回由输入唯一确定的 Parquet 文件路径，不创建文件或其上级目录。
    """Deterministic parquet path; does not create the file or its parents."""
    root = get_chapter_dir(chapter) / "output" / "predictions" / notebook_id
    return root / f"{predictions_cache_key(spec)}.parquet"


def load_predictions(chapter: int | str, notebook_id: str, spec: dict) -> pl.DataFrame | None:
    # 中文说明
    # 返回缓存的预测数据框，如果缓存条目不存在，则返回 None。
    """Return the cached predictions frame, or None if no cache entry exists."""
    path = predictions_cache_path(chapter, notebook_id, spec)
    if not path.exists():
        return None
    return pl.read_parquet(path)


def save_predictions(chapter: int | str, notebook_id: str, spec: dict, frame: pl.DataFrame) -> Path:
    # 中文说明
    # 将预测数据框写入按 spec 内容寻址的缓存位置。
    """Write predictions frame to its content-addressed cache location."""
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            f"predictions frame missing required columns {missing}; have {list(frame.columns)}"
        )
    path = predictions_cache_path(chapter, notebook_id, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return path
