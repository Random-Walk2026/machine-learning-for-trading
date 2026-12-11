# 中文说明
# 载体的权威锁定值，以及基于注册表的载体标识解析。
"""Authoritative carrier pins and registry-backed carrier identity resolution."""

from __future__ import annotations

import sqlite3
from functools import cache
from pathlib import Path

import polars as pl

from utils.paths import get_case_study_dir

# 这些值由各案例研究的负责人维护。调用方直接导入此映射，
# 无需复制这些值，也无需将其改写为按配置名称筛选的条件。
#
# 文档规定选择验证集回测中夏普比率最高的策略，而锁定值允许负责人事先明确指定其他选择。
# 因此，只有当负责人能给出理由，且该理由
# 并非来自对结果的解读时，才会记录锁定值。每次重新运行该案例研究的参数扫描，
# 都必须手动重新推导锁定值，因为回测哈希涵盖
# 整套策略规格，而重新运行会生成新的哈希值。因此，
# 通常无需设置锁定值：在此处没有条目的案例研究按既定规则选择，
# 无需维护。
#
# 直到 2026-08-25，`us_firm_characteristics` 还有一个条目，但设置它的理由
# 已无据可查。重新运行参数扫描后，该条目匹配不到任何行，导致
# `resolve_canonical_rank1_lineage` 在该案例研究的策略分析中，刚执行到第一个
# 包含实质分析的单元格就抛出了异常。唯一有依据的替代值恰好就是
# 既定规则选出的值，锁定它既不会改变选择，又会再次失效。
#
# `sp500_options` 是最后一个条目，也在 2026-09-01 遇到了同样的问题。其锁定值
# 沿用自最初的发布版本，没有记录设置理由，重新运行参数扫描后也匹配不到任何行，
# 因此，还没开始在留出集上评估，`select_best_model` 就抛出了异常。
# 唯一能得出的替代值只能从当前结果中读取，
# 而文档明确规定锁定值不能这样确定。现在映射为空，
# 这正是上文所说的正常状态。
CARRIER_PINS: dict[str, str] = {}


def carrier_pin(case_study: str) -> str | None:
    # 中文说明
    # 若负责人设置了验证集回测哈希前缀，则返回该前缀。
    """Return the owner-controlled validation backtest-hash prefix, if any."""
    return CARRIER_PINS.get(case_study)


@cache
def _carrier_config_name(case_study: str, db_path_str: str) -> str:
    pin = carrier_pin(case_study)
    if pin is None:
        raise ValueError(f"No carrier pin is configured for {case_study}")

    db_path = Path(db_path_str)
    if not db_path.exists():
        raise FileNotFoundError(f"Carrier registry does not exist: {db_path}")

    with sqlite3.connect(str(db_path)) as db:
        rows = db.execute(
            """
            SELECT DISTINCT t.config_name
            FROM backtest_runs b
            JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE b.backtest_hash LIKE ?
            """,
            (pin + "%",),
        ).fetchall()
    names = {row[0] for row in rows if row[0] is not None}
    if len(names) != 1:
        raise RuntimeError(
            f"Carrier pin {pin!r} for {case_study} resolved to {sorted(names)!r}; "
            "expected exactly one config_name"
        )
    return names.pop()


def carrier_config_name(case_study: str, db_path: Path | None = None) -> str:
    # 中文说明
    # 将锁定值解析为对应的模型配置，无需另行记录负责人的选择。
    """Resolve a pin to its model config without duplicating owner choices."""
    path = db_path or (get_case_study_dir(case_study) / "run_log" / "registry.db")
    return _carrier_config_name(case_study, str(path.resolve()))


def filter_to_carrier_config(
    df: pl.DataFrame,
    case_study: str,
    *,
    db_path: Path | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 筛选候选数据框，仅保留锁定模型对应的行；若候选数据与锁定配置不符，则报错终止。
    """Filter a candidate frame to its pinned model, failing closed on drift."""
    if carrier_pin(case_study) is None or df.is_empty():
        return df
    if "config_name" not in df.columns:
        raise pl.exceptions.ColumnNotFoundError(
            f"config_name is required to apply carrier pin for {case_study}"
        )
    name = carrier_config_name(case_study, db_path)
    pinned = df.filter(pl.col("config_name") == name)
    if pinned.is_empty():
        raise ValueError(
            f"Carrier config {name!r} for {case_study} is absent after candidate filters"
        )
    return pinned


def prioritize_carrier_hash(df: pl.DataFrame, case_study: str) -> pl.DataFrame:
    # 中文说明
    # 将锁定的行移至首位，保留其余行作为备选；若无法应用锁定值，则报错终止。
    """Move the pinned row first while retaining fallbacks, failing closed."""
    pin = carrier_pin(case_study)
    if pin is None or df.is_empty():
        return df
    if "backtest_hash" not in df.columns:
        raise pl.exceptions.ColumnNotFoundError(
            f"backtest_hash is required to apply carrier pin for {case_study}"
        )
    is_pinned = pl.col("backtest_hash").str.starts_with(pin)
    if df.filter(is_pinned).is_empty():
        raise ValueError(f"Carrier pin {pin!r} for {case_study} is absent after candidate filters")
    return pl.concat([df.filter(is_pinned), df.filter(~is_pinned)], how="vertical")
