# 中文说明
# 用于归属判定和展示的辅助函数，在信息不足时不予归属或展示相应的队列诊断结果。
"""Fail-closed attribution and presentation helpers for cohort diagnostics."""

from __future__ import annotations

from typing import Any

MIN_PBO_COMBINATIONS = 10


def cohort_metric_attribution(cohort: dict[str, Any], carrier_hash: str) -> dict[str, Any]:
    # 中文说明
    # 判断队列诊断结果是否属于所选载体。
    """Identify whether cohort diagnostics belong to the selected carrier."""
    leader_hash = cohort.get("leader_hash")
    if not leader_hash:
        raise ValueError("cohort_metrics row has no leader_hash")
    is_carrier = leader_hash == carrier_hash
    subject = "pinned carrier" if is_carrier else f"family cohort leader {leader_hash}"
    return {
        "leader_hash": leader_hash,
        "carrier_hash": carrier_hash,
        "applies_to_carrier": is_carrier,
        "subject": subject,
    }


def reportable_pbo(
    pbo: float | None,
    n_combinations: float | int | None,
    *,
    minimum: int = MIN_PBO_COMBINATIONS,
) -> dict[str, Any]:
    # 中文说明
    # 返回用于展示的 PBO 结果，组合数不足时不显示估计值。
    """Return a PBO presentation that suppresses underidentified estimates."""
    count = int(n_combinations) if n_combinations is not None else None
    if pbo is None or count is None:
        return {"value": None, "status": "unavailable", "n_combinations": count}
    if count < minimum:
        return {
            "value": None,
            "status": f"insufficient combinations ({count} < {minimum})",
            "n_combinations": count,
        }
    return {"value": float(pbo), "status": "available", "n_combinations": count}
