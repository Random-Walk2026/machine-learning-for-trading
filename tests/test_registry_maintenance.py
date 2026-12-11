# 中文说明
# 测试按语义维护回测记录的操作是否具有幂等性。
"""Tests for idempotent semantic backtest maintenance."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from case_studies.utils.registry.maintenance import (
    deduplicate_semantic_backtests,
    find_semantic_backtest_duplicates,
)
from case_studies.utils.registry.specs import backtest_hash_from_parts
from case_studies.utils.registry.store import REGISTRY_SCHEMA_SQL


def _seed_duplicate_registry(path: Path) -> None:
    old_spec = {
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 5, "universe_filter": "full"}
        }
    }
    current_spec = {
        "strategy": {
            "signal": {
                "method": "equal_weight_top_k",
                "top_k": 5,
                "universe_filter": "full",
                "direction": "long_only",
            }
        }
    }
    with closing(sqlite3.connect(str(path))) as db, db:
        db.executescript(REGISTRY_SCHEMA_SQL)
        db.execute(
            "INSERT INTO training_runs "
            "(training_hash, family, label, config_name, created_at) VALUES (?,?,?,?,?)",
            ("train", "linear", "ret_to_expiry", "ridge", "2026-07-21"),
        )
        db.execute(
            "INSERT INTO prediction_sets "
            "(prediction_hash, training_hash, split, created_at) VALUES (?,?,?,?)",
            ("pred", "train", "validation", "2026-07-21"),
        )
        for backtest_hash, spec in (("legacy", old_spec), ("current", current_spec)):
            db.execute(
                "INSERT INTO backtest_runs "
                "(backtest_hash, prediction_hash, spec_json, stage, created_at) VALUES (?,?,?,?,?)",
                (backtest_hash, "pred", json.dumps(spec), "signal", "2026-07-21"),
            )
            db.execute(
                "INSERT INTO backtest_metrics (backtest_hash, computed_at, sharpe) VALUES (?,?,?)",
                (backtest_hash, "2026-07-21", 0.1),
            )


def test_semantic_backtest_deduplication_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "registry.db"
    _seed_duplicate_registry(db_path)

    dry_run = deduplicate_semantic_backtests(db_path)
    assert len(dry_run) == 1
    assert len(dry_run[0].drop_hashes) == 1

    applied = deduplicate_semantic_backtests(db_path, apply=True)
    assert applied == dry_run
    assert deduplicate_semantic_backtests(db_path, apply=True) == []

    with closing(sqlite3.connect(str(db_path))) as db:
        assert db.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM backtest_metrics").fetchone()[0] == 1


def _seed_twin_registry(path: Path, keep_hash: str, decoy_hash: str, spec: dict) -> None:
    # 中文说明
    # 同一份配置有两种写法，当前代码能按哈希定位的那条记录排在第二位。
    """Two spellings of one spec, with the addressable row sorting second."""
    with closing(sqlite3.connect(str(path))) as db, db:
        db.executescript(REGISTRY_SCHEMA_SQL)
        db.execute(
            "INSERT INTO training_runs "
            "(training_hash, family, label, config_name, created_at) VALUES (?,?,?,?,?)",
            ("train", "linear", "ret_to_expiry", "ridge", "2026-09-18"),
        )
        db.execute(
            "INSERT INTO prediction_sets "
            "(prediction_hash, training_hash, split, created_at) VALUES (?,?,?,?)",
            ("pred", "train", "validation", "2026-09-18"),
        )
        explicit = json.loads(json.dumps(spec))
        explicit["backtest_config"]["position_sizing"]["share_rounding"] = "nearest"
        for backtest_hash, row_spec in ((decoy_hash, explicit), (keep_hash, spec)):
            db.execute(
                "INSERT INTO backtest_runs "
                "(backtest_hash, prediction_hash, spec_json, stage, created_at) VALUES (?,?,?,?,?)",
                (backtest_hash, "pred", json.dumps(row_spec), "signal", "2026-09-18"),
            )


def test_deduplication_keeps_the_row_the_current_code_addresses(tmp_path: Path) -> None:
    # 中文说明
    # 不能按哈希值的十六进制排序决定两条等价记录中保留哪一条。
    #
    # 每组中，配置曾用过的每种写法各占一行，其中只有一行与
    # `backtest_hash_from_parts` 当前返回的哈希值对应。如果删除这一行，下次遍历配置时，
    # 程序就无法在算出的地址找到记录，只好重新运行该配置并再次登记。
    # 省略引擎默认值正是为了避免这种重复计算。
    """Hex order must not decide which twin survives.

    A group holds one row per spelling the spec has had, and only one of them answers to
    the hash `backtest_hash_from_parts` returns today. Drop that one and the next sweep
    finds nothing at the address it computes, re-runs the configuration and registers it
    again - the compute the elision of engine defaults exists to avoid.
    """
    spec = {
        "strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 5}},
        "backtest_config": {"position_sizing": {"share_type": "integer"}},
    }
    keep_hash = backtest_hash_from_parts("pred", spec)
    decoy_hash = "0" * len(keep_hash)
    assert decoy_hash < keep_hash, "the decoy must sort first, or the test proves nothing"

    db_path = tmp_path / "registry.db"
    _seed_twin_registry(db_path, keep_hash, decoy_hash, spec)

    duplicates = find_semantic_backtest_duplicates(db_path)
    assert len(duplicates) == 1
    assert duplicates[0].keep_hash == keep_hash
    assert duplicates[0].drop_hashes == (decoy_hash,)
