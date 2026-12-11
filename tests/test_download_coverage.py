# 中文说明
# 阶段 4——防止测试覆盖退化：每个免费数据集都要保留一项针对实际数据源的漂移冒烟测试。
#
# 阶段 1 确保 ``download_all.py`` 的注册表与磁盘上的脚本
# 保持同步。阶段 3 为每个免费数据源添加一项实际检测外部漂移的冒烟测试。本测试
# 将两项要求结合起来，防止后续迭代在发布更多数据集时遗漏测试：
# 新发布的免费数据集必须列入免费数据集清单（阶段 1），*并且*
# 配有漂移测试（阶段 3），否则新增该数据集的 PR 就无法通过 CI。
#
# 本测试结果确定，无需联网，只通过内省检查测试模块和下载注册表，
# 因此可在每个 PR 的快速 ``test-unit`` 作业中运行。
"""Phase 4 — coverage ratchet: every free dataset keeps a live drift smoke.

Phase 1 keeps ``download_all.py``'s registry in lock-step with the on-disk
scripts. Phase 3 adds a live external drift smoke per free source. This test
welds the two together so coverage can't rot as later beats ship more datasets:
a newly shipped free dataset must appear in the free-tier list (Phase 1) *and*
carry a drift test (Phase 3), or CI fails on the PR that adds it.

Deterministic and network-free — it only introspects test modules and the
download registry, so it runs in the fast per-PR ``test-unit`` job.
"""

from __future__ import annotations

import tests.test_external_drift as drift
from tests.test_download_scripts_registry import DATA_DIR, FREE_TIER_SCRIPTS

# 将每个免费数据下载脚本（以阶段 1 的清单为唯一依据）映射到对应的漂移数据源键，
# tests/test_external_drift.py 必须按此键执行冒烟测试。此映射应与
# FREE_TIER_SCRIPTS 保持同步，一旦出现偏差，下面的测试就会明确报错。
FREE_SCRIPT_TO_DRIFT_SOURCE = {
    "etfs/market/download.py": "etf",
    "crypto/market/download.py": "crypto",
    "prediction_markets/download.py": "prediction_markets",
    "futures/positioning/cot_download.py": "cot",
    "factors/ff_download.py": "fama_french",
    "factors/aqr_download.py": "aqr",
    "equities/firm_characteristics/download.py": "firm_characteristics",
    "macro/download.py": "fred",
    "fx/market/download.py": "fx",
}


def _drift_test_names() -> set[str]:
    return {
        name for name in dir(drift) if name.startswith("test_") and callable(getattr(drift, name))
    }


def test_every_free_script_is_mapped_to_a_drift_source():
    # 中文说明
    # 新的免费数据集必须声明其漂移检测所针对的数据源才能发布。
    #
    # 后续迭代向 FREE_TIER_SCRIPTS 添加免费数据集时，本测试会一直失败，直到
    # 作者在此添加相应映射（下面的检查随即会要求为其添加 DRIFT_SOURCES 条目和
    # 漂移测试）。
    """A new free dataset can't ship without declaring its drift source.

    When a later beat adds a free dataset to FREE_TIER_SCRIPTS, this fails until
    the author maps it here (which in turn forces a DRIFT_SOURCES entry and a
    drift test via the checks below).
    """
    mapped = set(FREE_SCRIPT_TO_DRIFT_SOURCE)
    free = set(FREE_TIER_SCRIPTS)
    unmapped = free - mapped
    assert not unmapped, (
        f"free-tier download scripts with no drift-source mapping: {sorted(unmapped)} — "
        f"add them to FREE_SCRIPT_TO_DRIFT_SOURCE and give each a drift test."
    )
    stale = mapped - free
    assert not stale, (
        f"drift-source mappings for scripts no longer in FREE_TIER_SCRIPTS: {sorted(stale)} — "
        f"remove them (the dataset was dropped or renamed)."
    )


def test_mapped_scripts_exist_on_disk():
    # 中文说明
    # 映射中的每个免费数据下载脚本都指向实际存在的文件（可发现脚本改名）。
    """Every mapped free script resolves to a real file (catches a rename)."""
    missing = [rel for rel in FREE_SCRIPT_TO_DRIFT_SOURCE if not (DATA_DIR / rel).is_file()]
    assert not missing, f"mapped free-tier scripts missing on disk: {missing}"


def test_drift_sources_match_mapping():
    # 中文说明
    # ``DRIFT_SOURCES`` 与免费数据下载脚本的映射在两个方向上都保持一致。
    """``DRIFT_SOURCES`` and the free-script mapping are bidirectionally consistent."""
    declared = set(drift.DRIFT_SOURCES)
    mapped = set(FREE_SCRIPT_TO_DRIFT_SOURCE.values())
    assert declared == mapped, (
        f"DRIFT_SOURCES {sorted(declared)} != mapped free sources {sorted(mapped)} — "
        f"a source is declared without a script mapping (or vice versa)."
    )


def test_every_drift_source_has_a_test():
    # 中文说明
    # 每个已声明的漂移数据源都有对应的 ``test_<source>*`` 函数。
    """Each declared drift source is backed by a ``test_<source>*`` function."""
    names = _drift_test_names()
    for source in drift.DRIFT_SOURCES:
        assert any(n.startswith(f"test_{source}") for n in names), (
            f"drift source '{source}' has no test_{source}* function in "
            f"tests/test_external_drift.py — declared but not smoke-tested."
        )


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
