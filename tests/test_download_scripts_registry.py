# 中文说明
# 防止下载脚本注册表覆盖范围退化的测试。
#
# ``download_all.py`` 通过 shell 调用
# ``DOWNLOAD_SCRIPTS`` 中各路径所指的脚本来调度下载。如果下载器改名或移位后没有更新
# 映射，问题就会悄然潜入调度流程，直到运行时才出现“找不到脚本”的提示。
# CI 检测不到这个问题，读者却会遇到它。这些测试从两个方向确保映射与磁盘上的脚本
# 保持同步。如果添加了*新的* ``download.py`` 却没有将其注册，测试就会失败
# （从而防止后续迭代在发布更多数据集时出现覆盖缺口）。
"""Coverage-ratchet tests for the download-script registry.

``download_all.py`` dispatches by shelling out to the paths in
``DOWNLOAD_SCRIPTS``. If a downloader is renamed or moved without updating the
map, dispatch silently degrades to "Script not found" at runtime — invisible to
CI until a reader hits it. These tests keep the map and the on-disk scripts in
lock-step, in both directions, and fail when a *new* ``download.py`` is added
without wiring it in (so coverage can't rot as later beats ship more datasets).
"""

from __future__ import annotations

from pathlib import Path

import pytest

import data.download_all as da

DATA_DIR = Path(da.__file__).parent

# 读者使用 ``download_all.py --free-only`` 可获取的免费数据集（无需 API
# 密钥，或使用免费密钥）。这份清单是唯一依据：下面的注册表覆盖测试确保这些脚本随版本发布，
# 而 ``tests/test_download_coverage.py``（阶段 4）确保
# 每个数据集都保留一项针对实际数据源的漂移冒烟测试。因此，新增的免费数据集必须同时具备
# 注册表条目和外部漂移测试才能合入。
FREE_TIER_SCRIPTS = (
    "etfs/market/download.py",
    "crypto/market/download.py",
    "prediction_markets/download.py",
    "futures/positioning/cot_download.py",
    "factors/ff_download.py",
    "factors/aqr_download.py",
    "equities/firm_characteristics/download.py",
    "macro/download.py",
    "fx/market/download.py",
)


def _discovered_download_scripts() -> set[str]:
    # 中文说明
    # 磁盘上的所有下载脚本，路径均相对于 ``data/``。
    """All download scripts on disk, as paths relative to ``data/``."""
    found = set(DATA_DIR.glob("**/download.py")) | set(DATA_DIR.glob("**/*_download.py"))
    return {str(p.relative_to(DATA_DIR)) for p in found}


@pytest.mark.parametrize("script_name,relative_path", sorted(da.DOWNLOAD_SCRIPTS.items()))
def test_registered_script_exists(script_name, relative_path):
    # 中文说明
    # DOWNLOAD_SCRIPTS 中的每个条目都指向实际存在的文件。
    """Every entry in DOWNLOAD_SCRIPTS resolves to a real file."""
    assert (DATA_DIR / relative_path).is_file(), (
        f"DOWNLOAD_SCRIPTS['{script_name}'] -> {relative_path} does not exist; "
        "a downloader was renamed/moved without updating download_all.py"
    )


def test_every_download_script_is_registered():
    # 中文说明
    # 防止覆盖范围退化：注册表不得遗漏任何下载脚本。
    """Coverage ratchet: no download script may be orphaned from the registry."""
    registered = set(da.DOWNLOAD_SCRIPTS.values())
    discovered = _discovered_download_scripts()
    unregistered = discovered - registered
    assert not unregistered, (
        f"download scripts present on disk but missing from DOWNLOAD_SCRIPTS: "
        f"{sorted(unregistered)} — wire them into download_all.py (or rename)."
    )


def test_free_tier_scripts_present():
    # 中文说明
    # 读者使用 `download_all.py --free-only` 可获取的免费数据集，其下载脚本必须全部随版本发布。
    """The free datasets a reader gets with `download_all.py --free-only` all ship."""
    missing = [p for p in FREE_TIER_SCRIPTS if not (DATA_DIR / p).is_file()]
    assert not missing, f"free-tier download scripts missing: {missing}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
