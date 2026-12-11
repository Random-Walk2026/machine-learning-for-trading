# 中文说明
# 由扫描器驱动的导入覆盖测试。
#
# 使用 ``envs.scan_imports`` 提取本书全部源代码中出现的每个第三方顶层导入项，然后逐一验证应当在当前 Docker 镜像中成功导入的项确实都能导入。
#
# 这项测试的目的是**检测漂移**。某章新增依赖时，扫描器会自动发现它，无需记着手动更新列表。如果读者构建的镜像未安装新包（或该包未在 ``IMAGE_OVERRIDES`` 中分类），测试就会明确报错，无需等到读者把笔记本运行到一半才遇到导入项缺失的问题。
#
# 当前镜像由环境变量 ``ML4T_IMAGE`` 指定（默认值为 ``"ml4t"``）。每个 Docker 镜像的入口点都应设置 ``ML4T_IMAGE=<image-id>``，以便测试对应的导入项。
"""Scanner-driven import-coverage test.

Uses ``envs.scan_imports`` to extract every third-party top-level import
that appears anywhere in the book's source code, then verifies each one
that's expected to resolve in the current Docker image actually does.

The point of this test is **drift detection**. When a chapter adds a
new dependency, the scanner picks it up automatically — no hand-edited
list to remember to update. If the new package isn't installed in the
image a reader built (or isn't classified in ``IMAGE_OVERRIDES``), the
test fails loudly instead of waiting for a reader to hit the missing
import mid-notebook.

The current image is taken from the ``ML4T_IMAGE`` environment variable
(defaulting to ``"ml4t"``). Each Docker image's entrypoint should set
``ML4T_IMAGE=<image-id>`` so the right set of imports gets exercised.
"""

from __future__ import annotations

import os

import pytest

from envs.scan_imports import (
    IMAGE_OVERRIDES,
    VALID_IMAGES,
    classify,
    scan_repo,
    try_import,
)

# 智能体或 CI 运行时未显式设置 ML4T_IMAGE 所用的默认镜像
_DEFAULT_IMAGE = "ml4t"


@pytest.fixture(scope="module")
def scanned_imports() -> set[str]:
    # 中文说明
    # 每个模块只运行一次扫描器，因为它会遍历整棵目录树。
    """Run the scanner once per module — it walks the whole tree."""
    return scan_repo()


@pytest.fixture(scope="module")
def classified(scanned_imports) -> dict[str, set[str]]:
    return classify(scanned_imports)


# -----------------------------------------------------------------------------
# 基本检查：扫描器确实能找到导入项
# -----------------------------------------------------------------------------


def test_scanner_discovers_reasonable_number_of_external_imports(scanned_imports) -> None:
    # 中文说明
    # 正常扫描应在 27 章 + 9 个案例研究中找到 50-200 个第三方导入项。超出这个范围说明过滤器有问题（过少：混入了标准库或第一方导入项；过多：所有导入项都被归为第三方）。
    """A healthy scan finds 50-200 third-party imports across 27 chapters +
    9 case studies. Outside that envelope indicates the filter is broken
    (too few: stdlib/first-party leaking in; too many: everything is being
    called third-party).
    """
    assert 50 <= len(scanned_imports) <= 200, (
        f"Scanner found {len(scanned_imports)} external imports — "
        "outside the plausible range for this repo"
    )


def test_scanner_finds_core_stack(scanned_imports) -> None:
    # 中文说明
    # 每次扫描都必须找到本书核心技术栈中的所有包。
    """The book's core stack must appear in every scan."""
    core = {"numpy", "pandas", "polars", "matplotlib", "scipy", "sklearn", "torch"}
    missing = core - scanned_imports
    assert not missing, f"core stack packages not detected: {missing}"


def test_scanner_excludes_stdlib(scanned_imports) -> None:
    # 中文说明
    # 基本回归检查：外部导入项中不应出现任何标准库名称。
    """Basic regression: no stdlib name should appear in external imports."""
    stdlib_leak = scanned_imports & {"os", "sys", "json", "pathlib", "re", "ast"}
    assert not stdlib_leak, f"stdlib names leaked into external set: {stdlib_leak}"


def test_scanner_excludes_first_party(scanned_imports) -> None:
    # 中文说明
    # 扫描器必须自动滤除第一方模块名称。
    """First-party names must be auto-filtered by the scanner."""
    first_party_leak = scanned_imports & {
        "utils",
        "data",
        "case_studies",
        "conftest",
    }
    assert not first_party_leak, f"first-party leaked: {first_party_leak}"


def test_scanner_excludes_repository_scripts(scanned_imports) -> None:
    repository_scripts = {
        "check_import_resolution",
        "notebook_provenance",
        "sanitize_notebook_paths",
        "strip_empty_cell_tags",
    }
    assert not scanned_imports & repository_scripts


# -----------------------------------------------------------------------------
# 分类不变量
# -----------------------------------------------------------------------------


def test_every_image_override_targets_a_valid_image() -> None:
    # 中文说明
    # IMAGE_OVERRIDES 中的每个包都必须映射到一个可识别的镜像 ID。
    """Every package in IMAGE_OVERRIDES must map to a recognized image id."""
    invalid = {pkg: img for pkg, img in IMAGE_OVERRIDES.items() if img not in VALID_IMAGES}
    assert not invalid, f"packages mapped to unknown images: {invalid}"


def test_okx_sdk_is_classified_in_reader_image(classified) -> None:
    assert "okx" in classified["ml4t"]


def test_every_override_target_appears_in_at_least_one_source_file(scanned_imports) -> None:
    # 中文说明
    # 清理无用条目：代码中应当有地方实际导入 IMAGE_OVERRIDES 中的每个包。如果没有任何代码使用某个包，它的分类条目就已过时。
    """Trim dead entries: a package in IMAGE_OVERRIDES should actually be
    imported somewhere. If none of the code uses it, the classification
    entry is stale.
    """
    stale = set(IMAGE_OVERRIDES) - scanned_imports
    assert not stale, (
        f"IMAGE_OVERRIDES entries no longer imported anywhere: {sorted(stale)} — "
        "remove them from envs/scan_imports.py"
    )


def test_classify_groups_partition_the_scanned_set(classified, scanned_imports) -> None:
    # 中文说明
    # 所有镜像分组的并集必须等于扫描所得的集合（没有未归组的导入项）。
    """The union of all image buckets must equal the scanned set (no orphans)."""
    union: set[str] = set()
    for bucket in classified.values():
        union |= bucket
    assert union == scanned_imports


# -----------------------------------------------------------------------------
# 核心测试：每个预期的导入项都能在此镜像中成功导入
# -----------------------------------------------------------------------------


def test_every_expected_import_resolves_in_current_image(classified) -> None:
    # 中文说明
    # 尝试导入扫描器归入此镜像的每个包。
    #
    # 镜像 ID 取自 ``$ML4T_IMAGE``（默认值为 ``ml4t``）。每个 Docker 镜像的入口点都应设置此变量。在本地运行 pytest 时使用默认值。
    """Attempt to import every package the scanner classified for this image.

    The image id comes from ``$ML4T_IMAGE`` (default ``ml4t``). Each Docker
    entrypoint should set this variable. Running pytest locally picks up
    the default.
    """
    image = os.environ.get("ML4T_IMAGE", _DEFAULT_IMAGE)
    expected = sorted(classified[image])

    failures: list[tuple[str, str]] = []
    for pkg in expected:
        ok, err = try_import(pkg)
        if not ok:
            failures.append((pkg, err))

    if failures:
        lines = "\n".join(f"  {pkg}: {err[:120]}" for pkg, err in failures)
        pytest.fail(
            f"{len(failures)} of {len(expected)} expected imports failed in "
            f"image={image!r}:\n{lines}"
        )


# -----------------------------------------------------------------------------
# 冒烟测试：我们随项目发布的第一方包也必须能导入（读者已安装本项目）
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    [
        "utils.paths",
        "utils.modeling",
        "data",
        "case_studies.utils.analytics",
        "case_studies.utils.signals",
        "case_studies.utils.allocation",
        "case_studies.utils.registry.metrics",
    ],
)
def test_first_party_modules_import(module: str) -> None:
    # 中文说明
    # 第一方包必须能正常加载。这项回归检查用于发现重构对 data/* 或 case_studies/* 包目录树造成的破坏。
    """First-party packages must load cleanly — regression guard for refactors
    that break the data/* or case_studies/* package tree."""
    ok, err = try_import(module)
    assert ok, f"first-party import failed: {module}: {err[:200]}"
