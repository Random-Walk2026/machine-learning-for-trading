# 中文说明
# 通过复制文件来构建数据的构建器，必须拒绝缺少所需文件的生产目录树。
#
# ``tests/create_test_data.py`` 中有四个使用已下载源文件的构建器，它们会复制
# 生产目录中的全部文件。这是有意设计的：生产目录新增的文件也应随构建结果一起交付，
# 不应被悄然剔除。不过，这也意味着构建成功本身并不能证明文件齐全。
# 完整性靠每个构建器检查的 ``*_REQUIRED`` 元组来保证：其中列出了加载器可以按名称指定、
# 或笔记本会按路径打开的文件。
#
# 如果无法证明一项防护检查会被触发，它就起不到防护作用。这些测试使用模拟的源目录树来构建各个数据集，
# 每次移除一个必需文件，并断言构建过程会抛出异常，
# 且在异常信息中指明缺少的文件及用于获取该文件的脚本。
#
# 这里使用人工构造的源目录树，而非实际的生产目录树：这些构建器只复制字节，不解析
# 任何内容，因此只要文件名正确，就能像真实文件一样检验这项防护。
# 这样做是有意为之，并非为了省事。读取生产数据的测试只能在工作站上运行，
# 在 CI 中则会被跳过。如果防护检查从来不运行，就和没有这项防护存在同样的缺陷。
"""A copying builder has to refuse a production tree that is missing what it needs.

The four downloaded-source builders in ``tests/create_test_data.py`` copy whatever
production carries. That is deliberate - a production directory that has gained a file
should ship it rather than be silently trimmed - but it means the build itself proves
nothing about completeness. What proves it is the ``*_REQUIRED`` tuple each builder
checks: the files a loader can name or a notebook opens by path.

A guard that cannot be shown to fire is not a guard. These tests build each dataset
against a shadow source tree with one required file removed, and assert the build
raises and names the file and the script that fetches it.

The source tree is synthesised, not production: these builders copy bytes and parse
nothing, so a file of the right name exercises the guard exactly as the real one would.
That is deliberate rather than convenient. A test that reads production can only run on
the workstation, and in CI it would skip - and a guard whose check never runs is the
same defect as the guard not existing.
"""

from pathlib import Path

import pytest

from tests.create_test_data import (
    AQR_DIR,
    AQR_REQUIRED,
    FF_DIR,
    FF_REQUIRED,
    MACRO_DIR,
    MACRO_REQUIRED,
    ONCHAIN_DIR,
    ONCHAIN_REQUIRED,
    build_aqr_factors,
    build_crypto_onchain,
    build_fama_french_factors,
    build_fred_macro,
)

# 为每个数据源列出一个生产目录中存在、但所有 *_REQUIRED 元组都未列出的文件名。
# 这样，成功用例就能证明构建器复制的不仅是最低要求的文件，
# 从而确保生产目录新增的文件也会随构建结果交付。
EXTRAS = {
    "factors/fama-french": ("bp_me_monthly.parquet",),
    "factors/aqr": ("esg_frontier.parquet", "metadata.json"),
    "macro": ("fred_macro_dictionary.parquet",),
    "crypto/onchain": (),
}

CASES = [
    pytest.param(build_fama_french_factors, FF_DIR, FF_REQUIRED, "ff_download.py", id="ff"),
    pytest.param(build_aqr_factors, AQR_DIR, AQR_REQUIRED, "aqr_download.py", id="aqr"),
    pytest.param(build_fred_macro, MACRO_DIR, MACRO_REQUIRED, "download_alfred.py", id="macro"),
    pytest.param(build_crypto_onchain, ONCHAIN_DIR, ONCHAIN_REQUIRED, "download.py", id="onchain"),
]


def _source(root: Path, directory: Path, required: tuple[str, ...], omit: str) -> Path:
    # 中文说明
    # 模拟的生产目录树，包含必需文件和额外文件，但排除 ``omit`` 指定的文件。
    """A stand-in production tree holding the required files plus extras, minus ``omit``."""
    staged = root / directory
    staged.mkdir(parents=True)
    for name in (*required, *EXTRAS[directory.as_posix()]):
        if name != omit:
            (staged / name).write_bytes(b"")
    return root


@pytest.mark.parametrize(("build", "directory", "required", "script"), CASES)
def test_a_missing_required_file_fails_the_build(
    build, directory: Path, required: tuple[str, ...], script: str, tmp_path: Path
) -> None:
    # 中文说明
    # 逐一测试每个必需文件，每次移除一个。元组中的条目如果没有任何检查，就只是摆设。
    """Every required file, one at a time. A tuple entry nothing checks is decoration."""
    for name in required:
        source = _source(tmp_path / name, directory, required, omit=name)
        with pytest.raises(FileNotFoundError) as excinfo:
            build(source, tmp_path / "out" / name)
        message = str(excinfo.value)
        assert name in message, f"{name} removed but not named in: {message}"
        assert script in message, f"{name} failure does not say what fetches it: {message}"


@pytest.mark.parametrize(("build", "directory", "required", "script"), CASES)
def test_a_complete_source_builds(
    build, directory: Path, required: tuple[str, ...], script: str, tmp_path: Path
) -> None:
    # 中文说明
    # 反向对照：不移除任何文件时，同样的调用会成功。
    #
    # 没有这个对照，即使构建器无条件抛出异常，也能通过上面的所有用例。
    """The negative half: with nothing removed the same call succeeds.

    Without this, a builder that raised unconditionally would pass every case above.
    """
    source = _source(tmp_path / "full", directory, required, omit="")
    written = build(source, tmp_path / "out")
    names = {path.name for path in written}
    assert names >= set(required)
    assert names >= set(EXTRAS[directory.as_posix()]), "the builder copied only the minimum"


def test_initial_release_is_required_and_comes_from_its_own_script() -> None:
    # 中文说明
    # 用回归测试锁定这一要求，因为这个文件曾被遗漏，而且当时没有发现。
    #
    # `fred_macro_initial_release.parquet` 由 `download_alfred.py` 写入，而其他所有
    # FRED 文件都来自 `download.py`，所以生产目录树可能包含其他所有文件，
    # 唯独缺少这一个。`07_macro_data_alignment` 会无条件调用 `load_macro_initial_release()`：
    # 此前缺少此文件时，构建仍然成功，笔记本却会抛出异常。
    """A regression pin, because this one was omitted and the omission was invisible.

    `fred_macro_initial_release.parquet` is written by `download_alfred.py` while every
    other FRED file comes from `download.py`, so a production tree can hold all of them
    and not this one. `07_macro_data_alignment` calls `load_macro_initial_release()`
    unconditionally: without the file the build succeeded and the notebook raised.
    """
    assert "fred_macro_initial_release.parquet" in MACRO_REQUIRED
