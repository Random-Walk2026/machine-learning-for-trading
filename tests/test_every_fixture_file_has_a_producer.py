# 中文说明
# 测试夹具中的大部分文件都没有生成器，而当时没有任何测试能发现这一点。
#
# `tests/test_fixture_manifest_matches_builders.py` 逐一核对每个*已声明*的数据集，
# 检查它是否与其构建器以及磁盘上的数据一致。
# `tests/test_one_producer_per_fixture_file.py` 检查两个生成器是否
# 写入了同一路径。这两项测试都不会查看夹具根目录，找出哪些文件
# 没有生成器负责。因此，一个文件可能在夹具中放上一年，始终无法
# 重建，而所有测试仍然通过。327 个文件中就有 149 个是这样
# 留下来的。
#
# 没有生成器的文件，在生产数据迁移时无法重新生成，也无法与生产数据
# 核对，更无从解释其来历。清理积压文件时发现，有三个文件逐字节完全相同，
# 都位于迁移前的路径，已没有代码读取；有一个文件包含整个 FinancialPhraseBank
# 语料库，文件名却表明它只包含标注者意见一致的子集；还有一个期权面板，
# 其标的范围与加载器文档所述不同，导致第 8 章的一个笔记本在 CI 中请求的
# 八个标的有四个返回空数据。另有一个位于 `nasdaq100_taq/` 的面板，
# 包含 20,000 行纯成交数据，没有任何代码会解析到这个路径：
# `load_nasdaq100_taq` 读取的是 `trade_and_quotes/symbol=*`。
#
# `UNPRODUCED` 现在只剩下最后这个文件。这份清单只允许收缩：新增的夹具文件如果
# 没有生成器，测试就会立即失败；需要豁免的文件必须在这里列明；一旦有了生成器，
# 文件就必须移出清单。清单只减不增。
#
# 声明的生成器有两个，全部生成器也就这两个。`create_test_data.py` 从生产数据
# 派生测试数据，每个 `Dataset` 都列明自己负责的路径；`generate_test_microstructure.py`
# 生成合成数据，`generate_all` 返回它写入的文件。`generate_skip_data.py` 曾是
# 第三个生成器，向夹具中的两个路径写入数据，却都未声明。后来发现，没有任何加载器
# 会解析到这两个路径，因此没有将它列为生成器，而是将其输出限制在 `intermediates/`。
"""Most of the fixture had no producer, and no test could see that.

`tests/test_fixture_manifest_matches_builders.py` checks every *declared* dataset
against its builder and against the data on disk.
`tests/test_one_producer_per_fixture_file.py` checks that the two producers do not
write the same path. Neither looks at the fixture root and asks which files no
producer accounts for, so a file could sit in the fixture for a year with nothing
able to rebuild it and every test still pass - which is how 149 of 327 files got
there.

A file with no producer cannot be regenerated when production moves, cannot be
checked against production, and cannot be explained. The backlog turned up three
files byte-identical to each other at pre-migration paths that nothing reads, one
holding the whole FinancialPhraseBank corpus under a filename that promises the
unanimous subset, an options panel built from a different universe than the one its
loader documents - so four of the eight symbols a chapter-8 notebook asks for came
back empty under CI - and a 20,000-row trade-only panel at `nasdaq100_taq/`, which
no code resolves at all: `load_nasdaq100_taq` reads `trade_and_quotes/symbol=*`.

`UNPRODUCED` is down to that last one, and it is the ratchet: a new fixture file with
no producer fails immediately, an exemption has to be named here, and a file that
gains a producer has to leave the list. It only shrinks.

Two producers are declared, and two is the whole list. `create_test_data.py` derives
from production and each `Dataset` names what it owns; `generate_test_microstructure.py`
is synthetic and `generate_all` returns what it writes. `generate_skip_data.py` used to
be a third, writing two paths into the fixture and declaring neither; both turned out to
be paths no loader resolves, so it was cut back to `intermediates/` instead of declared.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import generate_test_microstructure as generator  # noqa: E402

from tests.create_test_data import DATASETS  # noqa: E402

# 只剩一个文件需要删除，无须为它补充声明，因为没有代码会解析到
# `nasdaq100_taq/`。`load_nasdaq100_taq` 读取 `trade_and_quotes/symbol=*`，该路径由
# `generate_test_microstructure.py` 写入。第 3 章的两个 TAQ 笔记本都通过这个加载器
# 访问数据。文件本身有 20,000 行，相邻两行均相隔 117 秒，
# 涵盖五个标的在 2020 年三月的二十个交易日。每行的 `event_type` 都是 "trade"，
# 没有任何报价事件。因此，它既不是 `nasdaq100_taq` 这个名称所指的 AlgoSeek
# 逐笔数据样本，也不能用于运行 Lee-Ready 一节的分析。
# 这个条目还要再保留一次变更：从清单中移除它和从夹具中删除文件
# 不能在一次提交中完成，因为无论哪一项先合入，所有尚未合入另一项的分支上
# 都会有一项测试失败。
UNPRODUCED = frozenset({"equities/market/microstructure/nasdaq100_taq/data.parquet"})


def _owned_by_a_dataset(on_disk: set[str]) -> set[str]:
    # 中文说明
    # `create_test_data.py` 声明负责的文件，目录条目已展开。
    #
    # 展开时以磁盘上的实际内容为准，而非照抄清单：`Dataset.owns` 可以指定
    # 一个目录，这项检查关注的是哪些实际文件被涵盖。
    """The files `create_test_data.py` claims, with directory entries expanded.

    Expanded against what is on disk rather than listed: `Dataset.owns` may name a
    directory, and the point of the check is which real files are covered.
    """
    covered: set[str] = set()
    for dataset in DATASETS:
        for owned in dataset.owns:
            prefix = owned.as_posix()
            covered |= {path for path in on_disk if path == prefix or path.startswith(f"{prefix}/")}
    return covered


@pytest.fixture(scope="module")
def fixture_root(test_data_dir: Path) -> Path:
    # 中文说明
    # 返回测试数据的检出目录，否则跳过测试。
    #
    # 生产数据没有清单。用这些声明检查生产数据，属于检查对象选错了，
    # 不能算作测试失败。
    """The test-data checkout, or a skip.

    Production has no manifest, and against production these declarations are a
    category error rather than a failure.
    """
    if not (test_data_dir / "manifest.json").is_file():
        pytest.skip(f"{test_data_dir} is not a test-data checkout (no manifest.json)")
    return test_data_dir


@pytest.fixture(scope="module")
def on_disk(fixture_root: Path) -> set[str]:
    # 中文说明
    # 所有夹具数据文件的路径，均相对于根目录。清单用于描述这些文件，
    # 因此它本身不算夹具文件。
    """Every fixture data file, relative to the root. The manifest describes, so it
    is not itself a fixture file."""
    return {
        path.relative_to(fixture_root).as_posix()
        for path in fixture_root.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }


@pytest.fixture(scope="module")
def produced(on_disk: set[str], tmp_path_factory) -> set[str]:
    # 中文说明
    # 已声明的生成器写入的所有文件。
    """Everything a declared producer writes."""
    root = tmp_path_factory.mktemp("generated")
    generated = {
        path.relative_to(root).as_posix() for path in generator.generate_all(root, quiet=True)
    }
    return _owned_by_a_dataset(on_disk) | generated


def test_every_fixture_file_has_a_producer(on_disk: set[str], produced: set[str]) -> None:
    # 中文说明
    # 执行检查。新增夹具文件若没有构建器，就会使这项测试失败。
    """The check itself. A new fixture file with no builder fails here."""
    orphans = sorted(on_disk - produced - UNPRODUCED)
    assert not orphans, (
        f"{len(orphans)} fixture files are written by no declared producer and are not "
        f"in UNPRODUCED: {orphans}. Declare each in tests/create_test_data.py as a "
        "Dataset, or write it from tests/generate_test_microstructure.py. Adding it to "
        "UNPRODUCED is not the remedy: that list only shrinks."
    )


def test_no_exempt_path_has_gained_a_producer(produced: set[str]) -> None:
    # 中文说明
    # 确保清单只减不增。为文件补充声明，只完成了将它移出积压清单的一半工作。
    """The ratchet. Declaring a file is only half of retiring it from the backlog."""
    retired = sorted(UNPRODUCED & produced)
    assert not retired, (
        f"{retired} now have a producer and must be removed from UNPRODUCED. Left in "
        "place the list stops measuring the backlog and starts hiding a regression."
    )


def test_no_exempt_path_has_left_the_fixture(on_disk: set[str]) -> None:
    # 中文说明
    # 已删除的文件也要移出清单，以免将来同一路径下的文件因此获得豁免。
    """A deleted file leaves the list too, so it never grants a future file cover."""
    gone = sorted(UNPRODUCED - on_disk)
    assert not gone, f"{gone} are in UNPRODUCED and not in the fixture; remove them from it."


def test_the_producers_are_what_cover_the_rest(on_disk: set[str], produced: set[str]) -> None:
    # 中文说明
    # 反向自检。
    #
    # 只要 UNPRODUCED 恰好列出了夹具中的所有文件，即使 `produced` 没有解析到任何文件，
    # 上面三项测试也会通过。即使 `Dataset.owns` 展开时没有匹配到任何文件，
    # 又没有报错，这三项测试照样能通过，而按路径前缀匹配就容易出现
    # 这种问题。这两种情形都会让检查形同虚设。因此，凡是 UNPRODUCED 未列出的
    # 夹具文件，都必须由生成器负责，一个也不能漏。
    """Negative selftest.

    The three tests above would pass on a `produced` that resolved to nothing, as
    long as UNPRODUCED happened to list the whole fixture - and would pass just as
    well if `Dataset.owns` expansion silently matched no files, which is the failure
    mode a path-prefix match invites. Both make the check decorative. So: the
    producers must account for the fixture that UNPRODUCED does not, exactly.
    """
    assert produced, "no declared producer resolved to any file on disk"
    uncovered = on_disk - UNPRODUCED
    assert uncovered <= produced
    assert len(uncovered) > len(UNPRODUCED), (
        f"{len(uncovered)} of {len(on_disk)} fixture files have a producer against "
        f"{len(UNPRODUCED)} that do not; the backlog is no longer the minority and "
        "this test is the wrong shape for it."
    )
