# 中文说明
# 两个数据生成程序向测试夹具中的同样四个路径写入文件，最后运行的程序决定了文件内容。
#
# ``tests/generate_test_microstructure.py`` 会合成一个交易日的小规模市场微观结构数据。它原先写入的四个路径后来改用生产数据：2026-05-17，为了让 ``08_financial_features/02_microstructure_features`` 能够运行，ITCH 的 ``A``、``P`` 和 ``R`` 消息文件改用生产数据；2026-05-06，为了匹配现行期货数据模式，``futures/market/individual/ES/data.parquet`` 也改用生产数据。生成器却没有随之更新。此后，它分别用 20、3 和 3 行 ITCH 数据覆盖原有的 2,500、2,500 和 5 行，又用 345 根合成 ES K 线覆盖 19,361 根真实 K 线。夹具中留下的总是最后运行的那个程序的输出。
#
# 此前没有测试比较这两个生成程序，因此问题一直未被发现。下面的测试会比较两者：生成器声明哪些路径归生产数据源负责，``create_test_data.py`` 也声明相同的四个路径，两处声明必须将夹具文件划分清楚，不能让两个程序的职责重叠。
"""Two producers wrote the same four fixture paths, and the last one to run won.

``tests/generate_test_microstructure.py`` builds a small synthetic microstructure day.
Four of the paths it wrote were later re-sourced from production - the ITCH ``A``, ``P``
and ``R`` message files on 2026-05-17, to unblock
``08_financial_features/02_microstructure_features``, and
``futures/market/individual/ES/data.parquet`` on 2026-05-06, for the current futures
schema. Nobody told the generator. From then on it wrote 20, 3 and 3 ITCH rows over
2,500, 2,500 and 5, and 345 synthetic ES bars over 19,361 real ones, and the fixture
held whichever producer had run last.

Nothing caught it because no test compared the two producers. These do: the generator
declares what production owns, ``create_test_data.py`` declares the same four paths, and
the two declarations have to partition the fixture rather than overlap.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))

import generate_test_microstructure as generator  # noqa: E402

from tests.create_test_data import DATASETS  # noqa: E402


def _declared_owners(relative: str) -> list[str]:
    # 中文说明
    # create_test_data.py 中声明负责 ``relative`` 路径的各数据集名称。
    """Names of the datasets in create_test_data.py that claim ``relative``."""
    return [
        dataset.name
        for dataset in DATASETS
        if any(
            relative == owned.as_posix() or relative.startswith(f"{owned.as_posix()}/")
            for owned in dataset.owns
        )
    ]


@pytest.fixture(scope="module")
def generated(tmp_path_factory) -> set[str]:
    # 中文说明
    # 合成数据生成器写入的全部文件，路径相对于生成器的根目录。
    """Everything the synthetic generator writes, relative to its root."""
    root = tmp_path_factory.mktemp("generated")
    return {path.relative_to(root).as_posix() for path in generator.generate_all(root, quiet=True)}


def test_the_generator_writes_nothing_production_owns(generated: set[str]) -> None:
    # 中文说明
    # 缺陷就在这里：如果两个生成程序都向同一路径写入，就无法明确该路径归谁负责。
    """The defect itself: a path both producers write is a path with no owner."""
    contended = sorted(generated & generator.PRODUCTION_SOURCED)
    assert not contended, (
        f"{contended} are written by tests/generate_test_microstructure.py and also "
        "declared as production-sourced. Whichever producer runs last wins, which is "
        "how 19,361 real ES bars became 345 synthetic ones."
    )


@pytest.mark.parametrize("relative", sorted(generator.PRODUCTION_SOURCED))
def test_every_production_sourced_path_has_exactly_one_builder(relative: str) -> None:
    # 中文说明
    # 声明某个路径不归生成器负责，只完成了一半。
    #
    # 如果仅从生成器中排除该路径，其他地方又没有声明负责它，就会留下一个任何构建程序都无法重新生成的夹具文件。这是同一缺陷的另一面。
    """Declaring a path out of the generator is only half of it.

    Removing it there and declaring it nowhere else leaves a fixture file that no
    builder reproduces, which is the same defect pointed the other way.
    """
    owners = _declared_owners(relative)
    assert len(owners) == 1, (
        f"{relative} is claimed by {owners or 'no dataset'} in create_test_data.py; "
        "it needs exactly one."
    )


def test_no_generated_path_is_also_claimed_in_create_test_data(generated: set[str]) -> None:
    # 中文说明
    # 从另一个方向看，两个生成程序必须明确分管各个路径，仅仅在写入时没有发生冲突还不够。
    """The other direction: the two producers must partition, not merely not collide."""
    doubly_owned = {rel: owners for rel in sorted(generated) if (owners := _declared_owners(rel))}
    assert not doubly_owned, (
        f"tests/generate_test_microstructure.py writes {sorted(doubly_owned)}, which "
        f"create_test_data.py also claims: {doubly_owned}."
    )


def test_the_guard_is_what_stops_the_write(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 反向自检。
    #
    # 没有这项自检，即使生成器只是因为目录改名或某段代码被删除等无关原因而停止写入这些路径，前面三个测试也照样会通过，那条声明就形同虚设。清空声明后，生成器必须恢复对这些路径的写入。
    """Negative selftest.

    Without it the three tests above would pass just as well on a generator that had
    stopped writing those paths for some unrelated reason - a renamed directory, a
    deleted block - and the declaration would be decorative. Empty the declaration and
    the writes have to come back.
    """
    monkeypatch.setattr(generator, "PRODUCTION_SOURCED", frozenset())
    written = {
        path.relative_to(tmp_path).as_posix()
        for path in generator.generate_all(tmp_path, quiet=True)
    }

    missing = sorted(
        path
        for path in (
            "equities/market/microstructure/nasdaq_itch/messages/A/part-000000.parquet",
            "equities/market/microstructure/nasdaq_itch/messages/P/part-000000.parquet",
            "equities/market/microstructure/nasdaq_itch/messages/R/part-000000.parquet",
            "futures/market/individual/ES/data.parquet",
        )
        if path not in written
    )
    assert not missing, (
        f"With the declaration emptied the generator still does not write {missing}, so "
        "the declaration is not what is holding those paths back and these tests prove "
        "nothing about it."
    )
