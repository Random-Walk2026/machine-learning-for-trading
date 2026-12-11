# 中文说明
# 每个测试夹具文件的大小与 GitHub 单文件限制之间都必须留有规定的余量。
#
# `intermediates/nasdaq100_microstructure/features/financial.parquet` 曾达到 98.8 MB，
# 逼近 100 MiB 的硬性限制。问题直到另一个无关工作流程中的推送被拒绝时才暴露：
# 夹具仓库没有使用 Git LFS，因此只有当有人尝试发布重新生成的文件时，远端
# 才会执行这项限制。此前两个仓库都没有
# 检查文件大小。
#
# 直接原因已经修复：`tests/overrides.yaml` 为 nasdaq 的 01、02、04、05 和 07 设置了 `MAX_SYMBOLS: 5`，
# 却遗漏了 `03_financial_features`，而该笔记本默认不缩减数据规模。
# 补上这一行后，面板数据缩小到 50.5 MB。此前仍未解决的问题是缺少检查。
# 本测试补上了这项检查。
#
# 这里的大小上限是 GitHub 的限制减去一段余量，而非限制本身。如果检查在
# 100 MiB 时才触发，那么首次触发时，对应的提交就已经无法发布了。
"""No fixture file may come within the margin of GitHub's per-file limit.

`intermediates/nasdaq100_microstructure/features/financial.parquet` reached 98.8 MB
against a hard 100 MiB, and the way that surfaced was a rejected push in an unrelated
lane: the fixture repo uses no Git LFS, so the limit is enforced by the remote at the
moment someone tries to publish a regeneration. Nothing in
either repo measured it.

The immediate cause there is fixed - `tests/overrides.yaml` set `MAX_SYMBOLS: 5` for
nasdaq's 01, 02, 04, 05 and 07 and not for `03_financial_features`, whose notebook
default applies no reduction, and the missing line takes that panel to 50.5 MB. What was
not fixed is that nothing checks. This does.

The ceiling is GitHub's limit less a margin, not the limit itself. A check that fired at
100 MiB would fire for the first time on the commit that is already unpublishable.
"""

from __future__ import annotations

import pytest

# : 如果推送包含大小达到或超过此值的文件，GitHub 就会拒绝推送。此限制适用于所有仓库，
# : 无法按仓库单独设置。`ml4t/third-edition-test-data` 直接跟踪 parquet 文件，
# : 没有使用 Git LFS，因此其中每个 parquet 文件都受此限制。
GITHUB_FILE_LIMIT_BYTES = 100 * 1024 * 1024

# : 为一次重新生成可能带来的文件增长预留的空间。目前最接近上限的文件是
# : `intermediates/etfs/features/financial.parquet`，大小为 93,815,698 字节，即 89.5 MiB，占限制的 89.5%。
# : 因此，余量既要足够小，让这个文件能够通过检查，又要足够大，
# : 确保在推送前就能发现问题。对于这种宽度的面板数据，十个二进制兆字节大致相当于
# : 新增一个特征块的大小。
MARGIN_BYTES = 10 * 1024 * 1024

CEILING_BYTES = GITHUB_FILE_LIMIT_BYTES - MARGIN_BYTES


def test_no_fixture_file_is_within_the_margin_of_the_push_limit(intermediates_dir):
    # 中文说明
    # 测量的是已提交的测试夹具的实际大小，而非生成过程预计写出的大小。
    #
    # 生成过程会写入 `--output` 指定的位置，而推送时可能被拒绝的是
    # 仓库中的文件，因此本测试直接读取仓库。
    """Measured over the fixture as committed, not over what a generation would write.

    A generation writes into whatever `--output` names, and the file that gets rejected
    is the one in the repo, so the repo is what this reads.
    """
    if intermediates_dir is None:
        pytest.skip("no test-data intermediates on this checkout")
    oversized = sorted(
        (path.stat().st_size, path)
        for path in intermediates_dir.rglob("*")
        if path.is_file() and path.stat().st_size > CEILING_BYTES
    )
    assert not oversized, (
        "fixture file(s) within "
        f"{MARGIN_BYTES / 1024 / 1024:.0f} MiB of GitHub's {GITHUB_FILE_LIMIT_BYTES / 1024 / 1024:.0f} MiB "
        "per-file limit, so the next regeneration's push is rejected:\n  "
        + "\n  ".join(
            f"{path.relative_to(intermediates_dir)} {size / 1024 / 1024:.1f} MiB"
            for size, path in oversized
        )
        + "\nThree ways out, and they are not equivalent: put `intermediates/**/*.parquet` "
        "behind Git LFS (fixes the ceiling and stops history growth, and every consumer - "
        "CI checkout, both workstations - then needs LFS); narrow this case study's fixture "
        "window (cheapest, and `evaluation.n_splits` has to still resolve to the same fold "
        "count); or cut its symbol count (cheapest of all, and it starves every reader the "
        "fixture feeds)."
    )


def test_the_margin_leaves_room_for_the_file_that_is_closest_to_it(intermediates_dir):
    # 中文说明
    # 只有拿实际文件大小与上限比较，这个上限才能起到预警作用。
    #
    # 如果预留区间设得很宽，却没有任何文件接近它，测试就会一直通过，实际什么也没检验到。
    # 本文件正是为了改变这种状况而设。这里将这一条件写入测试，以便今后修改
    # `MARGIN_BYTES` 时，必须检验修改后的上限与实际文件大小之间的关系。
    """The ceiling is only a warning if something is measured against it.

    A margin set so wide that no file approaches it would pass forever and check nothing,
    which is the state this file exists to leave. Recorded so that a later change to
    `MARGIN_BYTES` has to face what it makes true.
    """
    if intermediates_dir is None:
        pytest.skip("no test-data intermediates on this checkout")
    largest = max(
        (path.stat().st_size for path in intermediates_dir.rglob("*") if path.is_file()),
        default=0,
    )
    assert largest > CEILING_BYTES / 2, (
        f"the largest fixture file is {largest / 1024 / 1024:.1f} MiB against a "
        f"{CEILING_BYTES / 1024 / 1024:.0f} MiB ceiling. Nothing is near it, so the ceiling "
        "is measuring nothing; either the fixture shrank a great deal or this file is "
        "reading the wrong tree."
    )
