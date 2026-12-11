# 中文说明
# 参数扫描的候选集中不得包含发布者已退役的版本。
#
# `superseded_members` 能指出同一名称下哪些成员标识已被后续版本替代。此前没有代码使用
# 这一结果：`load_prediction_index` 通过将 `prediction_sets` 与
# `training_runs` 关联来构建 etfs 回测扫描的候选集，得到的只是目录数据，而目录不记录版本沿革。
# 2026-08-27 对 etfs 注册库的统计显示，该索引的 228 个验证预测集中有 11 个属于
# 已退役版本，其中十个来自 `latent_factors/cae`，一个来自 `latent_factors/pca`。其中一个
# 还占据了前十名候选名单的一个席位，导致一个仍有效的预测被退役版本挤出
# 名单。这是筛选环节的缺陷，并非仅仅影响报告：退役记录会参与回测和
# 排名，还会进入资产配置阶段。
#
# `split_retired_members` 将版本沿革与候选索引关联起来。它有意在数据帧层面操作，
# 而没有另设索引加载器：笔记本仍能显示扫描使用的索引，被剔除的记录也以
# 可打印的数据帧返回，而不会只在查询内部计数后便失去踪迹。
"""A sweep candidate set must not contain a generation its publisher has retired.

`superseded_members` answers which identities a name has moved past. Nothing consumed that
answer: `load_prediction_index` builds the etfs backtest sweep from `prediction_sets` joined
to `training_runs`, which is the catalog, and the catalog does not carry lineage. Measured on
the etfs registry 2026-08-27, 11 of the 228 validation prediction sets in that index belong to
retired generations - ten `latent_factors/cae` and one `latent_factors/pca` - and one of them
held a top-ten shortlist slot, so a retired generation displaced a live prediction from
selection. That is a selection defect, not a reporting one: the retired row is backtested,
ranked, and carried into allocation.

`split_retired_members` is the join between the two. It is deliberately frame-level rather
than a second index loader: the notebook still shows which index it swept, and what was
dropped is a frame it can print rather than a count that vanished inside a query.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from case_studies.research import (
    OfficialPopulation,
    split_retired_members,
    split_unpublished_members,
)
from case_studies.research.workspace import Study
from tests.test_research_workspace import _seed_release

GEN_A = ("aaaa11112222", "bbbb11112222")
GEN_B = ("bbbb11112222", "cccc33334444")


@pytest.fixture
def study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


def _publish(study: Study, members, *, supersedes: str | None = None) -> OfficialPopulation:
    return OfficialPopulation.create(
        study,
        name="etfs-linear-validation-v1",
        member_kind="prediction",
        members=list(members),
        supersedes=supersedes,
    )


def _index(*hashes: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "prediction_hash": list(hashes),
            "family": ["linear"] * len(hashes),
            "ic_mean": [0.05] * len(hashes),
        }
    )


def test_a_retired_generation_leaves_the_candidate_set(study: Study) -> None:
    first = _publish(study, GEN_A)
    _publish(study, GEN_B, supersedes=first.hash)

    split = split_retired_members(study, _index(*GEN_A, "cccc33334444"))

    assert split.retired["prediction_hash"].to_list() == ["aaaa11112222"]
    assert sorted(split.live["prediction_hash"].to_list()) == ["bbbb11112222", "cccc33334444"]


def test_a_member_the_refit_did_not_move_stays(study: Study) -> None:
    # 中文说明
    # 同一名称下按成员逐个判定是否退役，因此重新拟合时未被替换的配置仍然有效。
    """Retirement is member-wise within a name, so a config that did not move is still live."""
    first = _publish(study, GEN_A)
    _publish(study, GEN_B, supersedes=first.hash)

    split = split_retired_members(study, _index("bbbb11112222"))

    assert split.live.height == 1
    assert split.retired.is_empty()


def test_nothing_published_drops_nothing(study: Study) -> None:
    # 中文说明
    # 无需剔除任何记录的情形。刚克隆的仓库没有版本沿革，此时若过滤器清空扫描候选集，
    # 结果比不过滤更糟：运行会因“没有预测”而终止，却没有任何信息说明原因。
    """The no-op case. A clean clone has no lineage, and a filter that empties the sweep
    there is worse than no filter: the run dies with "no predictions" and nothing says why."""
    split = split_retired_members(study, _index(*GEN_A, "cccc33334444"))

    assert split.retired.is_empty()
    assert split.live.height == 3


def test_one_generation_with_no_supersedes_edge_drops_nothing(study: Study) -> None:
    # 中文说明
    # 仅凭一个成员集合已经发布，不能断定有任何成员已经退役。
    """A published population is not by itself evidence that anything was retired."""
    _publish(study, GEN_A)

    split = split_retired_members(study, _index(*GEN_A))

    assert split.retired.is_empty()
    assert split.live.height == 2


def test_the_split_is_a_partition(study: Study) -> None:
    # 中文说明
    # 每个输入行都恰好归入一侧，两侧都保留索引的全部列。
    #
    # 如果只断言行数，即使实现把某一行从两侧都漏掉，也可能通过测试。
    # 反连接条件写错时就会出现这种情况。
    """Every input row lands in exactly one side, and the index columns survive both.

    Asserting the counts alone would pass an implementation that dropped a row from both
    sides, which is the shape a mis-specified anti-join takes.
    """
    first = _publish(study, GEN_A)
    _publish(study, GEN_B, supersedes=first.hash)
    index = _index(*GEN_A, "cccc33334444")

    split = split_retired_members(study, index)

    assert split.live.columns == index.columns
    assert split.retired.columns == index.columns
    rejoined = pl.concat([split.live, split.retired]).sort("prediction_hash")
    assert rejoined.equals(index.sort("prediction_hash"))


def test_an_empty_index_stays_empty_and_keeps_its_schema(study: Study) -> None:
    empty = _index().clear()

    split = split_retired_members(study, empty)

    assert split.live.is_empty()
    assert split.retired.is_empty()
    assert split.live.columns == empty.columns


def test_a_missing_identity_column_is_refused(study: Study) -> None:
    with pytest.raises(ValueError, match="prediction_hash"):
        split_retired_members(study, pl.DataFrame({"family": ["linear"]}))


# --- 检查成员归属能回答仅靠排除无法回答的问题 -----------------------------------------
#
# “未退役”和“已发布”的差集，是从未被任何成员集合列出的标识。实验性拟合结果从未被
# 退役，因此 `split_retired_members` 会接纳它。扫描可能让它凭排名占据
# 一个席位并进入下游流程，就像案例研究正式发布过它一样。对 etfs 注册库在
# 2026-08-30 的统计显示：682 个验证预测集中，134 个已被替代，498 个已发布，
# 余下 50 个按排除法判定为有效，却从未被任何成员集合列出。

UNLISTED = "dddd55556666"


def test_a_prediction_no_population_lists_is_not_a_candidate(study: Study) -> None:
    _publish(study, GEN_A)

    split = split_unpublished_members(study, _index(*GEN_A, UNLISTED))

    assert split.live["prediction_hash"].to_list() == list(GEN_A)
    assert split.retired["prediction_hash"].to_list() == [UNLISTED]


def test_the_exclusion_split_admits_the_row_membership_rejects(study: Study) -> None:
    # 中文说明
    # 两种判定得到的结果不同，这正是需要第二种判定的原因。
    #
    # 此处在同一索引上用断言与 `split_retired_members` 的结果作对照，而非仅用文字描述差别。这样，
    # 如果有一天按退役状态划分的逻辑被改为判断成员归属，两种判定悄然
    # 变得相同，这项测试就会持续失败。
    """The two answers differ, which is the whole reason for the second one.

    Asserted against `split_retired_members` on the same index rather than described, so this
    goes on failing if the exclusion split is ever changed to answer the membership question
    and the distinction quietly disappears.
    """
    _publish(study, GEN_A)
    index = _index(*GEN_A, UNLISTED)

    assert UNLISTED in split_retired_members(study, index).live["prediction_hash"].to_list()
    assert UNLISTED not in split_unpublished_members(study, index).live["prediction_hash"].to_list()


def test_a_retired_generation_is_excluded_by_membership_too(study: Study) -> None:
    first = _publish(study, GEN_A)
    _publish(study, GEN_B, supersedes=first.hash)

    live = split_unpublished_members(study, _index(*GEN_A, *GEN_B)).live["prediction_hash"]

    assert sorted(set(live.to_list())) == sorted(set(GEN_B))


def test_with_no_population_declared_every_candidate_survives(study: Study) -> None:
    # 中文说明
    # 无法判断成员归属时，改按退役状态排除，以免拒绝所有候选项。
    #
    # 测试夹具中的注册库，或在引入成员集合之前编写的研究，都没有声明任何成员集合。
    # 此时若把候选范围限制在空的成员集合内，就会拒绝所有候选项，报告结果也会让人误以为
    # 该案例研究什么都没有发布。
    """Membership cannot be asked, so the exclusion split stands in rather than refusing all.

    A fixture registry, or a study written before populations existed, declares none. Narrowing
    to an empty membership set there would refuse every candidate and report it as though the
    case study published nothing.
    """
    index = _index(*GEN_A, UNLISTED)

    assert split_unpublished_members(study, index).live.height == index.height
