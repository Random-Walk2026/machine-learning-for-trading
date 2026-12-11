# 中文说明
# supersedes 声明指明要延续哪条谱系，并不指定要取代哪一代版本。
#
# ``SUPERSEDES_*`` 字面量写在已提交的源码中，却必须与注册表每次发布都会更新的值相等。因此，这种写法注定会过期，每次修复也只能修好一个具体实例。2026-09-11 对代码库的统计显示：共有 48 个已声明的字面量，其中 6 个指向 ``create`` 接受的值，19 个指向已经被取代的上一代版本，8 个指向不属于任何现存谱系的版本，还有 5 个根本无法确定归属。
#
# 值得关注的是那 19 个，因为没有任何检查报告它们。
# ``scripts/check_supersedes_literals.py`` 将它们标记为 ``live``，理由是 ``population_supersedes`` 会返回一个等于 ``current.supersedes`` 的哈希值。原样重跑时，这个判定成立，但在实际付出拟合成本的那次运行中并不成立。这里的前两个测试分别在两条谱系上调用真正的 ``create``，端到端地重现了这样的运行。此前一直没有处理这些声明，唯一的理由就是认为问题只是潜在的，并非必然导致失败。
#
# ``SUPERSEDES_LIVE`` 表达了声明的本意：作者声明本次运行将延续以此名称发布的谱系，前任版本通过查询确定，无须在声明中写死。文件的其余部分检验引入该哨兵值后仍然必须失败的情形，因为一项什么都无法拒绝的声明也就失去了声明的作用。
"""A supersedes declaration says which lineage it extends, not which generation it replaces.

A ``SUPERSEDES_*`` literal is committed source that has to equal a value the registry moves on
every publish, so it goes stale by construction and every repair is a repair of one instance.
Measured over the corpus on 2026-09-11: 48 declared literals, of which 6 named a value ``create``
accepts, 19 named the generation it had already replaced, 8 named a generation no lineage holds,
and 5 could not be placed at all.

The 19 are the interesting number, because nothing reported them.
``scripts/check_supersedes_literals.py`` called them ``live`` on the strength of
``population_supersedes`` offering a hash that equals ``current.supersedes`` - which is true of
an unchanged re-run and false of the run that pays for a fit. The first two tests here are that
run, end to end through the real ``create`` on both lineages, because the claim that the
declaration is a latent fault rather than a certain failure is the whole reason it was left
alone.

``SUPERSEDES_LIVE`` is what the declaration was for: the author states that this run extends the
lineage published under this name, and the predecessor is looked up rather than quoted. The rest
of this file is what must still fail once it exists, because a declaration that cannot refuse
anything is not a declaration.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from case_studies.research import CandidateSet, Study
from case_studies.research.comparison import candidate_set_supersedes
from case_studies.research.population import (
    SUPERSEDES_LIVE,
    OfficialPopulation,
    population_supersedes,
)
from tests.test_research_workspace import _seed_release

NAME = "the-set"
POPULATION = "cs:the-population"


@pytest.fixture
def study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


def _training_spec(alpha: float) -> dict:
    return {
        "identity_version": 2,
        "family": "linear",
        "label": "fwd_ret_21d",
        "label_artifact": "label-a",
        "feature_artifacts": {"financial": "features-a"},
        "feature_names": ["momentum", "volatility"],
        "cv": {"folds": [{"fold": 0, "val_start": "2024-01-05"}]},
        "model": {"class": "Ridge", "params": {"alpha": alpha}},
        "numerics": {"seed": 42, "precision": "float64"},
        "execution_tier": "canonical",
        "seed": 42,
    }


def _member(study: Study, alpha: float):
    frame = pl.DataFrame(
        {
            "symbol": ["A", "B"],
            "timestamp": ["2024-01-05", "2024-01-05"],
            "fold_id": [0, 0],
            "y_true": [0.01, -0.02],
            "y_score": [0.02, -0.01],
        }
    ).with_columns(pl.col("timestamp").str.to_date())
    training = study.results.register_training(_training_spec(alpha))
    return study.results.publish_predictions(
        training,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=frame,
        expected_keys=frame.select("symbol", "timestamp", "fold_id"),
    )


class TestTheFailureThatWasReportedAsLive:
    # 中文说明
    # 已记录两代版本，字面量指向第一代，本次运行会改变成员构成。
    """Two generations on record, a literal naming the first, and a run that moves members."""

    def test_a_population_literal_one_generation_behind_is_refused_at_the_freeze(
        self, study: Study
    ) -> None:
        first = OfficialPopulation.create(
            study, name=POPULATION, member_kind="prediction", members=["m1"]
        )
        second = OfficialPopulation.create(
            study,
            name=POPULATION,
            member_kind="prediction",
            members=["m1", "m2"],
            supersedes=population_supersedes(study, name=POPULATION, declared=first.hash),
        )
        assert second.supersedes == first.hash

        # 已提交的字面量仍指向第一代，解析器也仍会返回它。代码库中恰有 19 项声明处于这种状态。
        offered = population_supersedes(study, name=POPULATION, declared=first.hash)
        assert offered == first.hash

        with pytest.raises(ValueError, match=f"must explicitly supersedes {second.hash}"):
            OfficialPopulation.create(
                study,
                name=POPULATION,
                member_kind="prediction",
                members=["m1", "m2", "m3"],
                supersedes=offered,
            )

    def test_a_candidate_set_literal_one_generation_behind_is_refused_at_the_freeze(
        self, study: Study
    ) -> None:
        one, two, three = (_member(study, alpha) for alpha in (1.0, 2.0, 3.0))
        first = CandidateSet.create(study, NAME, [one])
        second = CandidateSet.create(
            study,
            NAME,
            [one, two],
            supersedes=candidate_set_supersedes(study, name=NAME, declared=first.hash),
        )
        assert second.supersedes == first.hash

        offered = candidate_set_supersedes(study, name=NAME, declared=first.hash)
        assert offered == first.hash

        with pytest.raises(ValueError, match=f"must explicitly supersedes {second.hash}"):
            CandidateSet.create(study, NAME, [one, two, three], supersedes=offered)


class TestWhatTheSentinelResolves:
    def test_it_publishes_over_the_tip_on_the_population_lineage(self, study: Study) -> None:
        first = OfficialPopulation.create(
            study, name=POPULATION, member_kind="prediction", members=["m1"]
        )
        second = OfficialPopulation.create(
            study,
            name=POPULATION,
            member_kind="prediction",
            members=["m1", "m2"],
            supersedes=first.hash,
        )

        third = OfficialPopulation.create(
            study,
            name=POPULATION,
            member_kind="prediction",
            members=["m1", "m2", "m3"],
            supersedes=population_supersedes(study, name=POPULATION, declared=SUPERSEDES_LIVE),
        )

        assert third.supersedes == second.hash

    def test_it_publishes_over_the_tip_on_the_candidate_set_lineage(self, study: Study) -> None:
        one, two, three = (_member(study, alpha) for alpha in (1.0, 2.0, 3.0))
        first = CandidateSet.create(study, NAME, [one])
        second = CandidateSet.create(study, NAME, [one, two], supersedes=first.hash)

        third = CandidateSet.create(
            study,
            NAME,
            [one, two, three],
            supersedes=candidate_set_supersedes(study, name=NAME, declared=SUPERSEDES_LIVE),
        )

        assert third.supersedes == second.hash

    def test_an_unchanged_re_run_still_resolves_to_the_published_generation(
        self, study: Study
    ) -> None:
        # 中文说明
        # 哨兵值不得让一次未作任何更改的重跑产生新一代版本。
        """The sentinel must not turn a no-op re-run into a new generation."""
        first = OfficialPopulation.create(
            study, name=POPULATION, member_kind="prediction", members=["m1"]
        )
        second = OfficialPopulation.create(
            study,
            name=POPULATION,
            member_kind="prediction",
            members=["m1", "m2"],
            supersedes=first.hash,
        )

        again = OfficialPopulation.create(
            study,
            name=POPULATION,
            member_kind="prediction",
            members=["m1", "m2"],
            supersedes=population_supersedes(study, name=POPULATION, declared=SUPERSEDES_LIVE),
        )

        assert again.hash == second.hash


class TestWhatMustStillFail:
    # 中文说明
    # 反向自测。一项什么都不拒绝的声明，已经失去了声明的作用。
    """The negative selftests. A declaration that refuses nothing has stopped being one."""

    def test_a_clean_clone_is_still_handed_nothing(self, study: Study) -> None:
        # 中文说明
        # `create` 会拒绝声称要取代已有版本的首代版本，因此读者运行时必须得到 None，而不能得到哈希值。这正是声明必须先解析、不能直接传递的原因。
        """`create` refuses a first generation that claims to replace one, so the reader's run
        must be handed None rather than a hash - which is the whole reason the declaration is
        resolved instead of passed straight through."""
        assert population_supersedes(study, name=POPULATION, declared=SUPERSEDES_LIVE) is None
        assert candidate_set_supersedes(study, name=NAME, declared=SUPERSEDES_LIVE) is None

    def test_a_first_generation_declaring_the_sentinel_is_still_refused(self, study: Study) -> None:
        # 中文说明
        # 名称尚未绑定时，解析器返回 None。绕过解析器直接传入哨兵值，则不会得到 None。
        """Resolution returns None on an unbound name; passing the sentinel past it does not."""
        with pytest.raises(ValueError, match="first population version cannot supersede"):
            OfficialPopulation.create(
                study,
                name=POPULATION,
                member_kind="prediction",
                members=["m1"],
                supersedes=SUPERSEDES_LIVE,
            )

    def test_a_hash_two_generations_back_is_still_withheld(self, study: Study) -> None:
        # 中文说明
        # 哨兵值专门用于处理落后一代的情况，但不能用来放行这里的情形：字面量落后这么多代，说明作者已不再跟踪这条谱系。如果仍然提供最新版本的哈希值，本次发布就会取代作者从未见过的版本。
        """The sentinel rescues the one-behind case on purpose. It must not rescue this one:
        a literal this far back names a lineage the author has stopped tracking, and offering
        the tip anyway would publish over a generation they have never seen."""
        first = OfficialPopulation.create(
            study, name=POPULATION, member_kind="prediction", members=["m1"]
        )
        second = OfficialPopulation.create(
            study,
            name=POPULATION,
            member_kind="prediction",
            members=["m1", "m2"],
            supersedes=first.hash,
        )
        OfficialPopulation.create(
            study,
            name=POPULATION,
            member_kind="prediction",
            members=["m1", "m2", "m3"],
            supersedes=second.hash,
        )

        assert population_supersedes(study, name=POPULATION, declared=first.hash) is None

    def test_a_hash_in_no_lineage_is_still_withheld(self, study: Study) -> None:
        OfficialPopulation.create(study, name=POPULATION, member_kind="prediction", members=["m1"])

        assert population_supersedes(study, name=POPULATION, declared="feedfacefeed") is None

    def test_a_lineage_this_run_does_not_name_is_still_refused(self, study: Study) -> None:
        # 中文说明
        # 哨兵值不得削弱这项保护机制。声明一个名称并不能表达对另一个名称的意图，因此当第二条谱系的成员发生变化时，发布仍会像以前一样遭拒。
        """The interlock the sentinel must not weaken. Declaring one name says nothing about
        another, so a second lineage whose membership moves is refused exactly as before."""
        one, two = (_member(study, alpha) for alpha in (1.0, 2.0))
        CandidateSet.create(study, "declared-set", [one])
        first_other = CandidateSet.create(study, "undeclared-set", [one])

        assert (
            candidate_set_supersedes(study, name="declared-set", declared=SUPERSEDES_LIVE)
            == CandidateSet.one(study, name="declared-set").hash
        )
        with pytest.raises(ValueError, match=f"must explicitly supersedes {first_other.hash}"):
            CandidateSet.create(study, "undeclared-set", [one, two])

    def test_a_narrowed_run_under_its_own_name_is_still_handed_nothing(self, study: Study) -> None:
        # 中文说明
        # 调用方自选的名称没有先前版本，因此哨兵值在这里同样解析为空。缩小运行范围时所依赖的隔离性并非来自哈希值本身。
        """A caller-chosen name has no prior generation, so the sentinel resolves to nothing
        there too - the isolation a narrowed run depends on is not a property of the hash."""
        OfficialPopulation.create(study, name=POPULATION, member_kind="prediction", members=["m1"])

        assert population_supersedes(study, name="cs:scratch", declared=SUPERSEDES_LIVE) is None
