# 中文说明
# 一个留出集窗口只用于一次评估，不属于这次评估的记录也有相应的处理方。
#
# 留出集预测笔记本会拒绝在同一窗口上登记第二次评估。原来的拒绝逻辑读取 `row["refitted"]`，因此只能识别*重新拟合*的结果。在验证折上拟合的模型即使发布了覆盖留出集窗口的预测集，也不算重新拟合。因此，拒绝逻辑看不到这类记录，随后的删除逻辑也同样看不到。没有任何环节负责清除这类记录。
#
# 这种情况确实发生过。`us_firm_characteristics` 曾有两个版本的留出集预测，其中一个版本由在验证折上拟合的模型针对该窗口发布。2026-08-30，注册表备份后，这条过时记录被手动删除。当时的说明预言，下一个进入该阶段的案例研究也会多出第二个版本，而且同样不会有任何提示。
#
# **这个预言没有成真。这里列出统计结果，免得再有人去查。**
# 2026-09-12，通过 `registered_holdout_generations` 统计了全部九个生产注册表：共有七个版本的留出集预测，全部为 `refit`，`not_out_of_sample` 的数量为零。历史上唯一出现过的后一类记录就是 `us_firm_characteristics` 的那一条。此后没有再积累这类记录，因为各案例研究接管了该阶段：每个案例都有自己的一对 `NN_holdout_predictions` / `NN_holdout_backtest` 笔记本，以重新拟合运行自身的标识登记结果。下文提到的预测生成函数 `20_strategy_synthesis/holdout.py::generate_holdout` 也已随 `00_holdout_predictions` 一同移除。
#
# 测试保持原样。它明确规定了三种判定结果。无论今天实际统计到多少条记录，这种判定都成立，因为某一类现在为空，并不意味着以后也会为空。过时的只有当时的预言。
#
# 三种结果各有处理规则，其中第二种正是原有逻辑的缺口：
#
# * 对另一配置重新拟合，构成第二次留出集评估。是否替换该结果是一项研究决策，因为删除记录无法改变已经看过结果的事实；
# * 如果一次运行声明的交叉验证划分不是留出集，就不得将其报告为留出集结果，也不能自动删除：已经停用的
#   `20_strategy_synthesis/holdout.py::generate_holdout` 曾在留出集折上重新拟合，却将预测登记在验证阶段的训练标识下。因此，这种记录对应两种情况：在验证折上拟合的模型发布了覆盖留出集窗口的预测，或者确实进行了重新拟合，却把结果登记在错误的标识下；
# * 如果一次运行没有记录交叉验证划分，就无法判定它属于上述哪种情况。仅凭这一点删除记录，会毁掉一个尚无证据表明有错的结果。
#
# 因此，三种情况中有两种应当拒绝继续，而不是删除记录。原有逻辑的缺口从来都不是没有删除这些记录，而是根本没有识别出它们。
"""A holdout window carries one evaluation, and a row that is not one has an owner.

The holdout prediction notebooks refuse to register a second evaluation on the window, and
the refusal read `row["refitted"]` - so it only ever saw *refits*. A prediction set
published over the holdout window by a model fitted on the validation folds is not a refit,
was therefore invisible to the refusal, and was equally invisible to the deletion that
follows it. Nothing owned removing one.

That is not a hypothetical shape. `us_firm_characteristics` carried two holdout
generations, one of them a validation-fitted model publishing over the window, and the
stale row was removed by hand on 2026-08-30 after a registry backup. The note written at
the time predicted that the next case study to reach the stage would accumulate the same
second generation and the same silence.

**That prediction did not come true, and the count is here so nobody goes looking.**
Measured 2026-09-12 across all nine production registries through
`registered_holdout_generations`: seven holdout generations, every one `refit`, and zero
`not_out_of_sample`. The `us_firm_characteristics` row is the only one that ever existed.
Nothing accumulated behind it because the case studies took the stage over - each owns an
`NN_holdout_predictions` / `NN_holdout_backtest` pair that registers a refit under its own
identity - and `20_strategy_synthesis/holdout.py::generate_holdout`, the producer named
below, was removed with `00_holdout_predictions`.

The test stays as it is. It pins the three-way answer, which is right whatever today's
count happens to be; a bucket that is empty is not a bucket that cannot fill. Only the
prediction was stale.

The three answers are governed by different rules and the middle one is the gap:

* a refit of another configuration is a second holdout evaluation, and replacing it is a
  research decision - deleting the rows does not undo having observed them;
* a run whose CV declares something other than the holdout may not be reported as a holdout
  result, and cannot be deleted unattended either: the retired
  `20_strategy_synthesis/holdout.py::generate_holdout` refit on a holdout fold and then
  registered the predictions under the VALIDATION training identity, so this record covers
  both a validation-fitted model published over the window and a real refit filed under the
  wrong identity;
* a run that records no CV split establishes neither, and deleting on that would destroy a
  result nothing has shown to be wrong.

Two of the three are therefore refusals rather than deletions. The gap was never that
nothing deleted these rows - it was that nothing SAW them.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from case_studies.utils.strategy_analysis import (
    holdout_generations_to_retire,
    holdout_refit_status,
    registered_holdout_generations,
    training_run_fitted_for_the_holdout,
)

CASE_STUDY = "fixture_case_study"


def _spec(cv_split: str | None) -> str | None:
    if cv_split is None:
        return None
    return json.dumps({"computation": {"cv": {"split": cv_split}}})


def _registry(path: Path, generations: list[tuple[str, str, int, str, str | None]]) -> None:
    # 中文说明
    # 每个版本都表示为 ``(prediction_hash, training_hash, checkpoint, config, cv_split)``。
    """Each generation is ``(prediction_hash, training_hash, checkpoint, config, cv_split)``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, family TEXT, config_name TEXT, label TEXT,
                spec_json TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT,
                checkpoint_kind TEXT, checkpoint_value INTEGER
            );
            """
        )
        for prediction_hash, training_hash, checkpoint, config_name, cv_split in generations:
            db.execute(
                "INSERT OR IGNORE INTO training_runs VALUES (?, 'gbm', ?, 'fwd_ret_5d', ?)",
                (training_hash, config_name, _spec(cv_split)),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, 'holdout', 'iteration', ?)",
                (prediction_hash, training_hash, checkpoint),
            )


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    return tmp_path / CASE_STUDY


THIS_GENERATION = ("train_current", ("iteration", 500))


def test_a_validation_fitted_row_is_found_rather_than_filtered_out(case_dir: Path) -> None:
    # 中文说明
    # 缺口就在这里。
    #
    # `pred_stale` 声明采用验证阶段的交叉验证划分，却发布了覆盖留出集窗口的预测。被替换的 `refitted` 过滤条件完全跳过了这条记录，既没有触发拒绝，也没有进入拒绝之后的任何处理环节。它与真正的评估结果并存，可供读取和引用。下游解析器先找到哪条记录，就会公布哪条记录的数值。
    #
    # 修复的关键在于识别出这条记录。识别之后应当拒绝继续，因为 `generate_holdout` 对真正的重新拟合也会写入同样的记录。
    """The gap itself.

    `pred_stale` declares a validation CV and publishes over the holdout window. The
    `refitted` filter this replaces skipped it entirely - it raised no refusal and reached
    nothing after one. It sat beside the real evaluation, readable and quotable, and
    whichever row a downstream resolver reached first became the published number.

    Being seen is the fix. What is then done with it is a refusal, because the same record
    is what `generate_holdout` writes for a genuine refit.
    """
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("pred_stale", "train_stale", 200, "sae", "validation"),
            ("pred_current", "train_current", 500, "leaves_31_huber", "holdout"),
        ],
    )

    retire = holdout_generations_to_retire(case_dir, this_generation=THIS_GENERATION)

    assert [row["prediction_hash"] for row in retire.not_out_of_sample] == ["pred_stale"]
    assert retire.superseded == ()
    assert retire.unattributable == ()


def test_a_refit_of_another_configuration_is_superseded_rather_than_deletable(
    case_dir: Path,
) -> None:
    # 中文说明
    # 这确实是第二次评估，如何处理属于研究决策，而非常规维护。
    """A real second evaluation, which is a research decision and not maintenance."""
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("pred_other", "train_other", 300, "default_mae", "holdout"),
            ("pred_current", "train_current", 500, "leaves_31_huber", "holdout"),
        ],
    )

    retire = holdout_generations_to_retire(case_dir, this_generation=THIS_GENERATION)

    assert [row["prediction_hash"] for row in retire.superseded] == ["pred_other"]
    assert retire.not_out_of_sample == ()


def test_a_run_with_no_recorded_cv_split_is_neither_and_is_reported_as_such(
    case_dir: Path,
) -> None:
    # 中文说明
    # 缺乏证据的记录不归入两个可以采取行动的类别中的任何一个。
    #
    # 正是这种情况使三种判定结果成为必要，而不仅仅是为了分类整齐。按二值逻辑解读时，缺少运行规格会得到“未重新拟合”的结论，与在验证折上拟合的运行得到的结论相同。因此，调用方若据此删除结果，就无法证明自己删掉的不是一次留出集评估。
    """Absence of evidence, kept out of both actionable buckets.

    This is the case that makes the three-way answer necessary rather than tidy. Under the
    two-valued reading a missing specification answers "not refitted", which is the same
    answer a validation-fitted run gives - so a caller that deletes on it deletes a result
    it cannot show is not a holdout evaluation.
    """
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("pred_unknown", "train_unknown", 100, "sae", None),
            ("pred_current", "train_current", 500, "leaves_31_huber", "holdout"),
        ],
    )

    retire = holdout_generations_to_retire(case_dir, this_generation=THIS_GENERATION)

    assert [row["prediction_hash"] for row in retire.unattributable] == ["pred_unknown"]
    assert retire.not_out_of_sample == ()
    assert retire.superseded == ()


def test_the_generation_being_registered_is_in_no_bucket(case_dir: Path) -> None:
    # 中文说明
    # 幂等重放会找到当前版本自身，不能将其退役。
    #
    # 检查点是标识的一部分，因此，同一次训练运行在另一个检查点上对应同一窗口上的另一种配置，并非当前配置再次出现。
    """An idempotent replay finds itself and must not retire itself.

    The checkpoint is part of the identity, so the same training run at another checkpoint
    is a different configuration on the same window rather than this one again.
    """
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("pred_current", "train_current", 500, "leaves_31_huber", "holdout"),
            ("pred_other_checkpoint", "train_current", 200, "leaves_31_huber", "holdout"),
        ],
    )

    retire = holdout_generations_to_retire(case_dir, this_generation=THIS_GENERATION)

    assert [row["prediction_hash"] for row in retire.superseded] == ["pred_other_checkpoint"]
    assert retire.not_out_of_sample == ()
    assert retire.unattributable == ()


@pytest.mark.parametrize(
    ("cv_split", "expected"),
    [("holdout", "refit"), ("validation", "not_out_of_sample"), (None, "unattributable")],
)
def test_the_status_is_read_from_the_specification(cv_split: str | None, expected: str) -> None:
    # 中文说明
    # 二值谓词对运行规格的解读也保持不变。
    #
    # 血缘解析器使用 `training_run_fitted_for_the_holdout`，对它来说，“尚无证据表明经过重新拟合”是恰当的默认判断。用三值判定结果来定义这个谓词，可以防止两者对重新拟合的定义逐渐产生分歧。
    """And the two-valued predicate stays the same reading of it.

    `training_run_fitted_for_the_holdout` is what the lineage resolver applies, where "not
    shown to be a refit" is the right default. Expressing it in terms of the three-valued
    answer is what stops the two drifting into different notions of a refit.
    """
    spec = _spec(cv_split)
    assert holdout_refit_status(spec) == expected
    assert training_run_fitted_for_the_holdout(spec) is (expected == "refit")


def test_an_empty_registry_answers_with_nothing(case_dir: Path) -> None:
    # 中文说明
    # 案例研究尚未运行留出集阶段是正常状态，并非缺陷。
    """A case study whose holdout stage has not run yet is a normal state, not a defect."""
    _registry(case_dir / "run_log" / "registry.db", [])

    assert registered_holdout_generations(case_dir) == []
    retire = holdout_generations_to_retire(case_dir, this_generation=THIS_GENERATION)
    assert (retire.superseded, retire.not_out_of_sample, retire.unattributable) == ((), (), ())


def test_the_two_valued_predicate_cannot_separate_the_two_ways_of_not_being_a_refit() -> None:
    # 中文说明
    # 从原有谓词可以看出，为什么判定结果必须有三种取值。
    #
    # 笔记本原本只能用 `training_run_fitted_for_the_holdout` 作判断。对在验证折上拟合的运行，它返回 False；对什么都没有记录的运行，它也返回 False。前一种记录一经发现就应删除，后一种则绝不能删除。因此，仅用这个谓词编写的过滤条件无法分别表达这两项决定。结果，两项决定都没有落实，记录也就积累了下来。
    """Why the answer has to be three-valued, stated on the predicate that was there before.

    `training_run_fitted_for_the_holdout` is the whole vocabulary the notebooks had, and it
    answers False for a validation-fitted run and False for a run that records nothing. One
    of those should be deleted on sight and the other must never be, so a filter written on
    this predicate cannot express either decision - which is why it expressed neither and
    the rows accumulated.
    """
    assert training_run_fitted_for_the_holdout(_spec("validation")) is False
    assert training_run_fitted_for_the_holdout(None) is False
    assert holdout_refit_status(_spec("validation")) != holdout_refit_status(None)
