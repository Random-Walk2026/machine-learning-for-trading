# 中文说明
# 留出期筛选所用的候选集合只构建一次，并覆盖所有声明的标签。
"""The field a holdout selection is made over is built once and spans every declared label."""

from __future__ import annotations

import json
import shutil
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
import pytest

from case_studies.research.selection_field import (
    COVERAGE_STAGE,
    FIELD_STAGES,
    PLAN_STAGE_KEYS,
    UPSTREAM_STAGES,
    _recorded_set_count,
    label_of,
    open_selection_field,
    predictions_identity,
    resolve_field_members,
    sweep_attempt_name,
    sweep_attestation_name,
    sweep_generation,
)

# : `resolve_best_backtest_runs` 实际返回的内容。测试夹具中的解析器必须严格符合该结构；如果返回 `family` 和 `config_name`，测试使用的便是生产查询不可能生成的数据框。此时用它统计出的数量在这里能通过检查，到了真实登记库却全是零。
RESOLVER_COLUMNS = ("backtest_hash", "prediction_hash", "spec_json", "sharpe")


@dataclass
class _Study:
    root: Path
    case_study: str = "fixture"
    # : 每次构建候选集合，都要打开成员检查其是否完整，所以不能把缺少该成员入口的研究对象传入待测代码。需要专门测试某个成员完整性的用例会替换它。
    results: _Results = field(default_factory=lambda: _Results())


def _prediction_hash(label: str, config: str) -> str:
    return f"p-{label}-{config}"


@dataclass
class _StubResult:
    # 中文说明
    # 为 ``label_of`` 提供的最小 ``Result``：一个哈希值，以及解析它时使用的根目录。
    """Enough of a ``Result`` for ``label_of``: a hash and the root it was resolved from."""

    hash: str
    root: Path


def _study_at(
    tmp_path: Path,
    *,
    primary: str,
    variants: list[str],
    configs: tuple[str, ...] = ("c1",),
) -> _Study:
    # 中文说明
    # 构造一项研究，其登记库能查出每个预测是用哪个配置拟合的。
    #
    # 在生产环境中，配置存放在 ``training_runs`` 上，因此夹具将其放在相同位置，避免附到解析器返回的数据框上。这样，用来计算配置数的表连接才与笔记本实际运行的一致。
    """A study whose registry knows which configuration every prediction was fitted under.

    The configuration lives on ``training_runs`` in production, so the fixture puts it there
    rather than on the resolver's frame. That is what makes the config count under test the
    same join the notebooks run.
    """
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "setup.yaml").write_text(
        "labels:\n"
        f"  primary: {primary}\n"
        "  variants:\n" + "".join(f"    - {name}\n" for name in variants)
    )
    registry_dir = tmp_path / "run_log"
    registry_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(registry_dir / "registry.db")
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS training_runs (
            training_hash TEXT PRIMARY KEY, label TEXT, family TEXT, config_name TEXT
        );
        CREATE TABLE IF NOT EXISTS prediction_sets (
            prediction_hash TEXT PRIMARY KEY, training_hash TEXT
        );
        CREATE TABLE IF NOT EXISTS backtest_runs (
            backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT
        );
        """
    )
    for label in [primary, *variants]:
        for config in configs:
            training = f"t-{label}-{config}"
            db.execute(
                "INSERT OR REPLACE INTO training_runs VALUES (?, ?, ?, ?)",
                (training, label, "gbm", config),
            )
            db.execute(
                "INSERT OR REPLACE INTO prediction_sets VALUES (?, ?)",
                (_prediction_hash(label, config), training),
            )
    db.commit()
    db.close()
    return _Study(root=tmp_path)


def _rows(
    label: str,
    stage: str,
    *,
    sharpe: float = 1.0,
    configs: tuple[str, ...] = ("c1",),
) -> pl.DataFrame:
    frame = pl.DataFrame(
        {
            "backtest_hash": [f"{label}-{stage}-{config}" for config in configs],
            "prediction_hash": [_prediction_hash(label, config) for config in configs],
            "spec_json": ["{}"] * len(configs),
            "sharpe": [sharpe] * len(configs),
        }
    )
    assert frame.columns == list(RESOLVER_COLUMNS)
    return frame


def test_field_spans_every_declared_label_and_stage(tmp_path: Path) -> None:
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=["fwd_ret_10d", "fwd_dir_5d"])

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        assert split == "validation"
        return _rows(label, stage)

    field = resolve_field_members(
        study,
        case_study="fixture",
        prediction_hashes=None,
        resolve_best_backtest_runs=resolver,
    )
    assert field.height == 3 * len(FIELD_STAGES)
    assert set(field["backtest_hash"]) == {
        f"{label}-{stage}-c1"
        for label in ("fwd_ret_5d", "fwd_ret_10d", "fwd_dir_5d")
        for stage in FIELD_STAGES
    }


def test_a_dominated_label_may_stop_after_the_baselines(tmp_path: Path) -> None:
    # 中文说明
    # 基准比较之后淘汰某个标签，正是运行基准回测的目的，不代表运行未完成。
    #
    # 每个声明的标签都要接受等权回测，才能相互比较。后续阶段继续研究比较中占优的标签。因此，如果基准结果显示某个标签居于劣势，就会有意将它排除在后续的资金分配和风险叠加阶段之外。如果要求每个阶段都包含每个标签，就会为了填满矩阵而执行额外的回测，也会让已经完成的候选集合无法冻结。
    #
    # 结果行中没有记录淘汰标签是主动决策，因此尚未启动扫描时也会出现相同的记录状态。无论是本函数还是其他读取登记库的方法，都无法仅凭这些记录区分两者。每次扫描在运行前记录的计划才能区分这两种情形，负责冻结候选集合的笔记本会检查该计划。
    """Dropping a label after the baselines is the point of running them, not an incomplete run.

    Every declared label is backtested equal-weight, which is what makes them comparable. The
    stages after that develop whichever labels the comparison favours, so a label the baselines
    show to be dominated is deliberately not carried into allocation or risk overlay. A rule
    demanding every label in every stage would order backtests whose only purpose is filling a
    matrix, and would refuse to freeze a field that is finished.

    Nothing in the rows records that the drop was a decision, so this is also the shape of a
    sweep that has not started. Neither this function nor any other reading of the registry can
    separate them; what does is the plan each sweep records before it runs, checked by the
    notebook that freezes the field.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=["fwd_ret_21d"])

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        if label == "fwd_ret_5d" and stage != COVERAGE_STAGE:
            return _rows(label, stage).clear()
        return _rows(label, stage)

    field = resolve_field_members(
        study,
        case_study="fixture",
        prediction_hashes=None,
        resolve_best_backtest_runs=resolver,
    )
    assert set(field["backtest_hash"]) == {
        f"fwd_ret_5d-{COVERAGE_STAGE}-c1",
        *(f"fwd_ret_21d-{stage}-c1" for stage in FIELD_STAGES),
    }


def test_a_label_with_no_baseline_refuses_to_freeze(tmp_path: Path) -> None:
    # 中文说明
    # 顺序运行时的失败情形：在这一阶段，缺少结果确实意味着尚未完成。
    #
    # 否则，当第二个标签的基准扫描才进行到一半时，就可能冻结一个排除了该标签的候选集合，事后再也无法纠正。以该名称保存的集合不可变，后续每次运行都会得到同样的成员资格，并解析到它。
    """The sequential-run failure, at the one stage where absence means unfinished.

    A run mid-way through the second label's baseline sweep would otherwise freeze a field that
    excludes it, and nothing can correct that afterwards: the set is immutable under its name,
    and every later run produces the same membership and resolves to it.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=["fwd_ret_10d"])

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        if label == "fwd_ret_10d":
            return _rows(label, stage).clear()
        return _rows(label, stage)

    with pytest.raises(RuntimeError, match=r"fwd_ret_10d"):
        resolve_field_members(
            study,
            case_study="fixture",
            prediction_hashes=None,
            resolve_best_backtest_runs=resolver,
        )


def test_label_comes_from_the_winner_not_the_primary(tmp_path: Path) -> None:
    # 中文说明
    # 筛选之后各阶段所用的标签等条件，取决于最终胜出的结果。
    """What the stages after the selection run under is a property of what won."""
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=["fwd_ret_risk_adj_5d"])
    db = sqlite3.connect(study.root / "run_log" / "registry.db")
    db.execute(
        "INSERT INTO backtest_runs VALUES (?, ?)",
        ("b1", _prediction_hash("fwd_ret_risk_adj_5d", "c1")),
    )
    db.commit()
    db.close()

    assert label_of(study, _StubResult("b1", study.root)) == "fwd_ret_risk_adj_5d"

    with pytest.raises(RuntimeError, match="no label in this registry"):
        label_of(study, _StubResult("absent", study.root))


def test_the_label_is_read_from_the_root_the_result_came_from(tmp_path: Path) -> None:
    # 中文说明
    # 从预览根目录解析出来的结果，也必须从预览根目录读取其标签。
    #
    # ``label_of`` 过去总读取 ``study.root``。所以在预览研究中，它会向正式登记库查询只有预览登记库才有的哈希，并对 ``open_selection_field`` 刚排在第一名的回测报出“has no label in this registry”（该登记库中没有标签）。结果本身就带有其解析来源的根目录，查询应由它决定。
    """A result resolved out of the preview root has its label read out of the preview root.

    ``label_of`` read ``study.root`` unconditionally, so under a preview study it asked the
    canonical registry about a hash only the preview registry holds and raised "has no label
    in this registry" about the backtest ``open_selection_field`` had just ranked first. The
    result already carries the root it was resolved from; that is what decides.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=["fwd_ret_risk_adj_5d"])

    preview_root = tmp_path / ".preview" / "fixture"
    (preview_root / "run_log").mkdir(parents=True)
    shutil.copy(study.root / "run_log" / "registry.db", preview_root / "run_log" / "registry.db")
    db = sqlite3.connect(preview_root / "run_log" / "registry.db")
    db.execute(
        "INSERT INTO backtest_runs VALUES (?, ?)",
        ("preview-b1", _prediction_hash("fwd_ret_risk_adj_5d", "c1")),
    )
    db.commit()
    db.close()

    assert label_of(study, _StubResult("preview-b1", preview_root)) == "fwd_ret_risk_adj_5d"

    # 正式登记库从未收录这项结果，而过去查的恰好就是这个库。
    with pytest.raises(RuntimeError, match="no label in this registry"):
        label_of(study, _StubResult("preview-b1", study.root))


def test_an_unrankable_row_does_not_satisfy_coverage(tmp_path: Path) -> None:
    # 中文说明
    # 夏普比率为空就无法排名，因此这种回测不应进入候选集合供筛选。
    #
    # 若把它算入覆盖范围，冻结后的集合会被 ``best_validation_sharpe`` 整体拒绝，因为其中有无法排名的成员。到报错时集合已不可变。
    """A null Sharpe cannot be ranked, so it is not a backtest the field can select from.

    Counting it towards coverage freezes a set that ``best_validation_sharpe`` then rejects
    whole, for holding a member it cannot rank - the failure lands after the set is immutable.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=["fwd_ret_21d"])

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        rows = _rows(label, stage)
        if label == "fwd_ret_21d":
            return rows.with_columns(sharpe=pl.lit(None, dtype=pl.Float64))
        return rows

    with pytest.raises(RuntimeError, match="fwd_ret_21d"):
        resolve_field_members(
            study,
            case_study="fixture",
            prediction_hashes=None,
            resolve_best_backtest_runs=resolver,
        )


def _recorded_upstream(study: _Study, name: str) -> tuple[str, ...]:
    # 中文说明
    # `_upstream_hashes` 回读此计划时将找到的计划标识。
    #
    # 测试夹具直接向表中写入记录，因此必须使用与读取方推导结果一致的代际标识来命名本次尝试。对于下游阶段，该标识还涵盖当前计划所源自的上游计划。在这里根据名称推导标识，无需在每个调用点传入，就能使夹具忠实反映实际流程。例如，测试先登记基准计划，再登记资金分配计划，就会自动得到真实运行会记录的依赖关系。
    """The plan identities `_upstream_hashes` will find when it reads this plan back.

    A fixture writes its rows straight to the table, so it has to name the attempt after the
    same generation the reader derives - which, for a downstream stage, includes the plans it
    was derived from. Deriving it from the name here rather than passing it at each call site
    keeps the fixture honest: a test that records an allocation plan after a baseline one gets
    the lineage a real run would have written, without saying so.
    """
    case_study, key, label, predictions = name.split("-", 3)
    stage = {value: stage for stage, value in PLAN_STAGE_KEYS.items()}[key]
    db = sqlite3.connect(study.root / "run_log" / "registry.db")
    hashes: list[str] = []
    try:
        for upstream in UPSTREAM_STAGES.get(stage, ()):
            upstream_name = f"{case_study}-{PLAN_STAGE_KEYS[upstream]}-{label}-{predictions}"
            rows = db.execute(
                "SELECT population_hash, supersedes_hash FROM official_populations WHERE name = ?",
                (upstream_name,),
            ).fetchall()
            superseded = {row[1] for row in rows if row[1]}
            current = [row[0] for row in rows if row[0] not in superseded]
            if len(current) == 1:
                hashes.append(current[0])
    except sqlite3.OperationalError:
        return ()
    finally:
        db.close()
    return tuple(hashes)


def _record_plan(
    study: _Study,
    *,
    name: str,
    members: list[str],
    supersedes: str | None = None,
    attested: bool = True,
    attempt: int = 1,
) -> str:
    # 中文说明
    # 将已记录的扫描计划直接写入 `OfficialPopulation.one` 读取的表。
    #
    # 无需经过 `create`，它要求研究可写、成员已登记。这里检验计划如何影响成员资格，只要表有了这条记录，写入方式不会改变结果。
    #
    # ``attested`` 控制是否同时写下扫描完成后应有的尝试记录和对应的成功证明，默认为真。``attested=False`` 仅写尝试记录，对应执行途中抛出异常或进程终止。``attempt`` 指定本次写入的是第几次尝试，以便测试在同一组网格上先成功再失败的情况。
    """A recorded sweep plan, written straight to the table `OfficialPopulation.one` reads.

    Not through `create`, which requires a writable study and registered members. What is under
    test is the effect of a plan on membership, and that is the same whichever way the row got
    there.

    ``attested`` writes what a finished sweep leaves: an attempt record and the attestation
    for it. It defaults to true; ``attested=False`` writes the attempt alone, which is what a
    run that raised or died part-way leaves, and ``attempt`` selects which attempt number this
    call is writing so a test can put a failure after a success on the same grid.
    """
    population_hash = f"pop-{name}-{len(members)}-{supersedes or 'first'}"
    db = sqlite3.connect(study.root / "run_log" / "registry.db")
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS official_populations (
            population_hash TEXT PRIMARY KEY, name TEXT NOT NULL, member_kind TEXT NOT NULL,
            snapshot_json TEXT NOT NULL, supersedes_hash TEXT, created_at TEXT NOT NULL
        )
        """
    )
    db.execute(
        "INSERT OR REPLACE INTO official_populations VALUES (?, ?, ?, ?, ?, ?)",
        (
            population_hash,
            name,
            "backtest",
            json.dumps({"members": members}),
            supersedes,
            "2026-09-01T00:00:00+00:00",
        ),
    )
    generation = sweep_generation(population_hash, _recorded_upstream(study, name))
    records = [sweep_attempt_name(name, generation, attempt)]
    if attested:
        records.append(sweep_attestation_name(name, generation, attempt))
    for record in records:
        db.execute(
            "INSERT OR REPLACE INTO official_populations VALUES (?, ?, ?, ?, ?, ?)",
            (
                f"pop-{record}",
                record,
                "backtest",
                json.dumps({"members": members}),
                None,
                "2026-09-01T00:00:01+00:00",
            ),
        )
    db.commit()
    db.close()
    return population_hash


def test_a_recorded_plan_decides_which_downstream_rows_are_eligible(tmp_path: Path) -> None:
    # 中文说明
    # 已撤回的资金分配算法所生成的结果行仍引用当前预测，因此其他条件都无法将这些行排除。
    #
    # 如果只检查计划的完整性，计划就形同虚设。扫描声明了一个参数网格，但来自该扫描已不再声明的网格的结果行，仍有资格在筛选中胜出。已发布的候选集合由哪些结果行组成，应由计划决定。
    """A withdrawn allocator's rows keep current predictions, so nothing else excludes them.

    Checking a plan only for completeness left it decorative: the sweep declares a grid, and a
    row from a grid the sweep no longer declares was still eligible to win the selection. The
    plan is what says which rows the published field is made of.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=[], configs=("c1", "c2"))
    study.results = _Results(root=study.root)
    _record_plan(
        study,
        name=f"fixture-baseline-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-signal-c1", "fwd_ret_5d-signal-c2"],
    )
    _record_plan(
        study,
        name=f"fixture-allocation-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-allocation-c1"],
    )
    _record_plan(
        study,
        name=f"fixture-risk-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-risk_overlay-c1", "fwd_ret_5d-risk_overlay-c2"],
    )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage, configs=("c1", "c2"))

    field = resolve_field_members(
        study,
        case_study="fixture",
        prediction_hashes=None,
        resolve_best_backtest_runs=resolver,
    )
    allocation = {name for name in field["backtest_hash"] if "-allocation-" in name}
    assert allocation == {"fwd_ret_5d-allocation-c1"}
    assert {name for name in field["backtest_hash"] if f"-{COVERAGE_STAGE}-" in name} == {
        "fwd_ret_5d-signal-c1",
        "fwd_ret_5d-signal-c2",
    }


def test_a_superseded_plan_does_not_admit_its_own_members(tmp_path: Path) -> None:
    # 中文说明
    # 成员资格只由生效的这一代决定，被它替换的网格不能再决定资格。
    """Only the generation in force decides membership; the grid it replaced does not."""
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=[], configs=("c1", "c2"))
    study.results = _Results(root=study.root)
    _record_plan(
        study,
        name=f"fixture-baseline-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-signal-c1", "fwd_ret_5d-signal-c2"],
    )
    _record_plan(
        study,
        name=f"fixture-allocation-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-allocation-c1", "fwd_ret_5d-allocation-c2"],
    )
    first = _record_plan(
        study,
        name=f"fixture-risk-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-risk_overlay-c1"],
    )
    _record_plan(
        study,
        name=f"fixture-risk-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-risk_overlay-c2"],
        supersedes=first,
    )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage, configs=("c1", "c2"))

    field = resolve_field_members(
        study,
        case_study="fixture",
        prediction_hashes=None,
        resolve_best_backtest_runs=resolver,
    )
    overlay = {name for name in field["backtest_hash"] if "-risk_overlay-" in name}
    assert overlay == {"fwd_ret_5d-risk_overlay-c2"}


@dataclass
class _Member:
    # 中文说明
    # 构建候选集合需要从结果获知三点：标识、种类和是否可用。
    """What the field construction needs of a result: an identity, a kind, and whether it is usable."""

    hash: str
    reason: str | None = None
    kind: str = "backtest"
    # : 解析结果时使用的根目录，即 `label_of` 读取登记库的地方。
    root: Path = Path("/nonexistent")

    def completeness(self) -> str | None:
        return self.reason

    @property
    def complete(self) -> bool:
        return self.reason is None


class _Results:
    def __init__(
        self, incomplete: dict[str, str] | None = None, *, root: Path | None = None
    ) -> None:
        self._incomplete = incomplete or {}
        # : 真实目录返回的结果知道自己的根目录，模拟结果也必须如此，否则 `label_of` 会访问该成员从未归属的登记库。
        self._root = root

    def open(self, backtest_hash: str) -> _Member:
        member = _Member(backtest_hash, self._incomplete.get(backtest_hash))
        if self._root is not None:
            member.root = self._root
        return member


def _register_backtests(study: _Study, rows: list[tuple[str, str]]) -> None:
    db = sqlite3.connect(study.root / "run_log" / "registry.db")
    db.executemany("INSERT OR REPLACE INTO backtest_runs VALUES (?, ?)", rows)
    db.commit()
    db.close()


def test_open_selection_field_ranks_live_where_no_set_is_recorded(tmp_path: Path) -> None:
    # 中文说明
    # 这是读者使用干净克隆时的执行路径，此前完全没有测试覆盖。
    #
    # 已有冻结集合时，`open_selection_field` 直接将其返回，否则实时重建同一候选集合。过去只测试过冻结分支，因此 `resolve_field_members` 返回值的一次改动使读者在新克隆中读取候选集合的所有笔记本全部失效，而所有测试和维护者本地运行都照常通过：它们都已有登记集合，在抵达这段代码之前就返回了。
    """The path a reader's clean clone takes, and the one that had no test at all.

    `open_selection_field` returns the frozen set where one exists and rebuilds the same field
    live where none does. Only the frozen branch was ever exercised, so a change to what
    `resolve_field_members` returns broke every notebook that reads the field on a clone while
    every test and every maintainer run stayed green - they all had a recorded set and returned
    before reaching this.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=["fwd_ret_10d"])
    study.results = _Results(root=study.root)
    _register_backtests(
        study,
        [
            (f"{label}-{stage}-c1", _prediction_hash(label, "c1"))
            for label in ("fwd_ret_5d", "fwd_ret_10d")
            for stage in FIELD_STAGES
        ],
    )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        # 胜出结果使用风险叠加阶段的一个标签变体，因此后续应从筛选结果中读取标签，不能直接取 `labels.primary`。
        sharpe = 2.0 if (label, stage) == ("fwd_ret_10d", "risk_overlay") else 1.0
        return _rows(label, stage, sharpe=sharpe)

    field = open_selection_field(
        study,
        case_study="fixture",
        name="fixture:holdout-candidates",
        prediction_hashes=None,
        resolve_best_backtest_runs=resolver,
    )

    assert field.frozen is False
    assert field.selected.hash == "fwd_ret_10d-risk_overlay-c1"
    assert field.label == "fwd_ret_10d"
    assert len(field.members) == 2 * len(FIELD_STAGES)


def test_open_selection_field_drops_members_it_cannot_open_complete(tmp_path: Path) -> None:
    # 中文说明
    # `CandidateSet.create` 会拒绝不完整的成员，实时构建时也必须如此。
    #
    # 否则，读者重建候选集合时会把冻结集合已排除的成员也拿来排名，可能选出已发布的筛选根本没评估过的结果。
    """`CandidateSet.create` refuses partial members, so the live field has to match.

    Otherwise a reader rebuilding the field would rank over members the frozen set excluded,
    and could select something the published selection never saw.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=[])
    study.results = _Results({"fwd_ret_5d-risk_overlay-c1": "no metrics row"}, root=study.root)
    _register_backtests(
        study,
        [
            (f"fwd_ret_5d-{stage}-c1", _prediction_hash("fwd_ret_5d", "c1"))
            for stage in FIELD_STAGES
        ],
    )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage, sharpe=2.0 if stage == "risk_overlay" else 1.0)

    field = open_selection_field(
        study,
        case_study="fixture",
        name="fixture:holdout-candidates",
        prediction_hashes=None,
        resolve_best_backtest_runs=resolver,
    )
    assert "fwd_ret_5d-risk_overlay-c1" not in field.members
    assert field.selected.hash != "fwd_ret_5d-risk_overlay-c1"


def test_a_live_rebuild_refuses_when_the_predictions_moved_past_the_plans(tmp_path: Path) -> None:
    # 中文说明
    # 在读者的干净克隆中重建候选集合，而相应的扫描尚未赶上当前预测。
    #
    # 有冻结集合时，`open_selection_field` 会读取它，否则实时重建候选集合。此前只有冻结路径核验计划。添加或替换预测后，实时路径便接纳它能找到的全部下游结果行，其中包含基于上一代预测形成的旧网格，随后对冻结时本会拒绝的一组成员排名。读者可能得到与已发布版本不同的筛选结果，本模块要解决的正是这种差异。
    """The reader's clean clone, rebuilding a field whose sweeps have not caught up.

    `open_selection_field` reads the frozen set where one exists and rebuilds the field live
    where none does, and only the frozen path was gated on the plans. So after a prediction was
    added or replaced, the live path admitted every downstream row it could find - rows from the
    grid the previous predictions implied - and ranked over a membership the freeze would have
    refused. A reader would then see a different selection from the published one, which is the
    divergence this module exists to close.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=[], configs=("c1", "c2"))
    study.results = _Results(root=study.root)
    _register_backtests(
        study,
        [
            (f"fwd_ret_5d-{stage}-{config}", _prediction_hash("fwd_ret_5d", config))
            for stage in FIELD_STAGES
            for config in ("c1", "c2")
        ],
    )
    # 上一代预测对应的计划。只有重新运行相应的扫描才会取代原计划，因此它们仍是当前登记在案的计划。每个阶段都有计划，所以下面的拒绝由覆盖检查触发，原因并非缺少计划。
    for key, stage in (
        ("baseline", "signal"),
        ("allocation", "allocation"),
        ("risk", "risk_overlay"),
    ):
        _record_plan(
            study,
            name=f"fixture-{key}-fwd_ret_5d-{predictions_identity({'p-before-the-refit'})}",
            members=[f"fwd_ret_5d-{stage}-c1"],
        )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage, configs=("c1", "c2"))

    with pytest.raises(RuntimeError, match="p-after-the-refit"):
        open_selection_field(
            study,
            case_study="fixture",
            name="fixture:holdout-candidates",
            prediction_hashes={"p-after-the-refit"},
            resolve_best_backtest_runs=resolver,
        )


def test_a_live_rebuild_refuses_a_plan_whose_sweep_is_still_running(tmp_path: Path) -> None:
    # 中文说明
    # 先发布计划、再执行扫描，这一有意安排会产生此种中间状态。
    #
    # 另一种做法是在扫描之后登记计划，结果更差：扫描中断就什么都不记录，之前规模较小但已完成的计划会继续生效，冻结操作因而把中断当成已完成。先发布计划，中断后留下的就是一份有效但仍有成员未登记的计划。
    #
    # 冻结路径通过 `unfinished_sweep_plans` 拒绝这种状态，实时重建也必须作出同样判断。否则，在扫描进行中重建候选集合的读者就会仅对已跑完的那部分网格排名，得到一个冻结路径本来拒绝给出的结果。
    """The state publishing a plan before its sweep executes deliberately creates.

    Recording the plan afterwards was the alternative, and it is worse: an interrupted sweep
    then records nothing and leaves the previous, smaller, complete plan in force, so a freeze
    reads the interruption as a finished run. Published first, an interruption leaves a current
    plan whose members are not all registered.

    The freeze declines that state through `unfinished_sweep_plans`. A live rebuild has to
    reach the same answer, or a reader who rebuilds the field while the sweep is running ranks
    over the part of the grid that finished and gets a selection the freeze would have refused
    to make.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=[], configs=("c1", "c2"))
    study.results = _Results({"fwd_ret_5d-allocation-c2": "no metrics row"}, root=study.root)
    _record_plan(
        study,
        name=f"fixture-baseline-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-signal-c1", "fwd_ret_5d-signal-c2"],
    )
    # 已明确列出整个网格，但只有 `c1` 已经运行完毕。
    _record_plan(
        study,
        name=f"fixture-allocation-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-allocation-c1", "fwd_ret_5d-allocation-c2"],
    )
    _record_plan(
        study,
        name=f"fixture-risk-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-risk_overlay-c1", "fwd_ret_5d-risk_overlay-c2"],
    )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage, configs=("c1", "c2"))

    with pytest.raises(ValueError, match="fwd_ret_5d-allocation-c2"):
        resolve_field_members(
            study,
            case_study="fixture",
            prediction_hashes=None,
            resolve_best_backtest_runs=resolver,
        )


def test_the_baseline_grid_is_planned_like_every_other_stage(tmp_path: Path) -> None:
    # 中文说明
    # 覆盖要求只是最低门槛，过去却被用来代替它无法完成的完整性检查。
    #
    # 以前没有给基准扫描设置计划，因为当时认为每个声明的标签只要有一行可排名的结果便算完成。实际上，基准扫描也是由预测和入场方案组合成的网格，中断时的形态与其他扫描相同。如果网格后来发生变化，也会留下仍可排名、却不属于任何当前计划的旧行。这两种状态都能通过覆盖检查。本例同时包含二者：`c2` 的基准已登记且可排名，却不在计划内。
    """Coverage is a floor, and it was standing in for a completion check it cannot make.

    The baseline was left unplanned on the reading that one rankable row per declared label is
    enough to say it finished. It is a grid - predictions by entry scheme - so an interruption
    leaves the same shape every other interrupted sweep leaves, and a grid that has since
    changed leaves rows that are still rankable and no current plan contains. Both states pass
    coverage, and both are here: `c2`'s baseline is registered, rankable, and not in the plan.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=[], configs=("c1", "c2"))
    study.results = _Results(root=study.root)
    _record_plan(
        study,
        name=f"fixture-baseline-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-signal-c1"],
    )
    for key, stage in (("allocation", "allocation"), ("risk", "risk_overlay")):
        _record_plan(
            study,
            name=f"fixture-{key}-fwd_ret_5d-{predictions_identity(None)}",
            members=[f"fwd_ret_5d-{stage}-c1", f"fwd_ret_5d-{stage}-c2"],
        )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage, configs=("c1", "c2"))

    field = resolve_field_members(
        study,
        case_study="fixture",
        prediction_hashes=None,
        resolve_best_backtest_runs=resolver,
    )
    assert {name for name in field["backtest_hash"] if f"-{COVERAGE_STAGE}-" in name} == {
        "fwd_ret_5d-signal-c1"
    }


def test_a_case_study_that_publishes_plans_needs_one_for_its_baseline(tmp_path: Path) -> None:
    # 中文说明
    # 缺少基准计划意味着尚未针对这些预测运行基准扫描。
    #
    # 此处的判断及理由与下游阶段相同：已有的行属于另一代。如果仍据此构建候选集合，读者就会得到冻结流程从未发布的成员名单。
    """An absent baseline plan is a baseline sweep that has not run against these predictions.

    It reads exactly like the downstream stages, and for the same reason: the rows the stage
    does have belong to another generation, so building the field anyway hands a reader a
    membership the freeze never published.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=[], configs=("c1",))
    study.results = _Results(root=study.root)
    for key, stage in (("allocation", "allocation"), ("risk", "risk_overlay")):
        _record_plan(
            study,
            name=f"fixture-{key}-fwd_ret_5d-{predictions_identity(None)}",
            members=[f"fwd_ret_5d-{stage}-c1"],
        )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage)

    with pytest.raises(RuntimeError, match="at the 'signal' stage"):
        resolve_field_members(
            study,
            case_study="fixture",
            prediction_hashes=None,
            resolve_best_backtest_runs=resolver,
        )


def test_a_complete_plan_whose_sweep_failed_does_not_admit_its_members(tmp_path: Path) -> None:
    # 中文说明
    # 仅在扫描内部抛出异常，无法防住这种状态。
    #
    # 某个成员失败时，扫描会抛出异常并结束当前进程，但这无法阻止稍后执行、而且通常在另一个笔记本中进行的冻结。异常本身也不能让计划显得不完整：若成员失败是因为已登记产物基于另一个预测窗口，它依然是内部完整、登记在案的回测，因此能通过 `require_complete`。如果没有本次扫描自己的结果记录，下一位读者就会基于已被判为不可信的网格构建候选集合。
    #
    # 成功证明就是这份记录。这里的基准计划成员完整，但扫描报告失败，没有写入成功证明；重建因此拒绝采用该网格。
    """The state the raise inside the sweep cannot protect on its own.

    The sweep raises on a failed member, which stops that process. It does not stop the freeze,
    which runs later and usually in another notebook, and it cannot make the plan look
    unfinished: a member that failed because its registered artifact was produced over a
    different prediction window is a registered, internally complete backtest, so
    `require_complete` passes on it. Without a record of the run's own outcome, the next reader
    builds a field from a grid it was told not to trust.

    The attestation is that record. Here the baseline plan is complete and its sweep reported a
    failure, so no attestation was written, and the rebuild refuses rather than admitting the
    grid.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=[], configs=("c1",))
    study.results = _Results(root=study.root)
    _record_plan(
        study,
        name=f"fixture-baseline-fwd_ret_5d-{predictions_identity(None)}",
        members=["fwd_ret_5d-signal-c1"],
        attested=False,
    )
    for key, stage in (("allocation", "allocation"), ("risk", "risk_overlay")):
        _record_plan(
            study,
            name=f"fixture-{key}-fwd_ret_5d-{predictions_identity(None)}",
            members=[f"fwd_ret_5d-{stage}-c1"],
        )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage, configs=("c1",))

    with pytest.raises(ValueError, match="records no attestation"):
        resolve_field_members(
            study,
            case_study="fixture",
            prediction_hashes=None,
            resolve_best_backtest_runs=resolver,
        )


def test_a_failed_re_run_is_not_covered_by_the_previous_run_s_attestation(tmp_path: Path) -> None:
    # 中文说明
    # 如果每份计划只允许一条成功证明，旧的证明就可能永远有效。
    #
    # 产物过期造成的失败并不改变网格：计划中的标识不变，已登记的行不变，变化的是某个成员的产物不再符合预测窗口，所以强制重跑回测会失败。一次扫描如果先成功、后来这样失败，而成功证明只按计划命名，就仍会被第一次运行的证明覆盖，冻结流程便可能接受这次失败的尝试。因此每次尝试都要单独记录，读取时取最近一次。
    #
    # 对完全相同的网格，尝试 1 成功，尝试 2 未成功。
    """The indelibility a single attestation per plan would have.

    The stale-artifact failure does not change the grid: the planned identities are the same,
    the registered rows are the same, and what differs is that a member's artifact no longer
    matches the prediction window, so the forced re-backtest fails. A sweep that succeeded once
    and then fails that way would, under a name keyed on the plan alone, still be covered by
    the first run's attestation - and the freeze would accept the failed attempt. The record is
    per attempt for that reason, and the reader asks the latest one.

    Attempt 1 succeeded on this exact grid; attempt 2 did not.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=[], configs=("c1",))
    study.results = _Results(root=study.root)
    name = f"fixture-baseline-fwd_ret_5d-{predictions_identity(None)}"
    _record_plan(study, name=name, members=["fwd_ret_5d-signal-c1"], attempt=1)
    _record_plan(study, name=name, members=["fwd_ret_5d-signal-c1"], attempt=2, attested=False)
    for key, stage in (("allocation", "allocation"), ("risk", "risk_overlay")):
        _record_plan(
            study,
            name=f"fixture-{key}-fwd_ret_5d-{predictions_identity(None)}",
            members=[f"fwd_ret_5d-{stage}-c1"],
        )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage, configs=("c1",))

    with pytest.raises(ValueError, match="records no attestation"):
        resolve_field_members(
            study,
            case_study="fixture",
            prediction_hashes=None,
            resolve_best_backtest_runs=resolver,
        )


def test_a_re_run_that_succeeds_after_a_failure_is_accepted(tmp_path: Path) -> None:
    # 中文说明
    # 也检验相反的顺序，以确保上面的检查并非“只要历史上任意尝试失败就拒绝”。
    """The other direction, so the check above is not simply "any failed attempt, ever"."""
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=[], configs=("c1",))
    study.results = _Results(root=study.root)
    for key, stage in (
        ("baseline", "signal"),
        ("allocation", "allocation"),
        ("risk", "risk_overlay"),
    ):
        _record_plan(
            study,
            name=f"fixture-{key}-fwd_ret_5d-{predictions_identity(None)}",
            members=[f"fwd_ret_5d-{stage}-c1"],
            attempt=1,
            attested=False,
        )
        _record_plan(
            study,
            name=f"fixture-{key}-fwd_ret_5d-{predictions_identity(None)}",
            members=[f"fwd_ret_5d-{stage}-c1"],
            attempt=2,
        )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage, configs=("c1",))

    field = resolve_field_members(
        study,
        case_study="fixture",
        prediction_hashes=None,
        resolve_best_backtest_runs=resolver,
    )
    assert set(field["backtest_hash"]) == {
        "fwd_ret_5d-signal-c1",
        "fwd_ret_5d-allocation-c1",
        "fwd_ret_5d-risk_overlay-c1",
    }


def test_a_downstream_plan_does_not_survive_its_upstream_grid_being_superseded(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 配置阶段的网格由基准扫描中领先的配置组成，因此依赖基准结果。
    #
    # 下游计划可能对执行当时的上游网格既完整又有成功证明。即使该上游网格已被取代，这两项仍可成立：成员还在登记库里，成功证明也还在。这个案例曾在基准扫描仍未结束时就发布配置和风险计划；它们选入的十个配置中，有三个并不属于最终基准结果的前十。待基准扫描完成后，各项独立检查却都通过了。把上游标识纳入成功证明所使用的代标识，才能在事后识别这种状态。
    """The allocation grid is the baseline sweep's leading configurations, so it depends on them.

    A downstream plan is complete and attested against the grid that was upstream when it ran,
    and both stay true after that upstream grid is superseded: its members are still registered
    and its attestation is still on record. This case study published its allocation and risk
    plans while its baseline sweep was still running, and three of the ten configurations they
    advanced were not the ten the finished baseline gives - every independent check passed once
    the baseline caught up. Folding the upstream identities into the generation an attestation
    is named after is what makes that state readable afterwards.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=[], configs=("c1", "c2"))
    predictions = predictions_identity(None)
    first_baseline = _record_plan(
        study,
        name=f"fixture-baseline-fwd_ret_5d-{predictions}",
        members=["fwd_ret_5d-signal-c1"],
    )
    for key, stage in (("allocation", "allocation"), ("risk", "risk_overlay")):
        _record_plan(
            study,
            name=f"fixture-{key}-fwd_ret_5d-{predictions}",
            members=[f"fwd_ret_5d-{stage}-c1"],
        )

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage, configs=("c1", "c2"))

    # 各级网格一致时，端到端的成功证明均有效。
    assert resolve_field_members(
        study,
        case_study="fixture",
        prediction_hashes=None,
        resolve_best_backtest_runs=resolver,
    ).height == len(FIELD_STAGES)

    # 基准扫描改用更大的网格重跑并写入成功证明。配置计划没有改动，成员仍完整，它自己的成功证明也仍登记在案。
    _record_plan(
        study,
        name=f"fixture-baseline-fwd_ret_5d-{predictions}",
        members=["fwd_ret_5d-signal-c1", "fwd_ret_5d-signal-c2"],
        supersedes=first_baseline,
    )

    with pytest.raises(ValueError, match="upstream grid that has since been superseded"):
        resolve_field_members(
            study,
            case_study="fixture",
            prediction_hashes=None,
            resolve_best_backtest_runs=resolver,
        )


def test_a_label_whose_only_baseline_is_incomplete_does_not_satisfy_coverage(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 覆盖统计计入了随后被排名过程丢弃的成员，两条路径因此结论不一致。
    #
    # 过去只有实时排名才检查完整性，那时已经建好候选集合，覆盖统计也已经接纳了该行。所以，如果某标签唯一的基准只写了一半，它仍能通过覆盖检查，却又从读者干净克隆里真正参与排名的候选集合中消失。冻结路径中的 `CandidateSet.create` 会拒绝不完整成员，本应拒绝它。现在把这项检查移到统计之前，两条路径便遵守同一判断标准。
    """Coverage counted a member the ranking then dropped, and the two paths disagreed.

    Completeness was applied by the live ranking alone, after the field was built and after the
    coverage tally had already accepted the row. So a label whose only baseline was half-written
    passed coverage and then vanished from the field a reader's clean clone ranks, while the
    freeze - where `CandidateSet.create` refuses partial members - would have refused it. The
    check runs before the tally now, so both paths answer the same question.
    """
    study = _study_at(tmp_path, primary="fwd_ret_5d", variants=["fwd_ret_10d"])
    study.results = _Results({"fwd_ret_10d-signal-c1": "no metrics row"}, root=study.root)

    def resolver(case_study, label, *, split, stage, top_n, prediction_hashes):
        return _rows(label, stage)

    with pytest.raises(RuntimeError, match="no rankable validation backtests"):
        resolve_field_members(
            study,
            case_study="fixture",
            prediction_hashes=None,
            resolve_best_backtest_runs=resolver,
        )


class TestWhetherARegistryRecordsAFrozenSet:
    # 中文说明
    # 只有两种返回情况表示“没有记录”，登记库被锁定并不在其中。
    #
    # 读取方通过这个判断，决定读取冻结的筛选结果，还是实时重建候选集合。两个分支都会给出一个集合，因此判断错误未必会让调用者看到异常，而是悄悄拿另一个集合排名，其中含有冻结集合已排除的行；输出也不会说明本来存在的筛选被跳过了。
    """Only two answers mean "none recorded", and a lock is not one of them.

    A reader asks this to decide between reading the frozen selection and reconstructing the
    field live. Both branches produce a field, so a wrong answer here is not an error the
    caller sees - it is a different field, ranked over rows the frozen set excluded, with
    nothing in the output saying a selection was skipped.
    """

    def test_a_registry_that_predates_candidate_sets_records_none(self, tmp_path: Path) -> None:
        registry = tmp_path / "registry.db"
        with sqlite3.connect(registry) as db:
            db.execute("CREATE TABLE backtest_runs (backtest_hash TEXT)")
        assert _recorded_set_count(registry, "fixture:holdout-candidates") == 0

    def test_a_clean_clone_with_no_registry_records_none(self, tmp_path: Path) -> None:
        assert _recorded_set_count(tmp_path / "absent.db", "fixture:holdout-candidates") == 0

    def test_it_counts_the_generations_it_finds(self, tmp_path: Path) -> None:
        registry = tmp_path / "registry.db"
        with sqlite3.connect(registry) as db:
            db.execute("CREATE TABLE candidate_sets (name TEXT)")
            db.executemany(
                "INSERT INTO candidate_sets (name) VALUES (?)",
                [("fixture:holdout-candidates",), ("fixture:holdout-candidates",), ("other",)],
            )
        assert _recorded_set_count(registry, "fixture:holdout-candidates") == 2

    def test_a_locked_registry_raises_rather_than_answering_none(self, tmp_path: Path) -> None:
        registry = tmp_path / "registry.db"
        with sqlite3.connect(registry) as db:
            db.execute("CREATE TABLE candidate_sets (name TEXT)")
            db.execute("INSERT INTO candidate_sets (name) VALUES ('fixture:holdout-candidates')")
        writer = sqlite3.connect(registry, timeout=0)
        writer.execute("BEGIN EXCLUSIVE")
        try:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                _recorded_set_count(registry, "fixture:holdout-candidates")
        finally:
            writer.rollback()
            writer.close()
