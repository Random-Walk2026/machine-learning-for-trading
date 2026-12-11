from __future__ import annotations

import hashlib
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from case_studies.research import CVSpec, LabelDefinition, Study, open_study
from case_studies.research.contracts import ExecutionTier
from case_studies.research.model_planning import ModelPlan, PlannedModel
from case_studies.utils import linear
from case_studies.utils.registry.store import _open_registry
from utils import modeling
from utils.artifact_specs import load_setup_config
from utils.paths import get_case_study_dir


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _seed_release(tmp_path: Path, *, marker: str = "release") -> Path:
    release = tmp_path / "release"
    case_dir = release / "case_studies" / "etfs"
    (case_dir / "run_log").mkdir(parents=True)
    (case_dir / "run_log" / "registry.db").write_bytes(b"")
    (case_dir / "config").mkdir()
    (case_dir / "config" / "setup.yaml").write_text(
        "\n".join(
            [
                f"marker: {marker}",
                "labels:",
                "  primary: fwd_ret_21d",
                "  buffer: 2D",
                "  horizons: {fwd_ret_21d: 2D}",
                "evaluation:",
                "  n_splits: 2",
                "  train_size: 4D",
                "  val_size: 2D",
                "  holdout_start: '2024-01-11'",
                "  holdout_end: '2024-01-12'",
                "  calendar: crypto",
                "decision:",
                "  cadence: daily_close",
                "  execution_delay: next_bar_open",
                "mapping:",
                "  position_state_space: long_only",
                "costs:",
                "  class: negligible",
            ]
        )
        + "\n"
    )
    shared = release / "case_studies" / "config" / "linear"
    shared.mkdir(parents=True)
    (shared / "ridge.yaml").write_text("family: linear\nparams: {}\n")
    return release


def test_crypto_preview_then_canonical_workspace_isolates_symlinked_inputs(
    tmp_path: Path, monkeypatch
) -> None:
    from case_studies.crypto_perps_funding import research_workflow

    release = tmp_path / "release"
    case_root = release / "case_studies" / "crypto_perps_funding"
    artifacts = tmp_path / "artifacts"
    for name in ("features", "labels", "run_log"):
        source = artifacts / name
        source.mkdir(parents=True)
        case_root.mkdir(parents=True, exist_ok=True)
        (case_root / name).symlink_to(source, target_is_directory=True)
    (artifacts / "features" / "input.bin").write_bytes(b"release")
    (artifacts / "run_log" / "registry.db").write_bytes(b"released-run-log")
    (case_root / "config").mkdir()
    (case_root / "config" / "setup.yaml").write_text("evaluation: {}\n")
    (release / "case_studies" / "config").mkdir()
    # 测试框架通过环境变量指定发布根目录，无须临时改写模块的 REPO_ROOT。`research_workflow.open_study` 不再传入发布根目录参数，因此所有调用方都按相同的顺序确定根目录：优先使用显式参数，其次使用 ML4T_RELEASE_ROOT，最后使用 REPO_ROOT。这样，测试框架可以让一次运行使用具有检出目录结构的目录树，避免沿工作树中的符号链接访问 ~/ml4t/artifacts。
    monkeypatch.setenv("ML4T_RELEASE_ROOT", str(release))

    workspace = tmp_path / "workspace"
    preview_study = research_workflow.open_study(execution_tier="preview", workspace=workspace)
    preview_root = preview_study.activate("preview")
    assert preview_root == workspace / ".preview" / "crypto_perps_funding"
    assert preview_root.joinpath("features").resolve() == workspace.joinpath(
        "crypto_perps_funding", "features"
    )
    study = research_workflow.open_study(execution_tier="canonical", workspace=workspace)

    assert study.root == workspace / "crypto_perps_funding"
    assert study.root.joinpath("features").is_dir()
    assert not study.root.joinpath("features").is_symlink()
    study.root.joinpath("features", "input.bin").write_bytes(b"workspace")
    assert artifacts.joinpath("features", "input.bin").read_bytes() == b"release"
    assert study.root.joinpath("labels").is_dir()
    assert not study.root.joinpath("labels").is_symlink()
    assert study.root.joinpath("run_log").is_dir()
    assert not study.root.joinpath("run_log").is_symlink()
    assert study.root.joinpath("config", "setup.yaml").read_text() == "evaluation: {}\n"
    assert not study.root.joinpath("config").is_symlink()
    assert study.output_root.joinpath("config").is_dir()
    assert not study.output_root.joinpath("config").is_symlink()
    study.root.joinpath("config", "setup.yaml").write_text("evaluation: changed\n")
    assert case_root.joinpath("config", "setup.yaml").read_text() == "evaluation: {}\n"
    study.output_root.joinpath("config", "probe.yaml").write_text("workspace: true\n")
    assert not release.joinpath("case_studies", "config", "probe.yaml").exists()
    # 工作区从空运行日志开始，不继承发布版日志，防止预览将发布结果误当作自身所生成。
    assert study.root.joinpath("run_log", "registry.db").read_bytes() != b"released-run-log"
    assert artifacts.joinpath("run_log", "registry.db").read_bytes() == b"released-run-log"
    assert study.manifest["baseline_source_commit"]
    assert study.manifest["baseline_manifest_sha256"]


def _planned(
    family: str,
    label: str,
    config_name: str,
    training_hash: str,
    prediction_hash: str,
) -> PlannedModel:
    return PlannedModel(
        family=family,
        label=label,
        config_name=config_name,
        training_hash=training_hash,
        checkpoint_kind="final",
        checkpoint_value=None,
        prediction_hash=prediction_hash,
        spec_json="{}",
    )


def test_crypto_model_population_is_frozen_before_the_first_fit(tmp_path, monkeypatch) -> None:
    from case_studies.crypto_perps_funding import research_workflow

    root = tmp_path / "crypto_perps_funding"
    root.mkdir()
    _open_registry(root).close()
    study = Study(
        case_study="crypto_perps_funding",
        root=root,
        release_root=tmp_path,
        output_root=tmp_path,
        read_only=False,
        manifest={},
    )

    class _FailingPlan(ModelPlan):
        def run(self):
            # 首次准备拟合时，登记库必须已经持有完整的已声明候选集合，防止失败成员无声消失。
            with sqlite3.connect(root / "run_log" / "registry.db") as db:
                row = db.execute(
                    "SELECT p.name, p.member_kind, m.member_hash "
                    "FROM official_populations AS p "
                    "JOIN official_population_members AS m USING (population_hash)"
                ).fetchone()
            assert row == (
                "crypto-linear-validation-predictions-v1",
                "prediction",
                "prediction-1",
            )
            raise RuntimeError("first fit failed")

    plan = _FailingPlan(
        study,
        (object(),),
        (_planned("linear", "fwd_ret_8h", "ols", "training-1", "prediction-1"),),
        ExecutionTier.CANONICAL,
        (),
    )
    monkeypatch.setattr(research_workflow, "plan_models", lambda *args, **kwargs: plan)

    with pytest.raises(RuntimeError, match="first fit failed"):
        research_workflow.run_model_catalog(
            study,
            pl.DataFrame({"family": ["linear"], "label": ["fwd_ret_8h"], "config_name": ["ols"]}),
            execution_tier="canonical",
            population_name="crypto-linear-validation-predictions-v1",
        )

    population = research_workflow.OfficialPopulation.one(
        study, name="crypto-linear-validation-predictions-v1"
    )
    assert population.members == ("prediction-1",)
    with pytest.raises(ValueError, match="prediction-1:missing"):
        population.require_complete()


def test_crypto_official_population_declares_gpu_and_imbalance_treatment(
    tmp_path, monkeypatch
) -> None:
    # 中文说明
    # 若悄悄回退到 CPU，将改变所有 GPU 模型族的训练标识。
    """A silent CPU fallback would change the training identity of every GPU family."""
    from case_studies.crypto_perps_funding import research_workflow

    study = Study(
        case_study="crypto_perps_funding",
        root=tmp_path / "crypto_perps_funding",
        release_root=tmp_path,
        output_root=tmp_path,
        read_only=False,
        manifest={},
    )
    monkeypatch.setattr(
        research_workflow,
        "load_configs",
        lambda case_study, label, family: [
            {
                "config_name": {
                    "linear": "ols",
                    "gbm": "default_mse",
                    "tabular_dl": "tabm_s",
                    "deep_learning": "lstm_h64",
                }[family]
            }
        ],
    )

    requests = research_workflow.official_model_requests(study)
    overrides = {request.family: request.overrides for request in requests}
    labels = {}
    for request in requests:
        labels.setdefault(request.family, set()).add(request.label)

    assert overrides["tabular_dl"]["device"] == "cuda"
    assert overrides["deep_learning"]["device"] == "cuda"
    # 日内涨跌类别不平衡正是测试 TabM 路径的重点；丢掉处理后会无声地偏向多数类训练，仍登记出表面完整的结果。
    assert overrides["tabular_dl"]["class_weight"] == "balanced"
    # 仅支持 CPU 的模型族不应携带设备覆盖字段，否则其标识也会改变。
    assert overrides["linear"] == {}
    assert overrides["gbm"] == {}
    # 序列模型族只在回归标签上声明。
    assert labels["deep_learning"] == set(research_workflow.REGRESSION_LABELS)
    assert labels["linear"] == set(research_workflow.ALL_LABELS)
    assert all(request.execution_tier is ExecutionTier.CANONICAL for request in requests)


def test_crypto_official_population_equals_the_union_of_the_model_notebooks(tmp_path) -> None:
    # 中文说明
    # 声明的每一项都必须有笔记本生成，笔记本生成的每一项也都必须有相应声明。
    """Nothing may be declared that no notebook produces, or produced that nothing declares."""
    from case_studies.crypto_perps_funding import research_workflow as rw

    study = Study(
        case_study="crypto_perps_funding",
        root=tmp_path / "crypto_perps_funding",
        release_root=tmp_path,
        output_root=tmp_path,
        read_only=False,
        manifest={},
    )

    # 独立于 research_workflow 列出预期，每本建模笔记本一个条目，与它构建的目录相合。若某本的范围改变，这个预期会与正式集合发生差异，避免集合悄悄涵盖实际上无人产出的成员。
    notebook_slices = [
        ("linear", rw.ALL_LABELS, None),
        ("gbm", rw.ALL_LABELS, None),
        ("tabular_dl", rw.ALL_LABELS, "tabm"),
        ("deep_learning", rw.REGRESSION_LABELS, ("nlinear", "lstm")),
        ("deep_learning", rw.REGRESSION_LABELS, "tcn"),
    ]
    from_notebooks = {
        (family, row["label"], row["config_name"])
        for family, labels, prefix in notebook_slices
        for row in rw.model_request_catalog(family, labels=labels, config_prefix=prefix).iter_rows(
            named=True
        )
    }
    official = {
        (request.family, request.label, request.config_name)
        for request in rw.official_model_requests(study)
    }

    assert official == from_notebooks

    # 各项的并集须覆盖全部发布菜单，惟序列运行器无法执行的成员除外。这里应至少有一项例外，否则无法检验此规则。
    assert rw.declared_menu() - official == rw.unsupported_requests()
    assert rw.unsupported_requests()
    # nlinear 在正式登记库里已有结果，应覆盖它。
    assert ("deep_learning", "fwd_ret_8h", "nlinear") in official


def test_crypto_complete_model_population_is_frozen_before_family_execution(
    tmp_path, monkeypatch
) -> None:
    from case_studies.crypto_perps_funding import research_workflow

    root = tmp_path / "crypto_perps_funding"
    root.mkdir()
    _open_registry(root).close()
    study = Study(
        case_study="crypto_perps_funding",
        root=root,
        release_root=tmp_path,
        output_root=tmp_path,
        read_only=False,
        manifest={},
    )
    requests = (object(), object())
    plan = ModelPlan(
        study,
        requests,
        (
            _planned("linear", "fwd_ret_8h", "ols", "training-1", "prediction-1"),
            _planned("gbm", "fwd_dir_8h", "lgbm", "training-2", "prediction-2"),
        ),
        ExecutionTier.CANONICAL,
        (),
    )
    monkeypatch.setattr(research_workflow, "official_model_requests", lambda study: requests)
    monkeypatch.setattr(research_workflow, "plan_models", lambda *args, **kwargs: plan)

    population = research_workflow.freeze_official_model_population(study)

    assert population.name == research_workflow.OFFICIAL_POPULATION
    assert population.members == ("prediction-1", "prediction-2")
    with pytest.raises(ValueError, match="prediction-1:missing, prediction-2:missing"):
        population.require_complete()


def _seed_regeneration_release(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    release = _seed_release(tmp_path)
    case_dir = release / "case_studies" / "etfs"
    generated_root = release / "generated" / "etfs"
    targets = {name: generated_root / name for name in ("features", "labels", "run_log")}
    generated_root.mkdir(parents=True)
    (case_dir / "run_log").rename(targets["run_log"])
    targets["features"].mkdir()
    targets["labels"].mkdir()
    for name, target in targets.items():
        (case_dir / name).symlink_to(target, target_is_directory=True)

    (case_dir / "config" / "setup.yaml").write_text(
        "\n".join(
            [
                "labels:",
                "  primary: fwd_ret_1d",
                "  buffer: 0D",
                "  horizons: {fwd_ret_1d: 0D}",
                "evaluation:",
                "  n_splits: 2",
                "  train_size: 4D",
                "  val_size: 2D",
                "  holdout_start: '2024-01-11'",
                "  holdout_end: '2024-01-12'",
                "  calendar: crypto",
                "decision:",
                "  cadence: daily_close",
                "  execution_delay: next_bar_open",
                "mapping:",
                "  position_state_space: long_only",
                "costs:",
                "  class: negligible",
            ]
        )
        + "\n"
    )
    (release / "case_studies" / "config" / "linear" / "ridge.yaml").write_text(
        "\n".join(
            [
                "config_name: ridge",
                "family: linear",
                "library: sklearn",
                "model_class: Ridge",
                "params:",
                "  alpha: 1.0",
            ]
        )
        + "\n"
    )
    rows = []
    for date_index, timestamp in enumerate(
        pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 10), eager=True)
    ):
        for symbol_index in range(6):
            x1 = float(symbol_index - 2.5)
            x2 = float(date_index) + x1 / 10
            rows.append(
                {
                    "symbol": f"S{symbol_index}",
                    "timestamp": timestamp,
                    "x1": x1,
                    "x2": x2,
                    "fwd_ret_1d": 0.03 * x1 + 0.01 * x2,
                }
            )
    frame = pl.DataFrame(rows)
    frame.select("symbol", "timestamp", "x1", "x2").write_parquet(
        targets["features"] / "financial.parquet"
    )
    frame.select("symbol", "timestamp", "fwd_ret_1d").write_parquet(
        targets["labels"] / "fwd_ret_1d.parquet"
    )
    _open_registry(case_dir).close()
    return release, targets


def test_study_create_and_reopen_do_not_change_release_bytes(tmp_path: Path) -> None:
    release = _seed_release(tmp_path)
    before = _tree_digest(release)

    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)
    reopened = Study.open("etfs", workspace=tmp_path / "workspace", release_root=release)

    assert study.root == reopened.root == tmp_path / "workspace" / "etfs"
    assert study.manifest == reopened.manifest
    assert _tree_digest(release) == before


def test_seeded_output_root_becomes_the_explicit_isolated_preview_workspace(
    tmp_path: Path, monkeypatch
) -> None:
    release = _seed_release(tmp_path)
    release_before = _tree_digest(release)
    isolated = tmp_path / "isolated"
    seeded_case = isolated / "etfs"
    (seeded_case / "config").mkdir(parents=True)
    (seeded_case / "config" / "setup.yaml").write_text("marker: seeded\n")
    _open_registry(seeded_case).close()
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(isolated))

    study = Study.open("etfs", workspace=isolated, release_root=release)
    training = study.results.register_training(
        {
            "identity_version": 2,
            "execution_tier": "preview",
            "family": "linear",
            "label": "fwd_ret_21d",
            "config_name": "ridge",
            "seed": 42,
            "preview_reductions": {"folds": [0]},
        },
        execution_tier="preview",
    )

    preview_case = isolated / ".preview" / "etfs"
    assert study.root == seeded_case
    assert study.manifest["adopted_output_root"] is True
    assert training.root == preview_case
    assert (seeded_case / ".study.json").is_file()
    assert (seeded_case / "run_log" / "registry.db").is_file()
    assert (preview_case / "run_log" / "registry.db").is_file()
    assert (preview_case / "run_log" / "training" / training.hash / "spec.json").is_file()
    assert _tree_digest(release) == release_before
    assert not (tmp_path / "experiments").exists()


@pytest.mark.parametrize("regular_directory", ["features", "labels", "run_log"])
def test_regeneration_rejects_regular_generated_artifact_directories(
    tmp_path: Path, regular_directory: str
) -> None:
    release, _ = _seed_regeneration_release(tmp_path)
    path = release / "case_studies" / "etfs" / regular_directory
    path.unlink()
    path.mkdir()

    with pytest.raises(PermissionError, match=regular_directory):
        Study.regenerate("etfs", release_root=release)


def test_regeneration_writes_through_resolved_directory_symlinks(tmp_path: Path) -> None:
    release, targets = _seed_regeneration_release(tmp_path)
    study = Study.regenerate("etfs", release_root=release)

    assert study.root == release / "case_studies" / "etfs"
    assert study.root == get_case_study_dir("etfs")
    assert all(
        (study.root / name).resolve(strict=True) == target for name, target in targets.items()
    )

    feature_probe = pl.DataFrame(
        {"symbol": ["S0"], "timestamp": ["2024-01-01"], "value": [1.0]}
    ).with_columns(pl.col("timestamp").str.to_date())
    feature_probe.write_parquet(get_case_study_dir("etfs") / "features" / "probe.parquet")
    published = study.labels.publish(
        LabelDefinition("probe", "regression", "1D"),
        feature_probe.rename({"value": "probe"}),
    )
    training = study.results.register_training(
        {
            "identity_version": 2,
            "execution_tier": "canonical",
            "family": "linear",
            "label": "probe",
            "config_name": "ridge",
            "seed": 42,
        }
    )

    assert (targets["features"] / "probe.parquet").is_file()
    assert published.path.resolve().parent == targets["labels"]
    assert (targets["run_log"] / "training" / training.hash / "spec.json").is_file()


def test_regeneration_preview_runs_real_model_without_changing_canonical_registry(
    tmp_path: Path, monkeypatch
) -> None:
    release, targets = _seed_regeneration_release(tmp_path)
    study = Study.regenerate("etfs", release_root=release)
    canonical_registry = targets["run_log"] / "registry.db"
    canonical_bytes = canonical_registry.read_bytes()
    with sqlite3.connect(canonical_registry) as db:
        canonical_training_rows = db.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0]
    loaded_from = None
    real_loader = modeling.load_modeling_dataset

    def observed_loader(*args, **kwargs):
        nonlocal loaded_from
        loaded_from = get_case_study_dir("etfs", create=False)
        return real_loader(*args, **kwargs)

    monkeypatch.setattr(linear, "load_modeling_dataset", observed_loader)
    run = study.model(
        family="linear",
        label="fwd_ret_1d",
        config_name="ridge",
        execution_tier=ExecutionTier.PREVIEW,
        preview_reductions={"folds": [0], "max_symbols": 3, "train_sample_frac": 1.0},
    ).run()

    preview_case = release / "case_studies" / ".preview" / "etfs"
    assert loaded_from == preview_case
    assert (preview_case / "config").is_symlink()
    assert (preview_case / "config").resolve(strict=True) == study.root / "config"
    preview_shared_config = release / "case_studies" / ".preview" / "config"
    canonical_shared_config = release / "case_studies" / "config"
    assert preview_shared_config.is_symlink()
    assert preview_shared_config.resolve(strict=True) == canonical_shared_config
    assert (preview_case / "features").is_symlink()
    assert (preview_case / "features").resolve(strict=True) == targets["features"]
    assert (preview_case / "labels").is_symlink()
    assert (preview_case / "labels").resolve(strict=True) == targets["labels"]
    assert run.training.root == preview_case
    assert (
        preview_case / "run_log" / "training" / run.training.hash / "models" / "manifest.json"
    ).is_file()
    assert run.predictions[0].complete
    assert canonical_registry.read_bytes() == canonical_bytes
    with sqlite3.connect(canonical_registry) as db:
        assert (
            db.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0]
            == canonical_training_rows
        )
    assert not (targets["run_log"] / "training").exists()
    assert not (targets["run_log"] / "predictions").exists()
    assert not (targets["run_log"] / "backtest").exists()

    preview_request = study.model(
        family="linear",
        label="fwd_ret_1d",
        config_name="ridge",
        execution_tier=ExecutionTier.PREVIEW,
        preview_reductions={"folds": [0], "max_symbols": 3, "train_sample_frac": 1.0},
    )
    before_change = preview_request.resolve()
    setup_path = study.root / "config" / "setup.yaml"
    setup_path.write_text(setup_path.read_text().replace("train_size: 4D", "train_size: 3D"))
    after_change = preview_request.resolve()

    assert before_change.spec["computation"]["cv"] != after_change.spec["computation"]["cv"]
    canonical_preset = canonical_shared_config / "linear" / "ridge.yaml"
    canonical_preset.unlink()
    assert not (preview_shared_config / "linear" / "ridge.yaml").exists()


def test_release_study_is_read_only(tmp_path: Path) -> None:
    release = _seed_release(tmp_path)

    study = Study.open("etfs", release_root=release)

    assert study.read_only
    with pytest.raises(PermissionError, match="read-only"):
        study.labels.publish(
            LabelDefinition("custom", "regression", "1D"),
            pl.DataFrame(
                {
                    "symbol": ["A"],
                    "timestamp": [pl.date(2024, 1, 1)],
                    "custom": [0.1],
                }
            ),
        )


def test_switching_workspaces_invalidates_root_sensitive_config_cache(tmp_path: Path) -> None:
    release = _seed_release(tmp_path)
    first = Study.open("etfs", workspace=tmp_path / "first", release_root=release)
    (first.root / "config" / "setup.yaml").write_text(
        (first.root / "config" / "setup.yaml").read_text().replace("release", "first")
    )
    assert load_setup_config("etfs")["marker"] == "first"

    second = Study.open("etfs", workspace=tmp_path / "second", release_root=release)
    (second.root / "config" / "setup.yaml").write_text(
        (second.root / "config" / "setup.yaml").read_text().replace("release", "second")
    )

    assert load_setup_config("etfs")["marker"] == "second"


def test_label_lookup_reactivates_its_owning_workspace(tmp_path: Path) -> None:
    release = _seed_release(tmp_path)
    first = Study.open("etfs", workspace=tmp_path / "first", release_root=release)
    frame = pl.DataFrame(
        {"symbol": ["A"], "timestamp": ["2024-01-01"], "custom": [0.1]}
    ).with_columns(pl.col("timestamp").str.to_date())
    published = first.labels.publish(LabelDefinition("custom", "regression", "1D"), frame)
    Study.open("etfs", workspace=tmp_path / "second", release_root=release)

    resolved = first.labels.get("custom")

    assert resolved.path == published.path
    assert get_case_study_dir("etfs") == first.root


def test_custom_classification_label_resolves_continuous_target(tmp_path: Path) -> None:
    study = Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )
    frame = pl.DataFrame(
        {
            "symbol": ["A", "B"],
            "timestamp": ["2024-01-01", "2024-01-01"],
            "up_90p_5d": [0, 1],
            "fwd_ret_5d": [-0.01, 0.03],
        }
    ).with_columns(pl.col("timestamp").str.to_date())

    published = study.labels.publish(
        LabelDefinition(
            name="up_90p_5d",
            task_type="classification",
            horizon="5D",
            continuous_eval_label="fwd_ret_5d",
        ),
        frame,
    )
    reopened = Study.open("etfs", workspace=tmp_path / "workspace", release_root=study.release_root)
    resolved = reopened.labels.get("up_90p_5d")

    assert published.digest == resolved.digest
    assert resolved.definition.continuous_eval_label == "fwd_ret_5d"
    assert resolved.load().get_column("fwd_ret_5d").to_list() == [-0.01, 0.03]


def test_invalid_label_publication_has_no_partial_writes(tmp_path: Path) -> None:
    study = Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )
    definition = LabelDefinition(
        name="up_90p_5d",
        task_type="classification",
        horizon="5D",
        continuous_eval_label="fwd_ret_5d",
    )
    invalid = pl.DataFrame(
        {
            "symbol": ["A", "A"],
            "timestamp": ["2024-01-01", "2024-01-01"],
            "up_90p_5d": [0, 1],
        }
    )

    with pytest.raises(ValueError):
        study.labels.publish(definition, invalid)

    assert not (study.root / "labels" / "up_90p_5d.parquet").exists()
    assert not (study.root / "labels" / "up_90p_5d.parquet.digest.json").exists()


def test_label_discovery_rejects_artifact_digest_mismatch(tmp_path: Path) -> None:
    study = Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )
    frame = pl.DataFrame(
        {
            "symbol": ["A"],
            "timestamp": ["2024-01-01"],
            "custom": [0.1],
        }
    ).with_columns(pl.col("timestamp").str.to_date())
    published = study.labels.publish(LabelDefinition("custom", "regression", "1D"), frame)
    frame.with_columns(pl.lit(0.2).alias("custom")).write_parquet(published.path)

    with pytest.raises(ValueError, match="digest"):
        study.labels.get("custom")


def test_cvspec_resolves_stable_exact_boundaries_and_changes_with_protocol() -> None:
    timeline = pl.DataFrame(
        {"timestamp": pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 12), eager=True)}
    )
    base = CVSpec.walk_forward(
        training_window="4D",
        validation_window="2D",
        retrain_every="2D",
        folds=range(2),
        horizon="1D",
        holdout_start="2024-01-11",
        holdout_end="2024-01-12",
        calendar=None,
    )

    first = base.resolve(timeline)
    second = base.resolve(timeline)
    reordered = base.with_changes(folds=(1, 0)).resolve(timeline)
    changed = base.with_changes(training_window="3D").resolve(timeline)

    assert first == second == reordered
    assert first.normalized_folds != changed.normalized_folds
    assert first.identity != changed.identity


def test_custom_cv_cannot_relabel_fold_scoped_temporal_features() -> None:
    from case_studies.research.cv import require_fold_scoped_temporal_compatibility

    artifact = [
        {
            "fold": 0,
            "train_start": "2020-01-01",
            "train_end": "2020-12-31",
            "val_start": "2021-01-01",
            "val_end": "2021-03-31",
        },
        {
            "fold": 1,
            "train_start": "2020-04-01",
            "train_end": "2021-03-31",
            "val_start": "2021-04-01",
            "val_end": "2021-06-30",
        },
    ]

    require_fold_scoped_temporal_compatibility([artifact[1]], artifact)
    changed = [{**artifact[1], "train_end": "2021-05-31"}]
    with pytest.raises(ValueError, match="incompatible with fold-scoped temporal features"):
        require_fold_scoped_temporal_compatibility(changed, artifact)


def test_preview_records_the_entry_point_when_generated_dirs_are_not_symlinks(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 全新克隆的仓库使用普通的生成目录，其运行也必须标明由谁写入。
    #
    # `open_study` 的符号链接分支是为维护者工作树提供的方便机制，其他环境采用的分支也必须携带 `entry_point`，否则登记记录失去唯一指出来源笔记本的列。
    """A clean clone has regular generated directories, and its runs must still say who wrote them.

    The symlink branch of `open_study` is a maintainer-worktree convenience; the branch taken
    everywhere else must carry `entry_point` just the same, or the registry row loses the only
    column that names the notebook.
    """
    release = _seed_release(tmp_path)
    generated = release / "case_studies" / "etfs"
    assert not any((generated / name).is_symlink() for name in ("features", "labels", "run_log")), (
        "fixture must exercise the regular-directory branch"
    )

    study = open_study(
        "etfs",
        execution_tier=ExecutionTier.PREVIEW,
        workspace=tmp_path / "ws",
        release_root=release,
        entry_point="06_linear",
    )
    training = study.results.register_training(
        {
            "identity_version": 2,
            "execution_tier": "preview",
            "family": "linear",
            "label": "fwd_ret_21d",
            "config_name": "ridge",
            "seed": 42,
            "preview_reductions": {"folds": [0]},
        },
        execution_tier="preview",
    )

    with sqlite3.connect(training.root / "run_log" / "registry.db") as db:
        recorded = db.execute(
            "SELECT entry_point FROM training_runs WHERE training_hash = ?", (training.hash,)
        ).fetchone()
    assert recorded == ("06_linear",)


def _register_one(study, **kwargs):
    # 中文说明
    # 登记一次预览训练，使下列测试只在所声明的信息上有差异。
    """One preview training registration, so the tests below differ only in what they declare."""
    return study.results.register_training(
        {
            "identity_version": 2,
            "execution_tier": "preview",
            "family": "linear",
            "label": "fwd_ret_21d",
            "config_name": "ridge",
            "seed": 42,
            "preview_reductions": {"folds": [0]},
        },
        execution_tier="preview",
        **kwargs,
    )


def _recorded_entry_point(training) -> str | None:
    with sqlite3.connect(training.root / "run_log" / "registry.db") as db:
        row = db.execute(
            "SELECT entry_point FROM training_runs WHERE training_hash = ?", (training.hash,)
        ).fetchone()
    assert row is not None, "the run registered no training row"
    return row[0]


def test_provenance_fills_the_entry_point_column_when_the_study_was_not_told(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 即使笔记本只声明 `notebook=`，该列也应记录它不含扩展名的文件名。
    #
    # `open_study(entry_point=...)` 与 `build_requests(notebook=...)` 是两处描述同一事实的声明。只填一处很常见：2026-09-12 检查调用 `run_model_population` 的 53 本笔记本，13 本只声明来源信息。这些运行虽在写入的记录中已有答案，该列却为 NULL，让人误以为此列没有含义。
    """A notebook that declares only `notebook=` still gets its stem into the column.

    `open_study(entry_point=...)` and `build_requests(notebook=...)` are the same fact declared
    in two places, and declaring one and not the other is the common state: measured 2026-09-12
    over the 53 notebooks calling `run_model_population`, 13 declare only the provenance half.
    Those registered a NULL column while carrying the answer in the row they were writing, and a
    NULL reads as the column having no meaning at all.
    """
    release = _seed_release(tmp_path)
    study = open_study(
        "etfs",
        execution_tier=ExecutionTier.PREVIEW,
        workspace=tmp_path / "ws",
        release_root=release,
    )
    assert study.entry_point is None, "fixture must exercise the undeclared branch"

    training = _register_one(study, runtime_provenance={"notebook_path": "06_linear"})
    assert _recorded_entry_point(training) == "06_linear"


def test_an_explicit_entry_point_wins_over_the_provenance_field(tmp_path: Path) -> None:
    # 中文说明
    # 如果 Study 已明确指定所服务的笔记本，备用来源不能覆盖它。
    #
    # 这是上一测试的反面。若没有它，无条件采用来源字段的实现也能通过上一测试，却会悄悄改写每一本显式声明笔记本所写记录的名称。
    """The fallback must not overwrite a Study that was told which notebook it serves.

    The negative half of the test above: without it, a fallback that took the provenance field
    unconditionally would pass that test just as well while silently renaming every row a
    declaring notebook writes.
    """
    release = _seed_release(tmp_path)
    study = open_study(
        "etfs",
        execution_tier=ExecutionTier.PREVIEW,
        workspace=tmp_path / "ws",
        release_root=release,
        entry_point="06_linear",
    )

    training = _register_one(study, runtime_provenance={"notebook_path": "07_gbm"})
    assert _recorded_entry_point(training) == "06_linear"


def test_neither_half_declared_still_registers_a_row(tmp_path: Path) -> None:
    # 中文说明
    # 重建留出期不是运行某本笔记本，不能给它误标名称。
    #
    # 若调用方没有给出笔记本，`_runtime_provenance` 将完全省略 `notebook_path`；错误名称比没有名称更糟。备用路径应保留此行为，不能随意取另一字符串补上。
    """A holdout reconstruction is not a notebook run, and must not acquire a wrong name.

    `_runtime_provenance` omits `notebook_path` entirely when its caller names no notebook, for
    the stated reason that a wrong notebook name is worse than an absent one. The fallback has to
    preserve that rather than reaching for some other string.
    """
    release = _seed_release(tmp_path)
    study = open_study(
        "etfs",
        execution_tier=ExecutionTier.PREVIEW,
        workspace=tmp_path / "ws",
        release_root=release,
    )

    training = _register_one(study, runtime_provenance={"entry_point": "case_studies.utils.linear"})
    assert _recorded_entry_point(training) is None


def test_open_study_says_it_read_inputs_in_place(tmp_path: Path, capsys) -> None:
    # 中文说明
    # `open_study` 会走两条分支中的一条，过去没有记录实际走了哪一条。
    #
    # 维护者工作树通过符号链接将生成目录指向共享产物，因此会就地读取输入。CI 检出目录使用普通目录，因此会采用工作区。所走的分支取决于检出目录的结构，调用方无法选择。于是，同一本笔记本在两种环境下报告的输入不同，日志中却没有任何信息能区分这两种情况。
    """`open_study` takes one of two branches and used to say nothing about which.

    A maintainer worktree symlinks its generated directories to shared artifacts, so it reads
    inputs in place; a CI checkout has real directories and adopts the workspace. Which branch
    ran is decided by the checkout, not by the caller, so the same notebook reports different
    inputs on the two with nothing in the log telling them apart.
    """
    release, _ = _seed_regeneration_release(tmp_path)
    generated = release / "case_studies" / "etfs"
    assert all((generated / name).is_symlink() for name in ("features", "labels", "run_log")), (
        "fixture must exercise the symlink branch"
    )
    capsys.readouterr()

    open_study(
        "etfs",
        execution_tier=ExecutionTier.PREVIEW,
        workspace=tmp_path / "ws",
        release_root=release,
    )

    reported = capsys.readouterr().out
    assert "open_study(etfs)" in reported
    assert "symlinks - reading inputs in place" in reported
    assert str(generated) in reported


def test_open_study_says_the_workspace_is_the_root(tmp_path: Path, capsys) -> None:
    # 中文说明
    # 另一条分支由 CI 使用，本机这些工作树都不覆盖它。
    """The other branch, which is the one CI takes and the one no worktree here exercises."""
    release = _seed_release(tmp_path)
    generated = release / "case_studies" / "etfs"
    assert not any((generated / name).is_symlink() for name in ("features", "labels", "run_log")), (
        "fixture must exercise the regular-directory branch"
    )
    capsys.readouterr()

    open_study(
        "etfs",
        execution_tier=ExecutionTier.PREVIEW,
        workspace=tmp_path / "ws",
        release_root=release,
    )

    reported = capsys.readouterr().out
    assert "open_study(etfs)" in reported
    assert "real directories - the workspace is the study root" in reported


def test_a_second_study_previewing_into_one_workspace_repoints_the_input_links(
    tmp_path: Path,
) -> None:
    # 中文说明
    # 两个研究对象依次使用同一工作区时，第二个不得继承第一个的输入。
    #
    # `activate` 将 `labels` 和 `features` 链接到 `<workspace>/.preview/<case>/`，使预览能够读取真实输入，同时只向工作区写入。链接应指向当前激活的研究对象的输入。当输入目录不同的第二个研究对象在同一工作区激活时，链接必须随之更新。保留旧链接比直接报错更糟，因为预览会以当前研究的名义读取上一个研究的标签。
    #
    # 这个问题曾随版本发布。`_ensure_input_link` 遇到指向其他位置的链接就会拒绝继续，而在它下面十行，`_ensure_config_link` 遇到 `config` 的同一问题却会修复链接。两个函数对同一种情况采取了不同做法，其中拒绝继续的做法是错的。
    #
    # 这个问题从未在 CI 中暴露，其原因值得记住。普通克隆中的生成目录都是普通目录，因此所有研究对象都走同一分支，解析到相同的输入。只有在维护者工作树中，`labels`、`features` 和 `run_log` 才是指向共享数据的符号链接，两个研究对象才会走到输入不同的分支。在这种环境下，故障取决于运行顺序：笔记本单独运行会通过，在同一会话中接着前一本运行就会失败。
    """Two studies, one workspace, in sequence: the second must not inherit the first's inputs.

    `activate` links `labels` and `features` into `<workspace>/.preview/<case>/` so a preview
    reads real inputs while writing only to the workspace. The link belongs to whichever study
    is active. When a second study with different input directories activates into the same
    workspace, the link has to follow it: leaving it is worse than any error, because the
    preview would then read the previous study's labels under the current study's name.

    This is the case that shipped. `_ensure_input_link` refused a link resolving elsewhere while
    `_ensure_config_link`, ten lines below, repaired exactly that situation for `config`. Two
    functions handling one situation two ways, and the refusal is the wrong half.

    It never surfaced in CI, which is the part worth keeping: a plain clone has regular
    generated directories, so every study routes through the same branch and resolves the same
    inputs. Only a maintainer worktree, whose `labels`/`features`/`run_log` are symlinks into
    shared data, reaches the branch where two studies disagree - and there the failure is
    ordered, so a notebook passes alone and fails after its predecessor in the same session.
    """
    first_release, _ = _seed_regeneration_release(tmp_path / "first")
    second_release, _ = _seed_regeneration_release(tmp_path / "second")
    workspace = tmp_path / "workspace"

    first = open_study(
        "etfs",
        execution_tier=ExecutionTier.PREVIEW,
        workspace=workspace,
        release_root=first_release,
    )
    first_labels = (first.root / "labels").resolve(strict=True)

    second = open_study(
        "etfs",
        execution_tier=ExecutionTier.PREVIEW,
        workspace=workspace,
        release_root=second_release,
    )
    second_labels = (second.root / "labels").resolve(strict=True)

    assert first_labels != second_labels, "fixture must give the two studies different inputs"

    link = workspace / ".preview" / "etfs" / "labels"
    assert link.is_symlink()
    assert link.resolve(strict=True) == second_labels


class TestTheSingleRootReadOnlyForm:
    # 中文说明
    # 分析笔记本使用不会激活环境的 `Study.at` 形式。
    #
    # 只读笔记本没有待写入结果需要定位，而取得 `Study` 的其他方式最终都会执行 `activate()`。它在整个进程中改写 `ML4T_OUTPUT_DIR`，清除以该变量为键的缓存，后续 `get_case_study_dir` 会回答另一个目录。预览层该目录是 `.preview/<case>`，`activate()` 会在此建立空登记库。因此相关故障不会表现为崩溃，而是空比较仍报告成功。
    """`Study.at`, the form an analysis notebook uses because it must not activate.

    A notebook that only reads has no writes to place, and every other way into a `Study` ends
    in `activate()`: it rewrites `ML4T_OUTPUT_DIR` for the whole process and clears the caches
    keyed on it, so every later `get_case_study_dir` answers for a different directory than the
    one the notebook resolved. On the preview tier that directory is `.preview/<case>`, whose
    registry `activate()` creates empty - which is why the failure this form prevents is not a
    crash but a comparison that reports on nothing and calls it success.
    """

    def test_it_does_not_move_the_active_output_root(self, tmp_path: Path) -> None:
        # 中文说明
        # 下面从两个方向断言笔记本依赖的性质。
        """The property the notebooks depend on, asserted in both directions."""
        release = _seed_release(tmp_path)
        case_dir = release / "case_studies" / "etfs"

        os.environ["ML4T_OUTPUT_DIR"] = str(tmp_path / "chosen")
        Study.at(case_dir, case_study="etfs")
        assert os.environ["ML4T_OUTPUT_DIR"] == str(tmp_path / "chosen")

        os.environ.pop("ML4T_OUTPUT_DIR", None)
        Study.at(case_dir, case_study="etfs")
        assert "ML4T_OUTPUT_DIR" not in os.environ

    def test_activating_it_points_the_path_helpers_at_its_own_root(self, tmp_path: Path) -> None:
        # 中文说明
        # `Study.at` 自身不激活，但它返回的对象可能激活。
        #
        # `LabelCatalog.get` 解析产物前调用 `study.activate(tier)`，所以只读研究对象仍会进入 `activate()`。该分支过去会移除 `ML4T_OUTPUT_DIR`；环境变量缺失后，`get_case_study_dir` 回退到仓库自身的 `case_studies/`。进程余下的查询便改在仓库查找。若此前重定向了输出，仓库不会有这些产物，错误表面看起来像标签缺失。
        """`Study.at` never activates, but the things it hands out do.

        `LabelCatalog.get` calls `study.activate(tier)` before resolving the artifact, so a
        read-only study does reach `activate()`. That branch used to pop `ML4T_OUTPUT_DIR`,
        and `get_case_study_dir` falls back to the repo's own `case_studies/` when the
        variable is absent - so every later lookup answered for the repo instead of the
        directory the notebook resolved, for the rest of the process. Under a redirected
        output root the repo holds none of these artifacts and the failure reads as a
        missing label rather than as a moved root.
        """
        release = _seed_release(tmp_path)
        case_dir = release / "case_studies" / "etfs"
        os.environ["ML4T_OUTPUT_DIR"] = str(tmp_path / "elsewhere")

        study = Study.at(case_dir, case_study="etfs")
        assert study.activate() == case_dir.resolve()

        from utils.paths import get_case_study_dir

        assert get_case_study_dir("etfs", create=False) == case_dir.resolve()

    def test_both_roots_are_the_directory_it_was_given(self, tmp_path: Path) -> None:
        # 中文说明
        # `OfficialPopulation.one` 读取 `root`；`Result.open` 读取 `release_case_root`。
        #
        # 二者必须为同一目录，否则笔记本会从一个登记库解析集合，又从另一个登记库加载其成员产物。
        """`OfficialPopulation.one` reads `root`; `Result.open` reads `release_case_root`.

        They have to be the same directory, or the notebook resolves a population from one
        registry and loads its members' artifacts from another.
        """
        release = _seed_release(tmp_path)
        case_dir = release / "case_studies" / "etfs"

        study = Study.at(case_dir, case_study="etfs")

        assert study.root == case_dir.resolve()
        assert study.release_case_root == case_dir.resolve()
        assert study.read_only
        assert study.output_root is None

    def test_it_reads_the_root_it_is_given_and_not_the_repo_checkout(self, tmp_path: Path) -> None:
        # 中文说明
        # `release_root` 仍返回仓库位置，因此来源追溯继续有效。
        #
        # 夹具或输出树可以提供与 `<repo>/case_studies/<name>` 不同的目录，无法由 `release_root` 推导，因此这种用法显式传递案例目录。
        """`release_root` still answers for the repo, so provenance lookups keep working.

        The directory a fixture or an output tree hands over is not `<repo>/case_studies/<name>`
        and cannot be derived from `release_root`, which is the whole reason this form carries
        the case directory explicitly rather than deriving it.
        """
        release = _seed_release(tmp_path)
        case_dir = release / "case_studies" / "etfs"

        study = Study.at(case_dir, case_study="etfs")

        assert study.release_case_root != study.release_root / "case_studies" / "etfs"
        assert study.release_case_root == case_dir.resolve()

    def test_the_case_study_name_defaults_to_the_directory_name(self, tmp_path: Path) -> None:
        release = _seed_release(tmp_path)
        case_dir = release / "case_studies" / "etfs"

        assert Study.at(case_dir).case_study == "etfs"


def _publish_into_release_registry(release: Path, prediction_hash: str) -> None:
    # 中文说明
    # 在发布登记库中按真实存储格式写入一组已发布预测。
    """One published prediction in a released registry, written as the registry stores it."""
    case_dir = release / "case_studies" / "etfs"
    _open_registry(case_dir).close()
    # 必须关闭写入连接，仅提交还不够。登记库使用 WAL，发布根目录以 `immutable=1` 读取，SQLite 将因此跳过 WAL 恢复。若行仍留在日志里、尚未写回数据库主文件，本测试要检查的读取看不到它，测试反而可能无意义地通过。
    db = sqlite3.connect(case_dir / "run_log" / "registry.db")
    try:
        db.execute(
            "INSERT INTO training_runs (training_hash, identity_version, execution_tier, family, "
            "label, config_name, spec_json, started_at, created_at) "
            "VALUES ('t-published', 2, 'canonical', 'linear', 'fwd_ret_1d', 'ridge', '{}', "
            "'2026-09-01T00:00:00', '2026-09-01T00:00:00')"
        )
        db.execute(
            "INSERT INTO prediction_sets (prediction_hash, training_hash, split, created_at) "
            f"VALUES ('{prediction_hash}', 't-published', 'validation', '2026-09-01T00:00:00')"
        )
        db.commit()
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        db.close()


def test_the_release_root_defaults_to_the_repository(monkeypatch) -> None:
    # 中文说明
    # 未设置环境变量时，不重定向位置：读者与正式运行都读取所在的检出目录。
    """Unset, nothing moves: a reader and a production run read the checkout they are in."""
    monkeypatch.delenv("ML4T_RELEASE_ROOT", raising=False)
    from case_studies.research.workspace import default_release_root
    from utils.paths import REPO_ROOT as repo_root

    assert default_release_root() == repo_root


def test_the_environment_names_the_release_root_a_study_reads(tmp_path: Path, monkeypatch) -> None:
    # 中文说明
    # 这是让测试框架独立于本机环境的隔离修复的一部分。
    #
    # `open_study` 通过 REPO_ROOT 解析正式读取，其 `case_studies/<cs>/run_log` 在维护者工作树中是通向发布登记库的符号链接，在 CI 运行机上却不存在。叠加正式结果本身符合约定；导致本地与 CI 看到不同行的是未指定根目录时会选中哪棵发布树。
    """The half of the isolation fix that makes a harness run hermetic.

    `open_study` resolved canonical reads through REPO_ROOT, whose
    `case_studies/<cs>/run_log` is a symlink into the published registry in every
    maintainer worktree and does not exist on any CI runner. The overlay itself is the
    contract and is not in question; which released tree an unqualified caller gets is
    what made a local run and a CI run read different rows.
    """
    release = _seed_release(tmp_path)
    _publish_into_release_registry(release, "published-1")
    monkeypatch.setenv("ML4T_RELEASE_ROOT", str(release))

    study = Study.open("etfs", workspace=tmp_path / "workspace")

    assert study.release_root == release
    assert study.predictions.table()["prediction_hash"].to_list() == ["published-1"]


def test_a_named_release_root_still_wins_over_the_environment(tmp_path: Path, monkeypatch) -> None:
    # 中文说明
    # 否则，即使调用方已经指定了自己的根目录，该环境变量也会在没有提示的情况下将它重定向到别处。
    #
    # 过去显式传入 `release_root=REPO_ROOT` 的各个 research_workflow 现在都依赖默认解析，因此必须明确写出根目录的优先顺序，不能只靠默认假设。
    """Otherwise the variable would silently redirect a caller that named its own root.

    Every research_workflow that used to pass `release_root=REPO_ROOT` explicitly now
    relies on the default, so the precedence has to be stated rather than assumed.
    """
    named = _seed_release(tmp_path)
    _publish_into_release_registry(named, "from-the-argument")
    other = _seed_release(tmp_path / "elsewhere")
    _publish_into_release_registry(other, "from-the-environment")
    monkeypatch.setenv("ML4T_RELEASE_ROOT", str(other))

    study = Study.open("etfs", workspace=tmp_path / "workspace", release_root=named)

    assert study.release_root == named
    assert study.predictions.table()["prediction_hash"].to_list() == ["from-the-argument"]


def test_a_checkout_shaped_release_root_carries_no_run_log(tmp_path: Path) -> None:
    # 中文说明
    # 测试框架构建什么，以及它如何与本机数据隔离。
    #
    # 它只镜像 `config/` 与受版本控制的顶层文件。尤其不能包含 `run_log`：维护者工作树将该目录链接到 `~/ml4t/artifacts`，CI 克隆根本没有此目录。也不复制 `features`、`labels`，使 `_release_manifest_digest` 无须遍历未被请求的产物树。
    """What the harness builds, and the property that makes it hermetic.

    It mirrors `config/` and the tracked top-level files and stops there. No `run_log`
    is the point - that is the directory a maintainer worktree symlinks into
    `~/ml4t/artifacts` and a CI checkout does not have at all - and no `features` or
    `labels`, so `_release_manifest_digest` does not walk an artifact tree it is never
    asked about.
    """
    from tests.conftest import _checkout_shaped_release_root

    release = _checkout_shaped_release_root(tmp_path / "out")

    case_dir = release / "case_studies" / "etfs"
    assert (case_dir / "config").is_dir()
    for generated in ("run_log", "features", "labels"):
        assert not (case_dir / generated).exists(), (
            f"{generated} must not be reachable through the harness release root, or the "
            "harness reads the machine's published state again"
        )
    assert (release / "case_studies" / "config").is_dir()


def test_a_bare_label_read_keeps_the_tier_the_study_was_opened_at(
    tmp_path: Path, monkeypatch
) -> None:
    # 中文说明
    # `labels.get(name)` 不得在正式执行层级重新激活研究对象。
    #
    # `LabelCatalog.get` 过去将 `execution_tier` 默认为 CANONICAL，并将其直接传给 `Study.activate`。这样一来，调用方只要没有指定层级，就会在没有提示的情况下撤销笔记本调用 `open_study` 时完成的预览激活。按正式层级激活会跳过 `.preview` 这一段路径，也不会将 `labels/` 和 `features/` 链接到预览案例目录。结果，标签被解析到没有任何程序会写入的 `<workspace>/<case_study>/labels/<name>.parquet`，运行随即中止，误报所需产物缺失。
    #
    # 测试对实际解析出的路径作断言，因为两种情况下返回的引用都相同，出错的是路径。
    """`labels.get(name)` must not re-activate the study at canonical.

    `LabelCatalog.get` used to default `execution_tier` to CANONICAL and pass it straight to
    `Study.activate`, so a caller who did not name a tier silently undid the preview activation
    the notebook performed when it called `open_study`. A canonical activation skips the
    `.preview` path segment and skips linking `labels/` and `features/` into the preview case
    directory, so the label resolved to `<workspace>/<case_study>/labels/<name>.parquet` -
    a path nothing writes - and the run died claiming the artifact was missing.

    Asserted through the resolved path rather than through the returned ref, because the ref is
    identical either way and the path is the thing that was wrong.
    """
    release = _seed_release(tmp_path)
    case_dir = release / "case_studies" / "etfs"
    artifacts = tmp_path / "artifacts" / "labels"
    artifacts.mkdir(parents=True)
    pl.DataFrame(
        {
            "symbol": ["SPY", "SPY"],
            "timestamp": [datetime(2024, 1, 2), datetime(2024, 1, 3)],
            "fwd_ret_21d": [0.01, -0.02],
        }
    ).write_parquet(artifacts / "fwd_ret_21d.parquet")
    # 构造维护者工作树的目录形态，open_study 在此会原地读取输入。
    (case_dir / "labels").symlink_to(artifacts, target_is_directory=True)

    workspace = tmp_path / "workspace"
    study = open_study("etfs", execution_tier="preview", workspace=workspace, release_root=release)

    resolved = study.labels.get("fwd_ret_21d").path

    assert resolved.is_file(), f"a bare read resolved to a path nothing writes: {resolved}"
    assert ".preview" in resolved.parts, f"a bare read left the preview tier: {resolved}"
    # 显式指定层级也应找到同一产物，以确认默认设置没有引入另一套行为。
    assert study.labels.get("fwd_ret_21d", execution_tier="preview").path == resolved


def test_relative_preview_workspace_lands_outside_the_repository(
    tmp_path: Path, monkeypatch
) -> None:
    # 中文说明
    # 仅传入工作区名称过去会相对于调用方当前目录解析，而该目录往往是仓库根目录。
    #
    # 笔记本从仓库根目录运行，因此 `WORKSPACE=smoke-1045` 曾在那里生成 `config` 符号链接、`.preview/` 目录树与 268K 的登记库，全部进入 `git status` 的视野。如今相对名称以声明的预览根目录为基准，因此无需依赖 `.gitignore` 遮蔽这些文件。
    """A bare workspace name used to resolve against the caller's cwd, which is the repo root.

    Notebooks run from the repo root, so `WORKSPACE=smoke-1045` put a `config` symlink, a
    `.preview/` tree and a 268K registry there, and `git status` offered all of it.
    A relative name now resolves against a declared preview root
    instead, so nothing in `.gitignore` is load-bearing for it.
    """
    from utils.paths import REPO_ROOT as repo_root

    release = _seed_release(tmp_path)
    preview_root = tmp_path / "preview-root"
    monkeypatch.setenv("ML4T_PREVIEW_ROOT", str(preview_root))
    monkeypatch.chdir(repo_root)

    study = open_study(
        "etfs",
        execution_tier=ExecutionTier.PREVIEW,
        workspace="smoke-1045",
        release_root=release,
    )

    assert study.output_root == (preview_root / "smoke-1045").resolve()
    assert not (repo_root / "smoke-1045").exists(), (
        "a relative workspace must not create anything in the checkout"
    )


def test_absolute_preview_workspace_is_taken_as_given(tmp_path: Path, monkeypatch) -> None:
    # 中文说明
    # 驱动程序传入绝对路径（`smoke-chain.sh` 默认使用产物存储区）。
    #
    # 若把绝对路径也重定向到预览根目录，会移动所有现有冒烟测试工作区。因此绝对路径完全遵从调用方指定的位置。
    """The drivers pass absolute paths (`smoke-chain.sh` defaults to the artifact store).

    Redirecting those under the preview root would move every existing smoke workspace, so an
    absolute path stays exactly where the caller put it.
    """
    release = _seed_release(tmp_path)
    monkeypatch.setenv("ML4T_PREVIEW_ROOT", str(tmp_path / "unused-root"))
    declared = tmp_path / "explicit" / "ws"

    study = open_study(
        "etfs",
        execution_tier=ExecutionTier.PREVIEW,
        workspace=declared,
        release_root=release,
    )

    assert study.output_root == declared.resolve()


def test_regeneration_refuses_the_default_release_root_under_a_test_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 中文说明
    # 测试不得通过原地读取路径接触发布登记库。
    #
    # `Study.regenerate` 会沿生成产物的符号链接写入，因此在维护者工作树中，它写的是 `~/ml4t/artifacts/case_studies/<cs>/run_log/registry.db`。2026-08-16 对 `fx_pairs` 13–16 的测试就曾向发布登记库写入 269 项 `backtest_runs`、13 项 `official_populations` 及一个候选集合，其中一个集合在未完整时即冻结于不可变名称下。
    #
    # 真正用来区分路径的是默认 `release_root`。不能单凭是否在 pytest 中判断；上述三条测试提供各自预置的发布树，本应继续有效。下面断言的后半部分验证这一点。
    """A test must not reach the published registry through the in-place path.

    `Study.regenerate` writes through the generated-artifact symlinks, so in a maintainer
    worktree it writes `~/ml4t/artifacts/case_studies/<cs>/run_log/registry.db`. A test run of
    `fx_pairs` 13-16 did exactly that on 2026-08-16: 269 `backtest_runs`, 13
    `official_populations` and a candidate set into the published registry, one of them frozen
    incomplete under an immutable name.

    The discriminator is the default `release_root`, not pytest alone - the three tests above
    seed their own release tree and pass it, and they must keep working, which is what the
    second half of this asserts.
    """
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_regeneration_refuses::call")
    with pytest.raises(PermissionError, match="canonical in-place regeneration is refused"):
        Study.regenerate("etfs")

    # 通过笔记本实际使用的入口检验。`open_study` 在调用 `Study.regenerate` 前就解析了默认发布根目录，因此只检查调用者是否显式传入根目录，在这个入口无法发挥作用，尽管在另一调用点看似正确。第一版保护逻辑正有这一问题，只有本断言能检出。
    with pytest.raises(PermissionError, match="canonical in-place regeneration is refused"):
        open_study("etfs")
