from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import polars as pl

from case_studies.utils.artifact_digest import digest_sidecar, sidecar_path, value_digest
from utils.artifact_specs import load_label_spec, resolve_label_horizon, resolve_storage_path

from .contracts import ExecutionTier

if TYPE_CHECKING:
    from .workspace import Study


@dataclass(frozen=True)
class LabelDefinition:
    name: str
    task_type: Literal["regression", "classification"]
    horizon: str
    continuous_eval_label: str | None = None

    def __post_init__(self) -> None:
        if not self.name or any(char in self.name for char in "/\\"):
            raise ValueError("label name must be a non-empty path-safe name")
        if self.task_type not in {"regression", "classification"}:
            raise ValueError("task_type must be regression or classification")
        if not self.horizon:
            raise ValueError("label horizon is required")
        if self.task_type == "classification" and not self.continuous_eval_label:
            raise ValueError("classification labels require continuous_eval_label")


@dataclass(frozen=True)
class LabelRef:
    definition: LabelDefinition
    path: Path
    digest: str

    @property
    def name(self) -> str:
        return self.definition.name

    def load(self) -> pl.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        return pl.read_parquet(self.path)


class LabelCatalog:
    def __init__(self, study: Study) -> None:
        self.study = study

    def _path(self, name: str) -> Path:
        return self.study.root / "labels" / f"{name}.parquet"

    def list(self) -> tuple[LabelRef, ...]:
        self.study.activate()
        setup_path = self.study.root / "config" / "setup.yaml"
        names: set[str] = set()
        if setup_path.exists():
            import yaml

            setup = yaml.safe_load(setup_path.read_text()) or {}
            labels = setup.get("labels") or {}
            if labels.get("primary"):
                names.add(str(labels["primary"]))
            names.update(str(name) for name in labels.get("variants") or [])
        label_dir = self.study.root / "labels"
        if label_dir.exists():
            names.update(path.stem for path in label_dir.glob("*.parquet"))
        return tuple(self.get(name) for name in sorted(names))

    def get(
        self,
        name: str,
        *,
        execution_tier: str | ExecutionTier | None = None,
    ) -> LabelRef:
        # 默认值使用 None。`Study.activate` 收到 None 时会读取 `self.execution_tier`，这样就能继承打开研究项目时设定的级别。过去将默认值设为 CANONICAL，直接调用 `get(name)` 就会按正式级别重新激活项目，悄悄撤销调用方在笔记本开头做的预览激活。按正式级别激活还会跳过 `.preview` 路径段和 `_ensure_input_link` 调用，后者本来负责将 `labels/` 和 `features/` 链入预览案例目录。结果，标签被解析到从来没有程序写入的 `<workspace>/<case_study>/labels/<name>.parquet`，运行随即报错说找不到标签产物。实际上，它就在工作树的符号链接所指的位置，而 `open_study` 规定输入本应就地读取。
        #
        # 本类的 `list` 和 `publish` 已经直接无参调用 `activate()`，只有 `get` 会覆盖研究项目自身的级别。五处调用都依赖默认值，而且每处在前面几行都已经把EXECUTION_TIER传给 `open_study`。旧默认值由此与笔记本刚刚声明的设置相矛盾。若只修改这五处调用，下一处使用者依然可能踩中同一个问题。
        #
        # 显式传入 `ExecutionTier.CANONICAL` 的位置不受影响，包括latent_factors、deep_learning、gbm、linear 和tabular_dl中的留出钩子。它们已明确指定要使用的级别；读取已经锁定的留出集按定义就应走正式流程。
        self.study.activate(execution_tier)
        path = self._path(name)
        metadata_path = sidecar_path(path)
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            raw_definition = metadata.get("definition")
            if raw_definition:
                if not path.is_file():
                    raise FileNotFoundError(f"label sidecar has no artifact: {path}")
                actual_digest = value_digest(pl.read_parquet(path))
                if actual_digest != metadata.get("digest"):
                    raise ValueError(f"label artifact digest does not match its sidecar: {path}")
                return LabelRef(
                    definition=LabelDefinition(**raw_definition),
                    path=path,
                    digest=actual_digest,
                )

        import yaml

        setup_path = self.study.root / "config" / "setup.yaml"
        setup = yaml.safe_load(setup_path.read_text()) if setup_path.exists() else {}
        labels = (setup or {}).get("labels") or {}
        configured = {labels.get("primary"), *(labels.get("variants") or [])}
        if name not in configured:
            raise KeyError(f"Unknown label {name!r}")
        continuous = (labels.get("classification_eval_label") or {}).get(name)
        task_type = "classification" if continuous else "regression"
        definition = LabelDefinition(
            name=name,
            task_type=task_type,
            horizon=resolve_label_horizon(self.study.case_study, name, setup) or "unknown",
            continuous_eval_label=continuous,
        )
        spec = load_label_spec(self.study.case_study, name)
        path = resolve_storage_path(self.study.case_study, spec, f"labels/{name}.parquet")
        if not path.is_file():
            raise FileNotFoundError(f"label artifact is missing: {path}")
        resolved_metadata_path = sidecar_path(path)
        digest = value_digest(pl.read_parquet(path))
        if resolved_metadata_path.exists():
            metadata = json.loads(resolved_metadata_path.read_text())
            if metadata.get("digest") != digest:
                raise ValueError(f"label artifact digest does not match its sidecar: {path}")
        # 过去，缺少配套元数据文件的分支直接对文件字节取摘要。因此，即使标签值完全相同，只要换一种 Parquet 编码或改变行组大小，标签标识就会改变；有配套元数据和没有配套元数据的产物，也会对同一份数据给出不同标识。生产标签都带有配套元数据，CI 测试样本却生成于这一机制加入之前，没有这些文件。这条分支于是使 CI 和生产环境的计算结果不一致。`value_digest` 直接对标签值计算摘要，无论有没有配套元数据都得到相同结果。
        return LabelRef(definition=definition, path=path, digest=digest)

    def publish(self, definition: LabelDefinition, frame: pl.DataFrame) -> LabelRef:
        self.study.require_writable()
        self.study.activate()
        if not isinstance(frame, pl.DataFrame):
            raise TypeError("label publication requires a Polars DataFrame")
        required = {"symbol", "timestamp", definition.name}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"label artifact missing columns: {sorted(missing)}")
        if frame.select("symbol", "timestamp").null_count().row(0) != (0, 0):
            raise ValueError("label keys cannot contain nulls")
        if frame.n_unique(["symbol", "timestamp"]) != frame.height:
            raise ValueError("label keys must be unique")
        if not frame.get_column(definition.name).dtype.is_numeric():
            raise ValueError("label values must be numeric")
        if definition.task_type == "classification":
            eval_label = definition.continuous_eval_label
            assert eval_label is not None
            if eval_label not in frame.columns:
                raise ValueError(f"continuous evaluation target {eval_label!r} is missing")
            if not frame.get_column(eval_label).dtype.is_numeric():
                raise ValueError("continuous evaluation target must be numeric")

        path = self._path(definition.name)
        metadata_path = sidecar_path(path)
        record = digest_sidecar(
            frame,
            keys=("symbol", "timestamp"),
            written_by="case_studies.research.LabelCatalog.publish",
        )
        record["definition"] = asdict(definition)
        if path.exists() or metadata_path.exists():
            if path.exists() and metadata_path.exists():
                existing = json.loads(metadata_path.read_text())
                if existing == record:
                    return LabelRef(definition, path, str(record["digest"]))
            raise FileExistsError(f"immutable label artifact already exists: {path}")

        path.parent.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        parquet_tmp = path.with_name(f".{path.name}.{token}.tmp")
        metadata_tmp = metadata_path.with_name(f".{metadata_path.name}.{token}.tmp")
        try:
            frame.write_parquet(parquet_tmp)
            metadata_tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            os.replace(metadata_tmp, metadata_path)
            try:
                os.replace(parquet_tmp, path)
            except Exception:
                metadata_path.unlink(missing_ok=True)
                raise
        finally:
            parquet_tmp.unlink(missing_ok=True)
            metadata_tmp.unlink(missing_ok=True)
        return LabelRef(definition, path, str(record["digest"]))
