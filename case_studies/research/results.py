from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from case_studies.utils.registry import register_prediction_set, register_training_run
from case_studies.utils.registry.specs import (
    IDENTITY_VERSION,
    SUPPORTED_IDENTITY_VERSIONS,
)

from .contracts import ExecutionTier

# 校验摘要要从磁盘读取产物，而程序经常会遍历整个总体，逐个判断结果是否 `complete`。CandidateSet.members 和 OfficialPopulation 都会复查每个成员，且 members 是一个属性。如果不缓存校验结果，每次访问都要为每个成员重读两份 parquet 文件。已发布的产物不可变，缓存键还包括文件大小和精确到纳秒的修改时间，因此文件若被替换，就不会命中旧缓存。
_VERIFIED_ARTIFACT_DIGESTS: dict[tuple[str, int, int], str] = {}


def _verified_digest(path: Path, load, digest_fn=None) -> str:
    from case_studies.utils.artifact_digest import value_digest

    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    digest = _VERIFIED_ARTIFACT_DIGESTS.get(key)
    if digest is None:
        digest = (digest_fn or value_digest)(load())
        _VERIFIED_ARTIFACT_DIGESTS[key] = digest
    return digest


if TYPE_CHECKING:
    from .workspace import Study


def _record(db: sqlite3.Connection, query: str, params: tuple) -> dict[str, Any] | None:
    cursor = db.execute(query, params)
    row = cursor.fetchone()
    if row is None:
        return None
    return dict(zip((column[0] for column in cursor.description), row, strict=True))


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}


def _training_identity_projection(db: sqlite3.Connection, alias: str = "") -> str:
    columns = _columns(db, "training_runs")
    prefix = f"{alias}." if alias else ""
    identity = (
        f"{prefix}identity_version AS identity_version"
        if "identity_version" in columns
        else "NULL AS identity_version"
    )
    tier = (
        f"{prefix}execution_tier AS execution_tier"
        if "execution_tier" in columns
        else "NULL AS execution_tier"
    )
    return f"{identity}, {tier}"


def _stored_source(
    db: sqlite3.Connection,
    result_hash: str,
    result_kind: str,
    default: str,
) -> tuple[str, Path | None]:
    tables = {
        row[0]
        for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    }
    if "overlay_references" not in tables:
        return default, None
    row = db.execute(
        "SELECT source_root FROM overlay_references WHERE result_hash = ? AND result_kind = ?",
        (result_hash, result_kind),
    ).fetchone()
    return ("released", Path(row[0]).resolve()) if row is not None else (default, None)


# 这里列出 :meth:`Result.protocol` 中允许因收益预测跨度而改变的字段。其余字段，即 `split` 和 `execution_tier`，在同一组待比较结果中必须一致。一个成员只要在其中任何一项上不符，候选集就会拒绝它。这份清单取决于 `protocol` 的返回内容，与具体案例无关，因此放在该方法旁边。跨预测跨度做比较的案例可以直接将这份清单声明为 `comparable_fields`，无须自留一份副本。
HORIZON_DEPENDENT_PROTOCOL_FIELDS: tuple[str, ...] = (
    "cv",
    "feature_artifacts",
    "label_artifact",
)


@dataclass(frozen=True)
class Result:
    study: Study
    hash: str
    kind: str
    execution_tier: str
    identity_version: int | None
    origin: str = "workspace"
    source_root: Path | None = None

    @classmethod
    def open(
        cls,
        study: Study,
        result_hash: str,
        *,
        include_preview: bool = False,
    ) -> Result:
        roots = []
        if not study.read_only:
            roots.append((study.root, ExecutionTier.CANONICAL.value, "workspace"))
        roots.append((study.release_case_root, ExecutionTier.CANONICAL.value, "released"))
        if include_preview and not study.read_only and study.output_root is not None:
            roots.append(
                (
                    study.output_root / ".preview" / study.case_study,
                    ExecutionTier.PREVIEW.value,
                    "workspace",
                )
            )
        for root, namespace, origin in roots:
            db_path = root / "run_log" / "registry.db"
            if not db_path.exists():
                continue
            with closing(sqlite3.connect(db_path)) as db:
                tables = {
                    row[0]
                    for row in db.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                if "training_runs" not in tables:
                    continue
                identity_projection = _training_identity_projection(db)
                training = _record(
                    db,
                    f"SELECT {identity_projection} FROM training_runs WHERE training_hash = ?",
                    (result_hash,),
                )
                if training is not None:
                    tier = training["execution_tier"] or namespace
                    result_origin, source_root = _stored_source(db, result_hash, "training", origin)
                    return TrainingResult(
                        study,
                        result_hash,
                        "training",
                        tier,
                        training["identity_version"],
                        result_origin,
                        source_root,
                    )
                prediction = None
                if "prediction_sets" in tables:
                    identity_projection = _training_identity_projection(db, "t")
                    prediction = _record(
                        db,
                        f"""
                        SELECT {identity_projection}
                        FROM prediction_sets p
                        JOIN training_runs t ON t.training_hash = p.training_hash
                        WHERE p.prediction_hash = ?
                        """,
                        (result_hash,),
                    )
                if prediction is not None:
                    tier = prediction["execution_tier"] or namespace
                    result_origin, source_root = _stored_source(
                        db, result_hash, "prediction", origin
                    )
                    return PredictionResult(
                        study,
                        result_hash,
                        "prediction",
                        tier,
                        prediction["identity_version"],
                        result_origin,
                        source_root,
                    )
                backtest = None
                if {"prediction_sets", "backtest_runs"} <= tables:
                    identity_projection = _training_identity_projection(db, "t")
                    backtest = _record(
                        db,
                        f"""
                        SELECT {identity_projection}
                        FROM backtest_runs b
                        JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash
                        JOIN training_runs t ON t.training_hash = p.training_hash
                        WHERE b.backtest_hash = ?
                        """,
                        (result_hash,),
                    )
                if backtest is not None:
                    tier = backtest["execution_tier"] or namespace
                    return BacktestResult(
                        study,
                        result_hash,
                        "backtest",
                        tier,
                        backtest["identity_version"],
                        origin,
                    )
        # 因果哈希对应同一个注册库文件里的一条真实记录。如果报告“未知”，就会误导读者继续查找一项其实近在眼前的运行。`Result` 表示训练、预测和回测。因果运行由 `register_causal_run` 登记在 `causal_runs` 中，并通过 `case_studies.research.causal.CausalResult` 读取。之所以单独建模，是因为因果标识没有可依附的训练哈希。这个检查只在原本将以未找到结束时进行，正常找到结果的路径无需承担额外成本。
        for root, _namespace, _origin in roots:
            db_path = root / "run_log" / "registry.db"
            if not db_path.exists():
                continue
            with closing(sqlite3.connect(db_path)) as db:
                has_table = db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'causal_runs'"
                ).fetchone()
                if has_table is None:
                    continue
                row = db.execute(
                    "SELECT 1 FROM causal_runs WHERE causal_hash = ?", (result_hash,)
                ).fetchone()
            if row is not None:
                raise KeyError(
                    f"{result_hash!r} is a causal run in {db_path}, which Result does not "
                    "model. Read it with case_studies.research.causal.CausalResult.open("
                    "study, causal_hash), and note that migrate_equivalent_training_identity "
                    "does not reach causal rows - a causal re-run refits rather than migrates."
                )
        raise KeyError(f"Unknown result hash {result_hash!r}")

    @property
    def root(self) -> Path:
        if self.source_root is not None:
            return self.source_root
        if self.origin == "released":
            return self.study.release_case_root
        return self.study.storage_root(self.execution_tier)

    @property
    def complete(self) -> bool:
        # 中文说明
        # 判断这项结果是否完整，即注册库记录、规格和产物是否彼此吻合。
        #
        # 所有调用共用这一个判断入口。`completeness` 回答的是同一个问题，并在结果不完整时说明原因，便于调用方报告哪一个成员在哪一方面不合格。各子类覆盖的都是 `completeness`，而不是本方法。
        """Whether this result is whole: registry rows, spec, and artifacts all agree.

        The one predicate. `completeness` answers the same question and says why not,
        which is what a caller needs in order to report which member failed and in what
        sense. Every subclass overrides `completeness`, never this.
        """
        return self.completeness() is None

    def completeness(self) -> str | None:
        # 中文说明
        # 完整时返回 None，否则用一行文字说明缺了什么，或哪些内容不一致。
        """None when complete, otherwise one line naming what is missing or disagrees."""
        return f"{self.kind} {self.hash} has no completeness rule"

    def registry_record(self) -> dict[str, Any]:
        table, key = {
            "training": ("training_runs", "training_hash"),
            "prediction": ("prediction_sets", "prediction_hash"),
            "backtest": ("backtest_runs", "backtest_hash"),
        }[self.kind]
        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            record = _record(db, f"SELECT * FROM {table} WHERE {key} = ?", (self.hash,))
        assert record is not None
        return record

    def spec(self) -> dict[str, Any]:
        record = self.registry_record()
        if self.kind == "prediction":
            return {
                "training_hash": record["training_hash"],
                "checkpoint_kind": record["checkpoint_kind"],
                "checkpoint_value": record["checkpoint_value"],
                "split": record["split"],
            }
        return json.loads(record.get("spec_json") or "{}")

    def artifacts(self) -> tuple[Path, ...]:
        directory = (
            self.root
            / "run_log"
            / {
                "training": "training",
                "prediction": "predictions",
                "backtest": "backtest",
            }[self.kind]
            / self.hash
        )
        if not directory.exists():
            return ()
        return tuple(sorted(path for path in directory.rglob("*") if path.is_file()))

    def lineage(self) -> dict[str, Any]:
        if self.kind == "training":
            return {"training_hash": self.hash, "training_spec": self.spec()}
        record = self.registry_record()
        if self.kind == "prediction":
            training = Result.open(
                self.study,
                record["training_hash"],
                include_preview=self.execution_tier == ExecutionTier.PREVIEW.value,
            )
            return {
                "training_hash": training.hash,
                "training_spec": training.spec(),
                "prediction_hash": self.hash,
            }
        prediction = Result.open(
            self.study,
            record["prediction_hash"],
            include_preview=self.execution_tier == ExecutionTier.PREVIEW.value,
        )
        return {
            **prediction.lineage(),
            "backtest_hash": self.hash,
            "strategy_spec": self.spec(),
        }

    def protocol(self) -> dict[str, Any]:
        lineage = self.lineage()
        training = lineage["training_spec"]
        computation = training.get("computation", training)
        split = None
        if self.kind == "prediction":
            split = self.registry_record()["split"]
        elif self.kind == "backtest":
            prediction = Result.open(
                self.study,
                self.registry_record()["prediction_hash"],
                include_preview=self.execution_tier == ExecutionTier.PREVIEW.value,
            )
            split = prediction.registry_record()["split"]
        return {
            "label_artifact": computation.get("label_artifact"),
            "feature_artifacts": computation.get("feature_artifacts"),
            "cv": computation.get("cv"),
            "split": split,
            "execution_tier": self.execution_tier,
        }


def normalized_feature_artifacts(value: Any) -> Any:
    # 中文说明
    # 将 `computation.feature_artifacts` 解释为它所列出的输入集合，无论原先采用哪种表示形式。
    #
    # 七种生成器会写入这个字段，其中六种写入的是 `mds.input_lineage["artifacts"]`，格式为 `{role: {"sha256": <hex>, "size": <int>}}`。潜因子适配器写入的却是 `case.input_data_spec["files"]`，格式为由 `{"role": ..., "sha256": "sha256:<hex>"}` 构成的列表。两者表达的是同一件事。2026-09-07，在 `etfs` 上实测了使用 `fwd_ret_21d` 的一次潜因子运行和一次线性模型运行：角色均为 financial、label、model_based，三个角色对应的 sha256 值也完全一致。差别仅在于一种写法带前缀、不附文件大小，另一种附大小、不带前缀。
    #
    # 因此，一个跨这两个模型族的候选集会因为 `feature_artifacts` 不一致而拒绝两个实际使用相同文件进行拟合的成员。此前唯一的绕过方法，是声明允许该字段不同，而这又会让本来可以有效比较的成员失去这项检查。
    #
    # 比较要回答的是两个成员是否使用了相同输入进行拟合。这取决于文件内容是否相同，与生成器如何序列化这一事实无关。因此以 `{role: <content hash>}` 为依据。省略 `size`，因为文件长度由其内容决定，不能提供 sha256 已表达的信息之外的新依据。
    #
    # 如果遇到不认识的结构，就原样返回。这样，未知形式仍要精确比较，不会悄然被判为与任何输入都相等。
    """`computation.feature_artifacts` as the set of inputs it names, whatever its shape.

     Seven producers write this field and six of them write `mds.input_lineage["artifacts"]` -
     `{role: {"sha256": <hex>, "size": <int>}}` - while the latent adapter writes
     `case.input_data_spec["files"]`, a list of `{"role": ..., "sha256": "sha256:<hex>"}`
    . The two are the same statement in different words. Measured on
     `etfs` 2026-09-07, one latent and one linear run at `fwd_ret_21d`: the same three roles -
     financial, label, model_based - carrying the same three sha256 values, rendered one way
     with a prefix and no size and the other way with a size and no prefix.

     So a candidate set spanning both families refused on `feature_artifacts` for two members
     that were fitted on identical files, and the only way past it was to declare the field
     comparable - which silences the check for the members it could legitimately compare.

     The comparison asks whether two members were fitted on the same inputs. That is a question
     about which files, by content, and not about how a producer serialized the answer, so it is
     asked over `{role: <content hash>}`. `size` is dropped because a file's length is decided
     by its content and adds nothing a sha256 has not already said.

     Anything this does not recognize is returned unchanged, so an unfamiliar shape still
     compares exactly rather than silently comparing equal to everything.
    """
    if isinstance(value, dict) and all(isinstance(item, dict) for item in value.values()):
        return {
            str(role): _content_hash(record.get("sha256")) for role, record in sorted(value.items())
        }
    if isinstance(value, list) and all(
        isinstance(item, dict) and "role" in item and "sha256" in item for item in value
    ):
        return {str(item["role"]): _content_hash(item["sha256"]) for item in value}
    return value


def _content_hash(value: Any) -> Any:
    # 中文说明
    # 不论 sha256 原先是否带有 `sha256:` 前缀，均返回不含前缀的摘要。
    """A sha256 with or without its `sha256:` prefix, as the bare digest."""
    if isinstance(value, str) and value.startswith("sha256:"):
        return value[len("sha256:") :]
    return value


@dataclass(frozen=True)
class TrainingResult(Result):
    def fitted_states(self) -> list[Any]:
        # 中文说明
        # 按分折顺序返回本次运行存储的各折拟合状态。
        #
        # 运行会写出对应模型族复现预测所需的状态，使后续不必重新拟合。不同模型族有自己的保存格式，例如线性模型运行器保存的映射包含 `model`、`preprocessor` 和 `feature_names`。这里原样返回对象，不对其重新解释，因为请求拟合状态的调用方已经知道涉及哪个模型族。这是受支持的读取方式。`run_log/training/<hash>/models/` 下的布局是实现细节；笔记本若自行打开这些文件，就是直接作出了未经注册库确认的假设。
        """The per-fold fitted state this run stored, in fold order.

        A run writes what its family needs to reproduce a prediction without refitting, and the
        shape is the family's own: the linear runner stores a mapping with `model`,
        `preprocessor` and `feature_names`. This returns those objects unchanged rather than
        interpreting them, because a caller that asks for fitted state already knows which family
        it asked about. It is the supported way to read them - the layout under
        `run_log/training/<hash>/models/` is an implementation detail, and a notebook that opens
        those files itself is asserting something the registry has not been asked to confirm.
        """
        import joblib

        models = self.root / "run_log" / "training" / self.hash / "models"
        # 要按分折编号排序。按文件名的字典顺序， fold_10 会排在 fold_2 前面，而 `us_equities_panel` 声明了十六个分折。
        paths = sorted(models.glob("fold_*.joblib"), key=lambda path: int(path.stem.split("_")[1]))
        if not paths:
            raise FileNotFoundError(
                f"training run {self.hash} stored no fitted state under {models}"
            )
        return [joblib.load(path) for path in paths]

    def completeness(self) -> str | None:
        if self.identity_version not in SUPPORTED_IDENTITY_VERSIONS:
            return f"identity_version {self.identity_version} is not supported"
        if not self.spec():
            return "the registry holds no spec for this training run"
        spec_path = self.root / "run_log" / "training" / self.hash / "spec.json"
        try:
            if json.loads(spec_path.read_text()) != self.spec():
                return f"{spec_path} disagrees with the registry spec"
        except (OSError, json.JSONDecodeError):
            return f"{spec_path} is missing or unreadable"
        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            tables = {
                row[0]
                for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            completed_attempt = (
                db.execute(
                    "SELECT 1 FROM execution_attempts "
                    "WHERE scientific_identity = ? AND status = 'completed' LIMIT 1",
                    (self.hash,),
                ).fetchone()
                if "execution_attempts" in tables
                else None
            )
            prediction_hashes = (
                [
                    row[0]
                    for row in db.execute(
                        "SELECT prediction_hash FROM prediction_sets WHERE training_hash = ?",
                        (self.hash,),
                    ).fetchall()
                ]
                if "prediction_sets" in tables
                else []
            )
        if completed_attempt is not None:
            return None
        if any(
            isinstance(
                result := Result.open(
                    self.study,
                    prediction_hash,
                    include_preview=self.execution_tier == ExecutionTier.PREVIEW.value,
                ),
                PredictionResult,
            )
            and result.complete
            for prediction_hash in prediction_hashes
        ):
            return None
        return (
            "no completed execution attempt, and none of its "
            f"{len(prediction_hashes)} prediction sets is complete"
        )


@dataclass(frozen=True)
class PredictionResult(Result):
    def coverage(self) -> dict[str, Any] | None:
        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'prediction_coverage'"
            ).fetchone()
            if exists is None:
                return None
            return _record(
                db,
                "SELECT * FROM prediction_coverage WHERE prediction_hash = ?",
                (self.hash,),
            )

    def completeness(self) -> str | None:
        coverage = self.coverage()
        prediction_file = self.root / "run_log" / "predictions" / self.hash / "predictions.parquet"
        if self.identity_version not in SUPPORTED_IDENTITY_VERSIONS:
            return f"identity_version {self.identity_version} is not supported"
        if not coverage:
            return "no prediction_coverage row"
        if coverage["status"] != "complete":
            return f"prediction_coverage.status is {coverage['status']!r}, not 'complete'"
        if not prediction_file.is_file():
            return f"{prediction_file} is missing"
        # artifact_digest 是后来加在现有表上的可空列。新增前登记的记录为 NULL，没有可供比对的值。register_prediction_set 将 NULL 解释为“旧记录，需要补填”，不会认定为冲突。完整性判断也要采用相同解释，否则只要使用旧注册库，每份预测都会被判为不完整，Lifecycle.lock 便会拒绝实际产物齐全的回测。此后新写的行都有摘要，必须按摘要核验。
        recorded_digest = coverage.get("artifact_digest")
        if recorded_digest:
            try:
                # 使用与 `register_prediction_set` 登记时相同的摘要。数据表的 `label` 列指示覆盖率检查应采用哪个声明，它不参与内容标识的计算。因此，带标签的产物应与新增该列前写出的无标签产物得到相同的摘要，两者都不会被误报为不完整。
                from case_studies.utils.artifact_digest import published_prediction_digest

                # 应使用 `pl.read_parquet`，因为登记的摘要描述的是写入方登记的原始数据表。`self.load` 会拓宽类型为 `Date` 的决策时间列，使所有模型族对外使用同一数据类型。而 `value_digest` 区分 `Date` 与 `Datetime`。如果通过 `load` 校验，相当于拿规范化后的数据表比对规范化前计算的摘要，就会将那三个模型族写出的每份产物都误报为不匹配。
                if (
                    _verified_digest(
                        prediction_file,
                        partial(pl.read_parquet, prediction_file),
                        published_prediction_digest,
                    )
                    != recorded_digest
                ):
                    return f"{prediction_file} does not match its recorded digest"
            except (OSError, ValueError, pl.exceptions.PolarsError):
                return f"{prediction_file} could not be read to verify its digest"
        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            headline = db.execute(
                "SELECT 1 FROM prediction_metrics WHERE prediction_hash = ?", (self.hash,)
            ).fetchone()
            fold_count = db.execute(
                "SELECT COUNT(*) FROM fold_metrics WHERE prediction_hash = ?", (self.hash,)
            ).fetchone()[0]
        if headline is None:
            return "no prediction_metrics row"
        if fold_count != coverage["n_folds_expected"]:
            return (
                f"{fold_count} fold_metrics rows against "
                f"{coverage['n_folds_expected']} folds expected"
            )
        return None

    def load(self):
        # 中文说明
        # 读取这份预测集的产物，并为所有模型族统一决策时间的数据类型。
        #
        # 除时间戳列外，按写入时的样子返回 parquet。gbm、linear 和 tabular_dl 写入的是 `Date`，而 deep_learning 和 latent_factors 写入的是 `Datetime(us, 'UTC')`。尽管表示的是同一批决策时刻，而且所有带时区的值都在午夜，直接以 (timestamp, symbol) 为键连接两者却得不到匹配行。因此，`_timestamps_as_utc` 在此拓宽为带时区的时间戳。若反向缩窄为日期，日内案例中的具体时刻便会悄然丢失。此转换仅用于读取。拓宽会改变 `value_digest`，所以磁盘中的产物及其所有已登记摘要都保留原貌。无论采用哪种读法，`normalize_prediction_columns` 最终为引擎生成的数据表都相同（已于 2026-09-14 在一份含 7.1M 行的 gbm 产物上核验）。
        """Read this prediction set's artifact, with one decision-time dtype for every family.

        The parquet is returned as written except for the timestamp column, which arrives on
        `Date` from gbm, linear and tabular_dl and on `Datetime(us, 'UTC')` from deep_learning
        and latent_factors - same decision times, every aware value at midnight, and a join on
        (timestamp, symbol) across the two returns nothing. `_timestamps_as_utc` widens to the
        aware form here rather than narrowing, because narrowing would silently discard the
        time of day in an intraday case study. Read-only: widening moves `value_digest`, so the
        artifact and every registered digest over it stay as they are, and
        `normalize_prediction_columns` produces the identical engine frame either way (verified
        on a 7.1M-row gbm artifact, 2026-09-14).
        """
        import polars as pl

        from case_studies.utils.registry.store import _timestamps_as_utc

        path = self.root / "run_log" / "predictions" / self.hash / "predictions.parquet"
        return _timestamps_as_utc(pl.read_parquet(path), widen_dates=True)

    def folds(self):
        # 中文说明
        # 返回为这份预测集登记的逐折指标。
        #
        # 汇总指标 `ic_mean` 是对逐折指标取的平均值。笔记本若要根据折间差异展开分析，例如考察指标在各折间变号的频率、每折指标偏离所有折均值的幅度，或横截面覆盖的标的是否随窗口向前滚动而减少，就需要取得计算该平均值所用的逐折记录。读回这些记录，便能依据已发布的产物复核这些判断。即使后续运行直接复用先前的拟合结果，也无须凭记忆还原当时的输出。
        """Return the per-fold metrics registered for this prediction set.

        The headline `ic_mean` is an average over these, so a notebook arguing from the
        spread across folds - how often the sign changes, how far the folds sit from their
        own mean, whether the cross-section narrows as the window rolls forward - needs the
        rows the average was taken over. Reading them back is what keeps such an argument
        checkable from the published artifact rather than remembered from the output of a
        fit that a later run reuses instead of repeating.
        """
        import polars as pl

        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            rows = db.execute(
                "SELECT fold_id, ic, ic_std, n_entities FROM fold_metrics "
                "WHERE prediction_hash = ? ORDER BY fold_id",
                (self.hash,),
            ).fetchall()
        return pl.DataFrame(rows, schema=["fold_id", "ic", "ic_std", "n_entities"], orient="row")


@dataclass(frozen=True)
class BacktestResult(Result):
    def completeness(self) -> str | None:
        record = self.registry_record()
        spec_path = self.root / "run_log" / "backtest" / self.hash / "spec.json"
        try:
            stored_spec = json.loads(spec_path.read_text())
        except (OSError, json.JSONDecodeError):
            return f"{spec_path} is missing or unreadable"
        stored_spec.pop("_runtime_backtest_config", None)
        if stored_spec != self.spec():
            return f"{spec_path} disagrees with the registry spec"
        prediction = Result.open(
            self.study,
            record["prediction_hash"],
            include_preview=self.execution_tier == ExecutionTier.PREVIEW.value,
        )
        if not isinstance(prediction, PredictionResult):
            return f"prediction {record['prediction_hash']} is not a registered prediction set"
        prediction_reason = prediction.completeness()
        if prediction_reason is not None:
            return f"its prediction {prediction.hash} is partial: {prediction_reason}"
        returns = self.root / "run_log" / "backtest" / self.hash / "daily_returns.parquet"
        with closing(sqlite3.connect(self.root / "run_log" / "registry.db")) as db:
            metrics = db.execute(
                "SELECT 1 FROM backtest_metrics WHERE backtest_hash = ?", (self.hash,)
            ).fetchone()
        # 与 prediction_coverage.artifact_digest 相同，凡是在新增该列前写入的 backtest_runs 记录，其 artifact_digests_json 都是 NULL。应将其理解为“没有登记可供校验的摘要”，退回到检查收益文件是否存在，以免将已有的每项回测都误报为不完整。
        recorded_digests = record.get("artifact_digests_json")
        if not recorded_digests:
            if metrics is None:
                return "no backtest_metrics row"
            if not returns.is_file():
                return f"{returns} is missing"
            return None
        try:
            artifact_digests = json.loads(recorded_digests)
        except (json.JSONDecodeError, TypeError):
            return "backtest_runs.artifact_digests_json is not readable JSON"
        if not isinstance(artifact_digests, dict):
            return "backtest_runs.artifact_digests_json is not an object"
        if "daily_returns.parquet" not in artifact_digests:
            return "backtest_runs.artifact_digests_json records no daily_returns.parquet"
        for filename, expected_digest in artifact_digests.items():
            path = returns.parent / filename
            try:
                if not path.is_file():
                    return f"{path} is missing"
                if _verified_digest(path, partial(pl.read_parquet, path)) != expected_digest:
                    return f"{path} does not match its recorded digest"
            except (OSError, ValueError, pl.exceptions.PolarsError):
                return f"{path} could not be read to verify its digest"
        if metrics is None:
            return "no backtest_metrics row"
        return None


class ResultsCatalog:
    def __init__(self, study: Study) -> None:
        self.study = study

    def register_training(
        self,
        spec: dict[str, Any],
        *,
        execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL,
        runtime_provenance: dict[str, Any] | None = None,
        started_at: str | None = None,
    ) -> TrainingResult:
        # 中文说明
        # 登记一个训练标识。``started_at`` 记录这项工作何时开始。
        #
        # 训练运行在拟合前登记，因为必须先有标识，才能在其名下写入任何内容。``elapsed_s`` 会在完成后由 :func:`record_training_cost` 补填。在这两个时刻之间，仅凭记录无从判断拟合正在运行、已经结束，还是已经卡住。有一项 nasdaq 配置在这个阶段已超过七小时。
        #
        # ``started_at`` 填补了这段信息空白。即便某行的 ``elapsed_s`` 仍为 NULL，也可以按实际经过的时间看出该配置已经运行多久，并与其他配置比较。若无起始时间，只能等结束后用 ``created_at - started_at`` 逆推耗时，过去整套记录都只能这样处理。
        #
        # 与 ``entry_point`` 一样，这个时间是**表中的一列，不属于 ``spec``**，记录它不会改变任何训练哈希。这里不得改动 ``computation``。
        """Register a training identity. ``started_at`` records when work on it began.

        A training run is registered before it is fitted, because the identity has to exist
        before anything can be written under it, and ``elapsed_s`` is filled in afterwards by
        :func:`record_training_cost`. Between those two moments - which for one nasdaq
        configuration has now been more than seven hours - the row says nothing about
        whether the fit is running, finished or wedged.

        ``started_at`` closes that. With it, a row whose ``elapsed_s`` is still NULL is
        legible: a wall clock says how long this configuration has been going, and how that
        compares to its siblings. Without it the only recoverable timing is
        ``created_at - started_at`` after the fact, which is what the whole
        corpus was once reduced to.

        Like ``entry_point``, it is a **table column and not part of ``spec``**, so recording
        it moves no training hash. Nothing here may touch ``computation``.
        """
        self.study.require_writable()
        tier = ExecutionTier(execution_tier)
        resolved = dict(spec)
        resolved.setdefault("identity_version", IDENTITY_VERSION)
        resolved.setdefault("execution_tier", tier.value)
        if (
            resolved["identity_version"] not in SUPPORTED_IDENTITY_VERSIONS
            or resolved["execution_tier"] != tier.value
        ):
            raise ValueError(
                "training spec identity version or execution tier conflicts with request"
            )
        if resolved["identity_version"] == IDENTITY_VERSION:
            from .identity import ResolvedSpec

            ResolvedSpec.from_dict(resolved)
        computation = resolved.get("computation", resolved)
        if tier is ExecutionTier.PREVIEW and not computation.get("preview_reductions"):
            raise ValueError("preview training specs must identity-cover every preview reduction")
        if tier is ExecutionTier.CANONICAL and computation.get("preview_reductions"):
            raise ValueError("canonical training specs cannot contain preview reductions")
        case_dir = self.study.activate(tier)
        training_hash = register_training_run(
            self.study.case_study,
            resolved,
            case_dir=case_dir,
            # 这是表列，不属于 `resolved`，所以记录它不会改变训练哈希。`spec_json.provenance.entry_point` 是另一个字段，指的是运行器模块（`case_studies.utils.linear`）。此处的字段记录笔记本。
            #
            # 如果 Study 没收到这一信息，就回退到请求自己的 `notebook_path`。两处声明其实讲的是同一件事：`open_study(entry_point=...)` 设置表列，`build_requests(notebook=...)` 设置来源字段。笔记本往往只声明其中之一。2026-09-12 检查了 53 份调用 `run_model_population` 的笔记本，其中 20 份声明了 `entry_point`，13 份只声明了 `notebook`，另有 20 份两者都未声明。如果没有这一回退，上述 13 份笔记本就会在写入的行中已经携带答案时，仍把该列登记为 NULL。九个生产注册库的 1160 条训练记录中，有 785 条的该列为空；只有 nasdaq100_microstructure 和 sp500_equity_option_analytics 完整，因为它们的所有笔记本都声明了 `entry_point`。
            #
            # 填充方向由 `tests/test_model_registry.py` 中记录的决定（2026-08-25）确定。迁移完成后保留下来的是表列，被移除的是 `json_extract(runtime_json, '$.notebook_path')`。因此，来源信息用于补填表列，不作反向补填。显式指定的 `entry_point` 仍优先，因为调用方刻意告诉了 Study 它服务于哪份笔记本。
            entry_point=self.study.entry_point or (runtime_provenance or {}).get("notebook_path"),
            runtime_provenance=runtime_provenance,
            # 在这里统一给出默认值。即使调用方忘了填写，记录也仍可解读。对于所有先登记后拟合的路径，“标识登记时刻”和“工作开始时刻”仅相差几秒。
            started_at=started_at or datetime.now(UTC).isoformat(),
        )
        result = Result.open(
            self.study,
            training_hash,
            include_preview=tier is ExecutionTier.PREVIEW,
        )
        assert isinstance(result, TrainingResult)
        return result

    def publish_predictions(
        self,
        training: TrainingResult,
        *,
        checkpoint_kind: str,
        checkpoint_value: int | None,
        split: str,
        predictions,
        expected_keys,
        allow_partial: bool = False,
        metrics: dict[str, float | dict] | None = None,
        task_type: str = "regression",
        class_values: list | None = None,
        eval_col: str | None = None,
        label: str | None = None,
    ) -> PredictionResult:
        self.study.require_writable()
        if training.study != self.study or training.kind != "training":
            raise ValueError("training result belongs to another study")
        tier = ExecutionTier(training.execution_tier)
        case_dir = self.study.activate(tier)
        from .cv import EligibilityManifest

        if isinstance(expected_keys, EligibilityManifest):
            expected_keys = expected_keys.eligible_keys
        prediction_hash = register_prediction_set(
            self.study.case_study,
            training.hash,
            checkpoint_kind=checkpoint_kind,
            checkpoint_value=checkpoint_value,
            split=split,
            predictions=predictions,
            expected_keys=expected_keys,
            allow_partial=allow_partial,
            metrics=metrics,
            task_type=task_type,
            class_values=class_values,
            eval_col=eval_col,
            label=label,
            case_dir=case_dir,
        )
        result = Result.open(
            self.study,
            prediction_hash,
            include_preview=tier is ExecutionTier.PREVIEW,
        )
        assert isinstance(result, PredictionResult)
        return result

    def partial_members(
        self, result_hashes, *, include_preview: bool = False
    ) -> list[tuple[str, str]]:
        # 中文说明
        # 返回 `result_hashes` 中不完整的哈希，并逐项给出原因。
        #
        # 冻结前用这里的方法把关。`table()` 的 `complete` 列只从注册库推导：它确认标识为当前版本、覆盖记录说明结果完整、指标行齐全、折数匹配，并且产物文件存在。`Result.complete` 除了核验这些条件，还会读取磁盘，将 spec.json 与注册库规格核对，并将每一项已登记的产物摘要与实际文件比对。若是回测，它也会对所用预测执行同样的核验。因此该列只是必要条件。笔记本若只看该列，检查虽能通过，几格之后 `CandidateSet.create` 却可能拒绝同一批记录。
        #
        # 此处读取磁盘不会增加总成本，因为不久之后冻结时本就要读取同一批文件，而 `_VERIFIED_ARTIFACT_DIGESTS` 会缓存各项校验结果。好处在于可以在还能点明问题记录的单元格中直接报错。
        """The hashes among `result_hashes` that are not whole, each with its reason.

        Guard a freeze with this, not with the `complete` column that `table()` carries.
        The column is derived from the registry alone: it asserts that the identity is
        current, that coverage says complete, that the metric rows are there and the fold
        count matches, and that the artifact file exists. `Result.complete` asserts all of
        that and then reads disk - spec.json against the registry spec, every recorded
        artifact digest against the file, and, for a backtest, the same of the prediction
        it ran on. The column is therefore necessary and not sufficient, and a notebook
        guarding on it can pass and still have `CandidateSet.create` refuse the same rows
        several cells later.

        Reading disk here costs nothing extra: the freeze reads the same files moments
        later, and `_VERIFIED_ARTIFACT_DIGESTS` memoizes each one. What it buys is the
        refusal arriving in the cell that can name the rows.
        """
        partial = []
        for result_hash in result_hashes:
            result = self.open(result_hash, include_preview=include_preview)
            reason = result.completeness()
            if reason is not None:
                partial.append((result_hash, reason))
        return partial

    def open(self, result_hash: str, *, include_preview: bool | None = None) -> Result:
        # 中文说明
        # 在本研究自身的执行层级中，从其注册库解析一个哈希。
        #
        # `include_preview` 的默认值取决于研究的 `execution_tier`，并非固定为 False。所有调用方传来的哈希都取自*本项*研究的注册库。因此在预览研究中，这个哈希只存在于预览注册库。如果固定为 False，所有请求便只会到正式和已发布的注册库中查找，导致 `open_selection_field` 在实时排名中，甚至对刚刚排出的第一个成员都会抛出 KeyError。`declare_official_population` 此前已经在自己的调用点通过传入 True 绕过了问题。在这里统一决定取值，也就覆盖了尚未作此处理的其他三处。
        #
        # 对正式研究，默认值仍与原来一样是 False。即使为 True，`Result.open` 也只会在正式和已发布的根目录*之后*追加预览根目录。因此原本能在正式层级解析的哈希，仍会在正式层级解析。
        """Resolve a hash out of this study's registry, in this study's own tier.

        `include_preview` defaults to the study's `execution_tier`, not to False. Every
        caller arrives here with a hash it read out of *this* study's registry, so under a
        preview study that hash lives in the preview registry and nowhere else. A fixed
        False sent all of them to search canonical and released only, and
        `open_selection_field`'s live ranking raised KeyError on the first member it had
        just ranked. `declare_official_population` had already worked around it by passing
        True at its own call site; deciding it here covers the three that had not.

        Under a canonical study the default is False exactly as before, and even when it is
        True `Result.open` appends the preview root *after* canonical and released, so a
        hash that resolves canonically still resolves canonically.
        """
        if include_preview is None:
            include_preview = self.study.execution_tier is ExecutionTier.PREVIEW
        return Result.open(self.study, result_hash, include_preview=include_preview)
