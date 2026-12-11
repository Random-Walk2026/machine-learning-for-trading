# 中文说明
# 为案例研究中一个阶段交给下一阶段的产物计算数据值摘要。
#
# 按内容计算摘要，使产物在写入时就能说明自身内容：
# ``<artifact>.digest.json`` 伴随文件记录写入的内容，
# 其中的 ``inputs`` 字段记录生成该产物所用各项输入产物的摘要。
#
# 这些摘要仅供记录，目前不会向下游传播。阶段 02 写出伴随文件后，
# 链条就到此为止，下游没有任何环节读取它们，因此上游数据值的变化
# 尚不会反映在任何后续产物的摘要中。另请注意，每次模型运行还会通过
# ``training_input_identity`` 单独绑定到其输入文件的字节内容。它直接对标签、
# 特征和配置文件计算哈希，无需经过伴随文件。
#
# 摘要按内容计算，而非按文件字节计算：行顺序或 Parquet 元数据的变化
# 不会影响摘要，但任何数据值的变化都会使摘要改变。
"""Value digests for the artifacts one case-study stage hands to the next.

A digest computed over content makes an artifact self-describing at the point it
is written: the ``<artifact>.digest.json`` sidecar records what was written, and
its ``inputs`` field records the digests of the artifacts it was built from.

It is a record, not propagation. Nothing downstream reads these sidecars today -
stage 02 writes them and the chain stops there - so an upstream value change does
not yet flow into any later artifact's digest. Note also that a model run is
separately pinned to its input bytes by ``training_input_identity``, which
hashes the label, feature and setup files directly rather than through a sidecar.

The digest is over content, not file bytes: it is invariant to row order and to
parquet metadata churn, and sensitive to any value change.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from .registry.specs import canonical_json, compute_hash

DIGEST_LENGTH = 16

# 写入所有用于确定标识的产物时采用的 Parquet 编码设置。
#
# 注册表按这些文件的*字节*计算摘要，以确定训练标识。`utils/modeling.py` 中的
# `_sha256_file` 为 `computation.feature_artifacts` 和
# `computation.input_data_spec.artifacts` 提供哈希值，这两项都属于参与哈希计算的 `computation` 块。因此，
# 即使两个文件包含完全相同的数据，只要写入时使用的压缩算法或行组大小不同，
# 哈希值就会不同。如果 Polars 升级改变了某项默认设置，
# 每个读取该产物的训练运行都会得到不同于原先的 `training_hash`：缓存的运行不再匹配，
# 参数扫描会重新拟合所有模型，而数据中的数值无一改变，无从解释为何需要重算。
#
# 这里显式列出了 Polars 1.41.1 自身的默认设置。经验证，使用这些设置写出的文件与
# 不传入任何这些参数时逐字节相同，因此显式指定这些设置既不改变当前输出，又能固定编码，
# 使其不受今后默认值变化的影响。`tests/test_artifact_digest_encoding.py` 记录了
# 一个固定数据框在这些设置下写出的字节。这样，一旦字节发生变化，测试就会失败，
# 避免注册表悄然为同一次训练生成两个标识。
_PARQUET_WRITE_SETTINGS: dict[str, Any] = {
    "compression": "zstd",
    "compression_level": None,
    "statistics": True,
    "row_group_size": None,
    "data_page_size": None,
}


def value_digest(df: pl.DataFrame, columns: Sequence[str] | None = None) -> str:
    # 中文说明
    # 返回 *df* 在 *columns* 所指定列上的内容摘要（默认为所有列）。
    #
    # 先将各列按名称排序，逐行计算哈希值，再对这些哈希值排序，因此
    # 结果与行顺序和列顺序均无关，只取决于选取了哪些列以及
    # 这些列中的值。
    """Return the content digest of *df* over *columns* (default: all).

    Per-row hashes are computed over name-sorted columns and then sorted, so the
    result does not depend on row order or on column order — only on the set of
    columns and the values in them.
    """
    cols = sorted(df.columns if columns is None else columns)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"columns not in frame: {missing}")
    row_hashes = df.select(cols).hash_rows().sort().to_numpy().tobytes()
    content = canonical_json(
        {"columns": cols, "rows": hashlib.sha256(row_hashes).hexdigest()},
    )
    return compute_hash(content, length=DIGEST_LENGTH)


PREDICTION_LABEL_COLUMN = "label"


def published_prediction_digest(df: pl.DataFrame) -> str:
    # 中文说明
    # 已发布预测数据框的内容摘要，计算时排除标签列。
    #
    # 已发布的数据框注明生成预测时所用的标签，因此覆盖检查能据此判断
    # 哪项声明适用于它。标签列记录的是*关于*数据框本身的信息：
    # 整列取值相同，注册表中该预测集所属的训练运行也已记录了这个值。
    # 因此，计算数据框的内容标识时会排除该列，
    # 与 `computation` 排除该列的做法一致。
    #
    # 正因为计算摘要时排除了标签列，写入它才不会影响已有摘要。对整个数据框计算的 `value_digest`
    # 会记录为 `prediction_coverage.artifact_digest`，每次完整性测试都会用文件重新核验。因此，
    # 如果将新增的列也计入摘要，每个已注册的预测集都会通不过自身的摘要校验，
    # 每次重新注册都会报出“不可变预测产物冲突”的错误。
    # 计算摘要时排除该列，同一份数据无论是在引入该列之前还是之后写入，
    # 所得摘要都相同，因此所有已记录的摘要都继续有效，
    # 已有预测集也都能继续使用。
    """The content digest of a published prediction frame, excluding its label column.

    A published frame states which label it was produced under, so a coverage check can tell
    which declaration applies to it. That column is data *about*
    the frame - it is a constant, and the registry already holds the same value on the
    prediction set's parent training run - so it is excluded from the frame's content
    identity, exactly as it is kept out of `computation`.

    Excluding it is what makes writing it free. `value_digest` over the whole frame is
    recorded as `prediction_coverage.artifact_digest` and re-checked against the file on
    every completeness test, so a column added to the frame would make every registered
    prediction set fail its own digest and every re-registration raise "immutable prediction
    artifact conflict". Digesting the frame without the column gives the same value for a
    frame written before the column existed and for one written after, so the fleet's
    recorded digests stay valid and nothing is stranded.
    """
    columns = [c for c in df.columns if c != PREDICTION_LABEL_COLUMN]
    return value_digest(df, columns)


def fold_digests(df: pl.DataFrame, *, fold_column: str = "fold") -> dict[str, str]:
    # 中文说明
    # 为 *df* 中的每个折 ID 返回一个内容摘要，以该 ID 的字符串形式为键。
    #
    # 阶段 04 每次运行都会写入一次按折组织的产物，后续每个阶段都会读取它。
    # 这里尤其要关注验证留出集锁的读取程序：锁通过整个文件的 SHA256 哈希值绑定产物，
    # 因此追加留出集折就会改变用于绑定的哈希值，导致重新训练被拒绝，
    # 而追加这一折恰恰是阶段 04 写出留出集折的全部目的。实际上，
    # 锁只需确认一件事：当初作出选择所依据的那些折是否仍保有原来的数据值。
    # 每折一个摘要就能回答这个问题，整个文件的摘要则做不到。
    #
    # 每个折的摘要都是对该折各行计算 :func:`value_digest` 的结果，因此当且仅当
    # 该折中有数据值变化时，其摘要才会改变。它与整个数据框的摘要一样，
    # 不受行顺序影响。
    """Return one content digest per fold id in *df*, keyed by the id as a string.

    A fold-scoped artifact is written once per stage-04 run and read by every stage after
    it, and the reader that matters is the one verifying a holdout lock: the lock pins the
    artifact by whole-file sha256, so appending the holdout fold - which is the whole reason
    stage 04 writes a holdout fold at all - changes the pin and the retrain is refused. What
    the lock actually needs to know is narrower: that the folds it was selected under still
    hold the values they held. One digest per fold answers that; the whole-file digest cannot.

    Each fold's digest is :func:`value_digest` over that fold's rows, so it moves when and
    only when a value in that fold moves, and is invariant to row order exactly as the
    whole-frame digest is.
    """
    if fold_column not in df.columns:
        raise KeyError(f"fold column {fold_column!r} not in frame: {sorted(df.columns)}")
    return {
        str(fold): value_digest(df.filter(pl.col(fold_column) == fold))
        for fold in sorted(df.get_column(fold_column).unique().to_list())
    }


def _json_ready(value: Any) -> Any:
    # 中文说明
    # 递归地将日期和时间转换为 ISO 格式的字符串，其余值保持原样。
    #
    # 传入的折边界为 ``datetime.date`` 或 ``pandas.Timestamp``，因为生成方用这两种类型保存边界，
    # 而 ``json.dumps`` 两种都不接受。在这里统一转换，无需每个调用方自行转成字符串，
    # 就能使伴随文件中的日期采用同一种格式，
    # 也就是 ``temporal_artifact_fold_boundaries`` 已能解析的格式。
    """Render dates and times as ISO strings, recursively, leaving everything else alone.

    Fold boundaries arrive as ``datetime.date`` or ``pandas.Timestamp`` because that is what
    the producers hold them as, and ``json.dumps`` refuses both. Coercing here rather than
    asking every caller to stringify keeps the sidecar's dates in one format, which is the
    format ``temporal_artifact_fold_boundaries`` already parses.
    """
    if isinstance(value, Mapping):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "isoformat"):  # pandas.Timestamp 及其他类似日期的对象
        return str(value.isoformat())
    return value


def digest_sidecar(
    df: pl.DataFrame,
    *,
    keys: Sequence[str],
    written_by: str,
    inputs: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    fold_column: str | None = None,
) -> dict:
    # 中文说明
    # 构建 *df* 的伴随文件记录，但不写入文件。
    #
    # ``metadata`` 保存由生成方提供、读取方无法从数据框中还原的信息。
    # 需要这样保存的是 ``fold_geometry``：如果伴随文件中有这项信息，``temporal_artifact_fold_boundaries`` 就会读取它，
    # 否则会调用 ``generate_cv_splits`` 重新生成折的集合。
    # 该函数只返回交叉验证折，因此，如果产物还包含该函数不会生成的折，
    # 所有使用方都将看不到这个折。
    # 数据框只列出有哪些折 ID，
    # 并未说明各折原来的边界。
    #
    # 指定 ``fold_column`` 后，除整个数据框的摘要外，还会记录每个折的摘要。
    # 有关谁会读取这些摘要，请参见 :func:`fold_digests`。这项功能需要显式启用，
    # 不能根据是否存在 ``fold`` 列来推断：验证锁时以这份记录为依据，
    # 因此，哪些产物应提供折级摘要，由生成方决定，不能仅凭表结构恰好含有某列来判定。
    #
    # 遇到保留键时会拒绝合并。如果允许调用方覆盖 ``digest``
    # 或 ``n_rows``，伴随文件所描述的文件就可能与实际用于计算该记录的文件不一致。
    """Build the sidecar record for *df* without writing it.

    ``metadata`` carries producer facts a reader cannot recover from the frame. The one
    that needs it is ``fold_geometry``: ``temporal_artifact_fold_boundaries`` reads it
    when the sidecar carries it, and otherwise regenerates the fold set by calling
    ``generate_cv_splits`` - which returns the cross-validation folds and nothing else, so
    an artifact carrying a fold that routine does not produce has that fold invisible to
    every consumer. The frame states which fold ids exist and never states what their
    boundaries were.

    ``fold_column`` records a digest per fold beside the whole-frame one - see
    :func:`fold_digests` for what reads it. It is opt-in rather than inferred from the
    presence of a ``fold`` column: the record is what a lock is verified against, so which
    artifacts make a fold-scoped claim is a producer's decision, not a schema coincidence.

    Reserved keys are refused rather than merged. A caller that could overwrite ``digest``
    or ``n_rows`` could make a sidecar describe a file it was not computed from.
    """
    missing = [k for k in keys if k not in df.columns]
    if missing:
        raise KeyError(f"key columns not in frame: {missing}")
    record = {
        "digest": value_digest(df),
        "n_rows": df.height,
        "columns": sorted(df.columns),
        "keys": list(keys),
        "written_by": written_by,
        "inputs": dict(inputs or {}),
    }
    if fold_column is not None:
        record["fold_digests"] = fold_digests(df, fold_column=fold_column)
    if metadata:
        reserved = sorted(set(metadata) & set(record))
        if reserved:
            raise ValueError(
                f"sidecar metadata may not redefine the record's own fields: {reserved}"
            )
        record.update(_json_ready(dict(metadata)))
    return record


def write_artifact(
    df: pl.DataFrame,
    path: Path | str,
    *,
    keys: Sequence[str],
    written_by: str,
    inputs: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    fold_column: str | None = None,
) -> dict:
    # 中文说明
    # 将 *df* 以 Parquet 格式写入 *path*，并在同一目录写入其摘要伴随文件。
    #
    # 返回伴随文件记录，下游阶段会将其中的 ``digest``
    # 作为自身 ``inputs`` 中的一项传回。``metadata`` 和 ``fold_column``
    # 会原样传给 :func:`digest_sidecar`。
    """Write *df* to *path* as parquet with its digest sidecar beside it.

    Returns the sidecar record, whose ``digest`` is what a downstream stage
    passes back as one of its own ``inputs``. ``metadata`` and ``fold_column`` are
    passed through to :func:`digest_sidecar`.
    """
    path = Path(path)
    record = digest_sidecar(
        df,
        keys=keys,
        written_by=written_by,
        inputs=inputs,
        metadata=metadata,
        fold_column=fold_column,
    )
    # 先序列化记录，再写入 Parquet 文件。如果顺序颠倒，一旦记录无法序列化，
    # 抛出异常时新的 Parquet 文件就已经写入磁盘，与上次运行的伴随文件并存。
    # 这样，文件与摘要描述的就是不同的数据，而让两者配套保存，
    # 正是为了杜绝这种情况。
    serialized = json.dumps(record, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, **_PARQUET_WRITE_SETTINGS)
    sidecar_path(path).write_text(serialized)
    return record


def sidecar_path(path: Path | str) -> Path:
    # 中文说明
    # 返回给定产物路径对应的伴随文件路径。
    """Return the sidecar path for an artifact path."""
    path = Path(path)
    return path.with_suffix(path.suffix + ".digest.json")


def read_digest(path: Path | str) -> dict:
    # 中文说明
    # 读取与产物写在同一目录中的伴随文件记录。
    """Read the sidecar record written beside an artifact."""
    return json.loads(sidecar_path(path).read_text())
