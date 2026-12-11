# 中文说明
# 值摘要必须能反映数据值的变化，同时不受其他因素影响。
#
# 如果调整行序就会改变摘要，那么每次重新运行都可能触发警报。如果数据值变了，
# 摘要却不变，那它作为数据血缘记录就毫无价值。这两种故障都不会自行报错，
# 因此都需要测试。
"""The value digest has to be sensitive to values and blind to everything else.

A digest that changed when rows were reordered would fire on every re-run; one that
did not change when a value moved would be worthless as a lineage record. Both
failure modes are silent, so both are tested.
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import polars as pl
import pytest

from case_studies.utils.artifact_digest import (
    digest_sidecar,
    read_digest,
    sidecar_path,
    value_digest,
    write_artifact,
)


@pytest.fixture
def frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [1, 2, 3, 4],
            "symbol": ["A", "A", "B", "B"],
            "fwd_ret_21d": [0.01, -0.02, 0.03, 0.04],
        }
    )


def test_digest_is_invariant_to_row_order(frame: pl.DataFrame) -> None:
    shuffled = frame.sort("fwd_ret_21d", descending=True)
    assert value_digest(shuffled) == value_digest(frame)


def test_digest_is_invariant_to_column_order(frame: pl.DataFrame) -> None:
    assert value_digest(frame.select(sorted(frame.columns, reverse=True))) == value_digest(frame)


def test_digest_changes_when_a_single_value_changes(frame: pl.DataFrame) -> None:
    moved = frame.with_columns(
        pl.when(pl.col("timestamp") == 1)
        .then(0.010000001)
        .otherwise(pl.col("fwd_ret_21d"))
        .alias("fwd_ret_21d")
    )
    assert value_digest(moved) != value_digest(frame)


def test_digest_changes_when_a_row_is_dropped(frame: pl.DataFrame) -> None:
    assert value_digest(frame.head(3)) != value_digest(frame)


def test_digest_changes_when_a_column_is_added(frame: pl.DataFrame) -> None:
    assert value_digest(frame.with_columns(extra=pl.lit(1))) != value_digest(frame)


def test_column_subset_is_honoured(frame: pl.DataFrame) -> None:
    keys = ["symbol", "timestamp"]
    relabelled = frame.with_columns(fwd_ret_21d=pl.lit(0.0))
    assert value_digest(relabelled, keys) == value_digest(frame, keys)
    assert value_digest(relabelled) != value_digest(frame)


def test_missing_column_raises(frame: pl.DataFrame) -> None:
    with pytest.raises(KeyError):
        value_digest(frame, ["not_a_column"])


def test_sidecar_records_the_shape_and_the_inputs(frame: pl.DataFrame) -> None:
    record = digest_sidecar(
        frame, keys=["timestamp", "symbol"], written_by="02_labels", inputs={"market_data": "abc"}
    )
    assert record["digest"] == value_digest(frame)
    assert record["n_rows"] == 4
    assert record["columns"] == ["fwd_ret_21d", "symbol", "timestamp"]
    assert record["keys"] == ["timestamp", "symbol"]
    assert record["written_by"] == "02_labels"
    assert record["inputs"] == {"market_data": "abc"}


def test_sidecar_rejects_a_key_the_frame_does_not_have(frame: pl.DataFrame) -> None:
    with pytest.raises(KeyError):
        digest_sidecar(frame, keys=["instrument_id"], written_by="02_labels")


def test_write_artifact_round_trips(frame: pl.DataFrame, tmp_path) -> None:
    path = tmp_path / "labels" / "fwd_ret_21d.parquet"
    record = write_artifact(
        frame, path, keys=["timestamp", "symbol"], written_by="02_labels", inputs={"m": "d"}
    )

    assert path.exists()
    assert sidecar_path(path) == path.parent / "fwd_ret_21d.parquet.digest.json"
    assert read_digest(path) == record
    assert json.loads(sidecar_path(path).read_text())["digest"] == value_digest(
        pl.read_parquet(path)
    )


def test_metadata_reaches_the_sidecar_and_the_reader_that_needs_it(
    frame: pl.DataFrame, tmp_path
) -> None:
    # 中文说明
    # 如果没有这份元数据，读取方就看不到 `generate_cv_splits` 未生成的折。
    #
    # 如果伴随文件中有 `fold_geometry`，`temporal_artifact_fold_boundaries` 就从中读取该字段，
    # 否则会根据标签时间线重新生成各折，这样只能得到交叉验证折。
    # 因此，在缺少这份元数据时，阶段 04 的产物即便包含一个留出集折，
    # 各个使用方也只能看到八折，而 Parquet 文件中实际有九折，
    # 且数据框中没有任何信息可以说明各折的边界。
    """A fold `generate_cv_splits` does not produce is invisible without this.

    `temporal_artifact_fold_boundaries` reads `fold_geometry` off the sidecar when it is
    there and otherwise regenerates the fold set from the label timeline, which yields the
    cross-validation folds alone. A stage-04 artifact carrying a holdout fold therefore
    exposes eight folds to every consumer while the parquet holds nine, and nothing in the
    frame says what any fold's boundaries were.
    """
    geometry = [
        {
            "fold": 8,
            "train_start": "2011-01-05",
            "train_end": "2023-11-29",
            "val_start": "2024-01-01",
            "val_end": "2025-12-31",
        }
    ]
    path = tmp_path / "features" / "model_based.parquet"
    record = write_artifact(
        frame,
        path,
        keys=["timestamp", "symbol"],
        written_by="04_model_based_features",
        metadata={"fold_geometry": geometry},
    )

    assert record["fold_geometry"] == geometry
    assert read_digest(path)["fold_geometry"] == geometry
    # 合并后，记录原有的字段仍然保留，不会被覆盖。
    assert record["digest"] == value_digest(frame)
    assert record["n_rows"] == frame.height


def test_real_date_boundaries_reach_the_sidecar_as_iso_strings(
    frame: pl.DataFrame, tmp_path
) -> None:
    # 中文说明
    # 产物生成方以日期形式保存各折的边界，而 `json.dumps` 不接受这些日期对象。
    #
    # 如果等到 Parquet 文件写完才进行序列化，一旦序列化失败，新文件旁边就会留着上一次运行的伴随文件，
    # 导致数据文件与摘要描述的是两份不同的数据。
    """Producers hold fold boundaries as dates, and `json.dumps` refuses them.

    Serializing after the parquet was written would leave the new file beside the previous
    run's sidecar - a file and a digest describing different data.
    """
    geometry = [
        {
            "fold": 8,
            "train_start": date(2011, 1, 5),
            "train_end": pd.Timestamp("2023-11-29"),
            "val_start": date(2024, 1, 1),
            "val_end": date(2025, 12, 31),
        }
    ]
    path = tmp_path / "features" / "model_based.parquet"
    record = write_artifact(
        frame,
        path,
        keys=["timestamp", "symbol"],
        written_by="04_model_based_features",
        metadata={"fold_geometry": geometry},
    )

    written = read_digest(path)["fold_geometry"][0]
    assert written["train_start"] == "2011-01-05"
    assert written["train_end"].startswith("2023-11-29")
    assert written["val_end"] == "2025-12-31"
    assert written["fold"] == 8
    assert record["fold_geometry"][0]["train_start"] == "2011-01-05"


def test_an_unserializable_record_leaves_no_parquet_without_its_sidecar(
    frame: pl.DataFrame, tmp_path
) -> None:
    path = tmp_path / "features" / "model_based.parquet"
    with pytest.raises(TypeError):
        write_artifact(
            frame,
            path,
            keys=["timestamp", "symbol"],
            written_by="04_model_based_features",
            metadata={"producer": object()},
        )
    assert not path.exists()
    assert not sidecar_path(path).exists()


def test_metadata_may_not_redefine_the_record_it_is_merged_into(frame: pl.DataFrame) -> None:
    # 中文说明
    # 如果允许覆盖 `digest`，伴随文件就可能用一份文件算出的摘要来描述另一份文件。
    """Overwriting `digest` would let a sidecar describe a file it was not computed from."""
    with pytest.raises(ValueError, match="digest"):
        digest_sidecar(
            frame,
            keys=["timestamp", "symbol"],
            written_by="02_labels",
            metadata={"digest": "0" * 16},
        )


def test_absent_metadata_leaves_the_record_exactly_as_it_was(frame: pl.DataFrame) -> None:
    baseline = digest_sidecar(frame, keys=["timestamp", "symbol"], written_by="02_labels")
    assert (
        digest_sidecar(frame, keys=["timestamp", "symbol"], written_by="02_labels", metadata={})
        == baseline
    )
    assert (
        digest_sidecar(frame, keys=["timestamp", "symbol"], written_by="02_labels", metadata=None)
        == baseline
    )
