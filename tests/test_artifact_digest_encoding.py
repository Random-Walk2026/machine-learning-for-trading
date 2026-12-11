# 中文说明
# 对于决定训练标识的产物，以写出的实际字节为基准固定其 Parquet 编码。
#
# 注册表根据这些文件的*字节*摘要确定训练标识。`utils/modeling.py::_sha256_file`
# 为 `computation.feature_artifacts` 和 `computation.input_data_spec.artifacts` 提供摘要，
# 两者都位于参与哈希计算的 `computation` 块中。两个文件即使数据完全相同，
# 只要写入时使用的压缩编解码器或行组大小不同，哈希值就会不同。因此，如果 Polars 升级后
# 某项默认设置发生变化，每个读取该产物的训练运行都会得到不同的 `training_hash`。
# 缓存的运行记录不再匹配，遍历各方案时就会重新拟合所有模型，而数据中没有任何数值变化
# 可以解释这一切。
#
# 使用相同设置反复写入会得到相同的字节，因此只有在设置变更或库升级时才会遇到这个问题。
# 这些测试能在变化发生的当天发现它，无须等到有人发现注册表为同一次训练
# 保存了两个标识。
"""The parquet encoding identity-defining artifacts are written under, pinned to its bytes.

Registry training identity digests these files' *bytes*: `utils/modeling.py::_sha256_file`
feeds `computation.feature_artifacts` and `computation.input_data_spec.artifacts`, both
inside the hashed `computation` block. Two files holding identical data hash differently
if they were written with a different compression codec or row-group size, so a polars
upgrade that moves a default would fork the `training_hash` of every run reading that
artifact - cached runs stop matching, the sweep refits everything, and no number has moved
to say why.

Repeated writes with the same settings are byte-stable, so this only bites on a settings
change or a library upgrade. That is what these tests catch, on the day it happens rather
than on the day a registry is found holding two identities for one piece of work.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

from case_studies.utils.artifact_digest import _PARQUET_WRITE_SETTINGS, value_digest, write_artifact

# 于 2026-09-03 使用 Polars 1.41.1 记录。此处的值发生变化，意味着编码发生了变化。请检查
# `_PARQUET_WRITE_SETTINGS` 是否仍与写入器实际使用的设置一致。如果字节确实变了，
# 之后重写的每个特征和标签产物都会使相应训练运行获得新的
# `training_hash`。先确定是否接受这个结果，再重新记录该值。
PINNED_SHA256 = "29e7559707131249e0856c536f1152d9933e08329e532b2b886eb75ee260185a"


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["AAA", "BBB", "CCC"] * 100,
            "timestamp": list(range(300)),
            "value": [i / 7 for i in range(300)],
        }
    )


def _written(tmp_path: Path, name: str = "artifact.parquet") -> Path:
    path = tmp_path / name
    write_artifact(_frame(), path, keys=("symbol", "timestamp"), written_by="test")
    return path


def test_the_bytes_a_fixed_frame_produces_are_the_recorded_ones(tmp_path: Path) -> None:
    assert hashlib.sha256(_written(tmp_path).read_bytes()).hexdigest() == PINNED_SHA256


def test_the_settings_are_stated_rather_than_inherited(tmp_path: Path) -> None:
    # 中文说明
    # 显式指定 Polars 当前的默认设置既不改变现有输出，也能防止这些设置随默认值变化。
    """Stating polars' own defaults moves nothing today and pins them against a change."""
    library_default = tmp_path / "default.parquet"
    _frame().write_parquet(library_default)

    assert _written(tmp_path).read_bytes() == library_default.read_bytes()


def test_the_encoding_is_what_the_byte_digest_is_sensitive_to(tmp_path: Path) -> None:
    # 中文说明
    # 这里固定验证的故障情形是：数据值相同，编解码器不同，文件摘要就不同。
    #
    # `value_digest` 对三种文件都给出相同的结果，因此适合作为新版标识的依据。
    # 也正因如此，在新版标识可用之前，使用字节摘要就必须固定编码。
    """The failure this pins: same values, different codec, different file digest.

    `value_digest` answers the same for all three, which is why it is the right identity
    for a new identity version - and why the byte digest needs the encoding pinned until
    one exists.
    """
    frame = _frame()
    paths = {}
    for name, kwargs in {
        "default": {},
        "lz4": {"compression": "lz4"},
        "row_groups": {"row_group_size": 50},
    }.items():
        path = tmp_path / f"{name}.parquet"
        frame.write_parquet(path, **kwargs)
        paths[name] = path

    digests = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    assert len(set(digests.values())) == 3

    values = {name: value_digest(pl.read_parquet(path)) for name, path in paths.items()}
    assert len(set(values.values())) == 1


def test_the_settings_map_names_only_parameters_the_writer_accepts() -> None:
    import inspect

    accepted = set(inspect.signature(pl.DataFrame.write_parquet).parameters)
    assert set(_PARQUET_WRITE_SETTINGS) <= accepted


def test_the_chunk_layout_a_frame_arrives_in_does_not_move_the_bytes(tmp_path: Path) -> None:
    # 中文说明
    # `row_group_size` 沿用库的默认值，因此需要实测分块布局的影响，不能凭假设判断。
    #
    # 指定一个具体值会改变写入器当前输出的字节，也会改变每个读取这类产物的训练运行的标识，
    # 而这正是固定编码要避免的后果。因此要检验的是，默认设置是否对分块布局敏感。
    # 实测并不敏感：将三个数据块拼成一个数据框，直接写出与重新分块后写出，
    # 得到的字节完全相同。这里记录这一结果，是为了在未来某个 Polars 版本让布局影响输出时，
    # 能通过测试失败及时发现，
    # 避免同一次训练出现两个标识。
    """`row_group_size` is left at the library's own default, so this is measured not assumed.

    Setting a concrete value would change what the writer emits today and re-key every
    training run that reads one of these artifacts - the exact harm the pin exists to
    prevent - so the question is whether the default is layout-sensitive. It is not: a
    frame assembled from three chunks writes the same bytes as its rechunked self. Recorded
    here so that if a future polars makes the layout matter, it arrives as a failing test
    rather than as two identities for one piece of work.
    """
    frame = _frame()
    chunked = pl.concat([frame[:100], frame[100:200], frame[200:]], rechunk=False)
    assert chunked.n_chunks() > 1 and frame.rechunk().n_chunks() == 1

    single = tmp_path / "single.parquet"
    multi = tmp_path / "multi.parquet"
    write_artifact(frame.rechunk(), single, keys=("symbol", "timestamp"), written_by="test")
    write_artifact(chunked, multi, keys=("symbol", "timestamp"), written_by="test")

    assert single.read_bytes() == multi.read_bytes()
    assert hashlib.sha256(multi.read_bytes()).hexdigest() == PINNED_SHA256
