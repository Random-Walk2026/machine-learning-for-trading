# 中文说明
# 无论是否附有摘要文件，标签的标识都由其取值决定。
#
# 过去，当没有摘要附属文件时，`LabelCatalog.get` 根据产物的*字节*计算摘要；有附属文件时，则根据其
# *取值*计算摘要。所有生产标签都带有附属文件，而 CI 测试夹具是在引入附属文件之前编写的，
# 没有这种文件。因此，相同的数据在两种情况下得到了不同的摘要，而且只要 Parquet 的默认设置改变，
# 没有附属文件时算出的摘要也会改变。对容器文件整体计算的摘要
# 不能用作其内容的标识。
"""A label's identity is its values, with or without a digest sidecar beside it.

`LabelCatalog.get` digested the artifact's *bytes* when no sidecar was present and its
*values* when one was. Every production label carries a sidecar; the CI fixtures, written
before sidecars existed, do not - so the two answered differently for the same data, and
the sidecar-less answer additionally forked whenever a parquet default moved. A whole-file
digest of a container is not an identity of its contents.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from case_studies.research.labels import LabelCatalog
from case_studies.research.workspace import Study
from case_studies.utils.artifact_digest import value_digest

LABEL = "fwd_ret_21d"


def _case_dir(tmp_path: Path) -> Path:
    case_dir = tmp_path / "release" / "case_studies" / "etfs"
    (case_dir / "run_log").mkdir(parents=True)
    (case_dir / "run_log" / "registry.db").write_bytes(b"")
    (case_dir / "config").mkdir()
    (case_dir / "config" / "setup.yaml").write_text(
        "labels:\n"
        f"  primary: {LABEL}\n"
        "  buffer: 2D\n"
        f"  horizons: {{{LABEL}: 2D}}\n"
        "evaluation:\n"
        "  n_splits: 2\n"
        "  train_size: 4D\n"
        "  val_size: 2D\n"
        "  holdout_start: '2024-01-11'\n"
        "  holdout_end: '2024-01-12'\n"
        "  calendar: crypto\n"
    )
    (case_dir / "labels").mkdir()
    return case_dir


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["AAA", "BBB"] * 50,
            "timestamp": list(range(100)),
            LABEL: [i / 7 for i in range(100)],
        }
    )


@pytest.fixture(autouse=True)
def _no_output_redirect(monkeypatch):
    # 中文说明
    # 本文件将数据写入自己的 ``tmp_path``，因此预设的输出根目录不能在这里生效。
    #
    # ``monkeypatch.delenv`` 会在测试期间移除这个环境变量，并在测试结束后恢复其原有状态。
    # 如果改在清理阶段删除它，该工作进程在余下的测试中都会失去这个变量，
    # 因为 ``seeded_output_dir`` 的作用域是整个测试会话，只设置一次该变量。
    """This file writes into its own ``tmp_path``, so the seeded output root must not apply.

    ``monkeypatch.delenv`` removes it for the test and puts back whatever was there
    afterwards. Popping it in teardown instead would remove it for the rest of the worker,
    because ``seeded_output_dir`` is session-scoped and writes the variable exactly once.
    """
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)
    yield


def _digest_for(case_dir: Path, **write_kwargs) -> str:
    _frame().write_parquet(case_dir / "labels" / f"{LABEL}.parquet", **write_kwargs)
    study = Study.at(case_dir, case_study="etfs")
    return LabelCatalog(study).get(LABEL).digest


def test_the_same_values_under_two_codecs_have_one_identity(tmp_path: Path) -> None:
    # 中文说明
    # 重复写入会得到完全相同的字节，因此只有更改设置或升级版本才会暴露这个问题。
    """Repeated writes are byte-stable, so only a settings change or an upgrade bites."""
    default = _digest_for(_case_dir(tmp_path / "a"))
    lz4 = _digest_for(_case_dir(tmp_path / "b"), compression="lz4")
    row_groups = _digest_for(_case_dir(tmp_path / "c"), row_group_size=10)

    assert default == lz4 == row_groups


def test_the_identity_is_the_value_digest_the_sidecar_would_have_carried(
    tmp_path: Path,
) -> None:
    assert _digest_for(_case_dir(tmp_path)) == value_digest(_frame())
