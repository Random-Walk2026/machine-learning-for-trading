# 中文说明
# 版本预检只把注册时会遭到拒绝的状态报告为冲突。
#
# 报与不报都很重要，原因各不相同。检查器如果从不报告冲突，
# 就和没有这项检查时一样，运行中止才是唯一的警告。反过来，
# 在这个仓库中，重新生成产物是正常操作，也可以声明版本替换。如果每出现第二个版本就报冲突，
# 检查器反而有害：今天它就会对 `us_equities_panel` 报错，因为其中的
# `model_based` 有两个版本，而一项声明已将旧版本停用。
"""The vintage pre-flight reports the state registration would refuse, and only that.

Both outcomes matter and for different reasons. A checker that never reports a conflict is
the state before this check existed - the run stopping is the only warning. One
that reports every second vintage is worse than useless on a repository where regenerating an
artifact is a normal, declared operation: it would be red on `us_equities_panel` today, where
`model_based` carries two vintages and a declaration retires the older.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from scripts.check_input_artifact_vintage import check_case_study, main

CASE_STUDY = "vintage_fixture"
LABEL = "fwd_ret_1d"


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _registry(
    db_path: Path, *, artifact_shas: dict[str, str], supersessions=(), extra_runs=()
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE training_runs (training_hash TEXT, family TEXT, label TEXT, spec_json TEXT)"
    )
    con.execute(
        "CREATE TABLE artifact_supersessions "
        "(artifact_name TEXT, sha256 TEXT, supersedes_sha256 TEXT)"
    )
    spec = {
        "label": LABEL,
        "computation": {
            "input_data_spec": {
                "artifacts": {
                    name: {"sha256": sha, "size": 1} for name, sha in artifact_shas.items()
                }
            }
        },
    }
    con.execute(
        "INSERT INTO training_runs VALUES (?,?,?,?)", ("hash-1", "gbm", LABEL, json.dumps(spec))
    )
    for training_hash, family, run_spec in extra_runs:
        con.execute(
            "INSERT INTO training_runs VALUES (?,?,?,?)",
            (training_hash, family, LABEL, json.dumps(run_spec)),
        )
    for name, sha, supersedes in supersessions:
        con.execute("INSERT INTO artifact_supersessions VALUES (?,?,?)", (name, sha, supersedes))
    con.commit()
    con.close()


# 版本规则不读取的两种结构，直接取自实际使用的注册库，并非虚构：
# 2026-09-11 的一次 etfs latent_factors 运行和一次 etfs deep_learning 运行。
LATENT_SPEC = {
    "label": LABEL,
    "computation": {
        "input_data_spec": {
            "files": [
                {"role": "financial", "sha256": "sha256:" + "a" * 64},
                {"role": "label", "sha256": "sha256:" + "b" * 64},
            ],
            "input_digest": "sha256:" + "c" * 64,
            "version": "v2",
        }
    },
}
DEEP_LEARNING_SPEC = {
    "label": LABEL,
    "computation": {
        "input_data_spec": {
            "input_data_spec": {"artifacts": {"financial": {"sha256": "d" * 64, "size": 1}}},
            "lookback": 60,
            "max_train_sequences": 0,
        }
    },
}


@pytest.fixture
def artifacts_root(tmp_path: Path) -> Path:
    root = tmp_path / "case_studies"
    features = root / CASE_STUDY / "features"
    labels = root / CASE_STUDY / "labels"
    features.mkdir(parents=True)
    labels.mkdir(parents=True)
    (features / "financial.parquet").write_bytes(b"financial-v1")
    (features / "model_based.parquet").write_bytes(b"model-based-v2")
    (labels / f"{LABEL}.parquet").write_bytes(b"label-v1")
    return root


def _on_disk(root: Path) -> dict[str, str]:
    base = root / CASE_STUDY
    return {
        "financial": _sha256_of(base / "features" / "financial.parquet"),
        "model_based": _sha256_of(base / "features" / "model_based.parquet"),
        "label": _sha256_of(base / "labels" / f"{LABEL}.parquet"),
    }


def _statuses(findings) -> dict[str, str]:
    return {f.artifact: f.status for f in findings}


def test_a_registry_fitted_on_what_is_on_disk_reports_current(artifacts_root):
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(db, artifact_shas=_on_disk(artifacts_root))

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    assert _statuses(findings) == {
        "financial": "current",
        "model_based": "current",
        "label": "current",
    }
    assert not any(f.is_failure for f in findings)


def test_a_regenerated_artifact_with_no_declaration_is_reported(artifacts_root):
    # 中文说明
    # `us_equities_panel/06_linear` 在 2026-09-10 的状态，当时尚未作出替换声明。
    """The `us_equities_panel/06_linear` state of 2026-09-10, before the declaration."""
    shas = _on_disk(artifacts_root) | {"model_based": "0" * 64}
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(db, artifact_shas=shas)

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    assert _statuses(findings)["model_based"] == "undeclared"
    failure = next(f for f in findings if f.is_failure)
    assert failure.pinned == ("0" * 64,)
    assert failure.on_disk == _on_disk(artifacts_root)["model_based"]
    assert "declare_artifact_supersession" in failure.detail
    assert main(["--case-study", CASE_STUDY, "--artifacts-root", str(artifacts_root)]) == 1


def test_a_declared_supersession_makes_the_second_vintage_legitimate(artifacts_root):
    disk = _on_disk(artifacts_root)
    retired = "0" * 64
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(
        db,
        artifact_shas=disk | {"model_based": retired},
        supersessions=[("model_based", disk["model_based"], retired)],
    )

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    # 这次运行只锁定了已停用版本的 SHA，因此磁盘版本不在锁定集合中。
    # 此处没有冲突，完全是因为有替换声明。其状态绝不是“current”：没有一次运行
    # 用磁盘上的现有文件做过拟合，而标为“current”曾使 --quiet 模式隐去这次替换。
    assert not any(f.is_failure for f in findings)
    assert _statuses(findings)["model_based"] == "accepted_replacement"
    detail = next(f for f in findings if f.artifact == "model_based").detail
    assert "no run for this label was fitted on the file now on disk" in detail
    assert main(["--case-study", CASE_STUDY, "--artifacts-root", str(artifacts_root)]) == 0


def test_two_pinned_vintages_are_only_superseded_when_a_declaration_retires_the_other(
    artifacts_root,
):
    # 中文说明
    # 仅凭两个 SHA 无法确定其中一个版本已停用，而无论是否声明停用，这条规则都不会报冲突。
    """Two shas alone do not establish the retirement, and the rule stays silent either way."""
    disk = _on_disk(artifacts_root)
    other = "0" * 64
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    second = {
        "label": LABEL,
        "computation": {
            "input_data_spec": {"artifacts": {"model_based": {"sha256": other, "size": 1}}}
        },
    }
    _registry(db, artifact_shas=disk, extra_runs=[("hash-2", "gbm", second)])

    mixed = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)
    assert _statuses(mixed)["model_based"] == "mixed"
    assert not any(f.is_failure for f in mixed)

    _registry(
        db,
        artifact_shas=disk,
        extra_runs=[("hash-2", "gbm", second)],
        supersessions=[("model_based", disk["model_based"], other)],
    )
    retired = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)
    assert _statuses(retired)["model_based"] == "superseded"


def test_the_two_shapes_that_used_to_be_unchecked_are_now_checked(artifacts_root):
    # 中文说明
    # 从检查结果看，读取另外两种已记录的结构带来了哪些变化。
    #
    # 过去，这两份规格都被标为 `unchecked`，分别属于两个模型族，因为
    # `_input_artifact_shas` 只读取 `computation.input_data_spec.artifacts`。
    # 因此，九个实际使用的注册库中有 119 次已注册运行，既未在注册时接受版本检查，
    # 也未在此次预检中接受版本检查。现在规则能读取全部三种结构，因此两份规格
    # 都会按产物给出常规检查结果，两个模型族都不再列为未检查。
    #
    # 断言要验证实际查到了什么，不能只看未检查列表是否为空：如果扩展读取范围后，
    # `_input_artifact_shas` 只是更快地返回 `{}`，未检查列表同样会变空，
    # 仅看列表就无法区分这两种情况。
    """What reading the two other recorded shapes changed, from this end.

    These two specs used to come back `unchecked`, one per family, because
    `_input_artifact_shas` read `computation.input_data_spec.artifacts` and nothing else -
    so 119 registered runs across the nine live registries were vintage-checked by neither
    registration nor this pre-flight. The rule reads all three shapes now, so both specs
    produce ordinary per-artifact findings and neither family appears as unchecked.

    Asserting the findings rather than only the absence: a widening that made
    `_input_artifact_shas` return `{}` faster would also empty the unchecked list, and would
    look identical here.
    """
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(
        db,
        artifact_shas=_on_disk(artifacts_root),
        extra_runs=[
            ("hash-latent", "latent_factors", LATENT_SPEC),
            ("hash-dl", "deep_learning", DEEP_LEARNING_SPEC),
        ],
    )

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    assert not [f for f in findings if f.status == "unchecked"]
    # 潜因子规格将 `financial` 锁定为 a...a、将 `label` 锁定为 b...b，序列规格则将
    # `financial` 锁定为 d...d。这些值都与磁盘上的文件不符。变化在于现在能报告这些值了。
    # 潜因子规格中的 `sha256:` 前缀会被去掉，因此其锁定值可以直接与
    # 其他模型族记录的同格式摘要比较。
    pinned = {sha for f in findings for sha in f.pinned}
    assert {"a" * 64, "b" * 64, "d" * 64} <= pinned


def test_a_spec_carrying_none_of_the_three_shapes_is_still_reported(artifacts_root):
    # 中文说明
    # 检查器必须仍能将运行归入“未检查”类别。
    #
    # 能读取全部三种结构后，实际使用的注册库中已没有运行落入此类。但如果这一类别根本
    # 无法触发，就会重现整项检查要消除的问题：即使注册库里的运行记录全都无法读取，
    # 检查器也会报告一切正常。因此，如果一份规格没有在规则查看的任何位置记录输入，
    # 检查器仍会将其计入，并列出其模型族名称。
    """The unchecked category has to stay able to fire.

    With all three shapes read nothing in the live registries reaches it, and a category that
    cannot fire is the failure this whole check exists to end - it would report a registry of
    nothing but unreadable runs as entirely clean. So: a spec recording its inputs nowhere the
    rule looks is still counted and named.
    """
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(
        db,
        artifact_shas=_on_disk(artifacts_root),
        extra_runs=[
            (
                "hash-opaque",
                "some_future_family",
                {"label": LABEL, "computation": {"input_data_spec": {"digest": "x" * 64}}},
            )
        ],
    )

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)
    unchecked = {f.artifact: f.detail for f in findings if f.status == "unchecked"}

    assert set(unchecked) == {"some_future_family"}
    assert "no artifact shas recorded" in unchecked["some_future_family"]
    # 报告这种情况，但不视为致命错误：注册规则接受这样的运行。如果预检比它预先检查的
    # 注册规则更严格，就会拒绝实际上可以注册的运行链。
    assert not any(f.is_failure for f in findings)


def test_an_artifact_the_registry_pins_and_disk_lacks_is_reported_not_ignored(artifacts_root):
    shas = _on_disk(artifacts_root) | {"model_based": "0" * 64}
    (artifacts_root / CASE_STUDY / "features" / "model_based.parquet").unlink()
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(db, artifact_shas=shas)

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    assert _statuses(findings)["model_based"] == "absent"


def test_an_artifact_name_that_cannot_be_located_is_reported_not_skipped(artifacts_root):
    # 中文说明
    # 检查器对没有检查过的项目也报通过，就属于这类缺陷。
    """A checker that answers green for what it did not look at is this defect class."""
    db = artifacts_root / CASE_STUDY / "run_log" / "registry.db"
    _registry(db, artifact_shas=_on_disk(artifacts_root) | {"latent_files": "0" * 64})

    findings = check_case_study(CASE_STUDY, artifacts_root=artifacts_root)

    assert _statuses(findings)["latent_files"] == "unresolved"
    assert "unchecked" in next(f for f in findings if f.artifact == "latent_files").detail
