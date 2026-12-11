#!/usr/bin/env python
# 中文说明
# 根据生成程序写入的摘要伴随文件，核验每个案例研究的各项产物。
#
# `case_studies/utils/artifact_digest.py` 会在每个标签或特征 Parquet 文件旁写入 `<artifact>.digest.json`，
# 记录数据值的哈希值、行数、键列以及各项输入的摘要。
# 在 `utils.modeling.verify_artifact_sidecars` 出现之前，没有程序读取这些伴随文件。
# 该函数仅在调用 `load_modeling_dataset(..., verify_input_digests=True)` 时运行，
# 因为核验*内容*摘要需要对每一行计算哈希。对于较大的面板数据集，
# 这意味着每次加载都要重新读取数 GB 的数据，
# 而只有重新生成产物才会产生需要核验的新状态。
#
# 本脚本提供了另一种取舍：重新生成产物后，运行一次即可核验全部产物。
# 运行一次的开销相当于将每项产物完整加载一次，脚本会报告所有产物的核验结果，
# 即使遇到不一致也会继续检查。
#
#     uv run python scripts/verify_artifact_sidecars.py
#     uv run python scripts/verify_artifact_sidecars.py --case-study etfs
#     uv run python scripts/verify_artifact_sidecars.py --require-sidecar
#
# 退出码为 0 表示每项产物的哈希值都与生成程序记录的值一致。退出码为 1 时，脚本会逐项列出
# 哈希值不一致的产物。未指定 `--require-sidecar` 时，脚本会报告缺少伴随文件的产物，
# 但不会将其判为失败，因为在引入伴随文件之前写入的产物也处于这种状态，
# 无法判断它们是否在写入后悄然发生了变化。这正是需要重新生成这些产物的原因。
"""Check every case-study artifact against the digest sidecar its producer wrote.

`case_studies/utils/artifact_digest.py` writes `<artifact>.digest.json` beside every
label and feature parquet, recording a hash of the values, the row count, the key
columns, and the digest of each input. Nothing read one until
`utils.modeling.verify_artifact_sidecars`, and that runs only under
`load_modeling_dataset(..., verify_input_digests=True)` because verifying a *content*
digest means hashing every row - a multi-GB re-read on the larger panels, paid on
every load, for a state only an artifact regeneration can create.

This is the other end of that trade: run it once, after the regeneration, over
everything. A run costs what one full load would have cost per artifact, and it
reports the whole set rather than stopping at the first disagreement.

    uv run python scripts/verify_artifact_sidecars.py
    uv run python scripts/verify_artifact_sidecars.py --case-study etfs
    uv run python scripts/verify_artifact_sidecars.py --require-sidecar

Exit 0 means every artifact hashes to what its producer recorded. Exit 1 names each
one that does not. Without `--require-sidecar` an artifact with no sidecar is
reported and does not fail, because artifacts written before the sidecar existed are
in that state and cannot be told apart from a silent change - which is the whole
reason to regenerate them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import polars as pl  # noqa: E402

from case_studies.utils.artifact_digest import read_digest, sidecar_path, value_digest  # noqa: E402
from utils.paths import get_case_study_dir  # noqa: E402


def artifacts_for(case_dir: Path) -> list[Path]:
    # 中文说明
    # 该案例研究已写入的所有标签和特征 Parquet 文件。
    """Every label and feature parquet the case study has written."""
    return sorted(
        p
        for sub in ("labels", "features")
        for p in (case_dir / sub).glob("*.parquet")
        if (case_dir / sub).is_dir()
    )


def check(path: Path, *, require_sidecar: bool) -> tuple[str, str]:
    # 中文说明
    # 返回单项产物的 (status, detail)。状态为 ok、absent 或具体的失败状态。
    """Return (status, detail) for one artifact. Status is ok, absent or a failure."""
    if not sidecar_path(path).exists():
        return ("missing" if require_sidecar else "absent", "no digest sidecar")
    try:
        record = read_digest(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return "unreadable", str(exc)
    recorded = record.get("digest")
    if not recorded:
        return "no-digest", "sidecar records no digest"
    try:
        frame = pl.read_parquet(path)
        actual = value_digest(frame)
    except (OSError, KeyError, pl.exceptions.PolarsError) as exc:
        # 这里报告错误后继续检查，不再抛出异常。脚本的目的就是让你运行一次就能看到
        # 每项产物的检查结果，而被截断的 Parquet 文件
        # 正是应与其他问题一并列出的情况。
        return "unreadable", f"{type(exc).__name__}: {exc}"
    if actual != recorded:
        return "changed", f"hashes {actual}, sidecar records {recorded}"
    rows = record.get("n_rows")
    if rows is not None and int(rows) != frame.height:
        return "changed", f"{frame.height} rows, sidecar records {rows}"
    return "ok", recorded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-study", action="append", dest="case_studies")
    parser.add_argument(
        "--require-sidecar",
        action="store_true",
        help="fail on an artifact whose producer recorded nothing, not only on one that changed",
    )
    args = parser.parse_args()

    root = REPO_ROOT / "case_studies"
    names = args.case_studies or sorted(
        d.name for d in root.iterdir() if d.is_dir() and (d / "config" / "setup.yaml").exists()
    )

    failures: list[str] = []
    absent = 0
    verified = 0
    checked_any = False
    for name in names:
        # 按 notebook 使用的方式解析路径，这样，用 --case-study 创建的工作树
        # 就会通过符号链接读取正式产物，而不会去读取
        # 检出目录旁的空目录。
        for path in artifacts_for(get_case_study_dir(name, create=False)):
            checked_any = True
            rel = path
            status, detail = check(path, require_sidecar=args.require_sidecar)
            if status == "ok":
                verified += 1
            elif status == "absent":
                absent += 1
                # 显示文字：无伴随文件  `{rel}`
                print(f"  no sidecar  {rel}")
            else:
                failures.append(f"{rel}: {detail}")
                print(f"  {status.upper():10s} {rel}: {detail}")

    # 显示文字：`{verified}` 项核验通过，`{absent}` 项无伴随文件，`{len(failures)}` 项核验失败
    print(f"\n{verified} verified, {absent} without a sidecar, {len(failures)} failed")
    if not checked_any:
        # 显示文字：`{', '.join(names)}` 中的各个案例研究均未找到产物。创建工作树时若未指定 --case-study，就没有可供读取的 labels/ 或 features/ 目录。请使用 --case-study 重新创建工作树，或在包含这些目录的工作树中运行本脚本。
        print(
            "\nNo artifact was found for any of "
            f"{', '.join(names)}. A worktree built without --case-study has no "
            "labels/ or features/ to read; re-create it with --case-study, or run "
            "this from one that has them."
        )
        return 1
    if failures:
        # 显示文字：如果产物的哈希值与生成程序记录的值不一致，说明该产物自写入后已发生变化，因此用它训练出的任何模型所带的标识都无法反映其实际输入。请重新运行写入该产物的 notebook。
        print(
            "\nAn artifact that does not hash to what its producer recorded has changed since it "
            "was written, so anything trained on it carries an identity that does not describe "
            "its inputs. Re-run the notebook that writes it."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
