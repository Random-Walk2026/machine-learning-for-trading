#!/usr/bin/env python3
# 中文说明
# 预取每周运行的笔记本所锁定的模型检查点，并生成相应的缓存键。
#
# 原先的每周任务没有指定缓存目录，也没有缓存任何文件，每周一都要在全新容器中重新下载 BAAI/bge-large-en-v1.5（约 1.3 GB）。出错的正是这次下载：在编号为 37320316180 的运行中，02_domain_embeddings_comparison 的第 27 个单元格报告“couldn't connect to huggingface.co”，而同一任务中两个约 90 MB 的模型都顺利下载并通过了检查。
#
# 以下两个命令都读取 .github/weekly-hf-models.yaml：
#
# ``key``
#     对所有（repo_id, revision）配对以及所选文件的规则一起计算摘要，供 ``actions/cache`` 使用。只有锁定的版本或文件选择发生变化，缓存键才会改变，已预热的运行可以继续命中缓存。按日期分组的键会定期丢弃全部缓存，这正是本工具要消除的开销。如果只根据版本生成键，要求更大文件范围的运行又可能用到仅含较少文件的缓存。缓存键稳定并不保证缓存永久保留：GitHub 会删除超过七天无人访问的条目。因此，weekly-external.yml 每周会在三天里恢复该缓存。
#
# ``fetch``
#     对每个仓库，在锁定的修订版本上调用 ``snapshot_download``，只取加载器实际打开的文件。若不限范围，这四个仓库的内容共有 6.287 GB，因为每个都以三或四种格式提供权重。筛选后只有 1.659 GB。把已有的 2.655 GB 缓存算在内，全量和筛选两种方式均未超出仓库的 10 GB 缓存限制。筛选文件能留下更多可用空间，缩短传输时间。笔记本也锁定同一组修订版本，所以它们最终解析到的就是预取的版本。
#
# ``select``
#     列出每个锁定版本实际会选中哪些文件，以及各文件大小。它沿用 ``snapshot_download`` 的发现流程（``list_repo_files`` 和 ``filter_repo_objects``），但不会下载任何模型文件的内容。此命令需要联网，供修改选择模式时核查结果，不在 CI 中使用。
#
# ``revisions``
#     从各笔记本的源文件中读取它们锁定的修订版本，供清单测试使用。
"""Prefetch the weekly notebooks' pinned checkpoints, and name the cache key.

The weekly job set no cache directory and cached nothing, so every Monday
re-downloaded BAAI/bge-large-en-v1.5 (~1.3 GB) inside a fresh container. That
download is what failed: in run 37320316180 it raised "couldn't connect to
huggingface.co" at cell 27 of 02_domain_embeddings_comparison while two ~90 MB
models in the same job downloaded and passed.

Two commands, both reading .github/weekly-hf-models.yaml:

``key``
    A digest of the (repo_id, revision) pairs AND the file selection, for
    ``actions/cache``. It changes when a pin or the selection changes and at no other
    time, so a warm run is warm. A date-bucketed key would discard the whole cache on
    a schedule, which is the cost this removes; a key over the pins alone would serve
    a cache built under a narrower selection to a run that needs a wider one. The key
    being stable is not retention: GitHub deletes an entry nobody has accessed in over
    seven days, which is why weekly-external.yml restores it on three days a week.

``fetch``
    ``snapshot_download`` each repo at its pinned revision, restricted to the files
    the loaders open. Unrestricted, these four repositories are 6.287 GB because each
    ships its weights in three or four formats; the selection is 1.659 GB. Both figures
    fit the repository's 10 GB cache limit beside the 2.655 GB already there, so the
    selection buys headroom and transfer time rather than rescuing a breached cap. The
    notebooks pin the same revisions, so a prefetched revision is the one they
    resolve.

``select``
    List what the selection resolves to at each pinned revision, with sizes, through
    the same discovery path ``snapshot_download`` uses (``list_repo_files`` and
    ``filter_repo_objects``) and without downloading a single model body. Needs
    network; it is for checking a pattern change, not for CI.

``revisions``
    What each notebook pins, read from its source, for the manifest test.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

MANIFEST = Path(__file__).resolve().parents[1] / "weekly-hf-models.yaml"

# Hugging Face 仓库 ID 的形式为 `owner/name`。过滤时还要排除带斜杠的路径和文件名，否则清单测试会把数据文件误报为未登记的模型。
_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_NOT_A_REPO_ID = (".py", ".ipynb", ".json", ".csv", ".parquet", ".txt", ".md", ".yaml", ".yml")


def load_manifest(path: Path = MANIFEST) -> tuple[list[dict], list[str]]:
    # 中文说明
    # 模型及其文件选择规则共同构成同一份约定，两者须配套使用。
    """The models and the file selection, which are one contract and travel together."""
    manifest = yaml.safe_load(path.read_text())
    models = manifest["models"]
    missing = [m for m in models if not (m.get("repo_id") and m.get("revision"))]
    if missing:
        msg = f"{path} has entries without repo_id and revision: {missing}"
        raise ValueError(msg)
    loader_files = manifest.get("loader_files") or []
    if not loader_files:
        # 选择范围为空时，snapshot_download 会获取所有文件，也就是 6.287 GB 的全部内容。本清单就是为了避免这一开销，所以应拒绝空选择，避免悄然扩大下载范围。
        msg = f"{path} declares no loader_files, so the prefetch would download every format"
        raise ValueError(msg)
    return models, loader_files


def cache_key(models: list[dict], loader_files: list[str]) -> str:
    # 中文说明
    # 基于锁定版本和文件选择规则计算摘要，两者各自的排列顺序均不影响结果。
    #
    # 把选择规则纳入缓存键是有意为之。否则，只含较少匹配文件的缓存也会恢复到需要更多文件的运行中；预取阶段无法发现缺失，只能等到笔记本加载时才暴露问题。
    """A digest of the pins and the selection, stable across orderings of either.

    The selection is in the key deliberately. Without it, a cache populated under a
    narrower pattern list restores into a run that needs a wider one, and the missing
    files are discovered by a notebook at load time rather than by the prefetch.
    """
    pairs = sorted(f"{m['repo_id']}@{m['revision']}" for m in models)
    return hashlib.sha256("\n".join([*pairs, "--", *sorted(loader_files)]).encode()).hexdigest()[
        :16
    ]


def notebook_pins(notebook_py: Path) -> dict[str, list[str]]:
    # 中文说明
    # 读取笔记本源文件中出现的仓库 ID 和用 40 位十六进制数表示的修订版本。
    #
    # 以两个集合分别读取，因为三本笔记本表示对应关系的方式各不相同，分别使用了字典字面量、两个模块常量和 ``revision=`` 关键字参数。比较集合足以检出新增模型或变更的锁定版本，无须解析每一种对应关系的写法。
    """The repo ids and 40-hex revisions a notebook's source names.

    Read as two sets rather than paired up, because the three notebooks spell the
    pairing three different ways: a dict literal, two module constants, and a
    ``revision=`` keyword. Comparing sets catches a new model or a moved pin without
    this having to understand any of those shapes.
    """
    tree = ast.parse(notebook_py.read_text())
    strings = {
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    return {
        "repo_ids": sorted(
            s for s in strings if _REPO_ID.match(s) and not s.endswith(_NOT_A_REPO_ID)
        ),
        "revisions": sorted(s for s in strings if _REVISION.match(s)),
    }


def fetch(models: list[dict], loader_files: list[str]) -> int:
    from huggingface_hub import snapshot_download

    for m in models:
        # 显示文字：正在预取 `{m['repo_id']}`@`{m['revision']}`（`{len(loader_files)}` 个匹配模式）
        print(
            f"prefetching {m['repo_id']}@{m['revision']} ({len(loader_files)} patterns)", flush=True
        )
        path = snapshot_download(
            repo_id=m["repo_id"],
            revision=m["revision"],
            allow_patterns=loader_files,
        )
        print(f"  -> {path}", flush=True)
    return 0


def select(models: list[dict], loader_files: list[str]) -> int:
    # 中文说明
    # 通过实际的文件发现流程列出匹配结果，无须下载文件内容。
    """What the selection resolves to, through the real discovery path, no bodies."""
    import urllib.request

    from huggingface_hub import HfApi
    from huggingface_hub.utils import filter_repo_objects

    api = HfApi()
    whole = chosen = 0
    for m in models:
        repo, rev = m["repo_id"], m["revision"]
        meta = json.loads(
            urllib.request.urlopen(  # noqa: S310 - the Hub's own metadata endpoint
                f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
            ).read()
        )
        sizes = {s["rfilename"]: (s.get("size") or 0) for s in meta["siblings"]}
        files = api.list_repo_files(repo, revision=rev)
        kept = sorted(filter_repo_objects(files, allow_patterns=loader_files))
        if not any(f.endswith(".safetensors") for f in kept):
            # 显示文字：::error::`{repo}`@`{rev}` 选中的文件不含模型权重：`{kept}`
            print(f"::error::{repo}@{rev} selection has no weights: {kept}")
            return 1
        whole += sum(sizes.values())
        chosen += sum(sizes.get(f, 0) for f in kept)
        print(f"{repo}@{rev[:8]}")
        # 显示文字：整个仓库 `{sum(sizes.values()) / 1000000.0:9.1f}` MB（`{len(files)}` 个文件）
        print(f"   whole repo {sum(sizes.values()) / 1e6:9.1f} MB ({len(files)} files)")
        # 显示文字：选中文件 `{sum((sizes.get(f, 0) for f in kept)) / 1000000.0:9.1f}` MB（`{len(kept)}` 个文件）
        print(
            f"   selected   {sum(sizes.get(f, 0) for f in kept) / 1e6:9.1f} MB ({len(kept)} files)"
        )
        print(f"   skipped    {sorted(set(files) - set(kept))}")
    # 显示文字：总计从 `{whole / 1000000000.0:.3f}` GB 减至 `{chosen / 1000000000.0:.3f}` GB（节省 `{(whole - chosen) / 1000000000.0:.3f}` GB）
    print(
        f"\ntotal {whole / 1e9:.3f} GB -> {chosen / 1e9:.3f} GB (saves {(whole - chosen) / 1e9:.3f} GB)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("key", "fetch", "select", "revisions"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args(argv)

    models, loader_files = load_manifest(args.manifest)
    if args.command == "key":
        print(cache_key(models, loader_files))
        return 0
    if args.command == "revisions":
        print(json.dumps({"models": models, "loader_files": loader_files}, indent=2))
        return 0
    if args.command == "select":
        return select(models, loader_files)
    return fetch(models, loader_files)


if __name__ == "__main__":
    sys.exit(main())
