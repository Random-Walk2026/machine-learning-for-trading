# 中文说明
# Hugging Face（HF）缓存清单列出的模型和版本，必须与每周运行的笔记本实际锁定的内容完全一致。
#
# 每周任务的缓存键取自 `.github/weekly-hf-models.yaml` 的摘要，预取步骤也只下载这份文件列出的内容。笔记本一旦新增模型或改动锁定版本，而清单没有同步，两者就都错了。预取会漏掉新检查点，缓存键却原封不动，每周任务于是又要在共享 IP 的运行器上下载 1.3 GB，这正是缓存原本要消除的故障。
#
# 仓库中只有笔记本本身声明了这些模型。因此，本测试直接从笔记本源码中读取声明并进行比较。这是防止清单悄然过时的唯一检查。
"""The HF cache manifest must name exactly what the weekly notebooks pin.

The weekly job's cache key is a digest of `.github/weekly-hf-models.yaml`, and its
prefetch step downloads what that file lists. Both are wrong the moment a notebook
adds a model or moves a pin: the prefetch misses the new checkpoint, the key does
not change, and the weekly run goes back to downloading 1.3 GB on a shared-IP
runner, which is the failure the cache exists to remove.

Nothing in the repository declares these models except the notebooks themselves, so
this test reads them out of the notebook sources and compares. It is the only thing
that stops the manifest going stale silently.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "hf_prefetch.py"
_spec = importlib.util.spec_from_file_location("hf_prefetch", SCRIPT)
assert _spec and _spec.loader
hf_prefetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hf_prefetch)

MODELS, LOADER_FILES = hf_prefetch.load_manifest()
NOTEBOOKS = sorted({nb for m in MODELS for nb in m["notebooks"]})


def test_the_manifest_lists_some_models_and_some_notebooks() -> None:
    # 中文说明
    # 如果清单意外变空，其他断言都可能因为没有检查对象而自动通过。
    """A manifest that emptied out would make every other assertion vacuous."""
    assert MODELS
    assert NOTEBOOKS


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_each_notebook_pins_exactly_the_models_the_manifest_gives_it(notebook: str) -> None:
    source = ROOT / f"{notebook}.py"
    assert source.exists(), f"{notebook} is in the manifest but has no .py"
    pins = hf_prefetch.notebook_pins(source)

    expected_repos = sorted(m["repo_id"] for m in MODELS if notebook in m["notebooks"])
    expected_revisions = sorted({m["revision"] for m in MODELS if notebook in m["notebooks"]})

    # 精确比较修订版本。这些笔记本中的 40 位十六进制常量只用来锁定模型版本，所以新增模型或调整锁定值都会体现为差异。对仓库 ID 则只检查所需 ID 是否包含在其中，因为 `owner/name` 的形式也能匹配货币对、时区和列标签。笔记本多出这些字符串，并不意味着缓存有问题。
    assert pins["revisions"] == expected_revisions, (
        "the notebook pins a revision the manifest does not have: either a model was "
        "added or a pin moved, and the prefetch and cache key both read the manifest"
    )
    assert set(expected_repos) <= set(pins["repo_ids"]), (
        f"the manifest gives {notebook} a model its source never names"
    )


def test_every_weekly_tier_notebook_that_pins_a_model_is_in_the_manifest() -> None:
    # 中文说明
    # 如果每周运行的一份笔记本开始下载某个模型检查点，清单中就必须列出该笔记本。
    """A weekly notebook that starts downloading a checkpoint has to be listed."""
    import yaml

    overrides = yaml.safe_load((ROOT / "tests" / "overrides.yaml").read_text())
    weekly = [k for k, v in overrides.items() if isinstance(v, dict) and v.get("tier") == "weekly"]
    unlisted = []
    for stem in weekly:
        source = ROOT / f"{stem}.py"
        if not source.exists():
            continue
        # 判断依据是锁定的修订版本。这些笔记本加载模型时都会传入 `revision=`；40 位十六进制常量也不像仓库 ID 那样可能有其他含义。
        pins = hf_prefetch.notebook_pins(source)
        if pins["revisions"] and stem not in NOTEBOOKS:
            unlisted.append((stem, pins["revisions"]))
    assert not unlisted, f"weekly notebooks pin models that the manifest omits: {unlisted}"


def test_the_cache_key_follows_the_pins_and_not_the_ordering() -> None:
    # 中文说明
    # 将锁定版本纳入缓存键，才能避免每周重复下载。
    """Keying on the pins is what removes the weekly re-download."""
    key = hf_prefetch.cache_key(MODELS, LOADER_FILES)
    assert hf_prefetch.cache_key(list(reversed(MODELS)), LOADER_FILES) == key
    assert hf_prefetch.cache_key(MODELS, list(reversed(LOADER_FILES))) == key
    moved = [{**MODELS[0], "revision": "0" * 40}, *MODELS[1:]]
    assert hf_prefetch.cache_key(moved, LOADER_FILES) != key


def test_the_cache_key_changes_when_the_file_selection_changes() -> None:
    # 中文说明
    # 否则，按较窄的文件选择条件建立的缓存，可能被恢复到要求更多文件的运行中。
    #
    # 这样，缺失的权重只会在笔记本加载模型时才被发现，预取阶段却察觉不到。这正是缓存本应消除的问题。
    """Otherwise a cache built under a narrower selection restores into a wider run.

    The missing weights would then be discovered by a notebook at load time rather
    than by the prefetch, which is the failure the cache exists to remove.
    """
    narrower = [f for f in LOADER_FILES if f != "model*.safetensors"]
    assert narrower != LOADER_FILES
    assert hf_prefetch.cache_key(MODELS, narrower) != hf_prefetch.cache_key(MODELS, LOADER_FILES)


def test_a_manifest_without_a_file_selection_is_refused(tmp_path: Path) -> None:
    # 中文说明
    # 如果允许列表为空，snapshot_download 就会下载每一种权重格式。
    """An empty allow list makes snapshot_download take every weight format."""
    bad = tmp_path / "m.yaml"
    bad.write_text("models:\n  - repo_id: a/b\n    revision: " + "c" * 40 + "\n")
    with pytest.raises(ValueError, match="loader_files"):
        hf_prefetch.load_manifest(bad)


# 这份文件清单来自 Hub 在 2026-10-09 提供的元数据，对应 BAAI/bge-large-en-v1.5 锁定的修订 d4aa6901d3a41ba39fb536a557fa166f842b0e09。整个仓库有 4.019 GB，因为同一套权重以不同形式分发了三次；选择规则必须排除那三项各约 1.34 GB 的文件。
BGE_LARGE_FILES = [
    ".gitattributes",
    "1_Pooling/config.json",
    "README.md",
    "config.json",
    "config_sentence_transformers.json",
    "model.safetensors",
    "modules.json",
    "onnx/model.onnx",
    "pytorch_model.bin",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
]


def test_the_selection_keeps_one_weight_format_and_drops_the_others() -> None:
    # 中文说明
    # 通过 filter_repo_objects 应用选择规则，snapshot_download 内部使用的就是这个函数。
    """Applied through filter_repo_objects, which is what snapshot_download uses."""
    from huggingface_hub.utils import filter_repo_objects

    kept = sorted(filter_repo_objects(BGE_LARGE_FILES, allow_patterns=LOADER_FILES))
    assert "model.safetensors" in kept, "the loader would have no weights to read"
    assert "pytorch_model.bin" not in kept
    assert "onnx/model.onnx" not in kept


def test_the_selection_keeps_every_file_sentence_transformers_opens() -> None:
    # 中文说明
    # 这些文件只要少一个，即使缓存已经预热，也要到模型加载时才会失败，预取阶段不会报错。
    """A missing one of these fails at load time with a warm cache, not at prefetch."""
    from huggingface_hub.utils import filter_repo_objects

    kept = set(filter_repo_objects(BGE_LARGE_FILES, allow_patterns=LOADER_FILES))
    required = {
        "config.json",
        "config_sentence_transformers.json",
        "modules.json",
        "sentence_bert_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "1_Pooling/config.json",
    }
    assert required <= kept, f"the selection drops {sorted(required - kept)}"
