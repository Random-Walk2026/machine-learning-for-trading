# 中文说明
# 检查已提交笔记本中读者实际会看到的内容。
#
# 已提交的 ``.ipynb`` 文件曾把以下五类问题暴露给读者：
#
# * 单元格输出和 papermill 元数据写入了机器专用的绝对路径，例如 ``/home/<user>/...`` 和 ``/tmp`` 下的临时工作目录。
# * papermill 给每个单元格都加上空的 ``tags: []``，导致笔记本与 jupytext 配对的 ``.py`` 不同步，JupyterLab 拒绝打开笔记本（公开议题 #372）。
# * Plotly 图只保存为 ``application/json`` 数据，没有并列保存 ``image/png`` 或 ``text/html``。GitHub 的笔记本查看器无法渲染，于是读者只看到折叠的 JSON 树，看不到图表。笔记本在无图形界面或 CI 中按 ``PLOTLY_RENDERER=json`` 执行而没有使用默认的 ``plotly_mimetype+png`` 渲染器时，就会出现这种情况。
# * 上述清理工具误删了 PNG 的 base64 编码中偶然出现的 ``/app/``，破坏了图像，使编码无法解码。
# * 图下方出现了一段标准错误输出（stderr），提示笔记本覆盖了仓库的绘图设置，例如 ``matplotlibrc`` 指定的布局引擎或 ``utils.style`` 提供的显示方式。读者原应看到图注的位置，却显示了关于仓库内部配置的警告。
#
# 各项测试会扫描 Git 跟踪的全部 ``.ipynb``，并指出可用于修复问题的脚本。
"""Guards on what committed notebooks expose to readers.

Five hygiene defects have reached readers from committed ``.ipynb`` files:

* machine-specific absolute paths baked into cell outputs and papermill
  metadata - ``/home/<user>/...``, and a scratch root under ``/tmp``,
* an empty ``tags: []`` stamped on every cell by papermill, which desynced the
  notebook from its jupytext-paired ``.py`` and made JupyterLab refuse to open
  it (public issue #372), and
* a plotly figure serialized as a bare ``application/json`` payload with no
  ``image/png`` (and no ``text/html``) sibling, which GitHub's notebook viewer
  cannot render: the reader sees a collapsed JSON tree instead of the chart.
  This happens when a notebook is executed with ``PLOTLY_RENDERER=json`` (the
  headless/CI recipe) instead of the default ``plotly_mimetype+png`` renderer, and
* a figure destroyed by the sanitizer above, which deleted a chance ``/app/`` out
  of a base64 PNG payload and left an encoding that no longer decodes, and
* a stderr block under a figure saying the notebook overrode the repository's own
  figure setup - the layout engine ``matplotlibrc`` sets, or the display path
  ``utils.style`` provides. The reader sees a warning about the repository's
  plumbing where the figure's caption should be.

Each test scans every tracked ``.ipynb`` and names the script that fixes it.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))

from sanitize_notebook_paths import (  # noqa: E402
    BINARY_MIME,
    _iter_notebooks,
    iter_committed_notebooks,
    sanitize_notebook,
    sanitize_text,
)
from strip_empty_cell_tags import paired_py_has_fossil, strip_text  # noqa: E402


def test_strip_empty_cell_tags_handles_a_metadata_only_tag():
    raw = '{\n "metadata": {\n  "tags": []\n },\n "source": []\n}\n'
    cleaned, count = strip_text(raw)
    assert count == 1
    assert '"tags"' not in cleaned


def test_no_machine_specific_paths_in_committed_notebooks() -> None:
    # 中文说明
    # 只检查输出和元数据。`source` 中的路径可能参与实际运行。
    #
    # 即使笔记本源码里也有同样的路径，输出中暴露的路径仍要计数。清理工具会跳过这类路径以避免误改源码。如果不纳入统计，读者在已提交的输出中明明能看到路径，检查却会报告仓库干净。工具放弃自动修复，并不代表问题不存在。
    """Outputs and metadata only. A path in `source` may be load bearing.

    A leak the notebook's source also contains counts too. The sanitizer skips
    those rather than rewriting them, so leaving them out of this count would
    let a leak the reader can plainly see sit in a committed output while the
    gate reported the repository clean - the tool declining to fix something is
    not the same as there being nothing to fix.
    """
    offenders: list[str] = []
    for nb in iter_committed_notebooks():
        raw = nb.read_text(encoding="utf-8")
        _, n, skipped = sanitize_notebook(raw)
        if n or skipped:
            note = f"{n}" + (f", {len(skipped)} the sanitizer cannot rewrite" if skipped else "")
            offenders.append(f"{nb.relative_to(REPO_ROOT)} ({note})")
    assert not offenders, (
        "Notebooks leak machine-specific absolute paths in their committed "
        "outputs/metadata. Run `uv run python .github/scripts/sanitize_notebook_paths.py` "
        "to fix; a leak it reports as unrewritable has to be removed by hand or by "
        "re-executing the notebook:\n  " + "\n  ".join(offenders)
    )


def test_a_scratch_root_under_tmp_is_rewritten() -> None:
    # 中文说明
    # 智能体的临时工作路径，以及在 /tmp 下执行的暂存笔记本路径，都属于泄露。
    """An agent scratchpad and a staging notebook executed from /tmp are both leaks."""
    scratchpad = (
        "/tmp/claude-1000/-home-someone-ml4t-agents/"
        "adaaf42e-c336-4616-bea6-f139792daf17/scratchpad/nb.ipynb"
    )
    assert sanitize_text(scratchpad)[0] == "~/scratch/nb.ipynb"
    assert sanitize_text("/tmp/dpgan_final_out.ipynb")[0] == "~/scratch/dpgan_final_out.ipynb"


def test_the_documented_test_output_directory_is_not_rewritten() -> None:
    # 中文说明
    # `/tmp/ml4t-test-output` 是实际配置，与单台机器的目录布局无关。
    #
    # `AGENTS.md` 的“Output isolation”（输出隔离）一节要求测试写入此处。笔记本打印这个路径，是在告诉读者结果存放在哪里。改写它就会重演纯文本清理工具曾在 `02_financial_data_universe/16_provider_comparison` 中误改 `/app` 挂载路径的问题。
    """`/tmp/ml4t-test-output` is real configuration, not one machine's layout.

    `AGENTS.md` ("Output isolation") makes tests write there, so a notebook
    printing it is telling the reader where its output went. Rewriting it would
    repeat the mistake the raw-text sanitizer made with the `/app` mount path in
    `02_financial_data_universe/16_provider_comparison`.
    """
    for path in (
        "/tmp/ml4t-test-output/ch04_kalshi/kalshi_features.parquet",
        "/tmp/ml4t-test-output-ch15/ch15_momentum_causal_trading/artifacts.json",
    ):
        assert sanitize_text(path) == (path, 0)


def test_an_ipython_cell_path_is_not_rewritten() -> None:
    # 中文说明
    # `/tmp/ipykernel_<pid>/<hash>.py` 是 IPython 在任意内核中为单元格使用的名称。
    #
    # 这里面包含的是进程 ID，没有用户名或目录布局。它会出现在回溯和警告中，主要用途是定位行号。改写路径根部会破坏读者可能要追踪的位置。
    """`/tmp/ipykernel_<pid>/<hash>.py` is what IPython calls a cell in any kernel.

    It carries a process id, not a user or a directory layout, and it appears
    inside tracebacks and warnings where the line number is the point. Rewriting
    the root would corrupt a location a reader may need to follow.
    """
    frame = "/tmp/ipykernel_790523/2252327757.py:76: FutureWarning"
    assert sanitize_text(frame) == (frame, 0)


def test_an_already_rewritten_path_is_not_rewritten_again() -> None:
    # 中文说明
    # `/tmp` 规则匹配文件系统根目录下的这个路径，不匹配任意位置的 `tmp` 路径段。
    #
    # `~/.claude/jobs/<id>/tmp/run.ipynb` 是应用 `/home/<user>/` 规则后的路径。如果 `/tmp/` 规则不限制匹配位置，就会在其中间再插入一个 `~`。这正是规则使用后行断言的原因。
    """The `/tmp` rules match a filesystem root, not the segment `tmp` anywhere.

    `~/.claude/jobs/<id>/tmp/run.ipynb` is what the `/home/<user>/` rule leaves
    behind. An unanchored `/tmp/` rule would splice a second `~` into the middle
    of it, which is why the rules carry a lookbehind.
    """
    nested = "~/.claude/jobs/7c96381e/tmp/dpgan_final_out.ipynb"
    assert sanitize_text(nested) == (nested, 0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # 新渲染输出中出现的绝对路径写法。
        ("/home/stefan/ml4t/public-teach-e/10_text/out.parquet", "10_text/out.parquet"),
        (
            "/home/runner/ml4t/public/16_strategy_simulation/fig.png",
            "16_strategy_simulation/fig.png",
        ),
        # 自引入工作树以来，通用 `~/ml4t/` 规则产生的 `~/` 写法；下游检查一直无法识别它。
        ("~/ml4t/public-s6-us_equities_panel/out.parquet", "out.parquet"),
        (
            "~/ml4t/public/16_strategy_simulation/output/fig.png",
            "16_strategy_simulation/output/fig.png",
        ),
        ("~/ml4t/public-teach-b6/a/b.csv", "a/b.csv"),
        ("Saved summary to: ~/ml4t/public-gpu-flags/x.parquet", "Saved summary to: x.parquet"),
    ],
)
def test_a_worktree_root_is_rewritten_in_both_spellings(text: str, expected: str) -> None:
    # 中文说明
    # 工作树本身就是仓库根目录，因此其路径应写成相对于仓库的路径。
    #
    # 这里尤其要检查第二种写法。通用的 `/home/[^/]+/ml4t/` 规则会把第一种写法变成 `~/ml4t/public-teach-e/x`，而本模块的 CI 检查和 `nbcheck` 都只识别 `/home/` 写法。结果是路径泄露在清理工具运行前还可以检测，运行后反而无法检测。
    """A worktree is a repo root, so its paths come out repo-relative.

    The second spelling is the one that matters here. `~/ml4t/public-teach-e/x` is
    what the generic `/home/[^/]+/ml4t/` rule produced from the first, and neither
    this module's CI guard nor `nbcheck` could match it - both look for the
    `/home/` form. So the leak was detectable right up until the tool whose job is
    to remove it ran, and undetectable afterwards.
    """
    assert sanitize_text(text) == (expected, 1)


@pytest.mark.parametrize(
    "text",
    [
        # `public` 必须占据完整的路径段。只写 `public[^/]*` 会把这个例子也误匹配进去。
        "~/ml4t/publications/paper.pdf",
        # 该目录与各工作树同级，本身不是工作树。
        "~/ml4t/case_studies/etfs/run_log/registry.db",
        "~/ml4t/",
        # 末尾没有斜杠，因此它不构成路径前缀，也没有可剥离的部分。
        "~/ml4t/public",
        "the public filings dataset",
    ],
)
def test_a_worktree_rule_does_not_eat_its_neighbours(text: str) -> None:
    assert sanitize_text(text) == (text, 0)


def test_the_sanitizer_reports_a_string_it_cannot_safely_rewrite() -> None:
    # 中文说明
    # 输出中与源码共有的泄露路径应跳过改写，并在报告中点名。
    #
    # 直接编辑原始文本可让差异只包含被替换的路径，但一段字符串同时出现在源码和输出中时，这种编辑就无法区分两者。遇到这种情况可以跳过，但必须报告。
    """A leak the source shares is skipped, not rewritten, and it is named.

    The raw-text edit is what keeps the diff to the replaced paths, and it is
    also what makes a string that appears in both places ambiguous. Skipping is
    the safe answer; going quiet about it is not.
    """
    shared = "/home/someone/ml4t/code/data/prices.parquet"
    raw = json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "source": [f'pl.read_parquet("{shared}")'],
                    "outputs": [{"output_type": "stream", "text": [shared]}],
                }
            ],
            "metadata": {},
        }
    )

    new, replaced, skipped = sanitize_notebook(raw)

    assert skipped == [shared]
    assert replaced == 0
    assert new == raw


def test_the_sanitizer_leaves_an_image_payload_alone_when_it_encodes_app() -> None:
    # 中文说明
    # base64 编码中偶然含有 ``/app/``，删除它会破坏图像。
    #
    # 此处使用真实受损数据构造测试：``case_studies/etfs/05_evaluation`` 的第 33 个单元格含有一个长 244,684 个字符的 PNG 编码，恰好出现一次 ``/app/``。删除后只剩 244,679 个字符，长度不再是四的倍数，无法解码。整个过程没有抛出异常，页面仅显示损坏的图像。测试使用真实 PNG 文件头，使运行前的数据有效；填充部分确保总长度能被四整除。
    """base64 contains ``/app/`` by chance, and deleting it destroys the figure.

    Built from the payload that was actually damaged: cell 33 of
    ``case_studies/etfs/05_evaluation`` carried a 244,684-character PNG holding one
    chance ``/app/``, and removing it left 244,679 characters, which is not a
    multiple of four and does not decode. Nothing raised - the page simply showed a
    broken image. The header is a real PNG so the payload is valid before the run,
    and the padding is chosen to keep the length divisible by four.
    """
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode()
    payload = png + "/app/" + "A" * 7
    assert len(payload) % 4 == 0
    base64.b64decode(payload, validate=True)

    raw = json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "source": ["fig.show()"],
                    "outputs": [
                        {
                            "output_type": "display_data",
                            "data": {"image/png": payload, "text/plain": ["/app/figure.py"]},
                            "metadata": {},
                        }
                    ],
                }
            ],
            "metadata": {},
        }
    )

    new, replaced, skipped = sanitize_notebook(raw)

    assert skipped == []
    # 并列的 text/plain 输出含有真正的容器路径，仍应正常改写。
    assert replaced == 1
    rewritten = json.loads(new)["cells"][0]["outputs"][0]["data"]
    assert rewritten["text/plain"] == ["figure.py"]
    assert rewritten["image/png"] == payload
    base64.b64decode(rewritten["image/png"], validate=True)


def test_the_sanitizer_leaves_an_image_payload_alone_when_it_encodes_tmp() -> None:
    # 中文说明
    # `/tmp` 和 `/app/` 规则面临相同的问题，因为它们的字符都在 base64 字母表内。
    #
    # `t`、`m`、`p` 与 `a`、`p` 一样，都是 base64 字符。限制匹配文件系统根目录的后行断言也无济于事，因为 `+` 和 `/` 同属该字母表，也都满足断言。于是长编码中可能像出现 `/app/` 一样偶然出现 `/tmp/`，将其替换为 `~/scratch/` 同样会破坏图像，和之前删去五个字符的结果一样。真正能阻止误改的是 MIME 类型过滤，因此这里要单独测试，不能从 `/app/` 的用例推断。
    """The `/tmp` rules carry the same exposure as the `/app/` one, by the same alphabet.

    `t`, `m` and `p` are as much a part of base64 as `a` and `p` are, and the
    filesystem-root lookbehind does not help: `+` and `/` are both in the alphabet
    and both satisfy it. So `/tmp/` occurs inside a long payload by chance exactly
    as `/app/` does, and rewriting it to `~/scratch/` would corrupt the image just
    as deleting five characters did. What prevents it is the MIME filter, not the
    anchor - which is why this is pinned separately rather than assumed from the
    `/app/` case.
    """
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode()
    payload = png + "A+/tmp/dpgan" + "A" * 4
    assert len(payload) % 4 == 0
    base64.b64decode(payload, validate=True)
    # 同一个字符串出现在编码数据之外时才是泄露，规则应在该处生效。
    assert sanitize_text("/tmp/dpgan")[1] == 1

    raw = json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "source": ["fig.show()"],
                    "outputs": [
                        {
                            "output_type": "display_data",
                            "data": {"image/png": payload, "text/plain": ["/tmp/dpgan.ipynb"]},
                            "metadata": {},
                        }
                    ],
                }
            ],
            "metadata": {},
        }
    )

    new, replaced, skipped = sanitize_notebook(raw)

    assert skipped == []
    assert replaced == 1
    rewritten = json.loads(new)["cells"][0]["outputs"][0]["data"]
    assert rewritten["text/plain"] == ["~/scratch/dpgan.ipynb"]
    assert rewritten["image/png"] == payload
    base64.b64decode(rewritten["image/png"], validate=True)


def test_no_committed_notebook_carries_an_image_that_stopped_decoding() -> None:
    # 中文说明
    # 此前规则造成的损坏可以检测，因此这里要检查它。
    """The damage the rule above caused is detectable, so it is checked for."""
    broken: list[str] = []
    for nb in iter_committed_notebooks():
        parsed = json.loads(nb.read_text(encoding="utf-8"))
        for index, cell in enumerate(parsed.get("cells", [])):
            for output in cell.get("outputs", []):
                for mime, value in (output.get("data") or {}).items():
                    if mime not in BINARY_MIME:
                        continue
                    text = value if isinstance(value, str) else "".join(value)
                    try:
                        base64.b64decode(text, validate=True)
                    except (binascii.Error, ValueError):
                        broken.append(f"{nb.relative_to(REPO_ROOT)} cell {index} {mime}")
    assert not broken, (
        f"{len(broken)} committed image payload(s) no longer decode: {broken[:5]}. "
        "Re-run the notebook; the payload cannot be repaired in place."
    )


# 记录仍留有空标签的笔记本。案例正式发布时这份清单一次清空：原有各项都只出现在代码仓库的产物中，发布版笔记本均未携带这些空标签，因此无需逐项清除。此后清单只能缩短，下方第二项测试负责保证这一点。
KNOWN_DESYNCED: frozenset[str] = frozenset()


def _empty_tag_offenders() -> dict[str, int]:
    # 中文说明
    # 对于配对 .py 文件中没有这些空标签的笔记本，以 {relative path: count} 记录各笔记本中此类空标签的数量。
    """{relative path: count} for notebooks whose paired .py lacks the empty tags."""
    out: dict[str, int] = {}
    for nb in iter_committed_notebooks():
        if paired_py_has_fossil(nb):
            continue  # 配对的两侧一致；仅剥离一侧的标签反而会破坏同步
        _, n = strip_text(nb.read_text(encoding="utf-8"))
        if n:
            out[str(nb.relative_to(REPO_ROOT))] = n
    return out


def test_no_empty_cell_tags_in_committed_notebooks() -> None:
    # 中文说明
    # 空的 `tags: []` 会让笔记本与 .py 失去同步，导致 JupyterLab 无法打开。
    """Empty `tags: []` desyncs a notebook from its .py, so JupyterLab won't open it."""
    offenders = [f"{p} ({n})" for p, n in _empty_tag_offenders().items() if p not in KNOWN_DESYNCED]
    assert not offenders, (
        "Notebooks carry empty `tags: []` cell metadata their paired .py lacks, so "
        "JupyterLab shows a 'File Load Error' instead of the notebook (cf. public "
        "#372). Run `uv run python .github/scripts/strip_empty_cell_tags.py` to fix:\n  "
        + "\n  ".join(offenders)
    )


def test_known_desynced_list_has_no_stale_entries() -> None:
    # 中文说明
    # 待处理清单只能缩短：修复后的笔记本必须从中移除。
    #
    # 若某项对应的笔记本不存在，直接忽略，无需视作过期条目：此文件会镜像到公共仓库，而该仓库只包含部分案例。
    """The debt list must only shrink: a fixed notebook has to leave it.

    Entries whose notebook is absent are ignored, not stale: this file is mirrored
    to the public repo, which ships only a subset of the case studies.
    """
    offenders = _empty_tag_offenders()
    stale = sorted(e for e in KNOWN_DESYNCED - set(offenders) if (REPO_ROOT / e).exists())
    assert not stale, (
        "These notebooks are listed in KNOWN_DESYNCED but are now clean. Remove them "
        "from the list in this file so it cannot silently mask a regression:\n  "
        + "\n  ".join(stale)
    )


# 此清单列出已提交输出中仅以 `application/json` 保存 Plotly 图形、缺少并列 `image/png` 或 `text/html` 的笔记本。GitHub 因而显示 JSON 树，无法显示图。它们均以 `PLOTLY_RENDERER=json` 执行过。修复时需进入各自文档指定的环境，用默认渲染器重新执行（`utils.__init__` 设置 `plotly_mimetype+png`，包括基准测试镜像在内的各相关环境中都安装了 kaleido），从而输出 GitHub 所需的 `image/png`。下方配套测试要求清单只能缩短。目前清单为空，所有已提交的笔记本都能渲染。
KNOWN_UNRENDERABLE: frozenset[str] = frozenset()


def _is_plotly_figure_spec(payload: object) -> bool:
    # 中文说明
    # Plotly 图形序列化为 JSON 后，是带有 `data` 和 `layout` 的字典。
    """A plotly figure serialized to JSON is a dict carrying `data` and `layout`."""
    return isinstance(payload, dict) and "data" in payload and "layout" in payload


def _unrenderable_plotly_offenders() -> dict[str, int]:
    # 中文说明
    # 按笔记本相对路径统计 GitHub 无法渲染的 Plotly 图形数量，记为 {relative path: figure count}。
    #
    # 如果一项输出是 Plotly 图形（`application/json` 中含有 `data` 和 `layout` 的图形描述，或 MIME 类型为 `application/vnd.plotly.v1+json`），且没有可供回退显示的并列 `image/png` 或 `text/html` 表示，就判定该图形无法渲染。
    """{relative path: figure count} for plotly figures GitHub cannot render.

    A figure output is unrenderable if it is a plotly figure (a `data`+`layout`
    spec under `application/json`, or an `application/vnd.plotly.v1+json` mime)
    that carries neither an `image/png` nor a `text/html` sibling to fall back on.
    """
    out: dict[str, int] = {}
    for nb_path in iter_committed_notebooks():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        count = 0
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            for output in cell.get("outputs", []):
                data = output.get("data", {})
                if "image/png" in data or "text/html" in data:
                    continue
                is_plotly = "application/vnd.plotly.v1+json" in data or _is_plotly_figure_spec(
                    data.get("application/json")
                )
                if is_plotly:
                    count += 1
        if count:
            out[str(nb_path.relative_to(REPO_ROOT))] = count
    return out


def test_no_unrenderable_plotly_figures_in_committed_notebooks() -> None:
    # 中文说明
    # 仅以 `application/json` 保存的 Plotly 图无法在 GitHub 上渲染。
    """Plotly figures stored as bare `application/json` do not render on GitHub."""
    offenders = [
        f"{p} ({n})"
        for p, n in _unrenderable_plotly_offenders().items()
        if p not in KNOWN_UNRENDERABLE
    ]
    assert not offenders, (
        "Notebooks commit plotly figures as a bare `application/json` payload with "
        "no `image/png`, so GitHub renders a JSON tree instead of the chart. Re-execute "
        "the notebook in its documented environment with the DEFAULT plotly renderer "
        "(do NOT set `PLOTLY_RENDERER=json`), which emits the `image/png` via kaleido:\n  "
        + "\n  ".join(offenders)
    )


def test_known_unrenderable_list_has_no_stale_entries() -> None:
    # 中文说明
    # 待处理清单只能缩短：修复后的笔记本必须从中移除。
    #
    # 若某项对应的笔记本不存在，直接忽略，无需视作过期条目：此文件会镜像到公共仓库，而该仓库只包含部分案例。
    """The debt list must only shrink: a fixed notebook has to leave it.

    Entries whose notebook is absent are ignored, not stale: this file is mirrored
    to the public repo, which ships only a subset of the case studies.
    """
    offenders = _unrenderable_plotly_offenders()
    stale = sorted(e for e in KNOWN_UNRENDERABLE - set(offenders) if (REPO_ROOT / e).exists())
    assert not stale, (
        "These notebooks are listed in KNOWN_UNRENDERABLE but their plotly figures now "
        "render. Remove them from the list in this file so it cannot silently mask a "
        "regression:\n  " + "\n  ".join(stale)
    )


# 下面三类 matplotlib 提示出现在笔记本尝试覆盖仓库绘图设置、却无法按预期生效时。它们仅涉及绘图配置，不提供有关数据的信息，却各自以 stderr 块出现在本应显示图注的位置。
#
# 这项检查特意允许渲染结果中出现 stderr。ConvergenceWarning、除零引发的 RuntimeWarning、ARCH 插值提示——这些诊断信息是拟合模型表明自己未收敛的唯一渠道。含有 stderr 块的 48 个笔记本中，有 34 个带有此类信息。如果检查把这些信息也判为违规，就会迫使作者重新使用 `warnings.filterwarnings("ignore")`。此前缩小笔记本前导代码规范的适用范围，正是为了消除这种做法。
HOUSE_FIGURE_WARNINGS = (
    # 在全局 `figure.constrained_layout.use: True` 设置之上调用 `fig.tight_layout()`。
    "The figure layout has changed to tight",
    # 在同一设置下调用 `fig.subplots_adjust()`：既会发出警告，间距设置也会被丢弃。
    "incompatible with subplots_adjust",
    # 单独调用 `fig.show()`，跳过了 `show_with_alt(fig, alt)`。
    "FigureCanvasAgg is non-interactive",
)

# 此清单列出已提交的输出中带有此类警告的笔记本。移除有问题的调用、再次执行后，应将该笔记本从清单删除。由于改动涉及代码单元，必须执行一次；这一步并入笔记本原本就需要的重跑，无须专门另排一次。下方配套测试要求清单只能缩短。
KNOWN_HOUSE_FIGURE_WARNINGS = frozenset(
    {
        "23_knowledge_graphs/02_supply_chain_kg_construction_qwen25_rerun.ipynb",
        "23_knowledge_graphs/02_supply_chain_kg_construction_qwen3.ipynb",
        "23_knowledge_graphs/08_8k_event_extraction_qwen3.ipynb",
        "case_studies/fx_pairs/19_strategy_analysis.ipynb",
    }
)


def _house_figure_warning_offenders() -> dict[str, int]:
    # 中文说明
    # 对于含有仓库绘图设置警告的渲染结果，按相对路径记录警告出现的次数，记为 {relative path: occurrence count}。
    """{relative path: occurrence count} for renders carrying a house figure warning."""
    out: dict[str, int] = {}
    for nb_path in iter_committed_notebooks():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        count = 0
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            for output in cell.get("outputs", []):
                if output.get("output_type") != "stream" or output.get("name") != "stderr":
                    continue
                text = "".join(output.get("text", []))
                count += sum(text.count(sign) for sign in HOUSE_FIGURE_WARNINGS)
        if count:
            out[str(nb_path.relative_to(REPO_ROOT))] = count
    return out


def test_no_house_figure_warnings_in_committed_notebooks() -> None:
    # 中文说明
    # 渲染结果不应向读者显示笔记本覆盖了仓库内部绘图设置的警告。
    """A render must not tell the reader the notebook overrode the house figure setup."""
    offenders = [
        f"{p} ({n})"
        for p, n in _house_figure_warning_offenders().items()
        if p not in KNOWN_HOUSE_FIGURE_WARNINGS
    ]
    assert not offenders, (
        "These committed renders carry a stderr block from a notebook overriding the "
        "repository's figure setup. `matplotlibrc` sets the layout engine for every "
        "figure, so drop the second layout pass (`fig.tight_layout()`, "
        "`fig.subplots_adjust()`) rather than re-laying the figure out; and display "
        "with `show_with_alt(fig, alt)` from `utils.style` rather than a bare "
        "`fig.show()`. Then re-execute:\n  " + "\n  ".join(offenders)
    )


def test_known_house_figure_warning_list_has_no_stale_entries() -> None:
    # 中文说明
    # 待处理清单只能缩短：已重新执行并消除警告的笔记本必须从中移除。
    #
    # 若某项对应的笔记本不存在，直接忽略，无需视作过期条目：此文件会镜像到公共仓库，而该仓库只包含部分案例。
    """The debt list must only shrink: a re-executed notebook has to leave it.

    Entries whose notebook is absent are ignored, not stale: this file is mirrored
    to the public repo, which ships only a subset of the case studies.
    """
    offenders = _house_figure_warning_offenders()
    stale = sorted(
        e for e in KNOWN_HOUSE_FIGURE_WARNINGS - set(offenders) if (REPO_ROOT / e).exists()
    )
    assert not stale, (
        "These notebooks are listed in KNOWN_HOUSE_FIGURE_WARNINGS but their renders are "
        "now clean. Remove them from the list in this file so it cannot silently mask a "
        "regression:\n  " + "\n  ".join(stale)
    )


def test_a_gitignored_staging_notebook_is_out_of_scope(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 读者不会收到 papermill 自己的临时文件。
    #
    # 每次执行都会在笔记本旁暂存 `.<name>.papermill.<pid>.ipynb`，运行被终止时，临时文件会遗留。Git 已将其忽略，而文件里恰好都是这些检查要找的内容。因此扫描它会让最近运行过笔记本的工作副本检查失败，CI 用新克隆的仓库却能通过。尚未被 Git 跟踪、同时*未被忽略*的笔记本可能即将提交，仍在这里所讨论的检查范围内。
    """Papermill's own scratch is not something a reader can ever receive.

    Every execution stages `.<name>.papermill.<pid>.ipynb` beside the notebook and
    leaves it behind when the run is killed. It is gitignored, and it holds exactly
    what these guards look for, so scanning it made the gate fail on any working copy
    that had run a notebook recently while CI, cloning fresh, passed. An untracked
    notebook that is *not* ignored is on its way to being committed and stays in scope.
    """
    import subprocess

    import sanitize_notebook_paths as sut

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("*.papermill.*.ipynb\n", encoding="utf-8")
    leak = json.dumps({"cells": [], "metadata": {"papermill": {"output_path": "/tmp/x.ipynb"}}})
    (tmp_path / ".08a_ipca.papermill.579074.ipynb").write_text(leak, encoding="utf-8")
    (tmp_path / "16_new_notebook.ipynb").write_text(leak, encoding="utf-8")

    monkeypatch.setattr(sut, "REPO_ROOT", tmp_path)
    found = {p.name for p in sut._iter_notebooks()}

    assert found == {"16_new_notebook.ipynb"}


def test_an_untracked_notebook_is_not_committed_content() -> None:
    # 中文说明
    # 上述四项检查针对“已提交”文件，因此未被跟踪的文件不得进入这些检查。
    #
    # 过去这些检查会遍历工作树，导致某个工作树里的临时或保留副本使检查失败，而 CI 仅检出 Git 跟踪的文件，永远不可能因同一文件失败。作者收到的是其他人无法复现的报错，涉及的文件本来就不该受检。2026-08-25 在 `cs6/cme_futures` 实测，`.workspace/preserved/` 下的残留文件导致空标签检查失败，同一提交的 `test-unit` 却通过。
    #
    # 测试夹具写入时使用 `indent=1`，与 nbformat 自身的布局一致。只有这样才能复现缺陷：`strip_empty_cell_tags.PATTERNS` 中每条模式都要求标签条目后有换行。单行 `json.dumps` 虽包含残留标签，命中数却是零，用它构造的测试无论检查范围如何都会通过。
    #
    # 第一条断言让其余断言有了意义：若工作树扫描不再发现该文件，第一条会失败；若撤销只检查 Git 跟踪文件的限制，第三条会失败。修复脚本有意保留更广的扫描范围，因为用户恰恰需要在 git add 之前清理尚未跟踪的笔记本。
    """The four gates above say "committed", so an untracked file must not reach them.

    They used to walk the working tree, which meant a scratch or preserved copy in one
    worktree failed a gate that CI - checking out only what git tracks - could never fail on
    the same file. The author then sees a failure nobody else can reproduce, on a file the
    gate has no business reading. Measured 2026-08-25 on `cs6/cme_futures`, where leftovers
    under `.workspace/preserved/` failed the empty-tag gate while `test-unit` was green on the
    same commit.

    The fixture is written with `indent=1`, which is nbformat's own layout and the only one
    that reproduces the defect: every pattern in `strip_empty_cell_tags.PATTERNS` requires a
    newline after the tag entry, so a one-line `json.dumps` carries the fossil in form and
    counts zero, and a test built on it would pass whatever the gate's scope was.

    The first assertion is what makes the rest mean something: it fails if the working-tree
    scan stops seeing the file, and the third fails if the tracked-only restriction is
    reverted. The fixing script keeps the wider view on purpose - an untracked notebook is
    exactly the one a user wants sanitized before adding it.
    """
    scratch = REPO_ROOT / f".pytest-untracked-notebook-{os.getpid()}"
    scratch.mkdir(exist_ok=True)
    notebook = scratch / "untracked.ipynb"
    notebook.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "code", "metadata": {"tags": []}, "source": [], "outputs": []}
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    try:
        relative = str(notebook.relative_to(REPO_ROOT))
        assert strip_text(notebook.read_text(encoding="utf-8"))[1] == 1, (
            "the fixture must actually carry the fossil, or the assertions below are vacuous"
        )
        assert notebook in _iter_notebooks(), "the fixing script must still see it"
        assert notebook not in iter_committed_notebooks()
        assert relative not in _empty_tag_offenders()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def test_a_runners_transient_notebook_is_not_walked(tmp_path, monkeypatch) -> None:
    # 中文说明
    # `nb-run.sh` 在正在执行的笔记本旁写出 `.<stem>.build.<pid>.ipynb`，并在退出时删除。批量扫描必须跳过它：同一目录中的并发运行可能在遍历后、读取前将其删除。2026-09-08 就因此发生扫描中途终止，实际执行的笔记本未获清理，运行却仍以状态码 0 退出。
    """`nb-run.sh` writes `.<stem>.build.<pid>.ipynb` beside the notebook it runs and deletes it
    on exit. The sweep must not pick one up: a concurrent run in the same directory deletes it
    between the walk and the read, which on 2026-09-08 killed the sweep mid-way and left the
    notebook it was actually running unsanitized while the run still exited 0."""
    import sanitize_notebook_paths as snp

    chapter = tmp_path / "08_financial_features"
    chapter.mkdir()
    real = chapter / "01_price_volume_features.ipynb"
    real.write_text("{}", encoding="utf-8")
    for transient in (
        ".01_price_volume_features.build.1234.ipynb",
        ".02_microstructure_features.papermill.5678.ipynb",
    ):
        (chapter / transient).write_text("{}", encoding="utf-8")

    monkeypatch.setattr(snp, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(snp, "_ignored_notebooks", lambda: set())

    walked = snp._iter_notebooks()

    assert real in walked
    assert not [p for p in walked if p.name.startswith(".")]


def _top_level_names(source: str) -> set[str]:
    # 中文说明
    # `source` 在模块层级绑定的名称；若源码无法解析，则返回标记。
    """Names bound at module level by `source`, or a marker when it will not parse."""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {f"<unparseable: {exc}>"}
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def _dropped_marker_offenders() -> dict[str, list[str]]:
    # 中文说明
    # 按笔记本相对路径列出配对 .py 文件中已定义、但笔记本代码单元中未定义的名称，记为 {relative path: names}。
    """{relative path: names} the paired .py defines and the notebook's code cells do not."""
    out: dict[str, list[str]] = {}
    for nb in iter_committed_notebooks():
        py = nb.with_suffix(".py")
        if not py.exists():
            continue
        py_code = "\n".join(
            line for line in py.read_text(encoding="utf-8").splitlines() if not line.startswith("#")
        )
        cells = json.loads(nb.read_text(encoding="utf-8")).get("cells", [])
        nb_code = "\n".join(
            "".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code"
        )
        missing = sorted(_top_level_names(py_code) - _top_level_names(nb_code))
        if missing:
            out[str(nb.relative_to(REPO_ROOT))] = missing
    return out


def test_no_committed_notebook_lost_a_cell_marker() -> None:
    # 中文说明
    # 编辑 .py 时误删一个 `# %%` 分隔标记，会让其下方的代码落入上一个 Markdown 单元格。
    #
    # 执行本身可以发现这个问题：新内核在首次使用相关名称时就会抛出 NameError。因此本测试关注两种无法及时靠执行发现问题的场景。第一是编辑阶段，若不检查，就得等到一次耗时二十分钟的运行进行到一半才会发现。第二是完全不执行的流程：仅修改源码后可能执行 `notebook_provenance.py clear` 就提交，随该提交丢失的标记会直接进入 main。无论标记是否丢失，Jupytext 都能正常来回转换，.py 也仍可解析，仓库内没有其他检查能发现它。
    """A `# %%` deleted while editing the .py lands the code below it in the markdown cell above.

    Execution catches this on its own - a fresh kernel raises NameError at the first use - so
    this test is for the two moments execution is not there to catch it. One is editing time,
    where the alternative is finding out part-way through a run that costs twenty minutes. The
    other is the path where nothing executes at all: a source-only fix may be committed after
    `notebook_provenance.py clear`, and a marker lost in that commit reaches main unopposed.
    Jupytext round-trips the file happily either way, and the .py still parses, so no other
    check in this repository sees it.
    """
    offenders = [f"{p}: {', '.join(names)}" for p, names in _dropped_marker_offenders().items()]
    assert not offenders, (
        "These notebooks' code cells do not define names their paired .py does, which is what "
        "a deleted `# %%` marker looks like - the code is sitting in a markdown cell. Restore "
        "the marker and re-run `uv run jupytext --to ipynb <nb>.py`:\n  " + "\n  ".join(offenders)
    )


def test_the_dropped_marker_check_sees_a_dropped_marker() -> None:
    # 中文说明
    # 如果查询本身无法检出问题，上面扫描零命中的结果就说明不了什么。
    """The no-hit sweep above proves nothing unless the query can produce a hit."""
    py_source = "# %% [markdown]\n# Some prose.\n\n\ndef helper():\n    return 1\n"
    markdown_only = {
        "cells": [
            {
                "cell_type": "markdown",
                "source": ["Some prose.\n", "\n", "def helper():\n", "    return 1\n"],
                "metadata": {},
            }
        ]
    }
    py_code = "\n".join(line for line in py_source.splitlines() if not line.startswith("#"))
    nb_code = "\n".join(
        "".join(c["source"]) for c in markdown_only["cells"] if c["cell_type"] == "code"
    )
    assert _top_level_names(py_code) - _top_level_names(nb_code) == {"helper"}

    with_marker = {
        "cells": [
            {"cell_type": "markdown", "source": ["Some prose.\n"], "metadata": {}},
            {"cell_type": "code", "source": ["def helper():\n", "    return 1\n"], "metadata": {}},
        ]
    }
    nb_code = "\n".join(
        "".join(c["source"]) for c in with_marker["cells"] if c["cell_type"] == "code"
    )
    assert not _top_level_names(py_code) - _top_level_names(nb_code)
