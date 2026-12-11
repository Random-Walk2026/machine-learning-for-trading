# 中文说明
# 清除已提交的笔记本输出中特定于机器的绝对路径。
#
# 在贡献者的机器上执行笔记本时，绝对路径
# （``/home/<user>/ml4t/code/...``）会被写入随笔记本提交的单元格输出和
# ``papermill`` 执行元数据。读者不应看到这些路径。本工具
# 按以下规则就地改写：
#
# * 仓库内的路径 -> 相对于仓库根目录的路径（与 ``utils.paths.display_path`` 一致）
# * ``~/ml4t`` 下的其他路径 -> 以 ``~`` 开头的通用路径
# * ``/tmp`` 下的临时工作区根目录 -> ``~/scratch/``，但有两种路径形式
#   并非特定于机器，因此除外（见 ``REPLACEMENTS``）
#
# 仅处理输出和元数据，绝不修改 ``source``
# ------------------------------------------------------
#
# 笔记本的 ``source`` 是读者要运行的代码，其中的路径可能是代码正常运行的必要条件。
# 本脚本的早期版本直接改写原始 ``.ipynb`` 文本，因而连同其他内容一起改写了源码：
# 它把 ``02_financial_data_universe/16_provider_comparison`` 中实际使用的 Docker 挂载路径
# 改成了相对路径。
# 正因如此，CI 当时跳过了配套测试，并未修复它。
#
# 因此，脚本先解析笔记本，只把能从笔记本元数据、单元格元数据和单元格输出中
# 找到的字符串列为改写候选。正因如此，仓库源码中的两处字符串得以保留：
# 一处是上述挂载路径，另一处是 ``12_gradient_boosting/02_gbm_comparison`` 中的
# 一条注释，其中明确写出了 ``/app/`` 来解释这个路径。
#
# 图像载荷属于输出，但绝不改写
# --------------------------------------------------
#
# 图像以 base64 编码存储在对应单元格的输出中。base64 的字符集包含
# ``/``、``a`` 和 ``p``，因此足够长的载荷中会偶然出现 ``/app/``，
# 大约每四分之一兆字节出现一次。如果把它当作 Docker 挂载路径删除，
# 编码就会少五个字符。这既会损坏图像，也会使编码长度无法再被四整除，
# 导致整个载荷无法解码，渲染后的页面上也就无法正常显示该图。
# 在 ``case_studies/etfs/05_evaluation`` 中实测发现，
# 一个编码长度为 244,684 个字符的 PNG 中偶然出现了一次这种匹配，
# 删除后便无法解码。
#
# 整个过程没有任何提示。笔记本仍能解析，单元格也仍有输出，
# 唯一的症状就是图像无法显示。因此，脚本按 MIME 类型将二进制载荷
# 排除在候选集之外。返回改写后的文本前，``_assert_binary_intact`` 会重新读取
# 该文本，逐字节比对每个二进制载荷。
#
# 改写本身仍直接在原始文本上进行，每次替换一个子串，因此差异中只有被替换的路径：
# 不会重新序列化 JSON，不会重新排版，也不会调整键的顺序。
# 如果某个字符串也出现在笔记本源码中，脚本会跳过并报告该字符串，
# 因为直接编辑原始文本无法区分这两处。目前仓库中没有字符串会触发
# 这项检查。保留这项检查，就无需再靠人工反复确认
# 源码是否保持原样。
#
# 此操作具有幂等性：第二次运行不会再做任何修改。只要仍有路径泄露，配套测试
# （``tests/test_notebook_output_hygiene.py``）就会使 CI 失败。
#
# 用法：
#     uv run python .github/scripts/sanitize_notebook_paths.py            # 就地改写
#     uv run python .github/scripts/sanitize_notebook_paths.py --check    # 仅报告，发现待清理的路径时以状态码 1 退出
"""Strip machine-specific absolute paths from committed notebook outputs.

Notebooks executed on a contributor's machine bake absolute paths
(``/home/<user>/ml4t/code/...``) into committed cell outputs and into the
``papermill`` execution metadata. Readers should never see those. This tool
rewrites them in place:

* repo-internal paths -> repo-relative (matching ``utils.paths.display_path``)
* anything else under ``~/ml4t`` -> a ``~``-prefixed generic path
* a scratch root under ``/tmp`` -> ``~/scratch/``, except the two shapes that are
  not machine-specific (see ``REPLACEMENTS``)

Outputs and metadata only; ``source`` is never touched
------------------------------------------------------

A notebook's ``source`` is code the reader runs, and a path in it can be load
bearing. An earlier version of this script rewrote the raw ``.ipynb`` text and so
rewrote source along with everything else: it turned the real Docker mount path
in ``02_financial_data_universe/16_provider_comparison`` into a relative path.
That is why the companion test was deselected in CI rather than fixed.

So the notebook is parsed, and only strings reachable through notebook metadata,
cell metadata and cell outputs are candidates. Two strings in this repository's
source survive precisely because of that: the mount path above, and a comment in
``12_gradient_boosting/02_gbm_comparison`` that names ``/app/`` to explain it.

Image payloads are outputs and are never rewritten
--------------------------------------------------

A figure is stored in its cell's outputs as base64, and base64's alphabet
includes ``/``, ``a`` and ``p``, so a long enough payload contains ``/app/`` by
chance - roughly once per quarter-megabyte. Treating that as a Docker mount path
and deleting it removes five characters from the encoding, which both corrupts the
image and leaves a length no longer divisible by four, so the payload stops
decoding at all and the rendered page shows a broken figure. Measured on
``case_studies/etfs/05_evaluation``: one 244,684-character PNG, one chance
occurrence, and the result did not decode.

Nothing announces this. The notebook still parses, the cell still has an output,
and the only symptom is an image that fails to draw. So binary payloads are held
out of the candidate set by MIME type, and ``_assert_binary_intact`` re-reads the
rewritten text and compares every one of them byte for byte before it is returned.

The rewrite itself is still done on the raw text, one substring at a time, so the
diff is the replaced paths and nothing else - no JSON reserialization, no
reflowed formatting, no reordered keys. A string that also occurs inside the
notebook's source is skipped and reported instead of replaced, because a raw-text
edit cannot tell the two occurrences apart. Nothing in the repository trips that
today; the check is here so the guarantee holds without being re-verified by hand.

Idempotent: running twice is a no-op. A companion test
(``tests/test_notebook_output_hygiene.py``) fails CI if any leak survives.

Usage:
    uv run python .github/scripts/sanitize_notebook_paths.py            # rewrite in place
    uv run python .github/scripts/sanitize_notebook_paths.py --check    # report only, exit 1 if dirty
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# 按顺序应用规则，靠前（较长）的规则优先。两个仓库根目录前缀都映射到
# ""，使路径变为相对于仓库根目录的路径。`third_edition/code` 是旧目录结构，
# 至今仍残留在部分 papermill 元数据中。``/home/<user>/`` 前缀
# 可匹配任意用户名，因此无论路径来自哪位贡献者或哪个 CI 运行器
# （例如 /home/runner/...），都会得到清理，并由 CI 检查。
REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"/home/[^/]+/ml4t/third_edition/code/"), ""),
    (re.compile(r"/home/[^/]+/ml4t/code/"), ""),
    # 工作树的根目录也是仓库根目录。`~/ml4t/public` 是主检出目录，
    # `~/ml4t/public-<lane>` 是各工作线的工作树，因此两者都像上面两个
    # 仓库根目录一样映射到 ""。否则，后面的通用 `~/ml4t/` 规则
    # 只会去掉用户名，留下工作线名称；这个目录只存在于某台机器上，
    # 属于特定工作线，并不属于本书。
    #
    # 第二种写法也有必要。自引入工作树以来，下面的通用规则一直在把
    # 第一种写法改成第二种，因此已有 410 个已提交的笔记本使用
    # `~/` 形式，而后续检查都识别不出它：`nbcheck` 的
    # ABSOLUTE_PATH 和本文件自带的 CI 检查都只匹配 `/home/` 形式。
    # 没有第二条规则，扫描就找不到需要修复的路径。
    #
    # 可选工作线后缀之后的 `(?=/)` 会排除 `~/ml4t/publications/`
    # 这样的假设路径；单用 `public[^/]*` 就会把它也匹配进去。
    (re.compile(r"/home/[^/]+/ml4t/public(?:-[A-Za-z0-9._-]+)?/"), ""),
    (re.compile(r"~/ml4t/public(?:-[A-Za-z0-9._-]+)?/"), ""),
    # Docker 容器中的仓库根目录：GPU 笔记本（例如在 ml4t-gpu 镜像中运行的
    # 第 12 章 02_gbm_comparison）会将容器工作目录 /app 写入输出。
    (re.compile(r"/app/"), ""),
    (re.compile(r"/home/[^/]+/ml4t/"), "~/ml4t/"),
    (re.compile(r"/home/[^/]+/"), "~/"),
    # /tmp 下的临时工作区根目录。在 /tmp 下发现的四种路径形式中，两种会泄露机器路径，
    # 另外两种不会。因此，下面的规则使用锚点，并按名称明确排除两个例外，
    # 无需依赖规则的先后顺序：
    #
    # 改写 - 智能体会话的临时工作区，其路径包含用户 ID、工作目录的短名称
    # 和会话 UUID；还有维护者在 /tmp 中执行的暂存笔记本或执行时使用的
    # 输出目录，其名称随会话而变，
    # 因此没有固定的替代名称；
    # 保留 - `/tmp/ml4t-test-output...` 是文档指定的测试
    # 输出目录（`AGENTS.md`，“输出隔离”），因此笔记本
    # 打印它时显示的是实际配置。另一个保留项是 `/tmp/ipykernel_<pid>/`，
    # 这是 IPython 在每位用户的内核中为单元格命名的方式，并非某台
    # 机器的目录结构；它还会出现在读者可能需要查看的
    # 异常回溯中。
    #
    # `(?<![\w.~-])` 要求匹配从文件系统根目录开始。否则，已改写的
    # `~/.claude/jobs/<id>/tmp/run.ipynb` 中的 `/tmp/`
    # 会被再次改写，把一个 `~` 插入路径中间。
    # 这个锚点无法阻止规则匹配 base64 载荷：`+` 和
    # `/` 都属于 base64 字符集，也都满足锚点条件。真正起作用的是上面的
    # MIME 过滤器，列表中的每条规则都依赖它：`t`、`m` 和
    # `p` 与 `a` 和 `p` 一样，都是 base64 字符集的一部分。
    (re.compile(r"(?<![\w.~-])/tmp/claude-\d+/[^/\s]+/[0-9a-fA-F-]{36}/scratchpad/"), "~/scratch/"),
    (re.compile(r"(?<![\w.~-])/tmp/claude-\d+/"), "~/scratch/"),
    (re.compile(r"(?<![\w.~-])/tmp/(?!ml4t-test-output|ipykernel_)"), "~/scratch/"),
]

SKIP_PARTS = {"_reference", ".venv", ".git"}

# 对于这些输出 MIME 类型，nbformat 存储的是 base64 编码，而非普通文本。
# 如果路径规则在这类输出中触发，它匹配到的就是编码内容，而非路径。
BINARY_MIME = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/bmp",
        "image/tiff",
        "application/pdf",
    }
)


def _ignored_notebooks() -> set[Path]:
    # 中文说明
    # Git 按配置忽略的未跟踪笔记本，读者不会拿到这些文件。
    #
    # 每次执行时，Papermill 都会在笔记本所在目录暂存一个 `.<name>.papermill.<pid>.ipynb` 文件，
    # 如果执行被强行终止，该文件就会留下。这些被 Git 忽略的临时文件
    # 带有执行过程中的 `tags: []` 和本机路径。这里的检查曾把它们当作仓库内容
    # 读取，结果是：最近执行过笔记本的本地工作副本无法通过检查，
    # 而使用全新克隆的 CI 却能通过。即使文件符合忽略规则，只要 Git 已跟踪它，
    # 它就仍在检查范围内，因为读者确实会拿到它。在 Git 检出目录之外，
    # 不会忽略任何文件，
    # 所有笔记本都会被扫描。
    """Untracked notebooks git is configured to ignore, so ones no reader ever gets.

    Papermill stages every execution as `.<name>.papermill.<pid>.ipynb` beside the
    notebook and leaves it behind when a run is killed. Those are gitignored scratch
    carrying the `tags: []` and the machine paths of a run in progress, and the
    guards here had been reading them as if they were part of the repository: a
    working copy that had executed a notebook recently failed the gate while CI,
    which clones fresh, passed. A file that is ignored but nonetheless tracked stays
    in scope, because it does reach readers. Outside a git checkout nothing is
    ignored and every notebook is scanned.
    """
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "*.ipynb"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return set()
    return {REPO_ROOT / name for name in listed.split("\0") if name}


def _iter_notebooks() -> list[Path]:
    ignored = _ignored_notebooks()
    out = []
    for p in REPO_ROOT.rglob("*.ipynb"):
        if SKIP_PARTS & set(p.parts):
            continue
        if p.name.startswith("_executed_"):
            continue
        # `nb-run.sh` 会在所运行的笔记本旁写入 `.<stem>.build.<pid>.ipynb` 和 `.<stem>.papermill.<pid>.ipynb`，
        # 并在退出时删除它们。这些文件属于当次运行，并非本脚本要修复的工作树内容。
        # 同一目录中并发运行的另一个进程可能在本脚本遍历目录之后、执行下方读取操作之前
        # 删除其中一个文件。2026-09-08，这一竞态条件同时影响了四个教学笔记本：
        # 原本运行正常的 `12_kalshi_prediction_markets` 打印了一个 `FileNotFoundError`，
        # 报错指向 `11_defi_tvl_evaluation` 的构建文件。扫描在清理 kalshi 自身的输出之前就已中止，
        # 但该次运行仍以状态码 0 退出，此时笔记本
        # 已与其运行标记不一致。
        if p.name.startswith("."):
            continue
        if p in ignored:
            continue
        out.append(p)
    return sorted(out)


def iter_committed_notebooks() -> list[Path]:
    # 中文说明
    # 将 ``_iter_notebooks`` 的结果限定为 Git 跟踪的文件。
    #
    # 这两个函数的范围有意设得不同。本脚本要修复工作树，因此必须能找到
    # 尚未添加到 Git 的笔记本，因为此时最需要清理它。针对*已提交*内容做断言的测试
    # 则必须排除它。否则，一个工作树中未跟踪的临时副本就会导致本地检查失败，而 CI
    # 只检出已跟踪的文件，绝不会因为同一个文件而失败，作者也就无法复现该问题。
    # 2026-08-25 在 `cs6/cme_futures` 上实际观察到了这一情况：
    # `.workspace/preserved/` 下残留的副本导致本地的
    # `test_no_empty_cell_tags_in_committed_notebooks` 失败，而 `test-unit` 在同一次提交上
    # 通过了检查。
    """``_iter_notebooks`` restricted to what git tracks.

    The two are deliberately different. This script fixes the working tree, so it has to see
    a notebook that has not been added yet - that is the moment its fix is most wanted. A test
    asserting about *committed* content must not see it: an untracked scratch copy in one
    worktree then fails a gate that CI, checking out only tracked files, can never fail on the
    same file, and the author has no way to reproduce it. Measured 2026-08-25 on
    `cs6/cme_futures`, where leftover copies under `.workspace/preserved/` failed
    `test_no_empty_cell_tags_in_committed_notebooks` locally while `test-unit` was green on the
    same commit.
    """
    listed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--", "*.ipynb"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    tracked = {REPO_ROOT / name for name in listed.split("\0") if name}
    return [path for path in _iter_notebooks() if path in tracked]


def sanitize_text(text: str) -> tuple[str, int]:
    # 中文说明
    # 对单个字符串应用路径规则。此操作不考虑字符串的来源。
    """Apply the path rules to one string. Says nothing about where it came from."""
    n = 0
    for pat, new in REPLACEMENTS:
        text, k = pat.subn(new, text)
        n += k
    return text, n


def _strings(obj: object, out: list[str]) -> None:
    # 中文说明
    # 从 ``obj`` 可访问的所有字符串。
    """Every string reachable from ``obj``."""
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            _strings(item, out)
    elif isinstance(obj, dict):
        for value in obj.values():
            _strings(value, out)


def _binary_payloads(nb: dict) -> list[str]:
    # 中文说明
    # 笔记本中的所有 base64 输出载荷，按单元格顺序排列。
    """Every base64 output payload in the notebook, in cell order."""
    out: list[str] = []
    for cell in nb.get("cells", []):
        for output in cell.get("outputs", []):
            data = output.get("data") or {}
            for mime in BINARY_MIME & data.keys():
                payload = data[mime]
                out.append(payload if isinstance(payload, str) else "".join(payload))
    return out


def _output_strings(outputs: list, into: list[str]) -> None:
    # 中文说明
    # 一个单元格输出中的字符串，不含 base64 图像载荷。
    #
    # 是否跳过载荷取决于 MIME 类型，无需检查字符串本身。排除这类载荷
    # 是因为它存放的是编码数据而非普通文本，与字符串碰巧很长
    # 或看起来像 base64 无关。
    """Strings from one cell's outputs, minus the base64 image payloads.

    A payload is skipped by MIME rather than by looking at the string, because
    what makes it ineligible is that it is an encoding rather than prose - not
    that it happens to be long or to look like base64.
    """
    for output in outputs:
        for key, value in output.items():
            if key != "data":
                _strings(value, into)
                continue
            for mime, payload in value.items():
                if mime not in BINARY_MIME:
                    _strings(payload, into)


def _partition(nb: dict) -> tuple[list[str], list[str]]:
    # 中文说明
    # (本工具可以改写的字符串，必须保持原样的字符串)。
    #
    # 第二个列表包含笔记本的 ``source`` 字符串。第一个列表中的字符串只能从
    # 笔记本元数据、单元格元数据或单元格输出中取得，
    # 其中不含 base64 图像载荷，原因见本文件开头。
    """(strings this tool may rewrite, strings it must leave alone).

    The second list is the notebook's ``source``. Everything in the first is
    reachable only through notebook metadata, cell metadata or cell outputs, and
    excludes the base64 image payloads for the reason given at the top of this file.
    """
    rewritable: list[str] = []
    protected: list[str] = []
    _strings(nb.get("metadata", {}), rewritable)
    for cell in nb.get("cells", []):
        _strings(cell.get("metadata", {}), rewritable)
        _output_strings(cell.get("outputs", []), rewritable)
        _strings(cell.get("source", []), protected)
    return rewritable, protected


def _assert_binary_intact(before: dict, raw: str) -> None:
    # 中文说明
    # 改写后所有 base64 载荷都必须保持原样，否则不写入任何内容。
    #
    # 上面的 MIME 过滤器负责将载荷排除在候选集之外。此处检查过滤是否生效，
    # 检查对象是实际改写后的文本，而非改写计划。因此，即使将来有规则通过其他方式
    # 改动了载荷，也能在这里发现问题，
    # 无需等到页面渲染时才发现。
    """Every base64 payload survives the rewrite unchanged, or nothing is written.

    The MIME filter above is what keeps payloads out of the candidate set. This is
    the check that the filter worked, and it runs on the rewritten text rather than
    on the plan, so a future rule that reaches a payload some other way is caught
    here instead of in a rendered page.
    """
    after = _binary_payloads(json.loads(raw))
    expected = _binary_payloads(before)
    if after != expected:
        moved = sum(1 for a, b in zip(expected, after, strict=False) if a != b)
        raise AssertionError(
            f"the rewrite changed {moved} base64 output payload(s): a path rule matched "
            "inside an encoding rather than inside a path, which corrupts the figure"
        )


def _encoded(text: str) -> str:
    # 中文说明
    # ``text`` 在 JSON 字符串字面量中的表示形式，不含两端的引号。
    """``text`` as it appears inside a JSON string literal, without the quotes."""
    return json.dumps(text)[1:-1]


def sanitize_notebook(raw: str) -> tuple[str, int, list[str]]:
    # 中文说明
    # 改写单个笔记本的输出和元数据中特定于机器的路径。
    #
    # 参数：
    #     raw: 笔记本文件的文本内容。
    #
    # 返回值：
    #     (新文本，改写的路径数量，因同时出现在笔记本的
    #     ``source`` 中而跳过的字符串)。
    """Rewrite the machine-specific paths in one notebook's outputs and metadata.

    Args:
        raw: the notebook file's text.

    Returns:
        (new text, paths rewritten, strings skipped because the notebook's
        ``source`` contains them too).
    """
    parsed = json.loads(raw)
    rewritable, protected = _partition(parsed)
    protected_encoded = [_encoded(s) for s in protected]

    targets = {value: sanitize_text(value) for value in rewritable}
    targets = {value: cleaned for value, (cleaned, n) in targets.items() if n}

    replaced = 0
    skipped: list[str] = []
    # 优先处理最长的字符串：含有泄露路径的字符串往往是另一个字符串的子串，
    # 先改写较短的字符串，就会找不到原来的较长字符串。
    for original in sorted(targets, key=len, reverse=True):
        encoded = _encoded(original)
        if any(encoded in candidate for candidate in protected_encoded):
            skipped.append(original)
            continue
        occurrences = raw.count(encoded)
        raw = raw.replace(encoded, _encoded(targets[original]))
        replaced += occurrences * sanitize_text(original)[1]
    _assert_binary_intact(parsed, raw)
    return raw, replaced, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="report only; exit 1 if any leak found")
    # 可指定笔记本，以便调用方只清理刚生成的那一个。
    # `run-production-notebook.sh` 正是这样做的：先清除 papermill 在单元格中留下的旧数据，
    # 再清理指定的笔记本，最后写入来源标记。如果不传参数，运行一个笔记本
    # 就会连带改写工作树中的所有笔记本。
    ap.add_argument("notebooks", nargs="*", type=Path, help="default: every tracked notebook")
    args = ap.parse_args()

    targets = [p.resolve() for p in args.notebooks] if args.notebooks else _iter_notebooks()

    dirty: list[tuple[Path, int]] = []
    blocked: list[tuple[Path, str]] = []
    for nb in targets:
        try:
            raw = nb.read_text(encoding="utf-8")
        except FileNotFoundError:
            # 只有路径在遍历时存在、读取时已经消失，才会执行到这里，这说明
            # 文件由另一个进程管理。应当跳过这样的文件；如果中止整个扫描，
            # 排序在它之后的所有笔记本都得不到清理。
            if args.notebooks:
                raise
            continue
        new, n, skipped = sanitize_notebook(raw)
        blocked += [(nb.relative_to(REPO_ROOT), s) for s in skipped]
        if n:
            dirty.append((nb.relative_to(REPO_ROOT), n))
            if not args.check:
                nb.write_text(new, encoding="utf-8")

    if blocked:
        # 显示文字：未改写 - 同一字符串也出现在笔记本源码中。
        print("NOT rewritten - the same string appears in the notebook's source.")
        # 显示文字：请手动删除该字符串或重新执行笔记本；本工具无法区分
        print("Remove it by hand or re-execute the notebook; this tool cannot tell the")
        # 显示文字：它出现的这两处位置：
        print("two occurrences apart:")
        for rel, s in blocked:
            print(f"  {rel}\n    {s}")

    if dirty:
        verb = "would rewrite" if args.check else "rewrote"
        total = sum(n for _, n in dirty)
        # 显示文字：`{verb}` `{total}` 处路径，涉及 `{len(dirty)}` 个笔记本：
        print(f"{verb} {total} occurrence(s) across {len(dirty)} notebook(s):")
        for rel, n in dirty:
            print(f"  {n:4d}  {rel}")

    if not dirty and not blocked:
        scope = "the named notebook(s)" if args.notebooks else "any notebook"
        # 显示文字：检查通过：`{scope}` 的输出或元数据中均无特定于机器的路径
        print(f"clean: no machine-specific paths in {scope}'s outputs or metadata")

    return 1 if blocked or (args.check and dirty) else 0


if __name__ == "__main__":
    sys.exit(main())
