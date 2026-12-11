# 中文说明
# 提交检查要求每个 ``.ipynb`` 都与通过 jupytext 配对的 ``.py`` 一致。
#
# 如果 ``.ipynb`` 比配对的 ``.py`` 更新且内容不同，JupyterLab 的 jupytext 内容管理器将拒绝打开笔记本。读者看到的是 ``File Load Error`` 对话框，以为笔记本已损坏，尽管内容其实完好。公开问题 #372 就是这种情况：papermill 给 41 本已发布笔记本的每个单元格都写入了空的 ``tags: []``，对应的 ``.py`` 中却没有这个字段。
#
# ``strip_empty_cell_tags.py`` 用来清理这种遗留字段。这里的检查要求配对文件始终一致，无论差异来自空标签、手工编辑 ``.ipynb``，还是忘记运行 ``jupytext --sync``，都应在读者遇到问题之前检出。
#
# 这与 ``notebook_provenance.py`` 的检查相辅相成。后者验证 ``.ipynb`` 是否为执行**当前** ``.py`` 所得到的结果，这里验证的是配对文件能否**打开**。一本笔记本可能通过前一项检查，却无法通过这一项。
#
# 脚本优先试运行 ``sys.executable -m jupytext``，随后才尝试 ``PATH`` 中的 ``jupytext``，只有实测可运行的命令才会采用。其他环境遗留的控制台脚本可能指向已不再安装该模块的解释器，其标准输出为空，与“已同步”时看起来完全相同。2026-10-13，这项检查正因此放行了两本从未实际比较的笔记本，随后 CI 将两本都拒绝了。现在检查只使用已验证可运行的工具，无法进行比较时会明确报告。
#
# 用法::
#
#     uv run python .github/scripts/check_notebook_pair_sync.py          # 检查全部配对笔记本
#     uv run python .github/scripts/check_notebook_pair_sync.py a.ipynb b.py  # 仅检查指定文件（提交前检查）
"""Gate: a committed ``.ipynb`` must agree with its jupytext-paired ``.py``.

JupyterLab's jupytext contents manager refuses to open a paired notebook whose
``.ipynb`` is newer than its ``.py`` and disagrees with it. The reader gets a
``File Load Error`` dialog instead of a notebook, and the notebook looks
corrupted even though its content is fine. Public issue #372 was exactly this:
papermill had stamped every cell with an empty ``tags: []`` that the ``.py`` did
not carry, across 41 shipped notebooks.

The specific fossil is cleaned by ``strip_empty_cell_tags.py``. This gate guards
the *invariant* rather than that one cause: whatever makes a pair disagree —
empty tags, a hand-edited ``.ipynb``, a forgotten ``jupytext --sync`` — is
caught here before it reaches a reader.

This complements ``notebook_provenance.py``, which asks whether the ``.ipynb``
is the current ``.py`` *executed*. This asks whether the pair can be *opened*.
A notebook can pass that gate and still fail this one.

jupytext is resolved by probing ``sys.executable -m jupytext`` first and a
``jupytext`` on ``PATH`` second, and never by assuming either runs. A console
script left behind by another environment points at an interpreter that may no
longer carry the module, and the empty stdout it produces is indistinguishable
from "in sync" - which is how this gate passed two notebooks it never compared
on 2026-10-13, both of which CI then rejected. The gate now measures with
something it has watched run, or reports that it could not measure.

Usage::

    uv run python .github/scripts/check_notebook_pair_sync.py          # all paired notebooks
    uv run python .github/scripts/check_notebook_pair_sync.py a.ipynb b.py  # only these (pre-commit)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_PARTS = {"_reference", ".venv", ".git", ".ipynb_checkpoints"}


def _tracked_notebooks() -> list[Path]:
    out = []
    for p in REPO_ROOT.rglob("*.ipynb"):
        if SKIP_PARTS & set(p.parts):
            continue
        if p.name.startswith(("_executed_", "_lock_")):
            continue
        out.append(p)
    return sorted(out)


def _selected(argv: list[str]) -> list[Path]:
    # 中文说明
    # 决定要检查哪些笔记本。有路径参数时查找每个路径配对的 .ipynb，否则检查整个仓库。
    """Notebooks to check: the paired .ipynb of any given path, else the whole repo."""
    if not argv:
        return _tracked_notebooks()
    seen: dict[Path, None] = {}
    for a in argv:
        nb = Path(a).resolve().with_suffix(".ipynb")
        if nb.exists() and not (SKIP_PARTS & set(nb.parts)):
            seen[nb] = None
    return sorted(seen)


class JupytextUnusable(RuntimeError):
    # 中文说明
    # `jupytext --diff` 未能运行，因此尚未比较配对文件。
    """`jupytext --diff` could not be run, so the pair was never compared."""


def _works(cmd: list[str]) -> bool:
    # 中文说明
    # 如果 `cmd --version` 确实能够运行则返回 True，须实际探测才能确认。
    #
    # 这一步与文件差异检查分开。用 `python -m` 时，“没有名为 jupytext 的模块”和“jupytext 运行后发现差异”都可能返回非零退出码。只看差异检查的状态码无法分辨是环境出错还是文件不同步。
    """True if `cmd --version` actually runs. Probing is the whole point.

    Separate from the diff because `python -m` conflates two exit codes: "no
    module named jupytext" and "jupytext ran and disagreed" are both non-zero,
    so the diff's status alone cannot tell a broken environment from a desynced
    pair.
    """
    try:
        r = subprocess.run([*cmd, "--version"], capture_output=True, text=True)
    except OSError:
        return False
    return r.returncode == 0


def _jupytext_cmd() -> list[str]:
    # 中文说明
    # 返回第一个经试运行确认可用的 jupytext 调用方式，优先使用当前解释器。
    #
    # 先试运行 `sys.executable -m jupytext`，以便在启动这项检查的环境中比较文件。如果这个命令无法运行，就尝试 `jupytext` 控制台脚本，因为运行这项检查的解释器有时并未安装 jupytext 模块。每个候选命令都要实际试运行。本机 PATH 中就有一个已删除环境遗留的脚本，启动时会抛出 ModuleNotFoundError，留下的空标准输出与“已同步”时完全一样。
    """The first jupytext invocation that runs, preferring this interpreter.

    `sys.executable -m jupytext` comes first so the gate measures with the
    environment it was started in. The `jupytext` console script is the
    fallback, because the gate also runs under interpreters that do not carry
    the module themselves. Each candidate is probed rather than assumed: a
    script left behind by a deleted environment is on PATH on this machine and
    raises ModuleNotFoundError on startup, and the empty stdout that produces
    reads exactly like "in sync".
    """
    for cmd in ([sys.executable, "-m", "jupytext"], ["jupytext"]):
        if _works(cmd):
            return cmd
    raise JupytextUnusable(
        "no working jupytext: neither "
        f"`{sys.executable} -m jupytext` nor a `jupytext` on PATH would run"
    )


def pair_diff(nb: Path) -> str:
    # 中文说明
    # 使用 jupytext 自身比较笔记本及其 .py 配对文件。输出为空表示同步。
    #
    # 只有确认 jupytext 真正运行后，标准输出为空才表示“已同步”。PATH 中的 `jupytext` 缺失或损坏也可能产生空标准输出。把这种情况当作一致会使从未比较过的文件通过检查。2026-10-13 实测，一个启动即报错的 `~/.local/bin/jupytext` 使本项检查及其提交前钩子都放行了两本笔记本。当时 papermill 给两本笔记本的每个单元格都写入了 `tags: []`，后来 CI 拒绝了它们。如果工具无法运行，检查就不能算通过。
    """jupytext's own diff between the notebook and its .py. Empty == in sync.

    An empty stdout means "in sync" only if jupytext actually ran. A missing or
    broken `jupytext` on PATH also produces empty stdout, and reading that as
    agreement is how this gate passes a pair it never looked at: measured
    2026-10-13, a `~/.local/bin/jupytext` that raised on startup made both this
    gate and its pre-commit hook green on two notebooks papermill had stamped
    with `tags: []` on every cell, which CI then failed on. A tool that cannot
    run is not a passing check.
    """
    py = nb.with_suffix(".py")
    if not py.exists():
        return ""
    try:
        r = subprocess.run(
            [*_jupytext_cmd(), "--diff", str(py), str(nb)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
    except OSError as e:
        raise JupytextUnusable(f"could not execute jupytext: {e}") from e
    # jupytext --diff 无论是否打印了差异，都会以状态码 0 退出。前面已经试运行过命令，因此这里收到非零退出码，说明工具本身运行失败。
    if r.returncode != 0:
        raise JupytextUnusable(
            f"jupytext --diff exited {r.returncode} on {py.name}:\n"
            f"{(r.stderr or r.stdout).strip()[-800:]}"
        )
    return r.stdout.strip()


def main(argv: list[str]) -> int:
    try:
        desynced = [nb for nb in _selected(argv) if pair_diff(nb)]
    except JupytextUnusable as e:
        print(f"cannot check notebook/py pairs: {e}", file=sys.stderr)
        print(
            "\nThis is not a passing check - no pair was compared. Install jupytext into the\n"
            "environment running this gate (`uv run python .github/scripts/...` uses the\n"
            "locked one) and re-run.",
            file=sys.stderr,
        )
        return 2
    if not desynced:
        return 0

    # 显示文字：以下笔记本与配对的 py 文件存在差异，JupyterLab 将拒绝打开它们：
    print("notebook/py pairs disagree — JupyterLab will refuse to open these:")
    for nb in desynced:
        # 路径参数也可能位于仓库之外，例如为了复现 CI 失败而将拉取请求的最新版本提取到临时目录。报告该路径时不应抛出异常。
        try:
            shown = nb.relative_to(REPO_ROOT)
        except ValueError:
            shown = nb
        print(f"  {shown}")
    print(
        "\nReaders see a 'File Load Error' dialog, not a notebook (cf. public #372).\n"
        "Fix: `uv run python .github/scripts/strip_empty_cell_tags.py` if it is empty `tags: []`.\n"
        "Otherwise bring the .ipynb forward with the smallest command that covers the edit, and\n"
        "re-execute only if code that computes something changed:\n"
        "  markdown only, including adding/deleting/merging/retagging a markdown cell:\n"
        "    notebook_provenance.py sync-prose <nb.py>\n"
        "  figure alt text, alone or together with any of the above:\n"
        "    notebook_provenance.py sync-alt <nb.py>\n"
        "Both keep every output and the original executed_at. A bare `jupytext --sync` is not the\n"
        "route: it brings the pair into agreement without checking that the outputs still belong\n"
        "to the source, which is the claim the provenance stamp makes."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
