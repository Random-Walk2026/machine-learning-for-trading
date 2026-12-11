#!/usr/bin/env python3
# 中文说明
# 从已提交的笔记本中移除嵌入的 Plotly 图形 JSON。
#
# Plotly 的笔记本渲染器会将每条轨迹的每个数据点都序列化，以 ``application/vnd.plotly.v1+json`` 类型写入 ``.ipynb``，同时保存同一幅图的静态 ``image/png``。使用活动内核时，JSON 提供交互功能。包括 GitHub 在内的静态阅读器显示 PNG。
#
# 这些数据会让读者花时间等待。``04_fundamental_alternative_data/01_academic_characteristics.ipynb`` 大小为 25.3 MB，源代码只占 0.03 MB，压缩前 Plotly JSON 占 26.1 MB。2026-10-01 实测，在 github.com 上打开后，内容窗格空白了二十多秒。一位亚马逊读者评价这些笔记本根本没法读，加载耗时确实有据可查。仓库中笔记本的单元格数中位数为 37，代码行数中位数为 429，规模并不大。
#
# 全仓库有 203 本笔记本含有 Plotly 输出，共 654 处。**全部 654 处都带有备用的 ``image/png`` 静态图**，JSON 总共占用 0.11 GB。
#
# 对读者的影响
# ------------
#
# 直接在 GitHub 上浏览已提交的笔记本时，读者将无法悬停查看数据、缩放或切换图例中的系列。图形本身仍可以通过 PNG 查看。读者如果运行笔记本，执行单元格就会根据数据重新生成图形，所有交互功能也会恢复。
#
# 如果某项 Plotly 输出没有备用静态图，它就是这幅图的唯一副本。脚本会跳过这种输出并报告情况，让文件保持原样。
#
# 为什么不用重新执行笔记本
# ------------------------
#
# ``notebook_provenance.py`` 中的 ``outputs_digest`` 会对输出计算哈希，因此移除嵌入数据后，检查会将输出判为过期。重新执行既费资源，又会把 Plotly JSON 原封不动地写回来，让检查要求的操作恰好撤销这次修复。``sanitize_notebook_paths.py`` 处理输出中的本机路径，以及 ``VOLATILE_OUTPUT_KEYS`` 处理图形的 ``alt`` 属性时，依据的都是这个道理。要将本次清理纳入记录，运行::
#
#     uv run python .github/scripts/notebook_provenance.py sync-plotly <nb.ipynb>
#
# 该命令从已提交的笔记本重新推导清理结果，拒绝其他修改。
#
#     strip_plotly_json.py            # 就地改写所有由 Git 跟踪的笔记本
#     strip_plotly_json.py a.ipynb    # 只处理指定的笔记本
#     strip_plotly_json.py --check    # 仅报告，有文件需要改动时以状态码 1 退出
"""Strip the embedded Plotly figure JSON from committed notebooks.

Plotly's notebook renderer serializes every data point of every trace into the
``.ipynb`` under ``application/vnd.plotly.v1+json``, beside a static ``image/png``
of the same figure. The JSON is what makes a chart interactive in a live kernel;
the PNG is what every static reader shows, GitHub included.

That costs a reader real time. ``04_fundamental_alternative_data/01_academic_characteristics.ipynb``
is 25.3 MB, of which 0.03 MB is source and 26.1 MB (pre-compaction) is Plotly JSON.
Measured 2026-10-01: opening it on github.com left the content pane empty for over
twenty seconds. An Amazon reviewer described the notebooks as impossible to read,
and this is the part of that complaint with something behind it - the median
notebook here is 37 cells and 429 lines of code, which is not large.

Across the repository: 654 Plotly outputs in 203 notebooks, **all 654 carrying an
``image/png`` fallback**, 0.11 GB of JSON in total.

What is lost and what is not
----------------------------
Lost: hover, zoom and legend toggling for a reader browsing the committed notebook
on GitHub without running it. Not lost: the figure itself, which the PNG shows, and
not the interactivity for anyone who runs the notebook, because executing the cell
rebuilds the figure from the data.

So this never strips a Plotly output that has no static fallback - that would delete
the only copy of the figure. Such an output is skipped and reported, and the file is
left alone.

Why this is not a re-run
------------------------
``outputs_digest`` in ``notebook_provenance.py`` hashes the outputs, so a strip reads
as stale. Re-executing is the wrong answer and not merely an expensive one: a re-run
writes the Plotly JSON straight back, so the gate would be demanding the one action
that undoes the fix. That is the argument ``sanitize_notebook_paths.py`` makes for a
machine path in an output, and ``VOLATILE_OUTPUT_KEYS`` makes for figure ``alt``.
Fold a strip in with::

    uv run python .github/scripts/notebook_provenance.py sync-plotly <nb.ipynb>

which re-derives the strip from the committed notebook and refuses anything else.

    strip_plotly_json.py            # rewrite every tracked notebook in place
    strip_plotly_json.py a.ipynb    # selected notebooks
    strip_plotly_json.py --check    # report only, exit 1 if any would change
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sanitize_notebook_paths import REPO_ROOT, _iter_notebooks  # noqa: E402

PLOTLY_MIME = "application/vnd.plotly.v1+json"
# 阅读已提交笔记本时，读者看到的是这些格式中的一种。SVG 也算，因为它是同一幅图的静态图像，不会额外保存一份交互数据。
STATIC_FALLBACKS = frozenset({"image/png", "image/jpeg", "image/svg+xml"})


def strip_plotly(raw: str) -> tuple[str, int, int]:
    # 中文说明
    # 返回（改写后的 JSON 文本，已清理的输出数，原样保留的输出数）。
    #
    # 沿用 ``sanitize_notebook`` 的函数签名，使检查可以用同一方式从已提交的文本重新推导修改。这里重新序列化对象。有效载荷嵌套很深，直接用正则表达式匹配原始文本容易出错。
    """Return (rewritten JSON text, outputs stripped, outputs left alone).

    Mirrors ``sanitize_notebook``'s signature so the gate can re-derive the rewrite
    from the committed text the same way. Reserializes rather than editing raw text,
    because the payload is a deeply nested object and regex-matching one is fragile.
    """
    nb = json.loads(raw)
    stripped = skipped = 0
    for cell in nb.get("cells", []):
        for output in cell.get("outputs") or []:
            data = output.get("data")
            if not isinstance(data, dict) or PLOTLY_MIME not in data:
                continue
            if STATIC_FALLBACKS & set(data):
                del data[PLOTLY_MIME]
                stripped += 1
            else:
                # 这是这幅图的唯一副本，移除这项输出就会把图删掉。
                skipped += 1
    if not stripped:
        return raw, 0, skipped
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n", stripped, skipped


def _display(path: Path) -> str:
    # 中文说明
    # 能以仓库为基准时显示相对路径，其他情况显示绝对路径。
    #
    # 仓库以外的笔记本也是合法参数，例如临时副本或正在审查的文件。打印文件名不应使程序崩溃。
    """Repo-relative where that is meaningful, absolute otherwise.

    A notebook outside the repository is a legitimate argument - a scratch copy, a
    file under review - and must not crash the run just to print its name.
    """
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _process(path: Path, *, check: bool) -> tuple[bool, int, int]:
    raw = path.read_text(encoding="utf-8")
    new, stripped, skipped = strip_plotly(raw)
    if stripped and not check:
        path.write_text(new, encoding="utf-8")
    return bool(stripped), stripped, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("notebooks", nargs="*", type=Path)
    ap.add_argument("--check", action="store_true", help="report only; exit 1 if any would change")
    args = ap.parse_args()

    # 在打印任何路径之前先解析它。用户通常键入相对路径。先前未解析的路径传给 `relative_to(REPO_ROOT)` 时会触发 ValueError，但只有实际需要报告内容时才会走到这里，所以在已经清理过的工作树上运行会掩盖问题。
    paths = [p.resolve() for p in args.notebooks] or _iter_notebooks()
    dirty: list[Path] = []
    total_stripped = total_skipped = 0
    saved = 0
    for path in paths:
        before = path.stat().st_size
        changed, stripped, skipped = _process(path, check=args.check)
        total_stripped += stripped
        total_skipped += skipped
        if skipped:
            # 显示文字：`{_display(path)}` 有 `{skipped}` 项 Plotly 输出没有备用静态图，已原样保留
            print(
                f"{_display(path)}: {skipped} Plotly output(s) with no static fallback, left alone"
            )
        if changed:
            dirty.append(path)
            saved += before - (before if args.check else path.stat().st_size)

    if not dirty:
        # 显示文字：没有需要移除的嵌入式 Plotly JSON（其中 `{total_skipped}` 项输出没有备用静态图）
        print(f"no embedded Plotly JSON to strip ({total_skipped} output(s) had no fallback)")
        return 0

    verb = "would strip" if args.check else "stripped"
    # 显示文字：`{verb}` `{len(dirty)}` 本笔记本中的 `{total_stripped}` 项 Plotly 输出
    print(f"{verb} {total_stripped} Plotly output(s) from {len(dirty)} notebook(s)")
    if not args.check:
        # 显示文字：已移除 `{saved / 1000000.0:.1f}` MB
        print(f"{saved / 1e6:.1f} MB removed")
    for path in dirty:
        print(f"  {_display(path)}")
    return 1 if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
