#!/usr/bin/env python
# 中文说明
# 将已执行的笔记本渲染为独立 HTML 文件，并保留各图的替代文本。
#
#     uv run .github/scripts/render_notebook.py case_studies/etfs/03_financial_features.ipynb         --out-dir ~/ml4t/review
#
# `jupyter nbconvert --to html` 使用 `lab` 模板。该模板从输出的 `image/png` 元数据中读取宽度、高度和背景设置，却不读取 `alt`。`utils.style.show_with_alt` 确实把描述存到了渲染器应该查找的位置，但 `HTMLExporter` 随后把每个缺失的 alt 都替换成“No description has been provided for this image”（未提供此图的描述）。于是，为本书编写的所有配图描述都准确无误，保存位置也正确，却没有出现在页面上。
#
# 此处选用仓库自己的 `ml4t` 模板。它继承 `lab` 模板，并覆盖其中负责图像的两个模板块。脚本还会报告有多少图片带有真实描述。这个数字就是核验依据：如果一本笔记本的全部图都经由 `show_with_alt` 输出，缺失描述的图片数应为零。
"""Render an executed notebook to standalone HTML, keeping the figures' alt text.

    uv run .github/scripts/render_notebook.py case_studies/etfs/03_financial_features.ipynb \
        --out-dir ~/ml4t/review

`jupyter nbconvert --to html` uses the `lab` template, which reads width, height and
the background hints out of an output's `image/png` metadata and never reads `alt`.
`utils.style.show_with_alt` stores the description exactly where a renderer should
look for it, and `HTMLExporter` then replaces every missing alt with "No description
has been provided for this image". So every figure description written for this book
was accurate, stored correctly, and absent from the page.

This selects the repo's `ml4t` template, which is the `lab` template with those two
image blocks overridden, and reports how many images carry a real description. That
count is the check: a notebook whose figures all went through `show_with_alt` should
report zero missing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_BASEDIR = REPO_ROOT / ".jupyter" / "nbconvert_templates"
TEMPLATE_NAME = "ml4t"
PLACEHOLDER = "No description has been provided for this image"


def render(notebook: Path, out_dir: Path, name: str | None) -> Path:
    import nbformat
    from nbconvert import HTMLExporter

    # 两项都要传给构造函数。`extra_template_basedirs` 带有 `affects_environment` 标记，而模板会在 `__init__` 期间解析。等初始化完成后再赋值就太晚了，程序会找不到仓库自带的模板。
    exporter = HTMLExporter(
        template_name=TEMPLATE_NAME, extra_template_basedirs=[str(TEMPLATE_BASEDIR)]
    )

    body, _ = exporter.from_notebook_node(
        nbformat.read(notebook, as_version=4),
        resources={"metadata": {"path": str(notebook.parent)}},
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name or notebook.stem}.html"
    out_path.write_text(body, encoding="utf-8")
    return out_path


def report_alt_coverage(html: str) -> tuple[int, int]:
    # 中文说明
    # 返回（有描述的图片数，没有描述的图片数）。
    #
    # 空的 ``alt`` 或只有空白字符的 ``alt`` 均计为没有描述。它们出现在页面上时，效果与占位文字相同：屏幕阅读器都会将该图报告为没有标签。如果把这些也统计为已描述，就会在图片没有说明的情况下误报覆盖完整。
    """Return (images carrying a description, images carrying none).

    An empty or whitespace-only ``alt`` counts as none. It reaches the page exactly as
    the placeholder does - a screen reader announces an unlabelled image either way -
    so counting it would let this report call the coverage complete while the figure
    is undescribed.
    """
    from bs4 import BeautifulSoup

    images = BeautifulSoup(html, features="html.parser").select("img")
    missing = sum(1 for img in images if img.attrs.get("alt", "").strip() in ("", PLACEHOLDER))
    return len(images) - missing, missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path.home() / "ml4t" / "review")
    parser.add_argument(
        "--name",
        help="output stem; defaults to the notebook's, so pass <case_study>_<notebook> "
        "when rendering nine notebooks that share a name into one directory",
    )
    args = parser.parse_args()

    out_path = render(args.notebook, args.out_dir.expanduser(), args.name)
    described, missing = report_alt_coverage(out_path.read_text(encoding="utf-8"))

    print(f"{out_path}")
    # 显示文字：有 `{described}` 张图片带有描述，`{missing}` 张没有描述
    print(f"{described} image(s) carry a description, {missing} do not")
    if missing:
        print(
            f"The {missing} without one render as '{PLACEHOLDER}'. Every figure a "
            "notebook shows should go through utils.style.show_with_alt.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
