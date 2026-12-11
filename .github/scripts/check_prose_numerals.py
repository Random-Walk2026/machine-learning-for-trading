#!/usr/bin/env python3
# 中文说明
# 表示结果的数值应放在图、表或带有 `results` 标签的单元格中，不应直接写入正文。
#
# `rules/notebook-standards.md` 的 N1/N2 条款规定，数值可出现在图和带有
# `results` 标签的单元格中，正文其他位置不得出现，未标记的 Markdown 单元格中也不得手动写入结果值。
# 原因在于运行机制，而非行文风格。重新执行笔记本时，笔记本计算的每个值都会更新，
# 手动写入正文的值却不会随之更新。这样一来，句中的数值就会与旁边的输出不一致，
# 而仓库中没有任何机制能发现这种不一致。通过 `display(Markdown(f"..."))` 显示或
# 输出到表中的值不会过时，因为它就是刚刚计算出的数值。
#
# 这项检查省去了一遍人工核对。过去，每次重新渲染笔记本，都得有人逐一通读 Markdown 单元格，
# 找出发生变化的数值。遵守这条规则后，正文中就没有这样的数值需要查找，
# 只需查看图即可。
#
# **这条规则只拦截新增的违规位置，不要求全面清理旧问题。** Stefan 在 2026-09-11 引入该条款时
# 明确要求：对当前打开的任何笔记本和此后新写的所有内容应用这条规则；如果某个笔记本
# 原本就没人改，则其中已有的违规之处可以暂时保留。
# `.github/ci/prose-numerals.txt` 列出了目前已有的违规位置，每行一条，格式为
# `<path> <numeral>       <count>`。出现清单以外的违规位置，检查就会失败。清单中记录的位置已不再违规，检查也会失败。
# 这样，随着笔记本因其他原因重新执行，清单会逐步缩短，不会成为一份只反映旧版内容的过时记录。
# 这与 `.github/ci/figure-prose-recomputed.txt` 的做法相同，
# 原因也一样：修复问题需要修改代码单元格，
# 并重新执行笔记本。
#
# 这里有意将检查的数字限定在很小的范围内，因为一次误报就会让原本没有问题的句子无法通过检查。
# 只检查小数或百分数。单独出现的整数更常表示计数、年份、参数或页码，很少表示结果；
# 如果把整数也全部纳入检查，仓库中每一处“两层，每层 64 个单元”都会被报出。
# 检查会跳过交叉引用，包括连续引用的范围和并列引用的列表（如“第 19.4 节（回撤）、第 19.7 节和第 19.8 节”）。
# 带编号的标题、行内代码、数学表达式、链接目标和 URL 也会跳过。
# 这些都是字面内容，是否过时由其他规则检查。
#
# 这项检查无法判断一句话是否在没有给出具体数值的情况下描述了结果。“集成模型表现更好”
# 与手动写入的数值一样会过时，而正则表达式无法识别这种情况。
# `rules/notebook-standards.md` 第 1012 行对 N8 条款已有同样的说明。本文件处理的是机器能够判定的那部分问题，
# 也正是之前需要人工通读核对的那部分。
#
# 仅使用标准库，不导入或执行任何待检查的代码。`--selftest` 验证每条规则在应当触发时触发，在不应触发时不触发。
"""A result number belongs in a figure, a table or a cell tagged `results` - not in prose.

Clause N1/N2 of `rules/notebook-standards.md`: numbers appear in figures and in cells tagged
`results`, nowhere else in prose, and no result value is typed into an untagged markdown cell.
The reason is mechanical rather than stylistic. Every value a notebook computes moves when the
notebook is re-executed, and a value typed into prose does not move with it, so the sentence
and the output beside it disagree and nothing in the repository can see that they do. A value
shown through `display(Markdown(f"..."))` or printed into a table cannot go stale, because it
is the number just computed.

What this gate buys is a read that no longer has to happen. Re-rendering a notebook used to
mean a human reading every markdown cell to find the numbers that moved; where this rule holds
there are none to find, and the read is the figures alone.

**The rule is gated against NEW sites, not swept.** Stefan's ruling of 2026-09-11 that
introduced the clause says it in as many words: apply it to whatever notebook is open and to
anything written from now on, and leave a violation alone in a notebook nobody is otherwise
touching. `.github/ci/prose-numerals.txt` lists the sites that exist today, one per line as
`<path>\t<numeral>\t<count>`. An unlisted site fails. A listed site that is gone also fails, so
the list shrinks as notebooks are re-executed for other reasons rather than rotting into a
description of a corpus that has moved on. The same shape as
`.github/ci/figure-prose-recomputed.txt`, and for the same reason: the fix is a code-cell
change that costs a re-execution.

What counts as a numeral here is deliberately narrow, because the cost of a false positive is
a red gate on an honest sentence. Only a decimal or a percentage counts - a bare integer is a
count, a year, a parameter or a page far more often than it is a result, and reading them all
would report every "two layers of 64 units" in the repository. Cross-references are skipped,
including ranges and lists of them ("Sections 19.4 (drawdowns), 19.7 and 19.8"), as are
numbered headings, inline code, math, link targets and URLs, each of which is a literal whose
staleness a different rule owns.

What it does NOT decide: whether a sentence narrates a result without naming one. "The ensemble
does better" goes stale exactly as a typed number does, and no regex reaches it;
`rules/notebook-standards.md` line 1012 already says so of clause N8. This file is the half a
machine can settle, which is also the half that was costing a human read.

Stdlib only, nothing imported or executed. `--selftest` proves each rule fires and does not fire.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ALLOWLIST = Path(__file__).resolve().parents[2] / ".github" / "ci" / "prose-numerals.txt"

# 小数或百分数。排除单独出现的整数，原因见模块文档字符串。
NUMERAL = re.compile(r"(?<![\w.$])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![\w])")

# 引出交叉引用的词，其后可跟有“Reference”，中间可有 Markdown 强调标记或标点，
# 例如“第 13.9 节”、“**章节引用**: 8.2”、“第 8 章，”。
XREF_WORDS = (
    r"(?:chapters?|sections?|figures?|tables?|appendix|appendices|equations?|eq\.|§|parts?"
    r"|steps?|listings?|volumes?|editions?|notebooks?|versions?|python|cuda|isbn|rfc|pages?"
    r"|pp\.)"
)
XREF = re.compile(XREF_WORDS + r"(?:\s*\**\s*references?)?\s*\**\s*[:.\-]?[\s,]*$", re.I)
# 匹配一串交叉引用中单个条目的尾部，使扫描能从“19.4（回撤与恢复）, 19.7”
# 向前追溯到引出这组引用的“Sections”。
XREF_RUN = re.compile(r"[\d.]+\s*(?:\([^()]*\))?\s*(?:[-–—,&]|\bto\b|\band\b|\s)+$", re.I)
XREF_HOPS = 8
XREF_WINDOW = 48

# 由其他规则检查是否过时的数字，在扫描前用空格替换，以保留原有偏移量。
MASKED = re.compile(r"`[^`]*`|\$\$.*?\$\$|\$[^$\n]*\$|\[[^\]]*\]\([^)]*\)|https?://\S+", re.S)
# “### 12.3 D3.js 网页导出”中的数字是标题编号，不是结果值。
HEADING_NUMBER = re.compile(r"^\s{0,3}#{1,6}\s+[\d.]*$")


def mask(text: str) -> str:
    # 中文说明
    # 用空格替换行内代码、数学表达式、链接目标和 URL，保留每个字符的偏移量。
    """Blank code spans, math, link targets and URLs, keeping every offset."""
    return MASKED.sub(lambda m: " " * len(m.group(0)), text)


def introduces_cross_reference(text: str, start: int) -> bool:
    # 中文说明
    # 如果 `start` 处的数字是一串交叉引用的延续，则返回 True，无论这串引用有多长。
    """True when the numeral at `start` continues a cross-reference, however long the run."""
    cursor = start
    for _ in range(XREF_HOPS):
        before = text[max(0, cursor - XREF_WINDOW) : cursor]
        if XREF.search(before):
            return True
        run = XREF_RUN.search(before)
        if run is None:
            return False
        cursor = max(0, cursor - XREF_WINDOW) + run.start()
    return False


def numerals(text: str):
    # 中文说明
    # 逐个产出手动写入单个 Markdown 单元格正文的结果数值。
    """Yield every result numeral typed into one markdown cell's text."""
    masked = mask(text)
    for match in NUMERAL.finditer(masked):
        token = match.group(0)
        bare = token.rstrip("%").replace(",", "")
        if "." not in bare and not token.endswith("%"):
            continue  # 单独出现的整数更常表示计数、年份或参数
        line_start = masked.rfind("\n", 0, match.start()) + 1
        if HEADING_NUMBER.match(masked[line_start : match.end()]):
            continue
        if introduces_cross_reference(masked, match.start()):
            continue
        yield token


def markdown_cells(src: str):
    # 中文说明
    # 为 Jupytext 百分号格式的每个 Markdown 单元格产出 (text, tagged_results)。
    """Yield (text, tagged_results) for each jupytext percent markdown cell."""
    lines = src.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("# %% [markdown]"):
            tagged = "results" in lines[i]
            body = []
            i += 1
            while i < len(lines) and not lines[i].startswith("# %%"):
                line = lines[i]
                body.append(line[2:] if line.startswith("# ") else "")
                i += 1
            yield "\n".join(body), tagged
        else:
            i += 1


def check_source(src: str) -> dict[str, int]:
    # 中文说明
    # 统计一个笔记本中每个结果数值在未标记的 Markdown 单元格中被手动写入的次数。
    """Count each result numeral typed into an untagged markdown cell of one notebook."""
    found: dict[str, int] = {}
    for text, tagged in markdown_cells(src):
        if tagged:
            continue
        for token in numerals(text):
            found[token] = found.get(token, 0) + 1
    return found


def notebook_sources(roots: list[Path]) -> list[Path]:
    # 中文说明
    # 仅返回所有配对的笔记本源文件。
    #
    # 笔记本源文件是指同目录下有已提交的配套 `.ipynb` 文件的 `.py` 文件，凭这一点可以将笔记本
    # 与 `tests/` 下的字符串测试夹具区分开。显式指定的文件按原样接受，因此临时副本
    # 也可以直接检查。跳过名称以点开头的目录，因为 `.venv` 中有数以万计的文件，
    # 其中没有一个是笔记本。
    """Every paired notebook source, and nothing else.

    A notebook source is a `.py` with a committed `.ipynb` beside it, which is what separates
    a notebook from the string fixtures under `tests/`. A named file is taken as given, so a
    scratch copy can still be checked directly. Dot-directories are skipped: `.venv` holds tens
    of thousands of files and none of them is a notebook.
    """
    out: list[Path] = []
    for root in roots:
        if root.is_file():
            out.append(root)
            continue
        for path in sorted(root.rglob("*.py")):
            if any(part.startswith(".") for part in path.parts):
                continue
            if path.with_suffix(".ipynb").exists():
                out.append(path)
    return out


def read_allowlist() -> dict[tuple[str, str], int]:
    # 中文说明
    # 以 {(path, numeral): count} 的形式记录目前已有的违规位置。
    """The sites that exist today, as {(path, numeral): count}."""
    allowed: dict[tuple[str, str], int] = {}
    if not ALLOWLIST.exists():
        return allowed
    for line in ALLOWLIST.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        path, token, count = line.split("\t")
        allowed[(path, token)] = int(count)
    return allowed


SELFTEST_MUST_FIRE = [
    ("the mean validation IC is **+0.072** on the primary label", "+0.072"),
    ("Coverage is 76.0% of the keys the label file needs", "76.0%"),
    ("its probabilistic Sharpe p-value is 0.0107, so it survives", "0.0107"),
    ("the eight fold ICs run +0.018, -0.023 and +0.073 across folds", "+0.018"),
]

SELFTEST_MUST_NOT_FIRE = [
    "**Book Reference**: Chapter 13, Section 13.5 (Modern transformer variants).",
    "the authoritative comparison is the walk-forward evaluation in Section 13.9.",
    "## Book reference Sections 19.4 (drawdowns and recovery), 19.7 (adaptive controls), "
    "and 19.8 (kill switches).",
    "**Chapter 8: Feature Engineering** **Section Reference**: 8.2 - Price-Derived Features",
    "### 12.3 D3.js Web Export",
    "the window is `LOOKBACK` long and the stride is `patch_len / 2`",
    "under exchangeability the intervals have at least $1-\\alpha$ marginal coverage",
    "see [the Vovk reference](https://example.org/vovk/2005.1) for the proof",
    "two LSTM layers with a hidden state of 64 and 50 Monte Carlo samples",
    "Table 13.5 reports the results this notebook produces.",
]


def selftest() -> int:
    failures = []
    for text, expected in SELFTEST_MUST_FIRE:
        got = list(numerals(text))
        if expected not in got:
            failures.append(f"must fire but did not: {text!r} (found {got})")
    for text in SELFTEST_MUST_NOT_FIRE:
        got = list(numerals(text))
        if got:
            failures.append(f"must not fire but did: {text!r} (found {got})")
    tagged = '# %% [markdown] tags=["results"]\n# The validation IC is +0.072.\n'
    if check_source(tagged):
        failures.append("a cell tagged results must be exempt, and was not")
    untagged = "# %% [markdown]\n# The validation IC is +0.072.\n"
    if not check_source(untagged):
        failures.append("an untagged cell carrying the same sentence must fire, and did not")
    for failure in failures:
        print(failure)
    if failures:
        # 显示文字：有 `{len(failures)}` 个自测用例失败
        print(f"\n{len(failures)} selftest case(s) failed")
        return 1
    # 显示文字：自测：`{len(SELFTEST_MUST_FIRE)}` 个用例触发规则，`{len(SELFTEST_MUST_NOT_FIRE)}` 个用例未触发，带标签的单元格已获豁免
    print(
        f"selftest: {len(SELFTEST_MUST_FIRE)} cases fire, "
        f"{len(SELFTEST_MUST_NOT_FIRE)} do not, tagging exempts"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    repo = Path(__file__).resolve().parents[2]
    roots = [p.resolve() for p in args.paths] or [repo]
    allowed = read_allowlist()
    problems: list[str] = []
    seen: dict[tuple[str, str], int] = {}

    for path in notebook_sources(roots):
        try:
            found = check_source(path.read_text(encoding="utf-8", errors="replace"))
        except OSError as exc:  # 无法读取的文件不能算作通过检查
            print(f"{path}: cannot read: {exc}", file=sys.stderr)
            return 2
        try:  # 仓库内的路径用相对路径更易读，仓库外的路径保留绝对路径
            rel = str(path.resolve().relative_to(repo))
        except ValueError:
            rel = str(path)
        for token, count in sorted(found.items()):
            seen[(rel, token)] = count
            budget = allowed.get((rel, token), 0)
            if count > budget:
                problems.append(
                    f"{rel}: {token} is typed into prose "
                    f"({count} time(s), {budget} listed) - clause N1/N2 puts a result number "
                    "in a figure, a table, or a cell tagged results"
                )

    # 如果清单中记录的位置已不再违规，说明笔记本已重新执行，但清单中对应的行
    # 尚未删除。报告这种情况能让清单逐步缩短，以免过时。仅在检查整个仓库时才这样做：
    # 如果只检查一个文件，其他文件对应的记录自然都不会出现在检查结果中。
    if roots == [repo]:
        for (rel, token), count in sorted(allowed.items()):
            if seen.get((rel, token), 0) < count:
                problems.append(
                    f"{ALLOWLIST.relative_to(repo)}: {rel} no longer types {token} into prose "
                    f"{count} time(s) - lower the count or delete this line"
                )

    for problem in problems:
        print(problem)
    if problems:
        # 显示文字：正文中有 `{len(problems)}` 个结果数值出现在图、表或带 results 标签的单元格之外
        print(f"\n{len(problems)} prose numeral(s) outside a figure, a table or a results cell")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
