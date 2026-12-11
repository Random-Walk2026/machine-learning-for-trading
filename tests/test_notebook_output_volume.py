# 中文说明
# 一个单元格产生数万条输出，说明有日志记录器在向笔记本文件写入日志。
#
# `case_studies/etfs/10_dl_tsmixer.ipynb` 大小为 11.9 MB，共 441,860 行。按行数计算，它是仓库中第二长笔记本的 4x，
# 是同目录下 `09_dl_lstm` 的 118x。这些冗余输出没有一条是计算结果：
# Darts 每从一个检查点再训练五轮，就新建一个 Lightning 训练器，
# 每次新建都会输出“GPU 可用”、“TPU 可用”、“LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES”、
# 一条 litlogger 广告以及一行“`Trainer.fit` 已停止”。八折，每折一百轮，
# 每五轮一步，共新建 160 个训练器，其中一个单元格就存了 62,901 条输出。
#
# 读者会直接受到影响：这么大的笔记本在 GitHub 上无法渲染，在 JupyterLab 中也打不开，
# 因此读者根本看不到该章的配套笔记本内容。
#
# 要区分这种异常膨胀与正常的大文件，得看每个单元格的输出条数，光看字节数或行数无法判断。仓库中最大的两个
# 笔记本按字节数算都更大，因为它们包含大量图片，而图片本身就是内容。一幅图无论占多少字节，
# 都只算一条输出。2026-08-27 对所有超过 200 KB 的笔记本进行测量，
# 结果如下：
#
#     62,901  case_studies/etfs/10_dl_tsmixer.ipynb     <- 存在缺陷
#      5,629  05_synthetic_data/01_timegan.ipynb
#      2,068  case_studies/cme_futures/09_dl_lstm.ipynb
#        828  case_studies/etfs/09_dl_lstm.ipynb
#
# 上限比所有正常单元格的输出条数都高，还留有余量。因此，单元格里的日志记录器失控时，检查会失败，
# 而笔记本仅仅打印了大量内容，仍能通过检查。
"""A cell that emits tens of thousands of outputs has a logger writing into the artifact.

`case_studies/etfs/10_dl_tsmixer.ipynb` is 11.9 MB and 441,860 lines - 4x the next largest
notebook in the repository by line count, and 118x its own sibling `09_dl_lstm`. None of it is
result: Darts constructs a fresh Lightning trainer for every five-epoch checkpoint increment, and
each construction emits "GPU available", "TPU available", "LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES",
a litlogger advertisement and a "`Trainer.fit` stopped" line. Eight folds times a hundred epochs
in five-epoch steps is 160 trainers, and one cell carried 62,901 output entries.

The consequence is reader-facing: a notebook that size does not render on GitHub and does not open
in JupyterLab, so the chapter it belongs to has no readable artifact at all.

Outputs per cell rather than bytes or lines is what separates this from legitimate size. The two
largest notebooks in the repository are larger in bytes and are image-heavy, which is content; a
plot is one output entry however many bytes it holds. Measured across every notebook over 200 KB
on 2026-08-27:

    62,901  case_studies/etfs/10_dl_tsmixer.ipynb     <- the defect
     5,629  05_synthetic_data/01_timegan.ipynb
     2,068  case_studies/cme_futures/09_dl_lstm.ipynb
       828  case_studies/etfs/09_dl_lstm.ipynb

The cap sits above the whole legitimate distribution with room to spare, so it fails on a logger
loose in a cell and not on a notebook that prints a lot.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# 这个上限比最大的正常输出量（timegan，5,629 条）高一个数量级，比异常输出量
# （62,901 条）低一个数量级。为了让某个笔记本通过检查而提高上限，是修错了地方：应关掉
# 日志输出，就像 `darts_forecasting._trainer_kwargs` 已经对进度条所做的那样。
MAX_OUTPUTS_PER_CELL = 8_000


def _tracked_notebooks() -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "*.ipynb"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return [REPO / name for name in listed]


def _worst_cell(path: Path) -> tuple[int, int]:
    # 中文说明
    # 输出条数最多的单元格的（索引，输出条数）。
    """(index, output count) of the cell emitting the most outputs."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    counts = [(len(cell.get("outputs", [])), index) for index, cell in enumerate(notebook["cells"])]
    if not counts:
        return (-1, 0)
    count, index = max(counts)
    return (index, count)


@pytest.mark.parametrize("path", _tracked_notebooks(), ids=lambda p: p.relative_to(REPO).as_posix())
def test_no_cell_buries_its_results_in_log_output(path: Path) -> None:
    if not path.exists():
        pytest.skip("tracked but not present in this worktree")
    index, count = _worst_cell(path)
    name = path.relative_to(REPO) if path.is_relative_to(REPO) else path.name
    assert count <= MAX_OUTPUTS_PER_CELL, (
        f"{name} cell {index} carries {count:,} output entries, over the "
        f"{MAX_OUTPUTS_PER_CELL:,} cap. That is a logger writing into the artifact rather than a "
        "result: silence it at the source and re-run, rather than raising the cap."
    )


def test_the_cap_catches_a_logger_loose_in_a_cell(tmp_path: Path) -> None:
    # 中文说明
    # 只要输出呈现这种异常模式，检查就会失败，不依赖当前工作树的状态。
    #
    # 同一次变更还会重新运行当初促使我们编写这项检查的笔记本，因此等这个测试文件合入时，
    # 纳入版本控制的笔记本就已经清除了多余日志，上面的参数化测试对每个笔记本都会通过。
    # 没有这个测试，就无法区分全部通过究竟是因为笔记本都正常，还是因为检查从来不会报错。
    """The guard fails on the shape rather than only on today's tree.

    The notebook it was written for is re-run as part of the same change, so by the time this
    file lands the tracked artifact is clean and the parameterized case above passes on every
    notebook. Without this, that green would be indistinguishable from a guard that never fires.
    """
    path = tmp_path / "noisy.ipynb"
    noisy = {
        "cells": [
            {
                "cell_type": "code",
                "source": [],
                "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": ["GPU available\n"]}
                ]
                * (MAX_OUTPUTS_PER_CELL + 1),
            }
        ]
    }
    path.write_text(json.dumps(noisy), encoding="utf-8")
    index, count = _worst_cell(path)
    assert (index, count) == (0, MAX_OUTPUTS_PER_CELL + 1)
    with pytest.raises(AssertionError, match="logger writing into the artifact"):
        test_no_cell_buries_its_results_in_log_output(path)
