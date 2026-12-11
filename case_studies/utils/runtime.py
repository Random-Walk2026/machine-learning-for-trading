# 中文说明
# 模型运行器的运行溯源与资源用量测量。
#
# 任何模型族的源码标识都不包含本模块：线性模型和 GBM 计算哈希时使用的各项版本声明均未涵盖本模块，
# 表格深度学习模型、序列模型、潜因子模型和因果推断模型计算哈希时使用的源文件摘要也都未列出本模块。
# 我们必须能够调整一次运行*对自身情况的记录*，而无须重新拟合整个模型族。
# 因此，溯源信息的声明和资源用量的采集都放在这里，而非各个运行器中。
# 若将其中任何部分移入参与摘要计算的模块，
# 今后每次修改这部分内容都要重新拟合。
#
# 本模块中的任何内容都不得影响拟合结果。
"""Operational provenance and resource measurement for model runners.

This module is in no family's source identity: it is described by none of the declared versions
that linear and GBM hash, and it is listed in none of the source-file digests that tabular DL,
sequence models, latent factors and causal inference hash. What a run *records about itself* must
be changeable without refitting a family, which is why the declared provenance and the resource
capture live here rather than in the runners - moving any of it into a digested module would make
every future edit to it cost a refit.

Nothing in this module may influence a fitted result.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

# resource 模块仅适用于 POSIX，而每个模型运行器都会导入本模块，因此直接导入 resource 曾导致
# `import case_studies.utils.gbm` 在原生 Windows 上立即失败。econml 0.17.0 使 `uv sync` 能在该平台上顺利完成后，
# 按读者的安装流程验证时才发现了这个问题。resource 提供的两项读数在下方都有完全等价的 Windows 实现。
# 这里的代码均不影响拟合结果，
# 因此各平台测量资源开销的方式有差异，并不意味着拟合结果有差异。
try:
    import resource
except ModuleNotFoundError:  # pragma: no cover - Windows
    resource = None

__all__ = [
    "ResourceUsage",
    "capture_resources",
    "cpu_seconds",
    "peak_rss_bytes",
    "resource_measurement",
    "runtime_provenance",
    "source_commit",
    "worktree_marker",
]


def worktree_marker(repository_root: Any | None = None) -> str:
    # 中文说明
    # 返回后缀，表明记录的提交是否与工作树一致。
    #
    # 提交标识的是已提交的内容，实际执行的内容可能不同。如果从带有未提交修改的
    # 工作树启动运行，记录行就会将此次运行归于一个不可能产生该次运行的源码版本，
    # 而行内没有任何信息指出这一点。以下三种状态各有不同含义：
    #
    # * ``""`` - 工作树与提交一致。
    # * ``"+dirty"`` - 至少有一个已跟踪文件与提交不一致，无论修改是否已暂存。
    # * ``"+untracked"`` - 所有已跟踪文件均与提交一致，但存在未跟踪的内容。
    #   这种不一致程度较轻，却仍不可忽略：未跟踪的模块可以被导入，
    #   未跟踪的产物也可以被读取。
    # * ``"+unknown"`` - git 无法判断，记录行也就无法给出结论。
    #
    # 这三个词及其按严重程度排列的顺序，与 ``ml4t/agents`` 中
    # ``scripts/nb-run.sh:1103`` 处的 ``py_vs_head`` 完全一致，因此读者比较登记表
    # 与注册表中的记录行时，可以按同一标准解读标记。
    #
    # 只有在此更改生效后写入的运行记录才带有标记。历史记录没有标记，并不表示当时的工作树是干净的。
    # 用来比对的工作树已不存在，因此无法回填标记，
    # 也未尝试回填。
    #
    # 另一仓库中的那个标记回答的问题更具体，只说明单个笔记本配套的 .py 文件是否与
    # HEAD 一致，该标记不会写入本列。
    """Return the suffix that says whether the recorded commit describes the tree.

    A commit names what was committed, not what was executed. A run started from a
    worktree carrying uncommitted edits attests a source that could not have produced
    it, and nothing in the row says so. Three states, each distinct:

    * ``""`` - the worktree matched the commit.
    * ``"+dirty"`` - a tracked file differed, staged or not.
    * ``"+untracked"`` - every tracked file matched and something untracked was present.
      It is the weaker failure and still a failure: an untracked module is importable
      and an untracked artifact is readable.
    * ``"+unknown"`` - git could not answer, so neither can the row.

    Same three words, in the same order of severity, as ``py_vs_head`` at
    ``scripts/nb-run.sh:1103`` in ``ml4t/agents``, so a reader comparing a register row
    with a registry row is comparing like with like.

    Only runs written after this lands carry a marker. An unmarked historical row is
    not a clean one; the trees it would have been compared against are gone, so no
    backfill is possible and none is attempted.

    That marker answers a narrower question - whether one notebook's paired .py matches
    HEAD, in a different repository - and does not reach this column.
    """
    command = ["git", "--no-optional-locks"]
    if repository_root is not None:
        command += ["-C", str(repository_root)]
    command += ["status", "--porcelain"]
    try:
        status = subprocess.check_output(command, stderr=subprocess.DEVNULL, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "+unknown"
    lines = [line for line in status.splitlines() if line.strip()]
    if any(not line.startswith("??") for line in lines):
        return "+dirty"
    return "+untracked" if lines else ""


def source_commit(repository_root: Any) -> str:
    # 中文说明
    # 返回执行此次运行所基于的提交，并在末尾附上工作树标记。
    #
    # 如果 git 完全无法给出提交信息，则返回 ``unknown``。关于后缀的含义，以及为何缺少标记
    # 不能证明工作树是干净的，请参见 :func:`worktree_marker`。
    """Return the commit the run was executed from, with a worktree marker appended.

    ``unknown`` when git cannot answer at all. See :func:`worktree_marker` for what the
    suffix means and why an unmarked row is not evidence of a clean tree.
    """
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return commit + worktree_marker(repository_root)


def runtime_provenance(
    repository_root: Any,
    *,
    entry_point: str,
    packages: dict[str, str],
    **extra: Any,
) -> dict[str, Any]:
    # 中文说明
    # 返回随每条训练记录一同写入的溯源声明。
    #
    # 这是不可变的那部分信息，描述本次运行的身份，而非其资源开销。它只在登记记录行时写入一次，
    # 再次登记时会逐字节比对，
    # 因此不得向其中添加实测值。
    """Return the declared provenance written beside every training row.

    This is the immutable half: what the run was, not what it cost. It is written once when the
    row is registered and is compared byte for byte on re-registration, so measured quantities
    must not be added to it.
    """
    record = {
        "entry_point": entry_point,
        "packages": dict(packages),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "source_commit": source_commit(repository_root),
    }
    record.update(extra)
    return record


class ResourceUsage(dict):
    # 中文说明
    # 一次拟合的资源开销。退出 :func:`capture_resources` 代码块时填入。
    """What one fit cost. Populated when the :func:`capture_resources` block exits."""

    @property
    def elapsed_s(self) -> float:
        return float(self.get("elapsed_s", 0.0))


def _windows_peak_working_set() -> int:
    # 中文说明
    # 本进程的峰值工作集大小，以字节为单位，对应于 Windows 上的 `ru_maxrss` 读数。
    #
    # `PROCESS_MEMORY_COUNTERS` 的前两个字段依次为 `cb` 和 `PageFaultCount`，随后是八个 `SIZE_T` 字段，
    # 其中第一个是 `PeakWorkingSetSize`。报告值已以字节为单位，无须换算。
    # 失败时返回 0 会造成测量失实。此处不抛出异常，
    # 只有当 API 本身拒绝请求时，调用方才会得到零值。
    """Peak working set of this process, in bytes - the Windows reading of `ru_maxrss`.

    `PROCESS_MEMORY_COUNTERS` is `cb`, `PageFaultCount`, then eight `SIZE_T` fields, of which
    `PeakWorkingSetSize` is the first. Reported in bytes already, so no scale is applied.
    Returning 0 on failure would be a false measurement, so this raises nothing and the
    caller sees the zero only if the API itself refused.
    """
    import ctypes
    from ctypes import wintypes

    class _Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = _Counters()
    counters.cb = ctypes.sizeof(_Counters)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    return int(counters.PeakWorkingSetSize) if ok else 0


def peak_rss_bytes() -> int:
    # 中文说明
    # 本进程的峰值常驻集大小，以字节为单位。
    #
    # ``ru_maxrss`` 记录进程整个生命周期内的最高值，只增不减，因此这里得到的
    # 是整个笔记本的峰值，而非刚刚结束的那次运行的峰值。并发策略正需要用这个数值
    # 判断该笔记本能否与其他笔记本共用机器。记录它的字段名称
    # 也明确表明这是进程级峰值。
    #
    # ``ru_maxrss`` 的单位因平台而异：Linux 以千字节报告，macOS 以字节报告，
    # 因此换算系数要根据平台确定，不能想当然。在 macOS 上将读数当作千字节，
    # 会使报告的峰值达到实际值的 1024 倍，而 `scripts/pre_run_gate.py` 会以 GB 为单位打印该数值，
    # 并将其作为检查结果传递下去。
    """Peak resident set size of this process, in bytes.

    ``ru_maxrss`` is a high-water mark over the life of the process and never falls, so this is
    the peak of the notebook rather than of the run that just finished. That is the number the
    concurrency policy needs - whether this notebook can share the machine - and it is recorded
    under a name that says so.

    ``ru_maxrss`` carries no portable unit: Linux reports kilobytes and macOS reports bytes, so
    the scale is read off the platform rather than assumed. Reading it as kilobytes on macOS
    reports a peak 1024 times too large, and `scripts/pre_run_gate.py` prints that figure in GB
    as a check it passes on.
    """
    if resource is None:  # pragma: no cover - Windows
        return _windows_peak_working_set()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    scale = 1 if sys.platform == "darwin" else 1024
    return int(usage.ru_maxrss) * scale


def cpu_seconds() -> float:
    # 中文说明
    # 本进程迄今消耗的 CPU 时间。运行前后两次读数之差就是本次运行消耗的 CPU 时间。
    """CPU time consumed by this process so far. Differences between two readings are the run."""
    if resource is None:  # pragma: no cover - Windows
        # 本进程的用户态 CPU 时间与系统态 CPU 时间之和，即 ru_utime + ru_stime。
        return float(time.process_time())
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def resource_measurement(
    *,
    elapsed_s: float,
    cpu_s: float | None = None,
    **extra: Any,
) -> dict[str, Any]:
    # 中文说明
    # 按注册表的记录格式返回一次已完成运行的资源开销。
    #
    # ``cores_used`` 等于 CPU 秒数除以实际经过的秒数。这个数值决定了多少个笔记本
    # 可以共用机器。仅凭实际经过的时间无法推算出它：如果没有记录这个值，
    # 用一个核心运行一小时与用二十个核心运行一小时，从耗时上看完全一样。
    """What a completed run cost, in the shape the registry records.

    ``cores_used`` is CPU seconds over wall seconds. It is the number that decides how many
    notebooks can share the machine, and it cannot be recovered from wall time alone: an hour
    spent on one core and an hour spent on twenty look identical until this is recorded.
    """
    measured: dict[str, Any] = {
        "elapsed_s": float(elapsed_s),
        "process_peak_rss_bytes": peak_rss_bytes(),
        "cpu_count": os.cpu_count(),
    }
    if cpu_s is not None:
        measured["cpu_s"] = float(cpu_s)
        measured["cores_used"] = (float(cpu_s) / elapsed_s) if elapsed_s > 0 else 0.0
    measured.update({key: value for key, value in extra.items() if value is not None})
    return measured


@contextmanager
def capture_resources(**declared: Any) -> Iterator[ResourceUsage]:
    # 中文说明
    # 测量代码块执行期间实际经过的时间、CPU 时间和峰值内存用量。
    #
    # ``cpu_s / elapsed_s`` 表示代码块实际使用的核心数，这个数值决定了
    # 两个笔记本能否同时运行。两种时间都需要测量：仅凭实际经过的时间，无法区分
    # 一次运行是受限于 CPU，还是把时间花在了等待上。
    """Measure wall time, CPU time and peak memory across a block.

    ``cpu_s / elapsed_s`` is how many cores the block actually used, which is what decides
    whether two notebooks can run at once. Both are needed: elapsed alone cannot tell a
    CPU-bound run from one that spent the time waiting.
    """
    measured = ResourceUsage(declared)
    started_wall = time.perf_counter()
    started_cpu = cpu_seconds()
    try:
        yield measured
    finally:
        measured.update(
            resource_measurement(
                elapsed_s=time.perf_counter() - started_wall,
                cpu_s=cpu_seconds() - started_cpu,
            )
        )
