# 中文说明
# 基于 Papermill 的笔记本执行辅助函数。
#
# 提供以下函数：
# - run_notebook()：通过 Papermill 注入参数并执行 .py 笔记本
# - get_overrides()：从 tests/overrides.yaml 加载各笔记本的覆盖配置
# - collect_chapter_notebooks()：查找章节目录中的笔记本
# - get_tier() / current_test_tier()：按测试层级选择运行时机（每次提交 / 每周 / 按需）
# - get_record_mode()：获取 VCR 录制文件模式（供步骤 5 使用）
# - unusable_parameters()：找出覆盖配置中已声明、但笔记本无法接收的参数名
#   （由 tests/test_pm_helpers.py 检查）
#
# 注意：笔记本直接位于章节目录中
# （例如 05_synthetic_data/01_timegan.py），不在 code/ 子目录中。
#
# overrides.yaml 配置格式（按笔记本配置，所有字段均可选）：
#     timeout: int（单位为秒，默认 300）
#     parameters: dict（papermill -p 的覆盖值）。Papermill 将这些值注入一个新单元，
#         紧跟在笔记本的 ``# %% tags=["parameters"]`` 单元之后。因此，每个参数名都必须在注入点之后被读取，
#         且在读取前不能被覆盖。判断依据并非笔记本在何处为该名称赋值：注入点之前的赋值会被覆盖。
#         从未被读取的名称只是一个未使用的变量，而先被覆盖的名称已经丢失了注入值。
#         两种情况下，本文件都写明了缩减规模，测试却仍按生产规模运行。
#         ``unusable_parameters`` 负责检测这些问题。tests/test_pm_helpers.py
#         一旦发现问题就会使构建失败，不设允许名单。
#     research_preview: bool — 默认为 true。此项仅选择执行层级。无论取值如何，测试框架都会注入隔离工作区，
#         而且特意不提供就地使用生产路径的选项。对于同时声明 EXECUTION_TIER 和 WORKSPACE 的笔记本，
#         框架会在全新的工作区中按预览层级运行，因为这对参数表示“该笔记本可以缩小规模独立运行”。
#         对于在指定层级写入结果的笔记本，这一判断完全适用：建模笔记本进行小规模拟合，
#         把结果登记到分配给它的工作区，因此不需要工作区预先存有其他内容。
#         对于在该层级只读取结果的笔记本，这一判断就不成立：只有生成数据的笔记本也在同一工作区运行过，
#         它才能独立运行。逐个测试笔记本的套件会单独运行每个笔记本，
#         因此它会筛选根本无人写入的预览记录，在第一个单元就停止。
#         对只读笔记本，将此项设为 false，它就会在隔离工作区中按自己声明的层级运行，
#         读取测试夹具预置的正式记录。这正是 `open_study` 的文档字符串中列出的第三种组合：
#         “以完整规模执行相同的计算，将结果写入隔离的注册表……同时无法损坏”已发布的注册表。
#         这样就能实际覆盖该笔记本的测试，而不必跳过它。
#         切勿改为预置预览层级的记录：那样会在从未执行过拟合的层级上凭空造出预测结果。
#     skip: bool — 在 uv 原生运行中无条件跳过（Docker 测试忽略此项）
#     skip_reason: str
#     requires_import: str | list[str]
#     requires_env: str | list[str] — 笔记本运行所必需的环境变量（API 密钥、SEC 身份信息）。
#         只要有一个未设置或为空白就跳过，全部就绪时则执行。对于缺少所需能力的情况，
#         优先使用此项而非 `skip: true`。`skip` 会无条件跳过笔记本，
#         即使工作流提供了凭据，以这种方式标记的笔记本也不会执行。
#     gpu: bool
#     long_running: bool
#     docker_env: str — 仅作说明（例如 "benchmark"）
#     kernel_python: str — 执行笔记本所用的解释器，适用于依赖项位于另一虚拟环境、
#         与运行 pytest 的环境不同的笔记本（py312 镜像将 tfcausalimpact 安装在 /opt/bsts 中，
#         使用 NumPy 1.x）。
#     kernel_launcher: str — 该解释器的启动脚本，路径相对于仓库根目录。
#     tier: "per_commit" | "weekly" | "on_demand" — 默认为 "per_commit"
#         每次提交层级在每次 PR 或推送时运行 Tests 工作流。
#         每周层级运行 weekly-external 定时工作流（步骤 2）。
#         On_demand 仅在手动触发时运行（仅支持 GPU 的笔记本）。
#     reruns: int — 测试偶发失败时的重试次数（在步骤 2 引入 pytest-rerunfailures 后生效）。
#         默认为 0。
#     record_mode: "replay" | "rewrite" — VCR 录制文件模式（供步骤 5 使用）。
#         默认为 "replay"。
"""Papermill-based notebook execution helpers.

Provides:
- run_notebook(): Execute a .py notebook via Papermill with parameter injection
- get_overrides(): Load per-notebook overrides from tests/overrides.yaml
- collect_chapter_notebooks(): Discover notebooks in chapter directories
- get_tier() / current_test_tier(): Test-tier routing (per-commit / weekly / on-demand)
- get_record_mode(): VCR cassette mode (consumed by Step 5)
- unusable_parameters(): parameter names an override declares that the notebook
  cannot receive (checked by tests/test_pm_helpers.py)

NOTE: Notebooks live directly in chapter directories
(e.g., 05_synthetic_data/01_timegan.py), NOT in code/ subdirs.

overrides.yaml schema (per-notebook, all optional):
    timeout: int (seconds, default 300)
    parameters: dict (papermill -p overrides). Papermill injects these values in a
        cell right after the notebook's ``# %% tags=["parameters"]`` cell, so
        every name must be one the notebook reads below that point without first
        overwriting it. Where the notebook assigns the name is not the test: an
        assignment above the injection point is overridden. A name nothing reads
        is an unused variable, and one that is overwritten first is gone; either
        way the test runs at production scale while this file states a reduction.
        ``unusable_parameters`` is the detector and tests/test_pm_helpers.py
        fails the build on what it finds, with no allowlist.
    research_preview: bool — default true. Chooses the TIER only; the isolated
        workspace is injected either way, and there is deliberately no way to ask the
        harness for the in-place production path. The harness runs a notebook that
        declares both EXECUTION_TIER and WORKSPACE at the preview tier in a fresh
        workspace,
        because that pair means "this notebook can run self-contained at reduced
        scale". That is exact for a notebook that WRITES at the tier it is given: a
        model notebook fits something small and registers it into the workspace it
        was handed, so it needs nothing else to be there. It is wrong for a notebook
        that only READS at that tier - it is self-contained only if its producer ran
        into the same workspace, and the per-notebook suite runs each notebook alone,
        so it filters for preview rows nobody wrote and stops at its first cell. Set
        this false for a reader, and it runs at its declared tier, in an isolated
        workspace, against the canonical rows the fixture seeds - the third combination
        `open_study`'s docstring names, "the same computation at full scale writing to an
        isolated registry ... without being able to damage" the published one. Real
        coverage rather than a skip. Do NOT instead seed preview-tier rows: that
        fabricates predictions at a tier nothing fitted.
    skip: bool — hard skip in uv-native run (Docker tests ignore)
    skip_reason: str
    requires_import: str | list[str]
    requires_env: str | list[str] — environment variables the notebook cannot run
        without (API keys, SEC identity). Skipped when any is unset or blank,
        executed when they are all present. Prefer this over `skip: true` for a
        missing capability: `skip` is unconditional, so a notebook marked that
        way stays unexecuted even in the workflow that supplies the credential.
    gpu: bool
    long_running: bool
    docker_env: str — informational (e.g., "benchmark")
    kernel_python: str — interpreter to execute with, for a notebook whose
        dependencies live in a venv other than the one running pytest (the
        py312 image keeps tfcausalimpact in /opt/bsts on NumPy 1.x).
    kernel_launcher: str — repo-relative launcher script for that interpreter.
    tier: "per_commit" | "weekly" | "on_demand" — default "per_commit"
        Per-commit runs the Tests workflow on every PR/push.
        Weekly runs the weekly-external scheduled workflow (Step 2).
        On_demand runs only on manual dispatch (GPU-only NBs).
    reruns: int — flaky-retry count (consumed once pytest-rerunfailures lands,
        Step 2). Default 0.
    record_mode: "replay" | "rewrite" — VCR cassette mode (consumed by Step 5).
        Default "replay".
"""

import ast
import functools
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NamedTuple

import yaml

REPO_ROOT = Path(__file__).parent.parent
OVERRIDES_PATH = REPO_ROOT / "tests" / "overrides.yaml"

# 这里列出该文件的配置条目允许使用的全部键，每个键旁都标明了读取它的代码。该文件是普通 YAML，
# 因此即使某个键无人读取，也会被悄然接受。`env:` 就是如此：`test_chapter_notebook` 调用
# `run_notebook` 时没有传入 `extra_env`，因此该键没有任何作用。
# 缩减规模的设置未能传到使用处时，表面上看到的只是笔记本运行开销很大，很难看出是设置失效。
# 例如，`12_gradient_boosting/08_shap_analysis` 声明了 `MAX_SYMBOLS: 10`，
# 每个单元的超时时间为 300 s，实际却用整个标的池训练，
# 这部分开销看起来就像笔记本本身运行缓慢。
#
# 在这里添加一个键，就要说明哪段代码读取它。只要文件中有未列出的键，`tests/test_overrides_schema.py`
# 就会失败。它还会单独检查每个条目的参数名是否传到了 papermill，未传到也会失败。
# 因此，即使此列表尚未更新，也能发现这类新键。
KNOWN_OVERRIDE_KEYS = frozenset(
    {
        "docker_env",  # pm_helpers.check_kernel_routing
        "gpu",  # pm_helpers.gpu_skip_reason
        "invocations",  # pm_helpers.invocations_for
        "kernel_launcher",  # pm_helpers.check_kernel_routing
        "kernel_python",  # pm_helpers.check_kernel_routing
        "long_running",  # tests/conftest.py，应用测试标记
        "parameters",  # pm_helpers.sole_invocation -> papermill
        "record_mode",  # pm_helpers.get_record_mode
        "requires_env",  # pm_helpers.missing_required_env
        "requires_import",  # tests/test_chapter_notebooks.py
        "requires_stage",  # tests/test_case_studies.py
        "research_preview",  # pm_helpers.injected_parameters
        "reruns",  # pm_helpers.get_reruns
        "skip",  # tests/test_chapter_notebooks.py
        "skip_blocker",  # tests/skip_blockers.py
        "skip_reason",  # tests/test_chapter_notebooks.py
        "tier",  # pm_helpers.get_tier
        "timeout",  # tests/test_chapter_notebooks.py 读取超时设置 -> 传给 run_notebook
        # 此笔记本按正式层级启动前所需的空闲显存，以整数 GB 表示。
        # 该值由仓库外的启动器（agents/scripts/nb-run.sh 中的
        # `needs_vram`）读取，所以这里的测试都不使用它。
        # 这个测量值属于笔记本本身，因此该键随笔记本一同声明。此前，
        # 只有运行器负责判断显存是否足够启动任务，只能根据模型名称猜测。
        # CI 没有显卡，因此其中没有代码读取此键。
        "vram_gb",  # agents/scripts/nb-run.sh 中的 needs_vram 读取所需显存大小
    }
)

STAGE_RE = re.compile(r"^(\d{2})([a-z]?)_")


def stage_sort_key(path: Path) -> tuple[str, int, str]:
    # 中文说明
    # 在同一阶段编号下，将带字母后缀、负责生成数据的笔记本排在不带后缀的汇总笔记本之前。
    """Order lettered producer notebooks before the bare aggregate for a stage number."""
    match = STAGE_RE.match(path.name)
    if match is None:
        return (path.name, 1, path.name)
    number, letter = match.group(1), match.group(2)
    return (number, 1 if not letter else 0, path.name)


# papermill 内核的线程池大小上限。
#
# scikit-learn、NumPy 使用的 BLAS、numexpr 及其依赖项默认都按每个核心一个线程配置。
# 因此在这台机器上，一个笔记本内核会为每个线程池开启 ~24 个线程。多个测试套件同时运行时，
# 各线程池合计请求的并发线程数比机器能同时运行的数量高约一个数量级。
# OpenMP 线程池在等待时会自旋而非阻塞，这部分开销就计入恰好正在执行的单元的实际耗时，
# 表面上看是该单元执行超时。在
# 11_ml_pipeline/02_regularization_paths 上实测，LASSO 的 alpha 网格在一个折上需要拟合十次，
# 未限制线程数时耗时 761 s，限制后耗时 0.90 s。
# 两次的迭代次数相同，优化器完成的工作也完全相同。
# 从头到尾运行该笔记本，原先有单元在 300 s 时超时，限制线程数后整个笔记本在 41 s 内通过。
#
# CI 运行器的核心很少，这些上限不会造成性能损失。确实需要更多线程的笔记本可以直接向库指定线程数，
# LightGBM 的 num_threads 和 torch.set_num_threads 都优先于这些环境设置。
# 调用方也可以通过 extra_env 调高上限，其设置在本表之后应用。
KERNEL_THREAD_CAP = os.environ.get("ML4T_TEST_THREADS", "1")
KERNEL_THREAD_CAPS = {
    "OMP_NUM_THREADS": KERNEL_THREAD_CAP,
    "OPENBLAS_NUM_THREADS": KERNEL_THREAD_CAP,
    "MKL_NUM_THREADS": KERNEL_THREAD_CAP,
    "NUMEXPR_NUM_THREADS": KERNEL_THREAD_CAP,
}

# 缓存已加载的覆盖配置
_overrides_cache: dict | None = None

# ---------------------------------------------------------------------------
# 测试层级决定笔记本何时在 CI 中运行。
# 每次提交（默认）：每次 PR / 推送都会触发 Tests 工作流。
# 每周：仅在定时运行的 weekly-external 工作流中执行（周一 06:00 UTC）。
# 按需：仅在手动触发 workflow_dispatch 时执行（例如仅支持 GPU 的第 3 层级）。
# ---------------------------------------------------------------------------
TIER_PER_COMMIT = "per_commit"
TIER_WEEKLY = "weekly"
TIER_ON_DEMAND = "on_demand"
VALID_TIERS = frozenset({TIER_PER_COMMIT, TIER_WEEKLY, TIER_ON_DEMAND})

# VCR 录制文件模式（步骤 5：pytest-recording）。
RECORD_REPLAY = "replay"
RECORD_REWRITE = "rewrite"
VALID_RECORD_MODES = frozenset({RECORD_REPLAY, RECORD_REWRITE})


def get_tier(overrides: dict) -> str:
    # 中文说明
    # 返回覆盖配置声明的测试层级（默认为 per_commit）。
    """Return the test tier declared by overrides (default: per_commit)."""
    tier = overrides.get("tier") or TIER_PER_COMMIT
    if tier not in VALID_TIERS:
        raise ValueError(
            f"Invalid tier {tier!r} in overrides — must be one of {sorted(VALID_TIERS)}"
        )
    return tier


def current_test_tier() -> str:
    # 中文说明
    # 返回本次 pytest 运行的目标层级。
    #
    # 从环境变量 ML4T_TEST_TIER 读取，默认为 per_commit，
    # 因此未设置该变量的现有工作流会保持原有行为（只执行未设置 tier 键的笔记本，
    # 即 tier=per_commit）。
    """Return the tier the current pytest run is targeting.

    Read from ML4T_TEST_TIER env var; defaults to per_commit so existing
    workflows that don't set it keep their current behavior (only NBs
    without a tier key — i.e., tier=per_commit — execute).
    """
    tier = os.environ.get("ML4T_TEST_TIER") or TIER_PER_COMMIT
    if tier not in VALID_TIERS:
        raise ValueError(f"Invalid ML4T_TEST_TIER={tier!r} — must be one of {sorted(VALID_TIERS)}")
    return tier


def missing_required_env(overrides: dict) -> list[str]:
    # 中文说明
    # 返回 ``requires_env`` 中未设置或值为空白的变量。
    #
    # 空列表表示笔记本所需的凭据已全部就绪，必须执行。
    # 这样，依赖凭据的笔记本在两种情况下都能得到正确处理：
    # 每次提交时，缺少密钥不会导致测试失败；每周运行时，
    # 已有密钥的笔记本也不会继续被悄然跳过。
    """Return the ``requires_env`` variables that are unset or blank.

    An empty list means the notebook's credentials are all present and it must
    execute. This is what keeps a credential-gated notebook honest in both
    directions: it does not fail the per-commit run that has no secret, and it
    does not silently stay skipped in the weekly run that does.
    """
    declared = overrides.get("requires_env")
    if not declared:
        return []
    names = [declared] if isinstance(declared, str) else list(declared)
    return [name for name in names if not (os.environ.get(name) or "").strip()]


GPU_CAPABILITIES = ("torch", "lightgbm_cuda")


# 这是 LightGBM 构建本身不支持 CUDA 时抛出的消息，用于区别于构建支持 CUDA 却暂时无法使用显卡的情况。
# 只有前一种情况取决于已安装的版本，也只有它能作为跳过测试的理由。
# 如果 3090 正忙，应当等待或明确报错，绝不能把笔记本报告为缺少机器上已有的硬件。
_NO_CUDA_BUILD = "was not enabled in this build"


@functools.lru_cache(maxsize=1)
def _cuda_lightgbm_probe() -> str | None:
    # 中文说明
    # 如果 LightGBM 在此环境中能用 CUDA 完成拟合，则返回 None，否则返回失败原因。
    #
    # 通过实际拟合一棵决策树桩来检查，而不读取版本号或构建标志，因为
    # LightGBM 没有公开构建配置属性，只有在运行 `fit()` 时才会抛出 `LightGBMError`。
    # 在二十行数据上检查约需 9ms，结果会缓存，因此无论多少个笔记本声明需要此能力，
    # 每个会话都只需付出一次开销。
    #
    # C 库将 `[LightGBM] [Fatal]` 这一行直接写入文件描述符 2，Python 层的重定向无法截获，
    # 所以探测期间会将描述符本身重定向到空设备。
    # 这里直接使用描述符编号 2，不通过 `sys.stderr.fileno()` 获取：
    # pytest 使用 `--capture=sys` 时，访问该属性会抛出 `UnsupportedOperation`；
    # 使用默认的文件描述符捕获方式时，该属性指向捕获文件，而非 C 库实际写入的流。
    # 这里的失败本身就是探测结果，无需另报错误。
    """None if a CUDA LightGBM fit works here, else why it did not.

    Asked by fitting one stump rather than by reading a version or a build flag, because
    LightGBM exposes no build-configuration attribute and the failure it produces is a
    runtime `LightGBMError` out of `fit()`. Costs about 9ms on twenty rows, and is cached
    so a session pays it once however many notebooks declare the capability.

    The C library writes its `[LightGBM] [Fatal]` line straight to file descriptor 2, which
    no Python-level redirect reaches, so the descriptor itself is pointed at the null device
    for the duration of the probe. Descriptor 2 by number, not `sys.stderr.fileno()`: under
    pytest's `--capture=sys` that attribute raises `UnsupportedOperation`, and under the
    default fd capture it names the capture file rather than the stream the C library writes
    to. A failure here is the answer, not an error to report.
    """
    try:
        import lightgbm as lgb
        import numpy as np
    except ImportError:
        return "lightgbm is not installed"
    try:
        saved = os.dup(2)
    except OSError:  # 没有可借用的描述符 2，无需仅为抑制多余输出而让探测失败
        saved = None
    try:
        with open(os.devnull, "w") as devnull:
            if saved is not None:
                os.dup2(devnull.fileno(), 2)
            try:
                lgb.train(
                    {
                        "objective": "binary",
                        "device_type": "cuda",
                        "verbose": -1,
                        "num_leaves": 2,
                        "min_data_in_leaf": 1,
                    },
                    lgb.Dataset(np.zeros((20, 2)), label=np.arange(20) % 2),
                    num_boost_round=1,
                )
            except Exception as exc:  # noqa: BLE001 - the message is the answer
                if _NO_CUDA_BUILD in str(exc):
                    return "the installed LightGBM has no CUDA build"
                return f"the CUDA LightGBM probe failed for another reason: {exc}"
    finally:
        if saved is not None:
            os.dup2(saved, 2)
            os.close(saved)
    return None


def gpu_skip_reason(overrides: dict) -> str | None:
    # 中文说明
    # 返回此笔记本无法在本机运行的原因；如果可以运行，则返回 None。
    #
    # `gpu:` 指明笔记本具体需要哪种能力，而不只是表明它需要一块显卡。
    # 目前使用的两种能力不同，检查方式也不同：
    #
    # - ``torch`` - torch 能检测到 CUDA 设备，这是使用 `.to("cuda")` 的模型所需的条件。
    # - ``lightgbm_cuda`` - 使用 ``-DUSE_CUDA=1`` 构建的 LightGBM，这是
    #   ``device_type="cuda"`` 所需的条件。本仓库锁文件解析得到的 PyPI wheel 包未启用该选项，
    #   因此，即使机器配有 NVIDIA 显卡且使用本仓库自己的环境，torch 会报告 CUDA 可用，
    #   LightGBM 的 `fit()` 仍会抛出“CUDA Tree Learner was not enabled in this build”。
    #   以前通过检查 torch 来判断能否运行 LightGBM 笔记本，导致第 19 章的那四个笔记本
    #   本应跳过，却实际执行并失败。
    #
    # ``gpu: true`` 一直都按 ``torch`` 解释。同时需要两种能力的笔记本用列表声明，
    # 例如 ``19_risk_management/07_drift_detection`` 使用 ``device_type="cuda"`` 拟合 LightGBM，
    # 还会单独读取 ``torch.cuda.get_device_name``。只有声明的每种能力都具备时，
    # 笔记本才会运行。
    """Why this notebook cannot run on this machine, or None if it can.

    `gpu:` names the capability the notebook needs, not the fact that it wants a card.
    The two in use are different things and are checked differently:

    - ``torch`` - a CUDA device torch can see, which is what a `.to("cuda")` model needs.
    - ``lightgbm_cuda`` - a LightGBM built with ``-DUSE_CUDA=1``, which is what
      ``device_type="cuda"`` needs. The PyPI wheel this repo's lockfile resolves is not
      one, so on a machine with an NVIDIA card and this repo's own environment, torch
      reports CUDA and LightGBM still raises "CUDA Tree Learner was not enabled in this
      build" from `fit()`. Checking torch for a LightGBM notebook let those four Ch19
      notebooks run and fail rather than skip.

    ``gpu: true`` is read as ``torch``, which is what it has always meant. A notebook needing
    both writes a list - ``19_risk_management/07_drift_detection`` fits a LightGBM at
    ``device_type="cuda"`` and separately reads ``torch.cuda.get_device_name`` - and it runs
    only where every capability it names is present.
    """
    declared = overrides.get("gpu")
    if not declared:
        return None
    if declared is True:
        names = ["torch"]
    elif isinstance(declared, str):
        names = [declared]
    else:
        names = [str(name) for name in declared]
    unknown = [name for name in names if name not in GPU_CAPABILITIES]
    if unknown:
        raise ValueError(
            f"Invalid gpu={declared!r} - {', '.join(unknown)} is not one of "
            f"{', '.join(GPU_CAPABILITIES)} (or true, which means torch)"
        )
    for name in names:
        if name == "torch":
            try:
                import torch
            except ImportError:
                return "declares gpu: torch, and torch is not installed"
            if not torch.cuda.is_available():
                return "declares gpu: torch, and torch reports no CUDA device"
        else:
            failure = _cuda_lightgbm_probe()
            if failure is not None:
                return f"declares gpu: lightgbm_cuda, and {failure}"
    return None


def get_reruns(overrides: dict) -> int:
    # 中文说明
    # 返回各笔记本遇到偶发失败时的重试次数（默认为 0）。
    #
    # 步骤 2 会使用该值（引入 pytest-rerunfailures 依赖，并由测试收集钩子在 N > 0 时添加
    # @pytest.mark.flaky(reruns=N)）。在此功能就绪之前，
    # 只解析该值，不执行重试。
    """Return per-notebook flaky retry count (default 0).

    Consumed by Step 2 (pytest-rerunfailures dep + collection hook adds
    @pytest.mark.flaky(reruns=N) when N > 0). Until that lands the value
    is parsed but no retries happen.
    """
    val = overrides.get("reruns", 0)
    if not isinstance(val, int) or val < 0:
        raise ValueError(f"Invalid reruns={val!r} — must be non-negative int")
    return val


def get_record_mode(overrides: dict) -> str:
    # 中文说明
    # 返回笔记本的 VCR 录制文件模式（默认为 replay）。
    """Return VCR cassette mode for the notebook (default: replay)."""
    mode = overrides.get("record_mode") or RECORD_REPLAY
    if mode not in VALID_RECORD_MODES:
        raise ValueError(
            f"Invalid record_mode {mode!r} — must be one of {sorted(VALID_RECORD_MODES)}"
        )
    return mode


# ---------------------------------------------------------------------------
# Papermill 参数验证。
#
# Papermill 将 `parameters` 配置块注入一个新单元，紧跟在笔记本自身带 `parameters` 标记的单元之后。
# 因此，只有后续代码读取了对应的名称，而且在读取之前没有代码覆盖该值，
# 使用该参数的代码才能得到注入值。
# 运行时不会强制检查这两个条件：papermill 接受任何名称，
# 只要覆盖设置不满足其中一个条件，即使 overrides.yaml 记录了缩减配置，
# 笔记本仍会按生产环境的默认值运行。
# `unusable_parameters` 负责检测此类问题，test_pm_helpers.py 对整个文件运行该检测，
# 不设允许名单。
# ---------------------------------------------------------------------------

PARAMETERS_CELL_MARKER = 'tags=["parameters"]'
INJECTED_CELL_MARKER = 'tags=["injected-parameters"]'


def _percent_cell_bounds(source: str) -> list[tuple[str, int, int]]:
    # 中文说明
    # 将 jupytext 的 percent 格式源码拆分为以 (header, first_line, last_line) 表示的单元。
    #
    # 行号从 1 开始，包含首尾两行，与 `ast` 的行号一致。
    """Split jupytext percent source into (header, first_line, last_line) cells.

    Lines are 1-based and inclusive, matching `ast` line numbers.
    """
    lines = source.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("# %%")]
    bounds = []
    for pos, start in enumerate(starts):
        end = starts[pos + 1] - 1 if pos + 1 < len(starts) else len(lines) - 1
        bounds.append((lines[start], start + 1, end + 1))
    return bounds


def _module_level_events(node: ast.AST, events: list[tuple[str, str, int]]) -> None:
    # 中文说明
    # 按源码顺序为模块级代码追加 ("read"|"bind", name, line) 事件。
    #
    # 遍历 `if`、`for`、`try` 和 `with` 的语句体：其中的重新绑定一旦执行，
    # 仍会覆盖注入值。要区分注入值是先被使用还是直接被覆盖，
    # 要看重新绑定之前是否有读取操作。
    #
    # 不进入函数体、lambda 体和类体。它们的代码在调用时才运行，此时模块的其余部分已执行完毕，
    # 所以其中提及某个名称，不能算作在模块级重新绑定之前读取过该名称的旧值。
    # 对于定义中*确实*在定义处求值的部分，
    # 包括装饰器、默认参数和基类，则会收集相应事件。
    """Append ("read"|"bind", name, line) in source order for module-level code.

    `if`, `for`, `try` and `with` bodies are entered: a rebinding under one of
    them still overwrites the injected value when it runs, and the read that
    precedes it is what tells the two apart.

    Function, lambda and class bodies are not entered. Their code runs when
    called, which is after the rest of the module, so a name they mention is not
    a read that protects an earlier value from a later module-level rebinding.
    The parts of a definition that *do* evaluate where they are written -
    decorators, default arguments, base classes - are collected.
    """
    if isinstance(node, ast.Lambda):
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default is not None:
                _module_level_events(default, events)
        return
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        evaluated: list[ast.AST] = list(node.decorator_list)
        evaluated += [d for d in node.args.defaults if d is not None]
        evaluated += [d for d in node.args.kw_defaults if d is not None]
        for sub in evaluated:
            _module_level_events(sub, evaluated_events := [])
            events.extend(evaluated_events)
        events.append(("bind", node.name, node.lineno))
        return
    if isinstance(node, ast.ClassDef):
        # 类体在定义处执行，不必等到调用，因此它从外部读取名称算作模块级读取。
        # 类体中赋值产生的是类属性，这些绑定不会影响模块本身，
        # 但会在类体的剩余部分遮蔽模块中的同名名称。
        # 绑定之后再读取该名称，解析得到的就是类属性，
        # 而非注入的参数。
        for sub in [*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)]:
            _module_level_events(sub, events)
        body: list[tuple[str, str, int]] = []
        for statement in node.body:
            _module_level_events(statement, body)
        shadowed: set[str] = set()
        for kind, bound, line in body:
            if kind == "read" and bound not in shadowed:
                events.append((kind, bound, line))
            elif kind == "bind":
                shadowed.add(bound)
        events.append(("bind", node.name, node.lineno))
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        # 推导式有自己的作用域：它的循环目标不会在模块中绑定任何名称，
        # 在推导式内部，这些目标会遮蔽模块中的同名名称，不会读取它们。
        targets: set[str] = set()
        for gen in node.generators:
            for sub in ast.walk(gen.target):
                if isinstance(sub, ast.Name):
                    targets.add(sub.id)
        for gen in node.generators:
            _module_level_events(gen.iter, events)
        inner: list[tuple[str, str, int]] = []
        for gen in node.generators:
            for condition in gen.ifs:
                _module_level_events(condition, inner)
        for part in ("elt", "key", "value"):
            if (sub := getattr(node, part, None)) is not None:
                _module_level_events(sub, inner)
        events.extend(event for event in inner if event[1] not in targets)
        return
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        # 单元之后的 `from x import MAX_SYMBOLS` 会覆盖注入值，
        # 效果与赋值完全相同。
        for alias in node.names:
            events.append(("bind", (alias.asname or alias.name).split(".")[0], node.lineno))
        return
    if isinstance(node, ast.Name):
        kind = "read" if isinstance(node.ctx, ast.Load) else "bind"
        events.append((kind, node.id, node.lineno))
        return
    if isinstance(node, ast.Call):
        # 被调用对象和实参都在调用之前求值，因此调用事件排在它们的事件之后。
        # 函数体在调用时执行，延迟读取也只有此时才可能发生。
        # 将调用与读取、绑定排入同一序列，才能比较这三类事件的先后顺序。
        for sub in ast.iter_child_nodes(node):
            _module_level_events(sub, events)
        if isinstance(node.func, ast.Name):
            events.append(("call", node.func.id, node.lineno))
        return
    if isinstance(node, ast.AugAssign):
        # `X += 1` 先读取 X，再写入 X。
        _module_level_events(node.value, events)
        if isinstance(node.target, ast.Name):
            events.append(("read", node.target.id, node.target.lineno))
        _module_level_events(node.target, events)
        return
    if isinstance(node, ast.AnnAssign) and node.value is None:
        # `X: int` 只添加类型注解，不进行赋值，因此不会绑定名称，注入值也会保留。
        # 只有注解本身会被求值。
        _module_level_events(node.annotation, events)
        return
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
        # 先对右侧表达式求值，再绑定目标。这个顺序很重要：
        # `X = X + 1` 会读取 X，`X = 1` 会丢弃其原值。`Assign` 和 `NamedExpr`
        # 的子节点都将目标排在前面，因此这两种节点都不能交给下方的通用遍历逻辑处理。
        _module_level_events(node.value, events)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            _module_level_events(target, events)
        return
    for child in ast.iter_child_nodes(node):
        _module_level_events(child, events)


# : 这些语句字段的内容在某次运行中可能被跳过。位于其中的绑定
# : 只能到达同一分支中的代码；位于所有这些字段之外的绑定
# : 则会在每条路径上执行。
_CONDITIONAL_BODIES = {
    ast.If: ("body", "orelse"),
    ast.For: ("body", "orelse"),
    ast.AsyncFor: ("body", "orelse"),
    ast.While: ("body", "orelse"),
    # `body` 也是如此：其中的语句可能根本不会执行。如果之前的代码抛出异常，
    # 该语句中的绑定就不会对随后运行的异常处理程序生效。
    ast.Try: ("body", "handlers", "orelse"),
    ast.ExceptHandler: ("body",),
}


def _branch_paths(tree: ast.Module) -> dict[int, tuple]:
    # 中文说明
    # 行号 -> 包含该行的条件分支链。
    #
    # 空路径表示，无论沿哪条路径执行模块，都会运行这一行。如果一条路径是另一条的前缀，
    # 说明前一分支包含后一分支。据此可以判断绑定能否到达读取处：
    # 绑定必须位于读取所在的分支或其外层分支。
    """line -> the chain of conditional branches enclosing it.

    An empty path means the line runs on every path through the module. One path
    being a prefix of another means the first branch encloses the second, which
    is what says a binding can reach a read: same branch or an outer one.
    """
    paths: dict[int, tuple] = {}

    def walk(node: ast.AST, path: tuple) -> None:
        for field, value in ast.iter_fields(node):
            branching = field in _CONDITIONAL_BODIES.get(type(node), ())
            for item in value if isinstance(value, list) else [value]:
                if not isinstance(item, ast.AST):
                    continue
                inner = path + ((id(node), field),) if branching else path
                line = getattr(item, "lineno", None)
                if line is not None and len(inner) >= len(paths.get(line, ())):
                    paths[line] = inner
                walk(item, inner)

    walk(tree, ())
    return paths


def _top_level_bindings(tree: ast.Module) -> list[tuple[str, int]]:
    # 中文说明
    # 以 (name, line) 表示模块中无条件语句建立的绑定。
    #
    # 排除嵌套语句后，得到的就是沿笔记本的每条路径都会执行的绑定集合。
    # `if`/`for`/`try` 中的绑定可能执行，也可能不执行。
    # 判断究竟是哪种情况需要做分支分析，超出了配置检查器的职责，
    # 因此这里不处理这些绑定。
    """(name, line) for bindings made by an unconditional statement of the module.

    Nested statements are excluded, so this is the set of bindings that run on
    every path through the notebook. A binding under `if`/`for`/`try` may or may
    not run, and deciding which needs the branch analysis a config linter has no
    business carrying, so those are left alone.
    """
    bound = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.append((node.name, node.lineno))
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.append(((alias.asname or alias.name).split(".")[0], node.lineno))
            continue
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        for target in targets:
            for sub in ast.walk(target):
                if isinstance(sub, ast.Name):
                    bound.append((sub.id, sub.lineno))
    return bound


_NESTED_SCOPE = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.Lambda,
    ast.ClassDef,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _own_scope_nodes(body: list[ast.AST]) -> list[ast.AST]:
    # 中文说明
    # 收集属于同一作用域的节点，遇到任何嵌套作用域就停止向内遍历。
    #
    # 嵌套作用域中的语句使用另一组局部名称。如果继续向内遍历，
    # 内层函数的写入就可能掩盖外层函数对同名变量的读取。
    # 调用方的 `ast.walk` 会分别访问每个作用域。
    """Nodes belonging to one scope, stopping at every nested scope.

    A nested scope's own statements are somebody else's locals, so descending
    into one would let a store in an inner function hide a read in its parent.
    Each is visited on its own turn by the caller's `ast.walk`.
    """
    found: list[ast.AST] = []
    stack = list(body)
    while stack:
        node = stack.pop()
        found.append(node)
        if not isinstance(node, _NESTED_SCOPE):
            stack.extend(ast.iter_child_nodes(node))
    return found


def _comprehension_free_reads(node: ast.AST) -> set[str]:
    # 中文说明
    # 推导式从外围作用域读取的名称。
    #
    # 推导式的循环目标是它自己的局部变量，因此要将这些名称剔除；
    # 它求值时用到的其他名称都向外层作用域解析。
    """Names a comprehension reads from the scope around it.

    Its own loop targets are its locals, so they are subtracted; everything else
    it evaluates resolves outward.
    """
    targets = {
        sub.id
        for gen in node.generators
        for sub in ast.walk(gen.target)
        if isinstance(sub, ast.Name)
    }
    parts: list[ast.AST] = [gen.iter for gen in node.generators]
    parts += [condition for gen in node.generators for condition in gen.ifs]
    for attr in ("elt", "key", "value"):
        if (sub := getattr(node, attr, None)) is not None:
            parts.append(sub)
    reads = set()
    for part in parts:
        for sub in ast.walk(part):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                reads.add(sub.id)
    return reads - targets


def _class_body_free_reads(node: ast.ClassDef) -> set[str]:
    # 中文说明
    # 类体从外围作用域读取的名称。
    #
    # 类体中的赋值会创建类属性，在类体余下部分遮蔽外层的同名名称，
    # 因此要将这些名称剔除。这里不遍历方法：方法本身是函数，
    # `_deferred_global_reads` 会自行访问树中的每个函数。
    """Names a class body reads from the scope around it.

    Its own assignments become class attributes and shadow an outer name for the
    rest of the body, so they are subtracted. Methods are not walked here - they
    are functions, and `_deferred_global_reads` reaches every function in the
    tree on its own.
    """
    seen: set[str] = set()
    bound: set[str] = set()
    for sub in _own_scope_nodes(node.body):
        if isinstance(sub, ast.Name):
            (seen if isinstance(sub.ctx, ast.Load) else bound).add(sub.id)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            bound |= {(a.asname or a.name).split(".")[0] for a in sub.names}
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(sub.name)
        elif isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            seen |= _comprehension_free_reads(sub)
    for outer in [*node.bases, *node.decorator_list]:
        seen |= {
            sub.id
            for sub in ast.walk(outer)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
        }
    return seen - bound


def _scope_reads_and_calls(node: ast.AST) -> tuple[set[str], set[str]]:
    # 中文说明
    # （此函数读取的自由名称，它调用的对象的名称）。
    #
    # 调用方无需处理模块级类体：Python 在定义处执行类体，
    # 其中对外部名称的读取属于模块级读取，`_module_level_events` 会据此记录。
    # 位于函数*内部*的类体则不同：它在调用函数时执行，
    # 因此要在这里收集它的读取操作。
    #
    # 按照 Python 自身的作用域规则，只要函数体还绑定了某个名称，该名称在整个函数体中就是局部名称，
    # 所以在函数体中读取它不能说明模块级的同名变量被读取过。
    # 这些名称会被排除；如果有 `global` 声明，则将相应名称重新计入。
    """(free names this function reads, names of things it calls).

    A class body at module level is not the caller's concern: Python runs one
    where it is written, so what it reads is a module-level read and
    `_module_level_events` records it as one. A class body *inside* a function is
    the other case - it runs when the function is called - so its reads are
    collected here.

    A name the body also binds is local to it throughout, by Python's own scoping
    rule, so reading it there says nothing about the module-level variable. Those
    are excluded; a `global` declaration puts one back.
    """
    args = node.args
    local = {
        a.arg
        for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]
        + [x for x in (args.vararg, args.kwarg) if x is not None]
    }
    declared_global: set[str] = set()
    seen: set[str] = set()
    called: set[str] = set()
    for sub in _own_scope_nodes(node.body if isinstance(node.body, list) else [node.body]):
        if isinstance(sub, ast.Global):
            declared_global |= set(sub.names)
        elif isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                called.add(sub.func.id)
        elif isinstance(sub, ast.Name):
            (seen if isinstance(sub.ctx, ast.Load) else local).add(sub.id)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            local |= {(a.asname or a.name).split(".")[0] for a in sub.names}
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local.add(sub.name)
            if isinstance(sub, ast.ClassDef):
                # 类体在调用此函数时运行，所以它从外部读取名称的操作也会延迟。
                # `_own_scope_nodes` 在类定义处停止向内遍历，
                # 因此在这里直接收集这些名称。
                seen |= _class_body_free_reads(sub)
        elif isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # 推导式有自己的作用域，但它的自由变量会经由当前作用域向外解析。
            # `_own_scope_nodes` 在此处停止向内遍历，因此直接收集这些变量。
            seen |= _comprehension_free_reads(sub)
    return (seen - local) | (seen & declared_global), called


def _deferred_readers(tree: ast.Module) -> tuple[dict[str, set[str]], set[str]]:
    # 中文说明
    # （名称 -> 读取它的模块级函数，无法确定读取方的名称集合）。
    #
    # 只有知道*哪个*函数读取某个参数，才能根据模块级调用判断这个特定参数是否被读取，
    # 而不只是知道发生过函数调用。调用方也会通过被调函数间接读取名称，
    # 因此要沿本地函数的调用关系求这一映射的传递闭包。
    #
    # 第二个集合用于保留例外情况：模块级调用无法直接指名 lambda 或定义在其他函数内部的函数，
    # 因此，如果这类函数读取了某个参数，就对该参数保留一律豁免的处理，
    # 不将这次读取归到某个具名调用上。
    """(name -> the module-level functions that read it, names read opaquely).

    Knowing *which* function reads a parameter is what makes a module-level call
    evidence about that parameter rather than about calls in general. Reads reach
    a caller through the functions it calls, so the map is closed transitively
    over local calls.

    The second set is the escape hatch: a lambda, or a function defined inside
    another, is not something a module-level call can name, so a parameter read
    from one keeps the blanket exemption instead of being attributed.
    """
    top = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    direct: dict[str, set[str]] = {}
    calls: dict[str, set[str]] = {}
    opaque: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        reads, called = _scope_reads_and_calls(node)
        if top.get(getattr(node, "name", None)) is node:
            direct[node.name] = reads
            calls[node.name] = called
        else:
            opaque |= reads
    changed = True
    while changed:
        changed = False
        for caller, callees in calls.items():
            for callee in callees & direct.keys():
                if not direct[callee] <= direct[caller]:
                    direct[caller] |= direct[callee]
                    changed = True
    readers: dict[str, set[str]] = {}
    for func, names in direct.items():
        for name in names:
            readers.setdefault(name, set()).add(func)
    return readers, opaque


def _papermill_visible(py_path: Path) -> set[str] | None:
    # 中文说明
    # 返回 papermill 自身能找到的参数名；无法向它查询时返回 None。
    #
    # Papermill 不使用 `ast` 读取参数单元，而是逐行扫描并按 `=` 拆分。
    # 因此，下面两种声明虽然都是有效的 Python，读者也一眼就能看出是参数，
    # 但 papermill 无法识别：
    #
    # - PEP 604 联合类型注解，如 `TOP_N_COMBOS: int | None = None`，其中的 `|` 无法
    #   解析（`Optional[int]` 和单独的 `int` 都可以）；
    # - 包含 `=` 的行尾注释，如 `TOP_K = 0  # 0 = smallest feasible k`，
    #   会导致它在错误的位置拆分。
    #
    # 这两种情况都会让覆盖设置悄然失效：papermill 只在日志中记录“Passed unknown parameter”，
    # 笔记本仍使用自己的默认值。因此，CI 条目声称缩减了工作量，实际上却没有，
    # 作业也会继续通过，尽管实际测量的已是别的内容。2026-08-30 的实测发现，
    # 六个案例研究中共有十个笔记本处于这种状态。
    #
    # 直接向 papermill 查询，而不在这里另写一套规则，可以避免 papermill 已停用的规则仍在这里生效。
    # 出于同样的原因，`test_every_declared_parameter_
    # reaches_its_notebook` 调用本辅助函数，而不复制其判断条件。
    """The parameter names papermill itself can find, or None when it cannot be asked.

    Papermill does not read the parameters cell with `ast`. It scans the cell line by line
    and splits each on `=`, so two declarations that are valid Python and obviously
    parameters to a reader are invisible to it:

    - a PEP 604 union annotation, `TOP_N_COMBOS: int | None = None`, whose `|` it cannot
      parse (`Optional[int]` and a bare `int` are both fine);
    - a trailing comment containing `=`, as in `TOP_K = 0  # 0 = smallest feasible k`,
      which it splits in the wrong place.

    Either one drops the override silently: papermill logs "Passed unknown parameter" and
    the notebook runs its own default, so a CI entry that says it reduces a workload does
    not, and the job goes on passing while measuring something else. Measured 2026-08-30:
    ten notebooks across six case studies were in that state.

    Asked of papermill rather than restated here, so this cannot go on enforcing a rule
    papermill has stopped applying - the same reason `test_every_declared_parameter_
    reaches_its_notebook` drives this helper instead of copying its predicate.
    """
    ipynb = py_path.with_suffix(".ipynb")
    if not ipynb.exists():
        return None
    # 这里有意不在尝试导入失败时返回 None。papermill 是已声明的依赖项
    # （`pyproject.toml`），执行这段代码的每个作业都会安装它。如果忽略依赖缺失，
    # 全库检查就会在根本没有查询 papermill 的情况下通过，而这正是本辅助函数旨在发现的故障。
    # 编写这段代码时，`test-unit` 并未安装 papermill；
    # 如果容许导入失败，这个问题就会被掩盖，无法暴露出来。
    from papermill import inspect_notebook

    try:
        return set(inspect_notebook(str(ipynb)))
    except Exception:
        # 笔记本无法读取或未配对属于另一类故障，由专门的检查处理。
        return None


def parameters_cell_names(py_path: Path) -> set[str]:
    # 中文说明
    # 笔记本中所有带 `parameters` 标记的单元在模块级绑定的名称。
    #
    # 一个笔记本可能有多个这样的单元，例如 `15_model_analysis` 有三个，所以这里取各单元所绑定名称的并集。
    # `unusable_parameters` 只读取最后一个，因为 papermill 在最后一个单元之后注入参数，
    # 它分析的是从该处开始是否发生覆盖。调用方要查询笔记本声明了哪些名称时，
    # 需要的是所有这些单元声明的名称。
    """Every name a notebook's `parameters`-tagged cells bind at module level.

    A notebook may carry more than one such cell - `15_model_analysis` has three - so this unions
    them. `unusable_parameters` reads only the last, because papermill injects after the last and
    that is the span its overwrite analysis is about; a caller asking what the notebook declares
    wants all of them.
    """
    source = py_path.read_text()
    tree = ast.parse(source, filename=str(py_path))
    spans = [
        (lo, hi)
        for header, lo, hi in _percent_cell_bounds(source)
        if PARAMETERS_CELL_MARKER in header
    ]
    return {
        name
        for name, line in _top_level_bindings(tree)
        if any(lo <= line <= hi for lo, hi in spans)
    }


def unusable_parameters(
    py_path: Path, names: Iterable[str], *, research_preview: bool = True
) -> dict[str, str]:
    # 中文说明
    # 将笔记本接收不到的每个已声明参数名映射到相应原因。
    #
    # 空字典表示每个参数名都可以注入。判断的关键在于 papermill 把值放在哪里：
    # 它会把值放在紧跟笔记本 `parameters` 标记单元格的单元格中；
    # 如果没有带该标记的单元格，就放在导入语句之前，
    # 也就是整个笔记本的开头。笔记本在注入点之前给同名参数赋的值
    # 都会被覆盖，因此不影响判断。注入点之后有两种情况需要关注：
    #
    # - 某次绑定在任何代码读取注入值之前就将其覆盖，
    #   因此笔记本继续使用自己设定的数值；
    # - 没有任何代码读取这个名称，因此值被注入了一个
    #   笔记本用不到的变量。
    #
    # 判断是否覆盖，要看注入值是否被读取，而不能只看缩进。
    # `12_causal_dml` 笔记本正是通过先读取注入值、再重新绑定同一名称来应用覆盖配置的：
    # 它们先把 `CV_FOLDS` 存入配置字典，
    # 再从中读回。值保留了下来，因此这项配置有效。
    # `if MAX_SYMBOLS == 0: MAX_SYMBOLS = len(universe)` 也是如此，读取发生在条件判断中。
    # 检查会涵盖每一次绑定，而不只检查第一次，因此一次有效的读取和恢复
    # 并不意味着后面的覆盖也可以放行。
    #
    # 只有在所有执行路径上都会发生的绑定才计入，而且前提是没有任何函数体
    # 读取这个名称。条件绑定可能不会执行，而读取该名称的函数也可能在
    # 确实执行的绑定之前就被调用。要判定实际情况，需要分析分支和函数调用，
    # 对本文件而言并不值得。分析无法确定时就不报告：
    # 漏掉一个无效条目只会留下一行过时配置，
    # 误拒一个有效条目却会让测试失去一次实际的规模缩减。
    #
    # 参数：
    #     py_path: 笔记本的 `.py` 源文件
    #     names: `overrides.yaml` 为该笔记本声明的参数名
    #     research_preview: 指定按两个调用方中的哪一个来检查此条目。
    #         `injected_parameters` 只在预览层级下将转换后的参数名并入 PREVIEW_REDUCTIONS。
    #         在正式执行路径上，它会按原名传递这些参数，
    #         因此只声明了映射、没有声明这些参数名的笔记本
    #         接收不到它们。默认值 True 保留冒烟测试路径的判断结果；
    #         要检查测试夹具生成器的执行路径，必须显式指定，
    #         见 `test_every_declared_parameter_reaches_both_callers`。
    #
    # 返回值：
    #     无法生效的参数名对应的 {name: reason}。
    """Map each declared parameter name that cannot reach the notebook to why.

    An empty dict means every name is injectable. Everything turns on where
    papermill puts the value: in a cell immediately after the notebook's
    `parameters`-tagged cell, or — when there is no tagged cell — above the
    imports, ahead of the whole notebook. Anything the notebook assigns before
    that point is overridden and does not matter. Two things after it do:

    - some binding overwrites the injected value before anything reads it, so
      the notebook goes on using its own number;
    - nothing reads the name at all, so the value is injected into a variable
      the notebook has no use for.

    The overwrite test turns on the read rather than on the indentation.
    Reading the injected value and then rebinding the same name is how the
    `12_causal_dml` notebooks apply an override: they push `CV_FOLDS` into the
    config dict, then read it back out. The value survives, so the entry is
    valid, and `if MAX_SYMBOLS == 0: MAX_SYMBOLS = len(universe)` is the same
    shape with the guard as the read. Every binding is checked, not just the
    first, so a legitimate read-and-restore does not license an overwrite
    further down.

    Only bindings that run on every path are counted, and only when no function
    body reads the name. A conditional binding may not run, and a function that
    reads the name may be called before one that does; proving either way needs
    branch and call analysis that would buy this file nothing. Where the analysis
    cannot be sure, it says nothing — a missed dead entry costs a stale line,
    a wrong rejection costs a real reduction.

    Args:
        py_path: the notebook's `.py` source
        names: the parameter names `overrides.yaml` declares for it
        research_preview: which of the two callers this entry is being judged for.
            `injected_parameters` folds the translated names into PREVIEW_REDUCTIONS
            only under the preview tier; on the canonical path it passes them through
            by name, so a notebook that declares the mapping and not the names does
            not receive them. Defaulting to True keeps the smoke path's answer, and
            the fixture generator's path is the one that has to be asked for
            explicitly - see `test_every_declared_parameter_reaches_both_callers`.

    Returns:
        {name: reason} for the names that cannot take effect.
    """
    names = list(names)
    if not names:
        return {}
    if not py_path.exists():
        return dict.fromkeys(names, f"no notebook at {py_path}")

    source = py_path.read_text()
    tree = ast.parse(source, filename=str(py_path))
    cells = _percent_cell_bounds(source)
    tagged = [c for c in cells if PARAMETERS_CELL_MARKER in c[0]]
    # 已提交的 `injected-parameters` 单元格是上一次运行 papermill 的遗留内容，
    # 下次运行时会被替换。如果把它当作笔记本代码分析，就会误报笔记本
    # 覆盖了 papermill 即将注入的值。
    stale = [(lo, hi) for header, lo, hi in cells if INJECTED_CELL_MARKER in header]

    # Papermill 注入的单元格紧跟在带标记的单元格之后；如果没有带标记的单元格，
    # 就放在笔记本最开头。
    injected_at = tagged[-1][2] if tagged else 0
    where = (
        "the parameters cell"
        if tagged
        else 'the top of the notebook (it has no `# %% tags=["parameters"]` cell)'
    )

    def live(line: int) -> bool:
        return line > injected_at and not any(lo <= line <= hi for lo, hi in stale)

    # 声明了 PREVIEW_REDUCTIONS 的笔记本通过名称转换接收这些参数：
    # `research_preview_parameters` 会将它们并入映射，因此源码不会提及它们的原名，
    # 下面的“从未读取”检查就会把它们全部误报为不可达。这里仍然要检查可达性，
    # 只是换了检查对象：值最终进入 PREVIEW_REDUCTIONS，因此这个名称
    # 是否可达，决定了覆盖配置能否生效。如果直接豁免原名，
    # 一个声明了映射却从不读取它的笔记本也能通过检查，而这恰恰是
    # 这个辅助函数要找出的问题。
    cell_declares = (
        {name for name, line in _top_level_bindings(tree) if tagged[-1][1] <= line <= injected_at}
        if tagged
        else set()
    )
    # 是否转换名称取决于调用方，而非笔记本。`injected_parameters`
    # 只在 `research_preview=True` 时应用 `_collect_preview_reductions`；在正式执行路径上，
    # 它会移除带 `PREVIEW_` 前缀的名称，其余参数按原名传递。
    # 过去无条件豁免这些名称，导致 `us_equities_panel` 的 06 和 07 可以声明
    # MAX_FOLDS 和 MAX_SYMBOLS，尽管 `tests/generate_intermediates.py` 传入
    # `research_preview=False`，根本无法注入这两个参数。papermill 对两者都记录了“传入了未知参数”，
    # 而测试夹具仍按原规模生成。
    translated = (
        set(PREVIEW_TRANSLATED_PARAMETERS)
        if research_preview and TRANSLATION_TARGET in cell_declares
        else set()
    )

    events: list[tuple[str, str, int]] = []
    _module_level_events(tree, events)
    branch = _branch_paths(tree)
    readers, opaque = _deferred_readers(tree)

    def reaches(bind: tuple[int, int], read: tuple[int, int]) -> bool:
        # 中文说明
        # 这次绑定是否位于该次读取的执行路径上，并且先于读取发生？
        #
        # 先后顺序由事件序列决定。`_module_level_events` 先输出赋值语句右侧的事件，
        # 再输出目标的绑定事件，因此在跨行的
        # `X = (\n    X + 1\n)` 中，尽管赋值目标所在的行更靠前，
        # 读取仍然排在前面。行号只用于查找分支路径。
        """Does this binding run before that read, and on the read's path?

        Order comes from the event sequence, not the line: `_module_level_events`
        emits an assignment's right-hand side before its target, so in a multiline
        `X = (\\n    X + 1\\n)` the read is sequenced first even though the target
        sits on the earlier line. The line is only how a branch path is looked up.
        """
        (bind_seq, bind_line), (read_seq, read_line) = bind, read
        if bind_seq >= read_seq:
            return False
        here, there = branch.get(bind_line, ()), branch.get(read_line, ())
        return here == there[: len(here)]

    visible = _papermill_visible(py_path)

    problems = {}
    for name in names:
        # 对于经过转换的参数名，分析会检查它所并入的映射，发现问题时也会指明该映射，
        # 因为覆盖值最终必须传到那里。
        analysed = TRANSLATION_TARGET if name in translated else name
        via = f" (it reaches the notebook as {TRANSLATION_TARGET})" if analysed != name else ""
        if visible is not None and analysed not in visible:
            # 先做这项检查，因为它决定了值能否注入。下面对读取和重新绑定的检查
            # 都是为了判断注入后的值会怎样；如果 papermill 根本没有注入这个名称，
            # 这些检查就没有意义。
            problems[name] = (
                f"papermill cannot see it in {where}, so the value is never injected and the "
                f"notebook keeps its own default; check the declaration for a `|` union "
                f"annotation or an `=` inside a trailing comment{via}"
            )
            continue
        reads = [
            (seq, line)
            for seq, (kind, bound, line) in enumerate(events)
            if kind == "read" and bound == analysed and live(line)
        ]
        binds = [
            (seq, line)
            for seq, (kind, bound, line) in enumerate(events)
            if kind == "bind" and bound == analysed and live(line)
        ]
        if analysed in opaque or analysed in readers:
            # 通常，只要有函数读取这个名称，就不对该条目报错：
            # 函数可能在下方的任何绑定之前就被调用，
            # 而语法树无法判定谁先发生。例外是某次绑定必然先于所有相关读取：
            # 它无条件执行，在它之前，模块级代码既没有读取这个名称，
            # 也没有调用任何读取它的函数。这样一来，所有此类调用
            # 都发生在绑定之后，没有一个能读到注入值。
            # lambda 表达式或嵌套函数中的读取无法归到调用点可引用的
            # 函数名上，因此仍然一律豁免。
            blocking = [(seq, line) for seq, line in binds if branch.get(line, ()) == ()]
            reaching = [
                seq
                for seq, (kind, bound, line) in enumerate(events)
                if kind == "call" and bound in readers.get(analysed, set()) and live(line)
            ]
            first = min((seq for seq, _ in blocking), default=None)
            reachable = (
                analysed in opaque
                or first is None
                or any(seq < first for seq in [*(r for r, _ in reads), *reaching])
            )
            if reachable:
                continue
            problems[name] = (
                f"the binding on line {min(line for _, line in blocking)} overwrites the "
                f"injected value before anything below {where} can call a function that "
                f"reads it{via}"
            )
        elif not reads:
            problems[name] = f"the notebook never reads it below {where}{via}"
        elif all(any(reaches(b, r) for b in binds) for r in reads):
            problems[name] = (
                f"the binding on line {min(line for _, line in binds)} overwrites the "
                f"injected value: every read below {where} is on a path that rebinds "
                f"the name first{via}"
            )
    return problems


def get_overrides(notebook_key: str) -> dict:
    # 中文说明
    # 从 tests/overrides.yaml 获取指定笔记本的参数覆盖配置。
    #
    # 参数：
    #     notebook_key: 笔记本相对于仓库根目录的路径，不含扩展名。
    #                   例如 "05_synthetic_data/02_tailgan_tail_risk"
    #
    # 返回值：
    #     字典，可选键为 timeout、gpu、parameters
    """Get parameter overrides for a notebook from tests/overrides.yaml.

    Args:
        notebook_key: Notebook path relative to repo root, no extension.
                      e.g., "05_synthetic_data/02_tailgan_tail_risk"

    Returns:
        Dict with optional keys: timeout, gpu, parameters
    """
    global _overrides_cache
    if _overrides_cache is None:
        if OVERRIDES_PATH.exists():
            with open(OVERRIDES_PATH) as f:
                _overrides_cache = yaml.safe_load(f) or {}
        else:
            _overrides_cache = {}

    return _overrides_cache.get(notebook_key) or {}


def sync_notebook(py_path: Path) -> Path:
    # 中文说明
    # 通过 Jupytext 将 .py 笔记本同步到临时 .ipynb 文件。
    #
    # 写入临时文件，以免覆盖原始 .ipynb 文件；原始文件中可能保留着
    # 预先执行得到的输出。
    #
    # 参数：
    #     py_path: .py 源文件的路径
    #
    # 返回值：
    #     临时 .ipynb 文件的路径（调用方必须负责清理）
    """Sync a .py notebook to a temporary .ipynb via Jupytext.

    Writes to a temp file so the real .ipynb (which may contain pre-executed
    outputs) is never overwritten.

    Args:
        py_path: Path to the .py source file

    Returns:
        Path to a temporary .ipynb file (caller must clean up)
    """
    # 写入临时文件，绝不改动原始 .ipynb 文件
    tmp_fd, tmp_path_str = tempfile.mkstemp(suffix=".ipynb", prefix=f"_pm_{py_path.stem}_")
    os.close(tmp_fd)
    tmp_ipynb = Path(tmp_path_str)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "jupytext",
            "--to",
            "notebook",
            "--set-kernel",
            "python3",
            "--output",
            str(tmp_ipynb),
            str(py_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(REPO_ROOT),
    )
    if result.returncode != 0:
        tmp_ipynb.unlink(missing_ok=True)
        raise RuntimeError(f"Jupytext sync failed for {py_path}: {result.stderr}")

    if not tmp_ipynb.exists():
        raise FileNotFoundError(f"Expected temp .ipynb not found after sync: {tmp_ipynb}")

    return tmp_ipynb


class KernelRouting(NamedTuple):
    # 中文说明
    # 笔记本经验证的内核路由配置，或该配置不可用的原因。
    #
    # 路由可用时，`problem` 为 None。`python` 和 `launcher` 是调用方应传给
    # `run_notebook` 的已验证值，这样调用点对覆盖配置的解读
    # 就不会与验证时不同。
    """A notebook's validated kernel routing, or why it cannot be used.

    `problem` is None when the routing is usable. `python` and `launcher` are the
    validated values the caller should pass to `run_notebook`, so the call site
    cannot read the overrides differently from what was checked.
    """

    problem: str | None
    python: str | None = None
    launcher: Path | None = None


def check_kernel_routing(overrides: dict) -> KernelRouting:
    # 中文说明
    # 验证笔记本的内核路由配置，无需使用配置中指定的镜像。
    #
    # 如果笔记本的依赖项位于运行 pytest 的解释器环境之外，它就会在
    # overrides.yaml 中声明 `kernel_python`，也可以声明 `kernel_launcher`。
    # 这两项都直接写入 kernelspec 的 `argv`，因此镜像过时或路径拼错
    # 都可能导致笔记本被悄然跳过，或产生难以诊断的内核启动错误。
    # 调用方会把检测到的问题转为测试失败。这里返回问题而不抛出异常，
    # 因此即使没有实际镜像也能进行单元测试。
    """Validate a notebook's kernel routing without needing the image it names.

    A notebook whose dependencies live outside the interpreter running pytest
    declares `kernel_python` (and optionally `kernel_launcher`) in overrides.yaml.
    Both halves are written straight into a kernelspec `argv`, so a stale image or
    a mistyped path produces either a silently skipped notebook or an opaque
    kernel-startup error. Callers turn a problem into a test failure; returning it
    rather than raising keeps this unit-testable off a real image.
    """
    kernel_python = overrides.get("kernel_python")
    launcher = overrides.get("kernel_launcher")

    if not kernel_python:
        # run_notebook 只有在设置了 kernel_python 时才使用整个 kernelspec，
        # 因此仅配置启动器时，它会被悄然忽略。这是同一对配置项的另一端
        # 也会出现的路由错误，本函数正是为了让这类错误得到诊断。
        if launcher:
            return KernelRouting(
                f"overrides.yaml declares kernel_launcher {launcher} with no kernel_python. "
                f"The launcher is ignored and the notebook runs on the pytest interpreter."
            )
        return KernelRouting(None)

    # 对于有搜索权限的目录，os.access(..., X_OK) 也会返回真，因此像
    # /opt/bsts/bin 这样的路径会通过检查，直到内核启动时才失败。把目录填在这里
    # 是覆盖配置本身的错误，提示用户检查镜像会误导排查。
    if Path(kernel_python).is_dir():
        return KernelRouting(
            f"overrides.yaml routes this notebook to {kernel_python}, "
            f"which is a directory, not an executable file. Correct the kernel_python entry."
        )

    image = overrides.get("docker_env")
    rebuild = (
        f"Rebuild or repull the {image} image." if image else "Rebuild the image that provides it."
    )

    if not (Path(kernel_python).is_file() and os.access(kernel_python, os.X_OK)):
        # 问题出在哪里取决于检查的是哪个文件系统，否则两种情况看起来一样：
        # 如果从宿主机的虚拟环境运行本文件，即使镜像正确，也会被误报为需要重建。
        # /.dockerenv 由容器运行时写入，并非由我们的镜像提供。
        where = (
            f"inside this container. {rebuild}"
            if Path("/.dockerenv").exists()
            else "on this host. That path lives inside the "
            f"{image or 'notebook'} image, where this test is meant to execute, so nothing "
            "here says the image is stale. Run it through the docker job instead."
        )
        return KernelRouting(
            f"overrides.yaml routes this notebook to {kernel_python}, "
            f"which is not an executable file {where}"
        )

    launcher_path = REPO_ROOT / launcher if launcher else None
    if launcher_path is not None and not launcher_path.is_file():
        return KernelRouting(
            f"overrides.yaml routes this notebook through the kernel launcher {launcher}, "
            f"which does not exist at {launcher_path}. The kernel would die at startup "
            f"with an unrelated papermill error."
        )
    return KernelRouting(None, kernel_python, launcher_path)


def register_kernelspec(python_exe: str, launcher: Path | None = None) -> tuple[str, Path]:
    # 中文说明
    # 写入一份临时 kernelspec，用于运行指定的解释器。
    #
    # py312 镜像将 `tfcausalimpact` 放在独立的 `/opt/bsts` 虚拟环境中，
    # 因为它需要 NumPy 1.x，而 `/opt/ml4t` 中用于计算路径签名的软件栈需要 2.x。
    # 镜像内置的 kernelspec 指向 `/app/envs/py312/bsts_kernel.py`，
    # 这个路径只有在 docker-compose 下才能解析；CI 会将仓库检出到其他位置。
    # 在这里生成内核配置，可以根据 REPO_ROOT 确定启动器路径，
    # 使同一套代码在两种环境中都能运行。
    #
    # 参数：
    #     python_exe: 用于运行内核的解释器
    #     launcher: 可选的内核启动脚本（默认直接使用 ipykernel）
    #
    # 返回值：
    #     (kernel_name, jupyter_path) — 将 JUPYTER_PATH 设为第二个值。
    """Write a throwaway kernelspec that runs a specific interpreter.

    The py312 image keeps `tfcausalimpact` in an isolated `/opt/bsts` venv because
    it needs NumPy 1.x while the signature stack on `/opt/ml4t` needs 2.x. The
    kernelspec baked into the image points at `/app/envs/py312/bsts_kernel.py`,
    which only resolves under docker-compose; CI checks the repo out elsewhere.
    Generating the spec here keeps the launcher path anchored to REPO_ROOT, so
    the same code works in both.

    Args:
        python_exe: Interpreter to run the kernel with
        launcher: Optional kernel launcher script (defaults to plain ipykernel)

    Returns:
        (kernel_name, jupyter_path) — set JUPYTER_PATH to the second value.
    """
    kernel_name = "ml4t-scoped"
    root = Path(tempfile.mkdtemp(prefix="_pm_kernels_"))
    spec_dir = root / "kernels" / kernel_name
    spec_dir.mkdir(parents=True)

    if launcher is not None:
        argv = [python_exe, str(launcher), "-f", "{connection_file}"]
    else:
        argv = [python_exe, "-m", "ipykernel_launcher", "-f", "{connection_file}"]

    (spec_dir / "kernel.json").write_text(
        json.dumps({"argv": argv, "display_name": kernel_name, "language": "python"})
    )
    return kernel_name, root


def _declares_tier_and_workspace(py_path: Path) -> bool:
    # 中文说明
    # 笔记本的参数单元格是否同时声明了 EXECUTION_TIER 和 WORKSPACE。
    #
    # 只有这两个参数都存在，才能为笔记本指定执行层级和工作区。之所以在这里检查，
    # 而不放在 `research_preview_parameters` 内部，是因为预览执行路径和
    # 使用工作区的正式执行路径都需要同一个判断结果。
    """Whether a notebook's parameters cell declares both EXECUTION_TIER and WORKSPACE.

    The pair is what makes a notebook addressable by tier and workspace at all. It is read
    here rather than inside `research_preview_parameters` because both the preview path and
    the canonical-with-a-workspace path need the same answer.
    """
    source = py_path.read_text(encoding="utf-8")
    bounds = next(
        (
            (first_line, last_line)
            for header, first_line, last_line in _percent_cell_bounds(source)
            if PARAMETERS_CELL_MARKER in header
        ),
        None,
    )
    if bounds is None:
        return False
    first_line, last_line = bounds
    tree = ast.parse(source, filename=str(py_path))
    declared = {name for name, line in _top_level_bindings(tree) if first_line <= line <= last_line}
    return {"EXECUTION_TIER", "WORKSPACE"} <= declared


def research_preview_parameters(
    py_path: Path,
    parameters: dict | None,
    output_dir: Path | None,
) -> dict:
    # 中文说明
    # 将已迁移的 Study 笔记本定向到供缩小规模运行使用的隔离工作区。
    """Route migrated Study notebooks to the isolated reduced-run workspace."""
    resolved = dict(parameters or {})
    if output_dir is None:
        return resolved
    source = py_path.read_text(encoding="utf-8")
    parameter_bounds = next(
        (
            (first_line, last_line)
            for header, first_line, last_line in _percent_cell_bounds(source)
            if PARAMETERS_CELL_MARKER in header
        ),
        None,
    )
    if parameter_bounds is None:
        return resolved
    first_line, last_line = parameter_bounds
    tree = ast.parse(source, filename=str(py_path))
    declared = {name for name, line in _top_level_bindings(tree) if first_line <= line <= last_line}
    if {"EXECUTION_TIER", "WORKSPACE"} <= declared:
        resolved["EXECUTION_TIER"] = "preview"
        resolved["WORKSPACE"] = str(output_dir.resolve())
        if "SUPERSEDES_POPULATION" in declared:
            # 预览模型群体会随工作区一起丢弃，因此不会延续任何模型谱系，
            # `run_model_population` 也会直接拒绝任何非 None 的 `supersedes` 值。
            # 现在笔记本将此参数默认为空，因此这里清除的是显式传入的值。
            # 调用方既指定正式运行的前代群体又请求预览，两个要求互不相容，
            # 此时以执行层级为准。
            # 强制设置该值与强制设置层级和工作区的原因相同：预览路由由本函数负责，
            # 让九个笔记本分别决定，就有九次机会作出不同的决定。
            resolved["SUPERSEDES_POPULATION"] = ""
    if "PREVIEW_REDUCTIONS" in declared:
        resolved = _collect_preview_reductions(resolved)
    return resolved


def resolved_registry_path(
    py_path: Path,
    output_dir: Path,
    case_study: str,
    *,
    research_preview: bool,
) -> Path:
    # 中文说明
    # 测试框架即将启动的这次运行实际会写入的注册表。
    #
    # 目录取决于执行层级，而层级由这里确定：
    # :func:`research_preview_parameters` 为已迁移的 Study 笔记本绑定 ``EXECUTION_TIER="preview"``，
    # 随后 ``Study.activate`` 将输出根目录移至
    # ``<workspace>/.preview``。如果调用方自行指定正式路径，它就会对本次运行从未打开的数据库
    # 创建快照并进行查询，于是每项注册表断言都会把文件不存在解读为
    # “笔记本没有注册任何内容”。这样的失败看起来像是笔记本出了问题，
    # 实际是路径有误。通过绑定层级的同一次调用来解析路径，
    # 就能避免两者再次不一致。
    """The registry the run this harness is about to launch will actually write to.

    The tier decides the directory, and the tier is decided here rather than by the
    caller: :func:`research_preview_parameters` binds ``EXECUTION_TIER="preview"`` for a
    migrated Study notebook, and ``Study.activate`` then relocates the output root to
    ``<workspace>/.preview``. A caller that names the canonical path itself snapshots and
    queries a database the run never opens, so every registry assertion reads an absent
    file as "the notebook registered nothing" - a failure that reads as a broken notebook
    and is a wrong path. Resolving it through the same call that binds the tier is what
    keeps the two from drifting apart again.
    """
    root = output_dir
    if research_preview:
        resolved = research_preview_parameters(py_path, None, output_dir)
        if resolved.get("EXECUTION_TIER") == "preview":
            root = output_dir / ".preview"
    return root / case_study / "run_log" / "registry.db"


# 此表将 `_collect_preview_reductions` 并入 PREVIEW_REDUCTIONS 的各个覆盖参数名映射到
# 相应的规模缩减配置键。`unusable_parameters` 也读取这张表，因此通过名称转换传给笔记本的参数
# 不会因为原名未出现在源码中而被误报为不可达。
#
# 这些参数**只有在预览执行路径上**才会通过转换传给笔记本。`injected_parameters` 在
# `research_preview=True` 时执行合并，否则按原名传递；
# `tests/generate_intermediates.py:315` 就是传入 False 的调用方。本注释的早期版本
# 写道，参数“确实能传给” `06_linear` 和 `07_gbm`。这对冒烟测试路径成立，
# 对测试夹具生成路径却不成立。2026-09-06，两个笔记本均按原规模运行，papermill
# 对两者都记录了“传入了未知参数”。随后，`us_equities_panel/06_linear` 在第 0 折失败，
# 因为该折的训练窗口只有 223 个交易日，短于 `model_based.regime` 声明的 756 个交易日的
# 预热期。因此，`unusable_parameters` 将执行路径作为参数接收。
TRANSLATION_TARGET = "PREVIEW_REDUCTIONS"

# 设备覆盖参数，以及专为这项设备设置指定的模型群体名称。两者都不带
# `PREVIEW_` 前缀，因为预览运行会将它们作为普通参数读取。
#
# 以 `DEVICE` 为判断依据，这两个参数只会成对移除。对声明使用 CUDA 的模型群体改用 CPU
# 拟合，执行的就是另一项计算，因为设备是训练标识的一部分。因此，
# 笔记本拒绝用这种拟合结果发布正式模型群体，配置条目则为它另行指定
# 群体名称。这个名称是因设备覆盖而设的：去掉设备覆盖，
# 也就没有理由保留这个名称。
#
# 以 `DEVICE` 为判断依据，可以避免误删条目为正式运行指定的模型群体名称。
# `fx_pairs` 的 13-16 声明了 `research_preview: false`，在
# `tests/test_case_studies.py` 执行时需要 `fx_pairs:preflight`；`us_equities_panel` 的 06 和 07 也指定了
# 群体名称，但没有指定设备。这些条目都没有声明 `DEVICE`，也没有任何条目同时声明 `DEVICE` 和
# `research_preview: false`。一旦出现这种组合，`test_no_entry_pairs_a_device_with_a_canonical_ci_run` 就会失败，
# 因为移除参数的操作届时还会影响 CI 执行的正式运行，
# 影响范围就不再局限于测试夹具生成器。
#
# 保留这两个参数不会立即报错，这正是应当移除它们的原因。正式运行如果带上
# 两者，就会以预览名称发布实际的模型群体，并报告成功。
# `cme_futures/research_workflow.py` 通过 `OfficialPopulation.one` 解析 `MODEL_POPULATION_NAMES`，
# 而该方法遇到从未写入过的名称时会抛出异常，因此
# `generate_intermediates.py --through-stage 12 --no-skip-dl` 生成的测试夹具
# 连它自己的 `12_model_analysis` 都无法读取。
DEVICE_SCOPED_NAMES = ("DEVICE", "POPULATION_NAME")

# 第三个元素列出表示同一数量的所有规模缩减参数名。如果笔记本自身的映射
# 已包含其中一个名称，就舍弃转换得到的默认值，因为有两处代码
# 读取该映射，却以不同方式表示折数：各模型族接收显式列表 `folds`，
# DML 解析器则接收计数 `n_folds`，并拒绝其四个规定键
# （`case_studies/utils/causal.py:_DML_PREVIEW_FIELDS`）以外的任何键。没有这些别名时，
# `_QUICK_PARAMS` 中的 `MAX_FOLDS` 曾作为第五个键进入已经完整的因果分析配置映射，
# 导致 `resolve_causal_request` 在开始任何拟合之前就拒绝了请求。
PREVIEW_TRANSLATED_PARAMETERS: dict[str, tuple[str, Callable[[Any], Any], tuple[str, ...]]] = {
    "MAX_FOLDS": ("folds", lambda value: list(range(int(value))), ("folds", "n_folds")),
    "MAX_SYMBOLS": ("max_symbols", int, ("max_symbols",)),
    "TRAIN_SAMPLE_FRAC": ("train_sample_frac", float, ("train_sample_frac",)),
}


def _collect_preview_reductions(parameters: dict) -> dict:
    # 中文说明
    # 将每个笔记本用于缩小运行规模的覆盖配置合并到一个参数中。
    #
    # 模型笔记本通过一个 ``PREVIEW_REDUCTIONS`` 映射接收所有规模缩减设置，因为
    # 预览请求必须声明实际应用的每一项缩减，记录下来的标识才能准确反映
    # 实际的拟合内容。``overrides.yaml`` 仍像为其他笔记本配置参数一样，每行声明一项，
    # 因此在这里统一转换；若在九个条目中分别转换，就必须持续维护这些条目，
    # 确保它们彼此一致。
    """Fold the per-notebook reduction overrides into the single parameter that carries them.

    A model notebook takes its reductions as one ``PREVIEW_REDUCTIONS`` mapping, because a
    preview request has to declare every reduction it applies for the recorded identity to
    describe what was actually fitted. ``overrides.yaml`` still states them one per line, the way
    it does for every other notebook, so the translation happens here rather than in nine entries
    that would then have to be kept agreeing with each other.
    """
    resolved = dict(parameters)
    reductions = dict(resolved.get("PREVIEW_REDUCTIONS") or {})
    for name, (key, cast, aliases) in PREVIEW_TRANSLATED_PARAMETERS.items():
        value = resolved.pop(name, None)
        if value is None or any(alias in reductions for alias in aliases):
            continue
        reductions[key] = cast(value)
    # 未缩小任何规模的预览运行实际上是标错了层级的正式运行，请求构建器会拒绝它。
    # 缩小投资标的范围是一项始终适用的缩减措施。
    if not reductions:
        reductions["max_symbols"] = 5
    resolved["PREVIEW_REDUCTIONS"] = reductions
    return resolved


def _is_canonical_tier_test(node: ast.expr) -> bool:
    # 中文说明
    # 这是否就是 `EXECUTION_TIER == "canonical"` 比较表达式本身？
    """Is this the `EXECUTION_TIER == "canonical"` comparison itself?"""
    return (
        isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == "EXECUTION_TIER"
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq)
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value == "canonical"
    )


def _refused_by_guard(test: ast.expr) -> frozenset[str]:
    # 中文说明
    # 返回条件检查所拒绝的参数名；如果它检查的是必备条件，则返回空集。
    #
    # 拒绝条件写作 `if A or B or C: raise`。每个操作数都是单独的名称，只要
    # 其中一个的值为真，也就是调用方提供了相应参数，就会触发异常。必备条件的检查写作
    # `if not X or len(X) != len(set(X)): raise`，在调用方没有提供相应参数时就会触发。
    # 两种检查在同一个正式执行分支中并列出现（`16_backtest.py` 两者都有）。如果把第二种
    # 误读为拒绝条件，就会移除 `PREDICTION_SET_NAMES`，而正式运行恰恰
    # 需要这个参数。只要操作数中出现 `not`、比较或调用，就将检查归为第二类。
    """Names a guard refuses, or nothing if the guard is a requirement rather than a refusal.

    A refusal reads `if A or B or C: raise` - every operand a bare name, so the guard fires when
    any of them is truthy, which is to say when the caller supplied one. A requirement reads
    `if not X or len(X) != len(set(X)): raise`, and fires when the caller did NOT supply one.
    They sit side by side in the same canonical branch (`16_backtest.py` has both), and reading
    the second as a refusal would strip `PREDICTION_SET_NAMES` - a parameter the canonical run
    needs. Any `not`, comparison or call in an operand marks the guard as the second kind.
    """
    operands = (
        test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or) else [test]
    )
    names: set[str] = set()
    for operand in operands:
        if not isinstance(operand, ast.Name):
            return frozenset()
        names.add(operand.id)
    return frozenset(names)


def canonically_refused_parameters(py_path: Path) -> frozenset[str]:
    # 中文说明
    # 从笔记本源码中找出会使其正式执行分支抛出异常的参数。
    #
    # 一个参数是否仅供预览取决于笔记本。按约定，`PREVIEW_` 前缀可以识别
    # 大多数此类参数，但 `MAX_SYMBOLS` 没有前缀；对 `us_equities_panel` 的 16 至 19，
    # 它是仅供预览的规模缩减参数，在其他地方却可以用于正式运行。
    # 因此，既不能全局移除它，也不能一律保留它。只有笔记本本身能判定，
    # 而判断已经写在 `if EXECUTION_TIER == "canonical": if ... raise` 中。
    # 这里直接读取该条件，无需再列一张清单；先前用前缀取代列有十四个名称的清单，
    # 也是同样的道理。
    #
    # 这里处理笔记本中出现的两种检查形式：一种是将拒绝条件嵌套在 `if EXECUTION_TIER == "canonical":`
    # 内部，另一种是将条件合并为 `if EXECUTION_TIER == "canonical" and (...)`。
    # 结果与参数单元格声明的名称取交集，因此 `preview_filters` 这样的局部汇总变量
    # 会被排除。它所汇总的 `PREVIEW_` 前缀名称本来就会按前缀移除，
    # 而汇总变量本身也不是调用方可以传入的参数。
    """Parameters this notebook's own canonical branch raises on, read from its source.

    Preview-only-ness is a property of the notebook, not of the name. The `PREVIEW_` prefix
    covers most of it by convention, but `MAX_SYMBOLS` carries no prefix and is a preview-only
    reduction for `us_equities_panel` 16 through 19 while being a legitimate canonical parameter
    elsewhere - so it can be neither stripped globally nor left in. The notebook already answers
    the question in the only place that can: `if EXECUTION_TIER == "canonical": if ... raise`.
    This reads that answer instead of restating it in a list here, which is the same reason the
    prefix replaced the fourteen-name list it grew out of.

    Both guard shapes in the fleet are handled - the nested `if EXECUTION_TIER == "canonical":`
    with the refusal inside it, and the flattened `if EXECUTION_TIER == "canonical" and (...)`.
    The result is intersected with what the parameters cell declares, so a local aggregate like
    `preview_filters` drops out; the `PREVIEW_`-prefixed names behind it are stripped by prefix
    anyway, and the aggregate is not a parameter anyone can pass.
    """
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    cells = _percent_cell_bounds(source)
    tagged = [cell for cell in cells if PARAMETERS_CELL_MARKER in cell[0]]
    if not tagged:
        return frozenset()
    declared = {
        name for name, line in _top_level_bindings(tree) if tagged[-1][1] <= line <= tagged[-1][2]
    }

    refused: set[str] = set()

    def walk(node: ast.AST, in_canonical: bool) -> None:
        if isinstance(node, ast.If):
            here, inner = in_canonical, node.test
            if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And):
                rest = [v for v in node.test.values if not _is_canonical_tier_test(v)]
                if len(rest) < len(node.test.values):
                    here = True
                inner = rest[0] if len(rest) == 1 else None
            elif _is_canonical_tier_test(node.test):
                here, inner = True, None
            if here and inner is not None and any(isinstance(s, ast.Raise) for s in node.body):
                refused.update(_refused_by_guard(inner))
            for statement in node.body:
                walk(statement, here)
            for statement in node.orelse:
                walk(statement, in_canonical)
            return
        for child in ast.iter_child_nodes(node):
            walk(child, in_canonical)

    walk(tree, False)
    return frozenset(refused & declared)


def injected_parameters(
    py_path: Path,
    parameters: dict | None,
    output_dir: Path | None,
    *,
    research_preview: bool,
) -> dict | None:
    # 中文说明
    # 根据本次运行声明的层级，返回 Papermill 应注入的参数。
    #
    # ``PREVIEW_*`` 参数只在预览层级有意义，笔记本在正式运行时会直接拒绝这类参数。
    # 覆盖配置文件只需声明一次，两条执行路径都会读取该文件：
    # ``tests/generate_intermediates.py`` 使用同一个条目，并传入
    # ``research_preview=False``。因此，如果保留这类参数，请求在构建时就会失败，
    # 不会缩小任何运行规模。
    #
    # 这里移除所有带 ``PREVIEW_`` 前缀的键。以前的清单只列了
    # ``PREVIEW_REDUCTIONS``，而 ``tests/overrides.yaml`` 中已经有了
    # 十四个不同的 ``PREVIEW_`` 名称，因此已有十三个被传到了正式执行路径：
    # ``PREVIEW_LABELS``、``PREVIEW_MAX_ALLOCATORS``、``PREVIEW_MAX_BASELINE_ROWS``、
    # ``PREVIEW_MAX_COST_VALUES``、``PREVIEW_MAX_DIAGNOSTICS``、``PREVIEW_MAX_PREDICTIONS``、
    # ``PREVIEW_MAX_RISK_CONTROLS``、``PREVIEW_MAX_SAMPLES``、``PREVIEW_MAX_SOURCE_ROWS``、
    # ``PREVIEW_N_EPOCHS``、``PREVIEW_N_FACTORS``、``PREVIEW_N_FOLDS`` 和
    # ``PREVIEW_N_PLACEBO``。只要新增参数时没有同步更新名称清单，清单就会过时，
    # 而这十三个参数都没有人补上。
    #
    # 此前问题一直没有显现，因为漏传到正式执行路径的参数只有遇到拒绝它的笔记本才会出错。
    # ``cme_futures`` 的 13 至 17 会抛出“正式执行不能声明预览规模缩减参数”的异常，
    # 因此能够触发这个问题，但它们的阶段编号高于
    # ``generate_intermediates.py`` 默认的 ``--through-stage 8`` 上限。提高阶段上限，
    # 或在更早的笔记本中加入同样的检查，就会触发问题。
    #
    # **按前缀筛选能减少遗漏，其余情况由笔记本自身的检查补全。** 参数是否仅供预览
    # 取决于笔记本。``MAX_SYMBOLS`` 没有前缀，对 ``us_equities_panel`` 的 16 至 19，
    # 它是仅供预览的规模缩减参数，正式执行分支会拒绝它；
    # 但对另外 57 个条目，它是有效的正式运行参数，这一点由
    # ``test_injected_parameters_keeps_everything_else_on_a_canonical_run`` 的测试保证。因此，既不能按名称一律移除它，
    # 也不能一律保留它，在这里列清单也无法作出判断。只有笔记本能决定，
    # 而它已经作出了决定：``canonically_refused_parameters`` 从笔记本自身的
    # ``EXECUTION_TIER == "canonical"`` 条件检查中读出它拒绝哪些参数。如果在这里列出那四个笔记本，
    # 清单也会像先前那十四个 ``PREVIEW_`` 名称的清单一样过时。
    #
    # 这里移除所有带 ``PREVIEW_`` 前缀的名称、笔记本自身的条件检查所拒绝的参数，
    # 以及 ``DEVICE_SCOPED_NAMES``。最后一组仅对声明了 ``DEVICE`` 的条目移除，
    # 因此只会影响专门为设备设置指定模型群体名称的条目。
    # 这对设备相关参数单独处理，不纳入拒绝条件的分析：没有任何笔记本
    # 拒绝 ``DEVICE`` 或 ``POPULATION_NAME``。将 CPU 拟合的模型群体用于正式运行之所以
    # 不合要求，笔记本是通过拒绝发布来表达的，不会为此抛出异常。
    """Return what Papermill should inject, given the tier this run declares.

    A ``PREVIEW_*`` parameter only means anything under the preview tier, and the notebooks
    reject one outright on a canonical run. An override file declares it once and both paths
    read that file: ``tests/generate_intermediates.py`` passes the same entry with
    ``research_preview=False``, so leaving it in fails at request construction instead of
    reducing anything.

    Every ``PREVIEW_``-prefixed key is stripped rather than a named list of them. The list
    form named ``PREVIEW_REDUCTIONS`` alone while ``tests/overrides.yaml`` had grown to
    fourteen distinct ``PREVIEW_`` names, so thirteen were reaching the canonical path
    already - ``PREVIEW_LABELS``, ``PREVIEW_MAX_ALLOCATORS``, ``PREVIEW_MAX_BASELINE_ROWS``,
    ``PREVIEW_MAX_COST_VALUES``, ``PREVIEW_MAX_DIAGNOSTICS``, ``PREVIEW_MAX_PREDICTIONS``,
    ``PREVIEW_MAX_RISK_CONTROLS``, ``PREVIEW_MAX_SAMPLES``, ``PREVIEW_MAX_SOURCE_ROWS``,
    ``PREVIEW_N_EPOCHS``, ``PREVIEW_N_FACTORS``, ``PREVIEW_N_FOLDS`` and
    ``PREVIEW_N_PLACEBO``. A named list is stale as soon as anyone adds a parameter without
    editing it, and nobody had for thirteen of them.

    It was latent rather than live because a leaked parameter only matters to a notebook that
    refuses one: ``cme_futures`` 13 through 17 raise "canonical execution cannot declare
    preview reductions", which is what makes the gap reachable, and they sit above
    ``generate_intermediates.py``'s default ``--through-stage 8``. A higher stage bound, or
    the same guard added to an earlier notebook, reaches it.

    **The prefix narrows the gap and the notebook closes it.** Preview-only-ness is a property
    of the notebook, not of the name. ``MAX_SYMBOLS`` carries no prefix and is a preview-only
    reduction for ``us_equities_panel`` 16 through 19, whose canonical branch refuses it, while
    being a legitimate canonical parameter for 57 other entries - which
    ``test_injected_parameters_keeps_everything_else_on_a_canonical_run`` pins. So it can be
    neither stripped by name nor left in, and no list here can decide it. Only the notebook can,
    and it already does: ``canonically_refused_parameters`` reads the refusal out of the
    notebook's own ``EXECUTION_TIER == "canonical"`` guard. Naming the four here instead would
    have gone stale the same way the fourteen ``PREVIEW_`` names did.

    What is here covers every ``PREVIEW_``-prefixed name, whatever the notebook's own guard
    refuses, and ``DEVICE_SCOPED_NAMES`` - the last only for an entry that declares ``DEVICE``,
    which is what confines them to the entries where the population name exists to carry the
    device. The device pair stays separate rather than folding into the guard read: no notebook
    refuses ``DEVICE`` or ``POPULATION_NAME``, because a canonical run of a CPU-fitted population
    is wrong for a reason the notebook expresses by refusing to publish, not by raising.
    """
    if research_preview:
        return research_preview_parameters(py_path, parameters, output_dir)
    resolved = dict(parameters or {})
    for name in [key for key in resolved if key.startswith("PREVIEW_")]:
        resolved.pop(name)
    for name in canonically_refused_parameters(py_path):
        resolved.pop(name, None)
    if "DEVICE" in resolved:
        for name in DEVICE_SCOPED_NAMES:
            resolved.pop(name, None)
    # 不使用预览层级时，仍然必须使用隔离工作区。这是两个独立的决定，
    # 而这个标志过去把两者混为一谈：取值为 false 时，WORKSPACE 保持笔记本声明的
    # ""，`open_study` 就会沿 `workspace=None` 分支
    # （workspace.py:374）进入 `Study.regenerate`。这条路径直接在生产位置运行：
    # 在维护者的工作树中，case_studies/*/run_log 链接到
    # 共享产物，因此会写入真实的注册表。它还会调用 activate()，为后续所有操作重置
    # ML4T_OUTPUT_DIR。2026-08-24 的实测显示，一次针对
    # fx_pairs 13-16 的测试运行把 13 个正式模型群体、1 个候选集和 269 次回测运行
    # 写入已发布的 fx_pairs 注册表，还将一个尚不完整的群体冻结了。
    #
    # 正式层级搭配工作区，是 `open_study` 的文档字符串列出的第三种组合：在隔离的注册表上以完整规模执行相同的计算，因此不会损坏已发布的注册表。这正是测试读取上游结果的笔记本时所需的配置。测试框架绝不能进入直接在生产位置运行的路径。
    if output_dir is not None and _declares_tier_and_workspace(py_path):
        resolved["WORKSPACE"] = str(output_dir.resolve())
    return resolved or None


def _progress_log_path(py_path: Path) -> Path:
    # 中文说明
    # 本次运行记录各单元格执行进度的位置。
    #
    # 日志由笔记本相对于仓库根目录的路径与进程 ID 共同标识。仅用不含扩展名的文件名
    # 无法唯一标识笔记本：`04_model_based_features`、`12_backtest` 和 `05_evaluation`
    # 这些名称在九个案例研究和章节笔记本中都有使用，而日志文件以
    # "w" 模式打开，因此一个终端窗格曾将另一个窗格的日志截断。2026-08-05，
    # 在 `cs-sp500_options` 执行自己的 `04_model_based_features` 时，观察到日志中
    # 出现了 `params={'GARCH_MIN_OBS': 50, 'MAX_SYMBOLS': 5, ...}`，对应的是 `tests/overrides.yaml` 中的 etfs
    # 条目，由另一个窗格写入。
    #
    # 这很重要，因为 `work/2026-08-05-ci-green/PROTOCOL.md` 指定通过该文件
    # 查看笔记本卡在哪个单元格，“这样比等待异常回溯更快”。
    # 报告另一个作业的笔记本比什么都不报告更糟：
    # 信息有误，却又看似可信。
    #
    # 当两个窗格运行同一个笔记本时，单凭路径无法区分，进程 ID 却可以。
    # `ML4T_OUTPUT_DIR` 也能用于区分，但它不一定已设置，
    # 而进程 ID 始终存在。
    """Where this run writes its cell-level progress.

    Keyed on the notebook's path relative to the repo root, plus the pid. The stem
    alone is not unique: `04_model_based_features`, `12_backtest` and `05_evaluation`
    are shared by all nine case studies and by chapter notebooks, and the file is
    opened with mode "w" - so one pane truncated another's. Observed on 2026-08-05
    while `cs-sp500_options` was executing its own `04_model_based_features`: the log
    held `params={'GARCH_MIN_OBS': 50, 'MAX_SYMBOLS': 5, ...}`, which is the etfs
    entry from `tests/overrides.yaml`, written by a different pane.

    That matters because `work/2026-08-05-ci-green/PROTOCOL.md` names this file as the
    way to see which cell a hanging notebook is on, "which is faster than waiting for
    the traceback". Reporting another job's notebook is worse than reporting nothing:
    it is wrong and plausible at the same time.

    The pid separates two panes running the same notebook, which the path alone does
    not. `ML4T_OUTPUT_DIR` would separate them too, but it is not always set and the
    pid always is.
    """
    try:
        slug = py_path.resolve().relative_to(REPO_ROOT).with_suffix("").as_posix()
    except ValueError:
        slug = py_path.stem
    return Path(f"/tmp/ml4t-pm-{slug.replace('/', '_')}.{os.getpid()}.log")


def run_notebook(
    py_path: Path,
    parameters: dict | None = None,
    timeout: int = 300,
    output_dir: Path | None = None,
    data_dir: Path | None = None,
    extra_env: dict[str, str] | None = None,
    log_path: Path | None = None,
    cwd: Path | None = None,
    kernel_python: str | None = None,
    kernel_launcher: Path | None = None,
    research_preview: bool = False,
) -> dict:
    # 中文说明
    # 通过 Papermill 注入参数并执行笔记本。
    #
    # 这是测试的核心辅助函数，执行以下步骤：
    # 1. 用 Jupytext 将 .py 同步为 .ipynb
    # 2. 使用覆盖后的参数，通过 Papermill 执行笔记本
    # 3. 将每个单元格的执行进度写入 log_path（若已提供）
    # 4. 返回状态和错误信息
    #
    # 参数：
    #     py_path: 笔记本 .py 源文件的路径
    #     parameters: 待注入的参数字典（覆盖参数单元格中的默认值）
    #     timeout: 每个单元格的超时时间，单位为秒
    #     output_dir: ML4T_OUTPUT_DIR 指向的目录（将保存操作重定向到临时目录）
    #     data_dir: ML4T_DATA_PATH 指向的目录（测试数据所在位置）
    #     extra_env: 执行笔记本时使用的额外环境变量
    #     log_path: 进度日志文件的路径（以追加方式写入）
    #     kernel_python: 执行笔记本所用的解释器，适用于笔记本需要在
    #         运行 pytest 的环境之外执行的情况
    #     kernel_launcher: 该解释器可选的启动脚本
    #     research_preview: 为已迁移的 Study 笔记本注入预览执行层级和工作区
    #
    # 返回值：
    #     字典，包含以下键：status（"ok" 或 "error"）、error（失败时为 str）、
    #     duration_s（float）、n_cells（int）
    """Execute a notebook via Papermill with parameter injection.

    This is the core test helper. It:
    1. Syncs .py -> .ipynb via Jupytext
    2. Executes via Papermill with parameter overrides
    3. Logs per-cell progress to log_path (if provided)
    4. Returns status and error info

    Args:
        py_path: Path to the .py notebook source
        parameters: Dict of parameters to inject (overrides defaults in parameters cell)
        timeout: Per-cell timeout in seconds
        output_dir: Directory for ML4T_OUTPUT_DIR (redirects saves to temp)
        data_dir: Directory for ML4T_DATA_PATH (test data location)
        extra_env: Additional environment variables for notebook execution
        log_path: Path to progress log file (appended to)
        kernel_python: Interpreter to execute with, when the notebook needs an
            environment other than the one running pytest
        kernel_launcher: Optional launcher script for that interpreter
        research_preview: Inject preview tier and workspace for migrated Study notebooks

    Returns:
        Dict with keys: status ("ok" or "error"), error (str if failed),
        duration_s (float), n_cells (int)
    """
    import time

    import papermill as pm

    start = time.time()
    nb_name = py_path.stem
    parameters = injected_parameters(
        py_path, parameters, output_dir, research_preview=research_preview
    )

    def _log(msg: str) -> None:
        if log_path:
            with open(log_path, "a") as f:
                f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
                f.flush()

    _log(f"START {nb_name} (timeout={timeout}s)")

    # 同步到临时 .ipynb 文件（绝不会覆盖原有的 .ipynb 文件）
    tmp_ipynb: Path | None = None
    try:
        tmp_ipynb = sync_notebook(py_path)
    except (RuntimeError, FileNotFoundError) as e:
        _log(f"SYNC_FAIL {nb_name}: {e}")
        return {
            "status": "error",
            "error": f"Jupytext sync failed: {e}",
            "duration_s": time.time() - start,
            "n_cells": 0,
        }

    ipynb_path = tmp_ipynb

    # 执行后笔记本的输出路径
    executed_path = py_path.parent / f"_executed_{py_path.stem}.ipynb"

    # 设置环境。Papermill 的 execute_notebook 继承 os.environ，
    # 因此这里临时设置环境变量，并在执行结束后恢复原值。
    saved_env = {}
    env_vars = {
        "MPLBACKEND": "Agg",
        "PLOTLY_RENDERER": "json",
        # 标明当前运行的笔记本。papermill 注入的内容都不会传到内核，因此以前
        # 打开研究时，如果没有显式传入 `entry_point`，就无法确定是哪个笔记本打开了它，
        # 该研究登记的每条训练运行记录在这一列写入的都是 NULL。只有启动器知道
        # 笔记本名称，因此由它提供名称，再由 `research/workspace._resolve_entry_point` 读取。
        # 显式传入的参数仍然优先。
        "ML4T_ENTRY_POINT": nb_name,
        **KERNEL_THREAD_CAPS,
    }
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        env_vars["ML4T_OUTPUT_DIR"] = str(output_dir)
    if data_dir:
        env_vars["ML4T_DATA_PATH"] = str(data_dir)
    if extra_env:
        env_vars.update({key: str(value) for key, value in extra_env.items()})

    # PYTHONPATH 包含仓库根目录以便导入 utils，也包含笔记本所在目录以便导入同目录下的模块
    existing = os.environ.get("PYTHONPATH", "")
    nb_dir = str(py_path.parent.resolve())
    env_vars["PYTHONPATH"] = (
        f"{REPO_ROOT}:{nb_dir}:{existing}" if existing else f"{REPO_ROOT}:{nb_dir}"
    )

    # 确保优先找到 torch 自带的 CUDA 库，再查找系统库。
    # 系统的 libcudart.so.12 可能版本过旧，缺少 torch 自带版本提供的符号，
    # 例如 cudaGetDriverEntryPointByVersion。
    # 用 find_spec 定位这些库，无需导入 torch：本进程只需要
    # 库路径，而为了读取路径而执行该包，会让每个工作进程占用 502 MB
    # 常驻内存（#558）。两种方式得到的字符串完全相同。
    try:
        torch_spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        torch_spec = None
    if torch_spec is not None and torch_spec.origin:
        torch_root = Path(torch_spec.origin).parent
        nvidia_libs = list((torch_root.parent / "nvidia").glob("*/lib"))
        cuda_paths = [str(torch_root / "lib")] + [str(p) for p in nvidia_libs]
        existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
        env_vars["LD_LIBRARY_PATH"] = ":".join(cuda_paths + [existing_ld])

    # 如果笔记本的依赖位于独立的 venv 中，就使用专属的 kernelspec 运行。
    # 该配置写入临时的 JUPYTER_PATH，不会改动任何全局设置。
    kernel_name = "python3"
    kernel_root: Path | None = None
    if kernel_python:
        kernel_name, kernel_root = register_kernelspec(kernel_python, kernel_launcher)
        env_vars["JUPYTER_PATH"] = str(kernel_root)

    remove_vars = ["TEST", "QUICK_TEST"]
    if extra_env:
        for key in extra_env:
            if key in remove_vars:
                remove_vars.remove(key)

    # 应用环境变量更改
    for key, value in env_vars.items():
        saved_env[key] = os.environ.get(key)
        os.environ[key] = value
    for key in remove_vars:
        saved_env[key] = os.environ.pop(key, None)

    # 始终记录单元格级别的进度，便于查看。由于
    # request_save_on_cell_execute=True，每执行完一个单元格，就会更新执行结果笔记本。
    # 单元格执行完毕后更新。可用以下命令监控：watch -n5 'python -c "import json; ..."'
    progress_log = _progress_log_path(py_path)
    n_cells = 0
    try:
        with open(progress_log, "w") as pf:
            pf.write(f"START {nb_name} timeout={timeout}s params={parameters}\n")

        pm.execute_notebook(
            str(ipynb_path),
            str(executed_path),
            parameters=parameters or {},
            cwd=str(cwd or REPO_ROOT),
            kernel_name=kernel_name,
            execution_timeout=timeout,
            request_save_on_cell_execute=True,
            progress_bar=False,
            log_output=True,
        )
        # 统计执行后的笔记本中的代码单元格数量
        try:
            import nbformat

            nb = nbformat.read(str(executed_path), as_version=4)
            n_cells = len([c for c in nb.cells if c.cell_type == "code"])
        except Exception:
            pass

        elapsed = time.time() - start
        msg = f"OK    {nb_name} ({elapsed:.1f}s, {n_cells} cells)"
        _log(msg)
        with open(progress_log, "a") as pf:
            pf.write(f"{msg}\n")
        return {"status": "ok", "error": None, "duration_s": elapsed, "n_cells": n_cells}
    except pm.PapermillExecutionError as e:
        elapsed = time.time() - start
        msg = f"FAIL  {nb_name} cell {e.cell_index} ({e.ename}): {e.evalue} ({elapsed:.1f}s)"
        _log(msg)
        with open(progress_log, "a") as pf:
            pf.write(f"{msg}\n")
        return {
            "status": "error",
            "error": f"Cell {e.cell_index} ({e.ename}): {e.evalue}",
            "duration_s": elapsed,
            "n_cells": e.cell_index,
        }
    except Exception as e:
        elapsed = time.time() - start
        _log(f"FAIL  {nb_name}: {e} ({elapsed:.1f}s)")
        return {"status": "error", "error": str(e), "duration_s": elapsed, "n_cells": 0}
    finally:
        # 恢复环境变量
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        # 清理临时输入笔记本
        if tmp_ipynb is not None and tmp_ipynb.exists():
            tmp_ipynb.unlink()
        # 清理执行后的笔记本
        if executed_path.exists():
            executed_path.unlink()
        # 清理临时 kernelspec
        if kernel_root is not None:
            shutil.rmtree(kernel_root, ignore_errors=True)


def collect_chapter_notebooks(repo_root: Path, chapter_range: range) -> list[Path]:
    # 中文说明
    # 从各章目录中收集所有教学笔记本。
    #
    # 注意：审阅用仓库采用扁平布局，笔记本直接位于
    # 各章目录中（例如 05_synthetic_data/01_timegan.py），
    # 不在 code/ 子目录中。
    #
    # 参数：
    #     repo_root: 仓库根目录的路径
    #     chapter_range: 要纳入的章节编号范围
    #
    # 返回值：
    #     排序后的 .py 笔记本路径列表
    """Collect all teaching notebooks from chapter directories.

    NOTE: Review repo has flat layout — notebooks live directly in
    chapter directories (e.g., 05_synthetic_data/01_timegan.py),
    NOT in code/ subdirectories.

    Args:
        repo_root: Repository root path
        chapter_range: Range of chapter numbers to include

    Returns:
        Sorted list of .py notebook paths
    """
    notebooks = []
    for chapter_dir in sorted(repo_root.glob("[0-9][0-9]_*")):
        if not chapter_dir.is_dir():
            continue

        # 从目录名中提取章节编号
        try:
            ch_num = int(chapter_dir.name[:2])
        except ValueError:
            continue

        if ch_num not in chapter_range:
            continue

        # 审阅用仓库：笔记本直接位于章节目录中
        for notebook in sorted(chapter_dir.glob("*.py")):
            # 跳过非笔记本文件，用 startswith 检查前缀以避免误判
            # （例如，"test_" 不应匹配 "backtest_"）
            if any(
                notebook.name.startswith(prefix)
                for prefix in [
                    "test_",
                    "conftest",
                    "extract_book_figures",
                    "export_figures",
                    "batch_",
                ]
            ) or any(x in notebook.name for x in ["__pycache__", "__init__"]):
                continue

            # 跳过归档、草稿和预留目录
            if any(
                x in str(notebook)
                for x in ["_archive", "archived", "drafts", "inventory", "_reserved"]
            ):
                continue

            # 跳过辅助文件和工具文件（文件名以 _ 开头）
            if notebook.name.startswith("_"):
                continue

            if not notebook.name[0].isdigit() and not notebook.with_suffix(".ipynb").exists():
                continue

            notebooks.append(notebook)

    return notebooks


# ---------------------------------------------------------------------------
# 一个覆盖配置条目可声明一次或多次参数化运行
# ---------------------------------------------------------------------------


class Invocation(NamedTuple):
    # 中文说明
    # 单个笔记本的一次参数化运行。
    #
    # 如果条目只声明一次未命名的运行，``id`` 就是 ``None``。引入此语法之前的
    # 所有条目都属于这种情况。其他情况下，``id`` 是一个简短的标签。它会成为
    # pytest 测试 ID 的一部分，因此失败报告既能指出是哪个笔记本，
    # 也能指出具体是哪次运行失败。
    """One parameterised execution of one notebook.

    ``id`` is ``None`` for an entry that declares a single unnamed run, which is
    every entry that predates this grammar, and a short label otherwise. It ends up
    in the pytest test id, so a failure names which run failed rather than only
    which notebook.
    """

    id: str | None
    parameters: dict


def invocations_for(entry: dict, *, key: str = "<entry>") -> list[Invocation]:
    # 中文说明
    # 覆盖配置条目要求执行的各次参数化运行。
    #
    # 条目有两种形式。常见形式是用单个 `parameters` 映射声明一次运行，
    # 此前这个文件只能表达这种形式::
    #
    #     case_studies/etfs/06_linear:
    #       parameters: {MAX_FOLDS: 2}
    #
    # 另一种形式是 `invocations`，用列表为同一个笔记本的多次运行分别命名::
    #
    #     case_studies/etfs/14_backtest:
    #       invocations:
    #         - id: fwd_ret_5d
    #           parameters: {LABEL: fwd_ret_5d}
    #         - id: fwd_ret_21d
    #           parameters: {LABEL: fwd_ret_21d}
    #
    # 引入这种形式，是因为有三个案例研究通过参数接收标签，而且各自声明了多个标签：
    # `etfs` 有两个，`us_firm_characteristics` 有三个，
    # `sp500_equity_option_analytics` 有五个，而运行器原先只能将每个笔记本
    # 执行一次。一条测试链如果只测试五个标签中的一个，就无法验证
    # 其余四个是否符合要求，而这些案例研究必须满足的条件是
    # “每个声明的标签都有可用于排名的验证集回测结果”。
    #
    # **遇到无法识别的条目格式时，抛出异常，
    # 不返回看似合理的结果。** 使用此函数的检查过去会按
    # `isinstance(entry.get("parameters"), dict)` 筛选条目，因此以其他任何
    # 格式编写的条目都会被悄然排除，连失败都不会报告。
    # 从结果看，被漏过的条目与通过检查的条目没有区别。之所以统一使用
    # 这个函数，而不让各调用方自行读取配置键，就是为了让格式错误明确报出来。
    """Every parameterised run an overrides entry asks for.

    Two shapes. The common one is a single `parameters` mapping, which is one run and
    the whole of what this file expressed before::

        case_studies/etfs/06_linear:
          parameters: {MAX_FOLDS: 2}

    The other is `invocations`, a list naming several runs of one notebook::

        case_studies/etfs/14_backtest:
          invocations:
            - id: fwd_ret_5d
              parameters: {LABEL: fwd_ret_5d}
            - id: fwd_ret_21d
              parameters: {LABEL: fwd_ret_21d}

    which exists because three case studies take their label as a parameter and
    declare several - `etfs` two, `us_firm_characteristics` three,
    `sp500_equity_option_analytics` five - while the runner could only execute a
    notebook once. A chain that exercises one label of five asserts nothing about
    the other four, and "every declared label carries rankable validation backtests"
    is a condition those case studies have to meet.

    **Raises rather than returning something plausible for a shape it does not
    recognise.** The check this feeds used to filter on
    `isinstance(entry.get("parameters"), dict)`, so an entry written in any other
    shape was silently dropped from it - not failed, dropped - and a dropped entry is
    indistinguishable from a passing one. Refusing loudly is the point of the
    function existing rather than each caller reading the key itself.
    """
    if not isinstance(entry, dict):
        raise TypeError(f"{key}: an overrides entry must be a mapping, got {type(entry).__name__}")

    declared = entry.get("invocations")
    parameters = entry.get("parameters")

    if declared is None:
        if parameters is None:
            return [Invocation(None, {})]
        if not isinstance(parameters, dict):
            raise TypeError(
                f"{key}: `parameters` must be a mapping of names to values, got "
                f"{type(parameters).__name__}. Several runs of one notebook are declared "
                f"under `invocations`, not by making this a list."
            )
        return [Invocation(None, parameters)]

    if parameters is not None:
        raise ValueError(
            f"{key}: declares both `parameters` and `invocations`. Everything a run needs "
            f"goes in its own entry under `invocations`, so that what each run was given is "
            f"readable in one place."
        )
    if not isinstance(declared, list) or not declared:
        raise TypeError(f"{key}: `invocations` must be a non-empty list, got {declared!r}")

    seen: list[str] = []
    out: list[Invocation] = []
    for position, item in enumerate(declared):
        where = f"{key}: invocations[{position}]"
        if not isinstance(item, dict):
            raise TypeError(f"{where}: must be a mapping with `id` and `parameters`")
        unknown = set(item) - {"id", "parameters"}
        if unknown:
            raise ValueError(
                f"{where}: unknown key(s) {sorted(unknown)}. An invocation carries only its "
                f"`id` and its `parameters`; anything that applies to every run of the "
                f"notebook - timeout, skip, requires_stage - belongs on the entry."
            )
        run_id = item.get("id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError(f"{where}: needs a non-empty string `id`; it names the run in CI")
        if run_id in seen:
            raise ValueError(f"{where}: duplicate id {run_id!r}; ids identify a run in a failure")
        run_parameters = item.get("parameters")
        if run_parameters is None:
            run_parameters = {}
        if not isinstance(run_parameters, dict):
            raise TypeError(f"{where}: `parameters` must be a mapping, got {run_parameters!r}")
        seen.append(run_id)
        out.append(Invocation(run_id, run_parameters))
    return out


def sole_invocation(entry: dict, *, key: str = "<entry>") -> Invocation:
    # 中文说明
    # 返回条目声明的唯一一次运行，供只能执行一次的调用方使用。
    #
    # 如果条目声明了多次运行，就抛出异常。若悄悄执行第一项，
    # 报告就会显示笔记本使用一组无人选定的参数接受了测试。
    """The one run this entry declares, for a caller that can only execute one.

    Raises when the entry declares several rather than quietly running the first,
    which would report a notebook as exercised on a parameter set nobody chose.
    """
    runs = invocations_for(entry, key=key)
    if len(runs) > 1:
        raise ValueError(
            f"{key}: declares {len(runs)} invocations ({', '.join(r.id or '?' for r in runs)}), "
            f"and this caller executes a notebook once. Teach it to iterate "
            f"`invocations_for` rather than picking one."
        )
    return runs[0]


def declares_parameters(entry: dict, *, key: str = "<entry>") -> bool:
    # 中文说明
    # 此笔记本是否至少有一次运行传入了参数。
    """Whether any run of this notebook is given parameters at all."""
    return any(run.parameters for run in invocations_for(entry, key=key))


def unreachable_declared_parameters(
    overrides: dict, *, research_preview: bool
) -> dict[str, dict[str, str]]:
    # 中文说明
    # 汇总各次运行中所有已声明但 papermill 无法注入的参数名。
    #
    # 只声明一次运行的条目以 `<notebook>` 为键，声明多次运行的条目则以
    # `<notebook>[<id>]` 标识其中的每次运行，因此失败报告能定位到具体运行。
    # 如果 `invocations_for` 无法识别某个条目的格式，异常就会从这里向外传递，
    # 该条目不会被跳过。若遍历时悄悄漏掉一个条目，返回的空字典就与
    # 实际检查过该条目且未发现问题时完全相同。
    """Every declared parameter name papermill cannot inject, over every invocation.

    Keyed by `<notebook>` for a single-run entry and `<notebook>[<id>]` for one run of
    several, so the failure names the run rather than only the notebook. Entries whose
    shape `invocations_for` does not recognise raise out of here rather than being
    skipped: a sweep that silently omits an entry reports the same empty dict as one
    that checked it and found nothing wrong.
    """
    unreachable: dict[str, dict[str, str]] = {}
    for key, entry in overrides.items():
        if not isinstance(entry, dict):
            continue
        for run in invocations_for(entry, key=key):
            if not run.parameters:
                continue
            unusable = unusable_parameters(
                REPO_ROOT / f"{key}.py", run.parameters, research_preview=research_preview
            )
            if unusable:
                unreachable[key if run.id is None else f"{key}[{run.id}]"] = unusable
    return unreachable
