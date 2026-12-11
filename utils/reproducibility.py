# 中文说明
# 一次调用即可初始化随机种子，使笔记本的运行结果可复现。
#
# 凡是会产生随机输出的笔记本，都应在开头调用 ``set_global_seeds()``，
# 位置在导入模块之后、首次计算之前。即使蒙特卡洛演示*希望*每次运行的结果有所不同，
# 也应调用该函数，并在参数单元格中声明种子，
# 以便读者可以显式修改它。
"""One-call seed initialization for reproducible notebook runs.

Notebooks that produce any random output should call ``set_global_seeds()``
in their preamble, between imports and the first computation. Monte Carlo
demos that *want* per-run variability should still call it, with the seed
declared in their parameters cell so readers can change it explicitly.
"""

from __future__ import annotations

import os
import random


def set_global_seeds(seed: int = 42) -> None:
    # 中文说明
    # 为 Python 的 ``random`` 模块、NumPy、Torch (CPU+CUDA) 和 ``PYTHONHASHSEED`` 设置种子。
    #
    # 对于 Polars 和 pandas 中需要种子的操作，可以在每次调用时传入种子
    # （例如 ``df.sample(seed=seed)``）。Polars 没有可设置的全局种子。
    # Scikit-learn 的估计器允许为每个实例单独设置 ``random_state=``。
    #
    # 该函数返回 ``None`` 而非种子值。这样，在笔记本开头单独调用
    # ``set_global_seeds(SEED)`` 时，就不会多显示一条
    # 值为 ``42`` 的 execute_result。如果要向读者显示种子值，
    # 应显式调用 ``print(SEED)``。
    #
    # 在 ``os.environ`` 中设置 ``PYTHONHASHSEED``，可供调用后创建的子进程使用。
    # 此设置对当前运行的解释器的哈希随机化**没有影响**
    # （解释器仅在启动时读取一次该值）。要使哈希结果从始至终保持确定，
    # 必须在启动内核前就在环境中设置好
    # ``PYTHONHASHSEED=<seed>``。
    """Seed Python ``random``, NumPy, Torch (CPU+CUDA), and ``PYTHONHASHSEED``.

    Polars and pandas operations that need a seed accept it per-call
    (e.g. ``df.sample(seed=seed)``) — there is no global polars seed to set.
    Scikit-learn estimators take ``random_state=`` per-instance.

    Returns ``None`` rather than the seed so that a bare
    ``set_global_seeds(SEED)`` in a notebook preamble does not render a
    spurious ``42`` execute_result. Notebooks that want to echo the seed back
    to the reader should ``print(SEED)`` explicitly.

    ``PYTHONHASHSEED`` is set on ``os.environ`` for the benefit of subprocesses
    spawned after the call; it has **no effect** on hash randomization in the
    currently running interpreter (that value is read once at startup). For
    end-to-end hash determinism the kernel must be launched with
    ``PYTHONHASHSEED=<seed>`` already set in the environment.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    import numpy as np

    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
