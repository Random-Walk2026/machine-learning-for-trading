# 中文说明
# `chain_worker_pool` 必须在不改变当前进程的前提下配置采样器的工作进程。
#
# 之所以需要这个辅助函数，是因为 `threadpoolctl` 无法控制 `pm.sample(cores=...)` 的采样链工作进程。
# 这些进程是由 multiprocessing 的 forkserver 启动的全新解释器，
# 在导入 numpy 时根据环境变量确定线程池大小。在一次 sp500_options 随机波动率模型拟合中，
# 未做任何设置时，整个进程树的线程数峰值为 113，
# 用 `threadpool_limits` 包住采样器时为 115，使用这个辅助函数时为 41。
#
# 下面的用例检验的是容易悄然出错的环节。如果这些环境变量的设置在退出代码块后仍然生效，
# 笔记本中后续的每次拟合也都会以单线程运行，包括 `04_model_based_features` 耗时最多的
# GARCH 滚动拟合，而且不会有任何提示。
"""`chain_worker_pool` must configure sampler workers without changing this process.

The helper exists because `threadpoolctl` cannot reach a `pm.sample(cores=...)` chain
worker: those are fresh interpreters started through multiprocessing's forkserver, and
they size their pools from the environment when they import numpy. Measured on an
sp500_options SV fit, peak threads across the process tree were 113 with nothing set,
115 with `threadpool_limits` wrapped around the sampler, and 41 with this.

What the cases below hold is the part that fails silently. If the variables leak past the
block, every later fit in the notebook runs single-threaded too - the GARCH walk that
`04_model_based_features` spends most of its time in - and nothing reports it.
"""

import os

import pytest

from case_studies.utils.temporal import chain_worker_pool

POOL_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def test_every_pool_variable_is_set_inside_the_block() -> None:
    with chain_worker_pool(1):
        assert [os.environ[name] for name in POOL_VARS] == ["1", "1", "1"]


def test_a_variable_absent_before_is_absent_again_after(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in POOL_VARS:
        monkeypatch.delenv(name, raising=False)
    with chain_worker_pool(2):
        assert os.environ["OMP_NUM_THREADS"] == "2"
    assert [name for name in POOL_VARS if name in os.environ] == []


def test_a_value_set_before_is_restored_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "6")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    with chain_worker_pool(1):
        pass
    assert os.environ["OMP_NUM_THREADS"] == "6"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "6"
    assert "MKL_NUM_THREADS" not in os.environ


def test_the_block_restores_even_when_the_sampler_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    with pytest.raises(RuntimeError, match="sampler failed"), chain_worker_pool(1):
        raise RuntimeError("sampler failed")
    assert os.environ["OMP_NUM_THREADS"] == "6"


@pytest.mark.parametrize("n_threads", [0, -1])
def test_a_pool_smaller_than_one_thread_is_refused(n_threads: int) -> None:
    with pytest.raises(ValueError, match="at least one thread"), chain_worker_pool(n_threads):
        pass
