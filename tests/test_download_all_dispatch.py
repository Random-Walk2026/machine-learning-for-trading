# 中文说明
# ``data/download_all.py`` 的调度逻辑测试。
#
# 这些测试运行真实的 ``main()`` 控制流程，只把负责访问网络的函数
# （``run_download_script``，它通过 shell 调用各个下载器）替换为
# 调用记录器。测试不启动子进程，也不访问网络。它们验证各模式分别调度哪些数据集的下载，
# 正是这层逻辑在修复 #361 时悄然失效：
#
# - ``--free-only`` 必须跳过需要 API 密钥的数据集（宏观经济/外汇），但保留核心数据集 +
#   因子 + 公司特征的下载；
# - ``--skip-firm-characteristics`` 必须跳过 1.5 GB 的学术数据下载；
# - 必须*直接*调用公司特征下载脚本（不带 ``--convert``，此前该选项
#   会尝试转换根本没有下载过的数据）；
# - 调用每个脚本时都必须传入所选的 ``--data-path``。
"""Dispatch-logic tests for ``data/download_all.py``.

These run the real ``main()`` control flow with the network boundary
(``run_download_script``, which shells out to each downloader) replaced by a
recorder. No subprocesses, no network. They pin which datasets each mode
dispatches — the layer that silently broke in the #361 fixes:

- ``--free-only`` must skip the API-key datasets (macro/FX) but keep the core +
  factor + firm-char downloads;
- ``--skip-firm-characteristics`` must omit the 1.5 GB academic pull;
- firm characteristics must be invoked *plainly* (no ``--convert``, which used
  to run a conversion over data that had never been downloaded);
- every dispatched script must carry the selected ``--data-path``.
"""

from __future__ import annotations

import sys

import pytest

import data.download_all as da


@pytest.fixture
def recorder(monkeypatch, tmp_path):
    # 中文说明
    # 用调用记录器替换 run_download_script，并禁用 dotenv。
    """Replace run_download_script with a call recorder; neutralise dotenv."""
    calls: list[tuple[str, list]] = []

    def _record(script_name, extra_args=None):
        calls.append((script_name, list(extra_args or [])))
        return True

    monkeypatch.setattr(da, "run_download_script", _record)
    monkeypatch.setattr(da, "load_dotenv", lambda *a, **k: None)
    return calls


def _run(monkeypatch, tmp_path, *cli):
    monkeypatch.setattr(sys, "argv", ["download_all.py", "--data-path", str(tmp_path), *cli])
    da.main()


def _names(calls):
    return {name for name, _ in calls}


def test_free_only_dispatches_core_and_factors(recorder, monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, "--free-only")
    names = _names(recorder)
    # 核心案例研究数据集 + 免费因子 + 公司特征
    assert {
        "etfs.py",
        "crypto.py",
        "prediction_markets.py",
        "cot.py",
        "ff_factors.py",
        "aqr_factors.py",
        "firm_characteristics.py",
    } <= names
    # 仅免费模式绝不能调度需要 API 密钥的数据集、付费数据集或大型数据集的下载
    assert "macro.py" not in names
    assert "fx_pairs.py" not in names
    assert "us_equities.py" not in names


def test_skip_firm_characteristics(recorder, monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, "--free-only", "--skip-firm-characteristics")
    assert "firm_characteristics.py" not in _names(recorder)
    # 其余免费数据集的下载仍会运行
    assert "etfs.py" in _names(recorder)


def test_firm_characteristics_invoked_without_convert(recorder, monkeypatch, tmp_path):
    # 中文说明
    # 必须直接下载公司特征数据，绝不能只传 ``--convert``。
    """firm-char must download plainly — never with ``--convert`` alone."""
    _run(monkeypatch, tmp_path, "--free-only")
    fc = [args for name, args in recorder if name == "firm_characteristics.py"]
    assert len(fc) == 1
    assert "--convert" not in fc[0]
    assert "--data-path" in fc[0]


def test_core_mode_adds_api_key_datasets(recorder, monkeypatch, tmp_path):
    # 中文说明
    # 默认（核心）模式还会调度需要免费 API 密钥的数据集的下载。
    """Default (core) mode also dispatches the free-API-key datasets."""
    _run(monkeypatch, tmp_path)  # 不带 --free-only
    names = _names(recorder)
    assert "macro.py" in names
    assert "fx_pairs.py" in names
    # 但仍跳过历史股票数据，因为这些数据只在下载全部数据集时获取（原注释以 --all-only 表示这个条件）。
    assert "us_equities.py" not in names


def test_every_dispatch_carries_selected_data_path(recorder, monkeypatch, tmp_path):
    # 中文说明
    # 必须向每个被调用的脚本明确传入数据根目录。
    """No dispatched script may be left to guess the data root."""
    _run(monkeypatch, tmp_path, "--free-only")
    for name, args in recorder:
        assert str(tmp_path) in args, f"{name} did not receive the data path: {args}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
