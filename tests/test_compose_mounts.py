# 中文说明
# 阶段 2a — 确定性的 Compose 挂载约定（防止 #361 回归）。
#
# 容器内下载免费数据的缺陷（#361）源于 ``docker-compose.yml``
# 以**只读**模式（``:ro``）挂载了读者的数据目录，因此每个下载程序
# 一尝试写入 ``/data``，就会报错
# ``Read-only file system``。容器功能冒烟测试（阶段 2b，``container-smoke.yml``）
# 能端到端地检出这个问题，但每个 PR 都完整拉取 12 GB 的镜像，开销太大。
#
# 此测试只需几毫秒就能以静态方式验证这项修复所依赖的确切 Compose 约定，
# 即数据卷可写，且 ``ML4T_DATA_PATH`` 指向该挂载点。
# 只需解析 Compose 文件，无需 Docker 或网络。如果有人把
# 挂载模式改回 ``:ro``，或让 ``ML4T_DATA_PATH`` 指向别处，测试就会在引入改动的 PR 中
# 失败，无需等到几周后才在读者的终端里发现问题。
"""Phase 2a — deterministic compose-mount contract (regression-lock for #361).

The in-container free-data download bug (#361) was that ``docker-compose.yml``
mounted the reader's data directory **read-only** (``:ro``), so every downloader
failed with ``Read-only file system`` the moment it tried to write to
``/data``. The functional container smoke (Phase 2b, ``container-smoke.yml``)
catches that end-to-end, but a full 12 GB image pull is too heavy to run per PR.

This test pins the exact compose contract behind that fix, statically, in
milliseconds: the data volume is writable and ``ML4T_DATA_PATH`` points at the
mount. No Docker, no network — just parse the compose file. If someone flips the
mount back to ``:ro`` or repoints ``ML4T_DATA_PATH``, this fails on the PR that
does it, not weeks later in a reader's terminal.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"

# 读者实际运行下载流程所用的服务。仅用于基准测试或数据库的
# 服务不挂载 /data 用于写入，因此不在此测试范围内。
_WRITE_SERVICES = ("ml4t", "ml4t-gpu")


def _load_compose() -> dict:
    # SafeLoader 会解析 YAML 锚点、别名和 ``<<`` 合并键，因此每个
    # 服务字典都已包含从 ``x-common`` 合并而来的卷和环境变量配置。
    return yaml.safe_load(COMPOSE_FILE.read_text())


# 匹配容器内的目标路径 ``/data``，其后可以附带挂载模式。匹配锚定在字符串末尾，
# 这样即使像 ``${ML4T_DATA_PATH:-./data}`` 这样的源路径插值表达式本身
# 包含 ``:``，也不会被误认为目标路径或挂载模式。
_DATA_MOUNT_RE = re.compile(r":(?P<target>/data)(?::(?P<mode>[a-zA-Z]+))?$")


def _data_mounts(service: dict) -> list[tuple[str, str]]:
    # 中文说明
    # 为容器内目标路径为 ``/data`` 的每个挂载项返回 ``(volume_string, mode)``。
    #
    # 如果挂载项未显式指定 rw/ro 后缀，``mode`` 就是 ``""``。
    """``(volume_string, mode)`` for every mount whose container target is ``/data``.

    ``mode`` is ``""`` when the entry omits an explicit rw/ro suffix.
    """
    mounts = []
    for vol in service.get("volumes", []):
        if not isinstance(vol, str):
            continue  # 这里的 /data 挂载不使用长格式
        m = _DATA_MOUNT_RE.search(vol)
        if m:
            mounts.append((vol, m.group("mode") or ""))
    return mounts


def test_compose_file_exists():
    assert COMPOSE_FILE.exists(), f"missing {COMPOSE_FILE}"


@pytest.mark.parametrize("service_name", _WRITE_SERVICES)
def test_data_mount_is_writable(service_name):
    # 中文说明
    # 读者的 /data 挂载必须可读写（#361 的修复）。
    """The reader's /data mount must be read-write (the #361 fix)."""
    compose = _load_compose()
    service = compose["services"][service_name]
    mounts = _data_mounts(service)
    assert mounts, f"{service_name}: no /data volume mount found"
    for vol, mode in mounts:
        assert mode != "ro", (
            f"{service_name}: /data is mounted read-only ('{vol}') — this is the "
            f"#361 bug; the in-container download workflow cannot write to /data"
        )
        assert mode == "rw", (
            f"{service_name}: /data mount '{vol}' must be explicitly ':rw' so the "
            f"download workflow can populate it"
        )


@pytest.mark.parametrize("service_name", _WRITE_SERVICES)
def test_data_path_env_points_at_mount(service_name):
    # 中文说明
    # 容器内的 ML4T_DATA_PATH 必须指向挂载目标 /data。
    #
    # 每个下载程序都根据 ML4T_DATA_PATH 确定输出根目录。如果该路径与
    # 可写挂载点不同，文件就会写到宿主机无法通过该挂载点看到的位置
    # （与 ETF 数据写错目录属同一类缺陷）。
    """ML4T_DATA_PATH inside the container must be the /data mount target.

    Every downloader resolves its output root from ML4T_DATA_PATH; if it doesn't
    equal the writable mount, files land somewhere the host mount can't see
    (the ETF wrong-dir class of bug).
    """
    compose = _load_compose()
    env = compose["services"][service_name].get("environment", [])
    # 在这个 Compose 文件中，environment 是由 "KEY=VALUE" 字符串组成的列表。
    env_map = {}
    for item in env:
        if isinstance(item, str) and "=" in item:
            key, _, value = item.partition("=")
            env_map[key] = value
    assert env_map.get("ML4T_DATA_PATH") == "/data", (
        f"{service_name}: ML4T_DATA_PATH is {env_map.get('ML4T_DATA_PATH')!r}, "
        f"expected '/data' (the writable mount target)"
    )


def test_no_service_mounts_data_readonly():
    # 中文说明
    # 防御性检查，确保所有服务都不会重新以只读模式挂载 /data。
    """Defensive: no service anywhere reintroduces a read-only /data mount."""
    compose = _load_compose()
    offenders = []
    for name, service in compose.get("services", {}).items():
        if not isinstance(service, dict):
            continue
        for vol, mode in _data_mounts(service):
            if mode == "ro":
                offenders.append(f"{name} -> {vol}")
    assert not offenders, f"read-only /data mount(s) found: {offenders}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
