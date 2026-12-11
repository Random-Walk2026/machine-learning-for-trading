# 中文说明
# Compose 发布的每个端口都必须仅绑定到回环地址。
#
# Docker 的 ``"8888:8888"`` 简写形式会在 **0.0.0.0** 上发布端口，即监听所有接口，
# 访问范围并不限于读者本机。由于 Jupyter 运行时不要求令牌，代码仓库
# 以 ``:rw`` 模式绑定挂载，且已加载 ``.env``，读者只要运行文档中的第一条
# 命令（``docker compose up ml4t``），同一局域网上的任何人就都能获得无需身份验证的远程 shell，
# 无论是在办公室、咖啡馆、酒店还是校园。基准测试所用的数据库也有同样的问题，
# 因为它们随附的凭据都是默认值或空值。
#
# 修复办法是显式指定宿主机 IP，即 ``"127.0.0.1:8888:8888"``。只要改动一个字符类，
# 这项修复就可能悄然失效，而代码审查也看不出这种回退，因此在这里用测试固定这项要求：
# 解析 Compose 文件，断言每个发布的端口都显式指定了宿主机的回环 IP。
# 无需 Docker 或网络，几毫秒即可完成。
#
# 容器间的流量（如 benchmark -> clickhouse）通过服务名在
# Compose 网络上传输，不使用发布的端口，因此
# 不受宿主机 IP 的影响。
"""Every published compose port must bind to loopback only.

Docker's ``"8888:8888"`` short form publishes on **0.0.0.0** - every interface,
not just the reader's machine. With Jupyter running token-less, the repo
bind-mounted ``:rw`` and ``.env`` loaded, that made a reader's first documented
command (``docker compose up ml4t``) an unauthenticated remote shell for anyone
on their LAN: office, cafe, hotel, campus. The same applies to the benchmark
databases, which all ship default or empty credentials.

The fix is the explicit host IP - ``"127.0.0.1:8888:8888"``. It is one character
class away from being silently reverted, and a revert is invisible in review, so
pin it here: parse the compose file, assert every published port names a loopback
host IP. No Docker, no network, milliseconds.

Container-to-container traffic (benchmark -> clickhouse et al.) goes over the
compose network by service name and does not use published ports, so it is
unaffected by the host IP.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"

_LOOPBACK = ("127.0.0.1", "::1")


def _load_compose() -> dict:
    return yaml.safe_load(COMPOSE_FILE.read_text())


def _published_ports(service: dict) -> list[tuple[object, str | None]]:
    # 中文说明
    # 为每个发布的端口返回 ``(entry, host_ip)``，未设置时 ``host_ip`` 为 None。
    #
    # 既支持字符串简写形式（``"127.0.0.1:8888:8888"``），也支持
    # 映射长格式（``{published: 8888, host_ip: 127.0.0.1}``）。
    """``(entry, host_ip)`` for every published port; ``host_ip`` is None if unset.

    Handles both the short string form (``"127.0.0.1:8888:8888"``) and the long
    mapping form (``{published: 8888, host_ip: 127.0.0.1}``).
    """
    published = []
    for entry in service.get("ports", []):
        if isinstance(entry, dict):
            published.append((entry, entry.get("host_ip")))
            continue
        # 简写形式为 [HOST_IP:][HOST_PORT:]CONTAINER_PORT[/PROTOCOL]。IPv6
        # 宿主机地址用方括号括起，例如 "[::1]:8888:8888"。
        text = str(entry).split("/")[0]
        if text.startswith("["):
            host_ip = text[1 : text.index("]")]
        else:
            parts = text.split(":")
            # 有 3 段表示指定了宿主机 IP，少于 3 段表示省略了该地址，
            # 这时会采用默认值 0.0.0.0，而这正是本测试要检出的情况。
            host_ip = parts[0] if len(parts) == 3 else None
        published.append((entry, host_ip))
    return published


def _services_with_ports() -> list[str]:
    compose = _load_compose()
    return sorted(
        name
        for name, service in compose["services"].items()
        if isinstance(service, dict) and service.get("ports")
    )


def test_compose_file_exists():
    assert COMPOSE_FILE.exists(), f"missing {COMPOSE_FILE}"


def test_some_service_publishes_ports():
    # 中文说明
    # 检查测试本身的前提：如果解析过程没有报错却也没有找到任何端口，下面的测试就会在什么都没检查的情况下通过。
    """Guard the guard: if the parse silently finds nothing, the test below is vacuous."""
    assert _services_with_ports(), "no service publishes any port - parser or compose changed"


@pytest.mark.parametrize("service_name", _services_with_ports())
def test_published_ports_bind_loopback(service_name):
    compose = _load_compose()
    service = compose["services"][service_name]
    for entry, host_ip in _published_ports(service):
        assert host_ip is not None, (
            f"{service_name}: port {entry!r} publishes with no host IP, which binds "
            f"0.0.0.0 (every interface) - reachable by anyone on the reader's network. "
            f"Use '127.0.0.1:<host>:<container>'."
        )
        assert host_ip in _LOOPBACK, (
            f"{service_name}: port {entry!r} publishes on {host_ip!r}, which is reachable "
            f"beyond the reader's machine. Published ports must bind loopback "
            f"({' or '.join(_LOOPBACK)})."
        )
