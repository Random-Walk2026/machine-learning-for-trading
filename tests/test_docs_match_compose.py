# 中文说明
# 文档要求读者输入的每个服务名、配置档名、端口和笔记本路径都必须实际存在。
#
# `docs/`、`README.md` 和 `docker-compose.yml` 之间没有同步工具，安装文档以前也曾在无人察觉的情况下与实际配置脱节。镜像复制脚本不适合解决这个问题：它可以让同一段文字的两个副本保持一致，即使两份都写错了。读者实际遇到的问题，是命令指向的对象已经找不到了：服务改了名，配置档移到了别处，Compose 文件不再发布某个端口，或是笔记本路径经过了调整。这些都能对照仓库核实，因此测试就检查这些内容。
#
# 检查范围刻意限定为入门读者会阅读的文件中要求读者执行的命令。测试从围栏代码块中解析出 `docker compose` 调用，然后对照 Compose 文件和工作树逐一核实命令引用的名称。整个过程不运行 Docker，不打开套接字，只需几毫秒。
#
# 测试不检查说明文字。比如，文档声称镜像大小为 12 GB，这里无法验证。假装能验证，只会让检查产生噪声。
"""Every service, profile, port and notebook path the docs tell a reader to type must exist.

There is no sync tooling between `docs/`, `README.md` and `docker-compose.yml`,
and the install doc has silently drifted before. A mirroring script is the wrong
shape for that: it would keep two copies of the same prose equal without either
one being right. What a reader actually hits is a command that no longer names
anything - a renamed service, a profile that moved, a port the compose file
stopped publishing, a notebook path that was reorganised. Those are checkable
against the repository, so check them.

Scope is deliberately narrow: the commands a reader is told to run, from the
files an onboarding reader reads. It parses `docker compose` invocations out of
fenced code blocks and resolves each name against the compose file and the
working tree. It runs no Docker, opens no socket, and takes milliseconds.

What it does not check: prose. A sentence claiming the image is 12 GB is not
verifiable here, and pretending otherwise is how a check becomes noise.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"

# 按入门读者接触的先后顺序，列出引导他们阅读的文件。
DOC_FILES = (
    "README.md",
    "docs/installation.md",
    "docs/running-notebooks.md",
    "envs/README.md",
)

# 以下 `docker compose` 子命令的第一个非选项参数是服务名。
_SERVICE_SUBCOMMANDS = {"pull", "up", "run", "build", "exec", "restart", "stop", "start", "logs"}

# 以下选项会把紧随其后的词元作为选项值，因此该词元绝不会是服务名。
_FLAGS_WITH_VALUE = {
    "-e",
    "--env",
    "-p",
    "--publish",
    "-w",
    "--workdir",
    "-u",
    "--user",
    "--file",
    "-f",
    "--project-name",
    "-P",
    "--scale",
    "--entrypoint",
}

# 匹配所有代码围栏，无论是否带有语言标签。只匹配 shell 标签会导致围栏配对错误：无标签的围栏或 ```powershell 围栏不会被识别为起始围栏，其结束标记 ``` 随后就会被当作起始标记，把普通正文划入一个“代码块”。
_FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```", re.DOTALL | re.MULTILINE)
_SHELL_TAGS = {"", "bash", "sh", "shell", "console"}


def _load_compose() -> dict:
    return yaml.safe_load(COMPOSE_FILE.read_text())


def _compose_services() -> dict[str, dict]:
    return _load_compose()["services"]


def _compose_profiles() -> set[str]:
    return {p for svc in _compose_services().values() for p in svc.get("profiles", [])}


def _published_host_ports() -> set[str]:
    # 中文说明
    # Compose 文件发布的宿主机端口，以字符串表示。
    """Host-side ports the compose file publishes, as strings."""
    ports: set[str] = set()
    for svc in _compose_services().values():
        for entry in svc.get("ports", []):
            if isinstance(entry, dict):
                ports.add(str(entry["published"]))
                continue
            text = str(entry).split("/")[0]
            if text.startswith("["):  # 用方括号括起的宿主机 IPv6 地址
                text = text[text.index("]") + 1 :].lstrip(":")
            parts = text.split(":")
            # HOST_IP:HOST_PORT:容器端口  |  HOST_PORT:容器端口  |  容器端口
            if len(parts) == 3:
                ports.add(parts[1])
            elif len(parts) == 2:
                ports.add(parts[0])
    return ports


def _shell_lines(doc: Path) -> list[str]:
    # 中文说明
    # 围栏式 shell 代码块中的每一行逻辑命令，续行已合并。
    """Every logical command line inside a fenced shell block, continuations joined."""
    lines: list[str] = []
    for tag, block in _FENCE.findall(doc.read_text()):
        if tag.strip().lower() not in _SHELL_TAGS:
            continue
        joined = block.replace("\\\n", " ")
        for raw in joined.splitlines():
            line = raw.split("#", 1)[0].strip()
            if line:
                lines.append(line)
    return lines


def _compose_invocations() -> list[tuple[str, str]]:
    # 中文说明
    # 文档中每次 `docker compose ...` 调用对应的 ``(doc path, command line)``。
    """``(doc path, command line)`` for every documented `docker compose ...` call."""
    found = []
    for name in DOC_FILES:
        doc = REPO_ROOT / name
        for line in _shell_lines(doc):
            if "docker compose" in line:
                found.append((name, line[line.index("docker compose") :]))
    return found


def _parse(command: str) -> tuple[list[str], str | None, str | None]:
    # 中文说明
    # 一行 `docker compose` 命令对应的 ``(profiles, subcommand, service)``。
    """``(profiles, subcommand, service)`` for one `docker compose` line."""
    tokens = command.split()[2:]  # 去掉 "docker compose"
    profiles: list[str] = []
    subcommand: str | None = None
    service: str | None = None

    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--profile" and index + 1 < len(tokens):
            profiles.append(tokens[index + 1])
            index += 2
            continue
        if token.startswith("--profile="):
            profiles.append(token.split("=", 1)[1])
            index += 1
            continue
        if subcommand is None:
            if not token.startswith("-"):
                subcommand = token
            index += 1
            continue
        if token in _FLAGS_WITH_VALUE:
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        service = token
        break
    return profiles, subcommand, service


def test_documented_services_exist():
    services = _compose_services()
    unknown = []
    for doc, command in _compose_invocations():
        profiles, subcommand, service = _parse(command)
        if subcommand not in _SERVICE_SUBCOMMANDS or service is None:
            continue
        if service not in services:
            unknown.append(f"{doc}: `{command}` names service {service!r}")

    assert not unknown, "docker-compose.yml has no such service:\n  " + "\n  ".join(unknown)


def test_documented_profiles_exist():
    declared = _compose_profiles()
    unknown = []
    for doc, command in _compose_invocations():
        profiles, _, _ = _parse(command)
        unknown += [
            f"{doc}: `{command}` names profile {p!r}" for p in profiles if p not in declared
        ]

    assert not unknown, "no service declares that profile:\n  " + "\n  ".join(unknown)


def test_documented_profile_matches_the_service_it_targets():
    # 中文说明
    # 如果 `--profile` 未涵盖指定的服务，就说明文档已经过时。
    #
    # Compose 仍会运行该命令，因为显式指定服务就会激活该服务所属的配置档。因此，无论是照着说明操作的读者，还是测试这条命令的人，都无法察觉文档与配置的偏差。等到他们按需修改命令时，问题才会显现。
    """A `--profile` that does not cover the named service is a stale doc.

    Compose still runs it - naming a service explicitly activates its profiles -
    so this drift is invisible to a reader who follows the instruction and to
    anyone who tests it. It surfaces the day they adapt the command.
    """
    services = _compose_services()
    mismatched = []
    for doc, command in _compose_invocations():
        profiles, subcommand, service = _parse(command)
        if not profiles or subcommand not in _SERVICE_SUBCOMMANDS or service not in services:
            continue
        declared = set(services[service].get("profiles", []))
        if declared and not declared & set(profiles):
            mismatched.append(
                f"{doc}: `{command}` passes {profiles} but {service!r} declares {sorted(declared)}"
            )

    assert not mismatched, "profile does not cover the service:\n  " + "\n  ".join(mismatched)


def test_no_bare_docker_compose_up():
    # 中文说明
    # 执行 `docker compose up` 时，如果没有指定服务，就会启动所有不属于任何配置档的服务。
    #
    # 显式指定属于某个配置档的服务就会激活其配置档，因此，命令只要指定了这样的服务，即使不带 `--profile` 也能正常工作。只有单独使用 `up` 时，实际行为才与上下文中的说明不同。
    """`docker compose up` with no service named starts every profile-less service.

    Naming a profiled service explicitly activates its profile, so a command that
    names one is fine without `--profile`. A bare `up` is the case that behaves
    differently from what the surrounding prose describes.
    """
    services = _compose_services()
    bare_up = []
    for doc, command in _compose_invocations():
        profiles, subcommand, service = _parse(command)
        if subcommand == "up" and service is None and not profiles:
            bare_up.append(f"{doc}: `{command}`")

    assert not bare_up, (
        "`docker compose up` with no service starts every profile-less service at once; "
        "name the service:\n  " + "\n  ".join(bare_up)
    )


def test_documented_localhost_ports_are_published():
    published = _published_host_ports()
    unpublished = []
    for name in DOC_FILES:
        doc = REPO_ROOT / name
        for port in set(re.findall(r"localhost:(\d{2,5})", doc.read_text())):
            if port not in published:
                unpublished.append(f"{name}: localhost:{port}")

    assert not unpublished, "docker-compose.yml publishes no such host port:\n  " + "\n  ".join(
        sorted(unpublished)
    )


@pytest.mark.parametrize("doc", DOC_FILES)
def test_documented_notebook_paths_exist(doc: str):
    # 中文说明
    # 文档要求读者运行的每条 `python <chapter>/<stem>.py` 命令，都必须指向实际存在的文件。
    """Every `python <chapter>/<stem>.py` a doc tells a reader to run must be a real file."""
    pattern = re.compile(r"\bpython3?\s+((?:case_studies/)?[\w.]+/[\w/]+\.py)\b")
    missing = []
    for line in _shell_lines(REPO_ROOT / doc):
        for path in pattern.findall(line):
            if not (REPO_ROOT / path).exists():
                missing.append(f"{doc}: `{path}`")

    assert not missing, "no such file in the repository:\n  " + "\n  ".join(missing)
