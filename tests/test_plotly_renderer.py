# 中文说明
# 默认的 Plotly 渲染器不得依赖 Chrome。
#
# 这是针对 #432 的回归检查。`utils` 过去将 `plotly_mimetype+png` 硬编码为渲染器。其中 `png` 部分会调用 kaleido，kaleido v1 又要调用并未随它一起提供的 Chrome，而 Docker 镜像中也没有 Chrome。因此，绘图笔记本中的每一次 `fig.show()` 调用都会因 ChromeNotFoundError 而失败。
#
# 探针被有意设计为把*任何*失败都视为“没有 Chrome”，因为这段代码会在执行 `import utils` 时运行，绝不能导致导入失败。这些测试会注入一个模拟的 `choreographer`，从而不依赖测试运行环境实际安装的软件。
"""The default Plotly renderer must not require Chrome.

Regression gate for #432. `utils` used to hard-code `plotly_mimetype+png`; the
`png` half drives kaleido, kaleido v1 drives a Chrome it does not bundle, and the
Docker images ship no Chrome. Every `fig.show()` in a figure-producing notebook
therefore died on ChromeNotFoundError.

The probe is deliberately written so that *any* failure means "no Chrome", since
this code runs at `import utils` and must never be what breaks the import. These
tests inject a fake `choreographer` rather than depending on what is installed on
the runner.
"""

from __future__ import annotations

import sys
import types
from importlib.metadata import PackageNotFoundError

import pytest

from utils import _default_plotly_renderer

WITH_PNG = "plotly_mimetype+png"
WITHOUT_PNG = "plotly_mimetype"


@pytest.fixture
def fake_choreographer(monkeypatch):
    # 中文说明
    # 安装一个返回预设结果的 `choreographer.browsers.chromium` 替身。
    """Install a stand-in `choreographer.browsers.chromium` with a scripted result."""

    def install(find_browser):
        chromium = types.ModuleType("choreographer.browsers.chromium")
        chromium.Chromium = type("Chromium", (), {"find_browser": staticmethod(find_browser)})

        browsers = types.ModuleType("choreographer.browsers")
        browsers.chromium = chromium
        root = types.ModuleType("choreographer")
        root.browsers = browsers

        for name, module in {
            "choreographer": root,
            "choreographer.browsers": browsers,
            "choreographer.browsers.chromium": chromium,
        }.items():
            monkeypatch.setitem(sys.modules, name, module)

    return install


@pytest.fixture
def fake_kaleido(monkeypatch):
    # 中文说明
    # 无论测试运行环境实际安装了什么，都按设定报告 kaleido 的版本。
    #
    # 版本决定是否运行 Chrome 探针，因此测试探针时必须固定版本：test-unit 不安装 kaleido，如果不这样做，查找过程还没到模拟浏览器就会提前结束。
    """Report a kaleido version regardless of what the runner has installed.

    The version decides whether the Chrome probe runs at all, so a test about the
    probe has to pin it: test-unit installs no kaleido, and without this the lookup
    would short-circuit before reaching the fake browser.
    """

    def install(version):
        def _version(name):
            if name == "kaleido":
                if version is None:
                    raise PackageNotFoundError(name)
                return version
            raise AssertionError(f"unexpected metadata lookup: {name}")

        monkeypatch.setattr("importlib.metadata.version", _version)

    return install


@pytest.fixture(autouse=True)
def _kaleido_v1(fake_kaleido):
    # 中文说明
    # 每项测试默认使用 kaleido 1.x，这些测试覆盖的就是该版本的探针。
    """Default every test to kaleido 1.x, the version whose probe these tests cover."""
    fake_kaleido("1.3.0")


def test_png_requested_without_a_browser_on_kaleido_0x(fake_kaleido, fake_choreographer):
    # 中文说明
    # kaleido 0.x 自带 Chromium，因此系统未安装 Chrome 也没有影响。
    #
    # 在 py312 容器中，探针没有找到 Chrome，于是禁用了 PNG，而 `fig.to_image()` 在那里一直都能正常运行。
    """kaleido 0.x bundles its own Chromium, so a missing system Chrome is irrelevant.

    The py312 container: the probe found no Chrome and PNG was dropped, while
    `fig.to_image()` worked there the whole time.
    """
    fake_kaleido("0.2.1")
    fake_choreographer(lambda **_: None)
    assert _default_plotly_renderer() == WITH_PNG


def test_png_dropped_when_kaleido_is_absent(fake_kaleido):
    # 中文说明
    # 如果根本没有安装 kaleido，那么无论有哪些浏览器，都无法请求 PNG 输出。
    """No kaleido at all means no PNG to ask for, whatever browsers exist."""
    fake_kaleido(None)
    assert _default_plotly_renderer() == WITHOUT_PNG


def test_png_requested_when_chrome_is_found(fake_choreographer):
    fake_choreographer(lambda **_: "/usr/bin/google-chrome")
    assert _default_plotly_renderer() == WITH_PNG


def test_png_dropped_when_chrome_is_absent(fake_choreographer):
    # 中文说明
    # Docker 环境中安装了 kaleido，但没有安装 Chrome。
    """The Docker case: kaleido is installed, Chrome is not."""
    fake_choreographer(lambda **_: None)
    assert _default_plotly_renderer() == WITHOUT_PNG


def test_png_dropped_when_the_probe_raises(fake_choreographer):
    # 中文说明
    # choreographer 的 API 发生变化时，必须回退到不含 PNG 的渲染方式，不能导致 `import utils` 失败。
    """A choreographer API change must degrade, not break `import utils`."""

    def explode(**_):
        raise RuntimeError("choreographer changed its API")

    fake_choreographer(explode)
    assert _default_plotly_renderer() == WITHOUT_PNG


def test_png_dropped_when_choreographer_is_missing(monkeypatch):
    # 中文说明
    # 只有 Plotly 而没有 kaleido 时，探针内部的导入会直接失败。
    """Plotly without kaleido: the import inside the probe fails outright."""
    for name in list(sys.modules):
        if name == "choreographer" or name.startswith("choreographer."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "choreographer", None)

    assert _default_plotly_renderer() == WITHOUT_PNG


def test_env_var_still_wins(monkeypatch):
    # 中文说明
    # CI 和 papermill 通过 `PLOTLY_RENDERER=json` 强制使用无头渲染器。
    """`PLOTLY_RENDERER=json` is how CI and papermill force a headless renderer."""
    import importlib

    import plotly.io as pio

    monkeypatch.setenv("PLOTLY_RENDERER", "json")
    pio.renderers.default = "browser"

    import utils

    importlib.reload(utils)

    assert pio.renderers.default == "browser", (
        "utils must leave the renderer alone when PLOTLY_RENDERER is set, "
        "so the env var chosen by CI/papermill survives"
    )
