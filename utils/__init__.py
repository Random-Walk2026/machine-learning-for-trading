# 中文说明
# ML4T 实用工具 - 配置、路径、图表样式和数据质量。
#
# 本包提供以下功能：
# - 配置管理 (utils.config)
# - 路径工具 (utils.paths)
# - 可视化样式设置 (utils.style)
# - 数据质量检查 (utils.data_quality)
#
# 用法：
#     >>> from utils import ML4T_PATH, ML4T_DATA_PATH, DATA_DIR
#     >>> from utils.paths import CHAPTERS, get_output_dir
#     >>> from utils.style import COLORS
#     >>> from utils.data_quality import describe_coverage, check_ohlc_invariants
"""ML4T utilities - configuration, paths, styling, and data quality.

This package provides:
- Configuration management (utils.config)
- Path utilities (utils.paths)
- Visualization styling (utils.style)
- Data quality checks (utils.data_quality)

Usage:
    >>> from utils import ML4T_PATH, ML4T_DATA_PATH, DATA_DIR
    >>> from utils.paths import CHAPTERS, get_output_dir
    >>> from utils.style import COLORS
    >>> from utils.data_quality import describe_coverage, check_ohlc_invariants
"""

from utils.config import (
    ALPACA_API_KEY,
    ALPACA_SECRET_KEY,
    CASE_STUDIES_DIR,
    DATABENTO_API_KEY,
    ML4T_DATA_PATH,
    ML4T_PATH,
    OANDA_API_KEY,
    REPO_ROOT,
)

# 用于向后兼容的别名
DATA_DIR = ML4T_DATA_PATH


# Plotly：在单元格输出中包含 PNG，以便 GitHub 渲染 .ipynb 文件中的图表。
# 可用环境变量 PLOTLY_RENDERER 覆盖此设置（例如，在无图形界面的 CI 环境中设为 "json"）。
#
# "png" 部分由 kaleido 处理，kaleido v1 会调用 Chrome，但并不
# 自带 Chrome。在未安装 Chrome 的环境中（例如这些 Docker 镜像或精简服务器），每次调用
# `fig.show()` 都会因 ChromeNotFoundError (#432) 而失败，导致生成图表的
# 笔记本无法运行，而不只是缺少 PNG。因此，仅在确实能找到
# Chrome 时才请求 PNG，否则回退到 "plotly_mimetype"。
# 该渲染器在 Jupyter 中仍能显示交互式图表，在普通脚本中则不起作用。
# 如果探测过程抛出异常，就按“未找到 Chrome”处理，绝不能因此导致
# 导入失败。
def _default_plotly_renderer() -> str:
    try:
        from importlib.metadata import version as _version

        major = int(_version("kaleido").split(".", 1)[0])
    except Exception:  # noqa: BLE001
        return "plotly_mimetype"

    # kaleido 0.x 自带 Chromium，无需宿主系统提供任何组件。对于这个版本，
    # 检查系统是否安装了 Chrome 本就多余。正是由于错误地依据探测结果作出判断，
    # py312 容器发布的笔记本中才看不到 Plotly
    # 图表：探测失败后，PNG 输出被舍弃，所有图表最终都只保存为
    # 交互式 JSON，没有对应的图像。
    if major < 1:
        return "plotly_mimetype+png"

    try:
        from choreographer.browsers.chromium import Chromium

        if Chromium.find_browser(skip_local=False):
            return "plotly_mimetype+png"
    except Exception:  # noqa: BLE001
        pass
    return "plotly_mimetype"


try:
    import os as _os

    import plotly.io as _pio

    if not _os.environ.get("PLOTLY_RENDERER"):
        _pio.renderers.default = _default_plotly_renderer()
except ImportError:
    pass

__all__ = [
    # 核心配置
    "ML4T_PATH",
    "ML4T_DATA_PATH",
    "DATA_DIR",  # 向后兼容性
    "CASE_STUDIES_DIR",
    "REPO_ROOT",
    # API 密钥
    "DATABENTO_API_KEY",
    "OANDA_API_KEY",
    "ALPACA_API_KEY",
    "ALPACA_SECRET_KEY",
]
