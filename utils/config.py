# 中文说明
# 使用 python-dotenv 集中管理配置。
#
# 本模块从仓库根目录下的 .env 文件加载所有配置。
# 配置采用显式声明，一旦发现问题就立即报错，并给出清晰的错误信息。
#
# 配置优先级：
# 1. .env 文件（唯一来源，无备用来源）
# 2. 校验路径是否存在，若不存在则给出明确的操作说明
#
# 用法：
#     from utils import ML4T_PATH, ML4T_DATA_PATH, REPO_ROOT
"""Centralized configuration using python-dotenv.

This module loads all configuration from the .env file in the repository root.
It provides explicit, fail-fast configuration with clear error messages.

Configuration priority:
1. .env file (ONLY source - no fallbacks)
2. Validation ensures paths exist or provides clear instructions

Usage:
    from utils import ML4T_PATH, ML4T_DATA_PATH, REPO_ROOT
"""

import importlib.util
import os
from pathlib import Path

from dotenv import load_dotenv

# 查找仓库根目录（.env 所在的目录）
REPO_ROOT = Path(__file__).parent.parent.resolve()
ENV_FILE = REPO_ROOT / ".env"

# 若缺少 .env，则根据 .env.example 自动创建（适用于 CI 或首次配置）
if not ENV_FILE.exists():
    example = REPO_ROOT / ".env.example"
    if example.exists():
        import contextlib
        import shutil

        with contextlib.suppress(OSError):
            shutil.copy(example, ENV_FILE)
    else:
        raise FileNotFoundError(
            f".env file not found at {ENV_FILE}\n\n"
            f"Copy .env.example to .env and configure paths:\n"
            f"  cd {REPO_ROOT}\n"
            f"  cp .env.example .env\n"
            f"  # Edit .env with your paths:\n"
            f"  #   ML4T_PATH={REPO_ROOT}\n"
            f"  #   ML4T_DATA_PATH=/path/to/data\n"
        )

# 从 .env 加载环境变量
# override=False means environment variables take precedence over .env file
load_dotenv(ENV_FILE, override=False)

# ============================================================================
# 必需路径
# ============================================================================

# 优先级：1. 环境变量，2. .env 文件，3. 默认值
ML4T_PATH = Path(os.getenv("ML4T_PATH", str(REPO_ROOT))).expanduser().resolve()
data_path = os.getenv("ML4T_DATA_PATH")
if data_path is None:
    ML4T_DATA_PATH = ML4T_PATH / "data"
else:
    ML4T_DATA_PATH = Path(data_path).expanduser().resolve()

# 案例研究目录，集中存放所有策略的产物
# 默认位置：仓库根目录下的 case_studies/（Git 跟踪配置文件，忽略二进制文件）
case_studies_path = os.getenv("CASE_STUDIES_DIR")
if case_studies_path is None:
    CASE_STUDIES_DIR = REPO_ROOT / "case_studies"
else:
    CASE_STUDIES_DIR = Path(case_studies_path).expanduser().resolve()

# ============================================================================
# 校验
# ============================================================================

# 检查 ML4T_PATH 指向的路径是否存在
if not ML4T_PATH.exists():
    raise FileNotFoundError(
        f"ML4T_PATH does not exist: {ML4T_PATH}\n\n"
        f"Update ML4T_PATH in .env to point to the repository root."
    )

# 检查 ML4T_DATA_PATH 指向的路径是否存在
if not ML4T_DATA_PATH.exists():
    raise FileNotFoundError(
        f"Data directory not found: {ML4T_DATA_PATH}\n\n"
        f"Options:\n"
        f"  1. Download data:\n"
        f"       python data/download_all.py\n"
        f"  2. Update ML4T_DATA_PATH in .env to point to existing data\n"
    )

# ============================================================================
# CUDA 库路径（本地 uv 环境）
# ============================================================================

# PyTorch 自带的 CUDA 库可能比系统安装的版本更新。
# 如果系统的 libcudart.so 版本低于 torch 所需的版本，
# 缺少这项路径设置就会导致 torch 导入失败，并报出“undefined symbol”（未定义符号）错误。
# Docker 镜像无需这项设置（CUDA 已在系统级安装）。
#
# 通过导入系统定位库路径，无需导入 torch。`import utils`
# 会执行本模块，因此过去仓库中的每个脚本和笔记本仅为获取一个路径字符串，就要占用 502 MB 的
# 常驻内存，相当于读者在容器中转换 AlgoSeek 数据时
# 峰值内存用量的三分之一（#558）。find_spec 无需执行该包即可定位相同的目录，
# 下方代码构造的字符串与原结果逐字节相同。
if not os.environ.get("LD_LIBRARY_PATH", "").startswith("/usr/local/cuda"):
    try:
        _torch_spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):  # 模块不存在，或已导入但缺少模块规格信息
        _torch_spec = None
    if _torch_spec is not None and _torch_spec.origin:
        _torch_root = Path(_torch_spec.origin).parent
        _cuda_paths = [str(_torch_root / "lib")]
        _nvidia_dir = _torch_root.parent / "nvidia"
        if _nvidia_dir.exists():
            _cuda_paths.extend(str(p) for p in _nvidia_dir.glob("*/lib"))
        _existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(
            _cuda_paths + ([_existing_ld] if _existing_ld else [])
        )
        del _torch_root, _cuda_paths, _nvidia_dir, _existing_ld
    del _torch_spec

# ============================================================================
# API 密钥（可选，仅在下载数据时需要）
# ============================================================================

# 这些密钥是可选的，仅在下载数据时需要
DATABENTO_API_KEY = os.getenv("DATABENTO_API_KEY", "")
OANDA_API_KEY = os.getenv("OANDA_API_KEY", "")
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "")
