# ML4T RAPIDS GBM 基准测试环境
#
# Purpose: Ch12 02_gbm_comparison — GPU benchmark of gradient boosting libraries.
# 包含 RAPIDS cuML（XGBoost GPU）、LightGBM CUDA、CatBoost GPU，以及用于基线对比的 CPU 实现。
#
# 此镜像专供一个笔记本使用。它不是通用的 ml4t 镜像。
# 仅支持 x86/amd64（RAPIDS 不支持 ARM64）。
#
# Usage:
#   docker compose --profile rapids run --rm rapids python 12_gradient_boosting/02_gbm_comparison.py
#
# Requires: NVIDIA GPU + nvidia-container-toolkit

# RAPIDS 基础镜像包含 cuML、cuDF 和 CUDA 运行时
# 锁定 RAPIDS 的具体版本，以确保环境可复现
FROM nvcr.io/nvidia/rapidsai/base:25.04-cuda12.8-py3.12

ENV DEBIAN_FRONTEND=noninteractive

# RAPIDS 基础镜像可能以非 root 用户身份运行，安装时切换到 root
USER root

# 构建 LightGBM CUDA 版本所需的系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libnccl-dev \
    libnccl2 \
    && rm -rf /var/lib/apt/lists/*

# 所有安装操作均使用 RAPIDS conda 环境中的 pip
# RAPIDS 镜像使用 conda，我们将额外的软件包安装到该环境中

# 从 uv.lock 生成锁定所有依赖版本的约束，使此镜像能够复现
# 读者通过 `uv sync` 得到的锁定环境，做法与 envs/ml4t 和
# envs/benchmark 相同。此前缺少这份约束，镜像构建时会自行解析 ml4t-* 的版本，
# 仅受版本下限约束，导致版本严重偏离锁定值。上一次本地构建包含的 ml4t-data
# 0.1.0b7、ml4t-diagnostic 0.1.0b2 和 ml4t-engineer 0.1.0b1 都远远落后于
# 锁定版本。由于 CI 中没有任务构建此镜像，这一偏差一直未被发现。
#
# RAPIDS 是编译型环境，因此其核心科学计算包必须保持在
# 基础镜像自带的版本。例如，cuDF 25.4 要求
# pandas<2.2.4 和 pyarrow<20，CuPy 要求 numpy<2.3，cudf-polars 要求
# polars<1.26。该软件栈之外的包以项目根目录的锁文件为准。
# ml4t-diagnostic 的稳定版要求 scipy>=1.17，而此基础镜像自带的是
# scipy 1.15.2。在跟踪的软件包中，只有 SciPy 改用项目根目录锁文件指定的版本，
# 其余包均保留基础镜像自带的版本。两组版本都要核验。
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock /build/root/
COPY envs/rapids/base_constraints.py /build/base_constraints.py
RUN python /build/base_constraints.py > /tmp/rapids-base-versions.txt && \
    grep -viE '^scipy==' /tmp/rapids-base-versions.txt > /tmp/rapids-base-constraints.txt && \
    test -s /tmp/rapids-base-constraints.txt && \
    cd /build/root && uv export --frozen --no-emit-project --no-hashes --format requirements-txt \
      | grep -iE '^[a-z0-9._-]+==' \
      > /tmp/root-constraints.txt && \
    grep -iE '^scipy==' /tmp/root-constraints.txt | head -1 | cut -d';' -f1 \
      | sed 's/[[:space:]]//g' \
      > /tmp/scipy-pin.txt && \
    test -s /tmp/scipy-pin.txt && \
    python -c 'from pathlib import Path; import re; norm=lambda value: re.sub(r"[-_.]+", "-", value.lower()); base={norm(line.split("==", 1)[0]) for line in Path("/tmp/rapids-base-constraints.txt").read_text().splitlines()}; root=Path("/tmp/root-constraints.txt").read_text().splitlines(); Path("/tmp/locked-constraints.txt").write_text("\n".join(line for line in root if norm(line.split("==", 1)[0]) not in base) + "\n")' && \
    test -s /tmp/locked-constraints.txt && \
    grep -iE '^lightgbm==' /tmp/locked-constraints.txt | head -1 | cut -d';' -f1 | tr -d '[:space:]' \
      > /tmp/lightgbm-pin.txt && \
    test -s /tmp/lightgbm-pin.txt && cat /tmp/lightgbm-pin.txt

# 基准测试笔记本所需的核心软件包
RUN pip install --no-cache-dir \
    -c /tmp/rapids-base-constraints.txt \
    -c /tmp/locked-constraints.txt \
    "polars>=1.0" \
    "matplotlib>=3.8" \
    "scikit-learn>=1.5" \
    "catboost>=1.2" \
    "psutil>=5.9" \
    "jupyterlab>=4.1" \
    "ml4t-data>=0.1.2" \
    "ml4t-diagnostic>=0.1.4" \
    "ml4t-engineer>=0.1.3" \
    "pytest>=8.0" \
    "pyyaml>=6.0" && \
    python -c "import cudf, cuml; print('cudf', cudf.__version__, 'cuml', cuml.__version__)" && \
    python /build/base_constraints.py > /tmp/rapids-final-versions.txt && \
    grep -viE '^scipy==' /tmp/rapids-final-versions.txt > /tmp/rapids-final-constraints.txt && \
    grep -iE '^scipy==' /tmp/rapids-final-versions.txt > /tmp/scipy-final.txt && \
    diff -u /tmp/rapids-base-constraints.txt /tmp/rapids-final-constraints.txt && \
    diff -u /tmp/scipy-pin.txt /tmp/scipy-final.txt

# XGBoost: already included in RAPIDS with GPU support — verify
RUN python -c "import xgboost; print(f'XGBoost {xgboost.__version__}')"

# LightGBM: build from source with CUDA (mandatory, no fallback)
# NOTE: GPU verification cannot run during build (no GPU access).
# detect_gpu_capabilities() 在运行时验证 GPU 支持。
#
# 版本取自 uv.lock，绝不使用 ">=4.6" 这样的浮动约束。自由解析版本时
# 会选中 4.7.0，该版本在设备链接阶段会链接用 CUDA-13 构建的 libnccl_static.a，而 nvcc 的
# nvlink 无法读取该文件，导致此镜像在 2026-08-10 构建失败，报错为
# "nvlink 致命错误：输入文件 libnccl_static.a:common.cu.o 的 ABI 版本 '8'
# 与目标 ABI 版本 '7' 不兼容（目标：sm_80）"。envs/ml4t/Dockerfile
# 在 2026-07-27 遇到同样的版本偏差后，就一直从锁文件读取版本。
# 由于 CI 中没有任务构建此镜像，它未能同步采用这一改动。
RUN pip install --no-cache-dir --force-reinstall --no-deps \
    --no-binary lightgbm \
    --config-settings=cmake.define.USE_CUDA=ON "$(cat /tmp/lightgbm-pin.txt)" && \
    python -c "import lightgbm; print(f'LightGBM {lightgbm.__version__} — CUDA build installed')"

# CatBoost: verify import (GPU test requires runtime GPU access)
RUN python -c "from catboost import CatBoostRegressor; print('CatBoost installed')"

WORKDIR /app
ENV PYTHONPATH="/app"

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser", "--allow-root"]
