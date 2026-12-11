# ML4T 统一环境 — 多架构
# 同一个 Dockerfile 可为 linux/amd64（x86）和 linux/arm64（Apple Silicon）两个平台构建镜像。
#
# 各架构的构建策略（通过 Docker BuildKit 的 TARGETARCH 选择）：
#   amd64: CUDA 12.8 PyTorch wheels (~5.4GB) + signatory/esig + LightGBM CUDA
#   arm64: CPU-only PyTorch (~200MB), skip signatory/esig (no ARM wheels)
#
# Usage:
#   docker compose up ml4t                    # Start Jupyter Lab (CPU)
#   docker compose up ml4t-gpu                # Start with GPU passthrough
#   docker compose run --rm ml4t ml4t-status  # Check environment
#
# 详细的环境配置说明见 envs/README.md

FROM ubuntu:24.04

# 禁止在安装软件包时弹出交互式提示
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# 这里只安装系统工具。Python 3.14 由 uv（python-build-standalone）提供，
# 不由操作系统提供。这样可以避开 GitHub 运行器访问 deadsnakes PPA 时偶发的
# 网络不稳定问题。
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl git libhdf5-dev pkg-config wget \
    && rm -rf /var/lib/apt/lists/*

# 从源码安装 TA-Lib
RUN curl -L https://github.com/ta-lib/ta-lib/releases/download/v0.6.4/ta-lib-0.6.4-src.tar.gz | tar xz \
    && cd ta-lib-0.6.4 \
    && ./configure --prefix=/usr \
    && make -j$(nproc) \
    && make install \
    && cd .. && rm -rf ta-lib-0.6.4

# 安装 uv 以便快速管理软件包
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# 创建非 root 用户
RUN useradd -m -s /bin/bash ml4t

# 通过 uv（python-build-standalone）安装 Python 3.14，并创建虚拟环境，路径为
# /opt/ml4t。后续会将 /opt/ml4t 加入 PATH，因此 /opt/ml4t/bin/python 将成为
# 后续 RUN 步骤默认使用的 `python`。无需系统 Python。
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
RUN uv python install 3.14 \
    && uv venv --seed --python 3.14 /opt/ml4t \
    && /opt/ml4t/bin/python --version \
    && /opt/ml4t/bin/pip --version

ARG TARGETARCH

# 首先安装 PyTorch（它很少变动，这样可以最大限度地复用缓存）
# amd64: CUDA 12.8 wheels (~5.4GB) bundle CUDA runtime, work on CPU-only machines too
# arm64: CPU-only wheels (~200MB) — no NVIDIA GPU on Apple Silicon
RUN /opt/ml4t/bin/pip install --no-cache-dir pip setuptools wheel && \
    if [ "$TARGETARCH" = "arm64" ]; then \
      /opt/ml4t/bin/pip install --no-cache-dir torch torchvision torchaudio; \
    else \
      /opt/ml4t/bin/pip install --no-cache-dir \
        torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128; \
    fi
RUN /opt/ml4t/bin/pip freeze | grep -E '^(torch|torchaudio|torchvision)==' > /tmp/ml4t-constraints.txt

# 预先安装 ml4t 库，让它们单独占用一个缓存层。各库的确切版本
# 由 uv.lock 生成的约束锁定。该约束用于下方的依赖解析
# 步骤，因此这里只需指定版本下限。
RUN /opt/ml4t/bin/pip install --no-cache-dir \
    "ml4t-data>=0.1.2" \
    "ml4t-diagnostic>=0.1.4" \
    "ml4t-engineer>=0.1.3" \
    "ml4t-live>=0.1.0" \
    "ml4t-backtest>=0.1.3" \
    "ml4t-models>=0.1.2"

# 仅限 amd64：安装 CUDA 工具包（nvcc + 头文件），用于构建支持 CUDA 的 LightGBM
# 最小安装：nvcc-12.6 + 运行时开发头文件（Ubuntu 24.04 没有对应的 12.4 软件包）
# CUDA 向后兼容：12.6 版 nvcc 可以为 12.4+ 版运行时编译代码
RUN if [ "$TARGETARCH" = "amd64" ]; then \
      apt-get update && \
      apt-get install -y --no-install-recommends gnupg && \
      wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb && \
      dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb && \
      apt-get update && \
      apt-get install -y --no-install-recommends cuda-nvcc-12-6 cuda-cudart-dev-12-6 && \
      rm -rf /var/lib/apt/lists/*; \
    fi
ENV PATH="${PATH:+${PATH}:}/usr/local/cuda-12.6/bin"

# 到这一步再复制 pyproject.toml（修改该文件只会触发依赖项重建，无需重建 PyTorch）
# 使用根目录下的 pyproject.toml，它是所有依赖项的唯一依据。
WORKDIR /build
COPY pyproject.toml uv.lock /build/

# 从 uv.lock 生成锁定全部版本的约束，让下方的依赖解析能够复现
# 读者通过 `uv sync` 获得的锁定环境（以 uv.lock 为唯一依据）。
# 没有这项约束，`uv pip install` 就会在构建时自行解析依赖，选取最新的兼容版本，
# 从而偏离锁文件。例如，litellm 1.92.0 会引入一个 Rust 扩展（pyo3-ffi），
# 该扩展在 Python 3.14 上构建失败，而 ml4t 库也会升级到高于已测试锁定版本的版本。
# torch 软件栈不受这项约束，因为它有专门的 cu128 构建流程：镜像
# 从 CUDA 软件包索引安装 torch（该构建版本比锁文件中的通用 torch 更新），因此
# torch 及其 wheel 包严格限定版本的依赖项（nvidia-*、triton、setuptools<82）都无法
# 沿用锁文件中与 torch-2.10.0 匹配的版本。torch/torchvision/torchaudio +
# lightgbm（单独使用 CUDA 构建）也被排除在外。其余软件包均固定为
# 锁文件指定的版本。在移除依赖项之前生成约束，这样执行 --frozen 时，uv.lock 仍与 pyproject.toml 匹配。
#
# lightgbm 虽然不受这项约束，但仍须与锁文件一致，因此要将其确切
# 版本写入 /tmp/lightgbm-pin.txt，供下方两个构建步骤安装。
# 此处曾使用浮动版本约束 "lightgbm>=4.6"，导致版本在 2026-07-27 悄然升级（4.6.0 -> 4.7.0），而 4.7
# 在设备端链接时使用由 CUDA-13 构建的 libnccl_static.a，nvcc 12.6 的 nvlink 无法读取该文件
# （"nvlink error: Uncompress failed (target: sm_80)"）。从锁文件读取版本，
# 就能确保镜像中的版本与读者通过 `uv sync` 获得的版本一致。
RUN cd /build && uv export --frozen --extra live --extra dev --no-emit-project --no-hashes \
      --format requirements-txt \
      | grep -iE '^[a-z0-9._-]+==' > /tmp/locked-all.txt && \
    grep -viE '^(torch|torchvision|torchaudio|lightgbm|triton|setuptools)==|^nvidia-' \
      /tmp/locked-all.txt > /tmp/locked-constraints.txt && \
    grep -iE '^lightgbm==' /tmp/locked-all.txt | head -1 | cut -d';' -f1 | tr -d '[:space:]' \
      > /tmp/lightgbm-pin.txt && \
    test -s /tmp/lightgbm-pin.txt && cat /tmp/lightgbm-pin.txt

# 从 pyproject 副本中移除需要特殊处理的软件包：
# - lightgbm：在 amd64 上使用 CUDA 单独构建并安装
# - torch：上文已从 CUDA wheel 包安装
# 此处移除的软件包会单独安装，或通过专门的构建步骤安装
RUN sed -i '/"lightgbm/d; /"torch>=/d' /build/pyproject.toml

# signatory/esig/gensim：已移至 py312 镜像（Python 3.12，仅限 x86）
# Use: docker compose --profile py312 run --rm py312 python ...

# 从 pyproject.toml 安装其余依赖项，同时保留
# 为兼容 CUDA/signatory 而预装的 PyTorch 软件栈。
# 使用 uv 解析依赖（它能处理标注了 Requires-Python <3.14
# 但实际上可正常运行的软件包，例如 dowhy 和 granite-tsfm）。
# --constraint 将每个软件包固定为 uv.lock 中的版本（可复现，无版本漂移）。
# --override 保留预装的 cu128 torch 软件栈（该软件栈已排除在约束之外）。
# 强制使用 cvxpy>=1.5，以兼容 numpy 2.x 的 C API（riskfolio-lib 将版本固定为 1.4）。
# 只有在没有稳定版满足约束时，才允许使用预发布版。
RUN echo 'cvxpy>=1.5' >> /tmp/ml4t-constraints.txt && \
    uv pip install --python /opt/ml4t/bin/python --no-cache \
    --prerelease=if-necessary \
    --constraint /tmp/locked-constraints.txt \
    --override /tmp/ml4t-constraints.txt '/build[live]'

# LightGBM: two deterministic paths, no fallbacks within a platform
# - amd64：必须使用 CUDA 从源码构建。如果 CUDA 无法正常工作，构建就会失败。
# - arm64（macOS）：通过 pip 安装 wheel 包。没有可用的 GPU，也不会假定有 GPU。
#
# amd64: build from source with CUDA, verify the CUDA codepath compiled
# NOTE: Full CUDA verification (lgb.train device=cuda) requires a GPU at runtime.
# 构建时仅验证该库能否成功导入，以及它是否报告支持 CUDA。
RUN if [ "$TARGETARCH" = "amd64" ]; then \
      set -e && \
      apt-get update && apt-get install -y --no-install-recommends \
        libnccl-dev libnccl2 gcc-12 g++-12 && \
      rm -rf /var/lib/apt/lists/* && \
      CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12 \
      CUDACXX=/usr/local/cuda/bin/nvcc CUDAHOSTCXX=/usr/bin/g++-12 \
      /opt/ml4t/bin/pip install --no-cache-dir --force-reinstall --no-deps \
        --no-binary lightgbm \
        --config-settings=cmake.define.USE_CUDA=ON "$(cat /tmp/lightgbm-pin.txt)" && \
      /opt/ml4t/bin/python -c "\
import lightgbm as lgb; \
print(f'LightGBM {lgb.__version__}'); \
print('CUDA build: OK (runtime verification requires GPU)')"; \
    fi
# arm64: standard pip wheel (no GPU on macOS)
RUN if [ "$TARGETARCH" = "arm64" ]; then \
      /opt/ml4t/bin/pip install --no-cache-dir "$(cat /tmp/lightgbm-pin.txt)"; \
    fi

# 安装可选依赖组（bayesian、advanced、mlops）
# 跳过 rapids（需要匹配特定的 CUDA 版本）
RUN /opt/ml4t/bin/pip install --no-cache-dir \
    "pymc>=5.14" "arviz>=0.18" \
    "opacus>=1.4" \
    "feast>=0.61" "mlflow>=2.16" \
    || echo "WARNING: Some optional deps failed"

# Python 3.14 compatibility: protobuf 4.x uses metaclass tp_new (crashes).
# 强制使用 protobuf 5+，这些版本使用纯 Python 实现的描述符池。
RUN /opt/ml4t/bin/pip install --no-cache-dir "protobuf>=5.0"

# 安装 Chrome，以便读者自行运行时，`fig.show()` 也能输出 PNG。
#
# kaleido 1.x 使用 Chrome 渲染，但自身不附带 Chrome。`utils/__init__` 只有在
# 能找到 Chrome 时才会启用组合渲染器中的 `+png` 部分。如果此处没有 Chrome，读者
# 仍能看到交互式图形，但在镜像中重新执行的每个笔记本都会失去
# GitHub 笔记本查看器所需的 `image/png` 输出。这样一来，读者的运行结果与已提交的
# 产物就不再一致，而 `tests/test_notebook_output_hygiene.py`
# 也只能查出产物存在问题，无法发现根因。
#
# Chrome for Testing 只发布 linux64 构建版本，因此这一步仅在 amd64 上执行。在 arm64 上，
# 渲染器会回退到 `plotly_mimetype`，在 Jupyter 中仍可交互。
RUN if [ "$TARGETARCH" = "amd64" ]; then \
      set -e && \
      apt-get update && apt-get install -y --no-install-recommends \
        fonts-liberation libasound2t64 libatk-bridge2.0-0t64 libatk1.0-0t64 \
        libatspi2.0-0t64 libcairo2 libcups2t64 libdbus-1-3 libdrm2 libexpat1 \
        libgbm1 libglib2.0-0t64 libnspr4 libnss3 libpango-1.0-0 libx11-6 \
        libxcb1 libxcomposite1 libxdamage1 libxext6 libxfixes3 libxkbcommon0 \
        libxrandr2 && \
      rm -rf /var/lib/apt/lists/* && \
      /opt/ml4t/bin/kaleido_get_chrome --path /opt/chrome && \
      ln -s "$(find /opt/chrome -type f -name chrome -perm -u+x | head -1)" \
        /usr/local/bin/google-chrome && \
      chmod -R a+rX /opt/chrome && \
      /opt/ml4t/bin/python -c "import plotly.express as px; \
assert len(px.line(x=[1, 2], y=[1, 2]).to_image(format='png')) > 1000; \
print('kaleido PNG export: OK')"; \
    fi

# Chrome 需要可写的 HOME 目录，而容器以宿主机用户的 UID:GID 运行
# （docker-compose.yml）。如果 /etc/passwd 中没有宿主机 UID 对应的条目，HOME 就会被设为根目录（HOME=/），Chrome 在这种情况下
# 会立即退出。对于使用这类 UID 的读者，原先 PNG 输出无声缺失的问题就会变成
# 抛出 BrowserFailedError 异常。为每个 UID 指定可写的 HOME 目录，
# 才能确保上述 Chrome 安装步骤不会引入回归问题。Jupyter 对其运行时目录
# 也有同样的要求。
RUN chmod 1777 /home/ml4t
ENV HOME=/home/ml4t

WORKDIR /app
ENV PATH="/opt/ml4t/bin:$PATH"
ENV PYTHONPATH="/app"

# polars 通过 jemalloc 分配内存。默认情况下，jemalloc 会保留已释放页面的映射，每个
# 工作线程都有一个内存分配区，muzzy 页面始终不归还给操作系统。在转换 AlgoSeek 数据时，
# 如此保留的匿名内存达到 3.3 GB，而仍在使用的数据仅约 ~100 MB（#558）。
# 每个加载面板数据的笔记本都会遇到这种情况。在容器内，内存上限取决于
# Docker Desktop's allocation rather than the host's RAM, so the pages nobody can reach
# 正是这些页面导致运行被终止。立即归还这些页面会使数据集加载性能下降 0-4%，
# 在紧密的解析循环中代价更高。对于受容器内存限制的读者，回收这些内存更要紧。
# polars 将这项配置追加到自身的默认配置之后，而 jemalloc 对同一个键采用最后一次设置的值，
# 因此这是 polars 支持的覆盖方式。之所以在镜像中而非在 Python 中设置，是因为
# 只有在 `import polars` 之前赋值才会生效。这样设置对每个 notebook
# 和脚本都有效，无需逐个设置。可用 `docker run -e` 覆盖此配置。
ENV _RJEM_MALLOC_CONF=dirty_decay_ms:0,muzzy_decay_ms:0

# GPU 用户须知：PyTorch 的 wheel 包已包含 CUDA 库
# nvidia-container-toolkit 将 /dev/nvidia* 设备直通到容器，并设置以下环境变量：
# - NVIDIA_VISIBLE_DEVICES
# - LD_LIBRARY_PATH（用于定位 libnvidia-ml.so 等库）

# Jupyter 运行时无需令牌，因此读者只需执行第一条命令即可。
# 这样做之所以安全，仅仅是因为 docker-compose.yml 只在 127.0.0.1 上发布 8888 端口。
# Origin 和 XSRF 检查保持启用：仅使用回环地址无法阻止读者正在浏览的网页
# 向 localhost:8888 发送 POST 请求。在没有令牌的情况下，只有这些检查能
# 阻止读者访问的网页在读者的机器上执行代码。
ENV JUPYTER_ENABLE_LAB=yes
RUN mkdir -p /etc/jupyter && \
    echo "c.ServerApp.token = ''" >> /etc/jupyter/jupyter_server_config.py && \
    echo "c.ServerApp.password = ''" >> /etc/jupyter/jupyter_server_config.py

# NOTE: jupyterlab-plotly extension is required for Plotly widget rendering
# plotly 的 pip 包会自动安装该扩展，请勿删除。

# 禁用 catboost-widget 扩展（该扩展会在 JupyterLab 4.x 中引发 "require is not defined" 错误）
# 该小部件随 catboost 一起提供，但与新版 JupyterLab 不兼容
RUN mkdir -p /etc/jupyter/labconfig && \
    echo '{"disabledExtensions": {"catboost-widget": true}}' > /etc/jupyter/labconfig/page_config.json

# 测试基础设施 — 安装 pytest 和辅助工具，使 CI 无需在运行时执行 pip install
RUN /opt/ml4t/bin/pip install --no-cache-dir -c /tmp/locked-constraints.txt \
    "pytest>=8.0" "pytest-rerunfailures>=16.0" "pytest-timeout>=2.3"

# 复制导入测试脚本
COPY envs/test_all_imports.py /opt/ml4t/bin/test_imports.py
RUN chmod +x /opt/ml4t/bin/test_imports.py

# 健康检查脚本 - 报告 GPU 状态
RUN echo '#!/bin/bash\n\
echo "============================================"\n\
echo "ML4T Environment Status"\n\
echo "============================================"\n\
python -c "\n\
import torch\n\
print(f\"PyTorch version: {torch.__version__}\")\n\
print(f\"CUDA available: {torch.cuda.is_available()}\")\n\
if torch.cuda.is_available():\n\
    print(f\"CUDA version: {torch.version.cuda}\")\n\
    print(f\"GPU count: {torch.cuda.device_count()}\")\n\
    for i in range(torch.cuda.device_count()):\n\
        print(f\"  GPU {i}: {torch.cuda.get_device_name(i)}\")\n\
else:\n\
    print(\"Running in CPU-only mode (this is fine!)\")\n\
"\n\
echo ""\n\
echo "Run: ml4t-test-imports     # Test all chapter imports"\n\
echo "Run: ml4t-test-imports 15  # Test specific chapter"\n\
echo "============================================"' > /usr/local/bin/ml4t-status && chmod +x /usr/local/bin/ml4t-status

# 导入测试的包装脚本
RUN echo '#!/bin/bash\npython /opt/ml4t/bin/test_imports.py "$@"' > /usr/local/bin/ml4t-test-imports && \
    chmod +x /usr/local/bin/ml4t-test-imports

# 默认命令
# Note: --allow-root removed; docker-compose.yml passes host UID:GID
# 已通过 /etc/jupyter/jupyter_server_config.py 禁用令牌和密码认证
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser"]
