# ML4T 基准测试环境
# 存储基准测试：Parquet、DuckDB、HDF5 和数据库客户端
#
# Usage:
#   docker compose build benchmark
#   docker compose run --rm benchmark python 02_financial_data_universe/18_storage_benchmark_database.py
#
# Note: ArcticDB excluded (no Linux ARM64 wheels on PyPI)
# 在 x86 系统上使用 benchmark-full 配置运行 ArcticDB 基准测试

FROM python:3.14-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# 安装系统依赖。
# 要在 linux/arm64 上从 sdist 构建 questdb 的 Python 客户端，
# 需要较新的 Rust 工具链（PyPI 没有为该客户端提供 Linux arm64 wheel 包）。Debian
# 提供的 `cargo` 版本太旧，因此我们安装 rustup，使 questdb-rs
# 在 amd64（有现成的 wheel 包）和 arm64（从 sdist 构建）上都能成功编译。
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libhdf5-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# 安装 rustup，以便使用最新的 Rust 工具链构建 questdb-rs。
ENV CARGO_HOME=/opt/cargo \
    RUSTUP_HOME=/opt/rustup \
    PATH=/opt/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
        sh -s -- -y --default-toolchain stable --profile minimal

# 安装 uv，以便快速管理软件包
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# 创建非 root 用户
RUN useradd -m -s /bin/bash ml4t

# 创建虚拟环境
RUN python -m venv /opt/ml4t

# 复制并安装依赖
WORKDIR /build
COPY envs/benchmark/pyproject.toml /build/
COPY pyproject.toml uv.lock /build/root/

# 从 uv.lock 生成锁定确切版本的依赖约束，使此镜像能够复现
# 读者通过 `uv sync` 获得的锁定环境（版本信息的唯一依据是
# uv.lock），做法与 envs/ml4t/Dockerfile 相同。如果没有这份约束，下面的依赖解析步骤
# 就会在构建时自由选择最新的兼容版本，导致实际安装的版本偏离
# 锁定版本。例如，锁文件指定的是 pandas 2.3.3，实际却装了 pandas 3.0.2，而 pandas 3
# 在 PyTables 中存储 `symbol` 列时，每行多占 ~8 字节，使第 2 章 HDF5
# 基准测试测得的同一份面板数据的存储大小从 71 MB 增至 79 MB，导致 §2.4 中的数值
# 恰恰无法在笔记本指定读者使用的镜像中复现。
# 只对锁文件中列出的包锁定版本。此镜像自身的额外依赖（
# 数据库客户端和 pykx）未列入锁文件，其版本由依赖解析器自由选择。
# kaleido 不纳入这份约束：此镜像有意将其版本限制为 <1.0（1.x 需要
# 此镜像未包含的 Chrome 运行时，笔记本中的 fig.write_image 调用
# 正因如此才放在 try/except 中），而锁文件指定的版本是 1.3.0。
# kaleido 只影响静态图像导出，不会影响任何基准测试数值，因此以镜像设定的
# 版本上限为准，依赖约束不再限定它的版本。
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN cd /build/root && uv export --frozen --no-emit-project --no-hashes --format requirements-txt \
      | grep -iE '^[a-z0-9._-]+==' \
      | grep -viE '^kaleido==' \
      > /tmp/locked-constraints.txt

# 一次性安装所有依赖。我们有意不采用
# 安装失败时移除 questdb 的回退方案。构建成功的镜像必须包含
# pyproject.toml 中声明的每个数据库客户端，这样用户就不会在运行时遇到
# `ModuleNotFoundError`.
RUN /opt/ml4t/bin/pip install --no-cache-dir pip setuptools wheel && \
    /opt/ml4t/bin/pip install --no-cache-dir -c /tmp/locked-constraints.txt /build && \
    /opt/ml4t/bin/pip install --no-cache-dir -c /tmp/locked-constraints.txt \
        "pytest>=8.0" "pytest-timeout>=2.3" "papermill>=2.6" "jupytext>=1.16"

WORKDIR /app
ENV PATH="/opt/ml4t/bin:$PATH"
ENV PYTHONPATH="/app"

# Jupyter 配置
ENV JUPYTER_ENABLE_LAB=yes
# 与 envs/ml4t/Dockerfile 一样，此处不使用令牌。这样做之所以安全，仅仅是因为 compose 将
# 发布的端口绑定到 127.0.0.1。Origin/XSRF 检查仍然启用，详见该文件。
RUN mkdir -p /etc/jupyter && \
    echo "c.ServerApp.token = ''" >> /etc/jupyter/jupyter_server_config.py && \
    echo "c.ServerApp.password = ''" >> /etc/jupyter/jupyter_server_config.py

# 平台检测脚本
RUN echo '#!/bin/bash\n\
ARCH=$(uname -m)\n\
echo "============================================"\n\
echo "ML4T Benchmark Environment"\n\
echo "============================================"\n\
echo "Platform: $(uname -s) $ARCH"\n\
echo ""\n\
if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then\n\
    echo "Running on ARM64 (Apple Silicon compatible)"\n\
    echo "ArcticDB: Not available (use benchmark-full on x86)"\n\
else\n\
    echo "Running on x86_64"\n\
    echo "ArcticDB: Use benchmark-full profile for full benchmarks"\n\
fi\n\
echo ""\n\
echo "Available benchmarks:"\n\
echo "  - Parquet (PyArrow)"\n\
echo "  - DuckDB"\n\
echo "  - HDF5 (PyTables)"\n\
echo "  - ClickHouse"\n\
echo "  - TimescaleDB"\n\
echo "  - QuestDB"\n\
echo "  - InfluxDB"\n\
echo "============================================"' > /usr/local/bin/benchmark-status && chmod +x /usr/local/bin/benchmark-status

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser"]
