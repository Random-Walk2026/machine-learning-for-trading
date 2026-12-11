# ML4T Python 3.12 环境（仅限 x86）
# 适用于尚不支持 Python 3.14 的包：gensim、signatory、esig、pycausalimpact
# 也适用于在 Python 3.14 下遇到 torch CUDA 导入错误的笔记本
#
# Covers:
#   Ch05 NB01 (timegan)              — Python 3.14 下的 torch CUDA 错误
#   第05章 笔记本03 (sigcwgan_signatures)  — signatory, esig
#   Ch05 NB07 (dp_gan)               — Python 3.14 下的 torch CUDA 错误
#   Ch09 NB06 (path_signatures)      — signatory
#   Ch09 NB12 (wasserstein_regimes)  — esig
#   第10章 笔记本01 (word2vec_training)    — gensim
#   Ch10 NB02 (asset_embeddings)     — gensim
#   Ch10 NB03 (sentiment_evolution)  — gensim
#   第12章 笔记本10 (shap_nlp_sentiment)   — torch CUDA + shap
#   第14章 笔记本06 (conditional_autoencoder) — torch CUDA + shap
#   Ch15 NB06 (fed_announcement_bsts) - tfcausalimpact 位于隔离环境 /opt/bsts 中
#
# 此环境不包含 Ch21 的 deep_hedging_pfhedge：pfhedge 是主依赖项，其 0.22.0 版
# 在 Python 3.14 和 numpy 2.3.5 下可以正常导入并完成定价，因此该笔记本在
# 默认镜像中运行，并声明使用 `ml4t-gpu`。
#
# Usage:
#   docker compose --profile py312 run --rm py312 python 10_text_feature_engineering/01_word2vec_training.py

FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    libhdf5-dev \
    pkg-config \
    wget \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN useradd -m -s /bin/bash ml4t
RUN python -m venv /opt/ml4t
RUN /opt/ml4t/bin/pip install --no-cache-dir pip setuptools wheel

WORKDIR /build
COPY envs/py312/pyproject.toml /build/
COPY pyproject.toml uv.lock /build/root/

# 从 uv.lock 生成固定各包确切版本的约束文件，使此镜像能复现
# 读者通过 `uv sync` 获得的锁定环境，做法与 envs/ml4t 和
# envs/benchmark 相同。此前缺少这一约束，镜像构建时会自由解析依赖，导致实际版本偏离
# lock: the published image carries numpy 2.4.6 where the lock pins 2.3.5,
# pyarrow 为 25.0.0，而锁文件固定为 23.0.1；polars 为 1.42.1，而锁定版本为 1.41.1；plotly 为
# 6.9.0，而锁定版本为 6.7.0；ml4t-diagnostic 的版本也比锁文件中的更旧。
# 因此，使用容器的读者和使用 `uv sync` 的读者实际运行的
# 库版本并不相同。
#
# 只有 kaleido 不按锁文件固定版本：此处将其限制为 <1.0，因为 1.x
# 需要 Chrome 运行时，而此镜像未包含它（因此将 fig.write_image 调用放在
# try/except 中）。这一例外及其原因均与
# envs/benchmark/Dockerfile 相同。
# 仅固定锁文件中列出的包的版本。此镜像中仅用于 3.12 的额外依赖项
# （gensim、signatory、esig、pyrecombine、roughpy）均未列入锁文件，因此
# 可自由解析其版本。
RUN cd /build/root && uv export --frozen --no-emit-project --no-hashes --format requirements-txt \
      | grep -iE '^[a-z0-9._-]+==' \
      | grep -viE '^kaleido==' \
      > /tmp/locked-constraints.txt && \
    test -s /tmp/locked-constraints.txt
RUN uv pip install --python /opt/ml4t/bin/python --no-cache \
    --constraint /tmp/locked-constraints.txt /build

# 供 Ch05/Ch09 笔记本使用的路径签名工具栈（signatory + esig），仅支持 x86。
# 安装 numpy 时也应用该约束，否则这一步会立即使上述
# 版本锁定失效。已发布镜像中的 numpy 正是在这一步被升级到了 2.4.6。
RUN /opt/ml4t/bin/pip install --no-cache-dir --no-build-isolation "signatory>=1.2" && \
    /opt/ml4t/bin/pip install --no-cache-dir --no-deps "esig>=1.0" && \
    /opt/ml4t/bin/pip install --no-cache-dir -c /tmp/locked-constraints.txt \
        "numpy>=2,<2.5" "pyrecombine>=1.0" "roughpy>=0.2"

# tfcausalimpact 要求使用 pandas<=2.2 和 NumPy 1.x，而上面的路径签名工具栈
# 要求使用 NumPy 2.x。为使这两组依赖都能正常工作，在供读者使用的同一镜像中
# 为它们分别配置彼此隔离的解释器。
RUN python -m venv /opt/bsts
COPY envs/py312/bsts-pyproject.toml /build/bsts/pyproject.toml
RUN uv pip install --python /opt/bsts/bin/python --no-cache /build/bsts && \
    /opt/bsts/bin/python -m ipykernel install --prefix=/opt/bsts --name python3 \
        --display-name "Python 3.12 (BSTS)" && \
    /opt/bsts/bin/python -c "import importlib.metadata as m; import causalimpact; assert m.version('tfcausalimpact') == '0.0.18'"
COPY envs/py312/kernels/bsts-quiet/kernel.json /opt/bsts/share/jupyter/kernels/bsts-quiet/kernel.json

# 测试基础设施 — 预装 pytest 和辅助工具，CI 无需在运行时执行 pip install
RUN /opt/ml4t/bin/pip install --no-cache-dir -c /tmp/locked-constraints.txt \
    "pytest>=8.0" "pytest-timeout>=2.3"

WORKDIR /app
ENV PATH="/opt/ml4t/bin:$PATH"
ENV PYTHONPATH="/app"

# polars 通过 jemalloc 分配内存。jemalloc 默认保留已释放内存页的映射，每个
# 工作线程各有一个分配区，muzzy 状态的内存页始终不会归还给操作系统。转换 AlgoSeek 数据时，
# 实际在用的数据仅有 ~100 MB，保留的匿名内存却达到了 3.3 GB（#558）。
# 每个加载面板数据的笔记本都会受到这种内存保留行为的影响。容器内的内存上限取决于
# Docker Desktop's allocation rather than the host's RAM, so the pages nobody can reach
# 正是这些内存页导致运行中的进程被终止。立即归还这些页会使数据集加载产生 0-4% 的额外开销，
# 在紧凑的解析循环中开销更大。对于受容器内存限制的读者，腾出内存更重要。
# polars 将此配置追加到自身的默认配置之后，而 jemalloc 对每个键采用最后设置的值，
# 因此这是 polars 支持的覆盖方式。将配置设在镜像中而非 Python 中，因为
# 只有在 `import polars` 之前赋值才会生效。在镜像中设置一次即可覆盖所有笔记本
# 和脚本，无需在每个文件中单独设置。可使用 `docker run -e` 覆盖此配置。
ENV _RJEM_MALLOC_CONF=dirty_decay_ms:0,muzzy_decay_ms:0
ENV JUPYTER_ENABLE_LAB=yes

# 与 envs/ml4t/Dockerfile 一样，此处不使用令牌。这种做法之所以安全，仅仅是因为 compose 将
# 对外发布的端口绑定到 127.0.0.1。Origin/XSRF 检查仍然启用，详见该文件。
RUN mkdir -p /etc/jupyter && \
    echo "c.ServerApp.token = ''" >> /etc/jupyter/jupyter_server_config.py && \
    echo "c.ServerApp.password = ''" >> /etc/jupyter/jupyter_server_config.py

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser"]
