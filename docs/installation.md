<a id="installation-guide"></a>

# 安装指南

本指南介绍如何配置 Docker 来运行 ML4T 笔记本。Docker Hub 提供预先构建好的镜像，因此几分钟内就可以开始运行。

---

<a id="before-you-begin"></a>

## 开始之前

本指南里的命令都应输入你自己计算机的**终端**。GitHub 网页负责存放代码；要让自己的计算机下载和运行代码，请使用终端。

| 平台 | 如何打开终端 |
| ---------- | ------------------------ |
| **Windows** | 打开“开始”菜单，输入 `PowerShell`，然后打开 *Windows PowerShell*。下文有些操作需要*以管理员身份运行*，请右键点击程序并选择“以管理员身份运行”。PowerShell 只在**配置 WSL2** 时使用。WSL2 准备好后，本指南的其余命令都要输入其提供的 **Ubuntu** 终端，请勿输入 PowerShell。 |
| **macOS** | “应用程序”→“实用工具”→*终端（Terminal）* |
| **Linux** | 按 `Ctrl+Alt+T`，或搜索 *Terminal（终端）* |

对于以下代码块中的命令，在终端提示符后一行一行输入，每行输入完按回车：

```bash
git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
```

请按原样输入命令选项。`--install` 是两个短横线紧接单词，中间没有空格。`wsl -- install` 是另一条命令，无法完成这里的操作。

如果系统提示找不到命令，对应工具还未安装。Windows 可以通过 [Git for Windows](https://git-scm.com/download/win) 安装 `git`，macOS 则通过 Xcode 命令行工具（`xcode-select --install`）安装。

<a id="what-you-need-before-either-path"></a>

### 两种安装方式都应先确认的准备条件

|  | 使用 Docker | 使用本地 `uv` 环境 |
| --- | --- | --- |
| `git` | 是 | 是 |
| Docker Desktop 或 Docker Engine | 是 | 否 |
| **C/C++ 编译器与 Python 头文件** | 无须另装，镜像已包含两者 | **是** |
| 磁盘空间 | 镜像约 13 GB，数据约 4 GB | 环境约 11 GB，数据约 4 GB，另有 Git 历史约 1 GB |

本地安装必须有编译器，缺少它也是初次安装最常见的失败原因。锁定版本的依赖中，有十二个没有发布 Python 3.14 的 wheel 安装包，因此 `uv` 要从源码构建它们；其中六个涉及 C 或 C++（`scikit-learn`、`shap`、`hmmlearn`、`ruptures`、`econml`、`causalml`）。缺少编译器时，`uv sync` 会中止并报错：

```
error: command 'c++' failed: No such file or directory
```

请先安装编译器：

```bash
sudo apt install build-essential python3-dev   # 适用于 Ubuntu、Debian，以及 WSL2 内的这些系统
xcode-select --install                         # macOS
```

**macOS 还需要 OpenMP 运行库。缺少它不会在 `uv sync` 时出错，问题会在后面才出现。** LightGBM 的 wheel 链接到 `libomp`，macOS 默认不提供，编译器工具也不安装。缺少它时，环境本身能顺利构建，但第 12 章第一次导入库就会报错：

```
OSError: dlopen(.../lightgbm/lib/lib_lightgbm.dylib): Library not loaded: @rpath/libomp.dylib
```

本项目支持通过 [Homebrew](https://brew.sh) 安装，而全新的 macOS 也未预装 Homebrew。如果在 `PATH` 中还找不到 `brew`，请先安装它。安装程序只打印设置 PATH 的说明，不会替你执行。下方的 `eval` 就是它要求你运行的命令，此处给出 Apple Silicon 的路径（Intel 机器使用 `/usr/local/bin/brew`）：

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
eval "$(/opt/homebrew/bin/brew shellenv)"      # 将 brew 加入当前 shell 的 PATH
brew install libomp                            # macOS，两种芯片均适用
```

如果发行版自带的 `python3` 已是 3.14 或更新版本，另一项必要条件是 `python3-dev`；Ubuntu 26.04 是第一个出现这种情况的版本。只有已安装的解释器全都不满足项目最低版本要求时，`uv` 才会下载自己管理的 CPython；系统解释器满足条件时，`uv` 会用它编译。Debian 和 Ubuntu 的系统解释器不随附头文件，因此每次源码构建都会因以下错误而终止：

```
fatal error: Python.h: No such file or directory
```

如果发行版自带的 Python 较旧，例如 Ubuntu 24.04，装不装这个头文件包对项目构建没有影响：`uv` 会下载自己的 CPython，随附相应头文件。两种情况下把前述两个包都装上都是正确做法。

**使用 Docker 可以免去这些安装步骤**，因为镜像自带工具链。WSL2 不能免去它们：在 WSL2 内创建本地 `uv` 环境仍然属于 Linux 安装，需要与原生 Linux 一样的两个软件包。WSL2 绕开的是无法正常完成的原生 *Windows* 构建，详见[平台支持](#platform-support)。

---

<a id="platform-support"></a>

## 平台支持

| 平台 | ml4t | py312 | 基准测试 | GPU |
| ------------------------- | :----: | :------: | :---------: | :---: |
| **Linux x86_64** | ✅ | ✅ | ✅ | ✅* |
| **Windows 11（WSL2）** | ✅ | ✅ | ✅ | ✅* |
| **Intel 芯片的 macOS** | ✅ | ✅ | ✅ | - |
| **Apple Silicon 芯片的 macOS** | ✅ | † | ✅ | - |

\* 需要 NVIDIA GPU 及 nvidia-container-toolkit。† `ml4t-py312` 仅提供 amd64 版本。它没有 Apple Silicon 原生构建，但可使用 Rosetta 模拟运行，见 [Py312 镜像](#py312-image-specific-notebooks)。

表格说的是 **Docker 镜像**，表中四类平台均可使用。本地 `uv` 安装支持的平台较少：支持 Linux、Apple Silicon 和 WSL2（按 Linux 方式安装），不支持 Intel Mac 或原生 Windows Python。

> **Windows：请使用 WSL2，勿在 PowerShell 中运行项目。** 无论选择 Docker，还是
> 选择本地 `uv` 环境，Windows 上的项目都在 WSL2 里运行。直接装入 Windows Python
> 不受支持，也无法成功：解析出的依赖包含 `scikit-learn 1.6.1`，它没有适用于 Windows 的
> Python 3.14 wheel，即便机器已经安装 Visual Studio Build Tools，
> 从源码构建也会在中途失败。在 WSL2 中可以采用上文所述的 Linux 方案，
> 那才是本项目经过测试的安装路径。

> **macOS：安装方式取决于芯片类型。** 在 **Apple Silicon** 上请使用本地 `uv`
> 环境。它借助 Xcode 命令行工具进行原生构建。在这些机器上，只有两类任务值得加装 Docker：
> 十二本没有 arm64 构建的 `ml4t-py312` 笔记本，以及第
> 2 章使用容器数据库的基准测试。在
> **Intel Mac** 上，Docker 是唯一选择。PyTorch 已经停止为 macOS x86_64 发布
> wheel，`uv sync` 会立即终止，并显示 `Distribution torch==2.10.0 ... doesn't have a
> source distribution or wheel for the current platform`。改变配置也不能绕过这一限制。
> 详见 [macOS](#macos)。

<a id="which-image-do-i-need"></a>

### 我需要哪个镜像？

| 镜像 | 覆盖范围 | 平台 |
| ------- | ---------------- | ----------- |
| **ml4t** | 全部章节（第 01 至第 27 章）及全部 9 个案例研究 | amd64 和 arm64 |
| **ml4t-py312** | 第 05 章 NB01/03/07、第 09 章 NB06/12、第 10 章 NB01-03、第 12 章 NB10、第 14 章 NB06、第 15 章 NB06（signatory、esig、gensim、tfcausalimpact） | 仅 amd64 |
| **benchmark** | 第 02 章存储基准测试（DuckDB、HDF5、数据库客户端） | amd64 和 arm64 |
| **rapids** | 第 12 章 GBM 的 GPU 基准测试（RAPIDS cuML、LightGBM CUDA） | amd64 加 NVIDIA GPU |

**多数读者只需要 `ml4t`。** 其他镜像用于特定笔记本。

**Apple Silicon 用户：** `signatory` 和 `esig` 没有 ARM64 构建，因此 `ml4t-py312` 笔记本不能原生运行。这些笔记本发布时都已执行过，可以直接阅读；[Py312 镜像](#py312-image-specific-notebooks)也介绍了如何用 Rosetta 运行。书中其他内容无须这种模拟。

---

<a id="quick-start-all-platforms"></a>

## 快速开始（所有平台）

```bash
# 1. 克隆仓库
git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
cd machine-learning-for-trading

# 2. 复制环境配置模板。默认值可以直接使用，
#    开始时不必修改任何配置。
cp .env.example .env

# 3. 从 Docker Hub 拉取预构建镜像
docker compose pull ml4t

# 4. 验证安装：每个组件会显示一行 PASS/FAIL；就绪时退出状态为 0
docker compose run --rm ml4t python scripts/verify_installation.py

# 5. 启动 Jupyter Lab，它会在当前终端持续运行，请保持该终端开启。
docker compose up ml4t
```

然后在浏览器中打开 **http://localhost:8888**。这是浏览器地址，不是要输入终端的命令。在 Windows 上，即使第 5 步是在 Ubuntu 中运行，也请使用平时的 Windows 浏览器打开网址。

**安装完成。** 无须自行构建，Docker 会拉取预先构建好的镜像（x86 约 12 GB，ARM64 约 3 GB）。

如果只想运行一本笔记本而不想打开 Jupyter，请指定它的 `.py` 文件。下面的示例会下载所需因子数据，约需几分钟：

```bash
docker compose run --rm ml4t python 01_process_is_edge/factor_regimes.py
```

如果倾向于在本地构建镜像，或需要修改环境，可改用：

```bash
docker compose build ml4t    # x86 约 45 分钟，ARM64 约 15 分钟
```

---

<a id="verify-your-installation"></a>

## 验证安装

这就是上方“快速开始”的第 4 步，两种安装方式使用相同的验证脚本。打开笔记本前应先运行它，确认所需库都能导入、运行环境已正确连通。

```bash
# Docker（推荐）
docker compose run --rm ml4t python scripts/verify_installation.py

# 本地 uv 环境
uv run python scripts/verify_installation.py
```

对每个组件，脚本会显示一行 `PASS` 或 `FAIL`，最后给出汇总。检查项包括核心库、PyTorch 与 CUDA、从仓库根目录导入模块、绘图和数据路径。**所有行均显示 PASS，即可开始。** 若显示 FAIL，会指明缺少哪一项，参见下文[故障排查](#troubleshooting)。

---

<a id="platform-specific-setup"></a>

## 各平台的安装步骤

### Ubuntu / Linux

共三步，中间一步不用输入命令，请按顺序操作。

1. **安装 Docker Engine 并将自己的账户加入 `docker` 用户组。** 两行命令均需 `sudo`，系统会要求输入密码：
   ```bash
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker $USER
   ```

2. **注销桌面会话，然后重新登录。** 这是必做步骤，系统不会主动提醒。用户组成员身份在会话开始时读取，刚才输入命令的 shell 仍未获得新身份。`newgrp docker` 只能临时解决当前这一个 shell 的问题。跳过重新登录是 Linux 上最常见的安装失误之一，却不容易从报错文字看出来：之后所有 `docker` 命令都会报 `permission denied while trying to connect to the docker
   API`，提示里写的是套接字，不会直接告诉你新的用户组权限尚未生效。

3. **重新登录后打开新终端，验证安装：**
   ```bash
   docker run --rm hello-world
   docker compose version
   ```
   `hello-world` 必须打印“Hello from Docker!”，`docker compose version` 必须打印版本号且不报错，之后再继续。若系统完全找不到 `docker compose`，请用 `sudo apt install docker-compose-plugin` 安装插件。

**Docker Desktop for Linux 是另一种产品**，此处无须安装。上面的 `get.docker.com` 脚本安装的是 compose 文件所用的 Docker Engine。如果已经使用 Docker Desktop，可以继续使用，命令相同。

<a id="windows-11-wsl2"></a>

### Windows 11（WSL2）

Windows 上的 Docker Desktop 在 WSL2 内运行引擎。Docker Desktop 启动之前，WSL2 必须已经正常工作。请依次完成第 1-3 步，切勿跳过重启。

0. **确认硬件虚拟化已经启用。** 没有虚拟化 WSL2 就无法运行，部分机器默认将其关闭。按 `Ctrl+Shift+Esc` → *Performance（性能）* → *CPU*，查看 **Virtualization（虚拟化）** 一项。

   - **Enabled（已启用）**：继续第 1 步。
   - **Disabled（已禁用）**：进入 BIOS/UEFI 设置，启用 *Intel VT-x*、*AMD-V* 或 *Virtualization Technology*。进入设置的按键随厂商而异，常见做法是在开机时按 `F2`、`F10` 或 `Del`。只有这里显示 Enabled 后，后续操作才能生效。

1. **安装 WSL2 和 Linux 发行版。** **以管理员身份**打开 PowerShell：
   ```powershell
   wsl --install -d Ubuntu
   ```

   两个短横线，中间不留空格：使用 `--install`，不要写成 `-- install`。请保留 `-d Ubuntu`；省略后，一些 Windows 版本只会安装 WSL 运行时，不会安装任何 Linux 发行版。

   若这台机器从未安装 WSL，本次运行通常会启用相关 Windows 功能并安装 WSL 运行时，**尚未安装 Ubuntu**。系统会打印 `Changes will not be
   effective until the system is rebooted`，不提及发行版。这是正常过程，第 3 步会完成剩余安装。

2. **重新启动计算机。** 此步必须执行。`wsl --install` 启用的 Windows 功能需重启才会生效，Windows 不一定提示。如果命令打印 `The operation completed successfully`，请现在重启。

   重启之后不会自动打开任何程序。

3. 在管理员 PowerShell 中**再次运行相同的命令**：
   ```powershell
   wsl --install -d Ubuntu
   ```
   这次应看到 `Downloading: Ubuntu`、`Installing: Ubuntu` 和 `Distribution
   successfully installed`。若首次运行已经装好了 Ubuntu，再次运行只会提示已安装，不更改现有系统。

   在“开始”菜单中打开 **Ubuntu**。首次启动会要求创建用户名和密码；输入密码时屏幕不显示字符，属于正常现象。

4. **安装 Docker 前先验证 WSL2。** 在 PowerShell 中运行：
   ```powershell
   wsl --list --verbose
   ```
   应看到 `Ubuntu`、`STATE  Running`（或 `Stopped`）及 `VERSION  2`。如果出现 `Windows Subsystem for Linux has no installed distributions`，说明第 3 步尚未完成，请重新运行。如果 `VERSION` 显示 `1`，请执行 `wsl --set-version Ubuntu 2`。

5. **提高 WSL2 内存上限** *（可选；大多数章节使用默认值即可，只有遇到笔记本内存不足时才需要调整）*。WSL2 默认只可用主机内存的 50%，对某些大数据笔记本可能不够。`%USERPROFILE%\.wslconfig` 位于 **Windows** 用户主目录，须从 **Windows** 的普通 PowerShell 窗口创建，无须管理员权限，不要在 Ubuntu 内执行。粘贴以下一行，生成建议配置：
   ```powershell
   Set-Content -Path "$env:USERPROFILE\.wslconfig" -Value "[wsl2]`nmemory=12GB`nswap=4GB"
   ```
   写出的文件内容为：
   ```ini
   [wsl2]
   memory=12GB
   swap=4GB
   ```
   随后从 PowerShell 运行 `wsl --shutdown` 重启 WSL，再重新打开终端，使配置生效。

6. **安装 Docker Desktop。** 它是**通过浏览器下载的 Windows 程序**。在 Edge 或 Chrome 中打开 [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/)，点击 **Download for Windows**，然后运行下载的 `Docker Desktop
   Installer.exe`。请勿把 `docker.com/...` 输入 PowerShell 或 Ubuntu 终端，那是网页链接。

   先确认 `wsl --list --verbose` 已经列出 `VERSION 2` 发行版，再安装 Docker Desktop。如果 WSL2 后端无法工作，Docker Desktop 会一直停在“Starting the Docker Engine…”界面。

   - 在 Settings → General 下，确认已勾选 “Use WSL 2 based engine”
   - 在 Settings → Resources → WSL Integration 下，启用自己的 Ubuntu 发行版
   - 在 Settings → Resources 下，至少分配 8 GB 内存和 60 GB 磁盘

7. **验证 Docker Desktop 的集成设置**：打开 WSL 的 Ubuntu 终端并运行：
   ```bash
   docker version
   ```
   如果提示 “Cannot connect to the Docker daemon”，说明此发行版未启用 Docker Desktop 的 WSL 集成。请检查上面的第 6 步。

8. **在 WSL 内克隆仓库**，避免放到 Windows 驱动器上，运行会快得多：
   ```bash
   cd ~
   git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
   cd machine-learning-for-trading
   cp .env.example .env
   docker compose pull ml4t
   ```

**重要提示**：`docker` 命令始终应在 WSL 终端（Ubuntu）中运行。Docker Desktop 会向 WSL 发行版提供 Docker 套接字，直接在 Windows PowerShell 或命令提示符中调用 Docker CLI 的行为可能不同。

**提示**：在 WSL 中将仓库放在 `~/machine-learning-for-trading`，避免放到 `/mnt/c/...` 下。WSL 通过 9P 协议桥接访问 Windows 驱动器，顺序写入 512 MB 的耗时约为在本地文件系统的 8 倍，创建两千个小文件约为 240 倍，读取它们的元数据约为 470 倍。`git clone` 和 `uv sync` 几乎全是小文件与元数据操作，因此后两个倍数才是读者实际会感受到的开销。在 Windows 资源管理器中可通过 `\\wsl$\Ubuntu\home\<username>\machine-learning-for-trading` 访问 WSL 文件。

### macOS

**Apple Silicon：使用本地 `uv` 方案。** 主环境的组件要么有 arm64 wheel，要么可以像 Linux 一样，在 Xcode 命令行工具的支持下从源码构建，因此日常使用无须额外安装 Docker 镜像。请转到[使用 uv 配置本地环境](#local-setup-with-uv-alternative-to-docker)，项目在每次发布前都会在真实硬件上走通这套步骤。这类机器仍有两项任务需要 Docker：十二本完全没有 arm64 构建的 `ml4t-py312` 笔记本，详见 [Py312 镜像](#py312-image-specific-notebooks)；以及第 2 章的存储基准测试，需要对作为容器运行的数据库进行比较。其他内容均使用 `uv`。

下列命令均输入 **Terminal（终端）**，可通过“应用程序 → 实用工具 → 终端”打开。其中两步不能以终端提示符重新出现作为操作完成的标志，请按顺序执行，不要一次粘贴整个代码块。

1. **安装 Xcode 命令行工具**：如果 `xcode-select -p` 还不能输出路径，请运行：
   ```bash
   xcode-select --install
   ```
   该命令会**弹出对话框**并立即返回终端提示符，下载仍在后台继续。点击 *Install（安装）*、接受许可协议，并**等待对话框显示完成**，一般需要数分钟。如果提前做后续步骤，机器仍没有编译器，`uv sync` 会因 `error: command 'c++' failed` 中止。待 `xcode-select -p` 打印 `/Library/Developer/CommandLineTools` 后再继续。

2. **安装 Homebrew**：如果 `brew --version` 没有显示版本号，请先安装 Homebrew。新装 macOS 没有 Homebrew，下文的 `brew install` 需要它：
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   eval "$(/opt/homebrew/bin/brew shellenv)"   # Intel 芯片使用 /usr/local/bin/brew
   ```
   安装程序会要求输入密码，随后**打印 PATH 配置说明，不会自动应用**。`eval` 就是它要求执行的那一行，仅在当前 shell 中把 `brew` 加入 `PATH`。

3. **安装 OpenMP 运行库。** macOS 自身不带它，Xcode 的工具也不会安装它。缺少它时环境仍能顺利构建，但第 12 章一开始导入模块就会报 `Library not loaded: @rpath/libomp.dylib`：
   ```bash
   brew install libomp
   ```

4. **安装 `uv`，克隆仓库并构建环境：**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source $HOME/.local/bin/env    # 安装程序提供的命令，在当前 shell 中立即将 uv 加入 PATH
   git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
   cd machine-learning-for-trading
   cp .env.example .env           # 默认配置可直接使用，开始时无须修改
   uv sync                        # 约 300 个软件包，约占 11 GB，其中十二个需要从源码编译
   ```

5. **验证安装**：运行下列命令，检查返回 PASS 还是 FAIL：
   ```bash
   uv run python scripts/verify_installation.py
   ```

**Intel Mac 在本机只能使用 Docker。** PyTorch 没有提供 macOS x86_64 wheel，因此无法在此硬件上使用 `uv` 方案。`ml4t` 镜像为 amd64 构建，可以运行，具体步骤如下：

1. **下载并安装 Docker Desktop。** 请在浏览器打开 [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/)，选择 **Intel chip** 的 Mac 应用下载项，并运行安装程序。在 Settings → Resources 中分配至少 4 个 CPU、8 GB 内存和 64 GB 磁盘。镜像加数据大约占其中 17 GB。
2. **启动 Docker Desktop 并等待它就绪**，然后在终端检查引擎确实已经启动。`docker version` 的输出必须含有 **Server** 部分，如果只有 Client 部分，请暂缓下一步：
   ```bash
   docker version
   ```
3. **克隆仓库并拉取镜像：**
   ```bash
   git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
   cd machine-learning-for-trading
   cp .env.example .env           # 默认配置可直接使用，开始时无须修改
   docker compose pull ml4t
   ```
4. **验证安装：**
   ```bash
   docker compose run --rm ml4t python scripts/verify_installation.py
   ```

若这台机器的内存或磁盘紧张，改用 Linux 主机或云主机会更从容，安装方法与上文的 Linux 步骤一致。

---

<a id="gpu-support-nvidia"></a>

## GPU 支持（NVIDIA）

深度学习章节（第 05、10、13、14、21 章）可受益于 GPU 加速。这需要支持 CUDA 的 NVIDIA GPU。

<a id="requirements"></a>

### 环境要求

- NVIDIA GPU（GTX 1060 或以上）
- NVIDIA 驱动 525 或更新版本（用于 CUDA 12.x）
- 原生 Linux 或 Windows 11（WSL2）
- macOS 不支持这条 GPU 路径

<a id="ubuntu-install-nvidia-container-toolkit"></a>

### Ubuntu：安装 nvidia-container-toolkit

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### Windows WSL2

在 Windows 上安装 NVIDIA 驱动 525 或更新版本，并让 Docker Desktop 使用 WSL2 后端后，GPU 直通会自动生效。

<a id="verify-and-run"></a>

### 验证并运行

```bash
# 确认环境可以识别 GPU
docker compose --profile gpu run --rm ml4t-gpu python -c \
  "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
# 应输出 CUDA: True

# 使用 GPU 运行
docker compose --profile gpu run --rm ml4t-gpu python 13_dl_time_series/01_core_architectures.py
```

---

<a id="storage-benchmarks-chapter-2"></a>

## 存储基准测试（第 2 章）

第 2 章包含用于比较文件格式和数据库的存储基准测试。

```bash
# 拉取基准测试镜像
docker compose pull benchmark

# 启动数据库服务
docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb

# 等待数据库通过健康检查
docker compose --profile benchmark ps

# 运行基准测试
docker compose --profile benchmark run --rm benchmark \
  python 02_financial_data_universe/21_storage_benchmark_database.py

# 完成后停止数据库
docker compose --profile benchmark down
```

---

<a id="py312-image-specific-notebooks"></a>

## 特定笔记本所用的 Py312 镜像

少数笔记本需要在 Python 3.12 上可用、在 Python 3.14 上不可用的库：

| 笔记本 | 库 | 章节 |
| ---------- | --------- | --------- |
| `01_timegan`, `03_sigcwgan_signatures`, `07_dp_gan` | signatory，以及 torch 在 Python 3.14 上的 CUDA 问题 | 第 05 章 |
| `06_path_signatures` | signatory、esig | 第 09 章 |
| `01_word2vec`, `02_asset_embeddings`, `03_sentiment_evolution` | gensim | 第 10 章 |
| `10_shap_nlp_sentiment` | torch 的 CUDA 问题与 shap | 第 12 章 |
| `06_conditional_autoencoder` | torch 的 CUDA 问题与 shap | 第 14 章 |
| `06_fed_announcement_bsts` | tfcausalimpact（TFP BSTS） | 第 15 章 |

```bash
# On x86 (Linux, Windows WSL2, Intel Mac) run these as they stand. On Apple Silicon
# prefix each with DOCKER_DEFAULT_PLATFORM=linux/amd64, see below.
docker compose --profile py312 pull py312
docker compose --profile py312 run --rm py312 python 09_model_based_features/06_path_signatures.py
docker compose --profile py312 run --rm py312 \
  /opt/bsts/bin/python 15_causal_estimation/06_fed_announcement_bsts.py

# The six GPU-tagged notebooks, on a machine with an NVIDIA GPU:
docker compose --profile py312-gpu run --rm py312-gpu \
  python 05_synthetic_data/03_sigcwgan_signatures.py
```

第 15 章笔记本 06 使用隔离的 `/opt/bsts` 解释器，以免它对 NumPy 1 和 pandas 2.2 的版本要求改变其他 py312 笔记本所需的依赖。

`py312` 服务不预留 GPU，因此只要平台能运行 amd64 镜像，这项服务便可运行。文中列出的十一本笔记本中有六本标注 GPU，无论用于训练还是仅做推断，配备 GPU 都会更快。它们是第 05 章的 `01_timegan`、`03_sigcwgan_signatures` 和 `07_dp_gan`，第 10 章的 `03_sentiment_evolution`，第 12 章的 `10_shap_nlp_sentiment`，以及第 14 章的 `06_conditional_autoencoder`。可以使用 `py312-gpu` 服务运行它们，镜像相同，只是额外接入了 NVIDIA GPU。

**Apple Silicon**：这些笔记本没有 arm64 构建，发布时已全部执行过，因此预期用法是在 Jupyter 或 GitHub 上直接阅读 `.ipynb`。书中其他内容可通过本地 `uv` 方案完成。如仍要亲自执行这些笔记本，则需要 Docker，上文 Apple Silicon 安装过程没有安装它：

1. 访问 [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/) 安装 Docker Desktop，选择 **Apple chip** 下载项。
2. 在 Settings → General 下启用 **Use Rosetta for x86_64/amd64 emulation**。
3. 在上面的 **`py312`** 命令前加 `DOCKER_DEFAULT_PLATFORM=linux/amd64`，例如 `DOCKER_DEFAULT_PLATFORM=linux/amd64 docker compose --profile py312 pull py312`。请跳过 `py312-gpu`，因为该服务需要预留 NVIDIA 设备，而这里的 Mac 没有这种设备；因此这十二本笔记本在此均使用仅限 CPU 的服务。

运行速度取决于模拟器。除第 2 章的数据库基准测试外，这些笔记本是 Apple Silicon Mac 上唯一需要 Docker 的内容。

---

<a id="troubleshooting"></a>

## 故障排查

<a id="docker-desktop-hangs-on-starting-the-docker-engine-windows"></a>

### Windows 上的 Docker Desktop 停在 “Starting the Docker Engine…”

查看 Docker Desktop 窗口底部的状态栏。如果显示 `RAM 0.00 GB` 和 `CPU 0.00%`，引擎虚拟机实际没有启动，原因在 WSL2 后端。请依次排查：

1. **固件关闭了虚拟化。** 打开“任务管理器 → 性能 → CPU”，查看 *Virtualization（虚拟化）*。若显示 Disabled，在 BIOS/UEFI 启用 Intel VT-x 或 AMD-V，参见上文 [Windows 安装步骤](#windows-11-wsl2)的第 0 步。
2. **仍需重启。** 若运行 `wsl --install` 后一直未重启，现在请重启。
3. **没有 Linux 发行版。** 在 PowerShell 中运行 `wsl --list --verbose`。若输出 `has no installed distributions`，请再次执行 `wsl --install -d Ubuntu`。对于已经重启过的机器，第二次运行会下载并安装 Ubuntu。
4. **尚未选择 WSL2 后端。** 在 Docker Desktop → Settings → General 中选中 “Use the WSL 2 based engine”。

然后彻底退出 Docker Desktop（右键点击系统托盘图标 → Quit），再重新启动。

<a id="cannot-connect-to-docker-daemon"></a>

### 出现 “Cannot connect to Docker daemon” 提示

- **Linux**：`sudo systemctl start docker && sudo systemctl enable docker`
- **Windows/macOS**：在系统托盘或菜单栏确认 Docker Desktop 正在运行。
- **Windows WSL2**：确认在 WSL 终端中运行，勿在 PowerShell 中运行。检查 Docker Desktop → Settings → Resources → WSL Integration，启用自己的发行版。

<a id="out-of-memory-or-container-killed-wsl2"></a>

### WSL2 内存不足或容器进程被终止

WSL2 默认上限为主机内存的 50%。大型笔记本（例如第 13 章的深度学习或案例研究流水线）可能超过这个上限。请编辑 `%USERPROFILE%\.wslconfig`：

```ini
[wsl2]
memory=12GB
swap=4GB
```

然后从 PowerShell 执行 `wsl --shutdown` 重启 WSL，再重新打开终端。

<a id="permission-denied-on-linux"></a>

### Linux 上出现 “Permission denied” 提示

```bash
sudo usermod -aG docker $USER
# 注销后重新登录
```

<a id="slow-on-apple-silicon"></a>

### Apple Silicon 上运行过慢

如果容器很慢，先检查它是否正在通过 x86 模拟运行：
```bash
docker compose run --rm ml4t uname -m
# 应显示 aarch64（原生），若显示 x86_64 则是模拟运行
```

如果显示 `x86_64`，该镜像可能没有 arm64 版本。`ml4t` 和 `benchmark` 均有原生 arm64 构建。

<a id="no-space-left-on-device"></a>

### 出现 “No space left on device” 提示

```bash
docker system prune -a    # 删除未使用的镜像和容器
docker system df           # 检查磁盘空间占用
```

<a id="build-fails-with-network-errors"></a>

### 构建时出现网络错误

```bash
# 如需经过代理访问网络：
export HTTP_PROXY=http://proxy:port
export HTTPS_PROXY=http://proxy:port
docker compose pull ml4t
```

<a id="kaleido-requires-google-chrome-to-be-installed"></a>

### 出现 “Kaleido requires Google Chrome to be installed” 提示

笔记本会自动选择 Plotly 渲染器，在没有 Chrome 的环境中不再请求静态 PNG，因此通常不会出现此提示。若使用旧镜像，可以拉取当前版本，也可以显式设置渲染器：

```bash
docker compose pull ml4t
docker compose run --rm -e PLOTLY_RENDERER=json ml4t python case_studies/etfs/05_evaluation.py
```

在*宿主机*上安装 Chrome 并不能解决问题，因为笔记本在容器内运行，而镜像没有自带 Chrome。

只有导出静态图片（`fig.write_image`、`fig.to_image`）确实需要 Chrome。请在*正在运行*的容器中安装，因为使用 `docker compose run --rm` 时，下载的内容会随容器退出而被丢弃：

```bash
docker compose up -d ml4t
docker compose exec ml4t plotly_get_chrome -y
```

---

<a id="local-setup-with-uv-alternative-to-docker"></a>

## 使用 uv 配置本地环境（Docker 的替代方案）

Docker 能保证运行环境一致，因此是推荐方案。如果希望使用本地 Python，以便更快迭代、接入 IDE，或避免容器开销直接使用 GPU，可以用 [uv](https://docs.astral.sh/uv/) 完成从安装 Python 到解析依赖的整套流程。

**在 Windows 上，本节使用 Ubuntu 终端。** WSL2 采用的是 Linux 方案，以下所有命令都输入该终端，勿输入 PowerShell。项目不支持将 `uv` 安装进原生 Windows Python，所需依赖在该环境下无法解析，见[平台支持](#platform-support)。

<a id="what-uv-does"></a>

### uv 做了什么

`uv` 是用 Rust 编写的高速 Python 包管理器，一个工具就可承担 `pip`、`venv`、`pip-tools` 和 `pyenv` 的工作。运行 `uv sync` 时，它会：

1. 读取 `pyproject.toml` 中的依赖规格
2. 读取 `uv.lock` 中固定的精确版本，以便在不同机器间复现
3. 在 `.venv/` 中创建虚拟环境
4. 安装全部软件包，包括支持 CUDA 的 PyTorch

<a id="setup"></a>

### 安装并配置本地 uv 环境

```bash
# 安装 uv 时请使用此安装程序，勿使用 `pip install uv`。许多当前系统要么
# 未安装 `pip`，要么会以 `externally-managed-environment` 为由拒绝安装。
curl -LsSf https://astral.sh/uv/install.sh | sh
# 安装程序会把 uv 放在 ~/.local/bin 中，当前 shell 尚未识别这个目录。
# 无须另开终端，运行下一行立即加载：
source $HOME/.local/bin/env        # 适用于 sh、bash、zsh；fish 使用 env.fish

# 克隆仓库并进入其目录（Git 历史约占 0.9 GB）
git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
cd machine-learning-for-trading

# 安装所有依赖（创建 .venv/，安装约 300 个包，约占 11 GB）。
# 其中十二个依赖需要从源码编译，因此要事先安装 C/C++ 编译器，
# 见上文“两种安装方式都应先确认的准备条件”。
uv sync

# 复制环境配置模板（默认配置可直接使用，开始时无须修改）
cp .env.example .env
# API 密钥是可选的，只有后续某些数据集需要；
# 等相关章节要求提供密钥时，请查阅 data/README.md。

# 验证安装，两种安装方式共用这一份 PASS/FAIL 检查脚本
uv run python scripts/verify_installation.py

# 从仓库根目录启动 Jupyter Lab，并打开其输出的网址
ML4T_DATA_PATH="${ML4T_DATA_PATH:-$PWD/data}" uv run jupyter lab
```

`uv sync` 会将 Jupyter Lab 与其他依赖一起安装。`ML4T_DATA_PATH` 前缀让数据加载器获得绝对路径：Jupyter 会以各笔记本所在的章节目录为工作目录。如果不设绝对路径，加载器将在该章节目录下搜索并报告找不到数据集。上述写法会保留你已经导出的路径，否则使用仓库自己的 `data/`。

Jupyter 打印的网址附带刚生成的访问令牌（`http://localhost:8888/lab?token=…`）。请打开整行网址，若只打开 `http://localhost:8888`，网页只会提示输入令牌。在 Windows 上，在 WSL2 的 Ubuntu 终端运行命令，把完整网址粘贴到平时的 Windows 浏览器中。该环境不会自动打开浏览器；WSL2 会替你转发 `localhost`。

<a id="how-pyprojecttoml-works"></a>

### pyproject.toml 如何工作

仓库根目录的 `pyproject.toml` 定义了全部 Python 依赖：

- **核心数据科学库**：NumPy、SciPy、Pandas、Polars、PyArrow
- **可视化**：Plotly、Matplotlib、Seaborn
- **机器学习**：scikit-learn、XGBoost、LightGBM、CatBoost、Optuna、SHAP
- **深度学习**：PyTorch 2.x（Linux/Windows 使用 CUDA 12.8）
- **自然语言处理**：Hugging Face Transformers、sentence-transformers、FinBERT
- **ML4T 库**：ml4t-data、ml4t-engineer、ml4t-models、ml4t-diagnostic、ml4t-backtest、ml4t-live（从 PyPI 安装）

锁文件 `uv.lock` 将每一项传递依赖固定到精确版本。因此，无论何时安装，`uv sync` 生成的环境都一致。

<a id="what-local-setup-cannot-run"></a>

### 本地环境无法运行的内容

少数笔记本需要 Docker，因为依赖没有提供 Python 3.14 的 wheel，或需要额外的外部服务：

| 笔记本 | 原因 | Docker 镜像 |
| ---------- | -------- | ------------- |
| 第 05 章 `03_sigcwgan_signatures` | signatory 需要 Python 3.12 | py312 |
| 第 09 章 `06_path_signatures` | esig 需要 Python 3.12 | py312 |
| 第 10 章 `01-03`（word2vec、嵌入、情感分析） | gensim 需要 Python 3.12 | py312 |
| 第 12 章 `10_shap_nlp_sentiment` | Python 3.14 上 torch 的 CUDA 问题及 shap | py312 |
| 第 14 章 `06_conditional_autoencoder` | Python 3.14 上 torch 的 CUDA 问题及 shap | py312 |
| 第 15 章 `06_fed_announcement_bsts` | tfcausalimpact 需要 Python 3.12 | py312 |
| 第 02 章 `21_storage_benchmark_database` | 需要数据库服务 | benchmark |

即使其他研究都在本机环境中运行，这些笔记本仍需通过 `docker compose` 选择相应的配置来执行。

<a id="gpu-with-local-setup"></a>

### 本地环境的 GPU 支持

安装 CUDA 驱动后，PyTorch 会自动检测 NVIDIA GPU，无须特殊配置：

```bash
uv run python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

对 GPU 需求较高的笔记本（第 05 章的 GAN、第 13 章的深度学习、第 14 章的自编码器、第 21 章的强化学习）可通过 GPU 加速；它们也都提供减小参数规模的 CPU 备用方案。

---

<a id="next-steps"></a>

## 接下来做什么

- [运行笔记本](running-notebooks.md) — 如何执行笔记本，使用 Papermill 测试模式，以及运行案例研究流程
- [数据指南](../data/README.md) — 如何下载所需数据
