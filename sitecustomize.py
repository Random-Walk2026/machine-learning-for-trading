# 中文说明
# 以仓库根目录为基准确定章节模块的导入路径和数据根目录，使两者都不依赖 ``cwd``。
#
# 只要能在模块搜索路径上找到 ``sitecustomize``，Python 就会在解释器启动时自动导入它。
# 两种受支持的环境都会加载此模块：
#
# * Docker — 仓库通过绑定挂载映射到 ``/app``，并设置了 ``PYTHONPATH=/app``，
#   因此 ``/app/sitecustomize.py`` 位于启动时的搜索路径上。
# * 本地 ``uv`` 安装 — ``pyproject.toml`` 将此模块声明为顶层 ``py-module``，
#   因此可编辑安装的查找器会将 ``sitecustomize`` 解析为本文件，
#   ``site`` 会在启动时导入它。
#
# Debian 和 Ubuntu 自带 ``/usr/lib/pythonX.Y/sitecustomize.py``。只要虚拟环境基于系统解释器创建，
# 这份文件就会遮蔽仓库中的同名文件，因为标准库目录的查找顺序先于可编辑安装的查找器。
# 因此，``pyproject.toml`` 将配置固定为 ``python-preference = "only-managed"``，
# 让 ``uv`` 自行下载 CPython，而不复用发行版自带的解释器。
# ``scripts/verify_installation.py`` 会检查本模块是否确实已加载，
# 因为如果没有加载，其他地方都不会报告这一情况。
#
# 这里配置了两项内容，两者都以本文件所在目录为基准，
# 因此都不依赖工作目录：
#
# **章节模块导入。** 章节目录（如 ``25_live_trading``）以数字开头，以便仓库按阅读顺序列出各章。
# 这样的目录名不能用作 Python 包名，因此只有当章节目录位于 ``sys.path`` 中时，
# 才能导入其中的辅助模块（``async_utils``、
# ``limit_orderbook``、``rl_environments`` 等）。每个 ``NN_*`` 目录都会追加到搜索路径末尾
# （追加而非插入，以免遮蔽标准库或已安装的包）。各章的辅助模块名称互不冲突，
# 所以把所有章节目录并列追加到搜索路径中不会产生歧义。
#
# **数据根目录。** 未设置 ``ML4T_DATA_PATH`` 时，``resolve_data_root()`` 会回退到 ``cwd/data``，
# 因此得到的路径取决于进程从哪个目录启动。
# Jupyter Lab 会在每个笔记本所属的章节目录中启动内核，这曾导致本地 ``uv`` 环境中所有需要加载数据的笔记本都运行失败。
# 在这里设置变量，各个入口就能得到相同的路径：优先采用环境中显式设置的值，
# 其次是 ``.env`` 中的值，最后是 ``<repo>/data``。
# 在这里读取 ``.env``，可以让两类笔记本得到一致的结果：一类会导入 ``utils.config``
# （该模块会调用 ``load_dotenv``），另一类则不会。
# 如果采用的是默认值 ``<repo>/data``，而非用户指定的路径，
# ``ML4T_DATA_PATH_IS_DEFAULT`` 就会标明这一点，使 ``tests/conftest.py`` 仍能优先选用
# 已检出且含有测试数据的目录，而非版本控制下的源码树。
#
# 这里的任何异常都不能向外传播：此模块会在环境中的每个解释器启动时运行，
# 一旦异常传出，整个安装环境都会失效，受影响的远不止一个笔记本。
# 遇到故障时，应让变量保持未设置状态，绝不能猜一个值填进去。
# ``utils.config`` 会调用 ``load_dotenv(override=False)``，因此一旦在这里设错了值，后续环节就无法纠正。
"""Anchor the repo's chapter imports and data root to the repo, not to ``cwd``.

Python imports ``sitecustomize`` automatically at interpreter startup whenever
it is found on the path. This module is loaded in both supported environments:

* Docker — the repo is bind-mounted at ``/app`` with ``PYTHONPATH=/app``, so
  ``/app/sitecustomize.py`` is on the startup path.
* Local ``uv`` install — declared as a top-level ``py-module`` in
  ``pyproject.toml``, so the editable finder resolves ``sitecustomize`` to this
  file and ``site`` imports it at startup.

Debian and Ubuntu ship their own ``/usr/lib/pythonX.Y/sitecustomize.py``, which
shadows this file whenever the venv is built on the system interpreter — the
stdlib directory precedes the editable finder. ``pyproject.toml`` therefore
pins ``python-preference = "only-managed"`` so ``uv`` downloads its own CPython
rather than reusing the distro's. ``scripts/verify_installation.py`` checks that
this module actually loaded, because nothing else reports that it did not.

Two things are set up here, both anchored to this file's directory so they do
not depend on the working directory:

**Chapter imports.** Chapter directories (e.g. ``25_live_trading``) are
number-prefixed so the repo lists them in reading order, which makes them
invalid Python package names, so their helper modules (``async_utils``,
``limit_orderbook``, ``rl_environments`` …) are importable only when the chapter
directory is on ``sys.path``. Every ``NN_*`` directory is appended (append, not
insert, so nothing shadows stdlib or installed packages). Chapter helper module
names do not collide, so a flat append is unambiguous.

**The data root.** ``resolve_data_root()`` falls back to ``cwd/data`` when
``ML4T_DATA_PATH`` is unset, so the answer depends on where the process started.
Jupyter Lab starts each kernel in the notebook's own chapter directory, which
made every data-loading notebook fail on the local ``uv`` path. Setting the
variable here gives every entry point the same answer: an explicit value in the
environment wins, then ``.env``, then ``<repo>/data``. Reading ``.env`` here is
what makes the two groups of notebooks agree — those that import
``utils.config`` (which calls ``load_dotenv``) and those that do not. When the
value is the ``<repo>/data`` default rather than anyone's choice,
``ML4T_DATA_PATH_IS_DEFAULT`` says so, which is what lets ``tests/conftest.py``
still prefer a populated test-data checkout over the tracked source tree.

Nothing here may raise: this module runs at the startup of every interpreter in
the environment, so a failure would break the whole install rather than one
notebook. Failing means leaving the variable unset, never setting a guess —
``utils.config`` calls ``load_dotenv(override=False)``, so a wrong value set
here is one nothing downstream can correct.
"""

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent


def _force_utf8_console() -> None:
    # 中文说明
    # 将 Windows 上的 stdout 和 stderr 设为 UTF-8；它们默认使用 ANSI 代码页。
    #
    # Windows 控制台解释器使用 ``cp1252`` 对 ``print`` 的输出进行编码，因此进度信息中只要出现第一个
    # 非 ASCII 字符，就会触发 ``UnicodeEncodeError``，导致进程终止。
    # ``data/futures/positioning/cot_download.py:135`` 输出
    # ``f" {len(df):,} rows -> {out_path.name}"`` 时使用的是真正的箭头字符。按读者的安装流程实测时，
    # 这个字符导致 CFTC 下载脚本在七年的数据全部下载并写入*之后*才终止：
    # 数据已经落盘，脚本却在报告结果时退出了。``data/`` 下还有二十多个脚本也会输出非 ASCII 字符，
    # 因此应在解释器层面统一设置编码，无须逐处修改打印语句。
    #
    # 这里不使用 ``PYTHONUTF8=1``，因为它只有在读者执行每条命令前都设置好时才有效，
    # 而读取 ``.env`` 时已经太晚，输出流早已创建。
    """Make stdout and stderr UTF-8 on Windows, where they default to the ANSI code page.

    A Windows console interpreter encodes ``print`` through ``cp1252``, so the first
    non-ASCII character in a progress line raises ``UnicodeEncodeError`` and takes the
    process with it. ``data/futures/positioning/cot_download.py:135`` prints
    ``f" {len(df):,} rows -> {out_path.name}"`` with a real arrow, and on the Reader
    install walk that killed the CFTC download *after* all seven years had been fetched
    and written - the data was on disk and the script died reporting it. Twenty-odd other
    scripts under ``data/`` print non-ASCII too, so this belongs at the interpreter, not
    at each print.

    Not ``PYTHONUTF8=1``: that only helps a reader who sets it before every command, and
    ``.env`` is read too late - the streams already exist by then.
    """
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="backslashreplace")


try:
    _force_utf8_console()
except Exception:  # noqa: BLE001 - startup hook: never break the interpreter
    pass

for _chapter_dir in sorted(_REPO_ROOT.glob("[0-9][0-9]_*")):
    if _chapter_dir.is_dir():
        _entry = str(_chapter_dir)
        if _entry not in sys.path:
            sys.path.append(_entry)


def _data_root_from_dotenv(repo_root: Path) -> str | None:
    # 中文说明
    # 从 ``<repo>/.env`` 读取 ``ML4T_DATA_PATH``，无法读取时报告相应情况。
    #
    # 返回配置的值；如果文件不存在或未设置该变量，则返回 ``None``。
    # 如果 ``.env`` 存在，但无法按 ``load_dotenv`` 的方式读取变量值，就会抛出异常。
    # 此时调用方必须保持环境原样，因为 ``utils.config`` 会调用
    # ``load_dotenv(override=False)``，无法纠正在这里设置的错误值。
    #
    # ``python-dotenv`` 采用延迟导入，仅在有文件需要解析时才导入。
    # 如果无条件导入，环境中的解释器每次启动都会额外耗时 ~15 ms，使空载启动时间大致翻倍。
    # 而自行编写解析逻辑又会错误处理 ``export KEY=``、行内注释和 ``${VAR}`` 插值，
    # 这些都是读者在配置变量时可以使用的合法写法。
    """Read ``ML4T_DATA_PATH`` out of ``<repo>/.env``, or report that it cannot.

    Returns the configured value, or ``None`` when the file does not exist or
    does not set the variable. Raises when there is a ``.env`` whose value cannot
    be read the way ``load_dotenv`` would read it — the caller must then leave the
    environment alone, because ``utils.config`` calls ``load_dotenv(override=False)``
    and so cannot correct a wrong value set here.

    ``python-dotenv`` is imported lazily and only when there is a file to parse.
    Importing it unconditionally costs ~15 ms on every interpreter start in the
    environment, which roughly doubles bare startup; hand-rolling the parse
    instead gets ``export KEY=``, inline comments and ``${VAR}`` interpolation
    wrong, and each of those is a value a reader may legitimately write.
    """
    env_file = repo_root / ".env"
    if not env_file.is_file():
        return None
    from dotenv import dotenv_values

    return dotenv_values(env_file).get("ML4T_DATA_PATH") or None


def _has_datasets(data_root: Path) -> bool:
    # 中文说明
    # 当数据目录中确实含有数据集，而不只有版本控制下的目录骨架时，返回 True。
    #
    # 仓库跟踪 ``data/``，是为了保存 ``download.py``、各数据集的 ``config.yaml`` 和数据集说明卡，
    # 其中所有 parquet 文件都被 Git 忽略。因此，无论该目录本身还是其子目录存在，都无法证明数据集已经就位：
    # ``data/etfs/market/`` 就在版本控制之下，但刚检出时是空的。数据集存放在
    # ``data/<domain>/*.parquet`` 或 ``data/<domain>/<source>/*.parquet``。这两种通配模式都在找到首个匹配项时停止，
    # 都不会递归遍历整棵目录树。
    """True where a data directory holds datasets and not just the tracked skeleton.

    ``data/`` is committed for ``download.py``, each dataset's ``config.yaml`` and the dataset
    cards, while every parquet under it is gitignored. So the directory existing proves nothing,
    and neither does a subdirectory: ``data/etfs/market/`` is tracked and arrives empty. Datasets
    land at ``data/<domain>/*.parquet`` or ``data/<domain>/<source>/*.parquet``; both globs stop
    at the first match and neither descends into the full tree.
    """
    return any(next(data_root.glob(p), None) for p in ("*/*.parquet", "*/*/*.parquet"))


def _main_worktree(repo_root: Path) -> Path | None:
    # 中文说明
    # 返回仓库的主工作树；如果 ``repo_root`` 不是关联工作树，则返回 ``None``。
    #
    # 在主工作树中，``--git-dir`` 和 ``--git-common-dir`` 返回相同的路径，在关联工作树中则返回不同的路径。
    # 公共目录的父目录正是主工作树。这两项查询都使用 Git 的底层命令，
    # 其接口约定稳定。
    #
    # 遇到任何故障都返回 ``None``，不让异常向外传播。这一点至关重要，因为此函数在
    # ``ML4T_DATA_PATH`` 赋值前运行。如果异常传到模块级异常处理逻辑，变量就会完全没有设置，
    # 结果比沿用原先试图改进的默认值更糟。无论是未安装 git、PATH 中找不到 git、
    # 从 tar 归档包安装，还是命令调用卡住，都会回退到默认值。
    """The repository's main working tree, or ``None`` if ``repo_root`` is not a linked worktree.

    ``--git-dir`` and ``--git-common-dir`` are equal in the main working tree and differ in a
    linked one, and the common dir's parent IS the main working tree. Both are plumbing commands
    with a stable contract.

    Every failure returns ``None`` rather than propagating, and that is load-bearing: this runs
    before ``ML4T_DATA_PATH`` is assigned, so an escaping error would reach the module-level
    guard and leave the variable unset entirely - worse than the default it was refining. No
    git, no git on PATH, a tarball install and a hung invocation all fall back to the default.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:  # noqa: BLE001 - startup hook: a missing or hung git is not an error here
        return None
    # 每行是一条路径。如果改按空白字符拆分，任何检出目录的路径只要含有空格，就会出错：
    # 两条路径会被拆成三段或更多段，无法通过长度检查，导致回退机制悄无声息地失效，
    # 而遇到这个问题的读者恰恰无从得知原因。
    parts = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if out.returncode != 0 or len(parts) != 2 or parts[0] == parts[1]:
        return None
    return Path(parts[1]).parent


def _anchor_data_root(repo_root: Path) -> None:
    if os.environ.get("ML4T_DATA_PATH"):
        return
    configured = _data_root_from_dotenv(repo_root)
    # .env 中的相对路径以仓库根目录为基准，而非进程的 cwd，
    # 否则这项设置会重新引入它原本要避免的问题。
    data_root = Path(configured).expanduser() if configured else repo_root / "data"
    if not data_root.is_absolute():
        data_root = repo_root / data_root
    if configured is None and not _has_datasets(data_root):
        # 读者如果只有一份克隆，并将数据下载到 <repo>/data，就永远不会进入这个分支。
        # 通过 `git worktree` 创建的关联工作树则会进入这个分支：它是同一仓库的第二个工作目录，
        # 因此只会得到版本控制下的 data/ 目录骨架，被 Git 忽略的数据集一个也不会带过来，
        # 它们只存放在主工作树中。因此，默认使用关联工作树自身的 data/ 会指向一个确实存在却没有数据的目录，
        # 读者也就会收到提示，要求下载几十 GB 的数据，
        # 尽管这些数据已经在磁盘上了。
        #
        # 另一个容易想到的办法是通过符号链接将数据集引入工作树，但效果更差：
        # data/ 下指向目录的符号链接不会被 Git 忽略，因此执行 `git add -A` 就会把一条仅适用于该机器的绝对路径
        # 纳入仓库提交。
        main_tree = _main_worktree(repo_root)
        if main_tree is not None and _has_datasets(main_tree / "data"):
            data_root = main_tree / "data"
    os.environ["ML4T_DATA_PATH"] = str(data_root)
    if configured is None:
        # 这个值是以仓库根目录为基准确定的默认值，并非用户显式指定。
        # tests/conftest.py 需要区分这两种情况：版本控制下的 data/ 目录树始终非空，
        # 因此如果不标明这是默认值，已经检出且含有测试数据的目录就会被遮蔽，
        # 所有依赖数据的笔记本测试也会在没有提示的情况下被跳过。
        os.environ["ML4T_DATA_PATH_IS_DEFAULT"] = "1"


try:
    _anchor_data_root(_REPO_ROOT)
except Exception:  # noqa: BLE001 - startup hook: never break the interpreter
    # 发生故障时，让 ML4T_DATA_PATH 保持未设置状态最为安全：这样 load_dotenv 稍后仍能应用
    # 读者的 .env 配置，而在这里设错值会使该配置无法生效。
    pass
