# 中文说明
# 加密货币下载程序（``data/crypto/market/download.py``）的退出状态测试。
#
# 下载程序会在 10-15 分钟内向 Binance 发起约 700 次调用，
# 而服务端有文档明确说明的限流措施，因此下载不全是预期的失败情形。
# 过去，只有下载的数据帧*完全*为空时，程序才会以非零状态退出：
# 即使 19 个交易标的中有 18 个下载失败，脚本仍会以状态码 0 退出，
# ``data/download_all.py`` 会将其解读为 ``[OK] Crypto``。
#
# 这些测试明确规定的是退出状态，而非摘要文本：只要磁盘上的数据缺少任一请求的标的，
# 程序就必须以状态码 1 退出。只有使用 ``--allow-partial``，才能在下载不全时
# 保留已收到的数据并仍以状态码 0 退出。
#
# 常规运行根据*合并后*的数据集确定退出状态，而非依据最后一次请求中
# 下载失败的标的。``combine_existing()`` 会将重试结果合并到先前写入的数据中，
# 所以先前已下载的标的即使在重试时失败，数据仍在磁盘上。
# 如果根据本次请求确定退出状态，就会把已经完整的下载判为失败。
#
# 使用 ``--update`` 时，判断依据恰好相反。下面的测试明确规定了两种情形的行为。
# 更新的前提是每个标的数据都已在磁盘上，因此仅凭标的存在，无法判断时间窗口
# 是否延长。此时，请求中报告失败的标的才是没有收到更新的标的。
"""Exit-status tests for the crypto downloader (``data/crypto/market/download.py``).

The downloader makes roughly 700 Binance calls over 10-15 minutes against a
documented server-side rate limit, so coming back short is its expected failure
mode. It used to exit non-zero only when the downloaded frame was *entirely*
empty: 18 of 19 symbols could fail and the script still exited 0, which
``data/download_all.py`` reads as ``[OK] Crypto``.

These pin the status, not the summary text: a requested symbol absent from what
is now on disk must exit 1, and ``--allow-partial`` must be the only way to keep
what arrived and still exit 0.

On a plain run the status comes from the *merged* dataset rather than from the
symbols that failed in the last request. ``combine_existing()`` folds a retry
into what an earlier run wrote, so a symbol that fails on the retry is still on
disk — basing the status on the request would fail a download that is complete.

``--update`` inverts that, and both directions are pinned below. Every symbol is
already on disk by construction, so presence proves nothing about whether the
window was extended; there the request's failures are what did not arrive.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

import data.download_all as da

DOWNLOAD_PY = Path(da.__file__).parent / "crypto" / "market" / "download.py"


def _load_download_module():
    # 中文说明
    # 将 ``crypto/market/download.py`` 作为模块加载（它不是包）。
    """Load ``crypto/market/download.py`` (not a package) as a module."""
    spec = importlib.util.spec_from_file_location("crypto_market_download", DOWNLOAD_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _frame(symbols) -> pl.DataFrame:
    # 中文说明
    # 每个标的在窗口内有一行数据，这是写入流程的最低要求。
    #
    # 空响应是一个*没有任何列*的数据帧，这才是数据提供方实际返回的结果，
    # 也是这些测试的早期版本弄错的地方。一个行数为零却仍有具名列的数据帧，
    # 会掩盖处理空响应时的所有崩溃，因为 combine_existing() 和 sort()
    # 都需要 `timestamp` 列。
    """One in-window row per symbol, the minimum the write path needs.

    An empty response is a frame with *no columns*, which is what the provider
    actually returns and what an earlier version of these tests got wrong: a
    zero-row frame that still carries named columns hides every crash on the
    empty path, because combine_existing() and sort() both need `timestamp`.
    """
    symbols = list(symbols)
    if not symbols:
        return pl.DataFrame()
    return pl.DataFrame(
        {
            "symbol": symbols,
            "timestamp": [datetime(2021, 6, 1)] * len(symbols),
            "close": [30000.0] * len(symbols),
        }
    )


@pytest.fixture
def downloader(monkeypatch, tmp_path):
    # 中文说明
    # 使用真正的 ``main()``，替换其中的网络访问和数据概况生成器。
    """The real ``main()`` with the network and the profiler replaced."""
    mod = _load_download_module()

    class _StubProvider:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr("ml4t.data.providers.binance_public.BinancePublicProvider", _StubProvider)
    monkeypatch.setattr(mod, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(mod, "save_dataset_profile", lambda *a, **k: tmp_path / "profile.json")
    return mod


@pytest.fixture
def configured_symbols():
    # 中文说明
    # 从随程序提供的配置中读取常规运行会请求的标的。
    """The symbols a plain run requests, read from the shipped config."""
    from utils.downloading import flatten_group_values, load_section

    config = load_section(DOWNLOAD_PY.parent / "config.yaml", "crypto")
    symbols = flatten_group_values(config.get("symbols", {}), "symbols")
    assert len(symbols) > 3, "these tests need a multi-symbol universe"
    return symbols


def _run(mod, monkeypatch, tmp_path, *, arrived, failed=(), cli=()):
    # 中文说明
    # 替换两个下载函数后运行 ``main()``。
    #
    # *arrived* 是数据提供方本次返回的标的。*failed* 是本次请求报告失败的标的，
    # 在模拟重试时，这里特意允许失败报告与先前运行已写入磁盘的标的情况
    # 不一致。
    """Run ``main()`` with both download functions replaced.

    *arrived* is what the provider returns this time. *failed* is what the
    request reports, which on a retry is deliberately allowed to disagree with
    what an earlier run already put on disk.
    """
    monkeypatch.setattr(mod, "download_perps", lambda *a, **k: (_frame(arrived), list(failed)))
    monkeypatch.setattr(mod, "download_premium", lambda *a, **k: (_frame(arrived), list(failed)))
    monkeypatch.setattr(sys, "argv", ["download.py", "--data-path", str(tmp_path), *cli])
    mod.main()


def test_complete_download_exits_zero(downloader, monkeypatch, tmp_path, configured_symbols):
    _run(downloader, monkeypatch, tmp_path, arrived=configured_symbols)


def test_missing_symbol_exits_nonzero(downloader, monkeypatch, tmp_path, configured_symbols):
    with pytest.raises(SystemExit) as exc:
        _run(
            downloader,
            monkeypatch,
            tmp_path,
            arrived=configured_symbols[:1],
            failed=configured_symbols[1:],
        )
    assert exc.value.code == 1


def test_missing_symbols_are_named(downloader, monkeypatch, tmp_path, capsys, configured_symbols):
    with pytest.raises(SystemExit):
        _run(downloader, monkeypatch, tmp_path, arrived=configured_symbols[:-2])
    out = capsys.readouterr().out
    for symbol in configured_symbols[-2:]:
        assert symbol in out


def test_allow_partial_keeps_what_arrived(
    downloader, monkeypatch, tmp_path, capsys, configured_symbols
):
    _run(
        downloader,
        monkeypatch,
        tmp_path,
        arrived=configured_symbols[:-1],
        cli=("--allow-partial",),
    )
    assert configured_symbols[-1] in capsys.readouterr().out


def test_a_retry_that_completes_the_dataset_exits_zero(
    downloader, monkeypatch, tmp_path, configured_symbols
):
    # 中文说明
    # 这是根据单次请求确定退出状态会误判的情形。
    #
    # 第一次运行只下载了一部分。第二次取回其余标的，却报告先前已下载的标的失败，
    # 这正是重试遇到限流时可能出现的情况。
    # 合并后的数据集完整，因此这次运行成功了。
    """The case a request-based status gets wrong.

    The first run comes back short. The second fetches the rest and reports the
    already-downloaded symbols as failures, which is what a rate-limited retry
    looks like. The merged dataset is complete, so the run has succeeded.
    """
    first, rest = configured_symbols[:2], configured_symbols[2:]
    with pytest.raises(SystemExit):
        _run(downloader, monkeypatch, tmp_path, arrived=first, failed=rest)

    # 不得抛出任何异常：经过两次运行，每个标的数据都已经写入磁盘。
    _run(downloader, monkeypatch, tmp_path, arrived=rest, failed=first)


def test_a_retry_that_is_still_short_exits_nonzero(
    downloader, monkeypatch, tmp_path, configured_symbols
):
    # 中文说明
    # 检验相反的情形，避免修复退化为一律以状态码 0 退出。
    """The converse, so the fix cannot degrade into always exiting 0."""
    first, second = configured_symbols[:2], configured_symbols[2:-1]
    with pytest.raises(SystemExit):
        _run(downloader, monkeypatch, tmp_path, arrived=first)
    with pytest.raises(SystemExit) as exc:
        _run(downloader, monkeypatch, tmp_path, arrived=second)
    assert exc.value.code == 1


def test_update_reports_a_failed_extension(downloader, monkeypatch, tmp_path, configured_symbols):
    # 中文说明
    # 使用 --update 时，标的数据已存在也不能证明更新成功。
    #
    # 按设定，每个标的数据都已在磁盘上。因此，即使所有增量请求全部失败，
    # 没有收到任何新行，只检查标的是否存在也会认为更新完整。
    # 此时应根据请求报告的失败情况判断结果。
    """--update inverts what presence proves.

    Every symbol is already on disk by construction, so an update whose every
    incremental request failed would look complete to a presence check even
    though no new rows arrived. There the request's failures are the answer.
    """
    _run(downloader, monkeypatch, tmp_path, arrived=configured_symbols)

    with pytest.raises(SystemExit) as exc:
        _run(
            downloader,
            monkeypatch,
            tmp_path,
            arrived=configured_symbols,
            failed=configured_symbols,
            cli=("--update",),
        )
    assert exc.value.code == 1


def test_update_that_extends_everything_exits_zero(
    downloader, monkeypatch, tmp_path, configured_symbols
):
    _run(downloader, monkeypatch, tmp_path, arrived=configured_symbols)
    _run(downloader, monkeypatch, tmp_path, arrived=configured_symbols, cli=("--update",))


def test_an_empty_retry_against_a_complete_dataset_exits_zero(
    downloader, monkeypatch, tmp_path, configured_symbols
):
    # 中文说明
    # 重试时所有请求都遭到限流，并不意味着下载失败。
    #
    # 这次没有收到任何数据，但第一次运行已经把全部数据写入磁盘。过去，
    # 程序会在执行状态判断逻辑之前就以状态码 1 退出，还会忽略 --allow-partial。
    """A fully rate-limited retry is not a failed download.

    Nothing arrives, but everything is already on disk from the first run. This
    used to exit 1 before the status logic ran, and ignored --allow-partial too.
    """
    _run(downloader, monkeypatch, tmp_path, arrived=configured_symbols)
    _run(downloader, monkeypatch, tmp_path, arrived=[], failed=configured_symbols)


@pytest.mark.parametrize("dataset", ["--perps", "--premium"])
def test_an_empty_forced_download_exits_nonzero(
    downloader, monkeypatch, tmp_path, configured_symbols, dataset
):
    # 中文说明
    # --force 会替换已有数据而不做合并，因此没有可供回退的数据。
    #
    # 强制刷新没有返回任何数据，就意味着刷新失败。如果仅凭即将被替换的行
    # 报告成功，就会把过期数据当作本次运行的
    # 结果。
    #
    # 每次只测试一个数据集：永续合约和溢价数据各有自己的回退逻辑。如果一次测试同时涵盖两者，
    # 任一数据集失败都会导致程序以状态码 1 退出，因此无法分辨哪一个得到了修复。
    """--force replaces rather than merges, so there is nothing to fall back to.

    A forced refresh that returned nothing has failed. Reporting success on the
    strength of the rows it was about to replace would present stale data as the
    result of the run.

    One dataset at a time: perps and premium have separate fallbacks, and a run
    covering both would exit 1 on either, so it could not tell which was fixed.
    """
    _run(downloader, monkeypatch, tmp_path, arrived=configured_symbols, cli=(dataset,))
    with pytest.raises(SystemExit) as exc:
        _run(
            downloader,
            monkeypatch,
            tmp_path,
            arrived=[],
            failed=configured_symbols,
            cli=(dataset, "--force"),
        )
    assert exc.value.code == 1


def test_an_empty_first_run_exits_nonzero(
    downloader, monkeypatch, tmp_path, capsys, configured_symbols
):
    # 中文说明
    # 反过来，如果磁盘上没有数据，本次也没有收到数据，就仍然是失败。
    #
    # 这里的提示信息和退出状态同样重要。读者首次运行时并没有先前下载的数据，
    # 如果提示脚本正在回退到磁盘上的已有数据，
    # 所指的数据其实根本不存在。
    """The converse: nothing on disk and nothing arrived is still a failure.

    The message matters as much as the status here. A reader on their first run
    has no earlier download, so telling them the script is falling back to what
    is on disk describes something that does not exist.
    """
    with pytest.raises(SystemExit) as exc:
        _run(downloader, monkeypatch, tmp_path, arrived=[], failed=configured_symbols)
    assert exc.value.code == 1

    out = capsys.readouterr().out
    assert "Nothing has been downloaded before either." in out
    assert "Falling back to what is already on disk." not in out


def test_an_empty_retry_says_it_is_using_what_is_on_disk(
    downloader, monkeypatch, tmp_path, capsys, configured_symbols
):
    _run(downloader, monkeypatch, tmp_path, arrived=configured_symbols)
    capsys.readouterr()
    _run(downloader, monkeypatch, tmp_path, arrived=[], failed=configured_symbols)
    assert "Falling back to what is already on disk." in capsys.readouterr().out


def test_update_starts_from_the_earliest_symbol(downloader, tmp_path):
    # 中文说明
    # 更新不得跳过先前部分更新留下的数据缺口。
    #
    # 成功更新的标的已达到数据集的最大时间戳，更新失败的标的则落在后面。
    # 如果从最大时间戳开始，就会永久跳过缺口，却仍然报告成功，
    # 因此必须从进度最落后的标的所到达的时间开始更新。
    """An update must not step over a gap a previous partial update left.

    Symbols that succeeded carry the dataset maximum; the ones that failed sit
    behind it. Starting from the maximum would skip the gap permanently while
    reporting success, so the start comes from the earliest symbol.
    """
    output = tmp_path / "perps_1h.parquet"
    pl.DataFrame(
        {
            "symbol": ["BTCUSDT", "ETHUSDT"],
            "timestamp": [datetime(2021, 6, 10), datetime(2021, 6, 1)],
            "close": [30000.0, 2000.0],
        }
    ).write_parquet(output)

    start = downloader.get_update_start(output, "2021-12-31", interval_hours=1)
    assert start == "2021-06-01", "must resume from the symbol that is furthest behind"


def test_update_reopens_the_window_for_a_symbol_with_no_history(downloader, tmp_path):
    # 中文说明
    # 对于缺失的标的，必须从配置的起始时间开始下载，不能只补最近的缺口。
    #
    # 如果按进度最落后的*已存储*标的确定续传起点，缺失的标的就只能获得末尾一段数据，
    # 之后却会因为它已出现在数据集中而被判为下载完整。
    """An absent symbol needs the configured start, not the recent gap.

    Resuming from the earliest *stored* symbol would give it only the tail, and
    its presence afterwards would then read as a complete download.
    """
    output = tmp_path / "perps_1h.parquet"
    pl.DataFrame(
        {
            "symbol": ["BTCUSDT", "ETHUSDT"],
            "timestamp": [datetime(2021, 6, 10), datetime(2021, 6, 1)],
            "close": [30000.0, 2000.0],
        }
    ).write_parquet(output)

    start = downloader.get_update_start(
        output, "2021-12-31", 1, ["BTCUSDT", "ETHUSDT", "SOLUSDT"], "2020-01-01"
    )
    assert start == "2020-01-01", "a symbol with no history reopens the configured window"


def test_a_single_requested_symbol_that_arrives_is_complete(downloader, monkeypatch, tmp_path):
    # 中文说明
    # --symbol 将请求范围缩小到指定标的，因此不能把其他标的算作缺失。
    """--symbol narrows what was asked for, so nothing else can be missing."""
    _run(
        downloader,
        monkeypatch,
        tmp_path,
        arrived=["BTCUSDT"],
        failed=["ETHUSDT"],
        cli=("--symbol", "BTCUSDT"),
    )
