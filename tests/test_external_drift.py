# 中文说明
# 阶段 3 — 外部数据源在线漂移冒烟测试（每周运行，容许偶发失败，自动创建议题）。
#
# 对每个免费数据源各做一次极小规模的**真实**拉取。每项测试都断言数据源
# 可访问、返回的数据非空，且数据结构仍符合下载脚本所依赖的模式。
# 当上游提供方迁移、更改文件名或改变返回数据的结构时，
# 对应测试就会失败，每周工作流会创建 GitHub 议题并避免重复提交。
# 漂移检测就是这样实现的。
#
# 设计规则（与 ``work/2026-07-06-public-test-suite/PLAN.md`` 一致）：
# - **仅取极小样本** — 2 个标的 / 一个短时间窗口 / 单个品种一年的数据。
#   绝不拉取全部标的或完整历史数据。
# - **不使用收费 API。** 仅测试免费数据源。对于需要密钥的免费数据源（FRED、
#   OANDA），缺少免费密钥时正常跳过；对于受地域限制的数据源
#   （Kalshi / Polymarket），访问被阻止时跳过，不判为失败。
# - **在提供方层面测试，而非脚本层面。** 我们调用与
#   ``data/**/download.py`` 脚本相同的数据提供方，因此提供方或 API 的变更会在这里暴露，
#   无须写入文件或拉取数 GB 的数据。
#
# 这些测试标记为 ``@pytest.mark.drift``，仅由每周的 ``drift`` 作业收集，
# 不会随每个 PR 运行（因为需要访问网络）。
#
# ``DRIFT_SOURCES`` 是 ``tests/test_download_coverage.py``（阶段 4）用来确保覆盖率
# 不倒退的公共约定：每个免费数据集都必须在这里保留一项漂移冒烟测试。
"""Phase 3 — live external drift smoke (weekly, flake-tolerant, auto-issue).

One tiny **real** pull per FREE data source. Each test asserts the source is
reachable, returns non-empty data, and still carries the schema our download
scripts depend on. When an upstream provider moves, renames a file, or changes
its payload shape, the matching test fails and the weekly workflow opens a
deduped GitHub issue — this is the drift detector.

Design rules (mirror ``work/2026-07-06-public-test-suite/PLAN.md``):
- **Tiny props only** — 2 symbols / a short window / a single product-year.
  Never a full-universe or full-history pull.
- **No billed APIs.** Only free sources run. Key-gated free sources (FRED,
  OANDA) skip cleanly when their free key is absent; geo-restricted sources
  (Kalshi / Polymarket) skip when blocked rather than fail.
- **Provider-level, not script-level.** We call the same providers the
  ``data/**/download.py`` scripts use, so a provider/API change surfaces here
  without writing files or pulling gigabytes.

Marked ``@pytest.mark.drift`` and collected only by the weekly ``drift`` job —
never per-PR (they touch the network).

``DRIFT_SOURCES`` is the public contract that ``tests/test_download_coverage.py``
(Phase 4) ratchets against: every free dataset must keep a drift smoke here.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.drift

# 本模块为以下免费数据源维护在线漂移冒烟测试。阶段 4 的覆盖率检查要求
# 每个免费数据源的 ``data/**/download.py`` 都对应这里的一个条目，
# 因此新增的免费数据集必须配有漂移测试才能合入。
DRIFT_SOURCES: tuple[str, ...] = (
    "etf",  # data/etfs/market/download.py            (雅虎财经)
    "crypto",  # data/crypto/market/download.py          (Binance 公开数据)
    "fama_french",  # data/factors/ff_download.py             (Ken French 数据库)
    "aqr",  # data/factors/aqr_download.py            (AQR 研究数据)
    "cot",  # data/futures/positioning/cot_download.py (美国商品期货交易委员会)
    "fred",  # data/macro/download.py                   (FRED — 免费密钥)
    "firm_characteristics",  # data/equities/firm_characteristics/download.py (Google 云端硬盘)
    "fx",  # data/fx/market/download.py               (OANDA — 免费密钥)
    "prediction_markets",  # data/prediction_markets/download.py     (数据来源：Kalshi + Polymarket)
)

# 选取近期的一个短时间窗口，使每次拉取的数据量都很小，且大小可预先确定。
_START = "2024-01-02"
_END = "2024-01-10"


def _assert_schema(df, required: set[str], source: str) -> None:
    # 中文说明
    # 只有返回非空数据且包含所需列的数据源，才算正常。
    """A source is healthy only if it returns non-empty data with our columns."""
    import polars as pl

    assert isinstance(df, pl.DataFrame), f"{source}: expected a polars DataFrame"
    assert not df.is_empty(), f"{source}: reachable but returned zero rows (drift?)"
    missing = required - set(df.columns)
    assert not missing, f"{source}: missing expected column(s) {sorted(missing)} — schema drift"


# ---------------------------------------------------------------------------
# 无须密钥的免费数据源 — 每周作业始终运行这些测试。
# ---------------------------------------------------------------------------


def test_etf_yahoo_reachable():
    # 中文说明
    # ETF 标的池的下载源（Yahoo Finance）— 使用标准 OHLCV 数据模式。
    """ETF universe download source (Yahoo Finance) — canonical OHLCV schema."""
    from ml4t.data.providers.yahoo import YahooFinanceProvider

    provider = YahooFinanceProvider()
    try:
        df = provider.fetch_ohlcv("SPY", _START, _END, "daily")
    finally:
        provider.close()
    _assert_schema(df, {"timestamp", "symbol", "open", "high", "low", "close"}, "etf/yahoo")


def test_crypto_binance_reachable():
    # 中文说明
    # 加密货币溢价指数数据源（Binance 公开数据）— 使用标准溢价数据模式。
    """Crypto premium-index source (Binance public) — canonical premium schema."""
    from ml4t.data.providers.binance_public import BinancePublicProvider

    provider = BinancePublicProvider(market="futures")
    try:
        df = provider.fetch_premium_index(
            "BTCUSDT", start="2024-01-01", end="2024-01-05", interval="8h"
        )
    finally:
        provider.close()
    _assert_schema(df, {"timestamp", "symbol", "premium_index_close"}, "crypto/binance")


def test_fama_french_reachable():
    # 中文说明
    # Fama-French 因子数据源（Ken French 数据库）— 检查是否包含 ff3 因子。
    """Fama-French factor source (Ken French library) — ff3 factors present."""
    from ml4t.data.providers.fama_french import FamaFrenchProvider

    provider = FamaFrenchProvider()
    try:
        df = provider.fetch("ff3", frequency="monthly", start="2023-01-01", end="2023-06-30")
    finally:
        provider.close()
    # Ken French 会定期更改其 CSV 压缩包的名称或格式，因此要明确检查
    # 本书因子处理流程读取的各列。
    _assert_schema(df, {"timestamp", "Mkt-RF", "SMB", "HML", "RF"}, "fama_french")


def test_aqr_reachable(tmp_path):
    # 中文说明
    # AQR 因子数据源 — 检查在线下载的月度 QMJ 工作簿能否照常解析。
    #
    # 与其他提供方不同，``AQRFactorProvider`` 将在线拉取与本地读取分开：
    # ``download()`` 从 aqr.com 获取 Excel 工作簿，而
    # ``__init__``/``fetch`` 仅读取预先填好数据的目录。这里沿用
    # ``data/factors/aqr_download.py`` 的做法，将单个小数据集下载到临时
    # 目录再读回，以便这项冒烟测试确实访问 AQR 网站。如果工作簿被
    # 移动、改名或更改布局，问题就会在这里暴露；单独调用 ``fetch``
    # 只会读取本地已有的缓存，根本不会访问网络。
    """AQR factor source — live download of the monthly QMJ workbook still parses.

    Unlike the other providers, ``AQRFactorProvider`` splits the live pull from
    the local read: ``download()`` fetches the Excel workbook from aqr.com, and
    ``__init__``/``fetch`` only read a pre-populated data directory. Mirror
    ``data/factors/aqr_download.py`` — a tiny one-dataset download into a temp
    dir, then read it back — so this smoke actually exercises AQR's website. A
    moved/renamed workbook or layout change surfaces here; a bare ``fetch`` would
    only read an ambient local cache and never touch the network.
    """
    from ml4t.data.providers.aqr import AQRFactorProvider

    # 不按日期筛选：月度 QMJ 面板本来就很小，而且提供方按日期字符串筛选的
    # 代码容易出错。我们只需确认数据源可访问，并且 Excel 工作簿仍能
    # 解析为带时间戳的数据框。
    AQRFactorProvider.download(output_path=tmp_path, datasets=["qmj_factors"])
    provider = AQRFactorProvider(data_path=tmp_path)
    try:
        df = provider.fetch("qmj_factors")
    finally:
        provider.close()
    _assert_schema(df, {"timestamp"}, "aqr")
    assert df.width >= 2, "aqr: QMJ workbook parsed but carries no factor columns — layout drift"


def test_cot_cftc_reachable(tmp_path, monkeypatch):
    # 中文说明
    # CFTC 交易者持仓报告数据源 — 单个品种一年的面板数据。
    """CFTC Commitment-of-Traders source — one product-year panel."""
    from ml4t.data.cot import COTConfig, COTFetcher

    # cot_reports 会在当前工作目录写入一个临时 .txt 文件，因此要让它写在仓库之外。
    monkeypatch.chdir(tmp_path)
    fetcher = COTFetcher(COTConfig(products=["ES"], start_year=2024, end_year=2024))
    df = fetcher.fetch_product("ES")
    _assert_schema(df, {"report_date", "open_interest"}, "cot")


def test_firm_characteristics_gdrive_listing():
    # 中文说明
    # 公司特征数据源（Google Drive 文件夹）— 检查能否照常列出文件夹内容。
    #
    # 只列出文件夹内容，不下载文件（``skip_download=True``），即可发现
    # 文件夹迁移、改名或 gdown API 变更。这类问题曾导致公司特征数据下载失败。
    # 检查耗时不到一秒，~1.5 GB 的文件数据一字节也不用下载。
    """Firm-characteristics source (Google Drive folder) — listing still resolves.

    Lists the folder without downloading (``skip_download=True``), catching a
    moved/renamed folder or a gdown API change — the class of bug that broke the
    firm-char download — for a fraction of a second and zero of the ~1.5 GB.
    """
    import os

    import gdown

    from data.equities.firm_characteristics.download import GDRIVE_FOLDER_URL

    listing = gdown.download_folder(GDRIVE_FOLDER_URL, skip_download=True, quiet=True)
    assert listing, "firm_characteristics: Google Drive folder listing is empty (moved/renamed?)"
    # 原始文件夹存放下载器先获取、再解包的源文件：
    # RetChar.csv（转换器读取的 ~1.1 GB 公司特征表）和
    # datasets.zip（分别存放公司特征、宏观数据和 RF 的 NumPy 数据分片）。其中任何一个改名都会导致
    # 下载失败，因此按文件名检查两者是否存在，无须依赖解包后的目录布局。
    names = {os.path.basename(getattr(f, "path", str(f))) for f in listing}
    for required in ("RetChar.csv", "datasets.zip"):
        assert required in names, (
            f"firm_characteristics: '{required}' missing from Drive folder "
            f"(found {sorted(names)}) — upstream dataset renamed/moved"
        )


# ---------------------------------------------------------------------------
# 需要密钥的免费数据源 — 缺少免费密钥时正常跳过（不产生费用）。
# ---------------------------------------------------------------------------


def test_fred_reachable():
    # 中文说明
    # 美国国债及宏观数据源（FRED）— 需要免费 API 密钥，未设置时跳过。
    """Treasury/macro source (FRED) — free API key required, skip if unset."""
    if not os.getenv("FRED_API_KEY"):
        pytest.skip("FRED_API_KEY not set — free-key source, nothing to charge")

    from ml4t.data.providers.fred import FREDProvider

    provider = FREDProvider()
    try:
        # DGS10 = 10-Year Treasury constant maturity, a stable free series.
        df = provider.fetch_ohlcv("DGS10", _START, _END, "daily")
    finally:
        provider.close()
    _assert_schema(df, {"timestamp"}, "fred")


def test_fx_oanda_reachable():
    # 中文说明
    # 外汇数据源（OANDA）— 需要免费 API 密钥，未设置时跳过。
    """FX source (OANDA) — free API key required, skip if unset."""
    if not os.getenv("OANDA_API_KEY"):
        pytest.skip("OANDA_API_KEY not set — free-key source, nothing to charge")

    from ml4t.data.providers.oanda import OandaProvider

    provider = OandaProvider(api_key=os.environ["OANDA_API_KEY"])
    try:
        df = provider.fetch_ohlcv("EUR_USD", _START, _END, "daily")
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
    _assert_schema(df, {"timestamp", "open", "high", "low", "close"}, "fx/oanda")


# ---------------------------------------------------------------------------
# 受地域限制的免费数据源 — 所在地区禁止访问时跳过（不判为失败）。
# ---------------------------------------------------------------------------


def test_prediction_markets_reachable():
    # 中文说明
    # 预测市场数据源（Kalshi）— 有地域限制，访问被阻止时跳过。
    #
    # Kalshi 和 Polymarket 按司法管辖区限制 API 访问，因此，即使端点正常运行，
    # 从某些地区请求市场列表也可能在网络层失败。这个数据集是可选的；
    # 遇到地域或网络封锁时，测试会跳过而不判为失败，以免每周作业因运行节点
    # 访问受阻而误报漂移议题。
    """Prediction-markets source (Kalshi) — geo-restricted, skip when blocked.

    Kalshi and Polymarket restrict API access by jurisdiction, so a listing can
    fail at the network layer from some regions even though the endpoints are
    up. This dataset is optional; a geo/network block skips rather than fails so
    the weekly job doesn't file spurious drift issues from a blocked runner.
    """
    try:
        from ml4t.data.providers.kalshi import KalshiProvider
    except ImportError:
        pytest.skip("Kalshi provider not installed")

    provider = KalshiProvider()
    try:
        markets = provider.list_markets(limit=1)
    except Exception as exc:  # 网络或地域封锁 — 可选数据集
        pytest.skip(f"Kalshi unreachable from this runner (likely geo-restricted): {exc}")
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()

    if not markets:
        pytest.skip("Kalshi reachable but returned no markets (geo-filtered)")
    assert isinstance(markets, list) and markets[0].get("ticker"), (
        "prediction_markets: Kalshi listing shape changed (no 'ticker') — schema drift"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-m", "drift"]))
