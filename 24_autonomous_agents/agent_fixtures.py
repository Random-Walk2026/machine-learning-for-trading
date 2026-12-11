# 中文说明
# 供预测智能体实训使用的预测市场问题样例。
#
# 问题有两个来源：
# - **实时问题**（默认）：从 Polymarket 的 Gamma API 获取。
#   这些问题确实尚无定论，因此大语言模型无法从训练数据中得到答案。
# - **评估题组**（静态）：包含 10 个已结算、结果已知的问题，
#   用于演示评分方法（NB09）。
#
# 当 API 不可用时（离线、在 CI 环境中或受到限流），
# 获取实时问题的函数会回退到静态演示问题。
"""Prediction market question fixtures for the forecasting agent workshop.

Two sources:
- **Live questions** (default): fetched from Polymarket's Gamma API —
  genuinely unresolved, so the LLM cannot answer from training data.
- **Evaluation panel** (static): 10 resolved questions with known outcomes
  for scoring methodology demonstrations (NB09).

Live question functions fall back to static demos when the API is
unavailable (offline, CI, rate-limited).
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path

from agent_schemas import ForecastQuestion

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 评估题组：10 个已结算的二元问题
# ---------------------------------------------------------------------------

RESOLVED_QUESTIONS: list[ForecastQuestion] = [
    # --- 美国宏观经济 ---
    ForecastQuestion(
        question="Will the Federal Reserve cut rates at the March 2025 FOMC meeting?",
        description="Cut = any reduction in the federal funds target rate at the March 18-19, 2025 meeting.",
        resolution_date="2025-03-19",
        cutoff_date="2025-03-10",
        current_market_price=0.04,
        resolved_outcome=0.0,  # 美联储维持利率不变
    ),
    ForecastQuestion(
        question="Will US CPI year-over-year for January 2025 come in at or above 3.0%?",
        description="Based on BLS CPI release for January 2025. YoY headline CPI >= 3.0% resolves YES.",
        resolution_date="2025-02-12",
        cutoff_date="2025-02-05",
        current_market_price=0.55,
        resolved_outcome=1.0,  # CPI 同比涨幅为 3.0% — 按 >=3.0% 的条件，结算结果为 YES
    ),
    # --- 科技公司财报 ---
    ForecastQuestion(
        question="Will NVIDIA beat Q4 FY2025 earnings expectations?",
        description="NVIDIA reports Q4 FY2025 on Feb 26, 2025. Beat = revenue AND EPS above consensus estimates.",
        resolution_date="2025-02-26",
        cutoff_date="2025-02-20",
        current_market_price=0.68,
        resolved_outcome=1.0,  # 英伟达的营收和每股收益均超出市场一致预期
    ),
    ForecastQuestion(
        question="Will TSLA report Q4 2024 deliveries above 500,000 vehicles?",
        description="Tesla Q4 2024 delivery numbers announced Jan 2, 2025. Resolves YES if total deliveries > 500K.",
        resolution_date="2025-01-02",
        cutoff_date="2024-12-28",
        current_market_price=0.62,
        resolved_outcome=0.0,  # 特斯拉交付了 495K 辆汽车 — 低于 500K 辆的门槛
    ),
    # --- 金融市场 ---
    ForecastQuestion(
        question="Will the S&P 500 close above 6,000 on January 31, 2025?",
        description="Based on the S&P 500 index closing value on Jan 31, 2025.",
        resolution_date="2025-01-31",
        cutoff_date="2025-01-25",
        current_market_price=0.45,
        resolved_outcome=1.0,  # 1 月 31 日收盘点位：6,040.53
    ),
    ForecastQuestion(
        question="Will a major tech IPO (>$1B valuation) price in Q1 2025?",
        description="A technology company must complete its IPO on a US exchange with initial valuation above $1B by March 31, 2025.",
        resolution_date="2025-03-31",
        cutoff_date="2025-03-15",
        current_market_price=0.30,
        resolved_outcome=1.0,  # CoreWeave 于 3 月 27 日确定发行价，并于 3 月完成 IPO
    ),
    # --- 加密货币 ---
    ForecastQuestion(
        question="Will Bitcoin exceed $100,000 before March 1, 2025?",
        description="BTC/USD must trade above $100,000 on any major exchange before March 1, 2025 UTC.",
        resolution_date="2025-03-01",
        cutoff_date="2025-02-20",
        current_market_price=0.42,
        resolved_outcome=1.0,  # 早在 2024 年 12 月就已突破 $100K
    ),
    # --- 地缘政治 ---
    ForecastQuestion(
        question="Will the US impose new tariffs on Chinese goods before April 2025?",
        description="New tariff actions (executive order, proclamation, or trade measure) targeting Chinese imports announced before April 1, 2025.",
        resolution_date="2025-04-01",
        cutoff_date="2025-03-20",
        current_market_price=0.75,
        resolved_outcome=1.0,  # 特朗普于 2025 年 2 月加征关税
    ),
    # --- 科技 ---
    ForecastQuestion(
        question="Will OpenAI release GPT-5 before April 2025?",
        description="Official release (not preview/beta) of a model explicitly named GPT-5 by OpenAI before April 1, 2025.",
        resolution_date="2025-04-01",
        cutoff_date="2025-03-20",
        current_market_price=0.15,
        resolved_outcome=0.0,  # 截至 2025 年 4 月，GPT-5 尚未发布
    ),
    # --- 企业动态 ---
    ForecastQuestion(
        question="Will Apple announce a foldable device at its Spring 2025 event?",
        description="Apple officially announces (not rumor) a foldable iPhone, iPad, or Mac at any event before July 2025.",
        resolution_date="2025-06-30",
        cutoff_date="2025-03-15",
        current_market_price=0.08,
        resolved_outcome=0.0,  # 未公布可折叠设备
    ),
]


def get_evaluation_panel() -> list[ForecastQuestion]:
    # 中文说明
    # 返回已结算的教学问题，并附上已找回的结果来源。
    """Return resolved teaching questions with recovered outcome references."""
    audit_path = Path(__file__).resolve().parent / "forecast_traces/evaluation_panel_recovery.json"
    audit = json.loads(audit_path.read_text())
    for question, record in zip(RESOLVED_QUESTIONS, audit["records"], strict=True):
        if question.question != record["question"]:
            raise ValueError("Outcome recovery no longer matches the teaching panel")
        question.outcome_sources = record["outcome_sources"]
        question.outcome_note = record["outcome_note"]
        question.known_before_cutoff = record["known_before_cutoff"]
        question.market_price_provenance = record["market_price_provenance"]
    return list(RESOLVED_QUESTIONS)


def get_demo_question() -> ForecastQuestion:
    # 中文说明
    # 为 NB01-NB04 教学笔记本返回一个演示问题。
    #
    # 选用英伟达财报问题，因为这一事件广为人知，结果明确。
    """Return a single demo question for NB01-NB04 teaching notebooks.

    Uses the NVIDIA earnings question — well-known event with clear resolution.
    """
    return RESOLVED_QUESTIONS[2]  # 英伟达 2025 财年第 4 季度财报


def get_demo_questions(n: int = 3) -> list[ForecastQuestion]:
    # 中文说明
    # 返回 n 个问题，用于演示预测流水线。
    """Return n demo questions for pipeline demonstrations."""
    return RESOLVED_QUESTIONS[:n]


# ---------------------------------------------------------------------------
# 本章的固定问题（贯穿各个预测示例）
# ---------------------------------------------------------------------------
#
# 每个预测笔记本都从两个*固定*问题中选取一个进行预测，
# 使全章围绕一条连贯的主线展开，不至于随各笔记本上次运行时
# 碰巧热门的市场而变化。两者都是真实且目前尚未结算的
# 预测市场。下列价格是采集于
# 2026-06-09 的快照。预测市场的预测只反映特定时点：重新运行会获取
# 最新的网络证据，并产生不同的预测数值。市场一旦结算，
# 就应换用当前同类问题。
#
# CHAPTER_CLEAR_QUESTION      — 一个宏观经济问题，公开证据指向同一结论，
# 财经媒体的报道广泛且一致。
# NB06 用这个问题展示独立智能体如何得出相近的预测（NB08 还会
# 用完整流水线再预测一次）：当证据指向同一结论时，
# 即使搜索路径不同，预测结果依然相近。
# CHAPTER_CONTESTED_QUESTION  — 一个正反两方都有可信证据支持的
# 问题。NB04、NB07、NB08 和 NB10 用它展示预测结果之间更大的差异，
# 让对抗式辩论有分歧可供探讨，也让监督智能体有不同意见
# 需要调和。
#
# 这两个问题的对比说明，预测结果的离散程度取决于证据在多大程度上
# 支持不同结论，而非温度参数的设置。NB09 特意改用
# 另一组*已结算*的问题，因为评估预测的校准程度
# 需要已知结果。

CHAPTER_CLEAR_QUESTION = ForecastQuestion(
    question="Will the US enter a recession by the end of 2026?",
    description=(
        "Resolves YES if US real GDP (seasonally adjusted annualized) contracts "
        "for two consecutive quarters between Q2 2025 and Q4 2026, or the NBER "
        "declares a recession dated within that window."
    ),
    resolution_date="2027-01-31",
    cutoff_date="",
    current_market_price=0.175,
    resolved_outcome=None,
)

CHAPTER_CONTESTED_QUESTION = ForecastQuestion(
    question="Will the Federal Reserve hike rates in 2026?",
    description=(
        "Resolves YES if the upper bound of the federal funds target rate is "
        "increased at any point between January 1, 2026 and the Fed's December "
        "2026 meeting (scheduled December 8-9, 2026)."
    ),
    resolution_date="2026-12-09",
    cutoff_date="",
    current_market_price=0.545,
    resolved_outcome=None,
)


def get_chapter_clear_question() -> ForecastQuestion:
    # 中文说明
    # 返回证据指向同一结论的固定问题（NB06 用于演示预测的一致性）。
    #
    # 公开证据指向同一结论，因此独立研究智能体得出的预测相近。
    # 这一结果说明，“预测的离散程度取决于问题本身，而非温度参数”。
    # 参见本模块关于本章固定问题的说明。
    """Return the pinned one-directional question (NB06 agreement demo).

    The public evidence points one way, so independent research agents reach
    similar forecasts: the "spread comes from the question, not the temperature"
    result. See the module note on pinned chapter questions.
    """
    return CHAPTER_CLEAR_QUESTION


def get_chapter_contested_question() -> ForecastQuestion:
    # 中文说明
    # 返回存在争议的固定问题（NB04、NB07、NB08、NB10）。
    #
    # 正反两方都有可信证据支持，因此各智能体的预测较为分散。
    # 辩论和监督机制正是为调和这种分歧而设计的。参见
    # 本模块关于本章固定问题的说明。
    """Return the pinned contested question (NB04, NB07, NB08, NB10).

    Credible evidence points both ways, so the agents spread out: the
    disagreement that debate and supervision are designed to reconcile. See the
    module note on pinned chapter questions.
    """
    return CHAPTER_CONTESTED_QUESTION


# ---------------------------------------------------------------------------
# 来自 Polymarket 的实时问题（Gamma API）
# ---------------------------------------------------------------------------

_GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"

# 金融 / 经济标签 — 使问题切合本书主题，并避开
# 容易造成政治对立的内容或网络迷因。
_FINANCIAL_TAGS = ("finance", "economy", "stocks", "crypto", "fed")


def _parse_market_price(market: dict) -> float | None:
    # 中文说明
    # 从市场字典中提取 p(YES)，可处理以 JSON 字符串存储的字段。
    """Extract p(YES) from a market dict, handling JSON-string fields."""
    outcomes = market.get("outcomes", "[]")
    prices = market.get("outcomePrices", "[]")
    if isinstance(outcomes, str):
        try:
            outcomes = json.loads(outcomes)
        except (json.JSONDecodeError, TypeError):
            return None
    if isinstance(prices, str):
        try:
            prices = json.loads(prices)
        except (json.JSONDecodeError, TypeError):
            return None

    if not isinstance(outcomes, list) or len(outcomes) != 2:
        return None
    if not isinstance(prices, list) or len(prices) != 2:
        return None

    names = [str(o).strip().lower() for o in outcomes]
    if "yes" not in names:
        return None

    try:
        return float(prices[names.index("yes")])
    except (ValueError, TypeError, IndexError):
        return None


def _fetch_polymarket_markets(n: int = 10) -> list[tuple[dict, float]]:
    # 中文说明
    # 从 Polymarket 的 Gamma API 获取仍开放交易的金融类二元预测市场。
    #
    # 使用 ``/events`` 端点，并按金融类标签标识符
    # （finance、economy、stocks、crypto、fed）筛选，使结果切合本书主题。
    #
    # 返回按成交量排序的 (market_dict, p_yes) 元组列表，
    # 如果 API 不可用，则返回空列表。
    """Fetch open binary financial markets from Polymarket's Gamma API.

    Uses the ``/events`` endpoint filtered by financial tag slugs
    (finance, economy, stocks, crypto, fed) so results are book-relevant.

    Returns list of (market_dict, p_yes) tuples sorted by volume,
    or an empty list if the API is unavailable.
    """
    try:
        import httpx
    except ImportError:
        log.debug("httpx not installed — skipping Polymarket fetch")
        return []

    # 收集所有金融类标签下的市场，按市场 ID 去重
    seen: set[str] = set()
    candidates: list[tuple[dict, float]] = []

    for tag in _FINANCIAL_TAGS:
        try:
            resp = httpx.get(
                _GAMMA_EVENTS_URL,
                params={"closed": "false", "tag_slug": tag, "limit": 15},
                timeout=10,
            )
            resp.raise_for_status()
            events = resp.json()
        except Exception as exc:
            log.debug("Polymarket API error (tag=%s): %s", tag, exc)
            continue

        for event in events:
            for m in event.get("markets", []):
                if m.get("closed"):
                    continue
                mid = str(m.get("id", ""))
                if mid in seen:
                    continue
                seen.add(mid)

                p_yes = _parse_market_price(m)
                if p_yes is None:
                    continue
                # 跳过结果已近乎确定的市场（保留概率在 8-92% 范围内的市场）
                if p_yes > 0.92 or p_yes < 0.08:
                    continue

                candidates.append((m, p_yes))

    candidates.sort(key=lambda x: float(x[0].get("volume", 0) or 0), reverse=True)
    return candidates[:n]


def _sanitize_for_prompt(text: str, max_len: int) -> str:
    # 中文说明
    # 去除控制字符并限制文本长度，以便将文本安全地插入大语言模型的提示词。
    """Strip control characters and bound length for safe LLM prompt interpolation."""
    cleaned = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 0x20)
    return cleaned[:max_len]


def _market_to_question(market: dict, p_yes: float) -> ForecastQuestion:
    # 中文说明
    # 将 Polymarket 市场字典转换为 ForecastQuestion。
    #
    # 在将标题和描述插入大语言模型的提示词之前，先清理文本
    # （去除控制字符并限制长度），以降低攻击者利用其控制的
    # 市场元数据进行提示注入的风险。
    """Convert a Polymarket market dict to a ForecastQuestion.

    Title and description are sanitized (control chars stripped, bounded length)
    before interpolation into LLM prompts to limit prompt-injection risk via
    attacker-controlled market metadata.
    """
    raw_title = str(market.get("question") or market.get("title") or "")
    raw_description = market.get("description") or ""
    title = _sanitize_for_prompt(raw_title, max_len=300)
    description = _sanitize_for_prompt(raw_description, max_len=500)
    end_date = str(market.get("endDate") or "")
    end_date = end_date[:10] if len(end_date) >= 10 else ""  # YYYY-MM-DD

    return ForecastQuestion(
        question=title,
        description=description,
        resolution_date=end_date,
        cutoff_date="",
        current_market_price=round(p_yes, 3),
        resolved_outcome=None,
    )


def get_live_question(source: str = "polymarket") -> ForecastQuestion:
    # 中文说明
    # 获取一个实时预测市场问题。
    #
    # 如果 API 不可用，则回退到 get_demo_question()。
    """Fetch a single live prediction market question.

    Falls back to get_demo_question() if the API is unavailable.
    """
    if source != "polymarket":
        raise ValueError(f"Unsupported source: {source!r}; only 'polymarket' is implemented")
    markets = _fetch_polymarket_markets(n=1)
    if markets:
        return _market_to_question(*markets[0])
    log.info("Polymarket unavailable — falling back to static demo question")
    return get_demo_question()


def get_live_questions(n: int = 3, source: str = "polymarket") -> list[ForecastQuestion]:
    # 中文说明
    # 获取 n 个实时预测市场问题。
    #
    # 如果 API 不可用，则回退到 get_demo_questions(n)。
    """Fetch n live prediction market questions.

    Falls back to get_demo_questions(n) if the API is unavailable.
    """
    if source != "polymarket":
        raise ValueError(f"Unsupported source: {source!r}; only 'polymarket' is implemented")
    markets = _fetch_polymarket_markets(n=n)
    if markets:
        return [_market_to_question(m, p) for m, p in markets]
    log.info("Polymarket unavailable — falling back to %d static demo questions", n)
    return get_demo_questions(n)


# ---------------------------------------------------------------------------
# 来自 Kalshi 的实时问题（Trade API v2）
# ---------------------------------------------------------------------------

_KALSHI_MARKET_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"


def _kalshi_field_float(market: dict, *names: str) -> float | None:
    # 中文说明
    # 解析 Kalshi 不同版本数据模式中的 *_dollars 字段或数值字段。
    """Parse a Kalshi *_dollars or numeric field across schema generations."""
    for name in names:
        v = market.get(name)
        if v in (None, ""):
            continue
        try:
            return float(v)
        except (ValueError, TypeError):
            continue
    return None


def _kalshi_market_to_question(market: dict) -> ForecastQuestion:
    # 中文说明
    # 将 Kalshi 市场字典转换为 ForecastQuestion。
    #
    # 概率取自 ``last_price_dollars``（最近成交价）；若无最近成交价，
    # 则取 ``yes_bid_dollars`` / ``yes_ask_dollars``
    # 这两个买卖报价的中点。
    """Convert a Kalshi market dict to a ForecastQuestion.

    Probability is taken from ``last_price_dollars`` (last trade) or the
    mid of ``yes_bid_dollars`` / ``yes_ask_dollars`` when no last trade
    is available.
    """
    last = _kalshi_field_float(market, "last_price_dollars")
    bid = _kalshi_field_float(market, "yes_bid_dollars")
    ask = _kalshi_field_float(market, "yes_ask_dollars")
    if last is not None and last > 0:
        p_yes = last
    elif bid is not None and ask is not None:
        p_yes = (bid + ask) / 2
    elif bid is not None:
        p_yes = bid
    else:
        raise RuntimeError(f"Kalshi market {market.get('ticker')!r} has no price data")

    raw_title = str(market.get("title") or market.get("ticker") or "")
    raw_subtitle = str(market.get("yes_sub_title") or market.get("subtitle") or "")
    raw_rules = str(market.get("rules_primary") or "")
    title = _sanitize_for_prompt(raw_title, max_len=300)
    description = _sanitize_for_prompt(f"{raw_subtitle}. {raw_rules}".strip(". "), max_len=500)
    close = str(market.get("close_time") or "")
    resolution_date = close[:10] if len(close) >= 10 else ""

    return ForecastQuestion(
        question=title,
        description=description,
        resolution_date=resolution_date,
        cutoff_date="",
        current_market_price=round(p_yes, 3),
        resolved_outcome=None,
    )


# 关于美联储政策的静态替代问题。当固定市场代码查询和事件系列搜索
# 均失败时，作为最后的后备选项（例如 Kalshi 服务中断、数据模式
# 变更，或所有 FEDHIKE 市场同时结算）。该问题与本章的核心示例
# 相呼应，使 §24.7 对争议性问题的讨论仍能围绕
# 一个切合主题的问题展开。
_FED_FALLBACK_QUESTION = ForecastQuestion(
    question="Will the Federal Reserve hike rates in the next 12 months?",
    description=(
        "Contested macro forecast on near-term Fed policy. Static stand-in "
        "used when no live Kalshi FEDHIKE market resolves; the agent runs "
        "against this question with no live market price."
    ),
    resolution_date="",
    cutoff_date="",
    current_market_price=None,
    resolved_outcome=None,
)


def _find_active_event_market(
    event_ticker: str,
    *,
    price_min: float = 0.20,
    price_max: float = 0.80,
    min_days_to_close: int = 180,
) -> dict | None:
    # 中文说明
    # 返回 Kalshi 某个事件系列中成交量最大的活跃市场。
    #
    # 筛选条件：status=active，最近成交价位于 ``[price_min, price_max]``
    # 区间内（结果存在分歧），距离 close_time 至少还有 ``min_days_to_close`` 天。
    # 选择符合条件且成交量最大的市场。如果没有符合条件的市场，
    # 或 API 不可用，则返回 ``None``。
    """Return the most-traded active market in a Kalshi event series.

    Filters: status=active, last-trade price within ``[price_min, price_max]``
    (contested), close_time at least ``min_days_to_close`` days out. Picks
    the highest-volume match. Returns ``None`` if no qualifying market
    exists or the API is unavailable.
    """
    try:
        import httpx
    except ImportError:
        return None

    try:
        resp = httpx.get(
            _KALSHI_MARKET_URL,
            params={"event_ticker": event_ticker, "status": "open", "limit": 50},
            timeout=10,
        )
        resp.raise_for_status()
        markets = resp.json().get("markets", []) or []
    except Exception as exc:
        log.debug("Kalshi event-series search failed for %s: %s", event_ticker, exc)
        return None

    today = datetime.now(UTC).date()
    candidates: list[tuple[float, dict]] = []
    for m in markets:
        if m.get("status") != "active":
            continue
        price = _kalshi_field_float(m, "last_price_dollars")
        if price is None or not (price_min <= price <= price_max):
            continue
        close = str(m.get("close_time") or "")[:10]
        try:
            close_date = date.fromisoformat(close)
        except ValueError:
            continue
        if (close_date - today).days < min_days_to_close:
            continue
        volume = float(m.get("volume", 0) or 0)
        candidates.append((volume, m))

    if not candidates:
        return None
    candidates.sort(key=lambda v: v[0], reverse=True)
    return candidates[0][1]


def get_kalshi_question(ticker: str) -> ForecastQuestion:
    # 中文说明
    # 按市场代码获取 Kalshi 市场，当固定市场结算后，滚动切换至后续市场。
    #
    # NB06 用此函数让多智能体演示始终围绕一个不确定性较高的宏观经济
    # 问题展开。依次尝试以下选项：
    #
    # 1. 尝试查询固定市场代码。如果查询成功，且获取的概率
    #    仍在存在分歧的区间内，则返回该市场。
    # 2. 如果固定市场代码不可用（返回 404、市场已结算），则在
    #    同一事件系列（取市场代码中第一个 ``-`` 之前的前缀）中搜索，
    #    从概率处于分歧区间且距离结算日期足够远的活跃市场中，
    #    选择成交量最大的市场。这样便能跨周期滚动切换：
    #    当 ``FEDHIKE-26DEC31`` 结算后，搜索会找到
    #    ``FEDHIKE-27DEC31``，本章的示例也就得以延续。
    # 3. 最后，返回关于美联储政策的静态替代问题，使笔记本
    #    即使在无法访问 Kalshi 时也能运行完毕。
    """Fetch a Kalshi market by ticker, rolling forward when the pinned market resolves.

    Used by NB06 to pin the multi-agent demo to a high-uncertainty macro
    question. Fallback chain:

    1. Try the pinned ticker. If it resolves and the captured probability
       is still in the contested band, return it.
    2. If the pinned ticker is unavailable (404, market settled), search
       the same event series (parsed as the prefix before the first ``-``)
       for the highest-volume active market in the contested band with a
       sufficiently far resolution date. This rolls forward across cycles
       — when ``FEDHIKE-26DEC31`` resolves, the search finds
       ``FEDHIKE-27DEC31`` and the chapter narrative still attaches.
    3. As a last resort, return a static Fed-policy stand-in so the
       notebook completes even when Kalshi is unreachable.
    """
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError("httpx is required for Kalshi fetch") from exc

    # 步骤 1：尝试查询固定市场代码
    try:
        resp = httpx.get(f"{_KALSHI_MARKET_URL}/{ticker}", timeout=10)
        if resp.status_code == 200:
            market = resp.json().get("market")
            if market and market.get("status") == "active":
                return _kalshi_market_to_question(market)
            log.info("Kalshi market %s is no longer active — searching event series", ticker)
        else:
            log.info(
                "Kalshi ticker %s returned %d — searching event series", ticker, resp.status_code
            )
    except Exception as exc:
        log.info("Kalshi unavailable for %s (%s) — searching event series", ticker, exc)

    # 步骤 2：在同一事件系列中滚动切换至后续市场
    event_ticker = ticker.split("-", 1)[0]
    fallback = _find_active_event_market(event_ticker)
    if fallback is not None:
        log.info(
            "Kalshi event-series roll-forward: %s → %s (close=%s)",
            ticker,
            fallback.get("ticker"),
            str(fallback.get("close_time", ""))[:10],
        )
        return _kalshi_market_to_question(fallback)

    # 步骤 3：使用关于美联储政策的静态替代问题
    log.info(
        "Kalshi event series %s has no qualifying active market — using static Fed stand-in",
        event_ticker,
    )
    return _FED_FALLBACK_QUESTION
