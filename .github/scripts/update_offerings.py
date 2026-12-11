#!/usr/bin/env python3
# 中文说明
# 更新 README.md 中列出课程、工作坊和免费课的区块。
#
# 本仓库推介的所有课程和活动都在 Maven 上排期，而 README 中的日期即使过期也不会自动提醒。
# 2026 年 7 月 30 日的读者导读活动结束后，仍在文件顶部保留了四周，
# 其间一直有读者报名。
#
# 因此，课程和活动列表由脚本自动生成。公开讲师主页
# https://maven.com/stefan-jansen 的 Next.js 页面数据以 JSON 格式内嵌了日程，无需身份验证即可读取，
# Maven 自己的页面也使用同一份记录。脚本读取这份记录，剔除日程中已经过去的场次，
# 然后重写 README.md 中由以下标记界定的区块：
#
#     <!-- offerings:all start -->  ... <!-- offerings:all end -->
#
# 以前还有第二个区块，在引言下方用一行文字提示“下一场免费课”。每天只运行一次的 cron 任务
# 无法让一场于美国东部时间 11:00 开始的免费课始终显示准确的提示：
# 开课后约二十个小时内，它仍会显示为“下一场”，
# 9 月 30 日那场课就出现了这种情况。课程部分也列出了这些场次，
# 并附有日期，哪些已经过去一目了然。
#
# 在这些标记之外，脚本只修改现有营销 URL 的跟踪查询参数，
# 可见文案和联盟推广链接仍由人工编辑。
#
#     update_offerings.py            # 直接重写 README.md
#     update_offerings.py --check    # 如果区块已过期，则以状态码 1 退出
#     update_offerings.py --print    # 将结果输出到标准输出，不修改任何文件
#
# 这个区块也列出已经结束的免费课，因为相应的 Maven 页面仍接受报名，并会向报名者发送录像。
# 同一份页面数据保留了一个随时间滚动更新的近期场次列表，
# 因此无需另找数据源，列表也能保持最新，
# 还省去了人工维护的列表过期的问题。
#
# 返回的时间均为 UTC 时刻，显示时同时列出美国东部时间和 UTC 时间。
# 其他渠道统一使用美国东部时间，而任何时区的读者都可以从 UTC 换算出当地时间，
# 无需了解美国的夏令时规则。已经结束的场次只显示日期，
# 因为这时再列出具体几点开课已经没有意义。
"""Refresh the courses, workshops, and free lessons block in README.md.

Every offering this repository advertises is scheduled on Maven, and a date in
a README goes stale silently. The July 30, 2026 reader's guide sat at the top of
this file for four weeks after it ran, and readers kept signing up for it.

So the offerings are not written by hand. The public instructor profile at
https://maven.com/stefan-jansen embeds the schedule as JSON in its Next.js
payload, needs no authentication, and is the same record the Maven pages
themselves render. This script reads it, drops everything already past, and
rewrites one marked region of README.md:

    <!-- offerings:all start -->  ... <!-- offerings:all end -->

There used to be a second region, a one-line "Next free session" callout under the
intro. A cron that runs daily cannot keep a callout about a session that starts at
11:00 ET honest: it reads as "next" for about twenty hours after it has happened,
which it did on the Sep 30 session. The courses section carries the same sessions
with their dates attached, where a past one is visibly past.

Outside those markers, only tracking queries on existing marketing URLs change;
the visible copy and affiliate links stay hand-edited.

    update_offerings.py            # rewrite README.md in place
    update_offerings.py --check    # exit 1 if the block is out of date
    update_offerings.py --print    # render to stdout, touch nothing

The block also carries the free sessions that have already run, because their
Maven pages keep taking registrations and send the recording: the same payload
holds a moving window of recent ones, so they stay current with no second
source and no hand-maintained list to go stale.

Times come back as UTC instants and are rendered in both US Eastern, which is
what every other channel says, and UTC, which a reader in any timezone can
convert without knowing US daylight-saving rules. A past session renders as a
date alone, since the clock time of something that has happened says nothing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

PROFILE_URL = "https://maven.com/stefan-jansen"
COURSES_URL = "https://ml4trading.io/courses/"
README = Path(__file__).resolve().parents[2] / "README.md"
_tag_spec = importlib.util.spec_from_file_location(
    "marketing_links", Path(__file__).with_name("marketing_links.py")
)
marketing_links = importlib.util.module_from_spec(_tag_spec)
_tag_spec.loader.exec_module(marketing_links)
EASTERN = ZoneInfo("America/New_York")
RESEARCH_SERIES_ID = "4a6aef"
RESEARCH_SERIES_LESSONS = {"cf69b8", "b7d06f", "bb56cd"}
TRADING_OFFER_START = datetime(2026, 11, 1, tzinfo=EASTERN)
# 优惠码 ML4T-WS-50 于 12 月 1 日暂停使用，12 月 4 日恢复，供本次活动的最后一周使用（Stefan）。
TRADING_OFFER_END = datetime(2026, 12, 13, tzinfo=EASTERN)
USER_AGENT = "ml4t-readme-offerings"

NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.S
)

# 这里列出读者实际要选择的主题，以 Maven 课程的 slug 为键。Maven
# 没有主题字段，只按形式和日期分组，原来的三张表
# 也沿用了这种分法。读者来这里想问的不是“哪些课有排期，
# 哪些课可以自主学习”，而是“这门课讲交易还是讲智能体”，
# 因此这里先定义主题，再根据日程填入相应课程。
#
# 如果某个 slug 不在映射表中，就将其归入 OTHER_THEME，避免漏掉课程。
# 新上线的课程绝不能因为没人更新字典就从首页消失，
# #1130 和 #1132 都是这种故障的实例。
THEMES = {
    "ml4t-foundations": "ml4t",
    "research-to-production": "ml4t",
    "ml4t-ai-agents": "ml4t",
    "agent-engineering": "agents",
    "loop-engineering": "coding-agents",
}
OTHER_THEME = "ml4t"

# 按此顺序显示各个主题，每个主题都包含标题和标题下方的一行说明。
THEME_ORDER = ["ml4t", "agents", "coding-agents"]
THEME_HEADINGS = {
    "ml4t": (
        "Machine Learning for Trading",
        "The workflow this repository implements, taught end to end.",
    ),
    "agents": (
        "Agentic systems",
        "Designing multi-agent systems whose reasoning can be audited.",
    ),
    "coding-agents": (
        "Coding agents",
        "Getting reliable work out of the agents you code with.",
    ),
}

# 用于显示的课程名称。Maven 的 course_name 带有“ML for Trading:”前缀，
# 表格上方的小节标题已经给出了这层信息。同一前缀在一页上重复四次，
# 是课程区块看起来文字密密麻麻的主要原因。
DISPLAY_NAMES = {
    "ml4t-foundations": "Foundations",
    "research-to-production": "Research to Production",
}

# 以 Maven 课程的 slug 为键，为每门课写一行简介，适用于
# course_description 中的营销文案太长、一行表格放不下的课程。
# 如果这里没有某门课的条目，就使用该课程的 course_description，这样新开班时，
# 首页表格中也不会出现空白单元格。见 blurb_for()。
BLURBS = {
    "research-to-production": "Take one research idea from a question to a costed, "
    "monitored strategy, with the evidence trail that makes the result checkable.",
    "agent-engineering": "Go from agent fundamentals to a live multi-agent system, "
    "with an evaluation harness that says whether it works.",
    "loop-engineering": "Get reliable work out of coding agents: harness design, "
    "verification, and recovery from a bad run.",
    "ml4t-foundations": "Build the ML for Trading pipeline yourself, end to end, and "
    "the evidence to say what it does and does not establish.",
}


def fetch_profile(url: str = PROFILE_URL) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8", "ignore")
    match = NEXT_DATA_RE.search(body)
    if not match:
        raise SystemExit(f"no __NEXT_DATA__ payload in {url}; the page layout changed")
    return json.loads(match.group(1))["props"]["pageProps"]


def parse_instant(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def when(start: datetime, *, long: bool = False) -> str:
    # 中文说明
    # `Wed, Sep 2, 12:00 PM ET / 16:00 UTC`，或使用星期和月份全称的形式。
    """`Wed, Sep 2, 12:00 PM ET / 16:00 UTC`, or the spelled-out form."""
    local = start.astimezone(EASTERN)
    day = local.strftime("%A, %B %-d, %Y" if long else "%a, %b %-d")
    return f"{day}, {local.strftime('%-I:%M %p')} ET / {start.strftime('%H:%M')} UTC"


def span(start: datetime, end: datetime | None) -> str:
    # 中文说明
    # 跨日时显示为 `Sep 16 – Dec 2, 2026`，同一天内显示为 `Sep 19, 2026`。
    """`Sep 16 – Dec 2, 2026` across days, `Sep 19, 2026` within one."""
    first = start.astimezone(EASTERN)
    if end is None or end.astimezone(EASTERN).date() == first.date():
        return first.strftime("%b %-d, %Y")
    return f"{first.strftime('%b %-d')} – {end.astimezone(EASTERN).strftime('%b %-d, %Y')}"


def collect(props: dict, now: datetime) -> tuple[list[dict], list[dict], list[dict]]:
    # 中文说明
    # 返回（即将开始的免费课，即将开课的直播班次，常设课程）。
    #
    # 前两项都有日期，按开始时间从近到远排序。第三项列出没有固定日期、
    # 但读者今天就能购买的课程。之所以单列这一项，是因为按开课日期编排的表格
    # 无法显示没有开课日期的课程。`ml4t-foundations` 出售自主学习名额，
    # 却曾完全没有出现在 README 中，而 `research-to-production` 在两期班之间
    # 也会从 README 中消失。结果在 2026-09-24，
    # 页面上同时少了这两门完整课程。
    """Return (upcoming free lessons, upcoming live cohorts, standing offerings).

    The first two are dated and sort soonest first. The third is what a reader can
    buy today that carries no date, and it exists because a table keyed on a start
    date shows nothing for an offering that has none: `ml4t-foundations` sells a
    self-paced seat and was absent from the README entirely, and
    `research-to-production` disappears from it between cohorts, which on
    2026-09-24 was both full courses missing from the page at once.
    """
    lessons = []
    for item in props.get("free_items", {}).get("items", []):
        start = parse_instant(item.get("start_datetime"))
        if item["slug"] == RESEARCH_SERIES_ID or start is None or start <= now:
            continue
        lessons.append(
            {
                "title": item["title"],
                "url": f"https://maven.com/p/{item['slug']}",
                "start": start,
                "minutes": item.get("duration_minutes"),
            }
        )

    # 从 `course_cohorts` 获取所有已排期的班次，而不是从
    # `next_live_cohort` 为每门课只取一个班次。后一个字段只保存一个班次，所以一门课即使有两个
    # 开课日期，以前也只会展示较近的那个。Maven 为 `agent-engineering`
    # 列出了 2026 年 10 月 3 日和 11 月 21 日两个日期，而 README 只显示了 10 月 3 日。
    # 当一期班正在授课、下一期尚未排定时，该字段的值也是 None，
    # 这曾导致 `research-to-production` 从表中完全消失。
    # `course_cohorts` 以 `course_id` 为键，因此名称、slug 和简介由课程记录提供，
    # 日期由班次记录提供。
    courses_by_id = {
        course.get("course_id") or course.get("id"): course
        for course in props.get("courses", []) + props.get("paid_workshop_courses", [])
    }

    cohorts = []
    for cohort in props.get("course_cohorts", []):
        # 自主学习班次没有开课日期，无需列入日程。未上架的班次不对外销售。
        # 两者都无法提供一个可供读者据以报名的日期。
        if cohort.get("visibility") != "listed" or cohort.get("type") != "live":
            continue
        if (cohort.get("attrs") or {}).get("is_live") is False:
            continue
        course = courses_by_id.get(cohort.get("course_id"))
        if course is None:
            continue
        start = parse_instant(cohort.get("start_date"))
        if start is None or start <= now:
            continue
        slug = course["course_slug"]
        url = f"https://maven.com/stefan-jansen/{slug}"
        if (
            slug == "ml4t-ai-agents"
            and start.astimezone(EASTERN).date() == date(2026, 12, 12)
            and TRADING_OFFER_START <= now < TRADING_OFFER_END
        ):
            url += "?promoCode=ML4T-WS-50"
        cohorts.append(
            {
                "title": course["course_name"],
                "slug": slug,
                "url": url,
                "start": start,
                "end": parse_instant(cohort.get("end_date")),
                "format": course.get("course_format"),
                "description": (course.get("course_description") or "").strip(),
            }
        )

    # 这里列出没有固定日期、读者也能报名或登记的课程。已上架的自主学习班次是
    # 一种情况：名额正在销售，读者可以自行决定何时开始。另一种情况是
    # 没有后续排期的完整课程，因为在当前班次授课期间，课程页面仍然
    # 接受购买和候补登记。工作坊不属于这两种情况：每场工作坊都是一次性活动，
    # 没有日期就没有可向读者推荐的场次。
    scheduled = {c["slug"] for c in cohorts}
    standing = []
    for course in courses_by_id.values():
        slug = course.get("course_slug")
        self_paced = any(
            cohort.get("course_id") == (course.get("course_id") or course.get("id"))
            and cohort.get("type") == "self_paced"
            and cohort.get("visibility") == "listed"
            for cohort in props.get("course_cohorts", [])
        )
        if self_paced:
            mode = "Self-paced, start any time"
        elif slug not in scheduled and course.get("course_format") == "full_course":
            mode = "Next cohort not yet scheduled"
        else:
            continue
        standing.append(
            {
                "title": course["course_name"],
                "slug": slug,
                "url": f"https://maven.com/stefan-jansen/{slug}",
                "mode": mode,
                "description": (course.get("course_description") or "").strip(),
            }
        )

    return (
        sorted(lessons, key=lambda x: x["start"]),
        sorted(cohorts, key=lambda x: x["start"]),
        sorted(standing, key=lambda x: x["title"]),
    )


def recent_lessons(
    props: dict, now: datetime, *, within_days: int = 120, limit: int = 3
) -> list[dict]:
    # 中文说明
    # 已经结束但仍接受报名的免费课。
    #
    # 已结束的课程页面仍接受报名，并向报名者发送录像，所以这些场次仍是
    # 有效的报名入口，并非多余的条目。Maven 的讲师主页数据滚动保留一段时间内的免费课，
    # 既包括即将开课的场次，也包括近期已结束的场次。因此，这份列表每天都随区块的
    # 其余内容一起刷新，始终保持最新，
    # 无需另找数据源。
    #
    # 列表设有两重限制，因为不加限制，链接就会越积越多，而旧场次页面推介的班次
    # 也早已结束。`within_days` 用于剔除过时的场次，
    # `limit` 则限制一行中的链接数量，便于阅读。
    """The free sessions that have already run and still take registrations.

    A past lesson page keeps taking registrations and sends the recording, so the
    sessions that already happened are a signup route and not dead weight. Maven's
    profile payload carries a moving window of free items, upcoming and recent
    together, so this list stays current on the same daily refresh as the rest of
    the block and never needs a second source.

    Bounded twice, because an unbounded list would grow into a wall of links and an
    old session's page sells a cohort that has since run: `within_days` drops the
    stale ones, `limit` keeps the line readable.
    """
    out = []
    for item in props.get("free_items", {}).get("items", []):
        start = parse_instant(item.get("start_datetime"))
        if item["slug"] == RESEARCH_SERIES_ID or start is None or start > now:
            continue
        if (now - start).days > within_days:
            continue
        out.append(
            {
                "title": item["title"],
                "url": f"https://maven.com/p/{item['slug']}",
                "start": start,
            }
        )
    return sorted(out, key=lambda x: x["start"], reverse=True)[:limit]


# 免费课没有可用作键的课程 slug，Maven 为它分配的标识看不出含义
# （`efe730`），因此要根据标题判断主题。先匹配最具体的关键词：
# 讲编程智能体的课会在标题中明确写出这一点。只要标题提到交易，无论“智能体”
# 出现多少次，都归入交易主题。其余课程中，只要标题提到智能体，
# 就归入智能体系统主题。
LESSON_THEME_KEYWORDS = [
    ("coding agent", "coding-agents"),
    ("trading", "ml4t"),
    ("agent", "agents"),
]


def theme_for_lesson(title: str) -> str:
    lowered = title.lower()
    for keyword, theme in LESSON_THEME_KEYWORDS:
        if keyword in lowered:
            return theme
    return OTHER_THEME


def display_name(slug: str, course_name: str) -> str:
    return DISPLAY_NAMES.get(slug, course_name)


def blurb_for(cohort: dict) -> str:
    # 中文说明
    # `What you leave with` 列的单元格始终有内容。
    #
    # 优先使用手写的 BLURBS 条目。由于这张表由人工编辑，而日程自动更新，
    # 新上线的班次起初都没有对应条目。此时改用讲师主页上的
    # course_description，只取第一句。PR #887 就曾因缺少条目，
    # 在仓库首页为 `ml4t-ai-agents` 留下了一个空白单元格。
    """The `What you leave with` cell, never empty.

    A hand-written BLURBS entry wins. Absent one - which is every newly launched
    cohort, since the table is edited by hand and the schedule is not - fall back
    to the profile's own course_description, first sentence only. PR #887 shipped
    an empty cell for `ml4t-ai-agents` this way, on the front page of the repo.
    """
    written = BLURBS.get(cohort["slug"])
    if written:
        return written
    description = cohort.get("description", "")
    if not description:
        raise SystemExit(
            f"{cohort['slug']}: no BLURBS entry and no course_description on the Maven "
            "profile, so the offerings table would ship an empty cell. Add a BLURBS entry."
        )
    first, _, _ = description.partition(". ")
    return first.rstrip(".") + "."


def render_all(
    lessons: list[dict],
    cohorts: list[dict],
    standing: list[dict],
    recent: list[dict] | None = None,
) -> str:
    # 中文说明
    # 每个主题各用一张表，表后列出该主题的免费课。
    #
    # 原来的三张表按排期方式划分为已定日期的班次、未定日期的课程和免费课。
    # 这种划分反映的是生成器自身的逻辑，读者访问页面时关心的并不是这个问题。
    # 它还让自主学习课程很难被发现：本仓库大多数读者想学的是 `Foundations`，
    # 但这门课过去孤零零地列在“尚无开课日期的课程”标题下，
    # 让人以为眼下没有课可上。
    #
    # 因此，`When` 列显示日期范围、`Self-paced` 或 `Waitlist`，
    # 常设课程排在最前面，读者一眼就能找到今天可以开始学的课，
    # 无需逐行查看日期。
    """One table per theme, each followed by that theme's free sessions.

    The three tables this replaces were cut by scheduling mechanics - dated cohort,
    undated course, free lesson - which is the generator's own distinction and not a
    question anybody arrives with. It also buried the self-paced course: `Foundations`
    is the one most readers of this repository want and it sat alone under a heading
    reading "Courses with no date on the calendar", which says nothing is happening.

    A `When` cell therefore carries a date span, `Self-paced` or `Waitlist`, and the
    standing offerings sort first so a reader can start today without reading a date
    column to find out they can.
    """
    by_theme: dict[str, dict[str, list]] = {
        theme: {"offerings": [], "lessons": [], "recent": []} for theme in THEME_ORDER
    }

    for item in standing:
        theme = THEMES.get(item["slug"], OTHER_THEME)
        by_theme[theme]["offerings"].append(
            {
                "sort": (0, item["title"]),
                "when": "Self-paced" if "Self-paced" in item["mode"] else "Waitlist",
                "title": display_name(item["slug"], item["title"]),
                "url": item["url"],
                "campaign": marketing_links.campaign_for_url(item["url"]),
                "content": "readme_offering_" + item["slug"].replace("-", "_"),
                "blurb": blurb_for(item),
            }
        )
    # 每门课占一行，列出所有已排定的开课日期。两个班次只展示较近的一个，
    # 正是 #1130 记录的问题；若把两个班次分成两行，使用相同的标题和简介，
    # 又会把同样的信息重复展示两遍。
    merged: dict[str, dict] = {}
    for item in cohorts:
        row = merged.get(item["slug"])
        if row is None:
            theme = THEMES.get(item["slug"], OTHER_THEME)
            row = merged[item["slug"]] = {
                "theme": theme,
                "sort": (1, item["start"].isoformat()),
                "spans": [],
                "starts": [],
                "title": display_name(item["slug"], item["title"]),
                "url": item["url"],
                "blurb": blurb_for(item),
            }
        # 合并同一课程的不同开课日期时，必须保留特定班次的限时优惠。
        if "promoCode" in parse_qs(urlsplit(item["url"]).query):
            row["url"] = item["url"]
        row["spans"].append(span(item["start"], item["end"]))
        row["starts"].append(item["start"])
    for row in merged.values():
        theme = row.pop("theme")
        row["when"] = " · ".join(row.pop("spans"))
        starts = set(row.pop("starts"))
        row["campaign"] = marketing_links.campaign_for_url(
            row["url"], next(iter(starts)) if len(starts) == 1 else None
        )
        slug = urlsplit(row["url"]).path.rsplit("/", 1)[-1]
        row["content"] = "readme_offering_" + slug.replace("-", "_")
        by_theme[theme]["offerings"].append(row)
    for lesson in lessons:
        by_theme[theme_for_lesson(lesson["title"])]["lessons"].append(lesson)
    for lesson in recent or []:
        by_theme[theme_for_lesson(lesson["title"])]["recent"].append(lesson)

    has_upcoming_series_lesson = any(
        urlsplit(lesson["url"]).path.rsplit("/", 1)[-1] in RESEARCH_SERIES_LESSONS
        for lesson in lessons
    )
    out: list[str] = []
    for theme in THEME_ORDER:
        group = by_theme[theme]
        if not group["offerings"] and not group["lessons"] and not group["recent"]:
            continue
        heading, standfirst = THEME_HEADINGS[theme]
        out += [f"### {heading}", "", standfirst, ""]

        if group["offerings"]:
            out += [
                "| When | Offering | What you leave with |",
                "|------|----------|---------------------|",
            ]
            for item in sorted(group["offerings"], key=lambda x: x["sort"]):
                url = marketing_links.build(
                    item["url"], "github", "readme", item["campaign"], item["content"]
                )
                out.append(f"| {item['when']} | [{item['title']}]({url}) | {item['blurb']} |")
            out.append("")

        if group["lessons"]:
            session_links = []
            for lesson in group["lessons"]:
                lesson_id = urlsplit(lesson["url"]).path.split("/")[2]
                url = marketing_links.build(
                    lesson["url"],
                    "github",
                    "readme",
                    marketing_links.campaign_for_url(lesson["url"], lesson["start"]),
                    "readme_lesson_" + lesson_id,
                )
                session_links.append(f"[{lesson['title']}]({url}) ({when(lesson['start'])})")
            sessions = " · ".join(session_links)
            out += [
                f"**Free live sessions**, with the recording sent to everyone who registers: {sessions}",
                "",
            ]

        if group["recent"]:
            past_links = []
            for lesson in group["recent"]:
                lesson_id = urlsplit(lesson["url"]).path.split("/")[2]
                url = marketing_links.build(
                    lesson["url"],
                    "github",
                    "readme",
                    marketing_links.campaign_for_url(lesson["url"], lesson["start"]),
                    "readme_recording_" + lesson_id,
                )
                day = lesson["start"].astimezone(EASTERN).strftime("%b %-d")
                past_links.append(f"[{lesson['title']}]({url}) ({day})")
            out += [
                "**Recent sessions**, recording free on registration: " + " · ".join(past_links),
                "",
            ]

    if has_upcoming_series_lesson:
        series_url = marketing_links.build(
            f"https://maven.com/lls/{RESEARCH_SERIES_ID}",
            "github",
            "readme",
            f"lesson_{RESEARCH_SERIES_ID}",
            f"readme_lesson_{RESEARCH_SERIES_ID}",
        )
        out += [
            f"**Free lesson series:** [Build a Research Agent: Decisions, Workflows and Tools]({series_url})",
            "",
        ]

    if not out:
        out += [
            f"Nothing is on the calendar right now. [Courses and workshops]({COURSES_URL}) "
            "lists new dates as they are scheduled.",
            "",
        ]

    out.append(
        "*Between cohorts, the [**Insights** newsletter](https://insights.ml4trading.io/) "
        "covers the same ground weekly, source by source.*"
    )
    return "\n".join(out)


def tag_readme_urls(text: str, rendered_block: str) -> str:
    # 中文说明
    # 为直达链接的目标 URL 添加跟踪标记，保留全部可见文字。
    """Tag direct destinations while preserving every visible word."""
    url_pattern = re.compile(r'https://[^\s)<>"\']+')
    planned = {}
    for url in url_pattern.findall(rendered_block):
        parts = urlsplit(url)
        tags = parse_qs(parts.query)
        if "utm_campaign" in tags and "utm_content" in tags:
            planned[(parts.hostname, parts.path)] = (
                tags["utm_campaign"][0],
                tags["utm_content"][0],
            )

    def tagged(match):
        url = match.group()
        parts = urlsplit(url)
        if parts.hostname not in {"maven.com", "ml4trading.io", "insights.ml4trading.io"}:
            return url
        path_id = re.sub(r"[^a-z0-9]+", "_", parts.path.lower()).strip("_") or "home"
        # 在自动生成的区块之外，手写的位置标记是链接所在位置的唯一记录，
        # 指向同一路径的两个链接也分属两个位置。如果生成的区块未给该路径设置标记，
        # 就保留显式指定的 utm_content，否则所有指向
        # /primer/ 的链接都会在报表中记为 readme_resources_primer，不同位置的数据也会合并成一行。
        own_content = parse_qs(parts.query).get("utm_content", [None])[0]
        campaign, content = planned.get(
            (parts.hostname, parts.path),
            (
                marketing_links.campaign_for_url(url),
                own_content or "readme_resources_" + path_id,
            ),
        )
        return marketing_links.build(url, "github", "readme", campaign, content)

    return url_pattern.sub(tagged, text)


def splice(text: str, name: str, body: str) -> str:
    start, end = f"<!-- offerings:{name} start -->", f"<!-- offerings:{name} end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if not pattern.search(text):
        raise SystemExit(f"markers {start} / {end} not found in {README}")
    return pattern.sub(f"{start}\n{body}\n{end}", text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if README is out of date")
    ap.add_argument("--print", dest="show", action="store_true", help="render to stdout only")
    ap.add_argument(
        "--tag-only", action="store_true", help="Update URLs without changing copy or dates"
    )
    args = ap.parse_args()

    try:
        props = fetch_profile()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"could not read {PROFILE_URL}: {exc}", file=sys.stderr)
        return 2

    now = datetime.now(UTC)
    lessons, cohorts, standing = collect(props, now)
    allblock = render_all(lessons, cohorts, standing, recent_lessons(props, now))
    allblock = tag_readme_urls(allblock, allblock)

    if args.show:
        print(allblock)
        return 0

    original = README.read_text()
    updated = tag_readme_urls(
        original if args.tag_only else splice(original, "all", allblock), allblock
    )

    if updated == original:
        # 显示文字：README 中的课程和活动信息已是最新
        print("README offerings are current")
        return 0
    if args.check:
        print(
            "README offerings are stale; run .github/scripts/update_offerings.py", file=sys.stderr
        )
        return 1

    README.write_text(updated)
    # 显示文字：README 已更新：`{len(cohorts)}` 个班次，`{len(standing)}` 门未定日期的课程，`{len(lessons)}` 节免费课
    print(
        f"README updated: {len(cohorts)} cohorts, {len(standing)} without a date, "
        f"{len(lessons)} free lessons"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
