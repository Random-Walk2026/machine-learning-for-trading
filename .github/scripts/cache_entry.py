#!/usr/bin/env python3
# 中文说明
# 恢复操作使用某个缓存条目后，打印 Actions 缓存 API 返回的条目信息。
#
# 周中运行的 `hf-cache-touch` 任务建立在一个判断上：恢复条目会更新其最后访问日期，而 GitHub 会删除超过七天无人访问的条目。这里将日期输出到运行摘要，用本次运行的记录检验这个判断。如果 `last_accessed_at` 不是任务运行的当天，就说明恢复并不算作访问。这样一来，这种延长保留时间的办法就已被证实有误。
#
# 脚本不读写本地文件。即使条目不存在或 API 拒绝请求，也以 0 退出。报告运行到这一步时，主任务有用的工作已经做完。如果仅因报告环节就让原已成功的任务显示失败，大家只会逐渐忽略这个任务。
"""Print what the Actions cache API says about one entry, after a restore touched it.

The midweek `hf-cache-touch` job exists on one claim: restoring an entry updates its
last-accessed date, and GitHub deletes an entry nobody has accessed in over seven
days. This prints the date, so the claim is measured in the run's own summary rather
than assumed. If `last_accessed_at` is not the day the job ran, a restore does not
count as an access and the retention approach is wrong, not merely unproven.

Reads nothing and writes nothing. Exits 0 even when the entry is absent or the API
refuses: the job it reports on is already past its useful work by then, and a
reporting step that fails a green job teaches people to ignore the job.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def entries(repo: str, token: str) -> list[dict]:
    request = urllib.request.Request(  # noqa: S310 - github.com over https, fixed path
        f"https://api.github.com/repos/{repo}/actions/caches?per_page=100",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        return json.loads(response.read())["actions_caches"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--key", required=True, help="the cache key to report on")
    args = parser.parse_args(argv)

    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        # 显示文字：缺少 GITHUB_TOKEN，无法读取缓存 API
        print("no GITHUB_TOKEN, so the cache API cannot be read")
        return 0
    try:
        found = [e for e in entries(args.repo, token) if e["key"] == args.key]
    except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
        # 显式列出要捕获的异常类型。这里若出现未预期的异常，说明脚本存在缺陷，应让异常正常显现。
        # 显示文字：无法读取缓存 API：`{exc}`
        print(f"could not read the cache API: {exc}")
        return 0

    if not found:
        # 显示文字：API 在 `{args.key}` 下没有列出缓存条目
        print(f"the API lists no cache entry under {args.key}")
        return 0
    for entry in found:
        # 显示文字：`{entry['key']}`，版本 `{entry.get('version', '?')[:12]}`，大小 `{entry['size_in_bytes']}` 字节，创建于 `{entry.get('created_at')}`，最近访问于 `{entry.get('last_accessed_at')}`
        print(
            f"{entry['key']}  version {entry.get('version', '?')[:12]}  "
            f"{entry['size_in_bytes']} bytes  "
            f"created {entry.get('created_at')}  last accessed {entry.get('last_accessed_at')}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
