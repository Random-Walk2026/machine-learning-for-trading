# 中文说明
# 提供商预设 - 基础 URL 和默认模型统一在这一处设定。
#
# 学生无需输入基础 URL。只需按名称选择提供商，粘贴一个密钥，
# 也可以指定模型名称：
#
#     LLM_PROVIDER=deepseek          # 选择提供商，其基础 URL 已在下方预设
#     LLM_API_KEY=sk-...             # 你在该提供商处使用的密钥
#     LLM_MODEL=deepseek-v4-pro      # 可选，省略时使用下方的默认模型
#
# 其余各项（兼容 OpenAI 的基础 URL、默认模型）都在这里按提供商预先设定，
# 不属于用户设置。本章只有这张表明确列出端点地址。
# 如果在笔记本中写死端点地址，一旦地址变更，
# 就得同步修改所有写死该地址的笔记本，否则就可能出现这样的情况：
# 主机地址已经变更，全章却有一半笔记本仍指向旧地址。
#
# 各提供商的字段：
#   - ``client``        指定创建客户端实例时使用的类。所有兼容 OpenAI 的主机
#                       （openai、deepseek、openrouter 以及任何 vLLM/LM-Studio/GLM
#                       端点）都使用同一个 OpenAI 客户端，唯一区别在于
#                       ``base_url``。
#   - ``base_url``      固定的端点地址。``None`` 表示使用客户端自带的默认地址
#                       （OpenAI 自己的 URL，或 Anthropic、Google 各自的默认地址）。
#   - ``default_model`` 未设置 ``LLM_MODEL`` 时使用的模型。
"""Provider presets - the one place base URLs and default models are fixed.

Students never type a base URL. They pick a provider by name, paste one key, and
(optionally) name a model:

    LLM_PROVIDER=deepseek          # which provider - base URL is predefined below
    LLM_API_KEY=sk-...             # your key for that provider
    LLM_MODEL=deepseek-v4-pro      # optional; omit to use the default below

Everything else (the OpenAI-compatible base URL, the default model) is predefined
here, per provider, and is not a user setting. This table is the only place in the
chapter that names an endpoint: a notebook that hardcoded one would have to be
edited in step with every other, which is how a chapter ends up pointing half its
notebooks at a host that has moved.

Fields per provider:
  - ``client``        which client class builds it. OpenAI-compatible hosts
                      (openai, deepseek, openrouter, and any vLLM/LM-Studio/GLM
                      endpoint) all share the one OpenAI client, differing only
                      by ``base_url``.
  - ``base_url``      the fixed endpoint. ``None`` means the client's native
                      default (OpenAI's own URL, Anthropic, Google).
  - ``default_model`` used when ``LLM_MODEL`` is unset.
"""

from __future__ import annotations

PROVIDER_PRESETS: dict[str, dict[str, str | None]] = {
    "deepseek": {
        "client": "openai",
        "base_url": "https://api.deepseek.com",
        "default_model": "deepseek-v4-pro",
    },
    "openrouter": {
        "client": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "deepseek/deepseek-chat-v3.1",
    },
    "openai": {
        "client": "openai",
        "base_url": None,
        "default_model": "gpt-4.1-mini",
    },
    "anthropic": {
        "client": "anthropic",
        "base_url": None,
        "default_model": "claude-sonnet-4-20250514",
    },
    "google": {
        "client": "google",
        "base_url": None,
        "default_model": "gemini-2.5-flash",
    },
    "ollama": {
        "client": "ollama",
        "base_url": "http://localhost:11434",
        "default_model": "qwen3:8b",
    },
    "mock": {
        "client": "mock",
        "base_url": None,
        "default_model": "mock-model",
    },
}

# 用户可在 LLM_PROVIDER 中指定的提供商，按提示消息中优先显示的顺序排列。
SUPPORTED_PROVIDERS: tuple[str, ...] = tuple(PROVIDER_PRESETS)
