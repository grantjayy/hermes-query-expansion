"""Offline-only Hermes auxiliary route; callers supply isolated native profile bindings."""

from ipaddress import ip_address
from pathlib import Path
from types import ModuleType
from urllib.parse import urlsplit

from fixtures import Case, Message
from rewriters import NativeResult
from routes import Route


def require_loopback(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.username or parsed.password:
        raise ValueError("native evaluation requires credential-free loopback HTTP")
    try:
        local = ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        local = False
    if not local:
        raise ValueError("native evaluation requires a literal loopback address")


def retrieval_plugin() -> ModuleType:
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    discover_plugins()
    record = get_plugin_manager()._plugins.get("hermes-query-expansion")
    if record is None or not isinstance(record.module, ModuleType):
        raise RuntimeError(
            "hermes-query-expansion must be staged and enabled through native discovery"
        )
    return record.module


def adapter(messages: tuple[Message, ...], case: Case, route: Route) -> NativeResult:
    from agent import auxiliary_client
    from agent.secret_scope import get_secret
    from hermes_cli.config import load_config

    require_loopback(route.base_url)
    config = load_config()
    auxiliary = config.get("auxiliary", {})
    task = auxiliary.get("memory_query_rewrite", {})
    # Admission only: native code still owns resolution, retries and fallback selection.
    # Never let an offline fixture inherit auto/default or credential-pool routes.
    main = config.get("model", {})
    if not isinstance(main, dict) or not main.get("default"):
        raise ValueError("offline native route requires an explicit fixture main model")
    if any(
        config.get(key)
        for key in (
            "fallback_providers",
            "fallback_model",
            "providers",
            "custom_providers",
        )
    ):
        raise ValueError("offline native route forbids extra provider configuration")
    # Bare custom main resolution consults CUSTOM_BASE_URL before model.base_url.
    if get_secret("CUSTOM_BASE_URL"):
        raise ValueError("offline native route forbids CUSTOM_BASE_URL overrides")
    for field, key in (
        ("provider", "provider"),
        ("model", "default"),
        ("base_url", "base_url"),
        ("api_key", "api_key"),
        ("api_mode", "api_mode"),
        ("auth_mode", "auth_mode"),
    ):
        value = auxiliary_client._runtime_main_value(field)
        if value and value != main.get(key):
            raise ValueError(
                "offline native route forbids divergent main runtime overrides"
            )
    entries = [
        task,
        *task.get("fallback_chain", []),
        {**main, "model": main["default"]},
    ]
    for entry in entries:
        if entry.get("provider") != "custom" or not entry.get("model"):
            raise ValueError(
                "offline native route requires explicit custom model entries"
            )
        require_loopback(entry.get("base_url", ""))
        if entry.get("api_key") != "fixture-only":
            raise ValueError(
                "offline native route requires the fixture-only credential"
            )
        if entry.get("api_mode", "chat_completions") != "chat_completions" or entry.get(
            "transport"
        ):
            raise ValueError("offline native route requires chat_completions transport")
    if (route.provider, route.model, route.base_url) != (
        task["provider"],
        task["model"],
        task["base_url"],
    ):
        raise ValueError("native evaluation Route must match the configured primary")
    module = retrieval_plugin()
    parser = getattr(module, "_assistant_content")
    response = auxiliary_client.call_llm(
        task="memory_query_rewrite",
        messages=[message.as_dict() for message in messages],
        temperature=0,
        extra_body={"response_format": {"type": "json_object"}},
    )
    content = parser(response)
    if not isinstance(content, str):
        raise ValueError("native assistant content must be text")
    response_model = getattr(response, "model", None)
    return NativeResult(
        content,
        None,
        None,
        str(Path(auxiliary_client.__file__).resolve())
        + ";"
        + str(Path(module.__file__).resolve()),
        response_model
        if isinstance(response_model, str) and response_model.strip()
        else "unknown",
    )
