"""One chat request to the LLM serving endpoint.

Credentials come from the Databricks SDK. Inside Model Serving they are the
short-lived credentials issued for the endpoint this model declared as a
resource when it was logged; in a job or a notebook they are the caller's.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import requests

_session = requests.Session()
_connection: tuple[str, object] | None = None
_lock = threading.Lock()


class LlmError(Exception):
    """The LLM call did not produce a reply. The message starts with a short code."""


@dataclass
class Reply:
    text: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None


def _workspace() -> tuple[str, object]:
    """Workspace URL and a callable returning request headers, resolved once."""
    global _connection
    with _lock:
        if _connection is None:
            import databricks.sdk

            config = databricks.sdk.WorkspaceClient().config
            _connection = (config.host.rstrip("/"), config.authenticate)
        return _connection


def _text(content) -> str:
    """Message content as text. Some models return a list of parts, with reasoning among them."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def chat(endpoint_name: str, messages: list[dict], request: dict, timeout_seconds: float) -> Reply:
    """Send `messages` to a chat-completions endpoint. `request` is merged into the body as is."""
    try:
        host, authenticate = _workspace()
        response = _session.post(
            f"{host}/serving-endpoints/{endpoint_name}/invocations",
            json={**request, "messages": messages},
            headers={**authenticate(), "Content-Type": "application/json"},
            timeout=timeout_seconds,
        )
    except requests.Timeout as error:
        raise LlmError("llm_timeout") from error
    except Exception as error:
        raise LlmError(f"llm_unreachable: {type(error).__name__}: {error}") from error
    if response.status_code != 200:
        raise LlmError(f"llm_http_{response.status_code}: {response.text[:200]}")
    try:
        body = response.json()
        choice = body["choices"][0]
        usage = body.get("usage") or {}
        return Reply(
            text=_text(choice["message"]["content"]),
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
    except Exception as error:
        raise LlmError(f"llm_malformed_response: {type(error).__name__}: {error}") from error
