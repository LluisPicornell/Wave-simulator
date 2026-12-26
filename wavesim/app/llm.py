"""Conexión con modelos de lenguaje por HTTP: la API de Anthropic y las compatibles con la de OpenAI.

Se habla HTTP directamente, sin los paquetes de cada proveedor, para no añadir dependencias a un simulador que sólo
necesita NumPy y matplotlib. Las claves salen de variables de entorno o se dan para la sesión; nunca se escriben en
disco.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from urllib.parse import urlsplit

ANTHROPIC_URL = "https://api.anthropic.com"
OPENAI_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "claude-opus-5-6"
PROVIDERS = {"anthropic": ANTHROPIC_URL, "openai": OPENAI_URL}
#: Servidores habituales que hablan el protocolo de OpenAI.
PRESETS = {"OpenAI": OPENAI_URL, "Ollama": "http://localhost:11434/v1", "LM Studio": "http://localhost:1234/v1",
           "OpenRouter": "https://openrouter.ai/api/v1"}
SUGGESTED_MODELS = ("claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5", "claude-fable-5-2")

MAX_TOKENS = 64_000
TIMEOUT = 600.0  # s sin recibir nada: un modelo que piensa puede callar varios minutos
RETRIES = 3
_RETRY_STATUS = (408, 429, 500, 502, 503, 504, 529)


class LlmError(Exception):
    """Fallo de la conexión con el modelo, explicado para quien usa la aplicación."""


@dataclass
class Settings:
    """Proveedor, modelo y servidor. ``key``: clave dada para esta sesión, que manda sobre las del entorno."""

    provider: str = "anthropic"
    model: str = DEFAULT_MODEL
    url: str = ANTHROPIC_URL
    key: str = field(default="", repr=False)

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        provider = env.get("WAVESIM_LLM_PROVIDER", "anthropic")
        if provider not in PROVIDERS:
            provider = "anthropic"
        own = env.get("ANTHROPIC_BASE_URL" if provider == "anthropic" else "OPENAI_BASE_URL")
        return cls(provider, env.get("WAVESIM_LLM_MODEL", DEFAULT_MODEL if provider == "anthropic" else ""),
                   (env.get("WAVESIM_LLM_URL") or own or PROVIDERS[provider]).rstrip("/"))

    @property
    def local(self) -> bool:
        return urlsplit(self.url).hostname in ("localhost", "127.0.0.1", "::1")

    def check_url(self) -> None:
        parts = urlsplit(self.url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise LlmError(f"«{self.url}» no es una dirección válida")
        if parts.scheme == "http" and not self.local:
            raise LlmError("la clave y la escena viajarían sin cifrar: usa una dirección https")

    def credential(self) -> tuple[str, str]:
        """``(de dónde sale, clave)``; cadenas vacías si no hay.

        Las variables de un proveedor sólo se usan con su propio servidor: así una clave no acaba en otro sitio por
        cambiar la dirección.
        """
        env = os.environ
        if self.key:
            return "esta sesión", self.key
        if env.get("WAVESIM_LLM_KEY") and self.url == env.get("WAVESIM_LLM_URL", PROVIDERS[self.provider]).rstrip("/"):
            return "WAVESIM_LLM_KEY", env["WAVESIM_LLM_KEY"]
        names, base = (("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"), "ANTHROPIC_BASE_URL") \
            if self.provider == "anthropic" else (("OPENAI_API_KEY",), "OPENAI_BASE_URL")
        if self.url == env.get(base, PROVIDERS[self.provider]).rstrip("/"):
            for name in names:
                if env.get(name):
                    return name, env[name]
            if self.provider == "anthropic" and shutil.which("ant"):
                return "ant auth login", ""
        return "", ""

    @property
    def ready(self) -> bool:
        """¿Se puede preguntar? Un servidor local puede no pedir clave."""
        return bool(self.model) and (self.local or bool(self.credential()[0]))


@dataclass
class Tool:
    """Herramienta que se ofrece al modelo. ``params``: nombre y descripción de cada texto que recibe."""

    name: str
    description: str
    params: dict[str, str]
    optional: tuple[str, ...] = ()

    @property
    def schema(self) -> dict:
        return {"type": "object", "properties": {k: {"type": "string", "description": v}
                                                 for k, v in self.params.items()},
                "required": [k for k in self.params if k not in self.optional], "additionalProperties": False}

    def valid(self, given) -> bool:
        return (isinstance(given, dict) and set(given) <= set(self.params)
                and all(isinstance(v, str) for v in given.values()) and set(self.schema["required"]) <= set(given))


@dataclass
class ToolCall:
    """Petición del modelo. ``input`` es ``None`` si lo que ha escrito (``raw``) no se entiende."""

    id: str
    name: str
    input: dict | None
    raw: str = ""


@dataclass
class ToolResult:
    call: ToolCall
    text: str
    error: bool = False
    images: list[str] = field(default_factory=list)  # PNG en base64


@dataclass
class Reply:
    """Respuesta. ``stop``: ``fin``, ``herramientas``, ``limite``, ``rechazo`` o ``invalida``."""

    text: str
    calls: list[ToolCall]
    stop: str
    detail: str = ""


class Cancelled(Exception):
    """El usuario ha parado la respuesta."""


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
def _explain(error: urllib.error.HTTPError) -> str:
    """Mensaje de un error HTTP, con el que haya dado el servidor."""
    try:
        body = json.loads(error.read())
        inner = body.get("error", body)
        detail = inner.get("message", "") if isinstance(inner, dict) else str(inner)
    except (ValueError, AttributeError, OSError):
        detail = ""
    what = {401: "la clave no es válida", 403: "la clave no tiene permiso", 404: "no existe ese modelo o esa dirección",
            413: "la conversación es demasiado larga", 429: "se ha alcanzado el límite de uso",
            529: "el servicio está saturado"}.get(error.code, f"el servidor ha respondido con un error {error.code}")
    return f"{what}: {detail}" if detail else what


def _open(settings: Settings, path: str, headers: dict, body: dict | None, cancel: threading.Event):
    """Abre la petición, con reintentos si el servicio está ocupado."""
    settings.check_url()
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    handlers = [urllib.request.ProxyHandler({})] if settings.local else []
    opener = urllib.request.build_opener(*handlers, _NoRedirect())
    for attempt in range(RETRIES + 1):
        request = urllib.request.Request(settings.url + path, data, {"Content-Type": "application/json",
                                                                     "User-Agent": "wavesim", **headers})
        try:
            return opener.open(request, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            if e.code not in _RETRY_STATUS or attempt == RETRIES:
                raise LlmError(_explain(e)) from None
            after = e.headers.get("retry-after", "")
            pause = min(float(after), 60.0) if after.replace(".", "", 1).isdigit() else 2.0 ** attempt
        except (urllib.error.URLError, OSError) as e:
            if attempt == RETRIES or settings.local:
                raise LlmError(f"no se ha podido conectar con {settings.url}: {getattr(e, 'reason', e)}") from None
            pause = 2.0 ** attempt
        if cancel.wait(pause):
            raise Cancelled
    raise AssertionError("inalcanzable")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """No sigue redirecciones: llevarían la clave a otro servidor."""

    def redirect_request(self, *_args):
        return None


def _events(response, cancel: threading.Event) -> Iterator[dict]:
    """Datos de una respuesta en streaming (SSE)."""
    try:
        for line in response:
            if cancel.is_set():
                raise Cancelled
            if line.startswith(b"data:"):
                payload = line[5:].strip()
                if payload and payload != b"[DONE]":
                    yield json.loads(payload)
    except (OSError, ValueError) as e:
        raise LlmError(f"se ha cortado la respuesta: {e}") from None


def _parse_input(raw: str) -> dict:
    """Argumentos de una herramienta tal como los ha escrito el modelo; vacíos si no son un objeto JSON."""
    try:
        given = json.loads(raw or "{}")
    except ValueError:
        return {}
    return given if isinstance(given, dict) else {}


# --------------------------------------------------------------------------
# Conversaciones
# --------------------------------------------------------------------------
class Chat:
    """Conversación con un modelo. El historial sólo crece: nunca se reescribe lo ya enviado."""

    images = False  # ¿admite imágenes en los resultados de las herramientas?

    def __init__(self, settings: Settings, system: str, tools: list[Tool]):
        self.settings, self.system, self.tools = settings, system, {t.name: t for t in tools}
        self.messages: list[dict] = []

    def _call(self, id_: str, name: str, raw: str) -> ToolCall:
        given, tool = _parse_input(raw), self.tools.get(name)
        return ToolCall(id_, name, given if tool is not None and tool.valid(given) else None, raw)

    def user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def results(self, results: list[ToolResult]) -> None:
        raise NotImplementedError

    def reply(self, on_text: Callable[[str], None], cancel: threading.Event) -> Reply:
        """Pide la siguiente respuesta. Si se corta o se rechaza, no se guarda en el historial."""
        raise NotImplementedError


class AnthropicChat(Chat):
    """API de mensajes de Anthropic."""

    images = True
    _STOPS = {"end_turn": "fin", "stop_sequence": "fin", "tool_use": "herramientas", "max_tokens": "limite",
              "model_context_window_exceeded": "limite", "refusal": "rechazo", "schema_enforcement_failed": "invalida"}

    @property
    def _official(self) -> bool:
        return self.settings.url == ANTHROPIC_URL

    def headers(self) -> dict[str, str]:
        source, key = self.settings.credential()
        headers = {"anthropic-version": "2026-10-21"}
        if self._fallbacks:
            headers["anthropic-beta"] = "server-side-fallback-2026-07-01"
        if source == "ant auth login":
            found = subprocess.run(["ant", "auth", "print-credentials", "--access-token"], capture_output=True,
                                   text=True, timeout=30)
            if found.returncode or not found.stdout.strip():
                raise LlmError("no hay ninguna clave: define ANTHROPIC_API_KEY o entra con «ant auth login»")
            headers["Authorization"] = f"Bearer {found.stdout.strip()}"
        elif source == "ANTHROPIC_AUTH_TOKEN":
            headers["Authorization"] = f"Bearer {key}"
        elif key:
            headers["x-api-key"] = key
        return headers

    @property
    def _fallbacks(self) -> bool:
        """Si el modelo rechaza una petición por sus filtros, la API la repite con otro. No todos lo admiten."""
        return self._official and self.settings.model.startswith(("claude-opus-5", "claude-sonnet-5-",
                                                                   "claude-fable-5-"))

    def _body(self) -> dict:
        tools = [{"name": t.name, "description": t.description, "input_schema": t.schema} for t in self.tools.values()]
        if self._official:  # los trozos de código llegan según se escriben; un intermediario puede no admitirlo
            tools = [{**t, "eager_input_streaming": True} for t in tools]
        body = {"model": self.settings.model, "max_tokens": MAX_TOKENS, "stream": True, "system": self.system,
                "tools": tools, "messages": self.messages, "cache_control": {"type": "ephemeral"}}
        if self.settings.model.startswith(("claude-opus-5", "claude-sonnet-5", "claude-fable-5", "claude-haiku-5")):
            body["output_config"] = {"effort": "medium"}
        if self._fallbacks:
            body["fallbacks"] = "default"
        return body

    def results(self, results: list[ToolResult]) -> None:
        content = []
        for r in results:
            blocks = [{"type": "text", "text": r.text}] + [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": i}} for i in r.images]
            content.append({"type": "tool_result", "tool_use_id": r.call.id, "content": blocks,
                            **({"is_error": True} if r.error else {})})
        self.messages.append({"role": "user", "content": content})

    def reply(self, on_text, cancel) -> Reply:
        blocks: dict[int, dict] = {}
        raw: dict[int, str] = {}
        stop, detail = "", ""
        with _open(self.settings, "/v1/messages", self.headers(), self._body(), cancel) as response:
            for event in _events(response, cancel):
                kind = event.get("type")
                if kind == "content_block_start":
                    blocks[event["index"]] = event["content_block"]
                elif kind == "content_block_delta":
                    self._apply(blocks[event["index"]], event["delta"], raw, event["index"], on_text)
                elif kind == "message_delta":
                    stop = event["delta"].get("stop_reason") or stop
                    detail = str((event["delta"].get("stop_details") or {}).get("category") or "")
                elif kind == "error":
                    raise LlmError(event.get("error", {}).get("message", "el servicio ha fallado a mitad"))
        if not stop:
            raise LlmError("se ha cortado la respuesta")
        calls = []
        for index, block in sorted(blocks.items()):
            if block["type"] == "tool_use":
                block["input"] = _parse_input(raw.get(index, ""))
                calls.append(self._call(block["id"], block["name"], raw.get(index, "")))
        content = [b for _, b in sorted(blocks.items())]
        text = "".join(b["text"] for b in content if b["type"] == "text")
        if stop in ("end_turn", "stop_sequence", "tool_use", "pause_turn") and content:
            self.messages.append({"role": "assistant", "content": content})
        if stop == "pause_turn":
            return self.reply(on_text, cancel)
        return Reply(text, calls if stop == "tool_use" else [], self._STOPS.get(stop, "fin"), detail)

    @staticmethod
    def _apply(block: dict, delta: dict, raw: dict[int, str], index: int, on_text) -> None:
        kind = delta.get("type")
        if kind == "text_delta":
            block["text"] += delta["text"]
            on_text(delta["text"])
        elif kind == "input_json_delta":
            raw[index] = raw.get(index, "") + delta["partial_json"]
        elif kind == "thinking_delta":
            block["thinking"] = block.get("thinking", "") + delta["thinking"]
        elif kind == "signature_delta":
            block["signature"] = block.get("signature", "") + delta["signature"]


class OpenAIChat(Chat):
    """Protocolo de OpenAI (``/chat/completions``), que también hablan Ollama, LM Studio, vLLM u OpenRouter."""

    _STOPS = {"stop": "fin", "tool_calls": "herramientas", "length": "limite", "content_filter": "rechazo"}

    def headers(self) -> dict[str, str]:
        _, key = self.settings.credential()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _body(self) -> dict:
        tools = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                   "parameters": t.schema}} for t in self.tools.values()]
        return {"model": self.settings.model, "stream": True, "tools": tools,
                "messages": [{"role": "system", "content": self.system}, *self.messages]}

    def results(self, results: list[ToolResult]) -> None:
        self.messages += [{"role": "tool", "tool_call_id": r.call.id,
                           "content": ("Error: " if r.error else "") + r.text} for r in results]

    def reply(self, on_text, cancel) -> Reply:
        text, stop = "", ""
        parts: dict[int, dict[str, str]] = {}
        with _open(self.settings, "/chat/completions", self.headers(), self._body(), cancel) as response:
            for event in _events(response, cancel):
                if "error" in event:
                    error = event["error"]
                    raise LlmError(error.get("message", "") if isinstance(error, dict) else str(error))
                for choice in event.get("choices", [])[:1]:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        text += delta["content"]
                        on_text(delta["content"])
                    for k, c in enumerate(delta.get("tool_calls") or []):
                        part = parts.setdefault(c.get("index", k), {"id": "", "name": "", "arguments": ""})
                        part["id"] = c.get("id") or part["id"]
                        function = c.get("function") or {}
                        part["name"] += function.get("name") or ""
                        part["arguments"] += function.get("arguments") or ""
                    stop = choice.get("finish_reason") or stop
        if not stop:
            raise LlmError("se ha cortado la respuesta")
        if stop == "stop" and parts:  # algunos servidores no distinguen el final con herramientas
            stop = "tool_calls"
        calls = []
        if stop == "tool_calls":
            for k, p in sorted(parts.items()):
                calls.append(self._call(p["id"] or f"llamada_{len(self.messages)}_{k}", p["name"], p["arguments"]))
        if stop in ("stop", "tool_calls"):
            message: dict = {"role": "assistant", "content": text or None}
            if calls:
                message["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                    "name": c.name, "arguments": c.raw or "{}"}} for c in calls]
            self.messages.append(message)
        return Reply(text, calls, self._STOPS.get(stop, "fin"))


def new_chat(settings: Settings, system: str, tools: list[Tool]) -> Chat:
    return (AnthropicChat if settings.provider == "anthropic" else OpenAIChat)(settings, system, tools)


def list_models(settings: Settings) -> list[str]:
    """Modelos que ofrece el servidor."""
    chat = new_chat(settings, "", [])
    path = "/v1/models?limit=100" if settings.provider == "anthropic" else "/models"
    with _open(settings, path, chat.headers(), None, threading.Event()) as response:
        try:
            return [m["id"] for m in json.load(response)["data"]]
        except (ValueError, KeyError, TypeError):
            raise LlmError("el servidor no da la lista de modelos") from None
