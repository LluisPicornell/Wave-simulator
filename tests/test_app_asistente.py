"""Asistente (``wavesim.app.assistant``) y conexión con los modelos (``llm``), contra un servidor de mentira."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from wavesim.app import llm
from wavesim.app.assistant import Assistant, describe_view
from wavesim.app.kernel import Kernel
from wavesim.app.llm import LlmError, Settings, Tool
from wavesim.lang import SceneError, Session
from wavesim.lang.reference import gallery

SCENE = """cuerpo c { ancho: 10 mm, profundidad: 10 mm, anatomia: vacio, relleno: musculo }
microondas m { cuerpo: c, frecuencia: 3 GHz }
mostrar m
escribir "potencia"
"""
_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY", "OPENAI_BASE_URL",
        "WAVESIM_LLM_KEY", "WAVESIM_LLM_URL", "WAVESIM_LLM_MODEL", "WAVESIM_LLM_PROVIDER")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)


class FakeModel:
    """Servidor que contesta con las respuestas preparadas y apunta lo que recibe."""

    def __init__(self):
        self.answers, self.requests = [], []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self._send(200, json.dumps({"data": [{"id": "uno"}, {"id": "dos"}]}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                answer = fake.answers.pop(0)
                if isinstance(answer, tuple):
                    status, data, headers = (*answer, {})[:3]
                    return self._send(status, json.dumps(data).encode(), headers)
                return self._send(200, "".join(f"data: {json.dumps(e)}\n\n" for e in answer).encode())

            def _send(self, status, data, headers=None):
                self.send_response(status)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture
def model():
    out = FakeModel()
    yield out
    out.server.shutdown()
    out.server.server_close()


def claude(*blocks, stop="end_turn", **delta):
    """Respuesta de la API de mensajes: textos y ``(id, herramienta, argumentos)``."""
    events = [{"type": "message_start", "message": {}}]
    for k, b in enumerate(blocks):
        if isinstance(b, str):
            events += [{"type": "content_block_start", "index": k, "content_block": {"type": "text", "text": ""}},
                       *({"type": "content_block_delta", "index": k, "delta": {"type": "text_delta", "text": t}}
                         for t in (b[:3], b[3:]))]
        elif isinstance(b, dict):
            events += [{"type": "content_block_start", "index": k, "content_block": {"type": "thinking",
                                                                                     "thinking": ""}},
                       {"type": "content_block_delta", "index": k, "delta": {"type": "signature_delta",
                                                                             "signature": b["signature"]}}]
        else:
            raw = b[2] if isinstance(b[2], str) else json.dumps(b[2])
            events += [{"type": "content_block_start", "index": k, "content_block": {
                "type": "tool_use", "id": b[0], "name": b[1], "input": {}}}]
            events += [{"type": "content_block_delta", "index": k, "delta": {"type": "input_json_delta",
                                                                             "partial_json": t}}
                       for t in (raw[:5], raw[5:])]
        events.append({"type": "content_block_stop", "index": k})
    return events + [{"type": "message_delta", "delta": {"stop_reason": stop, **delta}}, {"type": "message_stop"}]


def openai(text="", calls=(), stop=None):
    events = [{"choices": [{"delta": {"role": "assistant", "content": t}}]} for t in (text[:3], text[3:]) if t]
    for k, (id_, name, args) in enumerate(calls):
        raw = json.dumps(args)
        events += [{"choices": [{"delta": {"tool_calls": [{"index": k, "id": id_, "function": {
                       "name": name, "arguments": raw[:4]}}]}}]},
                   {"choices": [{"delta": {"tool_calls": [{"index": k, "function": {"arguments": raw[4:]}}]}}]}]
    return events + [{"choices": [{"delta": {}, "finish_reason": stop or ("tool_calls" if calls else "stop")}]}]


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    out = Kernel(tmp_path_factory.mktemp("trabajo"), lambda *_: None)
    yield out
    out.close()


@pytest.fixture
def ask(model, kernel):
    """Crea un asistente y devuelve una función que pregunta y espera los sucesos."""
    events, session = [], Session()

    def build(provider="anthropic", **settings):
        made = Assistant(lambda t: session.check(t).as_dict(), kernel.submit, lambda k, d: events.append((k, d)),
                         Settings(provider, "modelo", model.url, "clave-de-prueba"))
        for name, value in settings.items():
            setattr(made, name, value)

        def question(text="hola", scene=""):
            events.clear()
            made.send(text, scene)
            made.wait()
            return events
        question.assistant = made
        return question
    return build


def of(events, kind):
    return [d for k, d in events if k == kind]


# --------------------------------------------------------------------------
# API de Anthropic
# --------------------------------------------------------------------------
def test_simple_answer(ask, model):
    question = ask()
    model.answers = [claude({"signature": "firma"}, "Hola, ¿qué simulamos?"), claude("Vale.")]
    events = question("hola", "escena uno")
    assert "".join(d["text"] for d in of(events, "asistente_texto")) == "Hola, ¿qué simulamos?"
    assert events[0] == ("asistente_usuario", {"text": "hola"}) and events[-1] == ("asistente_fin", {"error": None})
    path, headers, body = model.requests[0]
    assert path == "/v1/messages" and headers["x-api-key"] == "clave-de-prueba"
    assert headers["anthropic-version"] == "2026-10-21"
    assert not {"temperature", "top_p", "top_k", "thinking", "tool_choice"} & set(body) and body["stream"] is True
    assert "ecografia" in body["system"] and "escena uno" in body["messages"][0]["content"]
    # El historial sólo crece, con el pensamiento intacto, y la escena no se repite si no ha cambiado
    question("sí", "escena uno")
    later = model.requests[1][2]["messages"]
    assert later[0] == body["messages"][0] and later[1]["content"][0] == {"type": "thinking", "thinking": "",
                                                                          "signature": "firma"}
    assert later[2] == {"role": "user", "content": "sí"}


def test_official_api_options():
    tools = [Tool("ayuda", "x", {"nombre": "y"})]
    chat = llm.new_chat(Settings(key="k"), "sistema", tools)
    body = chat._body()
    assert body["model"] == "claude-opus-5-6" and body["fallbacks"] == "default"
    assert body["output_config"] == {"effort": "medium"} and body["tools"][0]["eager_input_streaming"] is True
    assert "server-side-fallback" in chat.headers()["anthropic-beta"]
    small = llm.new_chat(Settings(model="claude-haiku-5-5", key="k"), "sistema", tools)
    assert "fallbacks" not in small._body() and "anthropic-beta" not in small.headers()


def test_it_checks_runs_and_proposes(ask, model):
    question = ask()
    model.answers = [
        claude("Miro.", ("t1", "comprobar_escena", {"codigo": "cuerpo c { anchoo: 1 mm }"}),
               ("t2", "ayuda", {"nombre": "cuerpo"}), stop="tool_use"),
        claude(("t3", "ejecutar_escena", {"codigo": SCENE + 'guardar m en "a.png"'}), stop="tool_use"),
        claude(("t4", "proponer_escena", {"codigo": SCENE, "resumen": "Microondas"}), stop="tool_use"),
        claude("Hecho.")]
    events = question()
    assert of(events, "propuesta")[0]["code"] == SCENE and events[-1][1] == {"error": None}
    assert len(of(events, "asistente_accion")) == 3
    # Los resultados de una respuesta van juntos en un solo mensaje
    first = model.requests[1][2]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in first] == ["t1", "t2"] and first[0]["is_error"] is True
    assert "línea 1" in first[0]["content"][0]["text"] and "¿Querías decir «ancho»?" in first[0]["content"][0]["text"]
    ran = model.requests[2][2]["messages"][-1]["content"][0]
    text = ran["content"][0]["text"]
    assert "potencia" in text and "[imagen]" in text and "no se ha guardado" in text and "is_error" not in ran
    assert ran["content"][1]["source"]["media_type"] == "image/png"


@pytest.mark.parametrize("given", ['{"codigo": ', {"otro": "x"}, {"codigo": 3}, {}, "[1]"])
def test_malformed_tool_input_is_returned_to_the_model(ask, model, given):
    model.answers = [claude(("t1", "comprobar_escena", given), stop="tool_use"), claude("Perdón.")]
    events = ask()()
    result = model.requests[1][2]["messages"][-1]["content"][0]
    assert result["is_error"] is True and "no son válidos" in result["content"][0]["text"]
    assert isinstance(model.requests[1][2]["messages"][1]["content"][0]["input"], dict)
    assert events[-1][1]["error"] is None


def test_limits_of_what_it_can_run(ask, model):
    model.answers = [claude(("t1", "ejecutar_escena", {"codigo": SCENE}), stop="tool_use"), claude("Vale.")]
    ask(can_run=False)()
    assert "no permite" in model.requests[1][2]["messages"][-1]["content"][0]["content"][0]["text"]
    model.answers = [claude(("t1", "ejecutar_escena", {"codigo": gallery()[3]["code"]}), stop="tool_use"),
                     claude("Vale.")]
    ask(time_limit=0.01)()
    assert "el límite es" in model.requests[3][2]["messages"][-1]["content"][0]["content"][0]["text"]


@pytest.mark.parametrize("stop, message", [("max_tokens", "demasiado larga"), ("refusal", "ha rechazado"),
                                           ("schema_enforcement_failed", "mal formada")])
def test_unfinished_answers_run_nothing(ask, model, stop, message):
    question = ask()
    model.answers = [claude(("t1", "ejecutar_escena", {"codigo": SCENE}), stop=stop), claude("Hola.")]
    events = question()
    assert message in events[-1][1]["error"] and not of(events, "asistente_accion")
    question("otra vez")  # la conversación sigue siendo válida: la respuesta cortada no se guarda
    assert [m["role"] for m in model.requests[1][2]["messages"]] == ["user", "user"]


def test_errors_and_retries(ask, model, monkeypatch):
    question = ask()
    model.answers = [(429, {"error": {"message": "despacio"}}, {"retry-after": "0"}), claude("Ya.")]
    assert question()[-1][1] == {"error": None} and len(model.requests) == 2
    model.answers = [(401, {"error": {"type": "authentication_error", "message": "invalid x-api-key"}})]
    error = question()[-1][1]["error"]
    assert "la clave no es válida" in error and "clave-de-prueba" not in error
    model.answers = [(302, {}, {"Location": "http://127.0.0.1:1/robo"})]
    assert "error 302" in question()[-1][1]["error"]  # no se sigue: llevaría la clave a otro sitio
    model.answers = [claude("A medias")[:-2]]
    assert "se ha cortado" in question()[-1][1]["error"]
    model.answers = [[{"type": "error", "error": {"message": "Overloaded"}}]]
    assert "Overloaded" in question()[-1][1]["error"]


def test_stop_answers_every_tool_call(ask, model):
    question = ask()
    made = question.assistant
    real = made._use

    def stop_first(call, images, cancel):
        made.stop()
        return real(call, images, cancel)
    made._use = stop_first
    model.answers = [claude(("t1", "ayuda", {"nombre": "cuerpo"}), ("t2", "ayuda", {"nombre": "tac"}), stop="tool_use"),
                     claude("Sigo.")]
    assert question()[-1][1]["stopped"] is True
    made._use = real
    question("sigue")
    messages = model.requests[1][2]["messages"]
    assert [r["tool_use_id"] for r in messages[2]["content"]] == ["t1", "t2"] and messages[3]["content"] == "sigue"


# --------------------------------------------------------------------------
# Servidores compatibles con OpenAI
# --------------------------------------------------------------------------
def test_openai_protocol(ask, model):
    model.answers = [openai("Voy.", [("a", "comprobar_escena", {"codigo": SCENE}), ("b", "ayuda", {"nombre": "x"})]),
                     openai("Lista.", stop="stop")]
    events = ask("openai")()
    assert "".join(d["text"] for d in of(events, "asistente_texto")) == "Voy.Lista." and events[-1][1]["error"] is None
    path, headers, body = model.requests[1]
    assert path == "/chat/completions" and headers["authorization"] == "Bearer clave-de-prueba"
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool"]
    assert json.loads(body["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {"codigo": SCENE}
    assert "La escena es válida" in body["messages"][3]["content"]


# --------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------
def test_keys_come_from_the_environment(monkeypatch):
    assert not Settings.from_env().ready
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    s = Settings.from_env()
    assert s.ready and s.credential() == ("ANTHROPIC_API_KEY", "a") and "'a'" not in repr(s)
    # La clave de un proveedor no se manda a otra dirección
    assert Settings(url="https://otro.example").credential() == ("", "")
    monkeypatch.setenv("WAVESIM_LLM_PROVIDER", "openai")
    monkeypatch.setenv("WAVESIM_LLM_URL", "https://otro.example/v1/")
    monkeypatch.setenv("WAVESIM_LLM_MODEL", "m")
    monkeypatch.setenv("WAVESIM_LLM_KEY", "b")
    s = Settings.from_env()
    assert (s.provider, s.url, s.model, s.credential()[1]) == ("openai", "https://otro.example/v1", "m", "b")


def test_configure(model):
    made = Assistant(lambda t: {}, None, lambda *_: None)
    status = made.configure({"provider": "openai", "url": model.url, "model": "", "key": "secreta"})
    assert not status["ready"] and "secreta" not in json.dumps(status) and made.models() == {"models": ["uno", "dos"]}
    assert made.configure({"provider": "openai", "url": model.url, "model": "uno"})["ready"]
    assert made.settings.key == "secreta"
    made.configure({"provider": "openai", "url": "https://otro.example", "model": "uno"})
    assert made.settings.key == ""  # la clave era para el otro servidor
    with pytest.raises(SceneError, match="sin cifrar"):
        made.configure({"provider": "openai", "url": "http://otro.example", "model": "uno"})
    with pytest.raises(SceneError, match="no está conectado"):
        made.send("hola")
    with pytest.raises(LlmError):
        Settings(url="ftp://x").check_url()


def test_views_are_described_with_numbers():
    views = []
    Session(emit=lambda k, d: views.append(d["view"]) if k == "vista" else None).run(
        SCENE + "mostrar c\n" 'grafica { curva: curva([1, 2, 3], [1, 9, 4], "a") }\n'
        'tabla { columnas: ["n"], fila: [5] }')
    image, body, plot, table = map(describe_view, views)
    assert "máximo" in image and "músculo" in body and "(2, 9)" in plot and "máximo 9 en 2" in plot and "5" in table
