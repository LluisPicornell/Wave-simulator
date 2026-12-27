"""Servidor local de la aplicación (``wavesim.app.server``): permisos, datos, archivos y resultados."""

import http.client
import json
import threading
import time
from urllib.parse import quote, urlsplit

import pytest

from wavesim.app.server import App, Server, formats

SCENE = """cuerpo c { ancho: 10 mm, profundidad: 10 mm, anatomia: vacio, relleno: musculo }
microondas m { cuerpo: c, frecuencia: 3 GHz }
mostrar c, m
escribir "listo"
grafica { curva: curva([1, 2, 3], [1, 4, 9], "cuadrados") }
"""


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    app = App(tmp_path_factory.mktemp("trabajo"))
    out = Server(app)
    threading.Thread(target=out.serve_forever, daemon=True).start()
    yield out
    out.shutdown()
    out.server_close()
    app.close()


class Client:
    def __init__(self, server, token=None):
        self.server = server
        self.headers = {"X-Wavesim-Token": server.token if token is None else token}

    def raw(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=60)
        try:
            c.request(method, path, body, {**self.headers, **(headers or {})})
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        finally:
            c.close()

    def get(self, path, expect=200):
        status, _, body = self.raw("GET", path)
        assert status == expect, body
        return json.loads(body)

    def post(self, path, expect=200, **data):
        status, _, body = self.raw("POST", path, json.dumps(data), {"Content-Type": "application/json"})
        assert status == expect, body
        return json.loads(body)

    def run(self, route="/api/run", **data):
        """Encarga un trabajo y devuelve sus sucesos cuando acaba."""
        job, since, found = self.post(route, **data)["job"], 0, []
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            for e in self.get(f"/api/events?since={since}")["events"]:
                since = e["seq"]
                if e["data"].get("job") == job:
                    found.append(e)
                    if e["kind"] == "fin":
                        return found
        raise AssertionError("el trabajo no termina")


@pytest.fixture
def client(server):
    return Client(server)


# --------------------------------------------------------------------------
# Quién puede entrar
# --------------------------------------------------------------------------
def test_the_key_becomes_a_cookie(server):
    visitor = Client(server, token="")
    url = urlsplit(server.url)
    status, headers, _ = visitor.raw("GET", f"/?{url.query}")
    assert status == 303 and headers["Location"] == "/"
    cookie = headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    status, headers, body = visitor.raw("GET", "/", headers={"Cookie": cookie.split(";")[0]})
    assert status == 200 and b"Wavesim" in body and "default-src 'self'" in headers["Content-Security-Policy"]


@pytest.mark.parametrize("path", ["/", "/api/info", "/api/file?name=a.onda", "/static/main.js", "/?token=otra"])
def test_nothing_is_served_without_the_key(server, path):
    assert Client(server, token="").raw("GET", path)[0] == 403
    assert Client(server, token="falsa").raw("GET", path)[0] == 403


@pytest.mark.parametrize("headers", [{"Host": "malo.example"}, {"Origin": "http://malo.example"},
                                     {"Origin": "null"}])
def test_other_sites_cannot_use_it(client, headers):
    json_type = {"Content-Type": "application/json"}
    assert client.raw("POST", "/api/line", json.dumps({"text": "1"}), {**json_type, **headers})[0] == 403
    assert client.raw("GET", "/api/info", headers=headers)[0] == 403


def test_forms_from_other_pages_are_refused(client):
    assert client.raw("POST", "/api/run", "text=1", {"Content-Type": "text/plain"})[0] == 400
    assert client.raw("POST", "/api/run", "{mal", {"Content-Type": "application/json"})[0] == 400
    assert client.post("/api/run", expect=400)["error"].startswith("petición incorrecta")


@pytest.mark.parametrize("path", ["/static/../server.py", "/static/%2e%2e/server.py", "/static/no.js", "/api/no"])
def test_unknown_paths(client, path):
    assert client.raw("GET", path)[0] == 404


# --------------------------------------------------------------------------
# Escenas
# --------------------------------------------------------------------------
def test_info_describes_the_language(client):
    info = client.get("/api/info")
    assert {"cuerpo", "ecografia"} <= {c["name"] for c in info["components"]}
    assert "mm" in info["units"] and "musculo" in info["materials"] and "higado" in info["organs"]
    assert len(info["gallery"]) >= 10
    assert info["assistant"]["provider"] in ("anthropic", "openai") and "key" not in info["assistant"]


def test_check_preview_and_edit(client):
    check = client.post("/api/check", text=SCENE)
    assert check["ok"] and [c["type"] for c in check["outline"]] == ["cuerpo", "microondas", "grafica"]
    assert client.post("/api/check", text="cuerpo c {")["outline"] is None
    view = client.post("/api/preview", text=SCENE, name="c")["view"]
    assert view["kind"] == "cuerpo" and view["title"] == "c"
    assert client.post("/api/preview", text=SCENE)["view"]["title"] == "m: montaje"
    assert client.post("/api/preview", text="sea a = 1")["view"] is None
    assert "error" in client.post("/api/preview", text="cuerpo c {")
    new = client.post("/api/edit", text=SCENE, action="param", start=0, name="ancho", value="12 mm")["text"]
    assert new == SCENE.replace("ancho: 10 mm", "ancho: 12 mm")
    added = client.post("/api/edit", text=new, action="add", type="tac")
    assert added["text"][added["start"]:].startswith("tac tac_1")
    assert client.post("/api/edit", text=SCENE, action="remove", start=0)["text"].startswith("microondas")
    assert "hint" in client.post("/api/edit", expect=422, text=SCENE, action="param", start=0, name="ancho", value="{")


def test_run_and_read_the_results(client):
    events = client.run(text=SCENE)
    kinds = [e["kind"] for e in events]
    assert kinds[0] == "empieza" and kinds[-1] == "fin" and events[-1]["data"]["state"] == "hecho"
    views = [e for e in events if e["kind"] == "vista"]
    assert [v["data"]["viewKind"] for v in views] == ["cuerpo", "imagen", "grafica"]
    for v in views:
        assert client.get(f"/api/view?id={v['seq']}")["title"] == v["data"]["title"]
        for f in v["data"]["formats"]:
            status, headers, body = client.raw("GET", f"/api/export?id={v['seq']}&format={f}&name={quote('mi vista')}")
            assert status == 200 and len(body) > 50 and f"mi%20vista{f}" in headers["Content-Disposition"]
    client.get(f"/api/export?id={views[0]['seq']}&format=.csv", expect=422)
    assert client.post("/api/check", text=SCENE)["planned"][0]["cached"]  # ya está calculada
    # Otra ejecución de la escena retira los resultados anteriores
    client.run(text="escribir 1")
    client.get(f"/api/view?id={views[0]['seq']}", expect=404)


def test_console_lines(client):
    client.run(text="sea a = 2 mm")
    events = client.run("/api/line", text="a * 2")
    assert [e["data"]["text"] for e in events if e["kind"] == "texto"] == ["4 mm"]
    events = client.run("/api/line", text="2 + 2", mode="python")
    assert [e["data"]["text"] for e in events if e["kind"] == "texto"] == ["4"]
    assert client.post("/api/stop") == {}


def test_views_know_their_formats():
    from wavesim.lang.views import MovieView, TableView
    assert ".gif" in formats(MovieView("p", None, None, (0, 1, 0, 1), None))
    assert formats(TableView("t", ["a"], [[1.0]])) == [".png", ".svg", ".pdf", ".csv"]


# --------------------------------------------------------------------------
# Archivos
# --------------------------------------------------------------------------
def test_files(client, server):
    saved = client.post("/api/file", name="prueba", text=SCENE)
    assert saved["name"] == "prueba.onda"
    assert client.get("/api/file?name=prueba.onda")["text"] == SCENE
    client.post("/api/file", expect=409, name="prueba.onda", text="otra")  # no pisa lo que no se ha abierto
    again = client.post("/api/file", name="prueba.onda", text="escribir 1", modified=saved["modified"])
    assert again["name"] == "prueba.onda"
    client.run(text=SCENE + 'guardar c en "sub/c.png"')
    listed = {f["name"]: f["scene"] for f in client.get("/api/files")["files"]}
    assert listed["prueba.onda"] is True and listed["sub/c.png"] is False
    assert client.raw("GET", "/api/download?name=sub/c.png")[2].startswith(b"\x89PNG")


@pytest.mark.parametrize("name", ["../fuera.onda", "/etc/passwd", "nota.txt", "../../etc/passwd", ""])
def test_files_stay_in_the_folder(client, name):
    assert client.raw("GET", f"/api/download?name={quote(name)}")[0] in (400, 404, 422)
    assert client.raw("GET", f"/api/file?name={quote(name)}")[0] in (400, 404, 422)


def test_scenes_cannot_be_saved_outside(client, server):
    client.post("/api/file", expect=422, name="../fuera", text="x")
    assert not (server.app.workdir.parent / "fuera.onda").exists()
