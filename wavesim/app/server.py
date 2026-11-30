"""Servidor local de la aplicación (sólo biblioteca estándar).

``ThreadingHTTPServer`` en 127.0.0.1 (nunca en todas las interfaces) que sirve
el frontend de ``static/`` y una API JSON. Las simulaciones van a un
``ProcessPoolExecutor`` (procesos ``spawn``: el servidor tiene hilos y un
``fork`` con hilos no es seguro), con progreso y cancelación a través de un
diccionario compartido de ``multiprocessing.Manager`` y una caché de
resultados por petición idéntica.

API:

- ``GET /api/body``: mallas del cuerpo (vértices ``float32`` y caras ``int32``
  little-endian en base64), límites y aviso si es el cuerpo paramétrico.
- ``GET /api/regions``, ``GET /api/bones``, ``GET /api/modalities``.
- ``POST /api/estimate``: plan del estudio (caja, dx, memoria, tiempo, avisos y
  geometría de previsualización) sin simular.
- ``POST /api/simulate``: lanza el trabajo; devuelve ``job_id`` (o el de una
  petición idéntica ya hecha).
- ``GET /api/job/<id>``: estado y progreso; ``POST /api/job/<id>/cancel``.
- ``GET /api/result/<id>``: metadatos, imágenes y capas 3D;
  ``GET /api/result/<id>/<n>.png``: cada imagen.

Seguridad básica: sólo escucha en 127.0.0.1, rechaza cabeceras ``Host`` que no
sean locales (contra *DNS rebinding*), limita el tamaño de las peticiones y
sólo sirve ficheros que estén dentro de ``static/``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import multiprocessing as mp
import threading
import time
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from ..materials.tissues import TISSUES
from .modalities import modality_catalog

STATIC_DIR = (Path(__file__).resolve().parent / "static").resolve()
HOST = "127.0.0.1"
MAX_BODY = 1 << 20
_MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css",
         ".png": "image/png", ".json": "application/json", ".txt": "text/plain; charset=utf-8",
         ".svg": "image/svg+xml", ".ico": "image/x-icon"}

# --------------------------------------------------------------------------
# Proceso de trabajo
# --------------------------------------------------------------------------
_WORKER_BODY = {}


def _worker_body(kind: str):
    if kind not in _WORKER_BODY:
        from ..body import load_body

        _WORKER_BODY[kind] = load_body(kind)[0]
    return _WORKER_BODY[kind]


def _run_job(job_id: str, body_kind: str, request: dict, shared) -> dict:
    """Se ejecuta en un proceso del pool: devuelve el resultado serializable (PNG en bytes)."""
    from .simulate import Pose, build_fractures, run_study

    def progress(f, stage):
        shared[job_id] = {"progress": float(f), "stage": stage, "cancel": shared.get(job_id, {}).get("cancel")}

    def cancelled():
        st = shared.get(job_id) or {}
        return bool(st.get("cancel"))

    shared[job_id] = {"progress": 0.0, "stage": "Arrancando", "cancel": cancelled()}
    body = _worker_body(body_kind)
    pose = Pose.from_json(request["pose"])
    fr = build_fractures(request.get("fractures"))
    res = run_study(body, pose, request["modality"], request.get("params"), fr, progress, cancelled)
    return {"images": res.images, "overlays": res.overlays, "meta": _jsonable(res.meta), "summary": res.summary}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and o != o:
        return None
    return o


# --------------------------------------------------------------------------
# Gestor de trabajos
# --------------------------------------------------------------------------
class JobManager:
    """Cola de simulaciones en procesos, con progreso, cancelación y caché por petición."""

    def __init__(self, body_kind: str = "parametric", workers: int = 1):
        self.body_kind = body_kind
        ctx = mp.get_context("spawn")
        self._manager = ctx.Manager()
        self.shared = self._manager.dict()
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
        self.jobs: dict[str, dict] = {}
        self.cache: dict[str, str] = {}
        self.calibration: dict[str, float] = {}
        self.lock = threading.Lock()

    @staticmethod
    def key(request: dict) -> str:
        canon = json.dumps({k: request.get(k) for k in ("modality", "params", "pose", "fractures")},
                           sort_keys=True, default=str)
        return hashlib.sha256(canon.encode()).hexdigest()

    def submit(self, request: dict, estimate_s: float) -> tuple[str, bool]:
        k = self.key(request)
        with self.lock:
            old = self.cache.get(k)
            if old and self.jobs[old]["status"] in ("queued", "running", "done"):
                return old, True
            job_id = uuid.uuid4().hex[:12]
            fut = self.pool.submit(_run_job, job_id, self.body_kind, request, self.shared)
            self.jobs[job_id] = {"future": fut, "status": "queued", "created": time.time(), "started": None,
                                 "result": None, "error": None, "key": k, "modality": request["modality"],
                                 "estimate": estimate_s}
            self.cache[k] = job_id
            fut.add_done_callback(lambda f, j=job_id: self._done(j, f))
        return job_id, False

    def _done(self, job_id: str, fut) -> None:
        from .simulate import Cancelled

        job = self.jobs[job_id]
        if fut.cancelled():
            job["status"] = "cancelled"
            return
        exc = fut.exception()
        if exc is None:
            job["result"] = fut.result()
            job["status"] = "done"
            real = job["result"]["meta"].get("segundos")
            est = job["result"]["meta"].get("estimado_s")
            if real and est:
                # Calibración de la estimación de tiempo de esa modalidad: media móvil del cociente
                # real / estimado sin calibrar (``run_study`` estima sin calibración)
                old = self.calibration.get(job["modality"], 1.0)
                self.calibration[job["modality"]] = float(np.clip(0.5 * old + 0.5 * real / max(est, 0.1), 0.1, 20.0))
        elif isinstance(exc, Cancelled):
            job["status"] = "cancelled"
        else:
            job["status"] = "error"
            job["error"] = f"{type(exc).__name__}: {exc}"
        if job["status"] != "done":
            self.cache.pop(job["key"], None)

    def status(self, job_id: str) -> dict | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        st = dict(self.shared.get(job_id) or {})
        status = job["status"]
        if status == "queued" and st:
            status = "running"
        return {"id": job_id, "status": status, "progress": 1.0 if status == "done" else st.get("progress", 0.0),
                "stage": st.get("stage", "En cola"), "elapsed": round(time.time() - job["created"], 1),
                "estimate": job["estimate"], "error": job["error"]}

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        if job["future"].cancel():
            return True
        st = dict(self.shared.get(job_id) or {})
        st["cancel"] = True
        self.shared[job_id] = st
        return True

    def shutdown(self) -> None:
        for j in list(self.jobs):
            self.cancel(j)
        self.pool.shutdown(wait=False, cancel_futures=True)
        self._manager.shutdown()


# --------------------------------------------------------------------------
# Servidor HTTP
# --------------------------------------------------------------------------
def _b64(a: np.ndarray, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.dtype(dtype).newbyteorder("<")).tobytes()).decode()


def _label(name: str) -> str:
    s = name.replace("_", " ").replace("muneca", "muñeca").replace("rinon", "riñón").replace("perone", "peroné")
    s = s.replace("femur", "fémur").replace("humero", "húmero").replace("cubito", "cúbito")
    s = s.replace("torax", "tórax").replace("pulmon", "pulmón").replace("encefalo", "encéfalo")
    s = s.replace("craneo", "cráneo").replace("higado", "hígado").replace("corazon", "corazón")
    return s[:1].upper() + s[1:]


class AppState:
    """Cuerpo (para mallas y planificación en el proceso del servidor) y gestor de trabajos."""

    def __init__(self, body_kind: str = "auto", workers: int = 1):
        from ..body import load_body

        self.body, self.warning = load_body(body_kind)
        self.body_kind = "parametric" if self.warning or type(self.body).__name__ == "ParametricBody" else body_kind
        self.jobs = JobManager(self.body_kind, workers)
        self._body_json = None

    def body_json(self) -> bytes:
        if self._body_json is None:
            meshes = []
            for m in self.body.meshes("display"):
                info = TISSUES.get(m.tissue)
                meshes.append({"name": m.name, "label": _label(m.name), "tissue": m.tissue, "group": m.group,
                               "color": info.color if info else "#cccccc",
                               "vertices": _b64(m.vertices, np.float32), "faces": _b64(m.faces, np.int32)})
            lo, hi = self.body.bounds
            self._body_json = json.dumps({"kind": type(self.body).__name__, "warning": self.warning,
                                          "bounds": [np.asarray(lo).tolist(), np.asarray(hi).tolist()],
                                          "meshes": meshes}).encode()
        return self._body_json

    def regions(self) -> list[dict]:
        regs = dict(self.body.regions())
        # La interfaz arranca con «cuerpo_entero» seleccionado; no todos los modelos lo declaran (el atlas no)
        regs.pop("cuerpo", None)
        regs.setdefault("cuerpo_entero", self.body.bounds)
        return [{"id": k, "label": _label(k), "min": np.asarray(lo).tolist(), "max": np.asarray(hi).tolist()}
                for k, (lo, hi) in regs.items()]

    def bones(self) -> list[dict]:
        return [{"name": b.name, "label": _label(b.name), "start": np.asarray(b.axis_start).tolist(),
                 "end": np.asarray(b.axis_end).tolist(), "length": b.length, "mesh": b.mesh_name}
                for b in self.body.bones()]

    def plan(self, req: dict):
        from .simulate import Pose, plan_study

        return plan_study(self.body, Pose.from_json(req["pose"]), req["modality"], req.get("params"),
                          self.jobs.calibration)


class Handler(BaseHTTPRequestHandler):
    server_version = "wavesim-app"
    state: AppState = None  # se asigna al crear el servidor

    def log_message(self, fmt, *args):  # silencioso: la consola es para el usuario
        pass

    # ---- utilidades
    def _send(self, code: int, data: bytes, ctype: str, cache: bool = False) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(_jsonable(obj)).encode(), "application/json")

    def _error(self, code: int, msg: str) -> None:
        self._json({"error": msg}, code)

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return host in ("127.0.0.1", "localhost", "::1")

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("Petición demasiado grande")
        data = json.loads(self.rfile.read(n) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("Se esperaba un objeto JSON")
        return data

    # ---- GET
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "Host no permitido")
        path = urlparse(self.path).path
        st = self.state
        try:
            if path == "/api/body":
                return self._send(200, st.body_json(), "application/json")
            if path == "/api/regions":
                return self._json(st.regions())
            if path == "/api/bones":
                return self._json(st.bones())
            if path == "/api/modalities":
                return self._json(modality_catalog())
            if path.startswith("/api/job/"):
                s = st.jobs.status(path.rsplit("/", 1)[1])
                return self._json(s) if s else self._error(404, "Trabajo desconocido")
            if path.startswith("/api/result/"):
                return self._result(path[len("/api/result/"):])
            if path.startswith("/api/"):
                return self._error(404, "Ruta desconocida")
            return self._static(path)
        except Exception as exc:  # noqa: BLE001 - la API devuelve el error al navegador
            return self._error(500, f"{type(exc).__name__}: {exc}")

    def _result(self, rest: str):
        parts = rest.split("/")
        job = self.state.jobs.jobs.get(parts[0])
        if job is None:
            return self._error(404, "Trabajo desconocido")
        if job["status"] != "done":
            return self._error(409, f"El trabajo está en estado '{job['status']}'")
        res = job["result"]
        if len(parts) == 1:
            imgs = [{k: v for k, v in im.items() if k != "png"} | {"url": f"/api/result/{parts[0]}/{i}.png"}
                    for i, im in enumerate(res["images"])]
            return self._json({"id": parts[0], "images": imgs, "overlays": res["overlays"], "meta": res["meta"],
                               "summary": res["summary"]})
        name = parts[1]
        if len(parts) == 2 and name.endswith(".png") and name[:-4].isdigit():
            i = int(name[:-4])
            if 0 <= i < len(res["images"]):
                return self._send(200, res["images"][i]["png"], "image/png", cache=True)
        return self._error(404, "Imagen desconocida")

    def _static(self, path: str):
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        if rel.startswith("static/"):
            rel = rel[len("static/"):]
        target = (STATIC_DIR / rel).resolve()
        # Nada fuera de static/ (rutas con .., enlaces simbólicos que salen, rutas absolutas)
        if not target.is_relative_to(STATIC_DIR) or not target.is_file():
            return self._error(404, "No encontrado")
        self._send(200, target.read_bytes(), _MIME.get(target.suffix, "application/octet-stream"),
                   cache="vendor" in target.parts)

    # ---- POST
    def do_POST(self):
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "Host no permitido")
        path = urlparse(self.path).path
        st = self.state
        try:
            if path.startswith("/api/job/") and path.endswith("/cancel"):
                ok = st.jobs.cancel(path.split("/")[3])
                return self._json({"cancelled": ok}, 200 if ok else 404)
            req = self._read_json()
            if path == "/api/estimate":
                return self._json(st.plan(req).to_json())
            if path == "/api/simulate":
                plan = st.plan(req)
                if not plan.fits and not req.get("force"):
                    return self._json({"error": "No cabe en memoria", "plan": plan.to_json()}, 413)
                job_id, cached = st.jobs.submit(req, plan.seconds)
                return self._json({"job_id": job_id, "cached": cached, "plan": plan.to_json()})
            return self._error(404, "Ruta desconocida")
        except (ValueError, KeyError, TypeError) as exc:
            return self._error(400, f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._error(500, f"{type(exc).__name__}: {exc}")


def make_server(port: int = 0, body_kind: str = "auto", workers: int = 1) -> ThreadingHTTPServer:
    """Servidor en 127.0.0.1:``port`` (0 = un puerto libre). ``server.state`` es el estado de la app."""
    state = AppState(body_kind, workers)
    handler = type("BoundHandler", (Handler,), {"state": state})
    srv = ThreadingHTTPServer((HOST, port), handler)
    srv.daemon_threads = True
    srv.state = state
    return srv


__all__ = ["make_server", "AppState", "JobManager", "Handler", "HOST", "STATIC_DIR"]
