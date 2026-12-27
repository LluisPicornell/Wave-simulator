"""Proceso de cálculo: ejecuta escenas y órdenes de la consola fuera del servidor, para poder pararlas."""

from __future__ import annotations

import itertools
import multiprocessing
import os
import queue
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ..lang import SceneCancelled, SceneError, Session
from .shell import Shell, describe_names

PROGRESS_INTERVAL = 0.1  # s entre dos avisos de progreso


# --------------------------------------------------------------------------
# Lado del proceso
# --------------------------------------------------------------------------
class _Interruptible:
    """Convierte la señal de parar en ``KeyboardInterrupt``, pero nunca a mitad de un envío.

    Cortar un mensaje dejaría la tubería inservible: si la señal llega mientras se envía, se espera a que acabe. La
    petición se recuerda hasta que termina el trabajo (``check``), porque la excepción se pierde si salta dentro de
    una llamada de vuelta de ctypes o de un ``__del__``. Fuera de una ejecución no hay nada que parar y se ignora.
    """

    def __init__(self, conn):
        self.conn, self.busy, self.sending, self.requested = conn, False, False, False
        signal.signal(signal.SIGINT, self._signal)

    def _signal(self, *_) -> None:
        if self.busy:
            self.requested = True
            if not self.sending:
                raise KeyboardInterrupt

    def check(self) -> None:
        if self.busy and self.requested:
            raise KeyboardInterrupt

    def send(self, message) -> None:
        self.sending = True
        try:
            self.conn.send(message)
        finally:
            self.sending = False
        self.check()


def _serve(conn, workdir: str) -> None:
    """Bucle del proceso: recibe ``(id, clase, texto, opciones)`` y responde con ``(id, clase, datos)``."""
    if hasattr(os, "setsid"):
        os.setsid()  # Ctrl+C en la terminal es para el servidor, que cierra este proceso con orden
    import matplotlib

    matplotlib.use("Agg")
    out, current, last = _Interruptible(conn), None, 0.0

    def emit(kind: str, data: dict) -> None:
        nonlocal last
        if kind == "progreso":
            out.check()
            if time.perf_counter() - last < PROGRESS_INTERVAL:
                return
            last = time.perf_counter()
        out.send((current, kind, data))

    session = Session(workdir, emit)
    shell = Shell(session)
    emit("listo", {})
    while True:
        try:
            current, kind, text, options = conn.recv()
        except EOFError:
            return
        start, end = time.perf_counter(), {"state": "hecho"}
        session.save = options.get("save", True)
        try:
            try:
                out.busy, out.requested = True, False
                if kind == "escena":
                    session.run(text)
                else:
                    shell.execute(text, options.get("mode"))
            finally:
                out.busy = False
        except (SceneCancelled, KeyboardInterrupt):
            end = {"state": "parado"}
        except SceneError as e:
            end = {"state": "error", "error": e.as_dict()}
        except Exception as e:  # un fallo del simulador no puede cerrar el proceso: se cuenta y se sigue
            end = {"state": "error", "error": {"message": f"fallo interno: {type(e).__name__}: {e}", "hint": None,
                                               "span": None}}
        emit("fin", {**end, "seconds": time.perf_counter() - start, "names": describe_names(session),
                     "mode": shell.mode, "cached": session.cache.keys(), "speed": dict(session.speed)})


# --------------------------------------------------------------------------
# Lado del servidor
# --------------------------------------------------------------------------
@dataclass
class Job:
    """Trabajo encargado al proceso. ``events``: lo que ha producido, salvo el progreso."""

    id: int
    kind: str  # "escena" u "orden"
    text: str
    options: dict
    events: list[tuple[str, dict]] = field(default_factory=list)
    result: dict | None = None
    done: threading.Event = field(default_factory=threading.Event)


class Kernel:
    """Maneja el proceso de cálculo: una cola de trabajos, parar y volver a empezar si se cae.

    ``on_event(trabajo, clase, datos)`` se llama desde un hilo propio con todo lo que produce cada trabajo, incluidos
    ``empieza`` y ``fin``.
    """

    def __init__(self, workdir: str, on_event: Callable[[Job, str, dict], None]):
        self.workdir, self.on_event = str(workdir), on_event
        self._queue: queue.Queue[Job | None] = queue.Queue()
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._current: Job | None = None
        self._process, self._conn = None, None
        self._closed = False
        self._start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _start(self) -> None:
        context = multiprocessing.get_context("spawn")
        self._conn, child = context.Pipe()
        self._process = context.Process(target=_serve, args=(child, self.workdir), daemon=True)
        self._process.start()
        child.close()

    @property
    def busy(self) -> bool:
        return self._current is not None or not self._queue.empty()

    def submit(self, kind: str, text: str, **options) -> Job:
        """Encarga un trabajo; se hacen de uno en uno y en orden."""
        job = Job(next(self._ids), kind, text, options)
        self._queue.put(job)
        return job

    def stop(self) -> None:
        """Para lo que se esté ejecutando y olvida lo que esperaba en la cola."""
        while True:
            try:
                waiting = self._queue.get_nowait()
            except queue.Empty:
                break
            if waiting is not None:
                self._finish(waiting, {"state": "parado"})
        with self._lock:
            if self._current is None or not self._process.is_alive():
                return
            if os.name == "nt":  # no hay forma de interrumpir: se cierra, y el bucle abre otro
                self._process.terminate()
            else:
                os.kill(self._process.pid, signal.SIGINT)

    def close(self) -> None:
        self._closed = True
        self.stop()
        self._queue.put(None)
        self._process.terminate()
        self._process.join(5)
        self._thread.join(5)

    def _finish(self, job: Job, result: dict) -> None:
        job.result = result
        self.on_event(job, "fin", result)
        job.done.set()

    def _loop(self) -> None:
        while (job := self._queue.get()) is not None:
            with self._lock:
                self._current = job
            self.on_event(job, "empieza", {"kind": job.kind, "text": job.text})
            try:
                self._conn.send((job.id, job.kind, job.text, job.options))
                result = self._follow(job)
            except (EOFError, OSError):
                result = None
            with self._lock:
                self._current = None
            if result is None:
                if self._closed:
                    return
                self._process.join(5)
                code = self._process.exitcode
                self._start()
                result = {"state": "parado"} if os.name == "nt" else {"state": "error", "error": {
                    "message": f"el proceso de cálculo se ha cerrado (código {code})", "span": None,
                    "hint": "Suele ser falta de memoria: prueba con una resolución menos fina o un cuerpo más pequeño. "
                            "Lo que había definido la consola se ha perdido."}}
                result |= {"names": [], "cached": [], "speed": {}, "mode": "onda"}
            self._finish(job, result)

    def _follow(self, job: Job) -> dict:
        """Reparte lo que va llegando del trabajo hasta que acaba."""
        while True:
            _, kind, data = self._conn.recv()
            if kind == "fin":
                return data
            if kind == "listo":
                continue
            if kind != "progreso":
                job.events.append((kind, data))
            self.on_event(job, kind, data)
