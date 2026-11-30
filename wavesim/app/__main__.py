"""``python -m wavesim.app``: abre la aplicación de simulación del cuerpo entero en el navegador.

Opciones: ``--port`` (0 = libre), ``--no-browser``, ``--body auto|atlas|parametric``,
``--workers`` (procesos de simulación en paralelo).
"""

from __future__ import annotations

import argparse
import webbrowser

from .server import make_server


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wavesim.app", description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=0, help="puerto local (0 = uno libre)")
    ap.add_argument("--no-browser", action="store_true", help="no abrir el navegador")
    ap.add_argument("--body", default="auto", choices=("auto", "atlas", "parametric"))
    ap.add_argument("--workers", type=int, default=1, help="simulaciones simultáneas (procesos)")
    args = ap.parse_args(argv)
    srv = make_server(args.port, args.body, max(args.workers, 1))
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    if srv.state.warning:
        print("Aviso:", srv.state.warning)
    print(f"wavesim: aplicación en {url} (Ctrl+C para salir)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        srv.state.jobs.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
