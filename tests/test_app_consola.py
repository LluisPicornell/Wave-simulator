"""Consola (``wavesim.app.shell``), proceso de cálculo (``kernel``) y línea de órdenes (``wavesim.cli``)."""

import subprocess
import sys
import time

import matplotlib.pyplot as plt
import pytest

from wavesim import cli
from wavesim.app.kernel import Kernel
from wavesim.app.shell import Shell, incomplete
from wavesim.lang import SceneError, Session

SCENE = """cuerpo c { ancho: 10 mm, profundidad: 10 mm, anatomia: vacio, relleno: musculo }
microondas m { cuerpo: c, frecuencia: 3 GHz }
mostrar c
escribir "listo"
"""
# Unos segundos de cálculo aunque el ordenador sea rápido
SLOW = """cuerpo c { ancho: 60 mm, profundidad: 60 mm, anatomia: vacio, relleno: musculo }
onda lenta { cuerpo: c, duracion: 400 us, emisor { posicion: [0, 5] mm, frecuencia: 2 MHz } }
"""


@pytest.fixture
def shell():
    plt.close("all")  # la consola enseña todas las figuras abiertas, también las que dejen otros tests
    events = []
    out = Shell(Session(emit=lambda kind, data: events.append((kind, data))))
    out.events = events
    return out


def said(shell) -> str:
    return "\n".join(d["text"] for k, d in shell.events if k == "texto")


@pytest.mark.parametrize("text, mode, expected", [
    ("cuerpo a {", "onda", True), ("cuerpo a { }", "onda", False), ("sea x = [1,", "onda", True), ('"', "onda", False),
    ("for k in x:", "python", True), ("for k in x:\n    print(k)", "python", True),
    ("for k in x:\n    print(k)\n", "python", False), ("1 +", "python", False), ("x = (1,", "python", True),
])
def test_incomplete(text, mode, expected):
    assert incomplete(text, mode) is expected


def test_shell_commands(shell):
    shell.execute("sea f = 5 MHz")
    shell.execute("cuerpo pierna { }")
    shell.execute("nombres")
    assert "f: frecuencia = 5 MHz" in said(shell) and "pierna: cuerpo" in said(shell)
    shell.execute("ayuda ecografia")
    shell.execute("ayuda foco")
    assert "emisor: punto" in said(shell)
    shell.execute("ayuda")
    assert "reiniciar: olvida lo definido" in said(shell)
    shell.execute("reiniciar")
    assert shell.session.names == {}


def test_python_mode_shares_the_scene(shell):
    shell.execute("cuerpo pierna { ancho: 24 mm }")
    shell.execute("python")
    assert shell.mode == "python"
    shell.execute("x = pierna.args['ancho']\nprint('ancho', x)\nx * 2")
    assert said(shell).splitlines()[-2:] == ["ancho 24.0", "48.0"]
    shell.execute("x + 1")  # lo definido se conserva
    assert said(shell).endswith("25.0")
    shell.execute("import matplotlib.pyplot as plt\nplt.plot([1, 2])\nplt.title('Prueba');")
    (view,) = [d["view"] for k, d in shell.events if k == "vista"]
    assert view.title == "Prueba" and view.payload()["png"]
    shell.execute("pierna")
    assert [d["view"].kind for k, d in shell.events if k == "vista"] == ["figura", "cuerpo"]
    shell.execute("onda")
    shell.execute("sea f = 1 MHz")


@pytest.mark.parametrize("code, message", [("1 / 0", "ZeroDivisionError: division by zero"), ("a b", "SyntaxError"),
                                           ("def f():\n    raise KeyError(3)\nf()", "in f")])
def test_python_errors_show_only_the_user_code(shell, code, message):
    with pytest.raises(SceneError) as error:
        shell.execute(code, "python")
    assert message in error.value.message and "shell.py" not in error.value.message


# --------------------------------------------------------------------------
# Proceso de cálculo
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    out = Kernel(tmp_path_factory.mktemp("trabajo"), lambda *_: None)
    yield out
    out.close()


def finish(job, seconds=60):
    assert job.done.wait(seconds), "el trabajo no termina"
    return job.result


def test_kernel_runs_and_remembers(kernel):
    job = kernel.submit("escena", SCENE)
    result = finish(job)
    assert result["state"] == "hecho" and len(result["cached"]) == 1
    assert [k for k, _ in job.events if k != "simulacion"] == ["vista", "texto"]
    assert {n["name"]: n["type"] for n in result["names"]} == {"c": "cuerpo", "m": "microondas"}
    again = kernel.submit("escena", SCENE)
    finish(again)
    assert [d["state"] for k, d in again.events if k == "simulacion"] == ["repetida"]
    line = kernel.submit("orden", "escribir maximo(m.campo)")  # la consola ve lo que ha definido la escena
    assert finish(line)["state"] == "hecho" and line.events[0][0] == "texto"


def test_kernel_reports_errors(kernel):
    result = finish(kernel.submit("escena", "cuerpo c { ancho: 3 }"))
    assert result["state"] == "error" and result["error"]["span"]["line"] == 1
    assert finish(kernel.submit("orden", "1 / 0", mode="python"))["state"] == "error"


def test_kernel_does_not_write_when_told_so(kernel):
    text = SCENE + 'guardar c en "no.png"'
    job = kernel.submit("escena", text, save=False)
    finish(job)
    assert any("no se ha guardado" in d["text"] for k, d in job.events if k == "aviso")
    from pathlib import Path
    assert not (Path(kernel.workdir) / "no.png").exists()
    finish(kernel.submit("escena", text))
    assert (Path(kernel.workdir) / "no.png").exists()


def test_kernel_can_be_stopped_and_goes_on(kernel):
    finish(kernel.submit("orden", "sea antes = 3"))
    slow, waiting = kernel.submit("escena", SLOW), kernel.submit("orden", "escribir 1")
    deadline = time.monotonic() + 30
    while not any(k == "simulacion" for k, _ in slow.events) and time.monotonic() < deadline:
        time.sleep(0.05)
    start = time.monotonic()
    kernel.stop()
    assert finish(slow)["state"] == "parado" and finish(waiting)["state"] == "parado"
    assert time.monotonic() - start < 10
    assert finish(kernel.submit("orden", "escribir 1"))["state"] == "hecho"


def test_kernel_starts_again_after_a_crash(tmp_path):
    kernel = Kernel(tmp_path, lambda *_: None)
    try:
        result = finish(kernel.submit("orden", "import os; os._exit(3)", mode="python"))
        assert result["state"] == "error" and "se ha cerrado" in result["error"]["message"]
        assert finish(kernel.submit("orden", "escribir 1"))["state"] == "hecho"
    finally:
        kernel.close()


# --------------------------------------------------------------------------
# Línea de órdenes
# --------------------------------------------------------------------------
def test_cli_runs_a_scene(tmp_path, capsys):
    scene, out = tmp_path / "e.onda", tmp_path / "salida"
    scene.write_text(SCENE + 'tabla { columnas: ["a"], fila: [1] }\nguardar c en "c.csv.png"\n', encoding="utf-8")
    assert cli.main(["comprobar", str(scene)]) == 0
    assert "La escena es válida" in capsys.readouterr().out
    assert cli.main(["ejecutar", str(scene), "-o", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "listo" in printed and "─" in printed and [p.name for p in out.iterdir()] == ["01_c.png"]
    assert (tmp_path / "c.csv.png").exists()


def test_cli_explains_errors(tmp_path, capsys):
    scene = tmp_path / "mal.onda"
    scene.write_text("cuerpo c { anchoo: 3 mm }\nmostrar d", encoding="utf-8")
    assert cli.main(["ejecutar", str(scene)]) == 1
    error = capsys.readouterr().err
    assert "Error en la línea 1" in error and "¿Querías decir «ancho»?" in error and "Error en la línea 2" in error
    with pytest.raises(SystemExit, match="No se puede leer"):
        cli.main(["comprobar", str(tmp_path / "no_existe.onda")])


def test_cli_help_and_examples(capsys):
    assert cli.main(["ayuda", "fractura"]) == 0 and "semanas" in capsys.readouterr().out
    assert cli.main(["ejemplos"]) == 0 and "01_primera_ecografia" in capsys.readouterr().out
    assert cli.main(["ejemplos", "01"]) == 0 and "ecografia" in capsys.readouterr().out
    assert cli.main(["ejemplos", "zzz"]) == 1


def test_cli_console(monkeypatch, capsys, tmp_path):
    lines = iter(["cuerpo a {", "ancho: 20 mm", "}", "python", "for k in range(2):", "    print(k + 40)", "", "onda",
                  "mal", "a"])

    def answer(prompt):
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None
    monkeypatch.setattr("builtins.input", answer)
    assert cli.main(["consola", str(tmp_path)]) == 0
    out = capsys.readouterr()
    assert "40\n41" in out.out and "no conozco «mal»" in out.err and (tmp_path / "resultados" / "01_a.png").exists()


def test_output_cut_by_the_reader_is_not_an_error():
    p = subprocess.Popen([sys.executable, "-m", "wavesim", "ayuda", "ecografia"], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE)
    p.stdout.close()  # como «wavesim ayuda ecografia | head -0»
    assert p.stderr.read() == b"" and p.wait(timeout=60) == 1
