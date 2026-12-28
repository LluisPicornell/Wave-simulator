"""El paso de ``ElasticSolver`` (2D) en la tarjeta gráfica (``backend="gpu"``, ver ``core.gpu``).

Son los dos barridos de ``_numba_kernels``, aquí celda a celda y con las mismas operaciones en el mismo orden: en
float32 el resultado es el de la CPU salvo redondeo. Los campos, las memorias viscoelásticas y las de la CPML viven
en el dispositivo durante toda la simulación; también las fuentes, los receptores y la medida del pico y del calor se
aplican allí, porque traer los campos en cada paso costaría más que calcularlos.

La CPML se guarda con un mapa completo por derivada (coeficientes ``a`` y ``b``, memoria ``psi`` y una marca de dónde
actúa), no sólo en las franjas como en la CPU: son ``13 B`` por celda y derivada (``104 B`` por celda en total) a cambio
de un kernel sin índices de franja ni casos de esquina, que además es el mismo con o sin M-PML.
"""

from __future__ import annotations

import numpy as np
import pyopencl as cl

from ..core.gpu import gpu
from .elastic_fdtd import C1, C2

FLUSH = np.float32(1e-32)  # el de _numba_kernels, que no se puede importar sin Numba

FIELDS = ("vx", "vz", "sxx", "szz", "sxz")
#: Derivadas de cada barrido, en el orden en que se pasan al kernel
VELOCITY_DERIVS = ("sxx_x", "sxz_z", "sxz_x", "szz_z")
STRESS_DERIVS = ("exx", "ezz", "exz_a", "exz_b")

SOURCE = """
typedef __global float *grid;
typedef __global const float *table;
#define AT(j, i) ((ulong)(j) * NX + (i))

float keep(float v) { return fabs(v) > FLUSH ? v : 0.0f; }

// Derivada de 4.o orden con su CPML a lo largo de un eje: p, posición en el eje de n celdas; s, paso entre vecinos.
// Sólo existe donde la calcula la CPU ([1, n-3] hacia delante, [2, n-2] hacia atrás); fuera vale cero.
float slope(table f, ulong c, int p, int n, ulong s, int forward, table A, table B, grid psi,
            __global const uchar *act) {
    float d;
    if (forward) {
        if (p < 1 || p > n - 3) return 0.0f;
        d = (f[c + s] - f[c]) * C1 + (f[c + 2 * s] - f[c - s]) * C2;
    } else {
        if (p < 2 || p > n - 2) return 0.0f;
        d = (f[c] - f[c - s]) * C1 + (f[c + s] - f[c - 2 * s]) * C2;
    }
    if (act[c]) {
        const float v = B[c] * psi[c] + A[c] * d;
        psi[c] = v;
        d += v;
    }
    return d;
}
#define DX(f, fwd, N) slope(f, c, i, NX, 1, fwd, A_##N, B_##N, P_##N, M_##N)
#define DZ(f, fwd, N) slope(f, c, j, NZ, NX, fwd, A_##N, B_##N, P_##N, M_##N)

#define CPML(N) table A_##N, table B_##N, grid P_##N, __global const uchar *M_##N

__kernel void velocity(grid vx, grid vz, table sxx, table sxz, table szz, table dtbx, table dtbz,
                       CPML(sxx_x), CPML(sxz_z), CPML(sxz_x), CPML(szz_z)) {
    const int i = get_global_id(0), j = get_global_id(1);
    const ulong c = AT(j, i);
    const float a = DX(sxx, 1, sxx_x), b = DZ(sxz, 0, sxz_z);
    vx[c] = keep(vx[c] + (a + b) * dtbx[c]);
    const float e = DX(sxz, 0, sxz_x), f = DZ(szz, 1, szz_z);
    vz[c] = keep(vz[c] + (e + f) * dtbz[c]);
}

// Memoria viscoelástica de Crank-Nicolson, como relax_row
void relax(grid s, grid r, ulong c, ulong rc, float forcing, int m) {
    const float old = r[rc];
    s[c] = (s[c] + MEM[4 * m + 2] * old) - MEM[4 * m + 3] * forcing;
    r[rc] = MEM[4 * m] * old - MEM[4 * m + 1] * forcing;
}

__kernel void stress(table vx, table vz, grid sxx, grid szz, grid sxz, grid rxx, grid rzz, grid rxz,
                     table n0, table n1, table n2, table mu_xz, table t0, table t1, table t2, table mu_t_xz,
                     CPML(exx), CPML(ezz), CPML(exz_a), CPML(exz_b)) {
    const int i = get_global_id(0), j = get_global_id(1);
    const ulong c = AT(j, i);
    const float e1 = DX(vx, 0, exx), e2 = DZ(vz, 0, ezz);
#if ANISOTROPIC
    // n0, n1, n2 = C11, C33, C13; t0, t1, t2 los de cada mecanismo
    sxx[c] = (sxx[c] + n0[c] * e1) + n2[c] * e2;
    szz[c] = (szz[c] + n2[c] * e1) + n1[c] * e2;
    for (int m = 0; m < MECHANISMS; m++) {
        const ulong r = m * CELLS + c;
        relax(sxx, rxx, c, r, t0[r] * e1 + t2[r] * e2, m);
        relax(szz, rzz, c, r, t2[r] * e1 + t1[r] * e2, m);
    }
#else
    // n0 = lambda + 2 mu, n1 = 2 mu (nulo en un fluido: quitarlo no cambia el resultado, como en la CPU)
    const float a1 = n0[c] * (e1 + e2);
    sxx[c] = (sxx[c] + a1) - n1[c] * e2;
    szz[c] = (szz[c] + a1) - n1[c] * e1;
    for (int m = 0; m < MECHANISMS; m++) {
        const ulong r = m * CELLS + c;
        const float vol = t0[r] * (e1 + e2);
        relax(sxx, rxx, c, r, vol - t1[r] * e2, m);
        relax(szz, rzz, c, r, vol - t1[r] * e1, m);
    }
#endif
    // en un nodo sin cizalla la tensión no sale nunca de cero
    if (mu_xz[c] > 0.0f) {
        const float exz = DZ(vx, 1, exz_a) + DX(vz, 1, exz_b);
        sxz[c] += mu_xz[c] * exz;
        for (int m = 0; m < MECHANISMS; m++) relax(sxz, rxz, c, m * CELLS + c, mu_t_xz[m * CELLS + c] * exz, m);
    }
}

// Corrección de interfaz (_slip_terms): cada destino aparece una sola vez
float gathered(table f, __global const long *S, table W, int width) {
    const ulong n = get_global_id(0);
    float sum = 0.0f;
    for (int m = 0; m < width; m++) sum += W[n * width + m] * f[S[n * width + m]];
    return sum;
}
__kernel void slip_velocity(grid v, table coef, table f, __global const long *t, __global const long *S, table W,
                            int width) {
    const long c = t[get_global_id(0)];
    v[c] += coef[c] * gathered(f, S, W, width);
}
__kernel void slip_stress(grid s, table mu, table mu_t, grid r, table f, __global const long *t,
                          __global const long *S, table W, int width) {
    const long c = t[get_global_id(0)];
    const float e = gathered(f, S, W, width);
    float value = s[c] + mu[c] * e;
    for (int m = 0; m < MECHANISMS; m++) {
        const float forcing = mu_t[m * CELLS + c] * e;
        value = value - forcing * MEM[4 * m + 3];
        r[m * CELLS + c] = r[m * CELLS + c] - forcing * MEM[4 * m + 1];
    }
    s[c] = value;
}

// No linealidad: (beta/K) p² antes del paso, y lo que ha variado en él se suma a la presión
__kernel void pressure_square(grid sxx, grid szz, table coef, grid old) {
    const ulong q = get_global_id(0);
    const float s = sxx[q] + szz[q];
    old[q] = (s * s) * coef[q];
}
__kernel void add_nonlinear(grid sxx, grid szz, table coef, grid old) {
    const ulong q = get_global_id(0);
    const float s = sxx[q] + szz[q], more = (s * s) * coef[q] - old[q];
    sxx[q] -= more;
    szz[q] -= more;
}

__kernel void inject(grid f, __global const long *cells, __global const int *channel, table scale, table signals,
                     int steps, int step) {
    const int n = get_global_id(0);
    f[cells[n]] += signals[(ulong)channel[n] * steps + step] * scale[n];
}
// Media por canal: las celdas de cada uno van seguidas, de first[ch] a first[ch + 1]
__kernel void record(table a, table b, int pressure, __global const long *cells, __global const int *first,
                     grid traces, int steps, int step) {
    const int ch = get_global_id(0);
    float sum = 0.0f;
    for (int n = first[ch]; n < first[ch + 1]; n++) {
        const long q = cells[n];
        sum += pressure ? -0.5f * (a[q] + b[q]) : a[q];
    }
    traces[(ulong)ch * steps + step] = sum / max(first[ch + 1] - first[ch], 1);
}
__kernel void loudest(table a, table b, grid peak) {
    const ulong q = get_global_id(0);
    peak[q] = fmax(peak[q], fabs(-0.5f * (a[q] + b[q])));
}
// Energía que disipan las memorias (elastic_fdtd._HeatMeter): normales en `normal`, de cizalla en `tangential`
__kernel void dissipate(table rxx, table rzz, table rxz, table xx, table zz, table cross, table shear, grid normal,
                        grid tangential) {
    const ulong c = get_global_id(0);
    float n = normal[c], t = tangential[c];
    for (int m = 0; m < MECHANISMS; m++) {
        const ulong r = m * CELLS + c;
        const float a = rxx[r], b = rzz[r], s = rxz[r];
        n += ((xx[r] * a) * a + (zz[r] * b) * b) + (cross[r] * a) * b;
        t += (shear[r] * s) * s;
    }
    normal[c] = n;
    tangential[c] = t;
}
"""


def _full_maps(cp, shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coeficientes ``a`` y ``b`` de una ``CPMLDerivative`` en un mapa completo de la malla, y dónde actúa.

    Las mismas franjas que recorre ``_numba_kernels._row_dx`` y ``_row_dz``: las propias a cada lado del eje de la
    derivada y, con M-PML, las de la otra dirección entre ellas.
    """
    a, b = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    x = cp.axis == 1
    own_l = (slice(None), slice(0, cp.nl)) if x else (slice(0, cp.nl), slice(None))
    own_r = (slice(None), slice(cp.nr_start, None)) if x else (slice(cp.nr_start, None), slice(None))
    a[own_l], b[own_l] = (np.broadcast_to(v, cp.psi_l.shape) for v in (cp.a_l, cp.b_l))
    a[own_r], b[own_r] = (np.broadcast_to(v, cp.psi_r.shape) for v in (cp.a_r, cp.b_r))
    if cp.multiaxial:
        inside = slice(cp.nl, max(cp.nr_start, cp.nl))
        for side, (ca, cb) in ((slice(0, cp.ml), (cp.a_cl, cp.b_cl)), (slice(cp.mr_start, None), (cp.a_cr, cp.b_cr))):
            where = (side, inside) if x else (inside, side)
            a[where], b[where] = ca, cb
    return a, b, (a != 0.0)


class OpenCLStepper:
    """Los campos de un ``ElasticSolver`` en la tarjeta y los núcleos que los avanzan."""

    def __init__(self, solver):
        self.solver, self.gpu = solver, gpu()
        self.shape = nz, nx = solver.grid.shape
        self.cells = nz * nx
        g, up = self.gpu, self.gpu.upload
        s = solver
        # las memorias, como pack_memory: (A, B, (1 + A) / 2, B / 2) de cada mecanismo
        memory = np.stack([s.mem_a, s.mem_b, 0.5 * (1.0 + s.mem_a), 0.5 * s.mem_b], axis=1).astype(np.float32) \
            if s.n_mech else np.zeros((1, 4))
        literal = ", ".join(f"{float(v).hex()}f" for v in memory.ravel())
        self.program = g.build(
            f"__constant float MEM[] = {{{literal}}};\n{SOURCE}", NX=nx, NZ=nz, CELLS=f"{self.cells}ul",
            C1=f"{float(np.float32(C1 * s.inv_dx)).hex()}f", C2=f"{float(np.float32(C2 * s.inv_dx)).hex()}f",
            FLUSH=f"{float(FLUSH).hex()}f", ANISOTROPIC=int(s.anisotropic), MECHANISMS=s.n_mech)
        self.kernels = {k.function_name: k for k in self.program.all_kernels()}
        self.fields = {name: up(getattr(s, name)) for name in FIELDS}
        stack = np.zeros((1,), np.float32)
        self.memories = {name: up(s._mem[name]) if s.n_mech else up(stack) for name in ("rxx", "rzz", "rxz")}
        self.dtb = {"vx": up(s.dtbx), "vz": up(s.dtbz)}
        self.mu_xz = up(s.dt_mu_xz)
        self.mu_t = up(s.dt_mu_t_xz) if s.n_mech else up(stack)
        if s.anisotropic:
            normal = [up(s.dt_c11), up(s.dt_c33), up(s.dt_c13)]
            late = [up(s.dt_c11_t), up(s.dt_c33_t), up(s.dt_c13_t)] if s.n_mech else [up(stack)] * 3
        else:
            normal = [up(s.dt_pi), up(s.dt_mu2), up(stack)]
            late = [up(s.dt_pi_t), up(s.dt_mu2_t), up(stack)] if s.n_mech else [up(stack)] * 3
        self._held = {}
        cpml = {}
        for name, cp in s.pml.items():
            a, b, act = _full_maps(cp, self.shape)
            cpml[name] = (up(a), up(b), g.zeros(self.cells), up(act.astype(np.uint8)))
        f = self.fields
        self._set("velocity", f["vx"], f["vz"], f["sxx"], f["sxz"], f["szz"], *self.dtb.values(),
                  *(b for n in VELOCITY_DERIVS for b in cpml[n]))
        self._set("stress", f["vx"], f["vz"], f["sxx"], f["szz"], f["sxz"], *self.memories.values(),
                  *normal, self.mu_xz, *late, self.mu_t, *(b for n in STRESS_DERIVS for b in cpml[n]))
        if s.nonlinear:
            both = f["sxx"], f["szz"], up(s._nl_coef), g.zeros(self.cells)
            self._set("pressure_square", *both)
            self._set("add_nonlinear", *both)
        self._prepare_slip()
        self.sources, self.receivers, self.traces, self.peak, self.heat = [], [], {}, None, None

    def _set(self, kernel: str, *args) -> None:
        self.kernels[kernel].set_args(*args)
        self._held[kernel] = args  # OpenCL no retiene los buffers de los argumentos: sin esto Python los liberaría

    def _prepare_slip(self) -> None:
        up, slip = self.gpu.upload, self.solver._slip
        self.slip_velocity, self.slip_stress = [], []

        def terms(name):
            t, S, W = slip[name]
            return t.size, (up(t.astype(np.int64)), up(S.astype(np.int64)), up(W), np.int32(S.shape[1]))

        for name, comp in (("sxz_z", "vx"), ("sxz_x", "vz")):
            if name in slip:
                size, rest = terms(name)
                self.slip_velocity.append((size, (self.fields[comp], self.dtb[comp], self.fields["sxz"], *rest)))
        for name, comp in (("exz_a", "vx"), ("exz_b", "vz")):
            if name in slip:
                size, rest = terms(name)
                self.slip_stress.append((size, (self.fields["sxz"], self.mu_xz, self.mu_t, self.memories["rxz"],
                                                self.fields[comp], *rest)))

    # ------------------------------------------------------------------
    def start(self, nt: int, track_peak: bool, heat=None) -> None:
        """Lleva a la tarjeta los campos, las fuentes y los receptores."""
        s, up = self.solver, self.gpu.upload
        for name in FIELDS:
            self.gpu.write(self.fields[name], getattr(s, name))
        self.steps = nt
        self.sources = []
        for source in s.sources:
            flat = np.ravel_multi_index((source.j, source.i), self.shape)
            signals = up(np.ascontiguousarray(source.signals[:, :nt], np.float32))
            last = int(np.nonzero(np.any(source.signals[:, :nt] != 0, axis=0))[0].max(initial=-1))
            pressure = source.kind == "pressure"
            targets = ("sxx", "szz") if pressure else ("v" + source.kind[-1],)
            # la escala usa cp, como ``_apply_pressure_sources``; una presión resta (la tensión es -p)
            scale = (2.0 * s.cp_local[source.j, source.i] * s.dt * s.inv_dx) * (-1.0 if pressure else 1.0)
            # una celda repetida en la fuente va en otra tanda: dos hilos no pueden sumar a la vez en el mismo sitio
            order = np.argsort(flat, kind="stable")
            position = np.arange(flat.size)
            begin = np.concatenate([[True], np.diff(flat[order]) != 0])
            repeat = np.empty(flat.size, int)
            repeat[order] = position - np.maximum.accumulate(np.where(begin, position, 0))
            for turn in range(repeat.max(initial=-1) + 1):
                q = repeat == turn
                args = (up(flat[q].astype(np.int64)), up(np.asarray(source.channel)[q].astype(np.int32)),
                        up(scale[q].astype(np.float32)), signals, np.int32(nt))
                self.sources += [(pressure, last, int(q.sum()), self.fields[name], args) for name in targets]
        self.receivers, self.traces = [], {}
        for name, r in s.receivers.items():
            order = np.argsort(r.channel, kind="stable")
            flat = np.ravel_multi_index((r.j, r.i), self.shape)[order]
            first = np.searchsorted(np.asarray(r.channel)[order], np.arange(r.n_channels + 1))
            self.traces[name] = self.gpu.zeros(r.n_channels * nt)
            f = self.fields
            fields = (f["sxx"], f["szz"]) if r.quantity == "p" else (f[r.quantity],) * 2
            self.receivers.append((r.n_channels, (*fields, np.int32(r.quantity == "p"), up(flat.astype(np.int64)),
                                                  up(first.astype(np.int32)), self.traces[name], np.int32(nt))))
        self.peak = self.gpu.zeros(self.cells) if track_peak else None
        # lo que acumula el medidor de calor empieza de cero en cada tanda, como el de la CPU
        self.heat = None if heat is None else tuple(up(a) for a in (heat.xx, heat.zz, heat.cross, heat.shear)) + \
            (self.gpu.zeros(self.cells), self.gpu.zeros(self.cells))

    def _run(self, name: str, size, *args) -> None:
        kernel = self.kernels[name]
        if args:
            kernel.set_args(*args)
        cl.enqueue_nd_range_kernel(self.gpu.queue, kernel, size if isinstance(size, tuple) else (size,), None)

    def _inject(self, n: int, pressure: bool) -> None:
        for kind, last, size, target, args in self.sources:
            if kind == pressure and n <= last:
                self._run("inject", size, target, *args, np.int32(n))

    def step(self, n: int) -> None:
        nz, nx = self.shape
        self._run("velocity", (nx, nz))
        for size, args in self.slip_velocity:
            self._run("slip_velocity", size, *args)
        self._inject(n, False)
        if self.solver.nonlinear:
            self._run("pressure_square", self.cells)
        self._run("stress", (nx, nz))
        for size, args in self.slip_stress:
            self._run("slip_stress", size, *args)
        if self.solver.nonlinear:
            self._run("add_nonlinear", self.cells)
        self._inject(n, True)
        if n % 50 == 49:  # que la cola no crezca sin límite
            self.gpu.queue.finish()

    def record(self, n: int) -> None:
        for channels, args in self.receivers:
            self._run("record", channels, *args, np.int32(n))

    def track_peak(self) -> None:
        f = self.fields
        self._run("loudest", self.cells, f["sxx"], f["szz"], self.peak)

    def add_dissipation(self) -> None:
        self._run("dissipate", self.cells, *self.memories.values(), *self.heat)

    def sync(self, *names: str) -> None:
        """Trae campos de la tarjeta al solver (por defecto todos)."""
        for name in names or FIELDS:
            self.gpu.read(self.fields[name], getattr(self.solver, name))

    def finish(self) -> tuple[dict[str, np.ndarray], np.ndarray | None, tuple | None]:
        """Trae los campos al solver y devuelve ``(trazas, presión máxima, (normal, tangencial))``."""
        self.sync()
        traces = {}
        for name, r in self.solver.receivers.items():
            out = np.empty((r.n_channels, self.steps), np.float32)
            traces[name] = self.gpu.read(self.traces[name], out).astype(float)
        peak = self.gpu.read(self.peak, np.empty(self.shape, np.float32)) if self.peak is not None else None
        heat = tuple(self.gpu.read(b, np.empty(self.shape, np.float32)) for b in self.heat[4:]) \
            if self.heat is not None else None
        return traces, peak, heat
