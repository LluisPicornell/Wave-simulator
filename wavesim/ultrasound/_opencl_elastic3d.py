"""El paso de ``ElasticSolver3D`` en la tarjeta gráfica (``backend="gpu"``, ver ``core.gpu``).

Son los dos barridos de ``_numba_kernels3d``, aquí celda a celda, con las mismas operaciones en el mismo orden: en
float32 el resultado es el de la CPU. Los campos viven en el dispositivo durante toda la simulación; también las fuentes
y los receptores se aplican allí, porque traer los campos en cada paso costaría más que calcularlos.
"""

from __future__ import annotations

import numpy as np
import pyopencl as cl

from ..core.gpu import gpu

FLUSH = np.float32(1e-32)  # el de _numba_kernels, que no se puede importar sin Numba

FIELDS = ("vx", "vy", "vz", "sxx", "syy", "szz", "sxy", "sxz", "syz")
STRESSES = ("sxx", "syy", "szz", "sxy", "sxz", "syz")

SOURCE = """
typedef __global float *grid;
typedef __global const float *table;
#define AT(k, j, i) (((ulong)(k) * NY + (j)) * NX + (i))

// Derivada de 4.o orden y CPML a lo largo de un eje. p: posición en el eje de n celdas; s: distancia entre vecinos de
// ese eje; (row, across): celda dentro de la franja, que mide `across` celdas por posición del eje.
float slope(__global const float *f, ulong c, int p, int n, ulong s, int forward, table ab, int nl, int nr, grid psi,
            ulong slot_stride, ulong slot_base) {
    float d;
    if (forward) {
        if (p < 1 || p > n - 3) return 0.0f;
        d = (f[c + s] - f[c]) * C1 + (f[c + 2 * s] - f[c - s]) * C2;
    } else {
        if (p < 2 || p > n - 2) return 0.0f;
        d = (f[c] - f[c - s]) * C1 + (f[c + s] - f[c - 2 * s]) * C2;
    }
    if (p < nl || p >= nr) {
        const int q = p < nl ? p : nl + p - nr;
        const ulong w = slot_base + q * slot_stride;
        const float v = ab[2 * p + 1] * psi[w] + ab[2 * p] * d;
        psi[w] = v;
        d += v;
    }
    return d;
}
float keep(float v) { return fabs(v) > FLUSH ? v : 0.0f; }

#if MPML
// M-PML (elastic3d.MPML3D) de una derivada. psi sólo guarda la cáscara: a la posición de la celda en la malla se le
// quitan las que ha dejado atrás del interior, que es la caja [Z0, Z1) x [Y0, Y1) x [X0, X1). Los coeficientes son dos
// tablas seguidas de deep x wide x NX: la del tejido blando y la del hueso.
float damped(float d, int k, int j, int i, table ab, __global const int *rows, int deep, int wide,
             __global const uchar *bone, grid psi) {
    const bool z = k >= Z0 && k < Z1, y = j >= Y0 && j < Y1;
    if (z && y && i >= X0 && i < X1) return d;
    ulong inner = (ulong)(clamp(k, Z0, Z1) - Z0) * (Y1 - Y0) * (X1 - X0);
    if (z) inner += (ulong)(clamp(j, Y0, Y1) - Y0) * (X1 - X0);
    if (z && y) inner += clamp(i, X0, X1) - X0;
    const ulong c = AT(k, j, i), w = c - inner;
    const ulong q = 2 * (((ulong)(bone[c] * deep + rows[k]) * wide + rows[NZ + j]) * NX + i);
    const float v = ab[q + 1] * psi[w] + ab[q] * d;
    psi[w] = v;
    return d + v;
}
#define LAYER(d, N) damped(d, k, j, i, ab + AB_##N, rows + ROWS_##N, DEEP_##N, WIDE_##N, bone, psi + PSI_##N)
#else
#define LAYER(d, N) d
#endif

// DX(campo, sentido, nombre): las constantes de cada derivada (NL_, NR_, AB_ y PSI_) las escribe Python
#define DX(f, fwd, N) LAYER(slope(f, c, i, NX, 1, fwd, ab + AB_##N, NL_##N, NR_##N, psi + PSI_##N, 1, \\
                                  ((ulong)k * NY + j) * (NL_##N + NX - NR_##N)), N)
#define DY(f, fwd, N) LAYER(slope(f, c, j, NY, NX, fwd, ab + AB_##N, NL_##N, NR_##N, psi + PSI_##N, NX, \\
                                  (ulong)k * (NL_##N + NY - NR_##N) * NX + i), N)
#define DZ(f, fwd, N) LAYER(slope(f, c, k, NZ, (ulong)NX * NY, fwd, ab + AB_##N, NL_##N, NR_##N, psi + PSI_##N, \\
                                  (ulong)NX * NY, (ulong)j * NX + i), N)

__kernel void velocity(grid vx, grid vy, grid vz, table sxx, table syy, table szz, table sxy, table sxz, table syz,
                       table dtbx, table dtby, table dtbz, table ab, grid psi,
                       __global const int *rows, __global const uchar *bone) {
    const int i = get_global_id(0), j = get_global_id(1), k = get_global_id(2);
    const ulong c = AT(k, j, i);
#if SHEAR
    vx[c] = keep(vx[c] + ((DX(sxx, 1, sxx_x) + DY(sxy, 0, sxy_y)) + DZ(sxz, 0, sxz_z)) * dtbx[c]);
    vy[c] = keep(vy[c] + ((DX(sxy, 0, sxy_x) + DY(syy, 1, syy_y)) + DZ(syz, 0, syz_z)) * dtby[c]);
    vz[c] = keep(vz[c] + ((DX(sxz, 0, sxz_x) + DY(syz, 0, syz_y)) + DZ(szz, 1, szz_z)) * dtbz[c]);
#else
    vx[c] = keep(vx[c] + DX(sxx, 1, sxx_x) * dtbx[c]);
    vy[c] = keep(vy[c] + DY(syy, 1, syy_y) * dtby[c]);
    vz[c] = keep(vz[c] + DZ(szz, 1, szz_z) * dtbz[c]);
#endif
}

// Memoria viscoelástica de Crank-Nicolson, como relax_row
void relax(grid s, grid r, ulong c, ulong rc, float forcing, int m) {
    const float old = r[rc], fresh = MEM[4 * m] * old - MEM[4 * m + 1] * forcing;
    s[c] = (s[c] + MEM[4 * m + 2] * old) - MEM[4 * m + 3] * forcing;
    r[rc] = fresh;
}
void shear(grid s, grid r, table mu, table mu_t, ulong c, float e) {
    s[c] += mu[c] * e;
    for (int m = 0; m < MECHANISMS; m++) relax(s, r, c, m * CELLS + c, mu_t[m * CELLS + c] * e, m);
}

__kernel void stress(table vx, table vy, table vz, grid sxx, grid syy, grid szz, grid sxy, grid sxz, grid syz,
                     grid rxx, grid ryy, grid rzz, grid rxy, grid rxz, grid ryz,
                     table n0, table n1, table n2, table n3, table t0, table t1, table t2, table t3,
                     table mu_xy, table mu_xz, table mu_yz, table mu_t_xy, table mu_t_xz, table mu_t_yz,
                     table ab, grid psi, __global const int *rows, __global const uchar *bone) {
    const int i = get_global_id(0), j = get_global_id(1), k = get_global_id(2);
    const ulong c = AT(k, j, i);
    const float e1 = DX(vx, 0, exx), e2 = DY(vy, 0, eyy), e3 = DZ(vz, 0, ezz);
#if ANISOTROPIC
    // siempre en el orden exx, eyy, ezz (ver ElasticSolver3D._step_numpy)
    sxx[c] = ((sxx[c] + n0[c] * e1) + n2[c] * e2) + n2[c] * e3;
    syy[c] = ((syy[c] + n2[c] * e1) + n1[c] * e2) + n3[c] * e3;
    szz[c] = ((szz[c] + n2[c] * e1) + n3[c] * e2) + n1[c] * e3;
    for (int m = 0; m < MECHANISMS; m++) {
        const ulong r = m * CELLS + c;
        relax(sxx, rxx, c, r, (t0[r] * e1 + t2[r] * e2) + t2[r] * e3, m);
        relax(syy, ryy, c, r, (t2[r] * e1 + t1[r] * e2) + t3[r] * e3, m);
        relax(szz, rzz, c, r, (t2[r] * e1 + t3[r] * e2) + t1[r] * e3, m);
    }
#else
    const float div = (e1 + e2) + e3, a = n0[c] * div;
    sxx[c] = (sxx[c] + a) - n1[c] * (e2 + e3);
    syy[c] = (syy[c] + a) - n1[c] * (e1 + e3);
    szz[c] = (szz[c] + a) - n1[c] * (e1 + e2);
    for (int m = 0; m < MECHANISMS; m++) {
        const ulong r = m * CELLS + c;
        const float volume = t0[r] * div;
        relax(sxx, rxx, c, r, volume - (e2 + e3) * t1[r], m);
        relax(syy, ryy, c, r, volume - (e1 + e3) * t1[r], m);
        relax(szz, rzz, c, r, volume - (e1 + e2) * t1[r], m);
    }
#endif
#if SHEAR
    // en un nodo sin cizalla la tensión no sale nunca de cero
    if (mu_xy[c] > 0.0f) shear(sxy, rxy, mu_xy, mu_t_xy, c, DY(vx, 1, exy_a) + DX(vy, 1, exy_b));
    if (mu_xz[c] > 0.0f) shear(sxz, rxz, mu_xz, mu_t_xz, c, DZ(vx, 1, exz_a) + DX(vz, 1, exz_b));
    if (mu_yz[c] > 0.0f) shear(syz, ryz, mu_yz, mu_t_yz, c, DZ(vy, 1, eyz_a) + DY(vz, 1, eyz_b));
#endif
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
__kernel void pressure_square(grid sxx, grid syy, grid szz, table coef, grid old) {
    const ulong q = get_global_id(0);
    const float s = sxx[q] + syy[q] + szz[q];
    old[q] = (s * s) * coef[q];
}
__kernel void add_nonlinear(grid sxx, grid syy, grid szz, table coef, grid old) {
    const ulong q = get_global_id(0);
    const float s = sxx[q] + syy[q] + szz[q], more = (s * s) * coef[q] - old[q];
    sxx[q] -= more;
    syy[q] -= more;
    szz[q] -= more;
}

__kernel void inject(grid f, __global const long *cells, __global const int *channel, table scale, table signals,
                     int steps, int step) {
    const int n = get_global_id(0);
    f[cells[n]] += signals[(ulong)channel[n] * steps + step] * scale[n];
}
// Media por canal: las celdas de cada uno van seguidas, de first[ch] a first[ch + 1]
__kernel void record(table a, table b, table c, int pressure, __global const long *cells, __global const int *first,
                     grid traces, int steps, int step) {
    const int ch = get_global_id(0);
    float sum = 0.0f;
    for (int n = first[ch]; n < first[ch + 1]; n++) {
        const long q = cells[n];
        sum += pressure ? -(a[q] + b[q] + c[q]) / 3.0f : a[q];
    }
    traces[(ulong)ch * steps + step] = sum / max(first[ch + 1] - first[ch], 1);
}
__kernel void loudest(table a, table b, table c, grid peak) {
    const ulong q = get_global_id(0);
    peak[q] = fmax(peak[q], fabs(-(a[q] + b[q] + c[q]) / 3.0f));
}
__kernel void phasor(table a, table b, table c, float u, float v, grid real, grid imag) {
    const ulong q = get_global_id(0);
    const float p = -(a[q] + b[q] + c[q]) / 3.0f;
    real[q] += u * p;
    imag[q] += v * p;
}
float spent(table r, table coef, ulong c) { return coef[c] != 0.0f ? r[c] * r[c] / coef[c] : 0.0f; }
__kernel void dissipate(table rxx, table ryy, table rzz, table rxy, table rxz, table ryz, table pi_t, table mu2_t,
                        table mu_xy, table mu_xz, table mu_yz, table tau, grid heat) {
    const int i = get_global_id(0), j = get_global_id(1), k = get_global_id(2);
    const ulong c = AT(k, j, i), row = NX, sheet = (ulong)NX * NY;
    float sum = 0.0f;
    for (int m = 0; m < MECHANISMS; m++) {
        const ulong r = m * CELLS + c;
        const float trace = rxx[r] + ryy[r] + rzz[r], bulk = 3.0f * pi_t[r] - 2.0f * mu2_t[r];
        float spend = bulk != 0.0f ? trace * trace / 3.0f / bulk : 0.0f;
#if SHEAR
        if (mu2_t[r] != 0.0f)
            spend += (rxx[r] * rxx[r] + ryy[r] * ryy[r] + rzz[r] * rzz[r] - trace * trace / 3.0f) / mu2_t[r];
        if (i > 0 && j > 0 && k > 0)
            for (int p = 0; p < 2; p++)
                for (int q = 0; q < 2; q++)
                    spend += 0.25f * ((spent(rxy, mu_xy, r - p * row - q) + spent(rxz, mu_xz, r - p * sheet - q)) +
                                      spent(ryz, mu_yz, r - p * sheet - q * row));
#endif
        sum += tau[m] * spend;
    }
    heat[c] += sum;
}
"""


class OpenCLStepper:
    """Los campos de un ``ElasticSolver3D`` en la tarjeta y los núcleos que los avanzan."""

    def __init__(self, solver):
        from .elastic3d import STRESS_DERIVS, VELOCITY_DERIVS

        self.solver, self.gpu = solver, gpu()
        self.shape = nz, ny, nx = solver.grid.shape
        self.cells = nz * ny * nx
        g, up = self.gpu, self.gpu.upload
        constants, psi_size, ab, rows = {}, {}, [], []
        if solver.pml_ratio > 0:
            # el interior común a todas las derivadas: las desplazadas media celda empiezan la capa una celda después
            layers = list(solver.pml.values())
            inner = [np.all([~p.full.all(axis=1 - a) for p in layers], axis=0).nonzero()[0] for a in (0, 1)]
            bounds = [(int(v[0]), int(v[-1]) + 1) if v.size else (0, 0) for v in inner]
            bounds.append((max(p.nl for p in layers), min(p.nr_start for p in layers)))
            constants = {f"{a}{side}": v for a, pair in zip("ZYX", bounds) for side, v in enumerate(pair)}
            shell = self.cells - int(np.prod([b - a for a, b in bounds]))
        for stage, names in (("velocity", VELOCITY_DERIVS), ("stress", STRESS_DERIVS)):
            offset = 0
            for name in names:
                layer = solver.pml[name]
                n = self.shape[layer.axis]
                if solver.pml_ratio > 0:
                    constants.update({f"NL_{name}": 0, f"NR_{name}": n, f"PSI_{name}": f"{offset}ul",
                                      f"AB_{name}": sum(a.size for a in ab), f"DEEP_{name}": layer.a.shape[1],
                                      f"WIDE_{name}": layer.a.shape[2], f"ROWS_{name}": sum(r.size for r in rows)})
                    ab.append(np.stack([layer.a, layer.b], axis=-1).ravel())
                    rows += [layer.kz, layer.ky]
                    offset += shell
                    continue
                wide = layer.nl + n - layer.nr_start
                both = np.zeros((n, 2), np.float32)
                both[:layer.nl, 0], both[:layer.nl, 1] = layer.a_l.ravel(), layer.b_l.ravel()
                both[layer.nr_start:, 0], both[layer.nr_start:, 1] = layer.a_r.ravel(), layer.b_r.ravel()
                constants.update({f"NL_{name}": layer.nl, f"NR_{name}": layer.nr_start, f"PSI_{name}": f"{offset}ul",
                                  f"AB_{name}": sum(a.size for a in ab)})
                ab.append(both.ravel())
                offset += self.cells // n * wide
            psi_size[stage] = offset
        # las memorias, como pack_memory: (A, B, (1 + A) / 2, B / 2) de cada mecanismo
        a, b = solver.mem_a, solver.mem_b
        memory = np.stack([a, b, 0.5 * (1.0 + a), 0.5 * b], axis=1).astype(np.float32) if a.size else np.zeros((1, 4))
        literal = ", ".join(f"{float(v).hex()}f" for v in memory.ravel())
        self.program = g.build(
            f"__constant float MEM[] = {{{literal}}};\n{SOURCE}", NX=nx, NY=ny, NZ=nz, CELLS=f"{self.cells}ul",
            **{name: f"{float(np.float32(c * solver.inv_dx)).hex()}f" for name, c in zip(("C1", "C2"), solver.stencil)},
            FLUSH=f"{float(FLUSH).hex()}f", SHEAR=int(solver.has_shear), ANISOTROPIC=int(solver.anisotropic),
            MPML=int(solver.pml_ratio > 0),
            MECHANISMS=solver.n_mech, **constants)
        self.kernels = {k.function_name: k for k in self.program.all_kernels()}
        self.fields = {name: up(getattr(solver, name)) for name in FIELDS}
        self.memories = {name: up(solver.mem[name]) for name in STRESSES}
        self.ab = up(np.concatenate(ab))
        where = (up(np.concatenate(rows).astype(np.int32) if rows else np.zeros(1, np.int32)),
                 up(layers[0].bone if rows else np.zeros(1, np.uint8)))
        self.dtb = {name: up(v) for name, v in solver.dtb.items()}
        self.mu = {s: up(v) for s, v in solver.dt_mu.items()}
        empty = up(np.zeros(1, np.float32))
        self.mu_t = {s: up(solver.dt_mu_t[s]) if solver.n_mech else empty for s in solver.dt_mu}
        if solver.anisotropic:
            normal = [up(v) for v in (solver.dt_c11, solver.dt_ct, solver.dt_c12, solver.dt_c23)]
            late = [up(v) for v in (solver.dt_c11_t, solver.dt_ct_t, solver.dt_c12_t, solver.dt_c23_t)] \
                if solver.n_mech else [empty] * 4
        else:
            normal = [up(solver.dt_pi), up(solver.dt_mu2), empty, empty]
            late = [up(solver.dt_pi_t), up(solver.dt_mu2_t), empty, empty] if solver.n_mech else [empty] * 4
        psi = {stage: g.zeros(size) for stage, size in psi_size.items()}
        f, self._held = self.fields, {}
        self._set("velocity", *f.values(), *self.dtb.values(), self.ab, psi["velocity"], *where)
        self._set("stress", *f.values(), *self.memories.values(), *normal, *late, *self.mu.values(),
                  *self.mu_t.values(), self.ab, psi["stress"], *where)
        if solver.nonlinear:
            both = f["sxx"], f["syy"], f["szz"], up(solver._nl_coef), g.zeros(self.cells)
            self._set("pressure_square", *both)
            self._set("add_nonlinear", *both)
        self._prepare_slip(VELOCITY_DERIVS, STRESS_DERIVS)
        self.sources, self.receivers, self.traces, self.peak = [], [], {}, None
        self._late = late[:2]

    def _set(self, kernel: str, *args) -> None:
        self.kernels[kernel].set_args(*args)
        self._held[kernel] = args  # OpenCL no retiene los buffers de los argumentos: sin esto Python los liberaría

    def _prepare_slip(self, velocity_derivs, stress_derivs) -> None:
        from .elastic3d import SHEAR

        up, slip = self.gpu.upload, self.solver._slip
        self.slip_velocity, self.slip_stress = [], []

        def terms(name):
            t, S, W = slip[name]
            return t.size, (up(t.astype(np.int64)), up(S.astype(np.int64)), up(W), np.int32(S.shape[1]))

        for name, (src, _, _, comp) in velocity_derivs.items():
            if name in slip:
                size, rest = terms(name)
                self.slip_velocity.append((size, (self.fields[comp], self.dtb[comp], self.fields[src], *rest)))
        for st, da, db, _ in SHEAR:
            for name in (da, db):
                if name in slip:
                    size, rest = terms(name)
                    src = self.fields[stress_derivs[name][0]]
                    self.slip_stress.append(
                        (size, (self.fields[st], self.mu[st], self.mu_t[st], self.memories[st], src, *rest)))

    # ------------------------------------------------------------------
    def start(self, nt: int, track_peak: bool) -> None:
        """Lleva a la tarjeta los campos, las fuentes y los receptores."""
        s, up = self.solver, self.gpu.upload
        for name in FIELDS:
            self.gpu.write(self.fields[name], getattr(s, name))
        self.steps = nt
        self.sources = []
        for source, scale in s.sources:
            flat = np.ravel_multi_index((source.k, source.j, source.i), self.shape)
            signals = up(np.ascontiguousarray(source.signals[:, :nt], np.float32))
            alive = np.any(source.signals[:, :nt] != 0, axis=0)
            last = int(np.nonzero(alive)[0].max(initial=-1))
            pressure = source.kind == "pressure"
            targets = ("sxx", "syy", "szz") if pressure else ("v" + source.kind[-1],)
            # una celda repetida en la fuente va en otra tanda: dos hilos no pueden sumar a la vez en el mismo sitio
            order = np.argsort(flat, kind="stable")
            position = np.arange(flat.size)
            begin = np.concatenate([[True], np.diff(flat[order]) != 0])
            repeat = np.empty(flat.size, int)
            repeat[order] = position - np.maximum.accumulate(np.where(begin, position, 0))
            for turn in range(repeat.max(initial=-1) + 1):
                q = repeat == turn
                args = (up(flat[q].astype(np.int64)), up(np.asarray(source.channel)[q].astype(np.int32)),
                        up(((-1.0 if pressure else 1.0) * scale[q]).astype(np.float32)), signals, np.int32(nt))
                self.sources += [(pressure, last, int(q.sum()), self.fields[name], args) for name in targets]
        self.receivers = []
        self.traces = {}
        for name, r in s.receivers.items():
            order = np.argsort(r.channel, kind="stable")
            flat = np.ravel_multi_index((r.k, r.j, r.i), self.shape)[order]
            first = np.searchsorted(np.asarray(r.channel)[order], np.arange(r.n_channels + 1))
            self.traces[name] = self.gpu.zeros(r.n_channels * nt)
            f = self.fields
            fields = (f["sxx"], f["syy"], f["szz"]) if r.quantity == "p" else (f[r.quantity],) * 3
            self.receivers.append((r.n_channels, (*fields, np.int32(r.quantity == "p"), up(flat.astype(np.int64)),
                                                  up(first.astype(np.int32)), self.traces[name], np.int32(nt))))
        self.peak = self.gpu.zeros(self.cells) if track_peak else None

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
        nz, ny, nx = self.shape
        self._run("velocity", (nx, ny, nz))
        for size, args in self.slip_velocity:
            self._run("slip_velocity", size, *args)
        self._inject(n, False)
        if self.solver.nonlinear:
            self._run("pressure_square", self.cells)
        self._run("stress", (nx, ny, nz))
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
        self._run("loudest", self.cells, f["sxx"], f["syy"], f["szz"], self.peak)

    def add_phasor(self, real, imag, a: float, b: float) -> None:
        f = self.fields
        self._run("phasor", self.cells, f["sxx"], f["syy"], f["szz"], np.float32(a), np.float32(b), real, imag)

    def add_dissipation(self, tau, heat) -> None:
        nz, ny, nx = self.shape
        self._run("dissipate", (nx, ny, nz), *self.memories.values(), *self._late, *self.mu_t.values(),
                  tau, heat)

    def plane(self, name: str, axis: int, index: int) -> np.ndarray:
        """Un plano del campo ``name`` (``axis``: 0 = z, 1 = y, 2 = x)."""
        size = np.array(self.shape)
        size[axis] = 1
        origin = np.zeros(3, int)
        origin[axis] = index
        out = np.empty(size, np.float32)
        four = out.itemsize
        nz, ny, nx = self.shape
        cl.enqueue_copy(self.gpu.queue, out, self.fields[name],
                        region=(int(size[2]) * four, int(size[1]), int(size[0])),
                        buffer_origin=(int(origin[2]) * four, int(origin[1]), int(origin[0])), host_origin=(0, 0, 0),
                        buffer_pitches=(nx * four, nx * ny * four),
                        host_pitches=(int(size[2]) * four, int(size[2] * size[1]) * four))
        return np.squeeze(out, axis)

    def finish(self) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
        """Trae los campos al solver y devuelve ``(trazas, presión máxima)``."""
        for name in FIELDS:
            self.gpu.read(self.fields[name], getattr(self.solver, name))
        traces = {}
        for name, r in self.solver.receivers.items():
            out = np.empty((r.n_channels, self.steps), np.float32)
            traces[name] = self.gpu.read(self.traces[name], out).astype(float)
        peak = self.gpu.read(self.peak, np.empty(self.shape, np.float32)) if self.peak is not None else None
        return traces, peak
