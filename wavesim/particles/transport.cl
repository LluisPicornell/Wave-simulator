// El transporte de _transport.py en la tarjeta gráfica: la misma física, con el mismo azar y en el mismo orden. Lo que
// hace cada función y por qué está explicado allí; aquí sólo se comenta lo que cambia.
//
// Cada hilera (work-item) lleva una historia y su pila de secundarias. Tras unas cuantas partículas la guarda y vuelve,
// para no bloquear la pantalla, y al acabar una historia coge la siguiente. Lo escribe _opencl_transport.py: el tipo
// `real`, las constantes en mayúsculas y las macros t_* (una fila de cada tabla), n_* (su longitud) y rows_*.

typedef __global const real *table;

typedef struct {
    table tab;
    __global const uchar *cells;
    __global volatile uint *dose;
    __global volatile int *counters;  // historia siguiente, partículas desbordadas, hileras sin acabar
    __global real *stack, *spill;
    __global ulong2 *spill_rng;
    int lane, lanes, pending, nx, ny, nz;
    real size[3], h[3], photon_cut, electron_cut, unit;
    ulong2 rng;
} world;

typedef struct { real x, y, z, u, v, w, weight; } ray;
typedef struct { int a, b, c; } cell;

// ---------------------------------------------------------------- azar
ulong mix64(ulong *x) {
    ulong z = *x += 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31);
}
ulong draw(world *W) {
    const ulong s0 = W->rng.x, s1 = W->rng.y ^ s0, out = W->rng.x + W->rng.y;
    W->rng.x = rotate(s0, 24ul) ^ s1 ^ (s1 << 16);
    W->rng.y = rotate(s1, 37ul);
    return out;
}
#if DOUBLES
real uniform01(world *W) { return ((draw(W) >> 11) + 0.5) * 1.1102230246251565e-16; }
#else
// 23 bits: con uno más, el mayor valor se redondearía a 1
real uniform01(world *W) { return ((draw(W) >> 41) + 0.5f) * 1.1920928955078125e-7f; }
#endif

// ---------------------------------------------------------------- tablas
real at(table row, int i, real f) { return row[i] + f * (row[i + 1] - row[i]); }
real pick(table row, int size, real position) {
    const int j = min((int)position, size - 2);
    return at(row, j, position - j);
}
int row_of(real energy, real *f) {
    const real p = (log(energy) - LOG_E0) * INV_DLOG;
    if (p <= 0) { *f = 0; return 0; }
    const int i = (int)p;
    if (i >= N_E - 1) { *f = 1; return N_E - 2; }
    *f = p - i;
    return i;
}
int first_not_below(table sorted, int size, real value) {
    int low = 0, high = size;
    while (low < high) {
        const int middle = (low + high) / 2;
        if (sorted[middle] < value) low = middle + 1; else high = middle;
    }
    return low;
}

// ---------------------------------------------------------------- geometría, dosis y pila
// `one` es 1 - cos del ángulo polar: en float32 el coseno de un ángulo pequeño no guarda el ángulo
ray turned_by(ray p, real one, real phi) {
    const real cosine = 1 - one, sine = sqrt(fmax(one * (2 - one), (real)0));
    const real a = sine * cos(phi), b = sine * sin(phi), perp = p.u * p.u + p.v * p.v;
    real u, v, w;
    if (perp > 1e-12) {
        const real r = sqrt(perp);
        u = p.u * cosine + (p.u * p.w * a - p.v * b) / r;
        v = p.v * cosine + (p.v * p.w * a + p.u * b) / r;
        w = p.w * cosine - r * a;
    } else {
        const real s = p.w > 0 ? 1 : -1;
        u = a; v = b * s; w = cosine * s;
    }
    const real norm = 1 / sqrt(u * u + v * v + w * w);
    p.u = u * norm; p.v = v * norm; p.w = w * norm;
    return p;
}
ray any_direction(world *W, ray p) {
    const real c = 2 * uniform01(W) - 1;
    p.u = 0; p.v = 0; p.w = 1;
    return turned_by(p, 1 - c, TWO_PI * uniform01(W));
}
cell locate(const world *W, ray p) {
    cell q = {min((int)(p.x / W->h[0]), W->nx - 1), min((int)(p.y / W->h[1]), W->ny - 1),
              min((int)(p.z / W->h[2]), W->nz - 1)};
    return q;
}
ulong index_of(const world *W, cell q) { return ((ulong)q.c * W->ny + q.b) * W->nx + q.a; }

// Suma en coma fija de 64 bits con dos atómicos de 32, que tienen todas las tarjetas: da igual en qué orden se sume
void deposit(world *W, cell q, real energy) {
    const ulong amount = as_ulong(convert_long(energy * W->unit)), place = 2 * index_of(W, q);
    const uint low = (uint)amount, before = atomic_add(&W->dose[place], low);
    const uint high = (uint)(amount >> 32) + (before + low < before ? 1 : 0);
    if (high) atomic_add(&W->dose[place + 1], high);
}

void store(__global real *to, ulong first, ulong stride, int kind, real energy, ray p) {
    const real values[9] = {kind, energy, p.x, p.y, p.z, p.u, p.v, p.w, p.weight};
    for (int i = 0; i < 9; i++) to[first + i * stride] = values[i];
}
ray load(__global const real *from, ulong first, ulong stride, int *kind, real *energy) {
    ray p = {from[first + 2 * stride], from[first + 3 * stride], from[first + 4 * stride], from[first + 5 * stride],
             from[first + 6 * stride], from[first + 7 * stride], from[first + 8 * stride]};
    *kind = (int)from[first];
    *energy = from[first + stride];
    return p;
}
// Con la pila llena, la partícula va a una lista común que se sigue después, con un azar propio
void push(world *W, int kind, real energy, ray p) {
    if (W->pending < DEPTH) {
        store(W->stack, (ulong)W->pending * 9 * W->lanes + W->lane, W->lanes, kind, energy, p);
        W->pending++;
        return;
    }
    const int slot = atomic_inc(&W->counters[1]);
    if (slot >= SPILL) return;  // quien llama ve que el contador ha pasado del límite
    ulong seed = draw(W);
    store(W->spill, (ulong)slot * 9, 1, kind, energy, p);
    W->spill_rng[slot] = (ulong2)(mix64(&seed), mix64(&seed));
}

// ---------------------------------------------------------------- fotones
real compton(world *W, real energy, table scatter, real *one) {
    const real k = energy / MEC2, e0 = 1 / (1 + 2 * k), a1 = -log(e0), a2 = 0.5 * (1 - e0 * e0);
    const real first = t_x_log[0], dx = t_x_log[1] - first;
    while (true) {
        real e;
        if (uniform01(W) * (a1 + a2) < a1) e = exp(-a1 * uniform01(W));
        else e = sqrt(e0 * e0 + (1 - e0 * e0) * uniform01(W));
        const real t = (1 - e) / (k * e);
        if (uniform01(W) > 1 - e * t * (2 - t) / (1 + e * e)) continue;
        const real x = energy / HC_ANGSTROM * sqrt(fmax((real)0.5 * t, (real)1e-30));
        const real f = (log(x) - first) / dx;
        real s;
        if (f <= 0) s = scatter[0] * exp(2 * f * dx);
        else if (f >= n_scatter - 1) s = 1;
        else s = at(scatter, (int)f, f - (int)f);
        if (uniform01(W) <= s) { *one = t; return e; }
    }
}
// 1 - cos
real rayleigh(world *W, real energy, table x2, table form2) {
    const real ratio = energy / HC_ANGSTROM, top = ratio * ratio;
    const int n = n_x2;
    real full;
    if (top <= x2[0]) full = form2[0] * top / x2[0];
    else if (top >= x2[n - 1]) full = form2[n - 1];
    else {
        const int i = first_not_below(x2, n, top) - 1;
        full = form2[i] + (form2[i + 1] - form2[i]) * (top - x2[i]) / (x2[i + 1] - x2[i]);
    }
    while (true) {
        const real c = uniform01(W) * full;
        real q;
        if (c <= form2[0]) q = x2[0] * c / form2[0];
        else {
            const int i = min(first_not_below(form2, n, c) - 1, n - 2);
            q = x2[i] + (x2[i + 1] - x2[i]) * (c - form2[i]) / fmax(form2[i + 1] - form2[i], (real)1e-30);
        }
        const real one = 2 * fmin(q / top, (real)1), cosine = 1 - one;
        if (2 * uniform01(W) <= 1 + cosine * cosine) return one;
    }
}
real photoelectron(world *W, real energy) {
    const real tau = energy / MEC2, gamma = tau + 1, beta = sqrt(tau * (tau + 2)) / gamma, a = 1 / beta - 1;
    const real b = 0.5 * beta * gamma * tau * (gamma - 2), top = 2 * (1 / a + b);
    while (true) {
        const real r = uniform01(W);
        const real nu = 2 * a * (2 * r + (a + 2) * sqrt(r)) / ((a + 2) * (a + 2) - 4 * r);
        if (uniform01(W) * top <= (2 - nu) * (1 / (a + nu) + b)) return nu;
    }
}
real dipole(world *W, real energy) {
    const real tau = energy / MEC2, beta = sqrt(tau * (tau + 2)) / (tau + 1), c = 2 * uniform01(W) - 1;
    return (1 - beta) * (1 - c) / (1 + beta * c);
}
void screened(real b, real *g1, real *g2) {
    const real b2 = b * b, at = b * atan(1 / b), bracket = 4 - 4 * at - 3 * log1p(1 / b2);
    const real common = -2 * log1p(b2);
    *g1 = (real)7 / 3 + common - 6 * at - b2 * bracket;
    *g2 = (real)11 / 6 + common - 3 * at + 0.5 * b2 * bracket;
}
real pair_share(world *W, real energy) {
    const real k = energy / MEC2, e0 = 1 / k, r = 57, g0 = 4 * log(r);
    if (k < 4) return e0 + (1 - 2 * e0) * uniform01(W);
    real g1, g2;
    screened(2 * r / k, &g1, &g2);
    const real p1 = fmax(g1 + g0, (real)0), p2 = fmax(g2 + g0, (real)1e-9);
    const real w = 2 * (0.5 - e0) * (0.5 - e0) * p1 / 3;
    while (true) {
        if (uniform01(W) * (w + p2) < w) {
            const real c = 2 * uniform01(W) - 1, e = 0.5 + (0.5 - e0) * cbrt(c);
            screened(r / (2 * k * e * (1 - e)), &g1, &g2);
            if (uniform01(W) * p1 <= g1 + g0) return e;
        } else {
            const real e = e0 + (1 - 2 * e0) * uniform01(W);
            screened(r / (2 * k * e * (1 - e)), &g1, &g2);
            if (uniform01(W) * p2 <= g2 + g0) return e;
        }
    }
}
void annihilate(world *W, ray p) {
    p = any_direction(W, p);
    push(W, PHOTON, MEC2, p);
    p.u = -p.u; p.v = -p.v; p.w = -p.w;
    push(W, PHOTON, MEC2, p);
}
void photon(world *W, real energy, ray p) {
    while (true) {
        real f;
        const int i = row_of(energy, &f);
        const real major = at(t_majorant, i, f);
        cell q;
        int m;
        do {
            const real s = -log(uniform01(W)) / major;
            p.x += s * p.u; p.y += s * p.v; p.z += s * p.w;
            if (!(0 < p.x && p.x < W->size[0] && 0 < p.y && p.y < W->size[1] && 0 < p.z && p.z < W->size[2])) return;
            q = locate(W, p);
            m = W->cells[index_of(W, q)];
        } while (!(uniform01(W) * major < t_density[m] * at(t_mu(m), i, f)));
        real r = uniform01(W);
        if (r < at(t_share(m, 0), i, f)) {
            real one;
            const real e = compton(W, energy, t_scatter(m), &one), phi = TWO_PI * uniform01(W);
            const real out = e * energy, cosine = 1 - one, kick = energy - out;
            if (kick > W->electron_cut) {
                const real momentum = sqrt(energy * energy + out * out - 2 * energy * out * cosine);
                push(W, ELECTRON, kick,
                     turned_by(p, 1 - fmin((energy - out * cosine) / momentum, (real)1), phi + PI));
            } else deposit(W, q, p.weight * kick);
            p = turned_by(p, one, phi);
            energy = out;
        } else if (r < at(t_share(m, 1), i, f)) {
            real edge = energy, shine = 0;
            r = uniform01(W);
            for (int j = 0; j < rows_fluor; j++) {
                if (r < t_fluor(m, j)[i]) {
                    table line = t_fluor_line(m, j);
                    shine = uniform01(W) < line[3] ? line[1] : line[2];
                    if (shine > W->photon_cut && energy > line[0]) {
                        push(W, PHOTON, shine, any_direction(W, p));
                        edge = line[0] - shine;
                    } else { edge = 0; shine = 0; }
                    break;
                }
            }
            const real kick = energy - shine - (shine > 0 ? edge : 0);
            if (kick > W->electron_cut) {
                const real one = photoelectron(W, kick);
                push(W, ELECTRON, kick, turned_by(p, one, TWO_PI * uniform01(W)));
                deposit(W, q, p.weight * (energy - shine - kick));
            } else deposit(W, q, p.weight * (energy - shine));
            return;
        } else if (r < at(t_share(m, 2), i, f)) {
            const real one = rayleigh(W, energy, t_x2, t_form2(m));
            p = turned_by(p, one, TWO_PI * uniform01(W));
        } else if (energy > 2 * MEC2) {
            const real kinetic = energy - 2 * MEC2;
            const real first = fmin(fmax(pair_share(W, energy) * energy - MEC2, (real)0), kinetic);
            const real phi = TWO_PI * uniform01(W);
            for (int kind = ELECTRON; kind <= POSITRON; kind++) {
                const real e = kind == ELECTRON ? first : kinetic - first;
                const ray d = turned_by(p, dipole(W, fmax(e, (real)1e-6)), phi + (kind == ELECTRON ? 0 : PI));
                if (e > W->electron_cut) push(W, kind, e, d);
                else {
                    deposit(W, q, p.weight * e);
                    if (kind == POSITRON) annihilate(W, p);
                }
            }
            return;
        }
        if (energy < W->photon_cut) {
            deposit(W, q, p.weight * energy);
            return;
        }
    }
}

// ---------------------------------------------------------------- lo que comparten electrones y protones
real wall_at(real p, real d, int i, real h) {
    if (d > 1e-14) return ((i + 1) * h - p) / d;
    if (d < -1e-14) return (i * h - p) / d;
    return 1e30;
}
real room_in(const world *W, ray p, cell q) {
    const real x = fmin(p.x - q.a * W->h[0], (q.a + 1) * W->h[0] - p.x);
    const real y = fmin(p.y - q.b * W->h[1], (q.b + 1) * W->h[1] - p.y);
    return fmin(fmin(x, y), fmin(p.z - q.c * W->h[2], (q.c + 1) * W->h[2] - p.z));
}
// Pasa a la celda vecina; falso si ha salido del cuerpo
bool cross_wall(const world *W, ray *p, cell *q, real wx, real wy, real wz) {
    if (wx <= wy && wx <= wz) {
        q->a += p->u > 0 ? 1 : -1;
        p->x = (p->u > 0 ? q->a : q->a + 1) * W->h[0];
    } else if (wy <= wz) {
        q->b += p->v > 0 ? 1 : -1;
        p->y = (p->v > 0 ? q->b : q->b + 1) * W->h[1];
    } else {
        q->c += p->w > 0 ? 1 : -1;
        p->z = (p->w > 0 ? q->c : q->c + 1) * W->h[2];
    }
    return q->a >= 0 && q->b >= 0 && q->c >= 0 && q->a < W->nx && q->b < W->ny && q->c < W->nz;
}
real fluctuate(world *W, real mean, real variance) {
    if (mean <= 0) return 0;
    if (mean * mean > 3 * variance) return mean + (2 * uniform01(W) - 1) * sqrt(3 * variance);
    const real top = 1.5 * (variance / mean + mean), r = uniform01(W) * top / (2 * mean);
    return r < 1 ? r * top : 0;
}
ray deflect(world *W, ray p, table angles, int size, real s) {
    const real q = pick(angles, size, (1 - sqrt(uniform01(W))) * (size - 1));
    return turned_by(p, 2 * s * q / (1 + s - q), TWO_PI * uniform01(W));
}

// ---------------------------------------------------------------- electrones y positrones
real moller(world *W, real energy, real cut) {
    const real e0 = cut / energy, g = 1 + energy / MEC2;
    const real a = (g - 1) / g * ((g - 1) / g), b = (2 * g - 1) / (g * g), top = fmax((real)1, 2 + (real)0.25 * a - b);
    while (true) {
        const real e = e0 / (1 - uniform01(W) * (1 - 2 * e0)), r = e / (1 - e);
        if (uniform01(W) * top <= 1 + r * r + a * e * e - b * r) return e;
    }
}
real bhabha(world *W, real energy, real cut) {
    const real e0 = cut / energy, tau = energy / MEC2, beta2 = tau * (tau + 2) / ((tau + 1) * (tau + 1));
    const real y = 1 / (tau + 2), z = 1 - 2 * y;
    const real b1 = 2 - y * y, b2 = z * (3 + y * y), b3 = z * z + z * z * z, b4 = z * z * z;
    while (true) {
        const real e = e0 / (1 - uniform01(W) * (1 - e0));
        if (uniform01(W) <= 1 - beta2 * e * (b1 - e * (b2 - e * (b3 - e * b4)))) return e;
    }
}
void in_flight(world *W, real energy, ray p) {
    const real tau = energy / MEC2, g = tau + 1, t2 = tau + 2, root = sqrt(tau / t2);
    const real low = 0.5 * (1 - root), high = 0.5 * (1 + root);
    real e;
    do e = low * exp(log(high / low) * uniform01(W));
    while (!(uniform01(W) <= 1 - e + (2 * g * e - 1) / (e * t2 * t2)));
    const real total = energy + 2 * MEC2, momentum = sqrt(tau * t2), phi = TWO_PI * uniform01(W);
    for (int k = 0; k < 2; k++) {
        const real share = k ? 1 - e : e;
        const real cosine = clamp((share * t2 - 1) / (share * momentum), (real)-1, (real)1);
        push(W, PHOTON, share * total, turned_by(p, 1 - cosine, phi + (k ? PI : 0)));
    }
}
void electron(world *W, int charge, real energy, ray p) {
    cell q = locate(W, p);
    real collisions = -log(uniform01(W)), before = 0, after = 0, f;
    int i = row_of(energy, &f), row = 0;
    bool turned = true;
    while (true) {
        const int m = W->cells[index_of(W, q)];
        const real rho = t_density[m];
        if (after <= 0 && turned) {
            row = min((int)((real)0.25 * (i + f) + uniform01(W)), n_step - 1);
            before = t_step[row] * uniform01(W);
            after = t_step[row] - before;
            turned = false;
        }
        const real loss = rho * at(t_loss(m, charge), i, f);
        if (energy < LOCAL_STOP
            && (at(t_range(m, charge), i, f) / rho < room_in(W, p, q) || energy <= W->electron_cut)) {
            deposit(W, q, p.weight * energy);
            if (charge) annihilate(W, p);
            return;
        }
        const real hard = rho * at(t_hard(m, charge), i, f);
        real bend = rho * at(t_transport(m, charge), i, f);
        const real wx = wall_at(p.x, p.u, q.a, W->h[0]), wy = wall_at(p.y, p.v, q.b, W->h[1]);
        const real wz = wall_at(p.z, p.w, q.c, W->h[2]);
        const real wall = fmax(fmin(fmin(wx, wy), wz), (real)0), strike = hard > 0 ? collisions / hard : (real)1e30;
        real hinge = (turned ? after : before) / bend;
        hinge *= 1 - fmin(loss * hinge / energy, (real)0.3);
        const real path = fmin(fmin(wall, strike), fmin(hinge, (real)0.15 * energy / loss));
        i = row_of(fmax(energy - (real)0.5 * loss * path, (real)0.5 * energy), &f);
        real lost = fmin(path * rho * at(t_loss(m, charge), i, f), energy);
        bend = rho * at(t_transport(m, charge), i, f);
        lost = fmin(fluctuate(W, lost, path * rho * at(t_spread(m, charge), i, f)), energy);
        deposit(W, q, p.weight * lost);
        energy -= lost;
        p.x += path * p.u; p.y += path * p.v; p.z += path * p.w;
        collisions = fmax(collisions - path * hard, (real)0);
        if (turned) after = path == hinge ? 0 : after - path * bend;
        else before = path == hinge ? 0 : fmax(before - path * bend, (real)0);
        if (energy <= W->electron_cut) {
            deposit(W, q, p.weight * energy);
            if (charge) annihilate(W, p);
            return;
        }
        i = row_of(energy, &f);
        if (path == wall) {
            if (!cross_wall(W, &p, &q, wx, wy, wz)) return;
        } else if (path == strike) {
            collisions = -log(uniform01(W));
            const real r = uniform01(W) * at(t_hard(m, charge), i, f), photons = at(t_hard_brem(m, charge), i, f);
            if (r < photons) {
                if (energy > W->photon_cut) {
                    const int k = min((i + (uniform01(W) < f ? 1 : 0) + 2) / 4, rows_brem - 1);
                    const real s = pick(t_brem(m, k), n_brem, uniform01(W) * (n_brem - 1));
                    const real given = W->photon_cut * exp(s * log(energy / W->photon_cut));
                    const real one = dipole(W, energy);
                    push(W, PHOTON, given, turned_by(p, one, TWO_PI * uniform01(W)));
                    energy -= given;
                }
            } else if (r < photons + at(t_hard_ann(m, charge), i, f)) {
                in_flight(W, energy, p);
                return;
            } else if (energy > (charge ? 1 : 2) * W->electron_cut) {
                const real given = energy * (charge ? bhabha(W, energy, W->electron_cut)
                                                    : moller(W, energy, W->electron_cut));
                const real phi = TWO_PI * uniform01(W), total = energy + 2 * MEC2, left = energy - given;
                push(W, ELECTRON, given, turned_by(p, 1 - sqrt(given / energy * total / (given + 2 * MEC2)), phi));
                if (left > 0) p = turned_by(p, 1 - sqrt(left / energy * total / (left + 2 * MEC2)), phi + PI);
                energy = left;
            }
            if (energy <= W->electron_cut) {
                deposit(W, q, p.weight * energy);
                if (charge) annihilate(W, p);
                return;
            }
            i = row_of(energy, &f);
        } else if (!turned && path == hinge) {
            turned = true;
            p = deflect(W, p, t_angle(m, charge, row), n_angle, t_angle_scale(m, charge)[row]);
        }
    }
}

// ---------------------------------------------------------------- protones
// Devuelve la energía que sigue; `stays` es la que se queda en la celda
real nuclear(world *W, real energy, ray *p, int m, int i, real f, real r, real *stays) {
    const int row = min((int)((real)0.25 * (i + f) + uniform01(W)), n_p_number - 1);
    const real phi = TWO_PI * uniform01(W);
    if (r < at(t_p_nuclear(m, 0), i, f)) {
        const int count = (int)(t_p_number[row] + uniform01(W));
        for (int k = 0; k < count; k++) {
            const real share = pick(t_p_share(row), n_p_share, uniform01(W) * (n_p_share - 1));
            const real a = t_p_forward(row)[min((int)(8 * share), 7)], s = uniform01(W);
            const real cosine = fabs(a) < 1e-3 ? 2 * s - 1 : 1 + log(s + (1 - s) * exp(-2 * a)) / a;
            push(W, PROTON, share * energy,
                 turned_by(*p, 1 - clamp(cosine, (real)-1, (real)1), TWO_PI * uniform01(W)));
        }
        *stays = t_p_local[row] * energy;
        return 0;
    }
    if (r < at(t_p_nuclear(m, 1), i, f)) {
        const real s = pick(t_p_elastic(m, row), n_p_elastic, uniform01(W) * (n_p_elastic - 1));
        const real mu = fmin(s * s, (real)1);
        *stays = fmin(2 * energy * (energy + 2 * MPC2) * mu / t_p_mass[m], (real)0.5 * energy);
        *p = turned_by(*p, 2 * mu, phi);
        return energy - *stays;
    }
    const real given = energy * uniform01(W), total = energy + 2 * MPC2, left = energy - given;
    push(W, PROTON, given, turned_by(*p, 1 - sqrt(given / energy * total / (given + 2 * MPC2)), phi));
    *p = turned_by(*p, 1 - sqrt(left / energy * total / (left + 2 * MPC2)), phi + PI);
    *stays = 0;
    return left;
}
real delta_ray(world *W, real energy, real cut, real *top) {
    const real g = 1 + energy / MPC2, beta2 = 1 - 1 / (g * g), ratio = MEC2 / MPC2;
    *top = 2 * MEC2 * beta2 * g * g / (1 + 2 * g * ratio + ratio * ratio);
    while (true) {
        const real given = cut / (1 - uniform01(W) * (1 - cut / *top));
        if (uniform01(W) <= 1 - beta2 * given / *top) return given;
    }
}
void proton(world *W, real energy, ray p) {
    cell q = locate(W, p);
    real collisions = -log(uniform01(W)), before = 0, after = 0;
    int row = 0;
    bool turned = true;
    while (true) {
        const int m = W->cells[index_of(W, q)];
        const real rho = t_density[m];
        real f;
        int i = row_of(energy, &f);
        if (energy <= PROTON_MIN || (real)1.1 * (at(t_p_range(m), i, f) / rho) < room_in(W, p, q)) {
            deposit(W, q, p.weight * energy);
            return;
        }
        if (after <= 0 && turned) {
            row = min((int)((real)0.25 * (i + f) + uniform01(W)), n_p_step - 1);
            before = t_p_step[row] * uniform01(W);
            after = t_p_step[row] - before;
            turned = false;
        }
        const real loss = rho * at(t_p_loss(m), i, f), knock = rho * at(t_p_hard(m), i, f);
        const real react = rho * at(t_p_nuclear(m, 2), i, f);
        real bend = rho * at(t_p_transport(m), i, f);
        const real wx = wall_at(p.x, p.u, q.a, W->h[0]), wy = wall_at(p.y, p.v, q.b, W->h[1]);
        const real wz = wall_at(p.z, p.w, q.c, W->h[2]), wall = fmax(fmin(fmin(wx, wy), wz), (real)0);
        const real strike = knock + react > 0 ? collisions / (knock + react) : (real)1e30;
        real hinge = (turned ? after : before) / bend;
        hinge *= 1 - fmin((real)0.9 * loss * hinge / energy, (real)0.3);
        const real path = fmin(fmin(wall, strike), fmin(hinge, (real)0.1 * energy / loss));
        i = row_of(fmax(energy - (real)0.5 * loss * path, (real)0.5 * energy), &f);
        const real mean = path * rho * at(t_p_loss(m), i, f);
        const real lost = fmin(fluctuate(W, mean, path * rho * at(t_p_spread(m), i, f)), energy);
        bend = rho * at(t_p_transport(m), i, f);
        deposit(W, q, p.weight * lost);
        energy -= lost;
        p.x += path * p.u; p.y += path * p.v; p.z += path * p.w;
        collisions = fmax(collisions - path * (knock + react), (real)0);
        if (turned) after = path == hinge ? 0 : after - path * bend;
        else before = path == hinge ? 0 : fmax(before - path * bend, (real)0);
        if (energy <= PROTON_MIN) {
            deposit(W, q, p.weight * energy);
            return;
        }
        if (path == wall) {
            if (!cross_wall(W, &p, &q, wx, wy, wz)) return;
        } else if (path == strike) {
            collisions = -log(uniform01(W));
            const real r = uniform01(W) * (knock + react);
            if (r < react) {
                real stays;
                i = row_of(energy, &f);
                energy = nuclear(W, energy, &p, m, i, f, r / rho, &stays);
                deposit(W, q, p.weight * stays);
                if (energy <= PROTON_MIN) {
                    deposit(W, q, p.weight * energy);
                    return;
                }
            } else {
                real top;
                const real given = delta_ray(W, energy, W->electron_cut, &top);
                const real cosine = sqrt(given / top * (top + 2 * MEC2) / (given + 2 * MEC2));
                push(W, ELECTRON, given, turned_by(p, 1 - fmin(cosine, (real)1), TWO_PI * uniform01(W)));
                energy -= given;
            }
        } else if (!turned && path == hinge) {
            turned = true;
            p = deflect(W, p, t_p_angle(m, row), n_p_angle, t_p_scale(m)[row]);
        }
    }
}

// ---------------------------------------------------------------- reparto
// Lleva la partícula hasta la caja; falso si no la toca
bool enter(const world *W, ray *p) {
    const real at_[3] = {p->x, p->y, p->z}, d[3] = {p->u, p->v, p->w};
    real near = 0, far = 1e30;
    for (int k = 0; k < 3; k++) {
        if (fabs(d[k]) < 1e-14) {
            if (at_[k] < 0 || at_[k] > W->size[k]) return false;
        } else {
            const real a = -at_[k] / d[k], b = (W->size[k] - at_[k]) / d[k];
            near = fmax(near, fmin(a, b));
            far = fmin(far, fmax(a, b));
        }
    }
    if (!(near < far)) return false;
    if (near > 0) {
        near += NUDGE * W->h[2];
        p->x += near * p->u; p->y += near * p->v; p->z += near * p->w;
    }
    return true;
}

__kernel void transport(table tab, __global const uchar *cells, __global volatile uint *dose, table box, int nx, int ny,
                        int nz, table particles, __global const ulong2 *seeds, int total,
                        __global volatile int *counters, __global ulong2 *lane_rng, __global int *lane_pending,
                        __global real *stack, __global real *spill, __global ulong2 *spill_rng, int turns) {
    const int lane = get_global_id(0);
    world W;
    W.tab = tab; W.cells = cells; W.dose = dose; W.counters = counters;
    W.stack = stack; W.spill = spill; W.spill_rng = spill_rng;
    W.lane = lane; W.lanes = get_global_size(0); W.nx = nx; W.ny = ny; W.nz = nz;
    for (int k = 0; k < 3; k++) { W.size[k] = box[k]; W.h[k] = box[3 + k]; }
    W.photon_cut = box[6]; W.electron_cut = box[7]; W.unit = box[8];
    W.rng = lane_rng[lane];
    W.pending = lane_pending[lane];
    int kind;
    real energy;
    for (int turn = 0; turn < turns; turn++) {
        if (W.pending == 0) {
            if (counters[0] >= total) break;
            const int next = atomic_inc(&counters[0]);
            if (next >= total) break;
            W.rng = seeds[next];
            ray p = load(particles, (ulong)next * 9, 1, &kind, &energy);
            if (!enter(&W, &p)) continue;
            push(&W, kind, energy, p);
        }
        W.pending--;
        const ray p = load(stack, (ulong)W.pending * 9 * W.lanes + lane, W.lanes, &kind, &energy);
        if (kind == PHOTON) photon(&W, energy, p);
        else if (kind == PROTON) proton(&W, energy, p);
        else electron(&W, kind - 1, energy, p);
    }
    lane_rng[lane] = W.rng;
    lane_pending[lane] = W.pending;
    if (W.pending > 0) atomic_inc(&counters[2]);
}
