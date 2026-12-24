"""Assessing how transformative a hypothesis is: computes every number and figure of the report.

HOW TO RUN
    python assess.py airline_routes.json out                 full run (two processes)
    python assess.py airline_routes.json out --quick         small budgets, to check that it runs
    python assess.py airline_routes.json out --figure-data   keep out/results.json and refit only the first
                                                             split, for the maps that the figures show
    python assess.py --plots out                             redraw the tables and figures from out/*.json
    Data: airline_routes.json from https://github.com/Jonty/airline-route-data (commit ff16a07).
NEEDS   numpy, scipy, numba, matplotlib
        (tested with Python 3.13, numpy 2.5.3, scipy 1.18.1, numba 0.68.1, matplotlib 3.11.2)
TIME    the full run takes a little over an hour on two CPU cores, --figure-data about five minutes
WRITES  out/results.json (every number), out/figure_data.json (the maps and routes of the first split that the
        figures show), out/maps.json and out/fig_*.pdf and .png (the figures); prints the tables.

HOW TO REUSE THE PLOTS
    Every draw_... function takes a matplotlib axis and plain arrays:
        import matplotlib.pyplot as plt
        import assess
        assess.use_report_style()
        figure, ax = plt.subplots(figsize=(assess.COLUMN, 2.5))
        assess.draw_measures(ax, ["2DH", "SH"], loss, gain)     # arrays of shape (splits, hypotheses)
        figure.savefig("mine.png", dpi=300)
    The colours, markers and text sizes are set once, as constants above the draw functions.

HYPOTHESES  2DH (flat map, the old one), 3DH, 4DH, 5DH: the Euclidean family EH.
            SH (sphere), CH (cylinder): the non-Euclidean family NEH.
MODEL       flight time = distance between the two airports on the map + one overhead >= 0.
UNITS       times are in units of 100 minutes inside the fitting code, minutes in all output.
"""
import json
import os
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path

NAMES = ["2DH", "3DH", "4DH", "5DH", "SH", "CH"]
EUCLIDEAN = NAMES[:4]
DRAWN = ["2DH", "3DH", "SH", "CH"]          # the hypotheses whose fitted maps are kept
EUCLID, SPHERE, CYL = 0, 1, 2
UNIT = 100.0                 # minutes per internal time unit
MISS = 0.3                   # a mistake is an error above 30 minutes
DELTA = 0.05                 # confidence parameter of the VC penalty
STEPS = np.array([0.03, 0.1, 0.3, 1.0, 3.0])


# ----------------------------------------------------------------------------- data
def load(path):
    """two-way routes among airports with >= 15 routes, >= 6 of them longer than 7 hours"""
    raw = json.load(open(path))
    T = {(a, x["iata"]): x["min"] for a, v in raw.items() for x in v["routes"]}
    two = sorted({tuple(sorted(e)) for e in T if (e[1], e[0]) in T})
    S = {a for e in two for a in e}
    while True:
        c = {a: [0, 0] for a in S}
        for a, b in two:
            if a in S and b in S:
                far = (T[a, b] + T[b, a]) / 2 > 420
                for z in (a, b):
                    c[z][0] += 1
                    c[z][1] += far
        keep = {a for a in S if c[a][0] >= 15 and c[a][1] >= 6}
        if keep == S:
            break
        S = keep
    A = sorted(S)
    ix = {a: q for q, a in enumerate(A)}
    E = np.array([(ix[a], ix[b]) for a, b in two if a in S and b in S])
    tab = np.array([T[A[x], A[y]] for x, y in E], float)
    tba = np.array([T[A[y], A[x]] for x, y in E], float)
    pos = np.radians([[float(raw[a]["latitude"]), float(raw[a]["longitude"])] for a in A])
    return A, E[:, 0], E[:, 1], tab, tba, pos


def split(m, seed):
    """half the routes known, half hidden; both directions of a route stay together"""
    p = np.random.default_rng([2026, seed]).permutation(m)
    return np.sort(p[: m // 2]), np.sort(p[m // 2:])


# ----------------------------------------------------------------------------- maps
def kind_dim(name):
    return (SPHERE, 3) if name == "SH" else (CYL, 2) if name == "CH" else (EUCLID, int(name[0]))


def distances(kind, X, r, i, j, grad=False):
    """length of every route on a map (positions X, radius r), optionally with derivatives"""
    if kind == EUCLID:
        D = X[i] - X[j]
        d = np.sqrt((D * D).sum(1) + 1e-12)
        return (d, D / d[:, None], -D / d[:, None], None) if grad else d
    if kind == SPHERE:
        norm = np.sqrt((X * X).sum(1))
        U = X / norm[:, None]
        a, b = U[i], U[j]
        c = (a * b).sum(1)
        cross = np.cross(a, b)
        sine = np.sqrt((cross * cross).sum(1)) + 1e-9
        angle = np.arctan2(sine, c)
        if not grad:
            return r * angle
        return (r * angle, -r * (b - c[:, None] * a) / (sine * norm[i])[:, None],
                -r * (a - c[:, None] * b) / (sine * norm[j])[:, None], angle)
    u = X[i, 0] - X[j, 0]                               # cylinder: (angle, height)
    u = u - 2 * np.pi * np.round(u / (2 * np.pi))
    z = X[i, 1] - X[j, 1]
    d = np.sqrt((r * u) ** 2 + z ** 2 + 1e-12)
    if not grad:
        return d
    G = np.c_[r * r * u / d, z / d]
    return d, G, -G, r * u * u / d


def predict(kind, M, i, j):
    X, h, r = M
    return distances(kind, X, r, i, j) + h


@njit
def seed_numba(s):
    np.random.seed(s)


@njit
def one_distance(kind, a, b, r):
    if kind == SPHERE:
        c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        return r * np.arccos(min(1.0, max(-1.0, c)))
    if kind == CYL:
        u = a[0] - b[0]
        u -= 2 * np.pi * np.round(u / (2 * np.pi))
        return np.sqrt((r * u) ** 2 + (a[1] - b[1]) ** 2)
    total = 0.0
    for c in range(a.shape[0]):
        total += (a[c] - b[c]) ** 2
    return np.sqrt(total)


@njit
def local_score(kind, x, X, h, r, neighbour, time, weight, lo, hi, mode, bound):
    """cost of the routes of one airport placed at x (mode 0: mistakes, mode 1: squared error)"""
    total = 0.0
    for q in range(lo, hi):
        e = one_distance(kind, x, X[neighbour[q]], r) + h - time[q]
        if mode == 0:
            e = abs(e)
            total += (1.0 if e > MISS + 1e-9 else 0.0) + 1e-3 * min(e, 1.0)
        else:
            total += weight[q] * e * e
        if total >= bound:
            break
    return total


@njit
def sweep(kind, X, h, r, first, neighbour, time, weight, mode, tries, scale):
    """try many new places for one airport after another and keep the best (changes X)"""
    n, k = X.shape
    x = np.empty(k)
    moved = 0
    low, high = 0.0, 0.0
    if kind == CYL:
        low, high = X[:, 1].min(), X[:, 1].max()
    for a in np.random.permutation(n):
        lo, hi = first[a], first[a + 1]
        if lo == hi:
            continue
        best = local_score(kind, X[a], X, h, r, neighbour, time, weight, lo, hi, mode, np.inf)
        keep = X[a].copy()
        found = False
        for trial in range(tries):
            step = scale * STEPS[np.random.randint(5)]
            jump = trial % 4 == 3
            if kind == SPHERE:
                for c in range(3):
                    x[c] = np.random.randn() if jump else X[a, c] + step / r * np.random.randn()
                x /= np.sqrt((x * x).sum())
            elif kind == CYL:
                if jump:
                    x[0] = np.random.uniform(-np.pi, np.pi)
                    x[1] = np.random.uniform(low, high)
                else:
                    x[0] = X[a, 0] + step / r * np.random.randn()
                    x[1] = X[a, 1] + step * np.random.randn()
            else:
                other = np.random.randint(n)
                for c in range(k):
                    x[c] = (X[other, c] + 0.3 * scale * np.random.randn() if jump
                            else X[a, c] + step * np.random.randn())
            score = local_score(kind, x, X, h, r, neighbour, time, weight, lo, hi, mode, best)
            if score < best - 1e-12:
                best, found = score, True
                keep[:] = x
        if found:
            X[a] = keep
            moved += 1
    return moved


def make_data(n, i, j, t):
    """routes plus, for every airport, the list of its routes"""
    a, b = np.r_[i, j], np.r_[j, i]
    order = np.argsort(a, kind="stable")
    route = np.r_[np.arange(len(t)), np.arange(len(t))][order]
    return n, i, j, t, (np.searchsorted(a[order], np.arange(n + 1)), b[order], route)


def total_cost(e, mode):
    if mode == 0:
        a = np.abs(e)
        return (a > MISS + 1e-9).sum() + 1e-3 * np.minimum(a, 1).sum()
    return (e * e).sum()


def best_overhead(residual):
    """the overhead >= 0 that leaves most routes within 30 minutes (residual = time - distance)"""
    r = np.sort(residual)
    count = np.searchsorted(r, r + 2 * MISS + 1e-12, side="right") - np.arange(len(r))
    ok = np.flatnonzero(r + MISS >= 0)
    if len(ok) == 0:
        return 0.0
    k = ok[np.argmax(count[ok])]
    return max(0.0, (r[k] + r[k + count[k] - 1]) / 2)


def search(kind, M, data, mode, rng, sweeps):
    """improve a map one airport at a time, then its overhead and radius (mode as in local_score)"""
    X, h, r = M[0].copy(), M[1], M[2]
    n, i, j, t, (first, neighbour, route) = data
    weight = np.ones(len(route))
    scale = np.median(np.abs(t - distances(kind, X, r, i, j) - h)) + 0.1
    for _ in range(sweeps):
        moved = sweep(kind, X, h, r, first, neighbour, t[route], weight, mode, 64, scale)
        factors = [1.0] if kind == EUCLID else np.r_[1.0, np.exp(rng.normal(0, 0.03, 8))]
        trials = []
        for f in factors:
            residual = t - distances(kind, X, r * f, i, j)
            overhead = best_overhead(residual) if mode == 0 else max(0.0, residual.mean())
            trials.append((total_cost(residual - overhead, mode), f, overhead))
        _, f, h = min(trials)
        r *= f
        if moved == 0:
            break
    return X, h, r


@njit
def value_and_gradient(p, kind, n, k, i, j, t, w, temperature):
    """objective of the gradient fit over [positions, overhead, radius] and its derivative:
    weighted squared error (temperature 0) or a smooth share of mistakes"""
    g = np.zeros_like(p)
    h = p[n * k]
    r = p[n * k + 1] if kind != EUCLID else 0.0
    m = len(t)
    total = 0.0
    da, db = np.empty(k), np.empty(k)           # derivative of one distance w.r.t. its two ends
    for q in range(m):
        a, b = i[q] * k, j[q] * k
        dr = 0.0
        if kind == SPHERE:
            na = np.sqrt(p[a] ** 2 + p[a + 1] ** 2 + p[a + 2] ** 2)
            nb = np.sqrt(p[b] ** 2 + p[b + 1] ** 2 + p[b + 2] ** 2)
            ux, uy, uz = p[a] / na, p[a + 1] / na, p[a + 2] / na
            vx, vy, vz = p[b] / nb, p[b + 1] / nb, p[b + 2] / nb
            c = ux * vx + uy * vy + uz * vz
            s = np.sqrt((uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2) + 1e-9
            dr = np.arctan2(s, c)
            d = r * dr
            da[0], da[1], da[2] = vx - c * ux, vy - c * uy, vz - c * uz
            db[0], db[1], db[2] = ux - c * vx, uy - c * vy, uz - c * vz
            for l in range(3):
                da[l] *= -r / (s * na)
                db[l] *= -r / (s * nb)
        elif kind == CYL:
            u = p[a] - p[b]
            u -= 2 * np.pi * np.round(u / (2 * np.pi))
            z = p[a + 1] - p[b + 1]
            d = np.sqrt((r * u) ** 2 + z ** 2 + 1e-12)
            da[0], da[1] = r * r * u / d, z / d
            db[0], db[1] = -da[0], -da[1]
            dr = r * u * u / d
        else:
            d = 1e-12
            for l in range(k):
                d += (p[a + l] - p[b + l]) ** 2
            d = np.sqrt(d)
            for l in range(k):
                da[l] = (p[a + l] - p[b + l]) / d
                db[l] = -da[l]
        e = d + h - t[q]
        if temperature == 0.0:
            total += w[q] * e * e / m
            slope = 2 * w[q] * e / m
        else:
            size = np.sqrt(e * e + 1e-4)
            s_ = 1 / (1 + np.exp(-min(50.0, max(-50.0, (size - MISS) / temperature))))
            total += s_ / m
            slope = s_ * (1 - s_) / temperature * e / size / m
        for l in range(k):
            g[a + l] += slope * da[l]
            g[b + l] += slope * db[l]
        g[n * k] += slope
        if kind != EUCLID:
            g[n * k + 1] += slope * dr
    return total, g


def lbfgs(kind, M, data, weight=None, temperature=0.0, iterations=1500):
    """gradient fit of a map: (weighted) least squares, or a smooth share of mistakes"""
    X, h, r = M
    n, i, j, t, _ = data
    k = X.shape[1]
    w = np.ones(len(t)) if weight is None else weight
    curved = kind != EUCLID
    p0 = np.r_[X.ravel(), h, [r] if curved else []]
    bounds = [(None, None)] * (n * k) + [(0, None)] + ([(0.05, None)] if curved else [])
    p = minimize(value_and_gradient, p0, args=(kind, n, k, i, j, t, w, temperature), jac=True,
                 method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=iterations, maxcor=30, ftol=1e-12, gtol=1e-9,
                              maxfun=2 * iterations)).x
    X = p[: n * k].reshape(n, k)
    if kind == SPHERE:
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return X, p[n * k], p[-1] if curved else 0.0


def fit_squares(kind, M, data, rng):
    """least squares from one starting map: short flights count more at first, then all alike"""
    t = data[3]
    for power in (2.0, 1.0):
        weight = t ** -power
        M = lbfgs(kind, M, data, weight=weight / weight.mean())
    M = lbfgs(kind, M, data)
    M = search(kind, M, data, 1, rng, sweeps=8)
    return lbfgs(kind, M, data)


def fit_mistakes(kind, M, data, rng):
    """fewest mistakes from one starting map: a smooth step that gets steeper, then exact moves"""
    for temperature in (0.15, 0.07, 0.03, 0.012):
        M = lbfgs(kind, M, data, temperature=temperature, iterations=600)
    return search(kind, M, data, 0, rng, sweeps=30)


def perturb(kind, X, group, rng):
    """reflect, turn or shift a group of neighbouring airports"""
    Y, P, move = X.copy(), X[group].copy(), rng.integers(3)
    if kind == SPHERE:
        c = P.mean(0) / (np.linalg.norm(P.mean(0)) + 1e-12)
        if move == 0:
            v = rng.normal(size=3)
            v -= (v @ c) * c
            v /= np.linalg.norm(v)
            P -= 2 * np.outer(P @ v, v)
        else:
            axis = c if move == 1 else rng.normal(size=3)
            axis = axis / np.linalg.norm(axis)
            a = rng.uniform(0.5, np.pi)
            P = P * np.cos(a) + np.cross(axis, P) * np.sin(a) + np.outer(P @ axis, axis) * (1 - np.cos(a))
    elif kind == CYL:
        c = P.mean(0)
        if move == 0:
            P[:, rng.integers(2)] *= -1
            P += c - P.mean(0)
        elif move == 1:
            P[:, 0] += rng.uniform(-np.pi, np.pi)
        else:
            P[:, 1] += 3 * rng.normal()
    else:
        c = P.mean(0)
        Q = P - c
        if move == 0:
            v = rng.normal(size=X.shape[1])
            v /= np.linalg.norm(v)
            Q -= 2 * np.outer(Q @ v, v)
        elif move == 1:
            Q = Q @ np.linalg.qr(rng.normal(size=(X.shape[1],) * 2))[0]
        else:
            c = X[rng.integers(len(X))]
        P = Q + c
    Y[group] = P
    return Y


def hops(kind, M, data, near, rng, count, mode):
    """basin hopping: move a group of airports, repair the map, keep it if it is no worse"""
    n, i, j, t, _ = data
    best, value = M, total_cost(predict(kind, M, i, j) - t, mode)
    for _ in range(count):
        size = int(rng.choice([1, 2, 3, 5, 8, 13, 21, 34]))
        group = np.argsort(near[rng.integers(n)])[:size]
        N = (perturb(kind, best[0], group, rng), best[1], best[2])
        N = search(kind, N, data, mode, rng, sweeps=6)
        if mode == 1:
            N = lbfgs(kind, N, data, iterations=200)
        new = total_cost(predict(kind, N, i, j) - t, mode)
        if new < value - 1e-9 or (mode == 0 and new <= value):
            best, value = N, new
    return best


def graph_distances(data):
    """shortest-route times between all airports: the raw material for a first map"""
    n, i, j, t, _ = data
    W = np.zeros((n, n))
    W[i, j] = W[j, i] = np.maximum(t - 0.4, 0.05)
    D = shortest_path(W, directed=False)
    D[~np.isfinite(D)] = D[np.isfinite(D)].max()
    return D


def classical_mds(D, k):
    J = np.eye(len(D)) - 1 / len(D)
    w, V = np.linalg.eigh(-0.5 * J @ (D ** 2) @ J)
    top = np.argsort(w)[::-1][:k]
    return V[:, top] * np.sqrt(np.maximum(w[top], 0))


def first_maps(kind, k, near, rng):
    """two starting maps: multidimensional scaling of the shortest-route times, and random"""
    n = len(near)
    if kind == EUCLID:
        return [(classical_mds(near, k), 0.4, 0.0), (rng.normal(size=(n, k)) * 3, 0.4, 0.0)]
    if kind == SPHERE:
        P = classical_mds(near, 3)
        P -= P.mean(0)
        U = rng.normal(size=(n, 3))
        return [(P / np.linalg.norm(P, axis=1, keepdims=True), 0.4, np.linalg.norm(P, axis=1).mean()),
                (U / np.linalg.norm(U, axis=1, keepdims=True), 0.4, 4.0)]
    P = classical_mds(near, 2)
    R = np.ptp(P[:, 0]) / (2 * np.pi) * 1.3
    random = np.c_[rng.uniform(-np.pi, np.pi, n), rng.normal(size=n) * 3]
    return [(np.c_[P[:, 0] / R, P[:, 1]], 0.4, R), (random, 0.4, 4.0)]


def principal(P, k, rng):
    Q = P - P.mean(0)
    Y = Q @ np.linalg.svd(Q, full_matrices=False)[2][:k].T
    if Y.shape[1] < k:
        Y = np.c_[Y, rng.normal(0, 0.1, (len(Y), k - Y.shape[1]))]
    return Y


def sphere_through(P):
    """least-squares sphere through points in space: unit directions, radius and centre"""
    centre = np.linalg.lstsq(np.c_[2 * P, np.ones(len(P))], (P ** 2).sum(1), rcond=None)[0][:3]
    V = P - centre
    radius = np.linalg.norm(V, axis=1)
    return V / radius[:, None], radius.mean(), centre


def converted(kind, k, source, M, rng):
    """starting maps for one geometry made from a fitted map of another"""
    X, h, r = M
    n = len(X)
    if source == SPHERE:
        P = r * X
    elif source == CYL:
        P = np.c_[r * np.cos(X[:, 0]), r * np.sin(X[:, 0]), X[:, 1]]
    else:
        P = X
    if kind == EUCLID:
        if k == 2 and source == SPHERE:                       # flat pictures of the globe
            out = []                                          # the hardest map: many views
            for centre in [X.mean(0)] + list(X[rng.choice(n, 11, replace=False)]):
                c = centre / np.linalg.norm(centre)
                e1 = np.cross(c, [0.3, 0.5, 0.8])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(c, e1)
                rho = r * np.arccos(np.clip(X @ c, -1, 1))
                phi = np.arctan2(X @ e2, X @ e1)
                out.append((np.c_[rho * np.cos(phi), rho * np.sin(phi)], h, 0.0))
            return out
        if k == 2 and source == CYL:                          # cut the cylinder open in wide gaps
            a = np.sort(np.mod(X[:, 0], 2 * np.pi))
            gaps = np.diff(np.r_[a, a[0] + 2 * np.pi])
            cuts = (a + gaps / 2)[np.argsort(-gaps)[:3]]
            return [(np.c_[r * np.mod(X[:, 0] - c, 2 * np.pi), X[:, 1]], h, 0.0) for c in cuts]
        return [(principal(P, k, rng), h, 0.0)]
    if kind == SPHERE and source == EUCLID and X.shape[1] == 2:  # a flat map as a cap of a globe
        Q = principal(X, 2, rng)
        rho, phi = np.linalg.norm(Q, axis=1), np.arctan2(Q[:, 1], Q[:, 0])
        out = []
        for R in (rho.max() / 2, rho.max(), 3 * rho.max()):
            a = rho / R
            out.append((np.c_[np.sin(a) * np.cos(phi), np.sin(a) * np.sin(phi), np.cos(a)], h, R))
        return out
    U, R, _ = sphere_through(principal(P, 3, rng) if P.shape[1] != 3 else P)
    if kind == SPHERE:
        return [(U, h, R)]
    out = []
    for axis in range(3):
        a, b = [c for c in range(3) if c != axis]
        height = R * np.arcsin(np.clip(U[:, axis], -1, 1))
        out.append((np.c_[np.arctan2(U[:, b], U[:, a]), height], h, 0.8 * R))
    return out


def optimise(data, names, seed, hop_count, mistakes=True, extra=None):
    """best map of every geometry on these routes, by least squares and by fewest mistakes.

    Every geometry gets the same treatment: two starts of its own, a restart from the best map
    of every other geometry, and the same number of perturbations."""
    rng = np.random.default_rng(seed)
    seed_numba(seed)
    n, i, j, t, _ = data
    near = graph_distances(data)

    def squares(g, M):
        return total_cost(predict(kind_dim(g)[0], M, i, j) - t, 1)

    def count(g, M):
        return total_cost(predict(kind_dim(g)[0], M, i, j) - t, 0)

    best = {}
    for g in names:
        kind, k = kind_dim(g)
        fits = [fit_squares(kind, M, data, rng) for M in first_maps(kind, k, near, rng)]
        best[g] = min(fits, key=lambda M: squares(g, M))
    sources = list(best.items()) + list((extra or {}).items())    # extra: maps from other routes
    for g in names:
        kind, k = kind_dim(g)
        own = sources[names.index(g)][1]
        for f, M in sources:
            if M is own:
                continue
            for start in converted(kind, k, kind_dim(f)[0], M, rng):
                new = fit_squares(kind, start, data, rng)
                if squares(g, new) < squares(g, best[g]):
                    best[g] = new
    for g in names:
        best[g] = hops(kind_dim(g)[0], best[g], data, near, rng, hop_count, 1)
    if not mistakes:
        return best, None
    fewest = {}
    for g in names:
        kind, k = kind_dim(g)
        starts = [best[g]]
        for f in names:
            if f != g:
                starts += converted(kind, k, kind_dim(f)[0], best[f], rng)
        fits = [fit_mistakes(kind, M, data, rng) for M in starts] + [best[g]]
        fewest[g] = min(fits, key=lambda M: count(g, M))
        fewest[g] = hops(kind, fewest[g], data, near, rng, hop_count, 0)
    return best, fewest


# ----------------------------------------------------------------------------- the two measures
def vc_lower(g, n):
    """lower bound on the VC dimension: independent numbers in the map and overhead (+ radius)"""
    return {"2DH": 2 * n - 2, "3DH": 3 * n - 5, "4DH": 4 * n - 9, "5DH": 5 * n - 14,
            "SH": 2 * n - 1, "CH": 2 * n}[g]


def vc_rank(g, n, i, j):
    """check of vc_lower: rank of the derivative of all predictions at a random map"""
    kind, k = kind_dim(g)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, k)) * 3
    if kind == SPHERE:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
    _, Gi, Gj, Gr = distances(kind, X, 4.0, i, j, grad=True)
    J = np.zeros((len(i), n * k + 1 + (kind != EUCLID)))
    rows = np.arange(len(i))
    for c in range(k):
        J[rows, i * k + c] += Gi[:, c]
        J[rows, j * k + c] += Gj[:, c]
    J[:, n * k] = 1
    if kind != EUCLID:
        J[:, -1] = Gr
    return int(np.linalg.matrix_rank(J))


def penalty(d, m):
    """Vapnik's confidence term for VC dimension d and m training examples"""
    return np.sqrt((d * (np.log(2 * m / d) + 1) + np.log(4 / DELTA)) / m)


def warren_bound(p):
    """largest VC dimension Warren's theorem allows the mistakes of the flat map (p free numbers):
    "is the error above 30 minutes?" takes four polynomials of degree 2, so m <= p log2(32 e m / p)"""
    m = float(p)
    for _ in range(200):
        m = p * np.log2(32 * np.e * m / p)
    return int(m)


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))) * UNIT)


def share(e):
    return float(np.mean(np.abs(e) > MISS + 1e-9))


# ----------------------------------------------------------------------------- flights
def experiment(n, i, j, t, known, hidden, seed, hop_count, probe=None):
    """both measures for every hypothesis on one split (probe: longer routes, only looked at)"""
    K = make_data(n, i[known], j[known], t[known])
    H = make_data(n, i[hidden], j[hidden], t[hidden])
    ls, fewest = optimise(K, NAMES, seed, hop_count)
    oracle, _ = optimise(H, EUCLIDEAN, seed + 1000, hop_count, mistakes=False, extra=ls)
    on_hidden = {g: rmse(predict(EUCLID, oracle[g], H[1], H[2]) - H[3]) for g in EUCLIDEAN}
    out = {"oracle": on_hidden}
    for g in NAMES:
        kind = kind_dim(g)[0]
        ek = predict(kind, ls[g], K[1], K[2]) - K[3]
        eh = predict(kind, ls[g], H[1], H[2]) - H[3]
        least = min((ls[g], fewest[g]), key=lambda M: share(predict(kind, M, K[1], K[2]) - K[3]))
        miss = share(predict(kind, least, K[1], K[2]) - K[3])
        higher = min(on_hidden[f] for f in EUCLIDEAN[1:])
        out[g] = dict(miss=miss, miss_squares=share(ek), loss=miss + penalty(vc_lower(g, n), len(known)),
                      miss_hidden=share(predict(kind, least, H[1], H[2]) - H[3]),
                      rmse_known=rmse(ek), rmse_hidden=rmse(eh),
                      delta_flat=on_hidden["2DH"] - rmse(eh), delta_high=higher - rmse(eh),
                      overhead=float(ls[g][1] * UNIT), radius=float(ls[g][2] * UNIT))
        if probe is not None:
            ep = predict(kind, ls[g], probe[0], probe[1]) - probe[2]
            out[g].update(rmse_long=rmse(ep), miss_long=share(ep))
            hours = np.r_[H[3], probe[2]] * UNIT / 60
            error = np.abs(np.r_[eh, ep]) * UNIT
            out[g]["error_sum"] = np.bincount(hours.astype(int), error, 24).tolist()
            out[g]["error_count"] = np.bincount(hours.astype(int), minlength=24).tolist()
    maps = {g: [ls[g][0].tolist(), float(ls[g][1]), float(ls[g][2])] for g in DRAWN}
    return out, maps


def flights_job(data, seed, hop_count):
    n, i, j, t = data
    return experiment(n, i, j, t, *split(len(t), seed), seed, hop_count)


def short_flights_job(data, seed, hop_count):
    """train on flights of up to ten hours only, then look at the longer ones"""
    n, i, j, t = data
    short, long_ = t <= 600 / UNIT, t > 600 / UNIT
    probe = (i[long_], j[long_], t[long_])
    i, j, t = i[short], j[short], t[short]
    return experiment(n, i, j, t, *split(len(t), seed), seed, hop_count, probe)


def shuffled_job(data, seed, hop_count):
    """destroy the geography: give every route another route's time, see how much is still fitted"""
    n, i, j, t = data
    t = np.random.default_rng([31, seed]).permutation(t)
    known, _ = split(len(t), seed)
    K = make_data(n, i[known], j[known], t[known])
    ls, _ = optimise(K, NAMES, seed, hop_count, mistakes=False)
    return {g: float(1 - np.mean((predict(kind_dim(g)[0], ls[g], K[1], K[2]) - K[3]) ** 2) / K[3].var())
            for g in NAMES}


SEVEN = [("DFW", "DOH"), ("DFW", "ICN"), ("DFW", "MEL"), ("DOH", "ICN"), ("DOH", "MEL"),
         ("ICN", "MEL"), ("BUD", "VIE")]


def seven_flights(A, i, j, t_minutes):
    """the small proof: no flat map is within 60 minutes of these seven flights"""
    ix = {a: q for q, a in enumerate(A)}
    lookup = {(int(a), int(b)): v for a, b, v in zip(i, j, t_minutes)}
    times = {e: lookup.get((ix[e[0]], ix[e[1]]), lookup.get((ix[e[1]], ix[e[0]]))) for e in SEVEN}
    most_overhead = times["BUD", "VIE"] + 60
    low, high = 180.0, 0.0
    offset = np.linspace(-60, 60, 241)
    for x, y in (("DFW", "DOH"), ("DFW", "MEL"), ("DOH", "MEL")):      # angle at Seoul
        ta = times[tuple(sorted((x, "ICN")))]
        tb = times[tuple(sorted((y, "ICN")))]
        tc = times[x, y]
        for h in np.linspace(0, most_overhead, 106):
            a, b = np.meshgrid(ta - h + offset, tb - h + offset)
            for c, extreme in ((tc - h - 60, "low"), (tc - h + 60, "high")):
                angle = np.degrees(np.arccos(np.clip((a * a + b * b - c * c) / (2 * a * b), -1, 1)))
                if extreme == "low":
                    low = min(low, float(angle.min()))
                else:
                    high = max(high, float(angle.max()))
    airports = sorted({a for e in SEVEN for a in e})
    p = np.array([airports.index(a) for a, _ in SEVEN])
    q = np.array([airports.index(b) for _, b in SEVEN])
    target = np.array([times[e] for e in SEVEN]) / UNIT
    rng = np.random.default_rng(7)

    def smallest_worst_error(k):
        best = np.inf
        for _ in range(60):
            z = np.r_[rng.normal(size=len(airports) * k) * 4, 0.4]
            for temperature in (0.1, 0.03, 0.01, 0.003, 0.001):
                def objective(z, temperature=temperature):
                    X, h = z[:-1].reshape(-1, k), z[-1]
                    D = X[p] - X[q]
                    d = np.sqrt((D * D).sum(1) + 1e-12)
                    e = d + h - target
                    a = np.sqrt(e * e + 1e-10)
                    w = np.exp((a - a.max()) / temperature)
                    value = a.max() + temperature * np.log(w.sum())
                    g = w / w.sum() * e / a
                    G = np.zeros_like(X)
                    np.add.at(G, p, (g / d)[:, None] * D)
                    np.add.at(G, q, -(g / d)[:, None] * D)
                    return value, np.r_[G.ravel(), g.sum()]
                z = minimize(objective, z, jac=True, method="L-BFGS-B",
                             bounds=[(None, None)] * (len(z) - 1) + [(0, None)]).x
            X, h = z[:-1].reshape(-1, k), z[-1]
            worst = np.abs(np.linalg.norm(X[p] - X[q], axis=1) + h - target).max() * UNIT
            best = min(best, float(worst))
        return best

    return dict(times={"-".join(e): v for e, v in times.items()}, most_overhead=most_overhead,
                angle_low=low, angle_high=high, flat_worst=smallest_worst_error(2),
                space_worst=smallest_worst_error(3))


# ----------------------------------------------------------------------------- simulated worlds
WORLDS = ["flat", "cylinder", "space3", "sphere", "doughnut"]
TRUTH = {"flat": "2DH", "cylinder": "CH", "space3": "3DH", "sphere": "SH"}


def make_world(world, rng, n=60, m=1200, noise=12.0):
    ii, jj = np.triu_indices(n, 1)
    q = rng.choice(len(ii), m, replace=False)
    i, j = ii[q], jj[q]
    if world == "flat":
        X = rng.uniform(0, 1000, (n, 2))
        d = np.linalg.norm(X[i] - X[j], axis=1)
    elif world == "space3":
        X = rng.uniform(0, 800, (n, 3))
        d = np.linalg.norm(X[i] - X[j], axis=1)
    elif world == "sphere":
        X = rng.normal(size=(n, 3))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        d = 430 * np.arccos(np.clip((X[i] * X[j]).sum(1), -1, 1))
    else:                                    # left and right edge meet; doughnut: top and bottom too
        L = np.array([1400.0, 700.0]) if world == "cylinder" else np.array([1200.0, 1200.0])
        X = rng.uniform(0, 1, (n, 2)) * L
        e = np.abs(X[i] - X[j])
        e[:, 0] = np.minimum(e[:, 0], L[0] - e[:, 0])
        if world == "doughnut":
            e[:, 1] = np.minimum(e[:, 1], L[1] - e[:, 1])
        d = np.hypot(e[:, 0], e[:, 1])
    return i, j, 40 + d + rng.normal(size=m) * noise, X


def world_rng(world, s):
    return np.random.default_rng([WORLDS.index(world), s, 77])


def choose(n, i, j, t, known, hidden, seed, hop_count):
    """which hypothesis does each rule pick in a world made by us?"""
    t = t / UNIT
    K = make_data(n, i[known], j[known], t[known])
    H = make_data(n, i[hidden], j[hidden], t[hidden])
    ls, fewest = optimise(K, NAMES, seed, hop_count)
    flat, _ = optimise(H, ["2DH"], seed + 1, hop_count, mistakes=False, extra=ls)
    flat_hidden = rmse(predict(EUCLID, flat["2DH"], H[1], H[2]) - H[3])
    fit, err, loss, bic = {}, {}, {}, {}
    m = len(known)
    for g in NAMES:
        kind = kind_dim(g)[0]
        ek = predict(kind, ls[g], K[1], K[2]) - K[3]
        fit[g] = rmse(ek)
        err[g] = rmse(predict(kind, ls[g], H[1], H[2]) - H[3])
        miss = min(share(ek), share(predict(kind, fewest[g], K[1], K[2]) - K[3]))
        loss[g] = float(miss + penalty(vc_lower(g, n), m))
        bic[g] = float(m * np.log(np.mean(ek ** 2)) + vc_lower(g, n) * np.log(m))
    gain = {g: flat_hidden - err[g] for g in NAMES[1:]}
    top = max(gain, key=gain.get)
    picks = {"training fit": min(fit, key=fit.get), "hidden error": min(err, key=err.get),
             "BIC": min(bic, key=bic.get), "VC loss": min(loss, key=loss.get),
             "difference": top if gain[top] > 0 else "2DH"}
    return dict(picks=picks, loss=loss, err=err, flat_hidden=flat_hidden)


def world_job(world, s, hop_count):
    rng = world_rng(world, s)
    i, j, t, _ = make_world(world, rng, 60)
    p = rng.permutation(len(t))
    out = choose(60, i, j, t, p[:600], p[600:], 100 * WORLDS.index(world) + s, hop_count)
    return dict(world=world, rep=s, **out)


# ----------------------------------------------------------------------------- wind
# A route's two directions differ by a wind: (time a->b - time b->a) / 2 = -W, where W is the
# wind along the route (as a fraction of airspeed) added up over the route's length in minutes.
def along_sphere(U, r, i, j, pieces=24):
    a, b = U[i], U[j]
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    angle = np.arccos(np.clip((a * b).sum(1), -1, 1))
    phi = angle[:, None] * (np.arange(pieces) + 0.5) / pieces
    side = np.cross(normal, a)
    points = a[:, None] * np.cos(phi)[..., None] + side[:, None] * np.sin(phi)[..., None]
    return normal, r * angle, points


def along_line(X, i, j, pieces=24):
    step = X[j] - X[i]
    points = X[i][:, None] + step[:, None] * ((np.arange(pieces) + 0.5) / pieces)[None, :, None]
    return step, points


def linear_fit(F, y, known, ridge=1e-9):
    G = F[known].T @ F[known] + ridge * np.eye(F.shape[1])
    return np.linalg.solve(G, F[known].T @ y[known])


def best_nonlinear(features, y, known, starts, rng):
    """fit the shape parameters by search and the rest by linear least squares"""
    def loss(z):
        F = features(z)
        c = linear_fit(F, y, known)
        return ((y[known] - F[known] @ c) ** 2).sum()
    tries = sorted(starts, key=loss)[:4]
    fits = [minimize(loss, z, method="Nelder-Mead",
                     options=dict(maxiter=600, xatol=1e-5, fatol=1e-6)) for z in tries]
    z = min(fits, key=lambda f: f.fun).x
    return z, linear_fit(features(z), y, known)


def direction(z):
    return np.array([np.sin(z[0]) * np.cos(z[1]), np.sin(z[0]) * np.sin(z[1]), np.cos(z[0])])


def angle_starts(rng, count=200):
    return [np.array([np.arccos(rng.uniform(-1, 1)), rng.uniform(-np.pi, np.pi)]) for _ in range(count)]


def wind(n, i, j, tab, tba, known, hidden, maps, pos):
    """does each map make the wind easy to find? fitted on known routes, scored on hidden ones"""
    rng = np.random.default_rng(5)
    hd = (tab - tba) / 2
    mean = (tab + tba) / 2
    models = {}

    def score(base, half):                      # base: predicted mean time, half: predicted difference
        e2 = (mean - base) ** 2 + (hd - half) ** 2
        return dict(rmse=float(np.sqrt(e2[hidden].mean())),
                    explained=float(1 - ((hd - half)[hidden] ** 2).sum() / (hd[hidden] ** 2).sum()))

    def ridge_score(base, F):                   # one wind vector per airport; ridge chosen generously
        best = None
        for lam in 10.0 ** np.arange(0, 7.5, 0.5):
            c = linear_fit(F, -hd, known, lam)
            result = score(base, -(F @ c))
            if best is None or result["rmse"] < best["rmse"]:
                best = dict(result, ridge=float(lam))
        return best

    def per_airport(length, start_dir, end_dir, basis):
        F = np.zeros((len(i), 2 * n))
        rows = np.arange(len(i))
        for q in range(2):
            F[rows, 2 * i + q] += length / 2 * (basis[q][i] * start_dir).sum(1)
            F[rows, 2 * j + q] += length / 2 * (basis[q][j] * end_dir).sum(1)
        return F

    # ---- sphere: one axis and a cubic in the latitude about that axis (2 + 4 numbers)
    U, h, r = np.array(maps["SH"][0]), maps["SH"][1] * UNIT, maps["SH"][2] * UNIT
    normal, length, points = along_sphere(U, r, i, j)
    base = length + h
    models["sphere, no wind"] = score(base, 0 * hd)

    def zonal(z):
        a = direction(z)
        s = points @ a
        return ((normal @ a) * length)[:, None] * np.stack([(s ** q).mean(1) for q in range(4)], 1)

    z, c = best_nonlinear(zonal, -hd, known, angle_starts(rng), rng)
    half = -(zonal(z) @ c)
    models["sphere, 6"] = score(base, half)
    e1 = np.cross(U, [0.3, 0.5, 0.8])
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(U, e1)
    F = per_airport(length, np.cross(normal, U[i]), np.cross(normal, U[j]), (e1, e2))
    models["sphere, 256"] = ridge_score(base, F)

    # ---- flat map: three kinds of 6-number wind, keep the best on hidden routes
    X, h2 = np.array(maps["2DH"][0]) * UNIT, maps["2DH"][1] * UNIT
    step, pts = along_line(X, i, j)
    length2 = np.linalg.norm(step, axis=1)
    base2 = length2 + h2
    size = X.std()
    centre = X.mean(0)

    def vortex(z):                              # turning about a centre (2), cubic in the radius (4)
        rel = (pts - (centre + z * size)) / size
        radius = np.linalg.norm(rel, axis=2)
        turn = (-rel[..., 1] * step[:, None, 0] + rel[..., 0] * step[:, None, 1])
        return np.stack([(radius ** q * turn).mean(1) for q in range(4)], 1)

    def bands(z):                               # straight bands: two angles (2), cubic across (4)
        u = np.array([np.cos(z[0]), np.sin(z[0])])
        v = np.array([np.cos(z[1]), np.sin(z[1])])
        s = (pts - centre) @ v / size
        return np.stack([(s ** q).mean(1) * (step @ u) for q in range(4)], 1)

    mid = (X[i] + X[j]) / 2 - centre
    affine = np.c_[step[:, :1] * mid / size, step[:, 1:] * mid / size, step]
    z_v, c_v = best_nonlinear(vortex, -hd, known, list(rng.normal(size=(60, 2))), rng)
    z_b, c_b = best_nonlinear(bands, -hd, known, list(rng.uniform(-np.pi, np.pi, (60, 2))), rng)
    flat = {"vortex": -(vortex(z_v) @ c_v), "bands": -(bands(z_b) @ c_b),
            "linear field": -(affine @ linear_fit(affine, -hd, known))}
    scores = {k: score(base2, v) for k, v in flat.items()}
    pick = min(scores, key=lambda k: scores[k]["rmse"])
    models["flat, no wind"] = score(base2, 0 * hd)
    models["flat, 6"] = dict(scores[pick], form=pick, tried={k: v["explained"] for k, v in scores.items()})
    unit = step / length2[:, None]
    basis = (np.tile([1.0, 0.0], (n, 1)), np.tile([0.0, 1.0], (n, 1)))
    models["flat, 256"] = ridge_score(base2, per_airport(length2, unit, unit, basis))

    # ---- 3-D map: the same axis model about the centre of its best sphere, or a rigid motion
    Y, h3 = np.array(maps["3DH"][0]) * UNIT, maps["3DH"][1] * UNIT
    step3, pts3 = along_line(Y, i, j)
    base3 = np.linalg.norm(step3, axis=1) + h3
    _, _, centre3 = sphere_through(Y)
    out = pts3 - centre3
    out /= np.linalg.norm(out, axis=2, keepdims=True)

    def zonal3(z):
        a = direction(z)
        s = out @ a
        turn = (np.cross(a, out) * step3[:, None]).sum(2)
        return np.stack([(s ** q * turn).mean(1) for q in range(4)], 1)

    z3, c3 = best_nonlinear(zonal3, -hd, known, angle_starts(rng), rng)
    mid3 = (Y[i] + Y[j]) / 2 - Y.mean(0)
    rigid = np.c_[step3, np.cross(mid3, step3) / Y.std()]
    space = {"axis": -(zonal3(z3) @ c3), "rigid motion": -(rigid @ linear_fit(rigid, -hd, known))}
    scores = {k: score(base3, v) for k, v in space.items()}
    pick = min(scores, key=lambda k: scores[k]["rmse"])
    models["3D, no wind"] = score(base3, 0 * hd)
    models["3D, 6"] = dict(scores[pick], form=pick, tried={k: v["explained"] for k, v in scores.items()})

    # ---- what was found: compare with the true globe (only for this check)
    lat, lon = pos[:, 0], pos[:, 1]
    Q = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    V, _, Wt = np.linalg.svd(U.T @ Q)
    turn = V @ Wt                                # U @ turn is closest to the true positions
    a = direction(z)
    axis_error = float(np.degrees(np.arccos(min(1.0, abs((a @ turn)[2])))))
    position_error = float(np.median(np.arccos(np.clip(((U @ turn) * Q).sum(1), -1, 1))) * 6371)
    airspeed = 6371 / r * 60                     # km/h: the fitted radius is the Earth's in minutes
    latitudes = np.arange(-40, 71, 2.0)          # 98% of the route length lies between these
    profile = []
    for la in np.radians(latitudes):
        lo = np.radians(np.arange(0, 360, 5.0))
        true = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.full(len(lo), np.sin(la))]
        p = true @ turn.T
        w = np.polyval(c[::-1], p @ a)[:, None] * np.cross(a, p)
        east = np.c_[-np.sin(lo), np.cos(lo), 0 * lo]
        profile.append(float(((w @ turn) * east).sum(1).mean() * airspeed))
    return dict(models=models, axis_error=axis_error, position_error_km=position_error,
                airspeed=float(airspeed), latitudes=latitudes.tolist(), profile=profile,
                observed=hd[hidden].tolist(), predicted=half[hidden].tolist())


# ----------------------------------------------------------------------------- tables
def table(title, head, rows):
    print("\n" + title)
    print("  ".join(f"{h:>13}" for h in head))
    for row in rows:
        print("  ".join(f"{v:>13}" if isinstance(v, str) else f"{v:13.3f}" for v in row))


def accepts(w, g, strict=False):
    """condition 3 in a made-up world: lower loss than every Euclidean map and better than the best flat one.
    strict (chosen after seeing the results): also better than every Euclidean map trained on the same routes"""
    ok = w["loss"][g] < min(w["loss"][f] for f in EUCLIDEAN) and w["flat_hidden"] - w["err"][g] > 0
    return bool(ok and (not strict or w["err"][g] < min(w["err"][f] for f in EUCLIDEAN)))


def summarise(R):
    F = R["flights"]
    d = R["data"]
    print(f"\n{d['airports']} airports, {d['routes']} routes, {d['long']} longer than 10 h, "
          f"{d['shortest']:.0f} to {d['longest']:.0f} minutes; one-way times differ on "
          f"{100 * d['differ']:.0f}% of routes, median {d['median_difference']:.0f} min")
    print("VC lower bounds and ranks:", R["vc"], " Warren upper bound, flat map:", R["warren"])
    col = lambda rows, g, k: np.array([s[g][k] for s in rows])
    head = ["hypothesis", "VC dim", "miss", "miss (LS)", "miss hidden", "penalty", "loss", "loss sd",
            "rmse known", "rmse hidden", "delta flat", "delta high"]
    rows = []
    for g in NAMES:
        miss = col(F, g, "miss").mean()
        rows.append([g, str(R["vc"][g][0]), miss, col(F, g, "miss_squares").mean(),
                     col(F, g, "miss_hidden").mean(), col(F, g, "loss").mean() - miss,
                     col(F, g, "loss").mean(), col(F, g, "loss").std(), col(F, g, "rmse_known").mean(),
                     col(F, g, "rmse_hidden").mean(), col(F, g, "delta_flat").mean(),
                     col(F, g, "delta_high").mean()])
    table(f"All flights, mean of {len(F)} splits", head, rows)
    table("Old maps trained on the hidden routes: rmse (min)", EUCLIDEAN,
          [[np.mean([s["oracle"][g] for s in F]) for g in EUCLIDEAN]])
    print("\nNumber of splits (of %d) in which each condition holds" % len(F))
    best_old = np.min([col(F, g, "loss") for g in EUCLIDEAN], 0)
    for g in NAMES[1:]:
        met = (col(F, g, "loss") < best_old) & (col(F, g, "delta_flat") > 0)
        print(f"  {g}: CONDITION 3 MET in {int(met.sum())}; loss below 2DH {int((col(F, g, 'loss') < col(F, '2DH', 'loss')).sum())}, "
              f"below all of 2DH-5DH {int((col(F, g, 'loss') < best_old).sum())}, "
              f"delta flat > 0 {int((col(F, g, 'delta_flat') > 0).sum())}, "
              f"delta high > 0 {int((col(F, g, 'delta_high') > 0).sum())}; "
              f"delta flat range {col(F, g, 'delta_flat').min():.1f} to {col(F, g, 'delta_flat').max():.1f}; "
              f"loss minus 2DH {np.mean(col(F, g, 'loss') - col(F, '2DH', 'loss')):+.3f}")
    def strict(rows, g):                          # see accepts(); on real flights
        return sum(s[g]["loss"] < min(s[f]["loss"] for f in EUCLIDEAN) and s[g]["delta_flat"] > 0
                   and s[g]["rmse_hidden"] < min(s[f]["rmse_hidden"] for f in EUCLIDEAN) for s in rows)
    print("  stricter condition 3 (chosen after seeing the results): all flights",
          {g: strict(F, g) for g in NAMES[4:]}, " up to 10 h", {g: strict(R["short"], g) for g in NAMES[4:]})
    print("  SH loss below CH loss in", int((col(F, "SH", "loss") < col(F, "CH", "loss")).sum()))
    print("  overhead of SH (min):", col(F, "SH", "overhead").mean(), " radius (min):",
          col(F, "SH", "radius").mean())
    S = R["short"]
    rows = []
    best_old = np.min([col(S, g, "loss") for g in EUCLIDEAN], 0)
    for g in NAMES:
        rows.append([g, col(S, g, "miss").mean(), col(S, g, "loss").mean(), col(S, g, "rmse_hidden").mean(),
                     col(S, g, "delta_flat").mean(), col(S, g, "delta_high").mean(),
                     col(S, g, "rmse_long").mean(), col(S, g, "miss_long").mean(),
                     str(int((col(S, g, "loss") < col(S, "2DH", "loss")).sum())),
                     str(int((col(S, g, "loss") < best_old).sum())),
                     str(int((col(S, g, "delta_flat") > 0).sum()))])
    print("\nUp to 10 h, condition 3 met in (of %d):" % len(S),
          {g: int(((col(S, g, "loss") < best_old) & (col(S, g, "delta_flat") > 0)).sum()) for g in NAMES[4:]})
    table("Up to 10 h, old maps trained on the hidden short routes: rmse (min)", EUCLIDEAN,
          [[np.mean([s["oracle"][g] for s in S]) for g in EUCLIDEAN]])
    table(f"Trained on flights up to 10 h ({len(S)} splits)",
          ["hypothesis", "miss", "loss", "rmse hidden", "delta flat", "delta high", "rmse long",
           "miss long", "loss<2DH", "loss<all EH", "delta>0"], rows)
    table("Shuffled flight times: share of variance fitted on known routes", NAMES,
          [[np.mean([s[g] for s in R["shuffled"]]) for g in NAMES]])
    print("\nSeven flights:", R["seven"])
    s = col(F, "SH", "radius").mean() * np.pi / 2
    print(f"Quadrilateral: side {s / 60:.2f} h, overhead must be short by {np.sqrt(2) * s / 60:.2f} h")
    W = R["worlds"]
    for rule in ["training fit", "hidden error", "BIC", "VC loss", "difference"]:
        counts = {v: {g: sum(w["picks"][rule] == g for w in W if w["world"] == v) for g in NAMES}
                  for v in WORLDS}
        right = sum(w["picks"][rule] == TRUTH.get(w["world"]) for w in W)
        total = sum(w["world"] != "doughnut" for w in W)
        print(f"worlds / {rule}: right {right}/{total};",
              {v: {g: c for g, c in counts[v].items() if c} for v in WORLDS})
    for v in WORLDS:
        rows_ = [w for w in W if w["world"] == v]
        met = {g: sum(accepts(w, g) for w in rows_) for g in NAMES[4:]}
        harder = {g: sum(accepts(w, g, strict=True) for w in rows_) for g in NAMES[4:]}
        print(f"worlds {v}: condition 3 met by", met, " stricter:", harder, f"of {len(rows_)}")
    table("Made-up worlds: error on hidden routes (min), mean over worlds", ["world"] + NAMES,
          [[w] + [np.mean([x["err"][g] for x in W if x["world"] == w]) for g in NAMES] for w in WORLDS])
    mistakes = lambda x, g: x["loss"][g] - penalty(vc_lower(g, 60), 600)     # loss without the penalty
    print("Known routes wrong by more than 30 min: true hypothesis at most",
          f"{max(mistakes(x, TRUTH[x['world']]) for x in W if x['world'] in TRUTH):.1%};",
          "doughnut, hypothesis with the lowest loss at least",
          f"{min(mistakes(x, min(x['loss'], key=x['loss'].get)) for x in W if x['world'] == 'doughnut'):.1%}")
    over3 = [s["oracle"]["3DH"] - s["SH"]["rmse_hidden"] for s in F]
    print(f"SH against the 3-D map trained on the hidden routes: {np.mean(over3):+.2f} min")
    names = list(R["wind"][0]["models"])
    rows = [[m, np.mean([w["models"][m]["rmse"] for w in R["wind"]]),
             np.mean([w["models"][m]["explained"] for w in R["wind"]]),
             "/".join(sorted({w["models"][m].get("form", "-") for w in R["wind"]}))] for m in names]
    table("Wind, mean over splits", ["model", "rmse (min)", "explained", "form"], rows)
    print("  sphere with 6 numbers at least as accurate as with 256 in",
          sum(w["models"]["sphere, 6"]["rmse"] <= w["models"]["sphere, 256"]["rmse"] for w in R["wind"]), "splits")
    for m in ("flat, 6", "3D, 6"):
        print(f"  {m} forms tried:", {k: round(float(np.mean([w["models"][m]["tried"][k] for w in R["wind"]])), 3)
                                    for k in R["wind"][0]["models"][m]["tried"]})
    for k in ("axis_error", "position_error_km", "airspeed"):
        v = [w[k] for w in R["wind"]]
        print(f"  {k}: mean {np.mean(v):.2f}, range {min(v):.2f} to {max(v):.2f}")
    P = np.mean([w["profile"] for w in R["wind"]], 0)
    la = np.array(R["wind"][0]["latitudes"])
    print("  eastward wind (km/h) by latitude:", {int(a): round(float(v)) for a, v in zip(la, P) if a % 10 == 0})


# ----------------------------------------------------------------------------- figures
# Every draw_... function takes a matplotlib axis and plain arrays, so it can be reused on other results.
# Style: ggplot2's theme_minimal without the minor gridlines, so that most of the ink is data.
# Colours: GeoDataViz palettes of Ordnance Survey (github.com/OrdnanceSurvey/GeoDataViz-Toolkit).
# One hue per family; each also has its own marker, so the figures work without colour.
EUCLID_COLOUR = "#009ADE"                             # qualitative 3: the flat map and the maps in 3-5 dimensions
SPHERE_COLOUR = "#C40F5B"                             # sequential S3, the dark shade of the palette's pink
CYLINDER_COLOUR = "#F28522"                           # qualitative 6
WIRE_COLOUR = "#A0B1BA"                               # qualitative 7: the lines that show a shape
GRID_COLOUR, LINE_COLOUR = "#EBEBEB", "#8C8C8C"       # ggplot2's grey92; reference lines
TEXT_COLOUR, AXIS_COLOUR = "#1A1A1A", "#4D4D4D"       # labels; numbers on the axes (ggplot2's grey30)
COLOURS = {g: EUCLID_COLOUR for g in EUCLIDEAN} | {"SH": SPHERE_COLOUR, "CH": CYLINDER_COLOUR, None: AXIS_COLOUR}
MARKERS = {g: "s" for g in EUCLIDEAN} | {"SH": "o", "CH": "^", None: "D"}      # None: not on the list
LABELS = {"2DH": "flat map", "3DH": "3D space", "4DH": "4D", "5DH": "5D", "SH": "sphere", "CH": "cylinder"}
TEXT_SIZE, SMALL_SIZE = 9, 8                          # points: titles and axis labels; everything else
COLUMN, PAGE = 3.3, 7.0                               # inches: one column and the full width of the paper
CITIES = {"JFK": "New York", "LHR": "London", "NRT": "Tokyo", "SIN": "Singapore", "NBO": "Nairobi"}


def use_report_style():
    """ggplot2's theme_minimal in matplotlib: white, no frame, no ticks, pale gridlines behind the data"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("default")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": SMALL_SIZE,
        "axes.titlesize": TEXT_SIZE, "axes.labelsize": TEXT_SIZE, "legend.fontsize": SMALL_SIZE,
        "xtick.labelsize": SMALL_SIZE, "ytick.labelsize": SMALL_SIZE,
        "axes.titlelocation": "left", "axes.titlepad": 5, "axes.labelpad": 4,
        "axes.spines.left": False, "axes.spines.bottom": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID_COLOUR,
        "grid.linewidth": 0.7, "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 3,
        "ytick.major.pad": 3, "text.color": TEXT_COLOUR, "axes.titlecolor": TEXT_COLOUR,
        "axes.labelcolor": TEXT_COLOUR, "xtick.color": AXIS_COLOUR, "ytick.color": AXIS_COLOUR,
        "axes.unicode_minus": True, "pdf.fonttype": 42, "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.02, "figure.constrained_layout.h_pad": 0.02})
    return plt


def draw_measures(ax, names, loss, gain):
    """One small mark per split and hypothesis and a large open one for the mean.

    names       hypotheses; those in EUCLIDEAN are the old family
    loss, gain  arrays (splits x hypotheses): VC-inspired loss and difference in prediction error
    """
    old = np.array([g in EUCLIDEAN for g in names])
    edge = loss[:, old].mean(0).min()                 # mean loss of the best old map
    left, right = loss.min() - 0.03, loss.max() + 0.02
    bottom, top = min(gain.min(), 0) - 4, gain.max() + 17
    ax.plot([left, edge, edge], [0, 0, top], color=LINE_COLOUR, linewidth=0.8)
    ax.text(left + 0.004, top - 1, "condition 3\nmet", color=AXIS_COLOUR, va="top")
    places = {"SH": (0, -9, "center", "top"), "CH": (-8, -2, "right", "center"),
              "2DH": (10, 0, "left", "center"), "4DH": (9, 0, "left", "center")}
    for q, g in enumerate(names):
        x, y = loss[:, q].mean(), gain[:, q].mean()
        ax.scatter(x, y, s=75, color="white", edgecolor=COLOURS[g], marker=MARKERS[g], linewidth=1.3, zorder=2)
        ax.scatter(loss[:, q], gain[:, q], s=9, color=COLOURS[g], marker=MARKERS[g], alpha=0.75, linewidth=0,
                   zorder=3)
        dx, dy, side, height = places.get(g, (0, 11, "center", "bottom"))
        ax.annotate(LABELS[g], (x, y), xytext=(dx, dy), textcoords="offset points", ha=side, va=height)
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_xlabel("VC-inspired loss (lower is better)")
    ax.set_ylabel("difference in prediction\nerror (min, higher is better)")


def draw_predicted(ax, name, real, predicted, limit=10, top=None):
    """Predicted against real flight time (hours) for one hypothesis; every dot is a route."""
    top = top or 1.03 * max(real.max(), predicted.max())
    ax.plot([0, real.max()], [0, real.max()], color=TEXT_COLOUR, linewidth=0.8, zorder=3)
    ax.axvline(limit, color=LINE_COLOUR, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.scatter(real, predicted, s=4, color=COLOURS[name], marker=MARKERS[name], alpha=0.4, linewidth=0,
               rasterized=True)
    ax.set_xlim(0, 1.03 * real.max())
    ax.set_ylim(0, top)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_title(heading(name))
    ax.set_xlabel("real (hours)")


def draw_long_flights(ax, hours, curves, limit=10):
    """Mean error against real flight time for maps trained on flights of up to `limit` hours.

    hours   centres of the one-hour bins
    curves  {hypothesis: mean error in each bin}
    """
    ax.axvline(limit, color=LINE_COLOUR, linewidth=0.8, linestyle=(0, (4, 3)))
    for g, error in curves.items():
        ax.plot(hours, error, color=COLOURS[g], marker=MARKERS[g], markersize=3.5, linewidth=1.5)
        ax.annotate(LABELS[g], (hours[-1], error[-1]), xytext=(5, 0), textcoords="offset points", va="center")
    ax.set_xlim(0, hours[-1] + 0.5)
    ax.set_ylim(0, None)
    ax.set_xticks([0, 5, 10, 15])
    ax.text(limit - 0.4, 0.595 * ax.get_ylim()[1], f"trained on\nflights up to\n{limit} hours", ha="right",
            va="center", color=AXIS_COLOUR)
    ax.set_title("Mean error (min)")
    ax.set_xlabel("real (hours)")


def draw_wind_scatter(ax, observed, predicted):
    """Extra minutes flying west on each hidden route: observed and predicted."""
    low = min(observed.min(), predicted.min()) - 8
    high = max(observed.max(), predicted.max()) + 8           # every route is shown
    ax.plot([low, high], [low, high], color=TEXT_COLOUR, linewidth=0.8, zorder=3)
    ax.scatter(observed, predicted, s=5, color=SPHERE_COLOUR, alpha=0.3, linewidth=0, rasterized=True)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xticks([0, 100, 200])
    ax.set_yticks([0, 100, 200])
    ax.set_title("Extra minutes flying west")
    ax.set_xlabel("in the timetable")
    ax.set_ylabel("predicted")


def draw_wind_curve(ax, latitudes, profiles):
    """Eastward wind at each latitude; profiles is an array (splits x latitudes)."""
    ax.axvline(0, color=LINE_COLOUR, linewidth=0.8)
    ax.fill_betweenx(latitudes, profiles.min(0), profiles.max(0), color=SPHERE_COLOUR, alpha=0.2, linewidth=0)
    ax.plot(profiles.mean(0), latitudes, color=SPHERE_COLOUR, linewidth=1.8)
    ax.set_yticks([-40, -20, 0, 20, 40, 60], ["40°S", "20°S", "0°", "20°N", "40°N", "60°N"])
    ax.set_xticks([0, 50, 100])
    ax.set_title("The wind it found")
    ax.set_xlabel("eastward (km/h)")


# ---- shapes in space, drawn as seen from far away
VIEW, ABOVE = (40, 35), (-90, 90)                     # longitude and latitude of the viewer; straight from above


def seen_from(P, longitude, latitude):
    """turn points in space towards a viewer at this longitude and latitude: right, up, towards the viewer"""
    a, b = np.radians(longitude), np.radians(latitude)
    right = np.array([-np.sin(a), np.cos(a), 0])
    toward = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
    return P @ np.c_[right, np.cross(toward, right), toward]


def plane_lines(low, high, step):
    """a grid with a line at every whole step, as on graph paper"""
    x, y = (np.arange(np.ceil(a / step), np.floor(b / step) + 1) * step for a, b in zip(low, high))
    return ([np.array([[u, low[1], 0], [u, high[1], 0]]) for u in x]
            + [np.array([[low[0], v, 0], [high[0], v, 0]]) for v in y])


def box_lines(low, high, view):
    """the edges of a box, without the three that would pass in front of the airports"""
    corner = np.array(np.meshgrid(*zip(low, high), indexing="ij")).reshape(3, -1).T
    nearest = np.argmax(seen_from(corner, *view)[:, 2])
    return [np.linspace(corner[a], corner[b], 20) for a in range(8) for b in range(a)
            if (corner[a] != corner[b]).sum() == 1 and nearest not in (a, b)]


def sphere_lines(radius):
    s, out = np.linspace(-np.pi, np.pi, 181), []
    for la in np.radians(np.arange(-60, 61, 30)):
        out.append(radius * np.c_[np.cos(la) * np.cos(s), np.cos(la) * np.sin(s), 0 * s + np.sin(la)])
    for lo in np.radians(np.arange(0, 180, 30)):
        out.append(radius * np.c_[np.cos(s) * np.cos(lo), np.cos(s) * np.sin(lo), np.sin(s)])
    return out


def tube(radius, angle, height):
    return np.c_[radius * np.cos(angle), radius * np.sin(angle), height]


def tube_lines(radius, low, high):
    s = np.linspace(-np.pi, np.pi, 181)
    return ([tube(radius, s, 0 * s + z) for z in np.linspace(low, high, 7)]
            + [tube(radius, np.full(20, a), np.linspace(low, high, 20)) for a in np.radians(np.arange(0, 360, 30))])


def ring(u, v, radius, thickness):
    """points of a doughnut: u runs along the ring, v around it"""
    out = radius + thickness * np.cos(v)
    return np.c_[out * np.cos(u), out * np.sin(u), thickness * np.sin(v)]


def ring_lines(radius, thickness):
    s = np.linspace(-np.pi, np.pi, 181)
    return ([ring(s, 0 * s + v, radius, thickness) for v in np.radians(np.arange(0, 360, 45))]
            + [ring(0 * s + u, s, radius, thickness) for u in np.radians(np.arange(0, 360, 30))])


def draw_shape(ax, points, lines, name, view=VIEW, labels=None, size=10, bar=None):
    """Airports in space with the lines that show the shape; what lies further back is paler.

    points  array (airports x 3)
    lines   list of arrays (points on the line x 3)
    name    hypothesis that gives the colour and the marker; None for a shape that is not on the list
    view    longitude and latitude, in degrees, that the viewer looks from
    labels  {row of points: (text, x offset, y offset in points)}
    bar     (length, text) of a scale bar
    """
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgb
    from matplotlib.patheffects import withStroke
    P = seen_from(points, *view)
    turned = [seen_from(line, *view) for line in lines]
    every = np.concatenate([P] + turned)
    back, front = every[:, 2].min(), every[:, 2].max()

    def fade(colour, depth, most):                    # mix with white: nothing in front, `most` at the back
        away = (front - depth) / (front - back) if front - back > 1e-6 else 0 * depth
        white = most * away[:, None]
        return np.array(to_rgb(colour)) * (1 - white) + white

    for line in turned:
        pieces = np.stack([line[:-1], line[1:]], 1)
        ax.add_collection(LineCollection(pieces[:, :, :2], linewidths=0.6, zorder=1, capstyle="round",
                                         colors=fade(WIRE_COLOUR, pieces[:, :, 2].mean(1), 0.8)))
    order = np.argsort(P[:, 2])                       # the nearest airports are drawn last
    ax.scatter(P[order, 0], P[order, 1], s=size, c=fade(COLOURS[name], P[order, 2], 0.7), marker=MARKERS[name],
               edgecolor="white", linewidth=0.3, zorder=2)
    for row, (text, dx, dy) in (labels or {}).items():
        ax.scatter(*P[row, :2], s=1.8 * size, color=TEXT_COLOUR, marker=MARKERS[name], edgecolor="white",
                   linewidth=0.4, zorder=3)
        note = ax.annotate(text, P[row, :2], xytext=(dx, dy), textcoords="offset points", va="center", zorder=4,
                           ha="left" if dx > 0 else "right" if dx < 0 else "center",
                           path_effects=[withStroke(linewidth=2, foreground="white", alpha=0.85)])
        note.set_in_layout(False)                     # names may reach past the panel; do not shrink it
    low, high = every[:, :2].min(0), every[:, :2].max(0)
    if bar is not None:
        y = low[1] - 0.07 * (high[1] - low[1])
        ax.plot([low[0], low[0] + bar[0]], [y, y], color=TEXT_COLOUR, linewidth=1.2, solid_capstyle="butt")
        ax.annotate(bar[1], (low[0] + bar[0], y), xytext=(3, 0), textcoords="offset points", va="center")
    ax.axis("off")
    ax.margins(0.03)
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")


def heading(name):
    return LABELS[name][0].upper() + LABELS[name][1:]


def head(ax, title, below):
    """a title with a second, quieter line under it"""
    ax.set_title(title, pad=5 + 1.5 * SMALL_SIZE)
    ax.annotate(below, (0, 1), xytext=(0, 5), xycoords="axes fraction", textcoords="offset points",
                color=AXIS_COLOUR, va="bottom")


# ---- what each figure is made of
def turned_onto(X, target):
    """turn (and mirror) points so that they lie as close as possible to the target points"""
    V, _, Wt = np.linalg.svd(X.T @ target)
    return X @ V @ Wt


def real_maps(extra):
    """the maps of the first split in hours: {hypothesis: (airports in space, lines of the shape)}

    Flight times cannot say where north is, so every map is turned towards the real globe, only to draw it."""
    lat, lon = np.array(extra["positions"]).T
    globe = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    fitted = {g: (np.array(M[0]), M[2] * UNIT / 60) for g, M in extra["maps"].items()}
    hours = UNIT / 60
    flat = fitted["2DH"][0] * hours
    flat = turned_onto(flat - flat.mean(0), np.c_[lon - lon.mean(), lat - lat.mean()])
    space = fitted["3DH"][0] * hours
    space = turned_onto(space - sphere_through(space)[2], globe)
    U, radius = fitted["SH"]
    ball = turned_onto(U, globe) * radius
    X, around = fitted["CH"]
    angle, height = X[:, 0], (X[:, 1] - X[:, 1].mean()) * hours
    height = height * np.sign(np.corrcoef(height, lat)[0, 1])
    if abs(np.exp(1j * (angle - lon)).sum()) < abs(np.exp(1j * (-angle - lon)).sum()):
        angle = -angle
    angle = angle - np.angle(np.exp(1j * (angle - lon)).sum())
    margin = 0.7
    return {"2DH": (np.c_[flat, 0 * lat], plane_lines(flat.min(0) - margin, flat.max(0) + margin, 5)),
            "3DH": (space, box_lines(space.min(0) - margin, space.max(0) + margin, VIEW)),
            "SH": (ball, sphere_lines(radius)),
            "CH": (tube(around, angle, height), tube_lines(around, height.min() - margin, height.max() + margin))}


def simulated_maps():
    """the first of the 20 simulated worlds of each kind: {world: (airports in space, lines of the shape)}"""
    X = {w: make_world(w, world_rng(w, 0))[3] for w in WORLDS}
    turn = 2 * np.pi / 1400
    a, b = 2 * np.pi * X["doughnut"].T / 1200
    return {"flat": (np.c_[X["flat"], np.zeros(60)], plane_lines((0, 0), (1000, 1000), 200)),
            "cylinder": (tube(1 / turn, turn * X["cylinder"][:, 0], X["cylinder"][:, 1]), tube_lines(1 / turn, 0, 700)),
            "space3": (X["space3"], box_lines((0, 0, 0), (800, 800, 800), VIEW)),
            "sphere": (430 * X["sphere"], sphere_lines(430)),
            "doughnut": (ring(a, b, 1.0, 0.45), ring_lines(1.0, 0.45))}


def figure_data(airports, data, pos, maps, short_maps):
    """what the figures show beyond results.json; everything comes from the first split

    maps        maps fitted to the known routes of all lengths
    short_maps  maps fitted to the known routes of up to ten hours
    """
    n, i, j, t = data
    short = t <= 600 / UNIT
    hidden_short = np.flatnonzero(short)[split(int(short.sum()), 0)[1]]
    shown = np.r_[hidden_short, np.flatnonzero(~short)]
    hours = UNIT / 60
    predicted = {g: (predict(kind_dim(g)[0], (np.array(M[0]), M[1], M[2]), i[shown], j[shown]) * hours).tolist()
                 for g, M in short_maps.items()}
    hidden = split(len(t), 0)[1]                 # the routes of the wind figure
    turn = pos[j[hidden], 1] - pos[i[hidden], 1]
    j_is_east = np.mod(turn + np.pi, 2 * np.pi) > np.pi
    return dict(airports=airports, positions=pos.tolist(), maps=maps, predicted=predicted,
                real=(t[shown] * hours).tolist(), west=np.where(j_is_east, -1, 1).tolist())


def figure_maps(plt, R, extra):
    """the four hypotheses as maps of the real airports"""
    maps = real_maps(extra)
    row = {name: extra["airports"].index(code) for code, name in CITIES.items()}
    # where the names go: (x, y) offset in points, so that they stay off the other airports
    beside = {"2DH": {"New York": (0, 9), "London": (-7, 1), "Tokyo": (-5, 0), "Singapore": (5, 4)},
              "3DH": {"New York": (-6, 0), "London": (6, 12), "Nairobi": (-5, 0)},
              "SH": {"New York": (-6, 1), "London": (1, 12), "Tokyo": (-5, 0)},
              "CH": {"New York": (-5, 0), "London": (-7, 2), "Tokyo": (5, 1), "Singapore": (5, 0), "Nairobi": (-5, -1)}}
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 2.1), width_ratios=[1.1, 1, 1, 1])
    fig.get_layout_engine().set(wspace=0.22, rect=(0, 0, 0.95, 1))      # room for names beside the panels
    for ax, (g, (points, lines)) in zip(axes, maps.items()):
        labels = {row[c]: (c, *beside[g].get(c, (6, 1))) for c in row}
        draw_shape(ax, points, lines, g, ABOVE if g == "2DH" else VIEW, labels, bar=(5, "5 hours"))
        error = np.mean([s[g]["rmse_hidden"] for s in R["flights"]])
        head(ax, heading(g), f"error {error:.0f} min")
    return fig


def figure_measures(plt, R, extra):
    loss, gain = (np.array([[s[g][k] for g in NAMES] for s in R["flights"]]) for k in ("loss", "delta_flat"))
    fig, ax = plt.subplots(figsize=(COLUMN, 2.5))
    draw_measures(ax, NAMES, loss, gain)
    return fig


def figure_long(plt, R, extra):
    """predicted against real time for three hypotheses (first split), then the error by flight time (all splits)"""
    S, shown = R["short"], ["2DH", "SH", "CH"]
    real, predicted = np.array(extra["real"]), {g: np.array(extra["predicted"][g]) for g in shown}
    count = np.sum([s["2DH"]["error_count"] for s in S], 0)
    keep = np.flatnonzero(count >= 10 * len(S))       # bins with at least 10 routes per split
    curves = {g: np.sum([s[g]["error_sum"] for s in S], 0)[keep] / count[keep] for g in shown}
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 2.2), width_ratios=[1, 1, 1, 1.45])
    top = 1.03 * max(p.max() for p in predicted.values())
    for ax, g in zip(axes, shown):
        draw_predicted(ax, g, real, predicted[g], top=top)
        ax.tick_params(labelleft=ax is axes[0])
    axes[0].set_ylabel("predicted (hours)")
    draw_long_flights(axes[3], keep + 0.5, curves)
    return fig


def figure_worlds(plt, R, extra):
    """the five simulated worlds and the hypothesis that the VC-inspired loss picks most often in each"""
    fig, axes = plt.subplots(1, 5, figsize=(PAGE, 1.85), width_ratios=[1, 0.95, 1, 1, 1.3])
    for ax, (world, (points, lines)) in zip(axes, simulated_maps().items()):
        draw_shape(ax, points, lines, TRUTH.get(world), ABOVE if world == "flat" else VIEW)
        picks = [w["picks"]["VC loss"] for w in R["worlds"] if w["world"] == world]
        pick = max(set(picks), key=picks.count)
        head(ax, heading(TRUTH[world]) if world in TRUTH else "Doughnut (not on the list)",
             f"picked: {LABELS[pick]} {picks.count(pick)}/{len(picks)}")
    return fig


def figure_wind(plt, R, extra):
    W = R["wind"]
    west = 2 * np.array(extra["west"])                # results.json has half the difference, in route order
    fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN, 2.1), width_ratios=[1.2, 1])
    draw_wind_scatter(left, west * np.array(W[0]["observed"]), west * np.array(W[0]["predicted"]))
    draw_wind_curve(right, np.array(W[0]["latitudes"]), np.array([w["profile"] for w in W]))
    return fig


FIGURES = {"fig_maps": figure_maps, "fig_measures": figure_measures, "fig_long": figure_long,
           "fig_worlds": figure_worlds, "fig_wind": figure_wind}


def make_plots(R, extra, out, check=None):
    """draw and save the figures at their size in the paper; check(figure, path) is called on each saved figure"""
    plt = use_report_style()
    for name, draw in FIGURES.items():
        fig = draw(plt, R, extra)
        fig.savefig(out / f"{name}.pdf", dpi=600)
        fig.savefig(out / f"{name}.png", dpi=300)
        if check is not None:
            check(fig, out / f"{name}.png")
        plt.close(fig)


# ----------------------------------------------------------------------------- main
def run(job):
    return job[0], job[1](*job[2])


def refit_first_split(R, airports, data, pos, hop_count):
    """fit the first split again to get the maps that results.json does not hold, and compare its errors"""
    with Pool(2) as pool:
        long_run = pool.apply_async(flights_job, (data, 0, hop_count))
        short_run = pool.apply_async(short_flights_job, (data, 0, hop_count))
        (all_flights, maps), (short, short_maps) = long_run.get(), short_run.get()
    print("error on hidden routes, first split (min): results.json, this refit")
    for title, new, old in (("all flights", all_flights, R["flights"][0]), ("up to 10 h", short, R["short"][0])):
        print(f"  {title}:", {g: (round(old[g]["rmse_hidden"], 1), round(new[g]["rmse_hidden"], 1)) for g in DRAWN})
    return figure_data(airports, data, pos, maps, short_maps)


def main():
    flags = {"--quick", "--figure-data"} & set(sys.argv)
    args = [a for a in sys.argv[1:] if a not in flags]
    quick = "--quick" in flags
    if args[0] == "--plots":
        out = Path(args[1])
        R = json.load(open(out / "results.json"))
        summarise(R)
        if not (out / "figure_data.json").exists():
            sys.exit("\nThe figures also need figure_data.json: run once with --figure-data (see the top of this file).")
        make_plots(R, json.load(open(out / "figure_data.json")), out)
        return
    path, out = args[0], Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    splits, reps = (2, 2) if quick else (10, 20)
    hop_count, world_hops = (5, 3) if quick else (100, 30)
    A, i, j, tab, tba, pos = load(path)
    n = len(A)
    mean = (tab + tba) / 2
    data = (n, i, j, mean / UNIT)
    if "--figure-data" in flags:
        R = json.load(open(out / "results.json"))
        extra = refit_first_split(R, A, data, pos, hop_count)
        (out / "figure_data.json").write_text(json.dumps(extra))
        make_plots(R, extra, out)
        return
    diff = np.abs(tab - tba)
    R = dict(data=dict(airports=n, routes=len(mean), long=int((mean > 600).sum()),
                       shortest=float(mean.min()), longest=float(mean.max()),
                       differ=float((diff > 0).mean()), median_difference=float(np.median(diff))),
             vc={g: [vc_lower(g, n), vc_rank(g, n, i, j)] for g in NAMES},
             warren=warren_bound(vc_lower("2DH", n)),
             seven=seven_flights(A, i, j, mean))
    print("data and proofs done", R["vc"], R["seven"], flush=True)
    jobs = [("flights", flights_job, (data, s, hop_count)) for s in range(splits)]
    jobs += [("short", short_flights_job, (data, s, hop_count)) for s in range(splits)]
    jobs += [("shuffled", shuffled_job, (data, s, hop_count)) for s in range(1 if quick else 3)]
    jobs += [("worlds", world_job, (w, s, world_hops)) for w in WORLDS for s in range(reps)]
    for name in ("flights", "short", "shuffled", "worlds"):
        R[name] = []
    maps, short_maps = [], []
    with Pool(2) as pool:
        for count, (name, result) in enumerate(pool.imap(run, jobs), 1):
            if name == "flights":
                maps.append(result[1])
                result = result[0]
            elif name == "short":
                short_maps.append(result[1])
                result = result[0]
            R[name].append(result)
            (out / "results.json").write_text(json.dumps(R))
            (out / "maps.json").write_text(json.dumps(maps))
            print(f"{count}/{len(jobs)} {name} done", flush=True)
    R["wind"] = [wind(n, i, j, tab, tba, *split(len(mean), s), maps[s], pos) for s in range(splits)]
    (out / "results.json").write_text(json.dumps(R))
    extra = figure_data(A, data, pos, maps[0], short_maps[0])
    (out / "figure_data.json").write_text(json.dumps(extra))
    summarise(R)
    make_plots(R, extra, out)


if __name__ == "__main__":
    main()
