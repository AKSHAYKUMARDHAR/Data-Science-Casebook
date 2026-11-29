"""The four planners, the official score and the delivery-window simulation, exactly as fixed in PRD.md.

A route is an array of stop numbers that starts at the station. It returns to the station at the end. Stops
are numbered in alphabetical order of their IDs, so taking the first minimum follows the PRD's tie rule.
"""
import numpy as np
from numba import njit

MAX_RUN, MIN_SAVING, MAX_STEPS, ZONE_PENALTY, GAP = 30, 1e-3, 5000, 1e6, 1000.0


@njit(nogil=True, cache=True)
def nearest(C, station, zone, by_zone):
    """A (by_zone=False) and C (by_zone=True). zone is -1 for the station."""
    n = C.shape[0]
    tour = np.empty(n, np.int64)
    seen = np.zeros(n, np.bool_)
    tour[0] = station
    seen[station] = True
    cur = station
    for pos in range(1, n):
        best = -1
        if by_zone and cur != station:
            for s in range(n):
                if not seen[s] and zone[s] == zone[cur] and (best < 0 or C[cur, s] < C[cur, best]):
                    best = s
        if best < 0:
            for s in range(n):
                if not seen[s] and (best < 0 or C[cur, s] < C[cur, best]):
                    best = s
        tour[pos] = best
        seen[best] = True
        cur = best
    return tour


@njit(nogil=True, cache=True)
def cost(tour, C):
    total = 0.0
    n = len(tour)
    for t in range(n):
        total += C[tour[t], tour[(t + 1) % n]]
    return total


@njit(nogil=True, cache=True)
def best_move(tour, C, max_run):
    """Best move: (saving as a negative number, kind, i, j, k). kind 1 = move run, 2 = reverse run, 0 = none."""
    n = len(tour)
    fwd = np.zeros(n)
    rev = np.zeros(n)
    for t in range(1, n):
        fwd[t] = fwd[t - 1] + C[tour[t - 1], tour[t]]
        rev[t] = rev[t - 1] + C[tour[t], tour[t - 1]]
    best, kind, bi, bj, bk = 0.0, 0, 0, 0, 0
    for i in range(1, n):
        p, si = tour[i - 1], tour[i]
        for j in range(i, min(i + max_run, n)):
            sj, q = tour[j], tour[(j + 1) % n]
            removed = C[p, q] - C[p, si] - C[sj, q]
            for k in range(n):
                if i - 1 <= k <= j:
                    continue
                a, b = tour[k], tour[(k + 1) % n]
                d = removed + C[a, si] + C[sj, b] - C[a, b]
                if d < best:
                    best, kind, bi, bj, bk = d, 1, i, j, k
    for i in range(1, n - 1):
        p, si = tour[i - 1], tour[i]
        for j in range(i + 1, n):
            sj, q = tour[j], tour[(j + 1) % n]
            d = C[p, sj] + C[si, q] - C[p, si] - C[sj, q] + (rev[j] - rev[i]) - (fwd[j] - fwd[i])
            if d < best:
                best, kind, bi, bj, bk = d, 2, i, j, 0
    return best, kind, bi, bj, bk


@njit(nogil=True, cache=True)
def apply_move(tour, kind, i, j, k):
    n = len(tour)
    out = np.empty(n, np.int64)
    if kind == 2:
        out[:] = tour
        for t in range(j - i + 1):
            out[i + t] = tour[j - t]
        return out
    pos = 0
    for t in range(n):
        if i <= t <= j:
            continue
        out[pos] = tour[t]
        pos += 1
        if t == k:
            for r in range(i, j + 1):
                out[pos] = tour[r]
                pos += 1
    return out


@njit(nogil=True, cache=True)
def search(tour, C, max_run=MAX_RUN, min_saving=MIN_SAVING, max_steps=MAX_STEPS):
    """Apply the best move until none saves more than min_saving. Returns (route, steps, hit the step limit)."""
    steps = 0
    while True:
        d, kind, i, j, k = best_move(tour, C, max_run)
        if kind == 0 or d >= -min_saving:
            return tour, steps, False
        if steps >= max_steps:
            return tour, steps, True
        tour = apply_move(tour, kind, i, j, k)
        steps += 1


def fill_zones(C, station, zone):
    """Stops with no zone (-2) take the zone of the quickest-to-reach stop that has a zone ID."""
    out = zone.copy()
    known = np.flatnonzero(zone >= 0)
    for s in np.flatnonzero(zone == -2):
        out[s] = zone[known[np.argmin(C[s, known])]] if len(known) else 0
    out[station] = -1
    return out


def with_zone_penalty(C, station, zone):
    n = len(zone)
    drop = np.arange(n) != station
    return C + ZONE_PENALTY * ((zone[:, None] != zone[None, :]) & drop[:, None] & drop[None, :])


def plan_all(C, station, zone):
    """Return {planner: route} and {planner: (steps, hit the step limit)}. Uses travel times and zones only."""
    C = np.ascontiguousarray(C, dtype=np.float64)
    zone = fill_zones(C, station, zone)
    a = nearest(C, station, zone, False)
    c = nearest(C, station, zone, True)
    b, b_steps, b_cap = search(a, C)
    d, d_steps, d_cap = search(c, np.ascontiguousarray(with_zone_penalty(C, station, zone)))
    return {"A": a, "B": b, "C": c, "D": d}, {"B": (b_steps, b_cap), "D": (d_steps, d_cap)}


# ---------------- official score (MIT-CAVE/rc-cli scoring/score.py, commit f0e9601, MIT licence) ----------------
def normalise(C):
    z = (C - C.mean()) / C.std()
    return np.ascontiguousarray(z - z.min())


@njit(nogil=True, cache=True)
def _erp(actual, sub, M, g):
    """Same recurrence and tie order as the official erp_per_edit_helper, filled in from the end of each route."""
    m, n = len(actual), len(sub)
    nd, nc = np.empty(n + 1), np.empty(n + 1, np.int64)
    cd, cc = np.empty(n + 1), np.empty(n + 1, np.int64)
    for j in range(n + 1):
        nd[j], nc[j] = g * (n - j), n - j
    for i in range(m - 1, -1, -1):
        cd[n], cc[n] = g * (m - i), m - i
        for j in range(n - 1, -1, -1):
            o1, o2, o3 = nd[j + 1] + M[actual[i], sub[j]], nd[j] + g, cd[j + 1] + g
            d = min(o1, o2, o3)
            cd[j] = d
            if d == o1:
                cc[j] = nc[j + 1] + (0 if actual[i] == sub[j] else 1)
            elif d == o2:
                cc[j] = nc[j] + 1
            else:
                cc[j] = cc[j + 1] + 1
        nd[:], nc[:] = cd, cc
    return nd[0], nc[0]


def official_score(actual, sub, M):
    """actual and sub start at the station. M is normalise(travel times)."""
    actual, sub = np.asarray(actual, dtype=np.int64), np.asarray(sub, dtype=np.int64)
    assert actual[0] == sub[0] and len(actual) == len(sub) and set(actual.tolist()) == set(sub.tolist())
    place = np.empty(len(actual), np.int64)
    place[actual[1:]] = np.arange(len(actual) - 1)
    p = place[sub[1:]]
    n = len(p)
    seq_dev = 2 / (n * (n - 1)) * np.sum(np.abs(np.diff(p)) - 1)
    total, edits = _erp(np.append(actual, actual[0]), np.append(sub, sub[0]), M, GAP)
    return float(seq_dev * (total / edits if edits else 0.0))


@njit(nogil=True, cache=True)
def simulate(tour, C, service, start, end):
    """Times are seconds after departure; NaN means no limit. Returns (late stops, waiting seconds)."""
    t, waited, late = 0.0, 0.0, 0
    for pos in range(1, len(tour)):
        s = tour[pos]
        t += C[tour[pos - 1], s]
        if not np.isnan(start[s]) and t < start[s]:
            waited += start[s] - t
            t = start[s]
        if not np.isnan(end[s]) and t > end[s]:
            late += 1
        t += service[s]
    return late, waited
