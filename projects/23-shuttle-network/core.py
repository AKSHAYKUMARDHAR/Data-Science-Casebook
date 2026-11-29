"""Shuttle lines, networks and tests. See PRD.md. Nothing in this file reads or writes any files.

Zones are numbered as in TLC's list. T[a, b] is the direct time from zone a to zone b in minutes, or infinity if
there isn't one. D[a, b] is the average number of counted trips per morning.
"""
import numpy as np
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, identity, vstack

DWELL = 1.5            # minutes at each stop between the first and last
MAX_LINE = 60.0        # minutes
MAX_STOPS = 6
DEPARTURES = 9         # every 20 minutes from 07:00 to 09:40
SEATS = 14
N_START = 500          # starting pairs with the most trips, plus the same number with the most per vehicle-hour
HALF_FULL = 0.5
MIN_GAIN, MAX_CHANGE, MAX_CONVERSION = 0.05, 0.10, 0.10  # tests 1, 2 and 3
EPS = 1e-9             # so that rounding errors don't decide ties or limits
BUDGET_EPS = 1e-4      # vehicle-hours (0.36 seconds), because the solver isn't exact


# ---------------- one line ----------------
def line_minutes(line, T):
    return float(sum(T[a, b] for a, b in zip(line, line[1:])) + DWELL * (len(line) - 2))


def vehicle_hours(minutes):
    """Each departure goes out and comes back empty."""
    return DEPARTURES * 2 * minutes / 60


def served(line, T, detour):
    """Every pair the line reaches: {(from zone, to zone): (ride minutes, position of first stop, of last stop)}."""
    out = {}
    for i in range(len(line) - 1):
        ride = 0.0
        for j in range(i + 1, len(line)):
            ride += T[line[j - 1], line[j]] + (DWELL if j > i + 1 else 0.0)
            direct = T[line[i], line[j]]
            if np.isfinite(direct) and ride <= detour * direct + EPS:
                out[line[i], line[j]] = (float(ride), i, j)
    return out


def follows_rules(line, T):
    return (2 <= len(line) <= MAX_STOPS and len(set(line)) == len(line)
            and all(np.isfinite(T[a, b]) for a, b in zip(line, line[1:]))
            and line_minutes(line, T) <= MAX_LINE + EPS)


# ---------------- possible lines ----------------
@njit
def fast_score(line, T, D, detour):
    """Line time and reachable trips. The time is infinite if two zones in a row have no direct time."""
    n = len(line)
    total = np.zeros(n)  # minutes from the first stop, without time spent at stops
    for k in range(1, n):
        total[k] = total[k - 1] + T[line[k - 1], line[k]]
        if not np.isfinite(total[k]):
            return np.inf, 0.0
    trips = 0.0
    for i in range(n - 1):
        for j in range(i + 1, n):
            direct = T[line[i], line[j]]
            ride = total[j] - total[i] + DWELL * (j - i - 1)
            if np.isfinite(direct) and ride <= detour * direct + EPS:
                trips += D[line[i], line[j]]
    return total[n - 1] + DWELL * (n - 2), trips


@njit
def fast_best_addition(line, T, D, detour, by_rate):
    """The best zone to add and where. Zones and places are tried in order, so ties keep the earlier one."""
    n = len(line)
    best, best_zone, best_place = -1.0, -1, -1
    new = np.empty(n + 1, np.int64)
    for zone in range(T.shape[0]):
        if np.any(line == zone):
            continue
        for place in range(n + 1):
            new[:place] = line[:place]
            new[place] = zone
            new[place + 1:] = line[place:]
            minutes, trips = fast_score(new, T, D, detour)
            if minutes > MAX_LINE + EPS:
                continue
            value = trips / (DEPARTURES * 2 * minutes / 60) if by_rate else trips
            if value > best + EPS:
                best, best_zone, best_place = value, zone, place
    return best_zone, best_place


def start_pairs(T, D, n=N_START):
    a, b = np.nonzero((D > 0) & (T <= MAX_LINE + EPS))  # in order of pickup zone, then drop-off zone
    trips = D[a, b]
    rate = trips / vehicle_hours(T[a, b])
    chosen = set(np.lexsort((b, a, -trips))[:n]) | set(np.lexsort((b, a, -rate))[:n])
    return sorted((int(a[i]), int(b[i])) for i in chosen)


def grow(start, T, D, detour, by_rate):
    """Every version of the line, from the starting pair up to six zones."""
    line, versions = list(start), [tuple(start)]
    while len(line) < MAX_STOPS:
        zone, place = fast_best_addition(np.array(line, np.int64), T, D, detour, by_rate)
        if zone < 0:
            break
        line.insert(int(place), int(zone))
        versions.append(tuple(line))
    return versions


def possible_lines(T, D, detour, n_start=N_START):
    lines = {v for s in start_pairs(T, D, n_start) for by_rate in (True, False) for v in grow(s, T, D, detour, by_rate)}
    return sorted(lines, key=lambda line: (len(line), line))


# ---------------- networks ----------------
def reached_pairs(lines, T, detour):
    """Pairs reached by at least one line. Each pair is listed once."""
    return sorted({pair for line in lines for pair in served(line, T, detour)})


def planned_reach(lines, T, D, detour):
    return float(sum(D[pair] for pair in reached_pairs(lines, T, detour)))


def network_cost(lines, T):
    return float(sum(vehicle_hours(line_minutes(line, T)) for line in lines))


def make_table(lines, T, D, detour):
    """A[i, p] is 1 if line i reaches pair p. Also each pair's trips and each line's vehicle-hours."""
    ids, rows, cols = {}, [], []
    for i, line in enumerate(lines):
        for pair in served(line, T, detour):
            if D[pair] > 0:
                rows.append(i)
                cols.append(ids.setdefault(pair, len(ids)))
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(lines), len(ids)))
    trips = np.array([D[pair] for pair in ids])
    cost = np.array([vehicle_hours(line_minutes(line, T)) for line in lines])
    return A, trips, cost


def greedy(A, trips, cost, budget):
    """Keep adding the line with the most newly reached trips per vehicle-hour that still fits."""
    not_reached, left, available, chosen = trips.copy(), budget, np.ones(len(cost), bool), []
    while True:
        gain = A @ not_reached
        fits = available & (cost <= left + EPS) & (gain > EPS)
        if not fits.any():
            return sorted(chosen)
        rate = np.where(fits, gain / cost, -1.0)
        i = int(np.flatnonzero(rate >= rate.max() - EPS)[0])
        chosen.append(i)
        available[i] = False
        left -= cost[i]
        not_reached[A[[i]].indices] = 0.0


def optimise(A, trips, cost, budget, seconds, gap=0.01):
    """Choose the lines that reach the most trips within the budget. Returns (lines, final gap, message).

    x[i] = 1 if line i is chosen. y[p] counts pair p's trips, but only if a chosen line reaches that pair.
    The line list is None if the solver doesn't find any network in time.
    """
    n, m = A.shape
    only_if_reached = hstack([-A.T, identity(m)])
    within_budget = hstack([csr_matrix(cost.reshape(1, -1)), csr_matrix((1, m))])
    result = milp(np.r_[np.zeros(n), -trips],
                  integrality=np.r_[np.ones(n), np.zeros(m)],
                  bounds=Bounds(0, 1),
                  constraints=LinearConstraint(vstack([only_if_reached, within_budget]).tocsc(),
                                               -np.inf, np.r_[np.zeros(m), budget]),
                  options={"time_limit": seconds, "mip_rel_gap": gap})
    if result.x is None:
        return None, None, str(result.message)
    chosen = [int(i) for i in np.flatnonzero(result.x[:n] > 0.5)]
    if cost[chosen].sum() > budget + BUDGET_EPS:
        raise ValueError("the solver's network is over the budget")
    return chosen, float(result.mip_gap), str(result.message)


def pick_optimised(planned):
    """Use the solver's network, unless greedy or direct reaches more planning trips."""
    best_simple = "greedy" if planned["greedy"] >= planned["direct"] - EPS else "direct"
    if planned["solver"] is not None and planned["solver"] >= planned[best_simple] - EPS:
        return "solver"
    return best_simple


def build_networks(T, D, detour, budget, seconds):
    lines = possible_lines(T, D, detour)
    A, trips, cost = make_table(lines, T, D, detour)
    two = np.array([i for i, line in enumerate(lines) if len(line) == 2])
    d_chosen, d_gap, d_message = optimise(A[two], trips, cost[two], budget, seconds)
    if d_chosen is None:
        raise ValueError("the solver didn't find a direct network in time")
    s_chosen, s_gap, s_message = optimise(A, trips, cost, budget, seconds)
    networks = {"direct": [lines[two[i]] for i in d_chosen],
                "greedy": [lines[i] for i in greedy(A, trips, cost, budget)],
                "solver": None if s_chosen is None else [lines[i] for i in s_chosen]}
    planned = {k: None if v is None else planned_reach(v, T, D, detour) for k, v in networks.items()}
    source = pick_optimised(planned)
    out = {"detour": detour, "budget": budget, "possible_lines": len(lines), "pairs_reached_by_any_line": len(trips),
           "optimised_network_comes_from": source,
           "solver": {"direct_gap": d_gap, "direct_message": d_message, "direct_planned_reach": planned["direct"],
                      "full_gap": s_gap, "full_message": s_message, "full_planned_reach": planned["solver"]},
           "networks": {}}
    for name, key in (("direct", "direct"), ("greedy", "greedy"), ("optimised", source)):
        out["networks"][name] = {"lines": [list(line) for line in networks[key]],
                                 "vehicle_hours": network_cost(networks[key], T),
                                 "planned_reach": planned[key]}
    return out


# ---------------- how full the shuttles would be ----------------
def assign_pairs(lines, T, detour):
    """Each reached pair uses the line with the shortest ride. Ties go to the line listed first."""
    best = {}
    for i, line in enumerate(lines):
        for pair, (ride, first, last) in served(line, T, detour).items():
            if pair not in best or ride < best[pair][0] - EPS:
                best[pair] = (ride, i, first, last)
    return best


def trips_on_board(lines, T, detour, counts):
    """Trips on board between each two stops in a row: [morning, part of a line, departure]. Also its minutes.

    counts[a, b] holds the trips from zone a to zone b as [morning, departure].
    """
    starts = np.cumsum([0] + [len(line) - 1 for line in lines])
    minutes = np.array([T[a, b] for line in lines for a, b in zip(line, line[1:])])
    mornings, departures = counts.shape[2:]
    load = np.zeros((mornings, int(starts[-1]), departures))
    for pair, (_, i, first, last) in assign_pairs(lines, T, detour).items():
        load[:, starts[i] + first:starts[i] + last, :] += counts[pair][:, None, :]
    return load, minutes


def how_full(load, minutes, conversion):
    """Filled seat-minutes divided by all seat-minutes, on the trips out."""
    filled = np.minimum(SEATS, conversion * load).sum(axis=(0, 2)) @ minutes
    return float(filled / (SEATS * load.shape[0] * load.shape[2] * minutes.sum()))


def needed_conversion(load, minutes):
    """The smallest share of trips that makes the seats half full, or None if even 100% isn't enough."""
    if how_full(load, minutes, 1.0) < HALF_FULL:
        return None
    low, high = 0.0, 1.0
    for _ in range(50):
        middle = (low + high) / 2
        if how_full(load, minutes, middle) >= HALF_FULL:
            high = middle
        else:
            low = middle
    return high


# ---------------- tests ----------------
def reach_by_morning(lines, T, detour, counts):
    """Reachable trips on each morning."""
    return sum((counts[pair].sum(axis=1) for pair in reached_pairs(lines, T, detour)), np.zeros(counts.shape[2]))


def gain_over_simple(optimised, direct, greedy_):
    return optimised.mean() / max(direct.mean(), greedy_.mean()) - 1


def resample(values, n, reps=2000, seed=42):
    """90% interval from resampling n whole mornings. values(mornings) returns the result for those mornings."""
    rng = np.random.default_rng(seed)
    low, high = np.quantile([values(rng.integers(0, n, n)) for _ in range(reps)], [0.05, 0.95])
    return [float(low), float(high)]


def test_1(optimised, direct, greedy_):
    """Is the optimiser worth it? Each input is the reach on each test morning."""
    def values(m):
        return gain_over_simple(optimised[m], direct[m], greedy_[m])
    gain, ci = float(gain_over_simple(optimised, direct, greedy_)), resample(values, len(optimised))
    return {"gain": gain, "ci90": ci, "passed": bool(gain >= MIN_GAIN - EPS and ci[0] > EPS)}


def network_to_test(test_1_passed, planned):
    """Tests 2 and 3 use this network. It depends only on test 1 and the planning data."""
    if test_1_passed:
        return "optimised"
    return "greedy" if planned["greedy"] > planned["direct"] + EPS else "direct"


def test_2(planned, by_morning):
    """Does the plan hold up? The interval is reported but doesn't affect the result."""
    def values(m):
        return by_morning[m].mean() / planned - 1
    change = float(by_morning.mean() / planned - 1)
    return {"change": change, "ci90": resample(values, len(by_morning)), "passed": bool(abs(change) <= MAX_CHANGE + EPS)}


def test_3(needed):
    """Would a realistic share of riders be enough?"""
    return {"needed_conversion": "not possible" if needed is None else needed,
            "passed": bool(needed is not None and needed <= MAX_CONVERSION + EPS)}
