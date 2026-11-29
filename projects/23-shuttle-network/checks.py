"""Checks on made-up data (1 to 4 in PRD.md). No real data is used here.

The slow_ functions are separate, simpler versions of the fast code in core.py. They don't call it.
"""
from itertools import combinations

import numpy as np

import core


def city(size, times):
    """A city with no direct times except the ones given."""
    T = np.full((size, size), np.inf)
    for (a, b), minutes in times.items():
        T[a, b] = minutes
    return T


def trips(size, counts):
    D = np.zeros((size, size))
    for (a, b), n in counts.items():
        D[a, b] = n
    return D


# ---------------- 1. examples worked out by hand ----------------
def hand_examples():
    T = city(5, {(1, 2): 10, (2, 3): 10, (1, 3): 15, (3, 4): 10})
    D = trips(5, {(1, 2): 5, (2, 3): 4, (1, 3): 3, (2, 4): 7})
    at_limit, too_slow = T.copy(), T.copy()
    at_limit[1, 3], too_slow[1, 3] = 21.5 / 1.5, 14.0
    steady = np.full(20, 100.0)
    one_big_morning = steady.copy()
    one_big_morning[0] = 240.0  # 7% more on average, but only because of one morning

    counts = np.zeros((5, 5, 1, 9))
    counts[1, 3, 0, :] = 14
    load, minutes = core.trips_on_board([(1, 2, 3), (1, 3)], T, 1.5, counts)
    shared_load, _ = core.trips_on_board([(1, 2), (1, 2, 3)], T, 1.5, counts)

    def one_part(*on_board):
        return np.array(on_board, float).reshape(1, 1, -1)

    ten = np.array([10.0])
    starts = core.start_pairs(city(5, {(1, 2): 10, (2, 3): 50, (3, 4): 61, (4, 1): 20}),
                              trips(5, {(1, 2): 5, (2, 3): 20, (3, 4): 99, (4, 1): 5}), n=1)
    return {
        "line time with one stop on the way": abs(core.line_minutes((1, 2, 3), T) - 21.5) < 1e-9,
        "line time with two stops on the way": abs(core.line_minutes((1, 2, 3, 4), T) - 33.0) < 1e-9,
        "vehicle-hours for a 21.5-minute line": abs(core.vehicle_hours(21.5) - 6.45) < 1e-9,
        "a ride within the detour limit is reachable": core.served((1, 2, 3), T, 1.5)[1, 3] == (21.5, 0, 2),
        "a ride exactly at the limit is reachable": (1, 3) in core.served((1, 2, 3), at_limit, 1.5),
        "a ride over the limit isn't reachable": (1, 3) not in core.served((1, 2, 3), too_slow, 1.5),
        "a pair with no direct time isn't reachable": (2, 4) not in core.served((1, 2, 3, 4), T, 1.5),
        "trips in the opposite direction aren't reachable": (3, 1) not in core.served((1, 2, 3), T, 1.5),
        "a line needs a direct time between each two stops in a row": not core.follows_rules((1, 4), T),
        "a line can't visit a zone twice": not core.follows_rules((1, 2, 3, 2), T),
        "a trip reached by two lines counts once": core.planned_reach([(1, 2), (1, 2, 3)], T, D, 1.5) == 12.0,
        "starting pairs: most trips, most per vehicle-hour, 60-minute limit": starts == [(1, 2), (2, 3)],
        "a pair uses the line with the shortest ride": core.assign_pairs([(1, 2, 3), (1, 3)], T, 1.5)[1, 3][1] == 1,
        "if rides are equally short, the first line is used": core.assign_pairs([(1, 2), (1, 2, 3)], T, 1.5)[1, 2][1] == 0,
        "trips are only on board the line they use": load[0, :, 0].tolist() == [0, 0, 14] and minutes.tolist() == [10, 10, 15],
        "trips stay on board through each stop": shared_load[0, :, 0].tolist() == [0, 14, 14],
        "reach on each morning": core.reach_by_morning([(1, 3)], T, 1.5, counts).tolist() == [126],
        "28 trips per departure need 25% to switch": abs(core.needed_conversion(one_part(*[28] * 9), ten) - 0.25) < 1e-9,
        "14 seats is the limit on a full shuttle": abs(core.needed_conversion(one_part(140, 14), ten) - 14 / 154) < 1e-9,
        "5 trips per departure can't fill half the seats": core.needed_conversion(one_part(*[5] * 9), ten) is None,
        "longer parts of a line count for more": abs(core.how_full(np.array([[[14.0], [0.0]]]), np.array([10.0, 30.0]), 1.0) - 0.25) < 1e-9,
        "test 1 passes at exactly 5%": core.test_1(steady * 1.05, steady * 0.9, steady)["passed"],
        "test 1 fails at 4.9%": not core.test_1(steady * 1.049, steady * 0.9, steady)["passed"],
        "test 1 uses the better simple network": abs(core.test_1(steady * 1.1, steady, steady * 1.04)["gain"] - (1.1 / 1.04 - 1)) < 1e-9,
        "test 1 fails if the interval includes zero": not core.test_1(one_big_morning, steady, steady)["passed"],
        "tests 2 and 3 use the optimised network if test 1 passes": core.network_to_test(True, {"greedy": 9, "direct": 9}) == "optimised",
        "if test 1 fails, they use the simple network with more planned trips": core.network_to_test(False, {"greedy": 10, "direct": 9}) == "greedy",
        "if those tie, they use direct": core.network_to_test(False, {"greedy": 9, "direct": 9}) == "direct",
        "test 2 passes at exactly 10% either way": core.test_2(100, steady * 1.1)["passed"] and core.test_2(100, steady * 0.9)["passed"],
        "test 2 fails at 11%": not core.test_2(100, steady * 1.11)["passed"],
        "test 3 passes at exactly 10%": core.test_3(0.1)["passed"],
        "test 3 fails at 10.1% or if it isn't possible": not core.test_3(0.101)["passed"] and not core.test_3(None)["passed"],
        "the solver's network is used if it ties": core.pick_optimised({"solver": 10, "greedy": 10, "direct": 9}) == "solver",
        "a better simple network replaces the solver's": core.pick_optimised({"solver": 10, "greedy": 11, "direct": 9}) == "greedy",
        "a simple network is used if the solver finds nothing": core.pick_optimised({"solver": None, "greedy": 8, "direct": 9}) == "direct",
    }


# ---------------- 2. fast code against simple code ----------------
def slow_score(line, T, D, detour):
    """Line time and reachable trips, adding up each ride separately."""
    pairs_in_a_row = [(line[k], line[k + 1]) for k in range(len(line) - 1)]
    if any(T[p] == np.inf for p in pairs_in_a_row):
        return np.inf, 0.0
    reached = 0.0
    for i, j in combinations(range(len(line)), 2):
        ride = sum(T[p] for p in pairs_in_a_row[i:j]) + 1.5 * (j - i - 1)
        if T[line[i], line[j]] < np.inf and ride <= detour * T[line[i], line[j]] + 1e-9:
            reached += D[line[i], line[j]]
    return sum(T[p] for p in pairs_in_a_row) + 1.5 * (len(line) - 2), reached


def slow_best_addition(line, T, D, detour, by_rate):
    best = None
    for zone in range(len(T)):
        for place in range(len(line) + 1):
            new = tuple(line[:place]) + (zone,) + tuple(line[place:])
            if len(set(new)) < len(new):
                continue
            minutes, reached = slow_score(new, T, D, detour)
            if minutes > 60 + 1e-9:
                continue
            value = reached / (9 * 2 * minutes / 60) if by_rate else reached
            if best is None or value > best[0] + 1e-9:
                best = (value, new)
    return None if best is None else best[1]


def random_city(rng, size):
    """Zones at random points. Times differ by direction, and some pairs have no direct time or no trips."""
    xy = rng.uniform(0, 30, (size, 2))
    T = np.linalg.norm(xy[:, None] - xy[None], axis=2) * rng.uniform(0.9, 1.4, (size, size)) + 2
    T[rng.random((size, size)) < 0.25] = np.inf
    np.fill_diagonal(T, np.inf)
    D = rng.poisson(3, (size, size)) * (rng.random((size, size)) < 0.6) / 4.0
    np.fill_diagonal(D, 0)
    return T, D


def fast_against_simple():
    rng = np.random.default_rng(42)
    lines = steps = bad_rules = bad_scores = bad_steps = 0
    for detour in (1.25, 1.5, 1.5, 2.0, 2.0):
        T, D = random_city(rng, 14)
        for line in core.possible_lines(T, D, detour, n_start=10):
            lines += 1
            minutes, reached = slow_score(line, T, D, detour)
            fast_minutes, fast_reached = core.fast_score(np.array(line), T, D, detour)
            bad_rules += not (2 <= len(line) <= 6 and len(set(line)) == len(line) and minutes <= 60 + 1e-9
                              and core.follows_rules(line, T))
            bad_scores += not (abs(minutes - fast_minutes) < 1e-6 and abs(reached - fast_reached) < 1e-6
                               and abs(minutes - core.line_minutes(line, T)) < 1e-6
                               and abs(reached - core.planned_reach([line], T, D, detour)) < 1e-6)
        for start in core.start_pairs(T, D, n=10):
            for by_rate in (True, False):
                versions = core.grow(start, T, D, detour, by_rate)
                for old, new in zip(versions, versions[1:] + [None]):
                    if len(old) == core.MAX_STOPS:
                        continue
                    steps += 1
                    bad_steps += slow_best_addition(old, T, D, detour, by_rate) != new
    return {"lines": lines, "lines_breaking_rules": bad_rules, "scores_that_differ": bad_scores,
            "growth_steps": steps, "steps_that_differ": bad_steps}


# ---------------- 3. the optimiser against every option ----------------
def every_option():
    rng = np.random.default_rng(42)
    differ, greedy_below_best, greedy_above_best = 0, 0, 0
    for _ in range(50):
        A = core.csr_matrix((rng.random((10, 15)) < 0.3).astype(float))
        n_trips, cost, budget = rng.uniform(0.1, 10, 15), rng.uniform(1, 8, 10), float(rng.uniform(6, 20))
        dense = A.toarray()
        best = 0.0
        for mask in range(2 ** 10):
            chosen = [i for i in range(10) if mask >> i & 1]
            if cost[chosen].sum() <= budget:
                best = max(best, float(n_trips[dense[chosen].sum(axis=0) > 0].sum()))

        def total(chosen):
            return float(n_trips[dense[chosen].sum(axis=0) > 0].sum())

        solved, _, _ = core.optimise(A, n_trips, cost, budget, seconds=60, gap=0.0)
        differ += solved is None or abs(total(solved) - best) > 1e-6
        by_greedy = total(core.greedy(A, n_trips, cost, budget))
        greedy_below_best += by_greedy < best - 1e-6
        greedy_above_best += by_greedy > best + 1e-6

    # Greedy takes the cheap line first. Then the line that reaches far more trips doesn't fit.
    A, n_trips = core.csr_matrix(np.eye(2)), np.array([2.0, 10.0])
    cost, budget = np.array([1.0, 10.0]), 10.0
    solved, _, _ = core.optimise(A, n_trips, cost, budget, seconds=60, gap=0.0)
    return {"problems": 50, "optimiser_differs_from_best": differ, "greedy_below_best": greedy_below_best,
            "greedy_above_best": greedy_above_best,
            "trap": {"greedy": float(n_trips[core.greedy(A, n_trips, cost, budget)].sum()),
                     "optimiser": float(n_trips[solved].sum())}}


# ---------------- 4. a planted route ----------------
PLANTED = (3, 17, 8, 25, 12)


def planted_route():
    """Each zone on the route is 8 minutes from the next. The other trips are few and scattered."""
    rng = np.random.default_rng(42)
    size = 30
    T = rng.uniform(15, 50, (size, size))
    np.fill_diagonal(T, np.inf)
    D = np.zeros((size, size))
    for _ in range(40):
        a, b = rng.integers(0, size, 2)
        if a != b:
            D[a, b] = rng.uniform(0.25, 1)
    for i, j in combinations(range(len(PLANTED)), 2):
        T[PLANTED[i], PLANTED[j]] = 8.0 * (j - i)
        D[PLANTED[i], PLANTED[j]] = 50.0
    on_route = 50.0 * 10
    return {"share_of_trips_on_the_route": float(on_route / D.sum()),
            "route_is_a_possible_line": PLANTED in core.possible_lines(T, D, 1.5)}


def run_all(report):
    examples = hand_examples()
    failed = [name for name, ok in examples.items() if not ok]
    report("1. Examples worked out by hand", not failed, {"correct": len(examples) - len(failed), "of": len(examples), "failed": failed})

    f = fast_against_simple()
    report("2. Fast code against simple code",
           f["lines"] > 0 and f["growth_steps"] > 0 and f["lines_breaking_rules"] == f["scores_that_differ"] == f["steps_that_differ"] == 0, f)

    e = every_option()
    report("3. The optimiser against every option",
           e["optimiser_differs_from_best"] == e["greedy_above_best"] == 0 and e["trap"]["optimiser"] > e["trap"]["greedy"], e)

    p = planted_route()
    report("4. A planted route", p["route_is_a_possible_line"] and p["share_of_trips_on_the_route"] > 0.9, p)
