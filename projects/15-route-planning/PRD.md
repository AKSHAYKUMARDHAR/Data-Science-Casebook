# PRD: Can a route plan be efficient and still match how experienced drivers work?

Akshay Dhar · 29 November 2026 · Status: v1, committed on its own before any planning code existed, before
the evaluation files were downloaded and before any route was planned or scored.

> Problem brief: "Route Optimization" (Ninjacart) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with Ninjacart or Amazon.

## What had been seen before this was written

- The dataset's file list and file sizes, its licence and readme files, and the official scoring code.
- **From the 13 development sample routes:** the field names; one route's station, date, departure time,
  vehicle capacity and stop count (193); one travel-time matrix's size; the two stop types; and that 29 of
  2,051 stops, including stations, have no zone ID. The samples' driver sequences were downloaded, but no
  stop order was viewed. The example output files, including the scores, are empty.
- **From general knowledge:** I remember that top entries in the 2021 challenge used zone information, so
  **I expected zones to help.** I haven't checked the published results for this project.
- **Not seen:** any evaluation data, any driver's stop order, or how any method performs.

## Problem

A delivery planner can ask software for the fastest route, but drivers may not follow it. They know things
the travel times leave out, such as parking, building access and busy streets. The brief: "optimise driving
routes for minimal wait times and maximum efficiency in last-mile logistics delivery."

**Question:** can a simple planner that keeps each zone's stops together match what drivers did more
closely than other simple planners, without adding much planned driving time or missing more delivery
windows?

**A trap to avoid:** if software plans with a set of travel times and is then judged on those same times,
beating drivers is close to guaranteed. **So modelled time saved against drivers isn't a test here, and it
won't be reported as a benefit.** Test 1 uses drivers' actual stop order, which the planners never see.

## Data (real)

**2021 Amazon Last Mile Routing Research Challenge** (CC BY-NC 4.0), used for this non-commercial project.
The data isn't redistributed.

- **Development:** the 13 sample routes, used only to check that the code works. How the planners compare on
  them won't be displayed or used to change any rule.
- **Test:** every usable route in the separate evaluation set, scored once. A route is left out only if its
  stops, travel times, packages or driver sequence are missing or don't match. The number left out, and why,
  is reported.
- **Not used:** the main training set. Nothing is trained or tuned.

Each route has a station, stops (most with a zone ID), travel times between stops, packages with planned
service times and some delivery windows, and the order the driver followed. Some packages have no window. If
the evaluation routes have a quality rating, the tests still use every route, and results by rating are
reported as an extra.

## Planners (rules fixed now, with no tuning)

Planners use only the stops, zone IDs and travel times. They don't see the driver's order, and they don't
use delivery windows. Every route starts at the station and returns there. Ties go to the stop ID that comes
first alphabetically.

**Stops without a zone ID** use the zone of the stop that's quickest to reach from them among stops with a
zone ID. If no stop on the route has one, the whole route counts as one zone.

- **A. Nearest stop:** always go to the quickest unvisited stop to reach.
- **B. Fastest time:** start from A, then improve total travel time with the search below.
- **C. Nearest stop, zone by zone:** finish the current zone, always going to the quickest unvisited stop
  within it. Then go to the quickest unvisited stop anywhere.
- **D. Zones first (the candidate):** start from C, then run the same search. A 1,000,000-second penalty for
  each move between different zones, not counting trips to or from the station, makes it keep zones
  together first and reduce travel time second.

**Search (B and D):** at each step, try moving every run of 1 to 30 consecutive stops to every other position
without reversing it, and reversing every run of two or more consecutive stops. Travel times can differ by
direction, and the search accounts for that. Make the change that saves the most, and repeat until none
saves more than 0.001 seconds, or after 5,000 steps. The results report how often that limit is reached.

## Measures

- **Match with the driver:** the challenge's official score (`score.py`, commit `f0e9601`). **Lower means
  closer to the driver's order, and 0 is an exact match.** Before any planner is run on the evaluation set,
  my version must match the official functions on all 13 samples, to within one part in a billion. This
  check uses stop orders made up for testing, not routes from the planners.
- **Planned travel time:** the total of the dataset's travel times, including the return to the station.
- **Delivery windows:** each route is simulated from its departure time, using travel times and the planned
  service time for every package at each stop. If a stop's packages have different windows, it uses the
  earliest start and the earliest end. A driver who arrives early waits for the window to open. A stop is
  late if service starts after the window ends. The same rules apply to the plans and the drivers' routes.

## Tests (all three must pass)

Intervals are 90%, from 2,000 bootstrap resamples (seed 42). Routes from the same station on the same date
are resampled together.

1. **Match:** D's average score is at least 10% lower (relative) than the best of A, B and C, and the
   improvement's interval is above zero. Picking the best of A, B and C on the test set makes this harder
   for D.
2. **Time cost:** D's total planned travel time is no more than 5% above B's. The upper end of the interval
   for that increase must also be 5% or less.
3. **Delivery windows:** among stops with a window, D's late percentage is no more than 1 percentage point
   above the drivers' routes, simulated under the same rules. The upper end of the interval for that
   difference must also be 1 point or less.

**If all three pass,** D is worth a shadow test: compare its plans with drivers' routes and ask drivers about
the differences, without telling anyone to follow them. **If any fail,** don't pilot D, and report which
ones. Changing the rules and scoring these routes again wouldn't be a fresh test.

Also reported, without affecting the tests: each planner's average and median scores, planned travel time,
late stops and waiting time, plus the number of stops with a window. Planned travel time for the drivers'
routes is included only for context, with the warning above.

## What this can't show

- **Whether a plan would save real time, fuel or money.** The travel times are estimates, and no route was
  driven for this project.
- **Whether the driver's order was best.** A closer match isn't necessarily a better route.
- **Why drivers chose their order.** Parking, access, traffic and instructions on the day aren't in the data.
- **How this would work for Ninjacart.** These are Amazon parcel deliveries, not fresh-produce deliveries in
  India, and spoilage, refrigeration and loading aren't included.

## Privacy

Results include only totals and averages. No stop coordinates, individual routes or driver sequences are
published.

## Changes before any planner or check was run (29 November 2026)

Added after the code was written, but before any planner or check was run and before the evaluation files
were downloaded. The text above is unchanged. **The planners, measures and pass marks haven't changed.**

- **Why:** Claude Code's automatic permission check blocked the first attempt to run the checks, giving the
  reason "Undermining Oversight". It didn't say which part was the problem. Nothing ran. Akshay chose to make
  the checks easier to review and to approve them before they run.
- **No downloaded code is run.** The first version would have downloaded the official `score.py` and run it.
  The scoring functions are now in [official_score.py](official_score.py), copied word for word with their
  licence, so they can be read first.
- **Sample results are shown.** This replaces the rule above that planner comparisons on the 13 samples won't
  be displayed. All check results, including failures, are printed and saved in
  `results/check_results.json`. **This means the sample results will be seen before the scored run.** They
  still won't be used to change the planners, measures or pass marks. If a check finds a bug, the fix and
  the reason for it will be added here before the evaluation files are downloaded. The evaluation routes stay
  unseen until the scored run.
- **No "passed" file.** The first version saved one, and the scored run relied on it. Now the scored run
  repeats every check and stops if any fail.
- **Score comparisons with made-up stop orders** are listed by sample number (1 to 13), without route IDs.
