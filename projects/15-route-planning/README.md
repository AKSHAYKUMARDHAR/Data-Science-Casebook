# Can a route plan be efficient and still match how experienced drivers work?

*Testing a zone-by-zone route planner on 3,052 real Amazon delivery routes*

> Problem brief: "Route Optimization" (Ninjacart) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with Ninjacart or Amazon. [PRD](PRD.md) · [Code](run.py)

**Result:** The plan **failed overall: it passed one of three tests, and all three had to pass.** Keeping each
zone's stops together matched drivers' routes more closely than the other planners. But it added slightly too
much planned travel time, and it was late for far more delivery windows than the drivers' routes. It isn't
ready for a pilot.

| Test | Result (90% interval) | Pass mark | |
|---|---|---|---|
| 1. Match with drivers: D's score vs the best of A–C (C) | **16.5% lower, which is better** (15.8% to 17.2%) | at least 10% lower, interval above zero | ✓ Pass |
| 2. Planned travel time: D vs B | **4.93% more** (4.78% to **5.07%**) | no more than 5%, including the top of the interval | ✗ Fail |
| 3. Late stops: D vs drivers | **4.5 points more** (4.0 to 4.9) | no more than 1 point, including the top of the interval | ✗ Fail |

Test 2 was close. The result itself is under 5%, but the top of its interval is just above it, so it fails the
rule I set in advance.

## The question

Software can plan the fastest route, but drivers may not follow it. They know things that estimated travel
times leave out, such as parking and building access. **Can a simple planner that keeps zones together match
what drivers did, without adding much planned travel time or missing more delivery windows?**

**A trap to avoid:** software that plans with a set of travel times is almost certain to beat drivers when
it's judged on those same times. So I didn't treat planned time saved against drivers as a benefit. Test 1
uses the drivers' actual stop order, which the planners never see.

## Data

The **[2021 Amazon Last Mile Routing Research Challenge](https://registry.opendata.aws/amazon-last-mile-challenges)**
dataset ([paper](https://doi.org/10.1287/trsc.2022.1173)).

- **Licence:** "Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved." The data is provided under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This is a non-commercial project. Only totals
  are published, the data isn't redistributed, and Amazon doesn't endorse this project.
- **Citation:** Merchan, Arora, Pachon, Konduri, Winkenbach, Parks and Noszek (2022), *Transportation Science*.

- **Development:** 13 sample routes, used to check the code.
- **Test:** all 3,052 routes in the evaluation files, with 430,179 stops. 28,354 stops (6.6%) had a delivery
  window. No routes were left out, and none had a quality rating.
- **Not used:** the main training routes. Nothing was trained or tuned.

## What I did

- **Four planners:**
  - **A** always goes to the quickest stop to reach.
  - **B** starts from A, then searches for a faster route.
  - **C** does the same as A, but finishes each zone before moving on.
  - **D (the plan being tested)** starts from C, then searches for a faster route while keeping zones together.
  - None of them use delivery windows.
- **Score:** the challenge's official measure of how closely a plan matches the driver's order. Lower is closer,
  and 0 is an exact match. My faster version matched the official functions in all 39 comparisons.
  [official_score.py](official_score.py) contains the official functions, with their MIT licence.
- **Delivery windows:** I simulated the plans and the drivers' routes using the same rules, travel times and
  planned service times.
- **Order of work:** I committed the PRD before writing any planning code or downloading the evaluation files.
  Claude Code's permission check blocked the first attempt to run the checks, before anything ran. I then
  changed the code so that it runs no downloaded code and shows every check result. The checks and the scored
  run were each approved before they ran. The [PRD](PRD.md) has the details.
- **Sample results came first.** They showed how the planners compared on the 13 samples before the scored
  run, and suggested D would miss too many windows. I didn't change the planners, measures or pass marks, and
  scored the evaluation routes once.

I also expected zones to help, because I remembered that top entries in the 2021 challenge used them. I haven't
checked the published results.

## Results

![How the planners compare](results/figures/planners.png)

| 3,052 routes | Average score | Planned hours per route | Late, of stops with a window | Waiting per route |
|---|---|---|---|---|
| A. Nearest stop | 0.105 | 3.34 | 7.0% | 13.0 min |
| B. Fastest time | 0.084 | 2.93 | 6.5% | 13.3 min |
| C. Nearest, zone by zone | 0.067 | 3.43 | 6.5% | 12.2 min |
| **D. Zones first** | **0.056** | 3.08 | 6.1% | 12.7 min |
| Drivers' routes | n/a | 3.27 | **1.6%** | **3.6 min** |

- **Keeping zones together helped match drivers.** Both zone-based planners (C and D) scored better than A and
  B. A closer match doesn't prove the route is better, because the driver's order might not be the best one.
- **All four planners were late more often than the drivers' routes.** D was late for 1,728 of the 28,354 stops
  with a window, against 466 for drivers. It also had more waiting time. None of the planners use windows, and
  drivers may have planned around them. I haven't tested whether that explains the gap.
- **D's planned time is lower than the drivers' (3.08 vs 3.27 hours), but that isn't evidence that it saves
  time.** The search was designed to reduce those same estimated times.

**About the confidence intervals:** they resample routes from the same station and day together, across 1,070
station-days. They don't cover other uncertainty, such as whether the travel times are right or whether the
results apply in other places.

## Decision

**Don't pilot D.** Its plan was late too often and added slightly too much planned time. The zone result is
useful for future designs, but it doesn't make up for the two failed tests. Changing D and scoring these same
routes again wouldn't be a fresh test.

## What this can't show

- Whether any plan would save real time, fuel or money. The travel times are estimates, and no routes were
  driven.
- Why drivers chose their order. Parking, access, traffic and instructions on the day aren't in the data.
- How this would work for Ninjacart. These are Amazon parcel deliveries, not fresh produce in India, and
  spoilage, refrigeration and loading aren't included.

## What I'd do next

- **Use delivery windows when planning.** That needs a new PRD, and a test on the main training routes, which
  this project didn't use. These evaluation routes are no longer fresh.
- **Ask planners and drivers about the differences** before testing anything on the road.

## Privacy

I publish only totals and averages, not stop locations, individual routes or driver sequences. The check
results also include 39 score comparisons that use made-up stop orders, listed by sample number and without
route IDs.

## Reproduce

```bash
pip install numpy numba pandas pyarrow matplotlib requests
python -P projects/15-route-planning/run.py --check   # runs the checks on the 13 samples (about 5 MB)
python -P projects/15-route-planning/run.py           # repeats the checks, then scores about 1 GB of test data
```
