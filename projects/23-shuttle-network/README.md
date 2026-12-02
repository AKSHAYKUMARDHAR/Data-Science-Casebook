# Does an optimised shuttle network beat a simple one, and how many riders would need to switch?

*Planning New York shuttle lines from two months of real ride-hail trips, then testing them on the next month*

> Problem brief: "Intra-City Routing Network" (SWVL) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with SWVL, Uber or Lyft. [PRD](PRD.md) · [Code](run.py)

**Result: don't pilot this network based on ride-hail trips alone.** For its seats to be half full, about
**74%** of the trips it could reach would need to switch to the shuttle. My limit was 10%. The optimiser beat
the simpler methods, but not by enough to pass its test.

| Test (rules set in advance) | Result in May 2026 (90% interval) | Outcome |
|---|---|---|
| **1. Is the optimiser worth it?** It must reach at least 5% more trips than the better simple network, with an interval above zero | **3.1% more** than greedy (2.0% to 4.2%) | **Fail** |
| **2. Does the plan hold up?** May's reach must be within 10% of the plan | **2.8% lower** (4.4% to 1.0% lower) | **Pass** |
| **3. Would a realistic share of riders be enough?** At most 10% of reachable trips should need to switch | **73.9%** (no interval) | **Fail** |

Test 1 failed, so tests 2 and 3 used the **greedy** network. That rule was set in advance: use the simple
network with more planned trips. Tests 2 and 3 both had to pass before I'd study the network further.

## The problem

The brief asks for a network that "maximises conversion rates while ensuring optimal utilisation of transport
routes". **This data can't measure conversion.** It only has completed ride-hail trips, so it doesn't show who
turned down a ride, and none of these riders were offered a shuttle. Instead of guessing a conversion rate, I
calculated the rate the network would need.

## Data

**[NYC Taxi & Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)** (TLC)
trips from large app-based ride services. **I planned with March and April 2026 (44 weekday mornings) and
tested with May (20).** I counted trips that started from 07:00 to 09:59, were 2 to 15 miles long and went
between different zones. I left out airports, Access-A-Ride trips and Memorial Day. May had an average of
**54,808** counted trips per morning.

- **The data has zones, not exact addresses.** Nothing links people who shared a car, and there are no
  passenger counts. Here, one trip means one booking.
- **Companies may record sharing differently.** In March, 0.07% of Lyft's counted trips were marked as
  shared, but riders had agreed to share on only 0.04%. Uber had no shared trips without an agreement. The
  sharing fields don't decide any test. They only remove shared trips from the travel times and are used for
  the comparison below.
- **May's times differ from the earlier months.** In March and April, `trip_time` was within a minute of the
  time between pickup and drop-off for every trip, after rounding. In May, that was true for 94.3%. **I don't
  know why.** Scoring doesn't use May's trip times, but it does use pickup times, and I haven't checked
  whether they were affected.
- **Terms:** NYC Open Data's [FAQ](https://www.nyc.gov/opendata/get-started/FAQs) says, "There are no
  restrictions on the use of Open Data." **I haven't confirmed that this covers the monthly files on TLC's
  site, which I used.** No page I read names a licence. nyc.gov's [terms of use](https://www.nyc.gov/main/terms-of-use) say that information on NYC.gov belongs to the City and that "All rights are reserved". They don't mention data files. I don't share the trip files. This isn't legal advice.

## What I did

- **Set the rules first.** I committed the [PRD](PRD.md) before any code, and [the plan](results/plan.json)
  before downloading May. I approved the check and the scored run separately. I'd already seen project 14's
  results for June–September 2026, so I knew some of the busiest summer and September routes when I set the
  tests.
- **Built possible lines.** Each visits 2 to 6 zones and takes up to 60 minutes one way. A trip is reachable
  if its zones are in the right order on a line, and the ride takes no more than 1.5 times the direct time.
  The direct time is the median for similar unshared trips in March and April. Pairs of zones with fewer
  than 20 of those trips can't be used.
- **Built three networks from the same possible lines:**
  - **Direct:** the best set of two-zone lines.
  - **Greedy:** keeps adding the line that reaches the most new trips per vehicle-hour and still fits.
  - **Optimised:** chooses from all the possible lines using a mixed-integer solver. Its total was within
    0.15% of the best possible for this set of lines.
- **Gave each network the same budget:** up to 90 vehicle-hours each morning, like 30 vehicles for three
  hours. This counts the empty return trips. A shuttle leaves every 20 minutes.
- **Checked the code before using May.** On made-up data, the fast code matched separate, simpler code on 416
  lines and 639 steps for adding zones. The optimiser found the best answer to all 50 small problems, while
  greedy fell short on 14.

## Results

### 1. The optimiser helped, but not enough

![Trips each network could reach](results/figures/reach.png)

| Network | Lines | Planned trips per morning | May trips per morning | Share of May's counted trips |
|---|---|---|---|---|
| Direct | 24 | 1,140 | 1,124 | 2.1% |
| Greedy | 12 | 1,444 | 1,404 | 2.6% |
| **Optimised** | 10 | 1,477 | **1,448** | 2.6% |

**Adding more stops made a much bigger difference than using the optimiser.** In May, greedy reached 25%
more trips than direct lines. The optimised network reached 3.1% more than greedy. The interval for that gain
is above zero, but the gain was below my 5% bar. Before the scored run, I knew it was only 2.3% ahead on the
planning data, so I expected this test to fail. I didn't change the rule.

**One of the other settings would have passed test 1.** With a detour limit of 1.25 instead of 1.5, the
optimised network reached 5.9% more than the better simple network (4.8% to 6.9%). The PRD says the other
settings don't affect the tests, so **test 1 still fails**:

| Setting changed | Optimiser's gain in May (90% interval) |
|---|---|
| **None (used for the tests)** | **3.1%** (2.0% to 4.2%) |
| Detour limit of 1.25 | 5.9% (4.8% to 6.9%) |
| Detour limit of 2 | 3.5% (2.8% to 4.3%) |
| Budget of 45 vehicle-hours | 0.0% (the same network) |
| Budget of 180 vehicle-hours | 4.5% (3.7% to 5.2%) |

### 2. The plan held up in May

Greedy reached 1,404 trips per morning in May, 2.8% fewer than planned. This test doesn't show whether the
difference came from how the lines were chosen or from a change in demand. The number of counted trips in the
city also fell by about 1%.

### 3. About three in four trips would need to switch

![How full the shuttles would be](results/figures/conversion.png)

**For the seats to be half full, 73.9% of greedy's reachable trips would need to switch.** The optimised
network would need 70.6%. The direct network couldn't get there even if every trip switched. If 10% switched,
greedy's seats would be only **6.8%** full on the trips out, before counting the empty return trips.

Greedy would offer **1,512 seats a morning** (12 lines, 9 departures and 14 seats), but reach only 1,404
trips. A seat can be used more than once on lines with several stops, and the empty returns aren't included.
**No network built with the other settings came close to 10% either.** The lowest needed conversion was 49.8%,
for the optimised network with a detour limit of 2. I haven't tested smaller vehicles or less frequent
departures, and either could lower the conversion needed.

**For context:** riders agreed to share on 3.6% of greedy's reachable Uber trips in May, and on fewer than
0.1% of its Lyft trips. **That doesn't predict how many people would use a shuttle.** Agreeing to share depends
on price and on whether the app offered it, and the companies may record it differently.

## What greedy's network looks like

Its longest line has five zones: West Chelsea/Hudson Yards → Battery Park City → TriBeCa/Civic Center →
Union Sq → Midtown Center. Four lines have four zones, such as Bensonhurst West → Dyker Heights → Bay Ridge →
Sunset Park West. Three of the 12 lines end in Jamaica. [The plan](results/plan.json) lists the zone numbers
for every line. **These aren't suggested routes,** because the network failed test 3.

## Decision

1. **Don't pilot this network based on ride-hail trips alone.** Too many riders would need to switch.
2. **Don't claim that the optimiser is worth using** at these settings. Greedy is simpler and reached 97% as
   many trips. A detour limit of 1.25 might be worth testing again, but only on new months, with the rule set
   first.
3. **Look for demand elsewhere before planning more lines.** Find out how people travel now, including by
   bus and subway. Ask whether they'd use a shuttle, where they'd need stops and what they'd pay.
4. **If that shows enough demand, test smaller vehicles and fewer departures** on new data, with the rules
   set first.

## What this can't show

- **Whether anyone would ride a shuttle,** what they'd pay, or whether it would make money.
- **Who's close enough to a stop.** Each zone covers a whole neighbourhood. A trip counts as reachable even
  if it starts or ends far from where a stop would be, so **reach is an upper limit**.
- **Whether the needed conversion is too high or too low.** Large zones, simple timing and part-filled seats
  make it look lower than it would be. Counting one seat per booking could make it look higher, because some
  bookings are for several people. It also leaves out people who use buses, the subway or their own cars.
- **Walking, waiting, transfers or traffic.** Travel times come from ride-hail trips in March and April, not
  from shuttle stops or from May.
- **Whether another network would do better.** The optimiser only chose from the lines I generated.
- **Other times of day, seasons or cities.** This covers weekday mornings from March to May 2026 in New York.
- **The effect of my assumptions.** The 10% limit, 14 seats, 20-minute gap, 90 vehicle-hours and "half full"
  are my choices. The other settings change only the detour limit and budget.

**About the intervals:** they resample whole May mornings. They don't cover other months or how the lines
were chosen.

## Reproduce

Check the data's terms first. The check downloads about 1 GB and can overwrite the committed plan. A
solver that reaches its time limit may choose a different network on another computer.

```bash
pip install pandas numpy scipy polars pyarrow numba matplotlib requests
python -P projects/23-shuttle-network/run.py            # scores the committed plan (downloads about 1.6 GB in total)
python -P projects/23-shuttle-network/charts.py         # redraws the charts without scoring again
python -P projects/23-shuttle-network/run.py --check    # optional: repeats the checks and builds a new plan
```
