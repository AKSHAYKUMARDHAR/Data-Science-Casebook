# PRD: Does an optimised shuttle network beat a simple one, and how many riders would need to switch?

Akshay Dhar · 29 November 2026 · Status: v1, committed on its own before any code existed and before any
March, April or May 2026 trip data was downloaded.

> Problem brief: "Intra-City Routing Network" (SWVL) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with SWVL, Uber or Lyft.

## Problem, and what this data can't answer

The brief: "Design a routing network that maximises conversion rates while ensuring optimal utilisation of
transport routes."

**This data can't measure conversion.** It only has completed ride-hail trips, so it doesn't show who turned
down a ride, and none of these riders were offered a shuttle. I won't make up a conversion rate. I'll
calculate **how many riders would have to switch for the shuttles to be half full**.

1. With the same vehicles, does an optimiser's network reach more of **next month's** trips than simpler
   networks?
2. Does the plan still hold up the next month?
3. How many of the riders it reaches would need to switch?

## What had been seen before this was written

- **Project 14's results for June–September 2026, from the same source.** These include trip totals, the top
  20 morning routes (38 to 87 trips a morning), their distances, times and fares, and how often riders asked
  to share (0.2% to 6.1% of trips on those routes). Some of those routes are probably busy in March–May too.
  **I set the tests below knowing this. Test 3's 10% limit is higher than every one of those shared-request
  rates.**
- **Documentation:** TLC's data dictionary for these trips (18 March 2025), its trip records user guide
  (23 September 2019), part of its trip records page, and the terms pages listed below.
- **File headers only:** sizes and dates for January–May 2026. October's request returned 403.
- **Chicago's ride-hail data:** parts of its dataset descriptions and column lists. I didn't choose it because
  times are rounded to 15 minutes, some locations are hidden, and I couldn't open its terms page.
- **Not seen:** any trip data from March, April or May 2026, or any network or result for this project.

## Data (real)

**NYC Taxi & Limousine Commission (TLC) high-volume for-hire vehicle trips** (large app-based ride services),
plus the TLC zone list. **March and April 2026 are for planning, and May 2026 is for testing.** Together, the
three files are about 1.6 GB.

**How the fields are recorded:**

- "Each row represents a single trip", with the zones where it started and ended, not exact addresses.
  **There's no ID linking people who shared a car, and no passenger count.** Here, one trip means one booking,
  which could be for more than one person.
- **`shared_request_flag`:** "Did the passenger agree to a shared/pooled ride, regardless of whether they were
  matched?"
- **`shared_match_flag`:** "Did the passenger share the vehicle with another passenger who booked separately
  at any point during the trip?"
- **Companies may not record sharing in the same way.** The 2019 guide says Lyft's older shared-ride flag also
  included requests that were never matched, unlike most of the other companies. Today's data has two
  separate fields, but the documents I read don't say whether every company fills them in the same way. **So
  the flags don't decide any test.** They only remove shared trips from the travel times, and provide a
  descriptive comparison for each company.
- TLC says these records come from the companies' bases, "so we cannot guarantee or confirm their accuracy or
  completeness."

**Terms:** NYC Open Data's FAQ says, "There are no restrictions on the use of Open Data", and the portal has a
dataset called "2023 High Volume FHV Trip Data". **But I haven't confirmed that this covers the monthly files
on TLC's site, which are used here.** AWS's listing links to the general NYC.gov terms, which don't say
whether they cover these downloads. No page I read names a licence. The data won't be redistributed, and the
terms must be checked again before publishing. This isn't legal advice.

## Trips counted

Monday to Friday, with pickups from 07:00 to 09:59 New York time, excluding Memorial Day (25 May). That gives
**44 planning mornings and 20 test mornings.** School breaks aren't excluded. A trip counts if:

- its pickup is inside the file's month;
- it starts and ends in different, known zones, not the airports (zones 1, 132 and 138) or zones 264 and 265;
- it's 2 to 15 miles long;
- it isn't an Access-A-Ride trip (the MTA's service for people with disabilities).

## Travel times

For each pair of zones, in that direction, the **direct time** is the median `trip_time` on the planning
mornings. It uses the day, time, zone and Access-A-Ride rules above, for trips of any distance above zero that
took 1 minute to 3 hours and have "N" in both shared flags. **A pair needs at least 20 of these trips.** Pairs
without a direct time can't be linked or reached.

## Lines

- **A line** visits 2 to 6 different zones in order, in one direction. Each zone and the next must have a
  direct time.
- **Line time** is the sum of those direct times, plus 1.5 minutes for each stop between the first and last.
  It can't be more than 60 minutes.
- **A trip is reachable** if the line visits its pickup zone before its drop-off zone, and the ride (including
  stops on the way) takes no more than **1.5 times the direct time**. The pair of zones must have a direct
  time. A trip counts once, even if several lines reach it.
- **Cost:** shuttles leave every 20 minutes from 07:00 to 09:40, so there are 9 departures. The empty return
  is assumed to take as long as the trip out, so each line uses **9 × 2 × its line time**. The cost doesn't
  include breaks, waiting between trips or travel to and from a depot.
- **Budget: 90 vehicle-hours each morning,** the same as 30 vehicles for three hours.

## Possible lines

All three networks use the same set of possible lines, built only from March and April:

1. **Start** with two-zone lines, using pairs with a direct time and at least one counted trip: the 500 pairs
   with the most counted trips per morning, plus the 500 with the most per vehicle-hour. Ties go to the lower
   pickup zone ID, then the lower drop-off zone ID. Pairs that take more than 60 minutes are left out first.
2. **Grow** each line by adding the best zone in the best place (start, middle or end) until it has six zones,
   or until no zone can be added within the rules. This is done twice for each starting line: once choosing
   the most reachable trips per vehicle-hour, and once choosing the most reachable trips. It continues even
   if the score gets worse. Ties go to the lower zone ID, then the earlier place in the line.
3. **Keep every version** from 2 to 6 zones, without duplicates.

## Three networks, with the same rules and budget

- **Direct:** the two-zone lines that together reach the most planning trips within the budget, chosen by the
  optimiser.
- **Greedy:** keeps adding the line with the most newly reached trips per vehicle-hour that still fits the
  budget. It stops when no line that fits would add any trips. Ties go to the line listed first. Lines are
  listed by number of zones, then by their zone IDs in order.
- **Optimised:** chosen from all the possible lines to reach the most planning trips within the budget.

The optimiser is SciPy's mixed-integer solver (HiGHS). It stops when its result is within 1% of the best
possible result, or after 20 minutes. If its network reaches fewer planning trips than the greedy or direct
one, the better of those becomes the optimised network. This choice uses only planning data. **The final gap
is reported.** If it's over 1%, I'll say "best network found", not "optimal". Either way, it's only the best
from this set of possible lines, not every possible network.

## Tests, with rules set in advance

The networks are fixed using March and April, then scored **once** on May's trips. Reach means the average
number of reachable May trips per morning. Intervals are 90%, from 2,000 resamples of whole May mornings
(seed 42). They cover changes from day to day, but not other months or how the lines were chosen.

**Test 1: is the optimiser worth it?** The optimised network passes if its reach is at least **5% higher** than
the better of the direct and greedy networks, **and** the interval for that difference is above zero. The
better simple network is picked using May's results, separately in each resample. This makes the test harder
for the optimiser.

**Which network do tests 2 and 3 use?** If test 1 passes, they use the optimised network. If it fails, they use
whichever simple network reached more **planning** trips, or direct if they tie. Tests 2 and 3 don't affect
this choice. Their results are reported for all three networks.

**Test 2: does the plan hold up?** It passes if that network's reach in May is within **10%** (higher or lower)
of its planned reach. Plans often look better on the data used to make them, and demand may change too. This
test doesn't separate the two.

**Test 3: would a realistic share of riders be enough?** It passes if the network's **needed conversion is 10%
or less**. This is the smallest share of reachable trips that would need to switch for the seats to be half
full, on average, on the trips out:

- Each shuttle has **14 seats**, and each trip that switches takes one seat.
- If more than one line reaches a pair, its trips use the line with the shortest ride. Ties go to the line
  listed first, as above.
- Trips are grouped by pickup time into nine 20-minute departures, wherever they start on the line. For
  each May morning, line, departure and pair of stops in a row, the seats filled are the number of trips on
  board times the share switching, up to 14. Part-filled seats are allowed.
- **How full the seats are** is the filled seat-minutes divided by all the seat-minutes, using the direct
  times between stops. Empty return trips don't count.
- If the seats still aren't half full when everyone switches, the result is "not possible", and the test
  fails.

**The 10%, 14 seats, 20 minutes, 90 vehicle-hours and "half full" are my judgements, not measured facts.**

## What we'll do with the results

| Result | Decision |
|---|---|
| Test 1 passes | The optimiser is worth using with this method, in a future plan. |
| Test 1 fails | Use the simpler network chosen above. Don't claim that the optimiser is better. |
| Tests 2 and 3 both pass | That network is **worth studying further**: stop locations, rider surveys and existing buses and subways. It's **not** a network to launch. |
| Test 2 fails | Don't rely on two months of data to plan the next month. |
| Test 3 fails | Don't pilot that network based on ride-hail trips alone. |

Nothing is changed and run again because of a result. If a bug is found, its fix is explained in a dated note.
If it affects results that have already been seen, both versions are reported.

## Other results (these don't affect the tests)

- For each network: the number of lines and zones, vehicle-hours used, planned and May reach, reach per
  vehicle-hour, needed conversion, and how full the seats would be at different conversion rates.
- The number of counted trips in the city in each period, and the share each network reaches.
- The share of the test network's reachable May trips where riders agreed to share and where they were
  matched, for each company. **Agreeing to share an app ride isn't the same as switching to a shuttle.** It
  depends on price and on whether the app offered sharing, and companies may record it differently.
- The same comparison with a detour limit of 1.25 or 2 (instead of 1.5), and a budget of 45 or 180
  vehicle-hours (instead of 90). Only one setting is changed each time, and all the networks are built again
  from March and April. The solver has a 5-minute limit for each network here, and any gap over 1% is
  reported.

## Before the scored run

Akshay approves two steps separately. No downloaded code is run, and there's no "passed" file.

**Step 1, `--check`:** runs the checks below. **If they all pass, it also builds every network from March and
April and saves the plan,** which is committed before the scored run. It doesn't download or use May's file.
**Every check result is printed and saved, including failures:**

1. **Examples worked out by hand:** ride times and the detour limit, vehicle-hours, reach when lines overlap,
   choosing the line with the shortest ride, needed conversion (including "not possible") and the rules for
   each test.
2. **Fast code against simple code:** on made-up cities, every possible line must follow the rules, and its
   fast score must match a separate, simpler calculation. Each growth step must also match a separate search
   of every zone and place.
3. **The optimiser against every option:** on 50 small made-up problems, its total must match the best of every
   possible set of lines. In one problem built so that greedy falls short, the optimiser must do better than
   greedy.
4. **A planted route:** in a made-up city where almost all trips follow one five-zone route, that exact route
   must be a possible line.
5. **March and April's files:** the columns needed, 22 mornings in each month with at least 1,000 counted
   trips each, and only known zones. Shared flags must be Y, N or missing, with no more than 1% missing.
   Access-A-Ride flags must be Y, N, blank or missing. Each file's size and SHA-256 code are recorded, and a
   size that differs from its header is reported but isn't a failure, because TLC sometimes revises its
   files. For each company, the output also shows the share of counted trips with each shared flag, and how
   often a trip was matched without a request. It also shows how often `trip_time` is within a minute of the
   difference between pickup and drop-off times. These shares don't affect whether the check passes.

**Step 2, the scored run:** repeats every check. It then recalculates each saved network's planned figures from
March and April, and stops if any don't match. Only then does it download May's file and run the same
data checks on it (for May's 20 mornings). If any check fails, nothing is scored and Akshay is asked what to
do. The scored run uses the committed plan without building it again, because a solver that stops at its time
limit may choose a different network on another computer.

## What this can't show

- **Whether anyone would ride a shuttle,** what they'd pay, or whether it would make money.
- **Who's close enough to a stop.** Each zone covers a whole neighbourhood. A trip counts as reachable even if
  it starts or ends far from where a stop would be. **So reach is an upper limit, not the number of people
  who could use the shuttle.**
- **Whether the needed conversion is too high or too low.** Zones that are too big, the simple timing and
  part-filled seats make it look lower than it would be. Counting one seat for each booking could make it look
  higher, because some bookings are for several people. It also leaves out people who now use buses, the
  subway or their own cars, and some of them might use a shuttle.
- **Walking, waiting, transfers, traffic or road closures.** Travel times come from ride-hail trips between
  zones, not between stops. May's travel times aren't checked.
- **Whether buses or the subway already serve these routes.**
- **Other times of day, seasons or cities.** There are two months of planning data and one test month, all
  during weekday mornings in spring in New York.

## Privacy

The public data has no rider or driver names, but it has trip times and zones. The published results are
totals, shares and averages covering at least 20 mornings, plus each network's list of zones. **No individual
trips are published, and no results for a single morning or departure.** The trip files stay on this computer.
