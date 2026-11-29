# PRD: Where and when will people need a ride, and which routes are steady enough to plan for?

Akshay Dhar · 29 November 2026 · Status: v1, committed on its own before any analysis code existed and
before any trips were counted.

> Problem brief: "Mobility Patterns" (SWVL) from the Scaler DSML project catalogue. Built independently on
> public data; no affiliation with SWVL, Uber or Lyft.

## What had been seen before this was written

- Which monthly files exist, and their sizes.
- The column names, the number of row groups in each file, and the first two rows of the zone list.
- **Not seen:** any trip counts, demand patterns, routes or model results.

## Problem

A shared-shuttle operator sets its vehicles and routes about a week ahead. It needs to know how much demand
to expect in each area and hour, and which commuter routes are steady enough to look into. The brief:
"analyse mobility patterns to understand demand and design a transit network catering to user
preferences."

1. A week ahead, can a model predict hourly ride-hail pickups in each zone better than simple rules?
2. Do the busiest morning routes in summer stay the busiest in September?

## Data (real)

**NYC Taxi & Limousine Commission high-volume for-hire vehicle trips** (large app-based ride services),
June–September 2026, plus the TLC zone list. Times are treated as New York local time. Trips are excluded if:

- the pickup is outside the file's month;
- the pickup zone is missing, or is unknown or outside the city (IDs 264 and 265). Part 2 also excludes
  drop-offs like these.

TLC sometimes revises its files, so the results record each file's size.

## Part 1: forecasting demand (Gate 1)

- **Target:** pickups per zone per hour, with 0 for hours that had none.
- **Zones:** the 150 with the most pickups in June–August, chosen without using September.
- **Forecast:** made 7 days ahead. Every input is from at least 168 hours before the hour being forecast.
- **Training:** hours from 29 June to 31 August, the first dates with four full weeks of history.
- **Test:** every hour from 1 to 30 September, scored once. The model isn't retrained during the test.
- **Baselines:**
  - (B1) the same hour last week;
  - (B2) the average of that hour over the last four weeks;
  - (B3) a weighted average of those four weeks: 0.4, 0.3, 0.2 and 0.1, newest first.
- **Model:** LightGBM, trained on absolute error (the same error WAPE measures). Settings are fixed now and
  won't be tuned: 600 trees, learning rate 0.05, 63 leaves, at least 100 rows per leaf, 80% of rows and
  columns per tree, seed 42. Predictions below zero are set to zero.
- **Inputs:** pickups in that hour 1, 2, 3 and 4 weeks earlier, and their mean and standard deviation; the
  zone's average hourly pickups over the 28 days ending 168 hours earlier; zone, borough, hour and day of
  week; and whether the date is a holiday (3 July, 4 July or 7 September 2026).

**Measure:** WAPE, the total absolute error divided by total actual pickups, across all 150 zones and test
hours.

**Gate 1 passes only if all three hold:**

- the model's WAPE is at least 10% lower (relative) than the best baseline's on the test set. Picking the
  best baseline on the test set makes this harder for the model;
- the 90% interval for that improvement is above zero, from 2,000 bootstrap resamples of whole test days.
  With one month of data, it's approximate;
- total predicted pickups are within 5% of the actual total.

**If it fails,** use the best baseline.

## Part 2: steady commuter routes (Gate 2)

- **Trips counted:** Monday to Friday, picked up between 07:00 and 09:59, excluding 19 June, 3 July and 7
  September. Trips must be 2 to 15 miles and end in a different zone. Newark, JFK and LaGuardia (zones 1,
  132 and 138) are excluded.
- **Route:** a pickup zone and a drop-off zone, in that direction.
- **Ranking:** average trips per eligible weekday morning, counting mornings with none. Ties go to the lower
  pickup zone ID, then the lower drop-off zone ID.
- **Test:** pick the top 20 routes using June–August, then compare them with September's top 20.

**Gate 2 passes if at least 14 of the 20 are also in September's top 20.** If it fails, summer data alone
won't be used to shortlist routes. September includes the start of the school year, which makes this a real
test of seasonal change.

For the June–August top 20, the results also show September trips per morning, and the median distance, time
and base fare before tolls, taxes and tips, plus the share of riders who asked for a shared ride. These are
**descriptive** and don't affect either gate. They use June–August data, except the September trip counts.

## What this can't show

- Demand for buses, the subway or other travel, or in any city except New York.
- People who wanted a ride but didn't get one. Only completed trips are in the data.
- Whether riders would switch to a shuttle, what they'd pay, or whether a route would make money. A request
  for a shared ride is only a weak sign that someone would share a shuttle, and it depends on price and on
  whether the app offered one.
- Whether the results would hold at other times of year. There's one summer and one September.

A passing route is a **lead to research**, not a route to launch.

## Privacy

The public data has no rider or driver names. The published results contain only totals and route averages,
not individual trips.

## Clarification before any run (29 November 2026)

Added before any analysis ran. The text above is unchanged.

- Training starts on 29 June, but a full 28-day zone average ending 168 hours earlier isn't available until
  23:00 on 5 July. Before then, the average uses the days available (at least 21). Every test hour has the
  full 28 days.
