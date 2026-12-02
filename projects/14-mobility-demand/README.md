# Where and when will people need a ride, and which routes are steady enough to plan for?

*Week-ahead demand forecasts and commuter routes from 83 million real New York ride-hail trips*

> Problem brief: "Mobility Patterns" (SWVL) from the Scaler DSML project catalogue. Built independently on
> public data; no affiliation with SWVL, Uber or Lyft. [PRD](PRD.md) · [Code](run.py)

**Result:** One test failed and one passed.

- **Forecasting failed.** My LightGBM model didn't beat a simple weighted average of the last four weeks. Its
  error (WAPE) was **14.4%**, against **14.2%** for the average, and it needed to be at least 10% lower. It
  also forecast **6.5%** too few pickups in total (limit: 5%).
- **Route stability passed.** **19 of the 20** busiest summer morning routes were still in September's top 20
  (bar: 14). But these routes are small: the busiest averages 87 trips over three hours. They're worth
  researching, but they don't show that a shuttle would work.

## The question

A shared-shuttle operator plans its vehicles and routes about a week ahead. **Can a model forecast demand
better than simple rules, and are the busiest commuter routes steady enough to look into?**

## Data

**[NYC Taxi & Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)** trips
from large app-based ride services, June–September 2026. I kept **83.2 million** trips, leaving out 4,655
that fell outside the file's month or had no known pickup zone in the city.

**Terms:** NYC Open Data's [FAQ](https://www.nyc.gov/opendata/get-started/FAQs) says, "There are no
restrictions on the use of Open Data." **I haven't confirmed that this covers the monthly files on the
commission's site, which I used.** No page I read names a licence. nyc.gov's [terms of use](https://www.nyc.gov/main/terms-of-use) say that information on NYC.gov belongs to the City and that "All rights are reserved". They don't mention data files. I don't share the trip files. This isn't
legal advice.

## What I did

- **Set the rules first.** I committed the [PRD](PRD.md) before any analysis code or trip counts, and the code
  before the one scored run. In between, I tested the code without displaying any September results. I also
  changed data from inside the 7-day window and checked that the inputs stayed the same for four sample hours.
- **Forecasting:** hourly pickups 7 days ahead in the 150 zones that were busiest in June–August, covering
  86% of that period's pickups. The model trained on 29 June–31 August and was tested on all of September
  (18.1 million pickups), without retraining. I didn't tune its settings.
- **Routes:** weekday trips between 7:00 and 9:59 am, 2 to 15 miles long, between different zones. Three
  holidays and the airports are excluded. I compared June–August's top 20 with September's.

## Results

### Forecasting

![Forecast error](results/figures/wape.png)

| September 2026, 150 zones | WAPE | Total forecast vs actual |
|---|---|---|
| B1: same hour last week | 16.1% | −2.3% |
| B2: average of the last four weeks | 14.4% | −4.9% |
| **B3: weighted average of the last four weeks** | **14.2%** | −4.2% |
| LightGBM | 14.4% ✗ | **−6.5%** ✗ |

Compared with B3, the model's error was 1.4% **higher**. The 90% interval runs from 3.7% worse to 0.9%
better, so this test doesn't show a clear difference between them.

- **Every method forecast too few pickups.** One possible reason is that September was busier than the
  summer weeks they relied on. For LightGBM, minimising absolute error can also lower the total forecast. I
  haven't tested either explanation.
- **On Labor Day, every method struggled.** WAPE was 28% for LightGBM and 31% to 32% for the baselines. This
  check wasn't in the PRD. One holiday isn't enough to say the model handles holidays better.

### Routes

![Top 20 routes](results/figures/routes.png)

| Top five summer routes | Trips per morning, June–August | September |
|---|---|---|
| Saint Albans → Jamaica | 87 | 89 |
| Baisley Park → Jamaica | 72 | 78 |
| TriBeCa/Civic Center → West Chelsea/Hudson Yards | 69 | 76 |
| South Ozone Park → Jamaica | 62 | 63 |
| Bay Ridge → Sunset Park West | 52 | 56 |

- **The ranking held up.** Only Yorkville West → Midtown Center dropped out of the top 20 (39 to 34 trips
  per morning). Five of the 20 routes end in Jamaica.
- **The numbers are small.** The 20 routes average 38 to 87 trips per morning, or about 13 to 29 an hour.
  Each zone covers a whole neighbourhood, so those trips may start in different places and at different
  times.
- **Few riders asked to share.** In June–August, 0.2% to 6.1% of trips on these routes had a shared-ride
  request. That depends on price and on whether the app offered sharing, so it doesn't show whether people
  would share a shuttle.
- **These are short trips.** Median distances are 2.5 to 3.9 miles, close to my 2-mile minimum. A different
  minimum could change the list, and I haven't tested that.

## Decision

1. **Use the weighted four-week average (B3) for now,** not the LightGBM model. I identified B3 as the best
   baseline using September's results, and B2 was close behind. Check both on new data, and plan holidays
   separately.
2. **Treat the 19 steady routes as leads for research, not routes to launch.** Before any pilot, find out
   where people start and finish within each zone, when they travel, how they travel now and what they would
   pay.

## What this can't show

- Demand for buses, the subway or other travel, or demand outside New York.
- People who wanted a ride but didn't get one, because the data includes only completed trips.
- Whether riders would switch to a shuttle, or whether a route would make money.
- Whether these results hold beyond this summer and September.

## What I'd do next

- Test the baselines on October and later months, with the bar set first.
- Test whether holidays, weather, events and the September change improve forecasts, using more than one
  year of data.
- Compare the routes with existing bus and subway service, then ask commuters about them.

## Reproduce

```bash
pip install pandas numpy polars pyarrow lightgbm matplotlib requests
python -P projects/14-mobility-demand/run.py --check   # tests the code; shows no September results
python -P projects/14-mobility-demand/run.py           # about 2 GB of trip files
```

TLC sometimes revises its files. The sizes of the files I used are in `results/metrics.json`.
