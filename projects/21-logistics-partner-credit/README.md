# Can loan records show which logistics businesses are likely to repay?

*Ranking SBA-backed loans to US transport businesses, tested once on 5,998 loans from FY2014-FY2015*

> Problem brief: "Supply Chain Optimization" (Porter) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with Porter or the U.S. Small Business Administration (SBA).
> [PRD](PRD.md) · [Code](run.py)

**Result: the interest rate the lender charged already ranked risk best.** On loans the models had never seen, a
LightGBM model and a scorecard both did slightly worse than simply ranking loans by their interest rate. The model
also predicted too few charge-offs, because they became more common after the years it learned from. **All three
tests failed.**

| Test (rules set in advance) | Result on FY2014-FY2015 loans (90% interval) | Outcome |
|---|---|---|
| **1. Does it rank risk better?** Its AUC must be at least 0.03 higher than the better simple method's | **0.008 lower** (0.042 lower to 0.022 higher): 0.642 vs 0.650 for the interest rate | **Fail** |
| **2. Would it avoid more bad loans?** Declining the riskiest 20%, it must catch at least 5 points more of the charged-off loans | **5.7 points fewer** (11.5 fewer to 0.0): 34.9% vs 40.6% for the interest rate | **Fail** |
| **3. Are its numbers right?** Its predicted number of charge-offs must be 75% to 125% of the actual number | **71%:** it predicted 185, and 261 were charged off | **Fail** |

## The problem

The brief: "Improve supply chain efficiency and qualify logistics partners based on loan performance data." I
imagined a logistics platform that wants to offer working capital to trucking and transport businesses, or choose
partners that are likely to stay in business. **It needs to know, when a loan is approved, which businesses are
likely to repay, and whether a model does better than the price the lender already charged.**

**I couldn't test two parts of the brief:**

- **Supply chain efficiency:** I didn't find delivery or shipment data I could recommend, so this covers only the
  loan half of the brief.
- **Porter's partners or India:** the data covers US small businesses with loans backed by the SBA.

## Data

**[7(a) & 504 FOIA](https://data.sba.gov/dataset/7a-504-foia)** from the U.S. Small Business Administration, listed
as "U.S. Government Works". I used the 7(a) file for FY2010-FY2019, as of 30 September 2026 (255 MB, 545,751
loans). The SBA's site refused this computer's scripted connections, so I downloaded the file in a browser and
recorded its SHA-256 code.

- **Loans:** transport and warehousing businesses (NAICS codes starting with 48 or 49), approved in FY2010-FY2015.
  Cancelled and undisbursed loans were left out.
- **Outcome:** charged off within 48 months of approval. Every window ends by September 2019, before COVID-19
  relief started. Loans still being repaid or paid in full count as not charged off.
- **Split by approval year:**

| Part | Years | Loans | Charged off within 48 months |
|---|---|---|---|
| Train | FY2010-FY2012 | 4,574 | 134 (2.9%) |
| Choose settings | FY2013 | 1,780 | 70 (3.9%) |
| **Test** | **FY2014-FY2015** | **5,998** | **261 (4.4%)** |

- **Trucking dominates:** 64% of FY2010-FY2013 loans and 73% of test loans were to trucking businesses (NAICS 484).
- **Personal details:** the file includes borrower names and addresses, and some borrowers are individuals. Those
  columns were never read. Only totals and scores are published.

## What I did

- **Set the rules first.** I committed the [PRD](PRD.md) before writing any code or downloading the loan file. I
  approved the download and the checks, and then the scored run, separately.
- **Used only what's known at approval:** loan amount, the share guaranteed by the SBA, the initial interest rate,
  fixed or variable rate, processing method, revolving line or term loan, business type and age, franchise,
  industry, state, jobs supported and collateral. **I left out the loan term,** because it gave the outcome away in
  project 04, as well as lender fields that can change after approval and anything recorded later.
- **Compared three methods:**
  - **B1, interest rate:** loans with higher rates count as riskier. This reflects the lender's own judgement.
  - **B2, scorecard:** logistic regression on loan size, guaranteed share, business type and age, franchise,
    revolving line, rate type and collateral.
  - **LightGBM** on all the inputs.
- **Checked the data and code before training on real loans.** All 33 examples worked out by hand were correct.
  The model found a planted pattern in made-up data (AUC 0.82), and nothing when the labels were shuffled (0.48). The
  file's 42 columns matched the SBA's data dictionary. The highest AUC for a single input on its own was 0.653, for
  processing method (the limit was 0.80), which suggests none gave the outcome away.
- **Chose settings on FY2013 only:** C = 1 for the scorecard and 100 trees for LightGBM, both inside their ranges. On
  FY2013, LightGBM was already the weakest (AUC 0.572, against 0.625 for the interest rate and 0.653 for the
  scorecard). The plan didn't allow changing the model because of this.
- **Scored the test loans once,** after training the final models on FY2010-FY2013. Intervals come from 2,000
  resamples of the test loans.

## Results

![AUC and bad loans caught by each method](results/figures/methods.png)

| FY2014-FY2015 loans | B1. Interest rate | B2. Scorecard | LightGBM |
|---|---|---|---|
| AUC | **0.650** | 0.643 | 0.642 |
| Average precision | **0.079** | 0.066 | 0.072 |
| Charged-off loans caught, declining the riskiest 10% | **21.8%** | 18.0% | 19.2% |
| Declining the riskiest 20% | **40.6%** | 32.6% | 34.9% |
| Declining the riskiest 30% | **53.6%** | 47.9% | 49.0% |
| Charged-off dollars caught, declining the riskiest 20% | 23.4% | 19.2% | **24.5%** |

- **The price did best.** Ranking by the interest rate caught the most charged-off loans at every cut-off. The
  lender's rate already reflects much of what these inputs show.
- **All three methods were weak.** An AUC of 0.65 is only modestly better than chance (0.50).
- **Declining by any of these scores caught a smaller share of charged-off dollars than of charged-off loans.** For
  example, the interest rate caught 40.6% of the loans but 23.4% of the dollars, so the flagged loans tended to be
  smaller. LightGBM caught slightly more dollars than the interest rate at 20%, but I didn't test that difference.
- **The inputs LightGBM relied on most** were loan amount, state, interest rate and jobs supported. This doesn't
  show what causes charge-offs.

![Predicted and actual charge-offs by tenth of predicted risk](results/figures/calibration.png)

**Charge-offs became more common after the training years:** 2.5% to 3.4% of loans approved in FY2010-FY2012, then
3.9% in FY2013, 4.0% in FY2014 and 4.6% in FY2015. The model learned from the earlier years, so it predicted too
few charge-offs in nine of the ten groups. Trucking loans went from 3.5% in FY2010-FY2013 to 4.5% in the test
years. I haven't tested why rates rose.

## Decision

1. **Don't claim that the model ranks risk better than the interest rate.** It was 0.008 lower, and it needed to be
   0.03 higher.
2. **Don't use it to decline loans or choose partners.** Declining the riskiest 20% by interest rate caught more of
   the charged-off loans.
3. **Don't use its numbers to set limits or prices** without recalibrating them on newer loans.
4. **For a logistics platform,** the lender's price is a useful first signal. A model would need information the
   lender doesn't already price in, such as the platform's own records of a partner's deliveries and payments, and a
   fresh test.

## What this can't show

- **Supply chain efficiency,** as explained above.
- **How Indian logistics businesses would do.** This is US data, before 2020.
- **Applicants who were turned down.** The data has only approved loans.
- **What causes charge-offs.** The inputs are associations, not causes.
- **Losses after 48 months,** or how much was recovered.
- **Whether jobs supported and other self-reported fields are accurate.** The SBA says it doesn't check them.
- **How it would work today.** Rates, rules and the economy have changed since 2015.
- **About the intervals:** they resample test loans. They don't cover changes over time, which turned out to matter.

## Reproduce

Download "FOIA - 7(a) (FY2010-FY2019)" from the [SBA's dataset page](https://data.sba.gov/dataset/7a-504-foia) and
put the CSV in `data/raw/sba_foia/` (the code expects exactly one CSV there). The files are updated every quarter,
so a newer file will have a different SHA-256 code and slightly different numbers.

```bash
pip install numpy pandas scikit-learn lightgbm matplotlib
python -P projects/21-logistics-partner-credit/run.py --check   # runs the checks, chooses settings and saves the plan
python -P projects/21-logistics-partner-credit/run.py           # repeats the checks, then scores the test loans once
python -P projects/21-logistics-partner-credit/charts.py        # redraws the charts without scoring again
```
