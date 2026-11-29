# Which card transactions should a fraud team check first?

*Comparing LightGBM with simpler methods on two days of real card transactions*

> Problem brief: "Fraud Detection" (PayPal) from the Scaler DSML project catalogue. Built independently on
> public data; no affiliation with PayPal. [PRD](PRD.md) · [Code](run.py)

**Result:** **I don't recommend a LightGBM pilot.** When checking 0.25% of second-day transactions, it caught
**160 of 201 frauds (79.6%)**. That was enough to pass test 2. But both versions of logistic regression caught
slightly more (**164 and 165**), so LightGBM failed test 1 and the extra rule.

| | Result (90% interval) | Needed | |
|---|---|---|---|
| **Test 1:** LightGBM vs the better simpler method (B2) | **2.0 points less fraud caught** (4.3 less to 0.5 more) | at least 5 points more, with the interval above zero | ✗ Fail |
| **Test 2:** fraud LightGBM caught | **79.6%** (74.8% to 83.4%) | at least 75%, with the bottom of the interval at 70% or higher | ✓ Pass |
| **Extra rule:** LightGBM vs better-tuned logistic regression (B2+) | **2.5 points less fraud caught** (5.2 less to 0.5 less) | at least 5 points more, with the interval above zero | ✗ Not met |
| **Pilot recommendation** | **No** | pass both tests **and** meet the extra rule | |

**Two days of data from 2013 can't show how well any of these methods would work today.**

## The question

A fraud team can check only a small share of transactions. If it can check **0.25% of a day's transactions**
(about 1 in 400), can LightGBM find clearly more fraud than simpler methods, and enough to be worth a pilot?

## Data

**Credit Card Fraud Detection** from the Machine Learning Group at ULB and Worldline
([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), [OpenML](https://www.openml.org/d/1597)).
It has 284,807 transactions by European cardholders over two days in September 2013. 492 are fraud. Most
columns were transformed using PCA before release, to protect confidentiality.

Please cite Dal Pozzolo, Caelen, Johnson and Bontempi, *Calibrating Probability with Undersampling for
Unbalanced Classification*, IEEE CIDM 2015.

- I removed 1,081 exact duplicate rows before splitting the data.
- **First day (training):** 144,236 transactions, including 272 frauds.
- **Second day (test):** 139,490 transactions, including 201 frauds. Checking 0.25% means 349 transactions, so
  **at most 57.6% of those checks could be fraud**, even with perfect choices.
- I used TensorFlow's public copy. Its size and MD5 code match the ones published with that copy. Its size also
  matches Kaggle's listing, but that doesn't prove the files are the same.

**Licence:** Kaggle lists "Database: Open Database, Contents: Database Contents". OpenML lists "Public". I share
results and charts, not the data. *This project's results and charts use information from Credit Card Fraud
Detection, which is made available under the [Open Database License
(ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).* This isn't legal advice.

## What I did

- **Set the plan first.** I committed the [PRD](PRD.md) before writing any code or downloading the data. The
  code was committed before it ran. I approved each set of checks and the final test separately.
- **Split the data by time.** The models trained on the first day and were scored once on the second. They don't
  use the time or fraud label as inputs. No second-day transaction has the same inputs as a first-day one.
- **Compared four methods:**
  - **B1:** check the largest amounts first.
  - **B2:** logistic regression with 8 settings.
  - **B2+:** logistic regression with 16 settings.
  - **LightGBM (the candidate):** 8 settings.
- **Chose settings using only the first day.** Models trained on its first 16 hours and were compared on its last
  8. The chosen versions then trained on the whole first day.
- **Broke ties the same way for every method.** They used the same random order, so every method checked exactly
  349 transactions.

### I changed the plan after seeing first-day results

The first check showed that B2 had chosen **the lowest C value it could try**, so a lower one might do better.
My range was too narrow, and LightGBM's lead could have looked bigger than it really was. I had said first-day
results wouldn't change the plan. **I broke that rule** by adding:

- **B2+:** logistic regression with lower C values to try.
- **A rule that could only make a pilot harder to recommend:** LightGBM also had to clearly beat B2+.

Tests 1 and 2 didn't change. I committed the PRD note explaining all this before changing the code. On the first
day's last 8 hours, the change cut LightGBM's lead over logistic regression from 0.136 to 0.053 (average
precision). **It didn't decide the result:** on the second day, LightGBM also did worse than the original B2.

With balanced class weights, B2+ did best at its lowest C. A lower value might improve that version, but another
version had already done better, and I had said I wouldn't add more values.

## Results

![Fraud caught by each method](results/figures/fraud_caught.png)

| Second day, checking 349 transactions | Frauds caught (of 201) | 90% interval | Checks that were fraud | Fraud value caught | Average precision |
|---|---|---|---|---|---|
| B1. Largest amounts first | 1 (0.5%) | 0.0% to 1.5% | 0.3% | 8.1% | 0.002 |
| B2. Logistic regression | 164 (81.6%) | 76.4% to 85.2% | 47.0% | 63.0% | 0.727 |
| B2+. Logistic regression, 16 settings | **165 (82.1%)** | 77.3% to 86.4% | 47.3% | 64.0% | **0.809** |
| **LightGBM (candidate)** | 160 (79.6%) | 74.8% to 83.4% | 45.8% | 62.9% | 0.768 |

- **The three trained models were close.** LightGBM missed 41 frauds, B2 missed 37 and B2+ missed 36. The test
  doesn't show a clear difference between LightGBM and B2. Against B2+, the interval is just below zero, so
  LightGBM did slightly worse. But that's only 5 cases on one day.
- **First-day results didn't predict the second day.** On the first day's last 8 hours, LightGBM had the best
  average precision (0.799, against 0.746 for B2+). On the second day, B2+ was ahead (0.809 against 0.768).
  Those 8 hours had only 81 frauds, and the scores used to choose the settings were slightly optimistic. Fraud
  may also have changed between the days. I haven't tested which of these explains it.
- **The order depends on how many transactions are checked.** In the chart below, the three models often swap
  places. I set 0.25% before seeing any results, and these results don't show which model would be best for a
  different number.
- **Many checks would still be on honest transactions.** Of LightGBM's 349 checks, 189 (54%) weren't fraud. Even
  perfect choices would include 148, because there were only 201 frauds.
- **They caught less of the fraud's value than its cases:** about 63% to 64% of the value, against 80% to 82% of
  cases. I chose cases as the main measure before seeing any results.
- **Choosing the largest amounts hardly worked:** it found only 1 fraud, although that was 8.1% of the fraud's
  total value.

![Fraud caught as more transactions are checked](results/figures/caught_by_checks.png)

**About the intervals:** they resample the second day's 24 one-hour blocks. There are only 24, so the intervals
are approximate. They don't show how much results might change on other days.

## Decision

**Don't pilot LightGBM.** It's more complex than logistic regression, and it didn't catch more fraud.

**This doesn't mean B2+ is ready to pilot either.** Its result would have met test 2's numbers, but the tests were
set for LightGBM, and I added B2+ after seeing first-day results. Logistic regression would be a sensible
starting point for **a new plan with newer data**. Changing a model and scoring this second day again wouldn't be
a fresh test.

Whichever method is used, it should only suggest transactions **for people to check**. It shouldn't block
payments or close accounts automatically.

## What this can't show

- **Whether it keeps working.** The test is one day, right after the training day, in 2013.
- **How it would work with real delays.** Fraud is often confirmed days or weeks later. These models use every
  first-day label straight away, so the results are probably better than they would be in practice.
- **Whether the PCA used the second day.** The listings don't say. If it did, information from the test day is
  already in the inputs, and I can't remove it.
- **Results for separate cards or customers.** There are no card IDs, so the same card or fraud attack could
  appear on both days.
- **Why a transaction looks suspicious.** The PCA inputs don't have clear meanings, so reviewers can't be given a
  useful reason.
- **Whether it treats different customers fairly.** There's no customer information.

## What I'd do next

- **Test across several weeks of newer data,** using only the fraud labels known at the time, and keeping each
  card's transactions together.
- **Try a wider range of settings for every method from the start,** and check that the best ones aren't at the
  edge of the range.
- **Agree the main measure with the fraud team:** cases, value or both, and how many transactions they can
  really check.
- **Check a random sample of other transactions in any pilot,** to measure the fraud the model misses.

## Privacy

The public data has no names, card numbers or account IDs. I don't publish any transactions, and scores for
individual transactions stay on my computer.

## Reproduce

```bash
pip install pandas numpy pyarrow scikit-learn lightgbm matplotlib requests
python -P projects/18-fraud-review/run.py --check   # downloads a 151 MB data file and runs the checks
python -P projects/18-fraud-review/run.py           # repeats the checks, then scores the second day
```
