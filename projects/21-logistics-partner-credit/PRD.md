# PRD: Can loan records show which logistics businesses are likely to repay?

Akshay Dhar · 2 December 2026 · Status: v1, committed on its own before any code existed and before any loan file
was downloaded or opened.

> Problem brief: "Supply Chain Optimization" (Porter) from the Scaler DSML project catalogue. Built independently on
> public data; no affiliation with Porter or the U.S. Small Business Administration (SBA).

## Problem

The brief: "Improve supply chain efficiency and qualify logistics partners based on loan performance data."

Suppose a logistics platform wants to offer working capital to the trucking and transport businesses it works with,
or to choose partners who are likely to stay in business. **It needs to know, at the time a loan is approved,
which businesses are likely to repay, and whether a model does better than the price the lender already charged.**

1. Does a model rank logistics businesses' loans by risk better than simple methods?
2. If the riskiest 20% were declined, would it avoid clearly more of the loans that went bad?
3. Are its predicted numbers of bad loans close to what happened?

**This project can't test two parts of the brief:**

- **Supply chain efficiency.** I haven't found delivery or shipment data I can recommend. This project only covers
  the loan half of the brief.
- **Porter's own partners or India.** The data is about US small businesses with loans backed by the SBA. The
  method could transfer, but the results won't.

## What had been seen before this was written

- **The SBA's dataset page** for "7(a) & 504 FOIA" on data.sba.gov: its description, file names and dates, and its
  licence ("U.S. Government Works").
- **The SBA's data dictionary** (`7a_504_foia_data_dictionary.xlsx`, 24,529 bytes, downloaded on 2 December 2026):
  every field name and definition.
- **Project 04** used an older copy of SBA 7(a) data, with loans approved up to FY2014. It filtered the data to
  FY2000–2007 straight away, and saved nothing about later years.
- **Not seen:** any row, count or summary from the file used here.

## Data (real)

**[7(a) & 504 FOIA](https://data.sba.gov/dataset/7a-504-foia)** from the U.S. Small Business Administration,
licensed as "U.S. Government Works". Only the 7(a) file for FY2010–FY2019, as of 30 September 2026, is downloaded.
This computer's scripted connections to data.sba.gov fail, so the file is downloaded through the browser with
Akshay's approval, and its size and SHA-256 code are recorded.

- **Population:** 7(a) loans to businesses whose NAICS code starts with **48 or 49** (transportation and
  warehousing), approved in **FY2010–FY2015**. Cancelled loans (`CANCLD`) and undisbursed loans (`COMMIT`) are left
  out, because they never had a chance to be repaid or go bad.
- **Outcome:** the loan was **charged off within 48 months of approval** (`ChargeOffDate` minus `ApprovalDate`).
  All other loans count as not charged off, including loans still being repaid (`EXEMPT`) and loans paid in full.
  48 months after the last approval in FY2015 is September 2019, so **every outcome window ends before COVID-19
  relief started.** The data is as of 30 September 2026, so every window is complete.
- **Split by approval year:** train on **FY2010–FY2012**, choose settings on **FY2013**, then train the final models
  on FY2010–FY2013 and test them once on **FY2014–FY2015**.
- **Personal details:** borrower names, street addresses, cities and zip codes are removed as the file is read.
  Some borrowers are individuals. No borrower or loan rows are published, only totals and scores.

### Inputs (known when the loan was approved)

Loan amount, the share guaranteed by the SBA, the initial interest rate, fixed or variable rate, processing method,
revolving line or term loan, business type, business age, franchise or not, the first four digits of the NAICS code,
project state, jobs supported (self-reported by the lender) and whether there was collateral.

**Left out, and why:**

- **Loan term.** In project 04, the recorded term gave the outcome away. It isn't used to choose loans or as an
  input.
- **Lender fields** (`LocationID` and bank details). They describe the lender the loan is assigned to now, which
  can change after approval.
- **Anything recorded after approval:** disbursement date, secondary-market sale, loan status, paid-in-full and
  charge-off dates and amounts.
- **County, congressional district and SBA district office.** State is kept instead.
- **Any input missing for more than half of the training loans** is dropped. The check shows how many were missing.

## Methods

**Simple methods:**

- **B1, interest rate:** a higher initial interest rate means higher risk. It reflects the lender's own judgement and
  needs no training. Ties are broken at random (seed 42).
- **B2, scorecard:** logistic regression on loan amount (log), guaranteed share, business type, business age,
  franchise, revolving line, fixed or variable rate and collateral. Its regularisation strength C is chosen from
  0.001, 0.01, 0.1, 1, 10 and 100.

**Model:** LightGBM on all the inputs above, with a learning rate of 0.03, 15 leaves, at least 50 loans in each leaf,
and seed 42. The number of trees is chosen from 50, 100, 200, 400, 800 and 1,600.

**Choosing settings:** each method's setting is the one with the highest AUC on FY2013. Ties go to the simpler one
(smaller C or fewer trees). **If either method's best setting is at the end of its range, the test loans aren't
scored, and Akshay is asked what to do.** Then B2 and the model are trained again on FY2010–FY2013 with those
settings.

## Tests, with rules set in advance

The final models are scored **once** on FY2014–FY2015 loans.

**Enough data:** the test loans must include at least 1,000 loans and 100 that were charged off within 48 months.
Otherwise, the result is **"not enough to test"**, and no test passes.

**The better simple method** is chosen using the test loans, separately for tests 1 and 2. This makes the tests
harder for the model.

**Test 1: does it rank risk better?** The model's AUC is at least **0.03** higher than the better simple method's,
and the bottom of the 90% interval for the difference is above zero.

**Test 2: would it avoid more bad loans?** Declining the riskiest 20% of test loans by each method, the model's
declined loans include at least **5 percentage points** more of the charged-off loans than the better simple
method's, and the bottom of the 90% interval for the difference is above zero.

**Test 3: are its numbers right?** The model's predicted number of charged-off loans is between **75% and 125%** of
the actual number.

Intervals are 90%, from 2,000 resamples of the test loans (seed 42). The models aren't trained again.

**These limits are my judgements, not measured facts.**

| Result | Decision |
|---|---|
| Test 1 fails | Don't claim that the model ranks risk better than these simple methods. |
| Test 2 fails | Don't use it to decline loans or partners: the price already does about as well. |
| Test 3 fails | Don't use its numbers to set limits or prices without recalibrating them on newer loans. |
| All three pass | It's worth testing on newer loans and on a logistics platform's own partner data. **It's not ready for use.** |

Nothing is changed and run again because of a result. If a bug is found, its fix is explained in a dated note, and
both versions are reported if results had already been seen.

## Other results (these don't affect the tests)

- AUC, average precision and the share of charged-off loans and charged-off dollars caught when declining the
  riskiest 10%, 20% and 30%, for every method.
- Charge-off rates by approval year and by NAICS subsector (for example trucking), in the training and test loans.
- Predicted against actual charge-off rates by tenth of predicted risk.
- Which inputs the model relied on most. This doesn't show what causes charge-offs.

## Before the scored run

Akshay approves each step separately. No downloaded code is run, and there's no "passed" file.

**Step 1, `--check`:** reads the downloaded file, then runs the checks below. **If every check passes,** it chooses
the settings and saves the plan, which includes the file's SHA-256 code. **It doesn't score the test loans or
count their charge-offs.** Every check result is printed and saved, including failures:

1. **Examples worked out by hand:** the outcome window, the NAICS filter, the split by year, the inputs left out,
   the tie-breaking rules, choosing settings, the end-of-range rule, the enough-data rule, the intervals and all
   three tests.
2. **The file:** its columns must match the dictionary's 7(a) fields, it must have one `AsOfDate`, and its approval
   years must cover FY2010–FY2019. The counts of loans in each year and group are shown.
3. **The outcome:** in training and FY2013 loans, at least 99% of loans with a charge-off date must have the status
   `CHGOFF`, and no charge-off can come before approval. Training must have at least 100 charged-off loans, and
   FY2013 at least 30.
4. **Leaks:** using training loans only, no single input may reach an AUC above **0.80** on its own, and the model's
   FY2013 AUC must not be above **0.90**. Either would suggest that an input gives the outcome away, so the check
   stops and Akshay is asked.
5. **Made-up data:** the model must find a planted pattern (AUC at least 0.75), and not find one when the labels
   are shuffled (AUC between 0.45 and 0.55).

**Step 2, the scored run:** repeats the checks, confirms that the plan is committed and unchanged and that the file
matches its SHA-256 code, then scores the test loans once.

## What this can't show

- **Supply chain efficiency,** as explained above.
- **How Indian logistics businesses would do.** This is US data, before 2020.
- **Applicants who were turned down.** The data only has approved loans, so the model only learns from businesses
  that lenders were already willing to lend to.
- **What causes charge-offs.** The inputs are associations, not causes.
- **Losses after 48 months,** or how much was recovered.
- **Whether jobs supported or other self-reported fields are accurate.** The SBA says it doesn't check them.
- **How it would work today.** Rates, rules and the economy have changed since 2015.

## Rights and privacy

The SBA lists the data as "U.S. Government Works". The data isn't shared here. Borrower names and addresses are
removed as the file is read, nobody will try to identify a borrower, and only totals and scores are published.
