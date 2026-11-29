# PRD: Which card transactions should a fraud team check first?

Akshay Dhar · 29 November 2026 · Status: v1, committed on its own before any code existed, before the
dataset was downloaded and before anything was run.

> Problem brief: "Fraud Detection" (PayPal) from the Scaler DSML project catalogue. Built independently on
> public data; no affiliation with PayPal.

## What had been seen before this was written

- **The public listings** for the dataset on Kaggle and OpenML: the description, column names, licence,
  284,807 transactions, 492 frauds, and two days in September 2013.
- **The file details for TensorFlow's public copy:** its size (150,828,752 bytes, the same as on Kaggle's
  listing) and its MD5 code, which can be used to check the download. **No transactions have been
  downloaded or opened.**
- **From general knowledge, not checked for this project:** this is a widely used dataset. I remember that
  gradient boosting often does well on it, that results on random splits often catch about three quarters of
  fraud or more, that it has duplicate rows, and that about 200 frauds are on the second day. **So I expected
  the candidate model to do well, and this may have influenced the pass marks.**
- **Not seen:** any transaction, any result on this data for this project, or the number of frauds on each
  day.

## Problem

A fraud team can check only a small share of transactions. If it checks the wrong ones, it misses fraud and
bothers honest customers. The brief: "detect unauthorised transactions and keep users secure through
predictive machine learning algorithms."

**Question:** if the team can check **0.25% of a day's transactions** (about 1 in 400), can gradient boosting
find clearly more fraud than simpler methods, and enough to be worth a pilot?

## Data (real)

**Credit Card Fraud Detection** from the Machine Learning Group at ULB and Worldline
([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), [OpenML](https://www.openml.org/d/1597)):
two days of European card transactions. Please cite Dal Pozzolo, Caelen, Johnson and Bontempi, *Calibrating
Probability with Undersampling for Unbalanced Classification*, IEEE CIDM 2015.

- **Columns:** `Time` (seconds since the first transaction), `Amount`, `Class` (1 means fraud) and `V1` to
  `V28`. The owners used PCA to turn the original details into those 28 numbers, to protect confidentiality.
- **Download:** Kaggle needs an account, so I use [TensorFlow's public
  copy](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). The check confirms its
  size and MD5 code. This shows that it's the copy TensorFlow published. The matching size suggests it's the
  same as Kaggle's file, but doesn't prove it.
- **Licence:** Kaggle lists "Database: Open Database, Contents: Database Contents". OpenML lists "Public".
  The open database licence allows public use with credit, and has rules for sharing the data or a changed
  version. **I don't share any data,** only results and charts, with credit. This isn't legal advice.

## Making the test fair

- **Exact duplicate rows** (every column the same, including `Time` and `Class`) are removed before the split,
  keeping the first one.
- **Training:** the first day (`Time` below 86,400 seconds). **Test:** the second day (86,400 and above),
  scored once.
- **Choosing settings (first day only):** models train on the first 16 hours (below 57,600 seconds) and are
  compared on the next 8. The chosen versions are then trained again on the whole first day.
- **Inputs:** `V1` to `V28` and log(1 + `Amount`). `Time` isn't used, because second-day values never appear
  in training. Nothing is calculated across transactions, so later transactions can't affect an earlier one's
  inputs.
- **Minimum data:** at least **100 frauds on the second day** after duplicates are removed. If there are
  fewer, the checks fail and the model isn't scored on the second day. The checks show this count. They don't
  show any other second-day results.

## What's compared

- **B1:** check the largest amounts first.
- **B2:** logistic regression, with inputs scaled using the training data. Eight options: C of 0.01, 0.1, 1 or
  10, each with and without balanced class weights.
- **Candidate:** LightGBM. Eight options: 200 or 500 trees, 7 or 31 leaves, and at least 20 or 100 rows per
  leaf. Fixed settings: learning rate 0.05, 80% of rows and columns for each tree, L2 penalty 5, seed 42, and
  one processor thread, so reruns are more likely to match.

B2 and the candidate each get eight options, so **they have the same number of chances to improve**. For
each, the option with the highest average precision on the last 8 hours of the first day is used. Ties go to
the option listed first. For B2, the order is C from low to high, without balanced weights first. For the
candidate, it's fewer trees, then fewer leaves, then fewer rows per leaf.

**Number of checks:** 0.25% of second-day transactions, rounded up. They're the ones with the highest scores.
Ties are broken at random, using the same random order (seed 42) for every method, so each method checks
exactly the same number.

## Tests (both must pass)

"Fraud caught" means the share of second-day fraud cases among the transactions checked. Intervals are 90%,
from 2,000 bootstrap resamples (seed 42). Second-day transactions are put in one-hour blocks, and whole
blocks are resampled. Each resample chooses the top 0.25% again. With about 24 blocks, the intervals are
approximate.

1. **Better than simpler methods:** the candidate catches at least **5 percentage points** more fraud than
   the better of B1 and B2, and the interval for the difference is above zero. Choosing the better one on the
   test day makes this harder for the candidate.
2. **Good enough:** the candidate catches at least **75%** of fraud, and the lower end of its interval is at
   least **70%**.

**If both pass,** the model is worth a pilot where it ranks transactions **for people to check**. **It must
not block payments or close accounts automatically.** The pilot would also need a random sample of other
transactions, to measure the fraud it misses. **If either fails,** it shouldn't be piloted.

Also reported, without affecting the tests:

- average precision;
- **precision:** the share of checked transactions that are fraud. With this many checks, it can't go above
  the number of frauds divided by the number of checks;
- **fraud value caught:** the share of fraud by amount. The amounts' currency isn't assumed;
- **fraud caught without repeated inputs:** for each method, the main result after removing second-day
  transactions whose `V1` to `V28` and `Amount` all match a first-day transaction. The number of checks is
  recalculated. The number removed is reported. This shows whether repeated transactions helped the results.

## Before the scored run

Akshay approves the checks and the scored run separately. No downloaded code is run, and there's no "passed"
file. The scored run repeats every check and stops if any fail.

**Every check result is printed and saved, including failures:**

1. Small examples worked out by hand: choosing transactions to check (including ties), fraud and value
   caught, removing duplicates, the time split, hourly blocks, and inputs.
2. **The download:** its size and MD5 code.
3. **The data matches its listing:** the columns, 284,807 rows, 492 frauds, no missing values, only 0 or 1 in
   `Class`, no negative amounts, and times in order within two days. If it doesn't match, the checks fail and
   the remaining ones don't run. Then Akshay is asked what to do.
4. **Inputs:** changing `Time` and `Class` doesn't change them.
5. **At least 100 second-day frauds.** The second day is then discarded for the rest of the checks.
6. **Shuffled labels, using the first day only:** the candidate's first option trains on the first 16 hours
   and is tested on the next 8. It should find no pattern (AUC between 0.40 and 0.60).

The checks also show how all 16 model options and B1 do on the last 8 hours of the first day. **So those
results will be seen before the scored run. They're only used to choose the options described above. They
won't be used to change the inputs, options, tests or pass marks.** If a check finds a bug, the fix and the
reason for it are added here before the scored run.

## What this can't show

- **Whether it keeps working.** This is one second day, right after the training day, in 2013. Fraud changes
  over time, so later weeks or months could be very different.
- **How it would work with real delays.** Fraud is often confirmed days or weeks later. Here, the model uses
  every first-day label straight away, **which a real team couldn't do**. Results are likely to look better
  than they would in practice.
- **Whether the PCA used the second day.** The listings don't say. If it did, information from the test day
  is already in the inputs, and it can't be removed.
- **Results for separate cards or customers.** There are no card IDs, so the same card or the same fraud
  attack could appear on both days.
- **Why a transaction looks suspicious.** The inputs don't show what they mean, so a reviewer can't be given
  a clear reason.
- **Whether it's fair to different customers,** or how many honest customers it would bother. There's no
  customer information.
- **How it would work at PayPal,** for other payment types, or with today's fraud.

## Privacy

The public data has no names, card numbers or account IDs. No transactions are published. Results are totals
and averages, and scores for individual transactions stay on this computer.

## Extra check added before any run (29 November 2026)

Added after the code was written, but before it was run and before the dataset was downloaded. The text
above is unchanged.

- For the intervals, choosing the top 0.25% again in every resample would be slow, so the code uses a faster
  calculation. **An extra check compares it with the direct method** on 200 small random examples with lots
  of tied scores. Examples with no frauds are skipped. At least 100 must be compared, and the results must
  match to within rounding (1e-12). Results are printed and saved like the others.
- If a resample of the second day has no frauds, "fraud caught" can't be calculated, so that resample is left
  out of the intervals. The results report how many were left out.

## Tougher comparison added after first-day results (29 November 2026)

Added after the checks had run and the first-day results had been seen, but before the code for this change
was written and before any method was scored on the second day. The text above is unchanged.

**This change breaks a rule above.** The PRD said first-day results wouldn't be used to change the options or
the plan. They led to this change. Akshay was told that and chose to make it.

**What had been seen:** everything in `results/check_results.json` (commit `c71355b`). This includes all 16
options' results on the first day's last 8 hours. For the second day, only the number of frauds (201) and
figures worked out from row counts had been seen: 139,490 transactions, 349 checks, and at most 57.6% of those
checks being fraud.

**Why:** B2's best option was C = 0.01, the lowest value it could try. Without balanced class weights, its
average precision kept improving as C got lower: 0.574 (C = 10), 0.577 (1), 0.595 (0.1) and 0.663 (0.01).
An even lower value might do better. If so, the candidate's lead over B2 could look bigger than it really is.
The range was too narrow, which was a mistake in the plan. Having eight options each didn't make it fair.

**What's added: B2+.** It's the same logistic regression as B2, but with 16 options: B2's eight, plus C of
0.0001, 0.0003, 0.001 and 0.003, each with and without balanced class weights. Its option is chosen in the same
way, using the first day only, and it's trained again on the whole first day. Ties go to the lower C, then to
the option without balanced weights. B2+ gets more options than the candidate, which helps B2+.

**What stays the same:** the inputs, B1, B2, the candidate and its options, how transactions are chosen, and
tests 1 and 2 with their pass marks. Test 1 still compares the candidate with the better of B1 and B2.

**Extra rule for recommending a pilot:** tests 1 and 2 must pass. The candidate must **also** catch at least
**5 percentage points** more fraud than B2+, and the 90% interval for that difference must be above zero. It
uses the same bootstrap resamples. **This rule can't turn a fail into a pass. It can only make a pilot harder
to recommend.** The results report tests 1 and 2, this extra rule and the pilot decision separately.

**If B2+ chooses C = 0.0001,** again the lowest value it can try, the results will say that it may still be at
a disadvantage, so the lead over it may not be reliable. **No more values will be added after that.**

**Before the final test:** the updated checks are approved and run again. They now show results for all three
models, and whether B2+ chose its lowest C. Two of their examples change: one confirms that B2+ includes every
B2 option, and one confirms how many different options each model has. Then the final test is approved
separately. The earlier check results stay in Git history (`c71355b`).
