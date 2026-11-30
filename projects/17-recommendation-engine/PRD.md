# PRD: What should this viewer watch next?

Akshay Dhar · 25 November 2026 · Status: v1, written after reading the dataset's README and before
any model or baseline was scored

> Problem brief: "Recommendation Engine" (Zee) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with Zee.

## Problem

A streaming service has a home-screen row of 10 titles per viewer. A good row gets clicked and
watched. A bad one teaches viewers to scroll past it. The brief: "build a recommendation system to
deliver personalised content suggestions and improve user experience." The honest question for a
PM is **how much personalisation beats "show everyone what's popular right now"**, because
popularity is cheap, explainable and often hard to beat.

## Data (real)

**MovieLens 1M** (GroupLens): 1,000,209 ratings (1–5 stars) from 6,040 real users on 3,706 movies,
2000–2003, with user age, gender, occupation and zip code, and movie genres. Zee's own Scaler case
study uses this dataset.

## Evaluation design (the part most demos get wrong)

- **Global time split, not random.** Train on ratings before the 80th-percentile timestamp; test on
  later ratings. A random split lets the model "see the future", which inflates every
  collaborative method.
- **Task:** for each test user (≥ 5 training ratings and ≥ 1 test rating of 4–5 stars), recommend 10
  movies they hadn't rated before the cut-off. A hit is a test-period 4–5★ rating.
- **Model choice:** a validation slice (the last 10% of the training period) picks the candidate
  and its hyper-parameters. The test period is scored once.

## Candidates

- **Popularity (baseline):** the most-rated movies in the last 90 days of training, excluding what
  the user has seen.
- **Item-kNN:** cosine similarity on the implicit user × item matrix.
- **EASE** (Steck 2019): a closed-form linear item-item autoencoder, a strong simple baseline in
  the literature.

## Success metric and gate (fixed before results)

- **Primary: NDCG@10 on the test period.** Recall@10, catalogue coverage and cold-user results are
  reported too.
- **Gate: personalisation ships only if the chosen model's NDCG@10 beats popularity by ≥ 20%
  relative, with a 90% bootstrap CI (users resampled) above zero.** Otherwise the row stays "popular
  now" and the money goes elsewhere.

## Out of scope

Watch-time objectives, A/B testing the row (the real final gate), content cold-start for new
titles, and fairness to new or niche content (coverage is reported).

## Corrections (29 November 2026)

Added after the results. The text above is unchanged.

- The status line is wrong. I had **not** read the dataset's README. I knew the file layout, and had only
  downloaded the zip. No model or baseline had been scored.
- "Zee's own Scaler case study uses this dataset" is from memory and has not been verified.
