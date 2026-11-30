# What should this viewer watch next?

*Top-10 recommendations on MovieLens 1M, tested on the future, not a random split*

> Problem brief: "Recommendation Engine" (Zee) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with Zee. [PRD](PRD.md) · [Code](run.py)

**Result:** With the test set placed *after* the training data in time, the best personalised model
(EASE) scored **NDCG@10 0.216**. Simply showing **what's popular right now** scored **0.209**. That's
+3% (90% CI −2% to +9%) against a +20% bar, so the gate **failed**. Personalisation's real
contribution is **breadth**: its top-10 rows cover **19%** of the catalogue, against **3%** for
"popular now", at the same accuracy.

## The question

A home-screen row has 10 slots. **How much does a personalised model beat "popular right now"?**
The answer decides whether a recommender team is worth funding before anything else on the roadmap.

## Data

**[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)** (GroupLens): 1,000,209 ratings
from 6,040 real users on 3,706 movies, 2000–2003.

**Terms (from the README in the dataset's ZIP file):** the data can be used for research. Commercial use and
sharing the data both need permission. This is a non-commercial portfolio project, and it doesn't share the
data. The University of Minnesota and GroupLens don't endorse it.

**Citation:** F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM
Transactions on Interactive Intelligent Systems (TiiS)* 5, 4, Article 19 (December 2015), 19 pages.
[DOI 10.1145/2827872](https://doi.org/10.1145/2827872)

**Removed on 30 November 2026:** an example showing one anonymous user's films, because sharing the data needs
permission. It was removed from this page, the code and the saved results. It wasn't used for any score or
chart. Nothing was rerun, and no other saved numbers changed.

## What I did

- **Global time split:**
  - train on ratings before 2 Dec 2000 (the 80th-percentile timestamp);
  - test on everything after;
  - 1,114 test users with ≥ 5 training ratings and ≥ 1 later 4–5★ rating.
- A random split would let a model learn from ratings made after the ones it's tested on.
- **Candidates:**
  - "popular now": most-rated in the last 90 days of training, minus what the user has seen;
  - item-kNN (cosine);
  - EASE, a closed-form linear item-to-item model (Steck, 2019).
- **Model and hyper-parameter choice on a validation slice** (the last 10% of the training
  period). The test period was scored once.
- **Gate (set in the [PRD](PRD.md)):** NDCG@10 ≥ popularity + 20% relative, with a user-bootstrap
  CI above zero.

## Results

| Test period (1,114 users) | NDCG@10 | Recall@10 | Catalogue coverage of top-10s |
|---|---|---|---|
| **Popular now** | 0.209 | 0.209 | **3.3%** |
| Item-kNN | 0.194 | 0.187 | 19.7% |
| **EASE** (chosen on validation) | **0.216** | 0.206 | **19.2%** |

- **On the validation slice, popularity beat every personalised model** (0.170 vs 0.137 for the
  best EASE). On test, EASE edged ahead, but within noise.
- **EASE may be under-tuned.** The best setting on validation (λ = 1500) was the largest I tried, so a
  larger value might do better. I had already scored the test period, so I haven't tuned it further.
  The fair retest is on new data.
- **The small gain sits with lighter users.** For users with fewer than 50 past ratings (20% of the
  test set), EASE scored 0.234 against 0.216 for popularity. For heavy users it was 0.212 vs
  0.207.

![By history](results/figures/ndcg_by_history.png)

## Decision

**Don't promise an accuracy win from personalisation; sell it on discovery.** Lead with a "Popular
now" row (cheap, explainable, as accurate) and add a personalised "Because you watched…" row (EASE,
one matrix inverse per night). That surfaces 6× more of the catalogue, which matters for a service
paying for a large content library. The real gate is then an online A/B test on watch time per
session and the share of the catalogue watched.

## What I'd do next

- Optimise for watch time and completion rather than ratings, using a streaming service's own
  event logs.
- Add content features (genre, language, cast) for new titles. Collaborative models can't recommend
  what nobody has watched yet.
- Use a time-decayed popularity and session-aware models (sequence models). Recency is the signal
  that won here.

## Reproduce

```bash
pip install pandas numpy scipy matplotlib requests
python -P projects/17-recommendation-engine/run.py   # 6 MB zip, ~20 s
```
