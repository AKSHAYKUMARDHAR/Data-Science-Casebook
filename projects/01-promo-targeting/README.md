# Who should get the promotion?

*A/B readout and uplift targeting on a real 64,000-customer e-mail test*

> Problem brief: "Marketing Strategy" (Target) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with Target. [PRD](PRD.md) · [Code](run.py)

**Result:** Both promotions worked, and the men's e-mail worked best: +$0.77 spend per customer
against no e-mail (95% CI +$0.49 to +$1.05). The uplift model I built to choose each customer's
e-mail **failed its gate**. On the held-out half it earned **$0.32 less per customer** than sending
everyone the men's e-mail (90% CI −$0.62 to −$0.03). The recommendation is the simple rule.

## The question

A retailer can send a promotion to everyone, to no one, or to a chosen list. The brief asks for the
best strategy for offering promotions, using A/B testing. In product terms: **which promotion, if
any, should each customer get, and is a model better than one rule for everyone?**

## Data

[Kevin Hillstrom's MineThatData e-mail test](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
(2008): **64,000 real customers** of a US retailer, split at random into three arms: a men's
merchandise e-mail, a women's merchandise e-mail and no e-mail. Visits, purchases and spend were
then tracked for two weeks. Features: recency, past-year spend, men's/women's buyer flags, zip-code
type, new-customer flag and channel. These are merchandise promotions, not coupons, but the decision
has the same structure.

**Terms (checked 30 November 2026):** the post doesn't state a licence. It encouraged people to write up
their analysis and share their findings. This project publishes totals and charts, not customer rows, and
doesn't share the data file.

## What I did

1. **Checked the split before reading results.** The arm counts are 21,306 / 21,307 / 21,387, and
   the sample-ratio test gives p = 0.90, so the randomisation looks healthy.
2. **Read the test.** I measured each e-mail's effect on visit, conversion and spend against no
   e-mail, with 95% confidence intervals.
3. **Built a targeting policy.** I fitted gradient-boosted models (a T-learner) on half the customers
   to predict each customer's spend under each arm. Each customer gets the arm with the highest
   predicted spend net of a $0.10 send cost.
4. **Scored it on the other half, which the models never saw.** Assignment was random with known
   probabilities (1/3 each), so inverse-propensity weighting gives an unbiased estimate of any
   policy's spend. The gate was set in the [PRD](PRD.md) before any results: ship the model only if
   it beats the best blanket rule and the 90% bootstrap CI of the gap is above zero.

## Results

![A/B readout](results/figures/readout.png)

| Effect vs no e-mail (2 weeks) | Men's e-mail | Women's e-mail |
|---|---|---|
| Visit rate | +7.7 pts (10.6% → 18.3%) | +4.5 pts |
| Conversion | +0.68 pts (0.57% → 1.25%) | +0.31 pts |
| Spend per customer | **+$0.77** [0.49, 1.05] | +$0.42 [0.17, 0.68] |

**Policy comparison on the held-out half** (incremental value per customer, after a $0.10 send
cost):

| Policy | Value per customer |
|---|---|
| Everyone gets the men's e-mail | **+$0.73** |
| Uplift-model targeting | +$0.41 |
| Everyone gets the women's e-mail | +$0.21 |
| Nobody | $0 (baseline) |

The gap holds at every send cost I tried: −$0.30 at $0, −$0.32 at $0.10 and −$0.31 at $0.25. The
model sent 37% of customers the women's e-mail and held 22% back. Both moves cost money, because the
model was mostly reacting to noise. Only about 1% of customers buy at all, so predicted *spend* per
customer is very noisy.

![Uplift curve](results/figures/uplift_curve.png)

Ranking customers by predicted uplift did slightly better than random order at the very top (first
35%), then fell behind. That pattern points to a weak signal spread across many noisy predictions.

## Decision

**Send the men's e-mail to everyone. Don't ship the targeting model.** The A/B readout alone gets to
the right answer. The model would have cost about $0.32 per customer, roughly $20,000 per 64,000-customer
send. The held-out segment table ([segment_lifts_heldout.csv](results/segment_lifts_heldout.csv))
suggests two things worth testing rather than shipping: multichannel and web buyers respond most
(+$1.84 and +$1.03 to the men's e-mail), and phone buyers barely respond (+$0.34).

## What I'd do next

- **Model the outcome with signal.** Visits move 7.7 points and have enough events to model. A policy
  could target on visit uplift and be checked on spend.
- **Test the segment hypothesis prospectively.** For example: phone-channel customers get no e-mail
  or a different offer. Read it with the same pre-registered gate.
- Fatigue and unsubscribes aren't in this data. The $0.10 send cost is an assumption that stands in
  for them.

## Reproduce

```bash
pip install pandas numpy scipy lightgbm matplotlib requests
python -P projects/01-promo-targeting/run.py   # downloads the data, writes results/
```
