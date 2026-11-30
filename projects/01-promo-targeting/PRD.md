# PRD: Who should get the promotion? A/B readout plus a targeting policy

Akshay Dhar · 25 November 2026 · Status: v1, written after looking at the column names and before any
outcome was computed

> Problem brief: "Marketing Strategy" (Target) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with Target.

## Problem

A retailer can send a promotion to every customer, to nobody, or to a chosen subset. A blanket send
is easy to run, but it wastes money on people who would have bought anyway or never will. Many
promotions also go to the wrong people. The brief asks for "optimal strategies for offering
discounts and coupons ... using A/B testing". The question the team needs answered is:

**Which promotion, if any, should each customer get, and how much better is that than one rule for
everyone?**

## Data (real)

Kevin Hillstrom's MineThatData e-mail test (2008): 64,000 real customers of a US multichannel
retailer who bought in the past 12 months. They were split at random into three equal arms: a
men's-merchandise promotion e-mail, a women's-merchandise promotion e-mail, and no e-mail. Outcomes
were measured over the next two weeks: site visit, purchase and spend in dollars. Pre-treatment
features: recency, 12-month spend, men's/women's buyer flags, zip-code type, new customer flag and
purchase channel.

Limits: these are merchandise promotions, not coupons, and only one wave was run. The test
randomised who got an e-mail, so the effects are causal, but they only hold for this kind of e-mail
and these customers.

## Users and decision

The CRM / growth manager who decides next week's send list. Output: one of {men's e-mail, women's
e-mail, no e-mail} for each customer, plus the expected incremental spend of the list.

## Approach

1. **Readout first.** Check the sample ratio (each arm expected to hold 1/3). Then report each
   e-mail's effect on visit, conversion and spend against no e-mail, with 95% CIs.
2. **Targeting policy.** Fit uplift models (T-learner, gradient boosting) on a training half:
   predicted spend under each arm, for each customer. Each customer gets the arm with the highest
   predicted spend minus the send cost.
3. **Evaluate the policy off-line on the untouched half.** Assignment was random (propensity 1/3
   per arm), so the inverse-propensity estimate of a policy's spend is unbiased. Compare against
   three blanket rules: everyone men's, everyone women's, nobody.

Send cost assumption: **$0.10 per e-mail**, covering delivery plus the unsubscribe risk. Sensitivity
at $0 and $0.25.

## Success metric and gate (fixed before results)

- **Primary:** held-out net incremental value per customer = spend under the policy, minus spend
  with no e-mail, minus the send cost.
- **Gate: the targeted policy ships only if it beats the best blanket rule on the held-out half,
  and the 90% bootstrap CI of the difference is above zero.** Otherwise the recommendation is the
  blanket rule. A model that cannot beat "e-mail everyone" adds complexity and no value.
- Guardrail: the readout must pass the sample-ratio check (chi-square p > 0.001) before any effect
  is read.

## Out of scope

Multi-wave or long-run effects such as fatigue and unsubscribes. These are not in the data and are
covered only by the cost assumption.
