# Data Science Casebook

Twelve data-science projects on real public data, including the ones that failed. Each starts from a problem
brief in Scaler's DSML project catalogue. These are personal projects, built with Claude Code. They aren't
affiliated with Scaler or any company named in a brief.

| # | Project | Result |
|---|---|---|
| 01 | [Who should get the promotion?](projects/01-promo-targeting/README.md) | **Failed.** On held-out customers, choosing each person's e-mail with a model earned $0.32 less per customer than sending everyone the men's e-mail. |
| 06 | [Which new CVEs will attackers actually use?](projects/06-cve-exploitation/README.md) | **Passed.** If 5% of new CVEs are patched first, the model catches 56% of the ones later exploited. Ranking them by severity (CVSS) catches 13%. |
| 12 | [Which sessions are bots, even when they claim to be browsers?](projects/12-bot-traffic/README.md) | **Failed.** It flagged 7.3% of human-labelled sessions, and the limit was 2%. Its 0.998 AUC mostly reflects my own labelling rule. |
| 14 | [Where and when will people need a ride, and which routes are steady enough to plan for?](projects/14-mobility-demand/README.md) | **One of two gates passed.** A LightGBM forecast didn't beat a weighted four-week average (14.4% vs 14.2% error). 19 of the top 20 morning routes held up in September, but they're small. |
| 15 | [Can a route plan be efficient and still match how experienced drivers work?](projects/15-route-planning/README.md) | **One of three tests passed.** A zone-by-zone planner matched drivers' routes 16.5% more closely than simpler planners, but it was late at 6.1% of stops with a delivery window, against 1.6% for drivers. |
| 17 | [What should this viewer watch next?](projects/17-recommendation-engine/README.md) | **Failed.** The best personalised model scored 3% higher than showing what's popular now. It needed to score 20% higher. |
| 18 | [Which card transactions should a fraud team check first?](projects/18-fraud-review/README.md) | **No pilot.** LightGBM caught 160 of 201 frauds. Two versions of logistic regression caught 164 and 165. |
| 19 | [Can a small model find and measure key points on clothes it hasn't seen, in places it hasn't seen?](projects/19-apparel-keypoints/README.md) | **One of three tests passed.** It found 74.3% of key points, only 2.8 points more than copying them from the closest training outline. 59% of its measurements were within 5%, and it needed 80%. Its low confidence did pick out photos that need checking. |
| 21 | [Can loan records show which logistics businesses are likely to repay?](projects/21-logistics-partner-credit/README.md) | **All three tests failed.** The interest rate the lender charged ranked risk slightly better than a LightGBM model (AUC 0.650 vs 0.642), and the model predicted 185 charge-offs when 261 happened. |
| 22 | [Can we trust scores from public scam-message datasets?](projects/22-scam-benchmark-audit/README.md) | **A data check, with no overall pass or fail.** A model that saw only formatting got 85% of the words model's gain above chance. |
| 23 | [Does an optimised shuttle network beat a simple one, and how many riders would need to switch?](projects/23-shuttle-network/README.md) | **One of three tests passed.** The optimised network reached 3.1% more trips than a simple greedy one, and it needed 5% more. About 74% of reachable trips would need to switch to fill half the seats. |
| 24 | [Can a small model spot damaged sweetpotatoes from a source it hasn't seen?](projects/24-vegetable-quality/README.md) | **Two of three tests passed.** On grocery-store sweetpotatoes, it caught 49% of the views with damage. It needed to catch 80%. |

Some numbers are missing because the other projects aren't published.

## How to read these

- **Each project has** a PRD, its code, saved results and a README that explains what happened.
- **Corrections stay visible.** When I found a mistake, I explained it in the README or PRD.
- **PRDs and Git:** for 14, 15, 18, 19, 21, 22, 23 and 24, I committed the PRD before the code. For 01, 06, 12 and 17, the PRD was
  committed together with the results, so Git can't show which came first. [HISTORY.md](HISTORY.md) explains how
  this repository was made, and what its dates can and can't show.

## Data

The original data files aren't included. Each project's code downloads its data when it runs, and its README
gives the commands. **Check the dataset's terms before you run the code.** Some limit how the data can be used
or shared.
