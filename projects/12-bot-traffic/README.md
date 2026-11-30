# Which sessions are bots, even when they claim to be browsers?

*A year of real web-server logs, and a 0.998 AUC that mostly measured my own labelling rule*

> Problem brief: "Network Optimization" (Akamai) from the Scaler DSML project catalogue. Built independently on public
> data; no affiliation with Akamai. [PRD](PRD.md) · [Code](run.py)

**Result:** The model scored **AUC 0.998** and caught 99.4% of labelled bots. **Neither number shows that
it can spot disguised bots.** I had labelled sessions as human when they loaded page assets, and the
model's features could largely rebuild that rule. The gate **failed** anyway: it flagged **7.3%** of
human-labelled sessions (70 of 957), and the limit was 2%. The labels do show that sessions which declare
automation or probe for exploits make up **61% of requests**.

## The question

**From behaviour alone, which sessions are automated?** How much traffic would a challenge remove, and
how many real visitors would it wrongly challenge?

## Data

**[SecRepo's](https://www.secrepo.com/self.logs/) published Apache access logs**, 25 November 2025 to 22
November 2026: **858,067 requests** in 333,626 sessions. Three days are missing from the site. A session
is one IP address and user-agent, split after 30 minutes of inactivity. IP addresses are used only to
build sessions and don't appear in the results. I first tried the Zaker e-commerce logs on Harvard
Dataverse, but access was refused (403).

| Label | Rule | Sessions |
|---|---|---|
| Declares automation | The user-agent names a bot or tool, or is empty | 135,911 |
| Exploit-path scanner | Doesn't declare automation, but requests paths such as `/.env` or `/wp-login.php` | 20,894 |
| Human-like | Neither of the above, and loads a page and its assets | 2,942 |
| Unknown | Everything else | 173,879 |

These labels come from rules. Nobody verified that the "human-like" sessions were people.

**Licence (checked 30 November 2026):** [Security Repo](https://www.secrepo.com/) by Mike Sconzo is licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The site says this covers all the data it
generates and hosts, except where noted. Its home page doesn't list any exceptions, or say separately which
licence covers these logs. I grouped the requests into sessions, labelled them with rules and calculated
totals. The log files aren't shared, and SecRepo doesn't endorse this project.

## What I did

- **Inputs:** behaviour only, such as request counts, timing, status codes and referrers. The user-agent,
  probe paths and share of asset requests were left out because they define the labels.
- **Split:** train on sessions before 1 August 2026, and test on later ones.
- **Baseline:** a limit on requests per session or per minute, set to flag at most 1% of human-labelled
  training sessions.
- **Gate (set in the [PRD](PRD.md)):** bot recall at least 20 points above the baseline with a 90%
  bootstrap CI above zero, and at most 2% of human-labelled test sessions flagged.

## Why 0.998 doesn't count

A session that loads a page and its assets always has at least two requests, and usually sends a referrer.
Leaving out the asset share wasn't enough, because other features carry the same information:

| Check | Result |
|---|---|
| Sessions with only one request | Human-like **0%**, declared bots 77%, unknown 92% |
| One rule: "human if 2+ requests and a referrer" | Catches **95.6%** of labelled bots, flags 12.2% of humans |
| AUC from requests per minute alone | 0.92 |

The other run 1 numbers don't hold up either:

- **The baseline comparison (99.4% vs 0.2% recall).** Most bot sessions have one request, so a rate limit
  was never going to catch them.
- **The 99.8% of unknown sessions flagged.** Those sessions mostly lack the pattern I had labelled human.
  That isn't an estimate of hidden bots.

The 7.3% false-positive rate also has a simpler cause. As planned, I set the threshold on the same
sessions the model was trained on, where its scores are too optimistic.

**A stricter retest,** added after the gate, used only non-asset requests and sessions with at least three
of them. I set its threshold on June–July sessions the model hadn't trained on. It scored AUC 0.984,
caught 76.5% of labelled bots and flagged 1 of 134 human-labelled sessions. That isn't proof either. The
human label still depends on loading assets, and with only 134 sessions the true rate could be above 2%.

## What the labels do show

![Traffic mix](results/figures/traffic_mix.png)

From 1 August to 22 November 2026:

- **Sessions that declare automation** made 53.1% of requests and 59.3% of bytes. Automated doesn't mean
  junk. `curl` was the largest agent among those I counted by name (34,885 requests), and on a site that
  shares datasets, some of that could be people downloading files.
- **Exploit-path scanners** made 8.1% of requests but only 2.2% of bytes.
- **Exploit-path requests from any session** (13,659): 52.5% got a 404, 42.2% were redirected, 4.7% were
  rate-limited and 0.2% got a normal (200) response.

## Decision

**Don't use this model to challenge visitors.** Two simpler steps need no model:

1. **Block known exploit paths,** after checking the 0.2% of requests that got a normal response. This
   cuts unwanted requests but saves little bandwidth.
2. **Set limits by name for declared crawlers,** and keep allowing download tools such as `curl` and
   `wget`.

## What I'd do next

- Get labels that don't come from the logs, such as JavaScript challenge results or TLS fingerprints, for
  a random sample of sessions. Without them, accuracy on disguised bots can't be measured.
- Set the threshold on held-out sessions from the start.

## Reproduce

```bash
pip install pandas numpy lightgbm scikit-learn matplotlib requests
python -P projects/12-bot-traffic/run.py   # downloads ~360 small daily log files
```
