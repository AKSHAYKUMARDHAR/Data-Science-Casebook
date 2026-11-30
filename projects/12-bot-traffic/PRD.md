# PRD: Which sessions are bots, even when they claim to be browsers?

Akshay Dhar · 25 November 2026 · Status: v1, written after reading sample log lines and before any
sessions were labelled or models fitted

> Problem brief: "Network Optimization" (Akamai) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with Akamai.

## Problem

A large share of web traffic isn't people: crawlers, AI scrapers, uptime checkers, vulnerability
scanners, credential stuffers. Junk traffic costs bandwidth and origin capacity and slows pages for
real users. Self-declared bots are easy to filter. The expensive ones claim to be Chrome. The brief:
"optimise network speed by minimising spammy bots and junk traffic to ensure a smooth user
experience."

**Question:** from behaviour alone, which sessions are automated? How much traffic would a challenge
policy remove, and how many real users would it wrongly challenge?

## Data (real)

**SecRepo's own Apache access logs** (secrepo.com, a public security-data site). The owner publishes
the site's daily logs. I use 25 Nov 2025 – 22 Nov 2026: about 330,000 requests, each with IP,
timestamp, method, path, status, bytes, referrer and user-agent. A security site attracts many
scanners, which makes it a hard, realistic case. (I first tried the 10M-request Zaker e-commerce
logs on Harvard Dataverse, but the file was access-restricted, HTTP 403.)

## Labels: weak supervision, kept apart from the features

Sessions are grouped by IP + user-agent, split after 30 minutes of inactivity.

- **Bot (positive):**
  - the user-agent declares automation (bot, crawler, spider, curl, python-requests, GPTBot, …);
  - **or** the session requests well-known exploit paths (/wp-login.php, /.env, /.git/,
    /phpmyadmin, /xmlrpc.php, …).
- **Human (negative):** a browser user-agent, and the session loads a page *and* its static assets
  (CSS/JS/images), the way real browsers do.
- **Unknown:** a browser user-agent with no assets and no probes. This is the pool where disguised
  bots hide. It is scored, not used for training.

**The model never sees the user-agent string, the probe paths or the asset share,** because those
define the labels. It sees only behaviour:

- request count, duration, request rate, inter-arrival timing;
- status mix (2xx/3xx/4xx/404/429), path diversity, referrer share;
- HEAD/POST share, robots.txt fetch, bytes per request, hour of day.

## Approach and split

- **Split by time:** train on sessions to 31 Jul 2026, test on 1 Aug – 22 Nov 2026.
- **Baseline: a rate-limit rule.** Sessions above X requests or Y requests per minute, with X and Y
  set on training data to wrongly flag ≤ 1% of human sessions. This is what most sites run.
- **Model:** LightGBM on the behavioural features. Its threshold is also set on training data at 1%
  human false positives.

## Success metric and gate (fixed before labelling)

- **Primary: bot recall on test at the training-set threshold, with ≤ 1% of human test sessions
  flagged.**
- **Gate: the model ships as a challenge trigger only if its bot recall beats the rate rule by ≥ 20
  points with a 90% bootstrap CI above zero, *and* its human false-positive rate on test stays ≤
  2%.**
- Reported: the share of "unknown" sessions the model flags (estimated disguised bots), and the
  share of all requests and bytes from flagged sessions.

## Out of scope

IP reputation feeds, TLS/JA3 fingerprints and JavaScript challenges. These are stronger signals
that a CDN has and a log file doesn't.

## Corrections (29 November 2026)

Added after the results. The text above is unchanged.

- "About 330,000 requests" was extrapolated from one day. The real total is **858,067** requests over 360
  days (3 days are missing from the site).
- The label design has a flaw. "Human" sessions are defined by loading assets, so they always have at
  least two requests. Behavioural features can rebuild that rule. The README measures how much.
