# How this history was made

I built these projects in a private repository with other projects that aren't published. This is a copy with
only the projects listed in the README.

- **18, 22 and 24** keep their original commits, messages and dates. Each one contains the same versions of that
  project's files as the private commit. The IDs changed because the commits before them are different.
- **The first commit** has the shared files as they were in private commit `2d16382`, with that commit's
  date and a new message. They haven't changed since.
- **01, 06, 12 and 17** were added in one new commit, as they are now. Their older commits were mixed with other
  projects, or included a MovieLens example that can't be shared. Each PRD was first committed together with its
  project's results, so Git can't show which came first.

**The dates come from my private repository, and Git dates can be edited. They show the order I worked in, but
they aren't independent proof.**

Some files and commit messages mention private commit IDs, such as `c71355b` in project 18's PRD. This table
matches them to the IDs here:

| Private | Public | Commit |
|---|---|---|
| `93dda97` | `a78efaf` | 18 fraud review: PRD only, before any code, dataset download or results |
| `8564d29` | `1efbc9b` | 18 fraud review: code and extra-check note for review, NOT RUN (dataset not downloaded) |
| `c71355b` | `60a0a4f` | 18 fraud review: check results, before the scored run |
| `da99163` | `ab3103d` | 18 fraud review: PRD note adding a tougher B2+ comparison after first-day results, before the code change |
| `c1253c2` | `0609dc7` | 18 fraud review: add B2+ and the extra pilot rule, NOT RUN |
| `8f4b565` | `4b34617` | 18 fraud review: updated check results with B2+, before the scored run |
| `56729bb` | `a7f99bb` | 18 fraud review: final results, case study and card (no pilot: test 1 and the extra rule not met) |
| `e8f950b` | `2780367` | 22 scam benchmark audit: PRD only, before any code, saved dataset or results |
| `268b999` | `d625e6d` | 22 scam benchmark audit: code for review, NOT RUN (datasets not saved or opened) |
| `25c8a2e` | `6534385` | 22 scam benchmark audit: check results, before the full analysis |
| `7911d13` | `5012b8e` | 22 scam benchmark audit: full results, PRD note, case study and card |
| `0cc0c0c` | `3e07ecb` | 22 scam benchmark audit: PRD note on the saved source-label line |
| `3d8c14d` | `91f9df2` | 24 vegetable quality: PRD only, before any code or photo download |
| `116830b` | `f6f1b38` | 24 vegetable quality: code for review, NOT RUN (nothing installed or downloaded) |
| `0dd7ece` | `a1ce820` | 24 vegetable quality: check results, before the grocery-store photos are scored |
| `5ebf131` | `6165970` | 24 vegetable quality: scored on grocery-store views (tests 1 and 3 pass, test 2 fails), PRD note, case study and card |

## Added on 2 December 2026: project 19

I added project 19 after the first publication. Its commits were copied onto the end of this history, with their
original messages and dates. Each one contains the same versions of 19's files as the private commit, and its first
commit contains only the PRD. Some of them have earlier dates than the commits before them, because I built it before I published it.

| Private | Public | Commit |
|---|---|---|
| `e869944` | `56a11d2` | 19 apparel keypoints: PRD only, before any code or data download |
| `100917b` | `76ceee1` | 19 apparel keypoints: PRD clarifications, before any code or data download |
| `d738138` | `fcbe14c` | 19 apparel keypoints: code for review, NOT RUN (nothing downloaded) |
| `acdcd2b` | `3b57b54` | 19 apparel keypoints: check results, shorts training photos don't match the authors' table (104 of 112), not trained |
| `b6ed33f` | `0e2f862` | 19 apparel keypoints: PRD note on 104 shorts training photos, before the code changes |
| `e2678b2` | `520f15a` | 19 apparel keypoints: expect 104 shorts training photos and check every training group, NOT RUN since these changes |
| `af2e128` | `7f1b0fc` | 19 apparel keypoints: second check results, best epochs at the end of the range (120), final models not trained |
| `bd70db7` | `ff4f274` | 19 apparel keypoints: PRD note on adding 160, 240 and 320 epochs, before the code changes |
| `916c7b8` | `0f13191` | 19 apparel keypoints: add 160, 240 and 320 epochs, NOT RUN since this change |
| `dcfd934` | `b1d3a94` | 19 apparel keypoints: third check results and plan (240 epochs), before the scored run |
| `a3fb57b` | `7a9a51c` | 19 apparel keypoints: scored once on 980 test photos (test 3 passes, tests 1 and 2 fail), case study and card |
| `aa118df` | `0279a53` | 19 apparel keypoints: fix one phrase in the README |

## Added on 2 December 2026: projects 14, 15 and 23

I added these projects after the first publication. Their commits were copied onto the end of this history, in the order I
made them, with their original messages and dates. Each one contains the same versions of the project's files as the
private commit. Each project's first commit contains only its PRD. Some of them have earlier dates than the commits before them, because I built the projects before I published them.

| Private | Public | Commit |
|---|---|---|
| `b01e66e` | `04b3365` | 14 mobility demand: PRD only, before any analysis code or trip counts |
| `b868ca5` | `82f190a` | 14 mobility demand: analysis code and PRD clarification, before the scored run |
| `4e3f9d3` | `d28582f` | 14 mobility demand: results, case study and card (forecast gate failed, route gate passed) |
| `5e49faa` | `a4badd8` | 15 route planning: PRD only, before any planning code, evaluation download or results |
| `84a73a8` | `11050e2` | 15 route planning: code and PRD note for review, NOT RUN |
| `902f065` | `cb2b97a` | 15 route planning: check results on the 13 samples, before the scored run |
| `0237164` | `a01e533` | 15 route planning: scored results, case study and card (1 of 3 tests passed, so it failed) |
| `c60ffa7` | `a3589e0` | 23 shuttle network: PRD only, before any code or March-May data |
| `1ff9a90` | `d7ecdc3` | 23 shuttle network: code for review, NOT RUN (no March-May data downloaded) |
| `ad8149b` | `f9d0273` | 23 shuttle network: check results and plan, before May is downloaded |
| `aeecf1f` | `0361710` | 23 shuttle network: scored on May (tests 1 and 3 fail, test 2 passes), case study and card |
| `08f553b` | `ef4aecf` | 14 mobility demand: add the data terms |
| `a688c4c` | `f2839a8` | 14 mobility demand: add what nyc.gov's terms of use say, before publishing |
| `016a0e8` | `270f61f` | 15 route planning: quote Amazon's licence statement and cite the paper, before publishing |
| `84be6ef` | `7b16076` | 23 shuttle network: add what nyc.gov's terms of use say, before publishing |

## Added on 2 December 2026: project 21

I added this project after the first publication. Its commits were copied onto the end of this history, in the order I made them, with their original messages and dates. Each one contains the same versions of the project's files as the private commit. Its first commit contains only the PRD.

| Private | Public | Commit |
|---|---|---|
| `8f3823a` | `1a017fd` | 21 logistics partner credit: PRD only, before any code or loan file download |
| `1c9340b` | `2de9953` | 21 logistics partner credit: code for review, NOT RUN (no loan file downloaded) |
| `0e559c7` | `867d795` | 21 logistics partner credit: check results and plan, before the scored run |
| `71f9f03` | `a4273e9` | 21 logistics partner credit: scored once on 5,998 FY2014-FY2015 loans (all three tests fail), case study and card |
