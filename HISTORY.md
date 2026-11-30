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
