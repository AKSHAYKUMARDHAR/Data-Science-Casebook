# Can we trust scores from public scam-message datasets?

*Checking what a high score really means, using 5,971 labelled text messages*

> Problem brief: "Text Analysis for Fraud Detection" (CloudSEK) from the Scaler DSML project catalogue.
> Built independently on public data; no affiliation with CloudSEK. [PRD](PRD.md) · [Code](run.py)

**Result:** **a high score on this dataset isn't good evidence that a model detects scams.** A words model
scored **0.931** (average precision, or AP). But near-copies raised that score, and a model that saw only
formatting, **not words**, got most of the way there. Also, **92.8%** of the messages have a copy or near-copy
in another well-known dataset.

| Question (answer rules set in advance) | Result (90% interval) | Answer |
|---|---|---|
| **1. Do near-copies raise the score?** | AP fell from 0.931 to 0.895 when near-copies were kept together: **0.036 lower** (0.021 to 0.055) | **Near-copies raised the score** |
| **2. How much of the score can style alone give?** | Formatting alone gave **85%** of the words model's gain above chance (80% to 89%) | **Style alone gives at least half of the gain** |
| **3. Do shared messages depend on the label?** | UCI has copies or near-copies of 95.6% of normal messages and 76.2% of smishing messages, a **19.4-point** gap (the rule needed 50) | **Not shown by this check** |

**This is a check of the data, not a scam detector.** It had no overall pass or fail. I'm not recommending any of
its models for use.

## Why I checked the data instead of building a detector

The brief asks for fraud to be found in millions of chat messages. I looked for real labelled messages with a
clear licence that could be tested fairly, and didn't find a dataset that fitted:

- **Mendeley's SMS dataset** labels smishing (text-message phishing) separately from spam. But its method says:
  "Label the data based on the source of extraction." If that's how the labels were set, a model could
  score well just by recognising each source's style.
- **UCI's SMS dataset** labels spam, not scams. Its listing shows that most of its normal messages, and many of
  its spam messages, came from sources with only one of those labels.
- **Labelled WhatsApp and Telegram messages from Brazil** are closer to the brief, but they're sensitive and
  their repository has no licence. They aren't used here.

So I asked a question I could answer: **what could make a score on this data look better than it should?** My
"Is This a Scam?" project is different: it uses an AI model to check one message at a time.

## Data

| | Mendeley (main dataset) | UCI (used only to find shared messages) |
|---|---|---|
| **Messages** | 5,971: 4,844 ham (normal), 489 spam, 638 smishing | 5,574: 4,827 ham, 747 spam |
| **Credit** | Mishra and Soni, *SMS Phishing Dataset for Machine Learning and Pattern Recognition*, [DOI 10.17632/f45bkkt8pr.1](https://doi.org/10.17632/f45bkkt8pr.1) | *SMS Spam Collection*, [DOI 10.24432/C5CC84](https://doi.org/10.24432/C5CC84) |
| **Listed licence** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Content identified as belonging to someone else may need separate permission. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

I simplified the messages to look for copies, but only on my computer. **I don't share the data, messages, phrases
or words from the models.** This isn't legal advice.

**Task:** smishing against everything else (ham and spam). Ranking messages at random would give an AP of about
**0.107**, because 10.7% of them are smishing.

## What I did

- **Set the rules first.** I committed the [PRD](PRD.md) before writing any code, and before saving or opening
  either dataset. An earlier link check had fetched the UCI file without saving or opening it, and the PRD says
  so. I approved the checks and the full analysis separately.
- **Planted both problems in made-up data.** In one set, each template had a random label, so only copies could
  help. A random split gave an AP of 1.00. Keeping copies together brought it down to 0.23 (chance: 0.24). In
  the other, only capital letters showed the label. The formatting model found it, and the words model didn't.
- **Looked for near-copies.** I replaced links, email addresses and numbers with standard ones. Then I grouped
  messages that were at least 0.80 similar, using short groups of characters.
- **Compared two ways of splitting the data.** One was random, and the other kept each near-copy group together.
  I repeated both with the same 10 random seeds.
- **Compared two models with fixed settings:**
  - **Words:** logistic regression using words and pairs of words, with capital letters ignored.
  - **Formatting:** LightGBM using 19 numbers such as length, punctuation, capitals and spacing, but no words.

## Results

![Scores with each model and split](results/figures/scores.png)

### 1. Keeping near-copies together lowered the score

| Words model | AP | F1 (cut-off 0.5) |
|---|---|---|
| Random split | **0.931** | 0.824 |
| Near-copies kept together | 0.895 | 0.808 |

With a random split, copies of the same message can be in both the training and test data. **444 messages** have
an exact copy after simplifying. Including near-copies, 1,159 messages are in 386 groups of two or more. The
largest group has 20.

The size of the drop depends on how near-copies are defined. It was **0.055** with a looser cut-off (0.70) and
**0.022** with a stricter one (0.90). I chose 0.80 before seeing any results.

### 2. Style alone got most of the way there

When near-copies were kept together, the formatting model's AP was **0.779**, against 0.895 for the words model.
That's **85%** of the words model's gain above chance. **This doesn't prove that the models recognise where
messages came from.** Scams may really use more links, numbers and capitals. But it shows that a high score
doesn't have to come from understanding what a message says.

Style mattered less for telling smishing from spam, but it still mattered. On those 1,127 messages, the
formatting model's AP was 0.778, and the words model's was 0.936 (chance: 0.566). That's 57% of the gain above
chance. This comparison has no interval, and it doesn't affect question 2's answer.

### 3. Most Mendeley messages are also in UCI

![Overlap with UCI](results/figures/uci_overlap.png)

| Mendeley label | Exact copy in UCI | Exact copy or near-copy | UCI label of every match |
|---|---|---|---|
| Ham | 90.4% | **95.6%** | Ham |
| Spam | 71.6% | 86.7% | Spam |
| Smishing | 61.6% | 76.2% | **Spam** |

My rule looked for a 50-point gap between normal and smishing messages. The gap was 19.4 points, so the answer is
**"Not shown by this check"**. That doesn't show that the labels are independent of the source. It also **misses
the main finding:** 5,540 of the 5,971 messages (**92.8%**) have a copy or near-copy in UCI. **Training on one
dataset and testing on the other wouldn't be a fair test.** A match doesn't show which dataset a message came
from first, or whether both got it from somewhere else.

## What I got wrong

**My plan relied too much on one sentence in the listing.** I took it to mean that each message's label depended
on its source. The overlap suggests that isn't the whole explanation. 486 of the 638 smishing messages match
messages that UCI labels simply as "spam", and UCI's file doesn't say where each one came from. So for those
messages, the listing doesn't explain how smishing was separated from spam. It mentions two papers that might,
but I haven't read them.

**After seeing the results, I also checked which labels were mixed in near-copy groups.** This didn't change any
of the answers. All 55 groups with more than one label mix spam and smishing (174 messages). The labels may be
inconsistent, or my grouping may be too broad. I didn't read the messages, so I can't tell which.

I added these points to the PRD in a dated note. The conclusion still holds: the listing raises doubts about the
labels, and I can't tell how smishing and spam were separated. **These results can't show that a model detects
scams.**

## Before trusting a scam-detection score

1. **Find out how the labels were made.** Who chose them, what were the rules, and did different people agree?
2. **Check that each source has both scam and normal messages.** Otherwise, a model can learn the source.
3. **Look for copies between the training and test data,** including when they come from different datasets.
4. **Keep near-copies together,** and show how much the score changes.
5. **Test a model that sees only style.** If it scores nearly as well, find out why before relying on the score.
6. **Check near-copies that have different labels.** They could show that the labels are inconsistent.
7. **Have people check a sample of the labels,** without showing them the original labels.
8. **Test on newer messages from a separate source,** including plenty of normal ones to measure false alarms.

## What this can't show

- **Whether any model can detect scams,** on these messages or any others.
- **Why the scores are high or low.** Copies, style and label problems may overlap, and I haven't separated their
  effects.
- **Every copy.** Rewritten or translated messages may be missed, and similar messages that aren't copies may be
  grouped together.
- **Whether the labels are right.** Nobody checked them for this project.
- **How this applies to chat apps, other languages or recent scams.** These are SMS messages. UCI is listed as
  2011 data, and most Mendeley messages have a copy or near-copy there.
- **How it would work on millions of messages.** There are fewer than 12,000 here, with a lot of overlap.

**About the intervals:** they resample groups of near-copies, but don't train the models again. They also don't
cover how the data was collected or labelled. Question 3 counts every message, so it has no interval.

## Privacy

Messages may contain personal details. I don't publish any messages, phrases or words from the models. Results are
totals and averages. Results for individual messages don't include their text, and they stay on my computer.

## Reproduce

Check the licences above before downloading the data.

```bash
pip install pandas numpy scipy pyarrow scikit-learn lightgbm matplotlib requests
python -P projects/22-scam-benchmark-audit/run.py --check   # downloads two ZIP files (about 0.4 MB) and runs the checks
python -P projects/22-scam-benchmark-audit/run.py           # repeats the checks, then runs the full analysis
```
