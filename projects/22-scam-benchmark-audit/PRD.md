# PRD: Can we trust scores from public scam-message datasets?

Akshay Dhar · 29 November 2026 · Status: v1, committed on its own before any code existed, before either
dataset was saved or opened and before anything was run.

> Problem brief: "Text Analysis for Fraud Detection" (CloudSEK) from the Scaler DSML project catalogue.
> Built independently on public data; no affiliation with CloudSEK.

## What this is, and what it isn't

**This is a check of public data, not a scam detector.** The main dataset's method says: "Label the data based
on the source of extraction." Each message's label depends on where it came from. A model could get a
near-perfect score just by recognising each source's style. **So no result here can show that a model
detects scams, and no model from this project will be recommended for use.**

The brief asks for fraud to be found by analysing millions of chat messages. I didn't find a dataset that
fitted, had a clear licence and could be tested fairly. The closest match was labelled WhatsApp and Telegram
messages from Brazil. They're sensitive and have no licence, so they aren't used here. If the authors give
permission, a scam detector would be a separate project with its own PRD.

This is also different from my "Is This a Scam?" project. That uses an AI model to check one message at a time.

## What had been seen before this was written

- **Mendeley:** its listing, including the method above, the number of messages with each label, the licence,
  file list, and the size and SHA-256 code of the ZIP file.
- **UCI:** its listing, including where its messages came from and the licence. **On 25 November, a command
  meant to check the download link fetched the whole ZIP file (203,415 bytes).** It wasn't saved or opened.
- **Other datasets considered:** listings and file lists; the full paper about the Brazilian data, and the
  first six of the nine pages of the MOZ-Smishing paper. Both papers include example messages. No dataset
  files were opened.
- **From general knowledge, not checked for this project:** the UCI dataset is widely used and has repeated
  messages. **So I expected near-copies to raise scores, and some of Mendeley's messages to be from UCI.**
- **Not seen:** any message from either dataset used here, or any model result on them for this project.

## Data (real)

| | Mendeley (main dataset) | UCI (used only to look for shared messages) |
|---|---|---|
| **Source** | [SMS Phishing Dataset](https://data.mendeley.com/datasets/f45bkkt8pr/1), Mishra and Soni, DOI 10.17632/f45bkkt8pr.1 | [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), DOI 10.24432/C5CC84 |
| **Messages** | 5,971: 4,844 ham (normal), 489 spam and 638 smishing (text-message phishing) | 5,574: 4,827 ham and 747 spam |
| **Listed licence** | CC BY 4.0. Content identified as belonging to someone else may need separate permission. | CC BY 4.0 |
| **How labels were set** | Based on the source | The listing describes sources that mostly had only one label: 425 spam messages came from one UK forum, and 3,825 ham messages came from sources with no spam. Only 1,324 messages came from a source with both. |

**What's predicted:** "smishing" against everything else (ham and spam). "Smishing against spam", leaving out
ham, is also reported, but doesn't affect the conclusions.

**Only the two ZIP files are downloaded.** Nothing in them is run or saved as separate files. They're read in
memory, with a 20 MB limit on each file's uncompressed size. The Python files in Mendeley's listing aren't
downloaded.

## How near-copies are found

- **Simplified text:** lower case, with links replaced by "link", email addresses by "email" and each run of
  digits by "0". Other characters, except letters, become spaces. Repeated spaces are then removed.
- **Exact copy:** the same simplified text.
- **Near-copy:** a cosine similarity of at least **0.80** between the simplified texts, using TF-IDF on groups
  of 3 to 5 characters within words.
- **Links carry over:** if A is linked to B, and B to C, all three are in one group. Messages with no
  simplified text aren't grouped with any others.

## Models (fixed settings, no tuning)

- **Words model:** logistic regression (C = 1, balanced class weights) using TF-IDF on lower-case single words
  and pairs that appear in at least two training messages.
- **Formatting model:** LightGBM (200 trees, learning rate 0.05, 15 leaves, at least 20 rows per leaf, balanced
  class weights, seed 42, one processor thread). It sees only numbers describing style, **not words**:
  - log(1 + count) of characters, words, "!", "?", ".", ",", "/", "-", quotation marks, double spaces and line
    breaks;
  - shares of characters that are digits, punctuation, spaces, or outside basic English characters (ASCII);
  - shares of letters that are capitals, and of words written all in capitals;
  - whether the message starts with a capital letter, and whether it ends with punctuation.

**Formatting isn't completely separate from meaning.** Scams may really use more digits, links or capitals.
So a high score for the formatting model **doesn't prove that it's recognising sources**. It shows how much
of the score style alone can give.

## How scores are measured

Each model is tested with 5-fold cross-validation, in two ways:

- **Random split:** messages are split at random, keeping the share of smishing similar in each fold.
- **Copies-together split:** the same, but each near-copy group stays in one fold. Where that makes it hard to
  balance smishing, the shares may vary more.

Both are repeated with the same 10 random seeds (0 to 9). Text features are built using only the training
folds. Each message is scored by a model that wasn't trained on it. For each seed, all those scores are
combined to calculate **average precision (AP)**, and the 10 APs are averaged. Higher AP means smishing is
ranked closer to the top. F1 with a 0.5 cut-off is also reported.

**Intervals are 90%,** from 1,000 bootstrap resamples of whole near-copy groups (seed 42). Models aren't
trained again for each resample. The intervals don't cover all the uncertainty, such as how the data was
collected.

## Questions, with rules set in advance

There's no overall pass or fail.

**1. Do near-copies raise the score?** The words model's average AP with a random split, minus its average AP
with a copies-together split:

- **"Near-copies raised the score":** the difference is at least **0.02**, and the interval is above zero.
- **"Little effect":** the top of the interval is below 0.02.
- **"Unclear":** anything else.

This also reports the number of exact copies and near-copy groups, the size of the largest group, and how
many groups contain more than one label. **Not affecting the answer:** the difference using similarity
cut-offs of 0.70 and 0.90.

**2. How much of the score can style alone give?** This uses only the copies-together split. It's the
formatting model's AP above chance, divided by the words model's AP above chance. Chance AP is the share of
messages that are smishing:

- **"Style alone gives at least half of the gain":** the bottom of the interval is at least **0.50**.
- **"Less than half":** the top of the interval is below 0.50.
- **"Unclear":** anything else, **including whenever the words model's average AP is less than 0.10 above
  chance**. The result wouldn't be reliable, so no interval is calculated.

**3. Do shared messages depend on the label?** For each Mendeley label, this reports the percentage of messages
that have an exact copy, and an exact copy or near-copy, in UCI. It also shows the UCI labels of the matching
messages. A message that matches both UCI labels is counted separately as "both". For this question, text
similarity is measured using both datasets together, and matches don't carry over.

- **"Label and source are strongly linked":** the exact-copy-or-near-copy percentage for ham is at least
  **50 percentage points** higher than for smishing. This would show that the overlap differs by label, but
  not why.
- **"Not shown by this check":** anything else. **It wouldn't mean the labels are independent of the source,**
  because Mendeley says they depend on it. Messages could also come from sources that UCI didn't use.

## What we'll do with the results

**Whatever the answers are:**

- Mendeley scores won't be used to say that a model detects scams, and no model here will be recommended for
  use;
- the case study will explain how the labels were made, whatever the scores are;
- nothing is changed and run again because of a result. If a bug is found, its fix is explained in a dated
  note. If it affects results that have already been seen, both versions are reported.

The case study will end with checks to do **before** trusting a scam-detection score. These include how the
labels were made, whether each source has both labels, and whether near-copies were kept together.

## Before the full analysis

Akshay approves the checks (including the downloads) and the full analysis separately. No downloaded code is
run, and there's no "passed" file. The full analysis repeats every check and stops if any fail.

**Every check result is printed and saved, including failures. The checks don't answer any of the three
questions on the real data,** and don't show how many messages are copies. They check:

1. **Small examples worked out by hand:** simplified text, grouping, formatting numbers, label names, UCI
   matches and the rules for each answer.
2. **Near-copies in made-up data.** Labels are random for each made-up template, but the same for all its
   copies. The random split should give a high AP (above 0.90). Keeping copies together should remove most of
   that (AP no more than 0.20 above chance).
3. **Style in made-up data.** Only capital letters show the label. The formatting model should find it (AP
   above 0.95), but the words model shouldn't (AP no more than 0.20 above chance).
4. **Weighted AP.** It should match copying the rows directly on 100 random examples, to within 1e-9.
5. **The downloads.** Mendeley's size and SHA-256 code must match its listing. I didn't find a published code
   for UCI, so its SHA-256 code is recorded. Its size is also compared with the 203,415 bytes fetched earlier,
   but a difference doesn't fail the check. UCI's contents must match its listing.
6. **The data matches the listings:** Mendeley's `LABEL` and `TEXT` columns, and both datasets' totals and
   label counts. If not, the remaining checks don't run, and Akshay is asked what to do.
7. **Shuffled labels on Mendeley.** With a copies-together split (seed 0), the words model should find no
   pattern (AUC between 0.45 and 0.55). This uses the real messages, but not their real labels.

## What this can't show

- **Whether any model can detect scams,** on these messages or any others.
- **Why scores are high or low.** Splitting near-copies changes the score, but it doesn't explain everything
  that affects it.
- **Every copy.** Rewritten or translated messages may not be found. Short or similar messages may be grouped
  even if they aren't copies.
- **Whether a message is labelled correctly.** The labels weren't checked by a person for this project.
- **How this applies to chat apps, other languages or recent scams.** These are SMS messages. UCI is listed as
  2011 data. Mendeley was published in 2022, and its messages could be older.
- **How it would work on millions of messages.** There are fewer than 12,000 here, and some are in both
  datasets.

## Privacy and rights

Messages may contain names, phone numbers, links and other personal information. **No messages, phrases,
words from the model, or examples from either dataset are published.** Results are totals and averages. The
datasets and all results for individual messages stay on this computer, and the datasets aren't
redistributed. Both are credited. **Some content in Mendeley may belong to someone else, and using it could
need separate permission.** This isn't legal advice, so check the licences again before publishing.

## What the results showed about this plan (29 November 2026)

Added after the full analysis. The text above is unchanged, and so are the three answers. Nothing was rerun.

- **This PRD relied too much on one sentence in the listing.** It said that each message's label depends on
  its source, based on "Label the data based on the source of extraction." **The overlap suggests that this
  isn't the whole explanation.** 486 of Mendeley's 638 smishing messages, and 424 of its 489 spam messages,
  have a copy or near-copy in UCI, always among messages that UCI labels "spam". UCI's file doesn't say where
  each message came from. So for these messages, the listing doesn't explain why some are smishing and
  others are spam. The two papers it mentions might explain it, but they weren't read for this project. **A
  match also doesn't show which dataset a message came from first.**
- **The main conclusion still holds, but for a wider reason.** The labels may depend on the source, as the
  listing says, and how smishing and spam were separated isn't clear. Nobody checked the labels for this
  project. So these results still can't show that a model detects scams.
- **Question 3's rule wasn't a good test of how much the datasets share.** It looked for a 50-point gap
  between labels. The gap was 19.4 points, so the answer is "Not shown by this check". But 5,540 of Mendeley's
  5,971 messages (92.8%) have a copy or near-copy in UCI. The results report both.
- **Extra check after the results:** the saved results for each message, without any text, were used to count
  which labels appear together in near-copy groups. This didn't affect the three answers. All 55 groups with
  more than one label mix spam and smishing (174 messages). The labels may be inconsistent, or the grouping
  may be too broad. No messages were read to find out.
- **One line in `results/metrics.json` repeats the original assumption.** `not_a_scam_detector` says that
  "Mendeley's labels depend on each message's source". `run.py` wrote that line, and it was set before the
  results. Neither file was changed afterwards, so read that line together with this note.
