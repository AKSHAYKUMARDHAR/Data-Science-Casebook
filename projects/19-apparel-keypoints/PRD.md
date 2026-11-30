# PRD: Can a small model find and measure key points on clothes it hasn't seen, in places it hasn't seen?

Akshay Dhar · 29 November 2026 · Status: v1, committed on its own before any code existed and before any
photos or label files were downloaded or opened.

> Problem brief: "Apparel Keypoint Detection" (High Peak Software) from the Scaler DSML project catalogue.
> Built independently on public data; no affiliation with High Peak Software or Ghent University.

## Problem

The brief: "Detect and measure key points on apparel in production lines for quality assurance and
consistency."

Suppose a camera photographs each item. A model marks points such as shoulders, armpits and corners, then
uses them to measure it. **It needs to work on new items in new places, and show when a person should check
its result.**

1. Does a small model find key points better than simple methods?
2. Are its measurements close enough to the labelled ones?
3. Can its confidence show which photos need checking?

**This project can't test two parts of the brief:**

- **Real sizes.** I found no scale or physical measurements, so I can't check sizes in centimetres. I compare
  each predicted distance with the labelled distance, as a percentage.
- **A production line.** The photos were taken in homes. Some clothes are wrinkled or have a folded edge or
  corner.

## What had been seen before this was written

- **Zenodo's description** of the dataset, including its files and licence.
- **The authors' [paper](https://arxiv.org/html/2401.01734v2).** I read most of it directly, and a summary of
  the rest. For models trained only on real photos, they report a mAP of 59.8 and an average error of 16.8
  pixels. With synthetic training photos added, it's 74.2 and 8.7 pixels. **I won't compare my results with
  theirs**, because the training and scoring methods are different.
- **Public code and READMEs:** the README, keypoint names, and code for ordering keypoints and preparing the
  data, in the [aRTF Clothes repository](https://github.com/tlpss/aRTF-Clothes-dataset) (commit `e3eda81`).
  Also parts of its capture code, the authors' resizing code, all of their splitting code, and lines in the
  paper's code that name data files. None of it was run.
- **Not seen:** any photo, example image or label file, or any result for this project. I saw the names and
  sizes of the label files in the repository, but didn't open them.

## Data (real)

**[aRTF Clothes](https://doi.org/10.5281/zenodo.10875542)** by Thomas Lips, Victor-Louis De Gusseme and
Francis wyffels (Zenodo, 26 March 2024). "aRTF" means "almost ready to fold". The licence is **CC BY 4.0**,
according to both Zenodo and the dataset's README. Only `aRTFClothes-resized-paper-splits.zip` is downloaded
(309,381,398 bytes, MD5 `1b342fb0…`). Its photos are described as 512×256 pixels.

| | Towels | T-shirts | Shorts | Places |
|---|---|---|---|---|
| **Training photos** (the authors' training and validation sets) | 210 (15 items) | 210 (15 items) | 112 (8 items) | 6 |
| **Test photos** | 400 (20 items) | 400 (20 items) | 180 (9 items) | 8 |

- **The authors say the training and test data have different places and items.** Boxer shorts aren't used,
  because not all of them are labelled, and the authors' paper doesn't use them either.
- **Their validation photos aren't a fair check of new places.** Their code splits the training photos at
  random. Their capture code photographs each item more than once in each place, so the same item and place
  can be in both sets. **I combine both sets, and keep each place's photos together when choosing
  settings.**
- **One person labelled the dataset in about three days, and all key points were labelled by hand.** The
  authors don't report any checks of the labels or how accurate they are. Item outlines started with
  automatic suggestions.
- **The paper's total doesn't match.** It says there are 1,896 images, but its table adds up to 1,886,
  including boxer shorts. I check the numbers for the three types of clothes used here.

### Key points and measurements

| Clothes | Key points | Measurements |
|---|---|---|
| **Towel** | 4 corners, in order | All 4 sides |
| **Shorts** | 7: left and right waist, outer and inner edge of each leg opening, and crotch | 5: waist width, each outer side and each leg opening |
| **T-shirt** | 12: left and right shoulder, neck, armpit and waist (the T-shirt's bottom edge), and the top and bottom of each sleeve opening | 7: shoulder, chest (armpit to armpit) and waist width, each side from armpit to waist, and each sleeve opening |

**Names can depend on how the item is placed.** For towels, the first corner is the one closest to the
top-left corner of a box drawn around the towel. "Left" and "right" for T-shirts and shorts also depend on
the box, and may not be the item's own left and right. A small turn can swap the names without moving a key
point. **So for each photo, every method can use whichever valid naming gives it the lowest average distance
from the labelled key points:**

- **Towels:** start from any corner and go in either direction (8 options).
- **T-shirts and shorts:** keep or swap left and right (2 options).

**Only key points labelled as visible are scored** (COCO visibility 2). A measurement needs both of its
points to be visible.

## Methods

**Simple methods.** Both use the labelled box or outline in each test photo, which **the model doesn't get**.
That gives them an advantage. They have no settings to choose:

- **Average shape:** puts each key point at its average position within the labelled boxes for that type of
  clothes, based on training photos.
- **Closest outline:** finds the training item of the same type with the closest labelled outline, then
  copies its key points. Outlines are resized to 64×64 within their boxes. Each training outline is tried as
  it is, mirrored left to right, mirrored top to bottom, and both. The closest one has the highest overlap
  (intersection over union). Ties go to the first file name, then to the mirroring options in the order
  above.

**Small model.** It's a U-Net with a ResNet-18 encoder that starts with torchvision's ImageNet weights
(`IMAGENET1K_V1`). It gets a 512×256 photo and the type of clothes, then makes a 256×128 heatmap for each key
point (4 + 7 + 12 = 23 in total). It's trained on all three types together, using only their own key points:

- **Predicted point:** the average position in the 5×5 area around a heatmap's highest value, weighted by the
  heatmap values.
- **Training:** binary cross-entropy against Gaussian targets (standard deviation of 2 heatmap pixels), using
  only key points labelled as visible. AdamW with a learning rate of 0.0003 and weight decay of 0.0001, a
  batch size of 8, mixed precision and seed 42. The learning rate doesn't change.
- **Random changes to training photos:** a left-to-right flip half of the time, rotation of up to 30°, scaling
  from 0.8 to 1.2, and shifts of up to 10% of each side. Brightness, contrast and saturation change by up to
  30%, and hue by up to 3% of the full range. After each geometric change, a separately written version of the
  authors' ordering rule puts the key points back in order, using the box around the changed outline. Changes
  that move a visible key point outside the photo are tried again up to 10 times. If none work, the photo's
  geometry isn't changed.
- **The ImageNet weights have their own terms,** so check those before commercial use.

**Choosing the number of epochs:** 10, 20, 40, 60, 80 or 120. I use 3-fold cross-validation on the training
photos, with two whole places held out each time. Places are sorted by number and put in pairs: 1st and 4th,
2nd and 5th, then 3rd and 6th. The choice is the number with the highest average **hit rate** (defined below)
across the folds. Ties go to fewer epochs. **If the best choice is 10 or 120, the test photos aren't scored,
and Akshay is asked what to do.**

Then one model is trained on all the training photos for that many epochs. **Its weights stay on this
computer, and their SHA-256 code is committed in `results/plan.json` before any test photo is scored.**

## Tests, with rules set in advance

The final model is scored **once** on the test photos. Photos without any visible key points aren't scored.
Each result is worked out separately for each type of clothes, then averaged, so each type counts equally.

- **Hit rate:** the share of visible key points predicted within **5% of the diagonal of the item's labelled
  box**.
- **Measurement error:** the difference between a predicted and labelled distance, as a percentage of the
  labelled distance. Measurements with a labelled distance under 10 pixels are left out and counted.
- **Photo needing attention:** a photo with at least one measurement that's more than **10%** off.
- **Confidence:** the lowest of the highest heatmap values for that type of clothes' key points. This
  includes hidden points, because in real use we wouldn't know which ones were hidden.

**Test 1: is the model better?** Its hit rate is at least **10 percentage points** higher than the better
simple method's overall, **and** it's higher than that same simple method's in at least **7 of the 8 test
places**. The better simple method is chosen using all the test photos. This makes the test harder for the
model.

**Test 2: are its measurements close enough?** At least **80%** of its measurements are within 5% of the
labelled distance overall, **and** at least 70% are in at least 6 of the 8 test places. Without a known
scale, this doesn't show whether the model is accurate enough for a real production line.

**Test 3: does its confidence show which photos to check?** For each type of clothes, I calculate the AUC for
using **low** confidence to find photos needing attention. The average must be at least **0.70**, and the
bottom of its 90% interval must be above 0.60. Each type needs at least 20 photos needing attention and 20
that don't, with at least one measurement in every photo counted. Otherwise, the result is **"not enough to
test"**, and test 3 doesn't pass.

If a place has no results for a type of clothes, its average uses the other types. If a place has no results
at all, it doesn't count as a pass.

Intervals are 90%, from 2,000 resamples of whole test places (seed 42). If a result can't be calculated for a
type of clothes, that resample is drawn again. The model isn't trained again. **With only eight places, the
intervals are rough.** The capture code photographs the same items in different places, so results from
different places aren't fully independent. That's why tests 1 and 2 also have rules for each place.

**All these limits, the rules for enough data and the minimum distance are my judgements, not measured
facts.**

| Result | Decision |
|---|---|
| Test 1 passes | On these photos, the model finds key points better than these simple methods. |
| Test 1 fails | Don't claim that the model is better than simple methods. |
| Test 2 fails | Don't use the model to measure clothes. |
| Test 3 passes | Low confidence helps find photos that need checking. A cut-off still needs to be chosen and tested on new data. |
| Test 3 doesn't pass | Don't rely on confidence to choose which photos to check. |
| All three pass | It's **worth testing on a real production line** with a fixed camera, a scale and items measured by hand. **It's not ready for use.** |

Nothing is changed and run again because of a result. If a bug is found, its fix is explained in a dated note.
If it affects results that have already been seen, both versions are reported.

## Other results (these don't affect the tests)

- Hit rates and measurement results for each method and type of clothes. The share of measurements within 5%
  and 10% of the labelled distance is also shown, along with the median error.
- **How the split affects the hit rate:** another model is trained on the authors' training photos only, for
  the chosen number of epochs, then scored on their randomly chosen validation photos. I compare this with
  the average hit rate for held-out training places and the final model's hit rate on the test photos. **The
  models have different numbers of training photos, so this doesn't show how much of any difference comes
  from the split.** The held-out places' hit rate may also be slightly too high, because it's used to choose
  the number of epochs.
- Hit rates if the key point names must match the labels exactly, to show how much allowing other valid names
  changes the results.
- **Example photos, picked at random (seed 42), not chosen by hand:** two test photos for each type of clothes,
  with labelled and predicted points. They'll credit the dataset and say what was changed. Each one is
  checked for people, names, screens, documents or other personal details before it's used. If one has any,
  it's left out and the case study says so. It isn't replaced, so I can't choose an easier photo.

## Before the scored run

Akshay approves each step separately. No downloaded code is run, and there's no "passed" file.

**Step 1, `--check`:** downloads the dataset (309 MB) and ResNet-18's weights (about 45 MB, if they aren't
already here), then runs the checks below. **If every check passes,** it chooses the number of epochs, trains
the final model and the model for the random-split comparison, and saves the plan. Training uses this
computer's graphics card. **It doesn't make or score any predictions for the test photos.** It uses their
photos and labels only for checks 6 and 7. Every check result is printed and saved, including failures:

1. **Examples worked out by hand:** the ordering rule, valid names, hit rates, measurements (including the
   minimum distance and hidden points), both simple methods, finding a heatmap's peak, dividing places into
   folds, choosing epochs, the rule for enough data and the rules for all three tests, plus rejecting unsafe
   ZIP paths.
2. **Random changes:** on made-up clothes, a point and the same point drawn in the photo must move together
   (within 1.5 pixels). Every changed key point must stay in the photo and be in the right order.
3. **Made-up towels it can learn:** after 15 epochs on 300 made-up photos, the model should have a hit rate of
   at least 90% on 100 new ones.
4. **Made-up towels with shuffled labels:** when training labels are shuffled between those photos, the model
   shouldn't find the points (hit rate no more than 20%).
5. **The ZIP file:** its size and MD5 code must match Zenodo's. It may have more ZIPs inside, and every path in
   every ZIP must be safe. There must be exactly one label file for each type of clothes and split (nine in
   total). Only those files and the photos they name are taken out, and they must total no more than 2 GB.
   Afterwards, the folder must contain only those files, with no links.
6. **The photos and labels:**
   - the number of photos must match the table above, and each must open and be 512×256 pixels;
   - file paths must show 6 training places and 8 test places;
   - each photo must have exactly one labelled item, with the expected key points and a usable outline. Up to
     1% of photos in each group (each type of clothes in the training or test data) can be left out if their
     labels don't meet this rule;
   - no photo can be in both the training and test data (an exact copy or the same path);
   - for at least 95% of training photos, my ordering rule must give the same order as the label file, or
     another valid naming. The share with exactly the same order is also shown. Resizing may have stretched
     the photos, which could change the order.
7. **Enough visible points and measurements:** each group must have at least 100 visible key points and 50
   usable measurements.

**The number of epochs is chosen after these checks.** It must not be 10 or 120. If it is, the final model
isn't trained.

**Step 2, the scored run:** repeats the checks, but not the downloads, file extraction or training of the
final models. Instead of taking out the files again, it checks that the extracted files still match the ZIP.
It also checks that the plan is committed and unchanged, and that the saved models match its SHA-256 codes. It
stops if anything fails. Then it scores the test photos once.

## What this can't show

- **How accurate the measurements are in centimetres,** or whether they meet a manufacturer's limits. The
  photos may have been stretched, taken at an angle, or both, so distances in pixels aren't real lengths.
- **Whether the labels are right.** One person labelled the dataset, and nobody else checked the labels for
  this project. Some of the measured error may come from labelling.
- **How it would work in a factory,** with other clothes, cameras or lighting, or with more than one item in
  a photo.
- **How it handles hidden points.** They aren't scored, so folds may be harder than these results suggest.
- **How well it identifies the type of clothes or finds the item in a photo.** The type is already given.
- **The item's own left and right, or its front and back.** The dataset's names depend on where an item is in
  the photo.
- **Whether a manufacturing defect caused a difference.** There are no defect labels or target measurements.
- **How it would do with many different items.** There are only 20 test towels, 20 T-shirts and 9 shorts.
- **Whether other models, more data or synthetic photos would do better.** I only test one model setup.
- **How much training results vary.** The final model is trained only once, with one random seed, and graphics
  cards can give slightly different results each time.

## Rights and privacy

The dataset is licensed under CC BY 4.0. Any example photos in the case study will credit the authors, link to
the licence and say what was changed. The dataset and model weights won't be shared here. The photos were
taken in homes, and I haven't seen them, so they may show personal items. Example photos are checked as
described above before they're used, and nobody will try to identify a person or home. If a private detail is
noticed in any other photo, it won't be described or published.

## Clarifications before any code or data (30 November 2026)

Added before any code existed and before any photos or label files were downloaded or opened. The text above
is unchanged.

- **The date:** I started this PRD on 29 November, but committed it just after midnight on 30 November.
- **Check 6, ordering rule:** as written, this check can't fail. It accepts "the same order as the label file,
  or another valid naming", but the rule always gives a valid naming. **Instead, at least 90% of training
  photos must have exactly the same order as the label file.** It's 90%, not 100%, because the authors
  probably ordered the points before the photos were resized, which may have changed which corner is closest.
- **Boxes:** whenever this PRD mentions an item's box, it means the box around its labelled outline. The code
  doesn't use the separate box in the label file, if there is one. After a random change to a training photo,
  any part of the box outside the photo is cut off.
- **Training labels:** key points in training photos, including the ones used by the simple methods, are put
  in order using my version of the rule. Test labels keep the order in the label file.

## Fewer shorts training photos than expected (30 November 2026)

Added after the first `--check`, and before the code was changed. The text above is unchanged. **Nothing had
been trained on real photos, and no predictions had been made for the test photos.** Akshay approved this
change.

**What happened:** 23 of 24 checks passed. Check 6 failed because the ZIP has **104** shorts training photos,
but the authors' table lists **112**. So the script stopped, as planned. The results of that run, including
the failed check, are saved in commit `acdcd2b`.

- **The download isn't damaged.** It matches Zenodo's MD5 code, and it has every photo named in the label
  files. All 104 shorts training photos could be used, and the other five groups had the expected number of
  photos, including all 980 test photos.
- **Nobody knows why 8 photos (7%) are missing.** They may have been left out of this version, or the table
  may be wrong. Nobody has checked which photos are missing. Nobody has checked whether the remaining photos
  include all eight training shorts listed in the table, either.
- **What had been seen:** only the check results. They include counts for the test photos, such as visible
  points and usable measurements, but no predictions or scores. I haven't looked at any photos, or read any
  individual labels.

**What changes:**

1. **Check 6 now expects 104 shorts training photos,** so there are 524 training photos instead of 532. The
   other expected numbers stay the same. The table above still shows 112, because it describes what the
   authors reported.
2. **A new part of check 7 runs before any training on real photos.** It shows how many usable photos of
   each type of clothes are in each training place, and how many visible points of each type are in these
   groups:
   - **each pair of held-out places, and the other places used for training with that pair;**
   - **the authors' training photos and their validation photos,** which are used for the random-split
     comparison.

   **Each group must have at least one visible point for every type of clothes.** Otherwise, a hit rate
   couldn't be worked out or a model couldn't learn that type, and training would be a waste of time. The
   check doesn't use the test photos. If it fails, nothing is trained on real photos, and Akshay is asked
   what to do.

**The model, test photos, tests, limits and everything else stay the same.** Shorts still count equally in
each test, although they have the fewest training photos. The case study will say that the ZIP doesn't match
the authors' table.

## More options for the number of epochs (30 November 2026)

Added after the second `--check`, and before the code was changed. The text above is unchanged. **This change
was made after seeing the hit rates below, which come from held-out training places. No final models had been
trained, and no predictions had been made for the test photos.** Akshay approved this change.

**What happened:** all 25 checks passed, and all three folds ran. The best number of epochs was **120, the
highest option**, so the script stopped before training the final models, as planned. The results are saved in
commit `af2e128`. These are the average hit rates across the folds:

| Epochs | 10 | 20 | 40 | 60 | 80 | 120 |
|---|---|---|---|---|---|---|
| Hit rate | 32.26% | 54.12% | 66.90% | 76.10% | 75.90% | 76.97% |

- **More training might help, or it might not.** The hit rate barely changes after 60 epochs. 120 is only 0.87
  points ahead of 60 and 1.07 ahead of 80. Each fold was trained once, so differences this small could be
  random variation.
- **The simple methods have no settings to choose,** so only the model could be held back by a range that's
  too short. Adding options can only change the model's results.

**What changes:**

1. **The options are now 10, 20, 40, 60, 80, 120, 160, 240 and 320.** The folds, the rule for choosing between
   the options and the rule for ties stay the same. They still use only the training photos.
2. **The best choice still can't be at either end, so it must not be 10 or 320.** If it is, the final models
   aren't trained, the test photos aren't scored, and Akshay is asked what to do. **The range won't be extended
   again.** The choice would be between using the best option, with a note that it was at the end of the
   range, and stopping the project.
3. **All three folds start again,** because their models weren't saved. The choice uses only the new run's
   results. Training on a graphics card may not give exactly the same numbers, so the first six may differ from
   the table above. Both sets of results will be kept and reported.

**The chosen option's hit rate on held-out places may be slightly more flattering than before,** because it's
now the highest of nine instead of six. It's still only used to choose the number of epochs, and for the
comparison of splits described above. It isn't used in the three tests.

**The model, test photos, tests, limits and everything else stay the same.** The case study will say that the
range was extended once, and why.
