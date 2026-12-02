# Can a small model find and measure key points on clothes it hasn't seen, in places it hasn't seen?

*Key points and measurements on towels, shorts and T-shirts, tested once on new items in new places*

> Problem brief: "Apparel Keypoint Detection" (High Peak Software) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with High Peak Software or Ghent University. [PRD](PRD.md) ·
> [Code](run.py)

**Result: don't use this model to measure clothes.** On 980 test photos of new items in new places, it found
**74.3%** of key points. That's only **2.8 points** more than copying them from the closest training outline.
Only **59%** of its measurements were within 5% of the labelled distance, and my minimum was 80%. Its low
confidence did pick out photos that need checking (**AUC 0.85**).

| Test (rules set in advance) | Result on the test photos (90% interval) | Outcome |
|---|---|---|
| **1. Is the model better?** Its hit rate must be at least 10 points higher than the better simple method's, and higher in at least 7 of the 8 test places | **2.8 points higher** (1.9 lower to 6.8 higher): 74.3% vs 71.5%. Higher in **4 of 8** places | **Fail** |
| **2. Are its measurements close enough?** At least 80% within 5% of the labelled distance, and at least 70% in at least 6 of the 8 places | **59.3%** (50.2% to 66.0%). At least 70% in **2 of 8** places | **Fail** |
| **3. Does low confidence show which photos to check?** An AUC of at least 0.70, with the bottom of the interval above 0.60 | **0.853** (0.819 to 0.882) | **Pass** |

## The problem

The brief: "Detect and measure key points on apparel in production lines for quality assurance and
consistency." I imagined a camera that photographs each item. A model marks points such as shoulders,
armpits and corners, then uses them to measure the item. **It needs to work on new items in new places, and
show when a person should check its result.**

**I couldn't test two parts of the brief:**

- **Real sizes:** the photos have no scale and the dataset has no physical measurements, so I compare each
  predicted distance with the labelled distance, as a percentage.
- **A production line:** the photos were taken in homes. Some clothes are wrinkled or have a folded edge or
  corner.

## Data

**[aRTF Clothes](https://doi.org/10.5281/zenodo.10875542)** by Thomas Lips, Victor-Louis De Gusseme and
Francis wyffels (Zenodo, 2024), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I
used the resized version (512×256 pixels, 309 MB). Boxer shorts aren't used, because not all of them are
labelled.

| | Towels | Shorts | T-shirts | Places |
|---|---|---|---|---|
| **Training photos** | 210 | 104 | 210 | 6 |
| **Test photos** | 400 | 180 | 400 | 8 |

- **The download doesn't match the authors' table.** Their table lists 112 shorts training photos, but the ZIP
  file has 104. It matches Zenodo's MD5 code and contains every photo its label files name, so it isn't
  damaged. Nobody knows why the 8 photos are missing. I added a dated note to the PRD before changing the
  code, and used the 104.
- **Test items and places are new.** The authors say the training and test photos have different items and
  places. The place numbers in the file paths overlap (1 to 6 for training and 2 to 9 for testing), and I
  haven't checked the authors' statement myself.
- **One person labelled the dataset.** The authors don't report any checks of the labels. Some of the error
  below may come from labelling.
- **Names can depend on how an item is placed.** For example, the first towel corner is the one closest to the
  top-left of the item's box, so a small turn can change the names without moving a point. Every method could
  use whichever valid naming fitted the labels best (8 options for towels, 2 for shorts and T-shirts). This
  rule was set in advance.

## What I did

- **Set the rules first.** I committed the [PRD](PRD.md) before writing any code or downloading the data. The
  code was committed before it ran. I approved each set of checks and the scored run separately.
- **Checked the code before training on real photos.** It got all 54 examples worked out by hand right. After
  training on made-up towels, the model found 100% of the points on new ones, and 10% when the training labels
  were shuffled. After random changes to training photos, each point stayed within 0.08 pixels of the same
  point drawn in the photo.
- **Compared three methods:**
  - **Average shape:** each key point's average position within the item's box.
  - **Closest outline:** copies the key points of the training item whose outline is most like the test
    item's. Both simple methods were given each test item's labelled box or outline. **The model wasn't,**
    which made test 1 harder for it.
  - **Small model:** a U-Net with a ResNet-18 encoder, trained on all three types of clothes together. It makes
    a heatmap for each key point. Its confidence is the lowest of the highest heatmap values.
- **Chose the number of epochs using only the training photos,** holding out two whole places at a time. The
  authors' own validation photos come from the same places as their training photos, so I didn't use them for
  this.
- **Scored the test photos once.** Intervals come from 2,000 resamples of whole test places. With only eight
  places, they're rough.

It took three checks to get there:

| Check | What happened |
|---|---|
| **1** | Stopped before any training on real photos, because the ZIP has 104 shorts training photos and the authors' table says 112. I decided to use the 104. |
| **2** | All other checks passed, but the best number of epochs was **120**, the highest option. The plan says to stop when this happens. |
| **3** | I added 160, 240 and 320 epochs once, in a dated PRD note, **after seeing check 2's hit rates and before any test predictions.** **240** was best, so the final models were trained. |

## Results

### 1. The model only just beat copying the closest outline

![Key points found in the test photos](results/figures/hits.png)

| Hit rate | Towels | Shorts | T-shirts | All (each type counts equally) |
|---|---|---|---|---|
| Average shape | 1.4% | 2.3% | 0.1% | 1.3% |
| Closest outline | **84.5%** | 62.0% | 68.0% | 71.5% |
| Small model | 80.9% | **62.4%** | **79.7%** | **74.3%** |

- **The model was clearly better only on T-shirts.** Copying the closest outline did better on towels, and
  the two methods tied on shorts.
- **By place, the model's hit rate ranged from 49.6% to 87.4%.** It was higher than the closest outline's in 4
  of 8 places. In one more place, it was less than 0.1 points lower.
- **The naming rule mattered.** If key point names had to match the labels exactly, the model's hit rate
  would be 72.4% and the closest outline's only 39.2%. The outline method mirrors training outlines, which
  swaps left and right. The test used the rule set in advance.

### 2. The measurements weren't close enough

![Measurements within 5% of the labelled distance](results/figures/measurements.png)

| Small model vs closest outline | Towels | Shorts | T-shirts | All |
|---|---|---|---|---|
| Within 5% | 70.2% vs 68.4% | 48.5% vs 38.7% | 59.2% vs 35.0% | **59.3%** vs 47.3% |
| Within 10% | 73.7% vs **88.6%** | 54.3% vs **65.7%** | **70.4%** vs 59.3% | 66.1% vs **71.2%** |
| Median error | **1.1%** vs 3.1% | **6.0%** vs 6.9% | **3.3%** vs 7.7% | |

The model was more often within 5%, but **for towels and shorts, more of its measurements were more than 10%
off.** I haven't checked why. At least 70% of its measurements were within 5% in only 2 of the 8 places.

### 3. Low confidence did find photos that need checking

A photo needs attention if at least one measurement is more than 10% off. **That was 593 of the 980 test
photos (61%):** 184 of 400 towels, 133 of 180 shorts and 276 of 400 T-shirts. Using low confidence to find
them gave an **AUC of 0.853** (0.819 to 0.882). No cut-off was chosen. Choosing one would need new photos to
test it on.

### How the photos are split changes the hit rate

![The model's hit rate on different photos](results/figures/splits.png)

The hit rate was **89.1%** on the authors' random validation split, **81.6%** on held-out training places and
**74.3%** on the test photos. A random split lets the same item and place appear in training and validation,
which could make results look better. **But these models were trained on different numbers of photos** (419,
298 to 375, and 524), so this doesn't show how much of the drop comes from the split. 81.6% is also the best
of nine options, so it's likely to be a little too high.

## Examples, including mistakes

![Random examples of labelled and predicted key points](results/figures/examples.png)

These are two test photos for each type of clothes, **picked at random (seed 42), not chosen by hand.** Lines
join each visible labelled point to the predicted point matched with it, and short lines are hidden under the
markers. Hidden points aren't shown. Before using them, I looked for people,
screens, documents and other personal details, and found none. Some items have printed slogans or
organisation logos, including one from Ghent University, where the dataset's authors work. Photos: Lips, De
Gusseme and wyffels (2024), [DOI 10.5281/zenodo.10875542](https://doi.org/10.5281/zenodo.10875542),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Labelled and predicted points were added.

## What I got wrong

- **My first ordering check couldn't fail.** As first written, any valid naming would pass. I fixed the rule
  in a dated PRD note before writing any code: at least 90% of training photos must have exactly the same
  order as the label file. 97.7% did.
- **I expected 112 shorts training photos,** from the authors' table. The ZIP has 104, so the first check
  stopped.
- **My range of epochs was too short.** 120, the highest option, was best in check 2, so I extended the range
  once. It's possible that this choice was influenced by what I had seen.
- **Results weren't exactly repeatable.** Checks 2 and 3 gave the same hit rates up to 80 epochs, but differed
  by 0.4 points at 120. The PRD said graphics cards can do this. I haven't tested the cause.

## Decision

1. **Don't claim that the model finds key points better than these simple methods.** It was 2.8 points
   ahead, and the minimum was 10.
2. **Don't use it to measure clothes.** Only 59% of measurements were within 5%.
3. **Low confidence is worth using to choose photos for a person to check,** but a cut-off would need to be
   chosen and tested on new photos.
4. **Before trying again,** photograph items with a fixed camera and a scale, measure them by hand, and test
   in places and on items that weren't used in training.

## What this can't show

- **Accuracy in centimetres,** or whether it meets a manufacturer's limits. Distances in pixels aren't real
  lengths, and the photos may be stretched or taken at an angle.
- **Whether the labels are right.** Nobody checked them for this project.
- **How it would work in a factory,** with other clothes, cameras or lighting, or with more than one item in a
  photo.
- **How it handles hidden points,** because they aren't scored.
- **How it would do with many more items.** There are only 20 test towels, 20 T-shirts and 9 shorts.
- **Whether other models or more data would do better.** The final model was trained once, with one setup and
  one random seed.
- **Which side is the item's own left or right.** The dataset's names depend on where the item is in the
  photo.

## Reproduce

The final models need an NVIDIA graphics card. The dataset and model weights aren't shared here.

```bash
pip install numpy scipy scikit-learn torch torchvision pillow matplotlib requests
python -P projects/19-apparel-keypoints/run.py --check   # downloads the data, runs the checks, chooses epochs and trains (about 3 hours on a laptop GPU)
python -P projects/19-apparel-keypoints/run.py           # repeats the checks, then scores the test photos once
python -P projects/19-apparel-keypoints/charts.py        # redraws the charts without scoring again
```
