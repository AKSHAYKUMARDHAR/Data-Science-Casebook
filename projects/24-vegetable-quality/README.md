# Can a small model spot damaged sweetpotatoes from a source it hasn't seen?

*Training on sweetpotatoes from a research station, then testing once on grocery-store ones*

> Problem brief: "Basic Edge Intelligence System" (Ninjacart) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with Ninjacart or Michigan State University. [PRD](PRD.md) ·
> [Code](run.py)

**Result: don't use this model to sort sweetpotatoes from a new source.** It was small and fast, and better
than simple measurements. But on grocery-store sweetpotatoes, it caught only **49%** of views with damage. My
minimum was 80%.

| Test (rules set in advance) | Result on grocery-store views (90% interval where calculated) | Outcome |
|---|---|---|
| **1. Is the image model better?** Its AUC must be at least 0.03 higher than simple measurements, with the interval above zero | **0.102 higher** (0.048 to 0.153): 0.766 vs 0.665 | **Pass** |
| **2. Is it good enough?** It must catch at least 80% of defective views, and wrongly flag at most 30% of good ones | Caught **48.6%** (40.2% to 57.3%) and wrongly flagged 14.0% (5.6% to 24.1%) | **Fail** |
| **3. Is it small and fast enough?** At most 10 MB and 50 ms per view on one thread of my laptop's processor | **3.85 MB** and **9.8 ms** | **Pass** |

Test 1 passed, so tests 2 and 3 used the image model. That rule was set in advance. Test 2 also had limits on
its intervals: at least 70% for the bottom of the catch interval, and at most 40% for the top of the false-flag
interval. The model missed the first limit and met the second.

## The problem

The brief asks for "an intelligent edge system" that detects vegetable quality using size, colour and texture.
I imagined a camera on a sorting line that flags damaged sweetpotatoes for a person to check. **It needs to
keep working when sweetpotatoes come from a new supplier.**

**I couldn't test two parts of the brief:**

- **Size:** the photos have no known scale. The dataset's measurements can't be matched to individual
  sweetpotatoes in the photos. Grades are based on surface defects, so I didn't use size.
- **A real edge device:** I only measured file size and speed on a laptop. A smaller device could be much
  slower.

## Data

**[A machine vision dataset for automated quality inspection and grading of
sweetpotatoes](https://doi.org/10.5281/zenodo.18100484)** by Jiaming Zhang, Yuzhen Lu and Jiajun Xu (Zenodo,
2025), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sweetpotatoes were
outlined and graded in frames from videos taken as they turned on a roller conveyor. **One "view" is one
outlined sweetpotato in one frame.**

| | Research station (training) | Grocery store (test) |
|---|---|---|
| **Sweetpotatoes** | 267, freshly harvested | 123, bought from shops |
| **Photos and videos** | 1,168 photos from 20 videos | 232 photos from 19 videos |
| **Lighting** | Enclosed LED chamber | Ambient indoor light |
| **Views** | 2,726 | 974 |
| **Grade 1 (good)** | 29% | 25% |
| **Grade 2 (moderate damage)** | 22% | **48%** |
| **Grade 3 (severe damage)** | **49%** | 27% |

Grades 2 and 3 count as **defective**.

- **Each grade is for one view,** based only on the damage visible in it, not for the whole sweetpotato.
- **How the grades were set is only partly documented.** A [trade
  article](https://www.vision-systems.com/non-factory/article/55055960/automated-vision-system-sorts-and-grades-sweet-potatoes)
  says "trained people" graded the grocery-store sweetpotatoes. It doesn't say how many people there were,
  which standard they used or how often they agreed. Nothing I could read says who graded the research-station
  ones.
- **Some details don't match.** For the grocery-store group, the article describes 285 images and four
  categories, but the dataset has 232 images and three grades. The images or labels may have changed since
  the article.
- **There are no IDs for individual sweetpotatoes.** I kept each video in only one part of the data, as the
  dataset's authors advise. A research-station sweetpotato could still be in more than one video. The
  grocery-store group came from a different source, so I used it as the final test.

## What I did

- **Set the rules first.** I committed the [PRD](PRD.md) before any code or photo download. I approved the
  `py7zr` install, the check and the scored run. The grocery-store photos were scored once.
- **Checked the files before using them.** The archive's MD5 code matched Zenodo's. Only its 2,800 photo and
  label files were extracted, after checking every path. No photos were exact copies of photos from another
  video. All 3,700 outlines were usable.
- **Compared two methods, trained only on research-station views:**
  - **Simple measurements:** LightGBM on 22 numbers for shape, colour and texture.
  - **Small image model:** MobileNetV3-Small turns each view into 576 numbers, then logistic regression
    scores it. Its ImageNet weights weren't changed. ImageNet has its own terms, so check them before
    commercial use.
- **Chose settings and cut-offs using only research-station views,** with each video kept separate. Each
  method's cut-off was set to catch at least 90% of defective research-station views.
- **Tested the code on made-up data.** With planted repeats, mixing video frames gave a perfect AUC (1.00)
  even though there was nothing real to learn. Keeping videos separate gave 0.43 (chance is 0.50). Both
  methods found the planted damage. When the real research-station labels were shuffled, neither method
  found a pattern (AUC 0.505 and 0.496).

## Results

### 1. The new source made a much bigger difference than mixing frames

![How the test data affects AUC](results/figures/auc.png)

| AUC | Random frames | Separate videos | **New source (grocery store)** |
|---|---|---|---|
| Simple measurements | 0.931 | 0.902 | **0.665** |
| Small image model | 0.929 | 0.901 | **0.766** |

- **With frames mixed at random, both scores were about 0.03 higher.** The same sweetpotato could then be in
  both training and test data, which the dataset's authors warn about. The separate-video scores may be
  slightly too high, because I used them to choose settings.
- **The new source lowered them much more:** by 0.238 for the measurements and 0.134 for the image model. Good
  results at one source didn't carry over to another, even when videos were kept separate.
- **The two methods were almost tied on the research-station views,** so I didn't expect the image model to
  pass test 1. On the new source, its AUC was 0.102 higher. I haven't tested why.

Average precision on the grocery-store views was 0.907 for the image model and 0.870 for the measurements.
Those numbers may look high, but **75% of the views are defective**, so ranking them at random would give about
0.75.

### 2. The image model missed about half of the defective views

![Defective views caught and good views wrongly flagged](results/figures/flags.png)

| Grocery-store views | Defective views caught | Good views wrongly flagged |
|---|---|---|
| Simple measurements | 23.9% (18.8% to 29.3%) | 3.7% (0.6% to 7.6%) |
| **Small image model** | **48.6%** (40.2% to 57.3%) | 14.0% (5.6% to 24.1%) |

**The cut-off didn't work as well on the new source.** In cross-validation on the research-station views, it
caught 90.0% of defective views and wrongly flagged 23.5% of good ones. Those results may look too good,
because I used the same scores to choose the cut-off. I didn't adjust the cut-off using grocery-store views.
Doing that and then scoring the same views would make the result look better than it is.

| Defective grocery-store views caught | Grade 2 (moderate) | Grade 3 (severe) |
|---|---|---|
| Simple measurements | 15.2% | 39.2% |
| **Small image model** | 36.6% | **69.8%** |

**Even severe damage was missed in 30% of Grade 3 views.** Most of the defects in the grocery-store group are
Grade 2, and both methods caught fewer of those. That may help explain the low catch rate. But the two groups
could also have been graded differently. **I can't tell how much of the drop came from the kinds of damage, how
the views were graded, the lighting, the camera or the sweetpotatoes themselves.**

### 3. The image model was small and fast on a laptop

| | Saved file size | Median time per view |
|---|---|---|
| Simple measurements | 0.18 MB | 23.5 ms |
| **Small image model** | 3.85 MB | **9.8 ms** |

I timed 200 grocery-store views on one thread of my laptop's processor. That includes cutting out and
preparing each view, then scoring it. It **doesn't** include loading the photo or finding the sweetpotato
in it. The image model was faster than the simple measurements, but I didn't try to speed up the code for the
measurements. **This doesn't show how fast either method would be on an edge device.**

## Examples, including mistakes

![Random examples of the image model's results](results/figures/examples.png)

These grocery-store views were picked at random from each type of result. I didn't choose them by hand. Photos:
Zhang, Lu and Xu (2025), [DOI 10.5281/zenodo.18100484](https://doi.org/10.5281/zenodo.18100484),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped and resized, with most of the background
removed.

## What I got wrong

**I expected the dataset's outlines to keep out the background, but they don't fully do that.** I replaced
everything outside each outline with grey. But most of the 12 examples have thin, dark strips of background
inside the outline. The image model uses all of the area inside each outline, so **it may have used those
strips**. They may also have made its results on the new source worse. Colour and texture measurements
usually leave out the outer edge, but shape is based on the whole outline.

My made-up check only changed the background **outside** the outline, so it couldn't catch this. I found the
strips when I looked at the examples after scoring. I added a dated note to the PRD, and **didn't change the
methods or run the test again**. The case study doesn't show how often this happens in the full dataset, or
how much it affects the scores.

## Decision

1. **Don't use this model to sort sweetpotatoes from a new source.** It missed about half of the defective
   views. If you only checked what it flagged, you'd miss too much damage.
2. **Don't rely on results from a single source.** For both methods, an AUC of about 0.90 fell to 0.77 or
   less.
3. **Before trying again, collect and label views from each new source.** Use some to set the cut-off, and
   keep others separate to test it. **The grocery-store views in this dataset can't be used as a new test
   again.**
4. **Use tighter outlines, and check them before training.** Also test whether a model can predict the grade
   using only the edge of each view. If it can, it may be using the background.
5. **Have several people grade the same views** using a written standard, and report how often they agree. Give
   each sweetpotato an ID, so that views of the same one can be kept together.
6. **Only then try it on a real edge device,** including how well and how quickly it finds each sweetpotato.

## What this can't show

- **How good a whole sweetpotato is.** Grades are for single views, and damage may be on another side.
- **Whether the grades are right, or whether both groups were graded the same way.** Nobody checked the grades
  for this project.
- **Why the scores dropped,** or why the image model did better on the new source. The source, freshness,
  lighting, camera, image size and types of damage all differ between the groups. The grading may differ too.
- **How it would work with other vegetables, farms, cameras or sorting lines.** This project has one vegetable
  and two sources. The dataset doesn't cover India, where Ninjacart works.
- **How well it finds sweetpotatoes in a photo.** The outlines were already provided. A real system would also
  need to find each one, which would add time and mistakes.
- **Size, weight, damage inside the sweetpotato, food safety or shelf life.**
- **Speed, power use or heat on a real edge device.**

**About the intervals:** they resample whole grocery-store videos. They don't cover labelling mistakes, other
sources or training the models again. The 19 videos may not represent other grocery stores.

## Reproduce

The dataset is 6.8 GB. The pinned packages for opening it only work with Python 3.14 on 64-bit Windows.

```bash
pip install numpy scipy scikit-learn lightgbm torch torchvision pillow matplotlib requests threadpoolctl
python -P -m pip install --target data/tools/py7zr --only-binary=:all: --require-hashes --no-deps --no-cache-dir -r projects/24-vegetable-quality/extract-requirements.txt
python -P projects/24-vegetable-quality/run.py --check    # downloads the dataset and runs the checks
python -P projects/24-vegetable-quality/run.py            # repeats the checks, then runs the scored test
python -P projects/24-vegetable-quality/charts.py         # redraws the charts without scoring again
```
