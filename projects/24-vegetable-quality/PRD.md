# PRD: Can a small model spot damaged sweetpotatoes from a source it hasn't seen?

Akshay Dhar · 29 November 2026 · Status: v1, committed on its own before any code existed and before any
photos were downloaded.

> Problem brief: "Basic Edge Intelligence System" (Ninjacart) from the Scaler DSML project catalogue. Built
> independently on public data; no affiliation with Ninjacart or Michigan State University.

## Problem

The brief: "Detect vegetable quality using an intelligent edge system that identifies size, colour, and
texture attributes."

Suppose a camera on a sorting line flags damaged sweetpotatoes for a person to check. It needs to run on a
small device, and keep working when sweetpotatoes come from a new supplier.

1. On a new source, does a small image model spot damage better than simple measurements of shape, colour
   and texture?
2. Does the chosen method catch enough damage without wrongly flagging too many good sweetpotatoes?
3. Is it small and fast enough to be worth trying on an edge device?

**This project can't test two parts of the brief:**

- **Size.** The photos have no known scale. Some sweetpotatoes have measured weight, length and width, but
  nothing links those measurements to individual sweetpotatoes in the photos. Quality grades here are based
  on surface defects, not size, so size isn't used.
- **A real edge device.** I only measure file size and speed on a laptop. A smaller device could be much
  slower.

## What had been seen before this was written

- **The dataset's Zenodo page and README,** including its file list, licence, grade definitions, number of
  images and advice on splitting the data. Only the README was downloaded. Not the archive.
- **A [trade article](https://www.vision-systems.com/non-factory/article/55055960/automated-vision-system-sorts-and-grades-sweet-potatoes)**
  (June 2024) about the authors' earlier work, and an abstract of their
  [ASABE paper](https://doi.org/10.13031/ja.16051). They report 91.7% accuracy with four categories, and
  95.8% (defects only) and 93.8% (defects and size) with three. **I won't compare my results with theirs,**
  because the tasks and tests are different.
- **Pages I couldn't read:** the authors' paper in *Computers and Electronics in Agriculture*, a SPIE abstract
  and an MDPI paper about the sorting mechanisms.
- **Other datasets considered:** the Mendeley pages for VegNet and "Nature's Best vs. Bruised" don't say who
  labelled the photos or how many vegetables were photographed. The archive showed a CAPTCHA for their papers
  and for one about another dataset, so I couldn't read any of them. I didn't try to get around it.
- **Not seen:** any photo, video, label file or measurement sheet, or any result for this project.

## Data (real)

**[A machine vision dataset for automated quality inspection and grading of
sweetpotatoes](https://doi.org/10.5281/zenodo.18100484)** by Jiaming Zhang, Yuzhen Lu and Jiajun Xu (Zenodo,
30 December 2025). Licence: **CC BY 4.0**. It's one 6,842,948,428-byte `.7z` file, with the MD5 code
`1e25f38e…`.

| | Research station (Subset B) | Grocery store (Subset A) |
|---|---|---|
| **Used for** | Training and choosing settings | **Testing, once** |
| **Sweetpotatoes** | 267, freshly harvested | 123, bought from shops |
| **Images** | 1,168, at 1280×720 pixels | 232, at 1920×1080 pixels |
| **Videos** | 20 | 19 |
| **Lighting** | Enclosed LED chamber | Ambient indoor lighting |

The sweetpotatoes turned on a roller conveyor while they were filmed. Each one was outlined by hand and
graded in some of the video frames. There are 3,700 graded outlines in total. **Here, a "view" is one outlined
sweetpotato in one frame.**

**How grades were set:**

- **Each grade describes one view,** based on "the visible surface defects in the specific frame". It isn't a
  grade for the whole sweetpotato:
  - **Grade 1:** no defects, or very minor ones. Here it's called **good**.
  - **Grade 2:** visible defects that affect how it looks, such as minor scuffs or skinning.
  - **Grade 3:** serious damage or decay, such as deep cuts or rot.
  - Grades 2 and 3 are both called **defective**.
- **We don't know exactly how the people who graded them worked.** The trade article says "trained people" did
  the manual grading for the 123 grocery-store sweetpotatoes. It doesn't say how many people there were, what
  standard they followed or how often they agreed. Nothing I could read says who graded the research-station
  ones. **If the two groups were graded differently, that could affect the test.**
- **Some details don't match.** For the grocery-store sweetpotatoes, the article describes 285 images, 1,564
  labelled examples and **four** quality categories. The dataset has 232 images for that group and uses
  **three** grades. The images or labels may have changed since the article. The dataset's file tree also
  shows a 20th grocery-store video, but its text says there are 19.
- **There's no ID for each sweetpotato.** The authors say that "randomly splitting frames will result in data
  leakage as adjacent frames capture the same samples", and that videos should be kept separate. I do that.
  **But nothing I read says whether a research-station sweetpotato appears in more than one video.** If any
  do, the research-station scores may be too high. The two groups came from different sources, so according
  to the dataset's description, none of the test sweetpotatoes are in the training data.

## Preparing the views

The outlines in the label files are used as they are. **This project doesn't test finding sweetpotatoes in a
photo.** For each outline:

1. Cut out the sweetpotato, and replace everything outside its outline with grey (128). This stops the
   methods from using the background.
2. Pad it with grey to make a square, then resize it to 224×224 pixels.

Outlines that aren't polygons, have fewer than 3 points or cover less than 100 square pixels are left out.
Points outside the photo are moved to its edge. Both are counted.

## Methods (trained only on research-station views)

**Simple measurements:** LightGBM on 22 numbers. Colour and texture use pixels at least 5 pixels inside the
outline, or all pixels inside it if fewer than 200 would be left:

- **Shape (2):** length ÷ width, using the smallest rectangle (turned to any angle) around the outline, and
  the outline's area ÷ its convex hull's area. The original outline points are used.
- **Colour (12):** the mean, standard deviation, and 5th and 95th percentiles of CIELAB L*, a* and b*.
- **Texture (8), from L*:**
  - the mean, standard deviation and 95th percentile of the gradient;
  - the standard deviation of the Laplacian;
  - the mean and 95th percentile of the standard deviation in each 9×9-pixel square;
  - the share of pixels at least 15 units darker than the median, and the share at least 15 units lighter.

It has 12, 25, 50, 100, 200, 400 or 800 trees. Other settings are fixed: learning rate 0.05, 15 leaves, at
least 20 views per leaf, balanced class weights, seed 42 and one thread.

**Small image model:** MobileNetV3-Small with torchvision's ImageNet weights (`IMAGENET1K_V1`), used only to
turn each image into 576 numbers. Those weights aren't changed. The numbers are scaled, then used in a
logistic regression with balanced class weights. C is 0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10 or
100. The weights were trained on ImageNet, which has its own terms, so check those before commercial use.

**Choosing settings:** for each method, use the highest average AUC from 5-fold cross-validation on the
research-station views. Each video stays in one fold (seed 42), and ties go to the smaller value. **If either
method's best setting is at the end of its range, nothing is scored on the grocery-store views, and Akshay is
asked what to do.**

**Choosing cut-offs:** using the scores for held-out views from those same folds, combined across folds, each
method's cut-off is the highest one that still catches at least 90% of defective research-station views. Views
with a score at or above it are flagged. Each method is then trained on all the research-station views, and
its cut-off isn't changed.

**There must be enough data.** In each group, there must be at least 100 good and 100 defective views. At least
8 videos must have a good view, and at least 8 must have a defective view. The same video can count for both.
If not, nothing is scored on the grocery-store views, and the result is **"not enough data to test this"**. I
won't lower these numbers.

## Tests, with rules set in advance

Each method is scored **once** on the grocery-store views. A view is the unit for every score. Intervals are
90%, from 2,000 resamples of whole grocery-store videos (seed 42). If a resample has only one label, it's
drawn again. The models aren't trained again. The intervals don't cover labelling mistakes or other sources of
sweetpotatoes.

**Test 1: is the image model better?** Its AUC for good and defective views is at least **0.03** higher than
for the simple measurements, and the interval for the difference is above zero.

**Which method do tests 2 and 3 use?** The image model if test 1 passes. If it fails, the simple measurements.
Tests 2 and 3 don't affect this choice. Their results are reported for both methods.

**Test 2: is it good enough?** With the cut-off chosen above, it passes if **both** are true:

- it catches at least **80%** of defective views, and the bottom of the interval is at least 70%;
- it wrongly flags no more than **30%** of good views, and the top of the interval is no more than 40%.

**Test 3: is it small and fast enough?** It passes if **both** are true:

- its saved files, including everything needed to score a view, total no more than **10 MB**
  (10,000,000 bytes);
- the median time per view is no more than **50 milliseconds** on one CPU thread of this laptop. This starts
  with a photo and outline that are already loaded, and includes cutting out the sweetpotato, preparing the
  image, calculating its numbers and scoring it. After 20 warm-up runs, it times the first 200 grocery-store
  views, in order of file name and then their order in each file, or all of them if there are fewer. It
  doesn't include loading the model or reading the photo.

**All these limits, and the rules for enough data, are my judgements, not measured facts.**

| Result | Decision |
|---|---|
| Not enough data | Say it can't be tested fairly with this dataset. Don't recommend a method. |
| Test 1 passes | The image model is better than these measurements on this new source. |
| Test 1 fails | Use the simple measurements for tests 2 and 3. Don't claim that the image model is better. |
| Test 2 fails | Don't use that method to sort sweetpotatoes from a new source without labelled views from that source. |
| Test 3 fails | Don't claim that it's suitable for an edge device. |
| Tests 2 and 3 both pass | That method is **worth trying on a real edge device and sorting line**, with people checking what it flags. **It's not ready for use.** |

Nothing is changed and run again because of a result. If a bug is found, its fix is explained in a dated note.
If it affects results that have already been seen, both versions are reported.

## Other results (these don't affect the tests)

- **How the split affects the score:** each method's average AUC on research-station views with whole frames
  split at random (so the same sweetpotato can be in both training and test data), then with videos kept
  separate. These are compared with its AUC on grocery-store views. The first two use the same chosen
  settings. The video-split score may be slightly too high, because it was used to choose those settings.
- For grocery-store views: average precision, and how often Grade 2 and Grade 3 views are caught. A grade's
  results are only shown if it has at least 30 views.
- On research-station views: how often each method catches defective views and wrongly flags good ones with
  its chosen cut-off, using the scores for held-out views. These may look too good, because they were used to
  choose the cut-off.
- **Example photos, picked at random (seed 42), not chosen by hand:** up to three grocery-store views each of
  defects that were caught, defects that were missed, good sweetpotatoes that weren't flagged and good ones
  that were. They're from the method used for tests 2 and 3. They'll credit the dataset and say they've been
  cropped and had their background removed.

## Before the scored run

Akshay approves each step separately. No downloaded code is run, and there's no "passed" file.

**Step 1: install `py7zr`.** Windows' built-in tar doesn't list support for the compression that `.7z` files
usually use, and 7-Zip isn't installed. If Akshay approves, `py7zr` and the packages it needs are installed
in `data/tools/py7zr`, which Git ignores. It isn't added to the main Python packages. Exact versions and
SHA-256 codes are listed in `extract-requirements.txt`, and pip refuses to install any other files.

**Step 2, `--check`:** downloads the archive (6.8 GB), MobileNet's weights (about 10 MB) and runs the checks
below. It takes out only the photos and label files, not the videos or measurement sheet. **It doesn't
calculate measurements or score anything for grocery-store photos.** It uses their files and labels only for
checks 4, 5 and 8. Every check result is printed and saved, including failures:

1. **Examples worked out by hand:** reading labels and file names, rejecting unsafe archive paths, cutting
   out a view, shape, colour and texture, choosing settings and cut-offs, catch and false-flag rates, the
   rules for enough data and the rules for each test. Changing only the background must not change the
   measurements or the prepared image.
2. **Planted repeats.** In made-up data, each video has its own pattern and a random label. Splitting frames at
   random should give a high AUC (above 0.90), but keeping videos separate shouldn't (0.25 to 0.75).
3. **Planted damage.** Made-up sweetpotatoes have dark spots only if they're defective, and each video has a
   slightly different colour and brightness. With videos kept separate, both methods should get an AUC above
   0.90.
4. **The archive.** Its size and MD5 code must match Zenodo's. Before anything is taken out, its file list
   must have exactly the number of photos and label files in the table. Their paths must all be safe, and
   the files to be taken out must total no more than 10 GB. Afterwards, the folder must contain only those
   files, with no links, and each one must match the size in the archive's list.
5. **The photos and labels:**
   - each photo must have one label file, open correctly, and have the size shown in the table and in its
     label file;
   - file names must give 20 research-station videos and 19 grocery-store videos;
   - every grade must be 1, 2 or 3, and no more than 1% of outlines in either group can be left out;
   - no two photos from different videos or groups can be exact copies;
   - the number of outlines is compared with 3,700, but a difference isn't a failure.
6. **Shuffled labels.** With research-station labels shuffled (seed 0) and videos kept separate, neither
   method should find a pattern (AUC between 0.45 and 0.55). The image model uses C = 0.01, and the
   measurements use 100 trees.
7. **Settings.** Both methods' best settings must be inside their ranges. Their average AUC on
   research-station views is shown for each setting.
8. **Enough data.** Both groups must meet the minimum numbers. The number of good and defective views, and
   videos with each, are shown.

**Step 3, the scored run:** repeats every check except downloading and taking out files again. Instead, it
repeats check 4's size and MD5 checks on the saved archive, and its checks on the extracted files. It stops if
anything fails. Then it scores the grocery-store views once.

## What this can't show

- **How good a whole sweetpotato is.** Grades are for single views, and there's no ID to combine them. Damage
  on another side may not be visible.
- **Whether the grades are right, or whether both groups were graded the same way.** Nobody checked them for
  this project.
- **Why a method does better or worse on the grocery-store views.** The source, freshness, lighting, camera
  and image size all differ between the groups, and the grading may too.
- **How it would work on other vegetables, farms, cameras or sorting lines.** This has one vegetable and two
  groups. Neither is in India, where Ninjacart works.
- **How well it finds sweetpotatoes in a photo.** The outlines are already given, so a real system would also
  need to find each sweetpotato. That would add time and mistakes.
- **Size, weight, damage inside the sweetpotato, food safety or shelf life.**
- **Speed, power use or heat on a real edge device.**

## Rights and privacy

The dataset is licensed under CC BY 4.0. The photos shown in the case study will credit the authors, link to
the licence and say what was changed. The dataset itself won't be shared here. Based on its description, it
doesn't contain personal data. The example photos will be checked for people, names or other personal details
before anything is published.

## What the results showed about this plan (29 November 2026)

Added after the scored run. The text above is unchanged, and so are the results of all three tests. Nothing
was scored again.

- **Replacing everything outside the outline with grey didn't remove all the background.** This PRD said it
  would stop the methods from using the background. But most of the 12 example photos have thin, dark strips
  of background **inside** the dataset's outlines. The image model uses the whole area inside each outline, so
  it may have used these strips. They may also have made its results on the new source worse. Colour and
  texture measurements leave out the outer 5 pixels unless fewer than 200 pixels would be left, so they're
  less likely to be affected. But they may not remove every strip. Shape uses the whole outline.
- **Check 1 couldn't find this problem,** because it only changed the background outside a made-up outline.
  The strips were found by looking at the example photos after the scored run. How many views have them, and
  how much they affect the scores, hasn't been measured.
- **The results apply to these methods with the dataset's outlines.** They don't show that the image model
  uses only the sweetpotato itself. Next time, look at random examples of prepared training views before
  scoring. Also test whether the edge of a view alone can predict its grade.
- **The example photos were checked.** The 12 photos show only sweetpotatoes and thin strips of background,
  with no people, names or other personal details.
- **Only the charts' layout and photo credit changed after the scored run.** Some labels overlapped, and the
  credit wrongly said that the background had been removed. `charts.py` redrew them from the saved results
  and example photos, and `metrics.json` didn't change.
