# Mineralizer

Instance segmentation and quantification of mineral grains in microscope images
of heavy-mineral sand separates. A microscope image goes in; the model outlines
every grain it finds, assigns each one to garnet, green silica, ilmenite, rutile
or zircon, and the app reports how many grains of each class are present, how
much area each class covers, and what share of the detected mineral area that is.

It is built to answer a question a lab actually asks of a grain mount: what is
this fraction made of, and how much of it. The internal version of this tool was
a Flask application used on real sample fractions, with a polygon editor for
correcting the model, session averaging across several fields of one sample, an
Excel export and a YOLO-format annotation export. This repository is that
pipeline rebuilt for the public: same measurement, same class map, a Streamlit
interface, and a demo that runs on an image you upload.

**What it does not report is an accuracy figure.** There is no mAP, no IoU and
no per-class precision or recall anywhere in this repository, because an
accuracy number belongs to a held-out split, and the split is part of a dataset
that is not published (see [the data](docs/dataset.md)). A number here would
have to be borrowed from somewhere else, and a borrowed number is worse than an
absent one.

<!-- Deployed URL goes here once the app is deployed; see Deploy below. -->

## The pipeline

1. **Load.** One image, or two captures of the same field. With two, the pair is
   blended 50/50 before analysis, which is what the lab workflow does: the same
   field is recorded twice as an UP and a DOWN capture, and averaging the pair
   flattens the illumination gradient across the frame. Averaging does not add
   resolution.
2. **Segment.** A YOLO instance-segmentation model runs one forward pass. Masks
   are upsampled to image resolution.
3. **Threshold.** Detections below 0.5 box confidence are discarded. Mask
   probabilities above 0.5 are mineral; the rest are background.
4. **Outline.** Each instance mask is contoured (`cv2.findContours`, external
   contours only), simplified at 0.5 % of its perimeter (`approxPolyDP`) and
   stored with coordinates normalised to the image. A contour that collapses
   below three points is dropped, and an instance with no usable contour is
   dropped with it.
5. **Measure.** Per class: instance count, mask area in pixels, and area
   fraction.
6. **Average.** Several analyses of one sample combine into a session row:
   counts are averaged per analysis, and fractions are recomputed from summed
   class areas, so a dense field counts more than a sparse one. It is not the
   mean of the per-image percentages.
7. **Export.** The numbers as CSV, in the same column layout as the internal
   Excel export. The polygons as YOLO-format `.txt` plus a `data.yaml`, zipped.

## What is measured, and what is not

Every quantity the app prints, with the exact definition and the honest reading:

| Quantity | How it is computed | What it is not |
| --- | --- | --- |
| Instances per class | Count of instances whose mask produced at least one polygon of 3+ points | Not a grain-size distribution, and not every grain in the field: grains the model missed, and instances too small to contour, are absent |
| Area per class | Pixels where the instance mask exceeds 0.5, summed per class | Not µm². No pixel-to-micron calibration is applied, so the numbers are scale-free |
| Fraction per class (%) | Class area ÷ total **detected** mineral area × 100 | Not modal abundance of the slide. Epoxy, matrix, pores and everything the model missed are outside the denominator, so the five classes always sum to 100 % |

Three consequences worth stating plainly:

- **The denominator is the detected mineral area.** A field where the model
  segments 40 % of the frame reports the composition of that 40 %, not of the
  slide. This is the right quantity for comparing fractions, and the wrong one
  for reporting a whole-rock mineralogy.
- **Areas are pixels, not physical units.** Turning them into weight percent
  needs a pixel scale, a density per mineral and a stereological correction for
  a polished section. None of those is in this repository.
- **Overlapping instances are not de-overlapped.** Where two masks overlap, both
  are counted and both areas are added, so that region is measured twice. The
  internal application had an overlap-removal step commented out, and this
  repository reproduces the behaviour it shipped with rather than silently
  changing the numbers.

## Try it

Upload your own microscope image. Nothing in the demo needs the training data,
and no sample image ships with this repository.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then: name the sample, pick the fraction, upload an image (and a second capture
of the same field if you have one), press **Analyse**. You get the segmented
overlay, the per-class table, a running session table across analyses, and two
downloads: the measurements as CSV and the polygons as YOLO annotations.

The fraction you pick is recorded with the sample and printed in the export. It
does not select a model: one checkpoint serves every fraction, as it did in the
internal application. Leucoxene is one of the fractions and is not one of the
five predicted classes.

## The data

The model was trained on annotated microscope images of heavy-mineral sand
separates, grouped by mineral fraction. No image from that set is published
here, in any form, and none is needed to run anything in this repository.

[`docs/dataset.md`](docs/dataset.md) describes the set in words: what was
photographed, how it was labelled, the preprocessing variants, and what the page
deliberately leaves out. The annotated set is not distributed here; enquiries
about access go to the author, and access is the data owner's decision.

## Weights

| File | Size | Where it belongs |
| --- | ---: | --- |
| `segmenter_1.pt` | 6.8 MB | in the repository, `models/` (the one the demo is built around) |
| `segmenter_2.pt` | 6.8 MB | in the repository, `models/` |
| `segmenter_6.pt` | 125 MB | Release asset |
| `segmenter_3.pt` | 373 MB | Release asset, or kept locally |
| `segmenter_4.pt` | 431 MB | Release asset, or kept locally |

GitHub refuses files above 100 MB, so only the small checkpoints can live in the
tree; the rest go on the Releases page, where a 431 MB asset is fine. The
internal application loaded `segmenter_3.pt` for every fraction. The demo is
built around `segmenter_1.pt`, the checkpoint small enough to live in the
repository and light enough to run on a free CPU host.

The path is configurable, so a heavier checkpoint can be dropped in without
touching code:

```bash
MINERALIZER_WEIGHTS=/path/to/segmenter_3.pt streamlit run app.py
python scripts/check_weights.py models/segmenter_1.pt   # task, classes, class order
```

The app refuses to start without a checkpoint in `models/`, and says so. It
never falls back to an untrained placeholder, because a measurement from an
untrained model is worse than no measurement.

## Repository layout

```
mineralizer/
├── app.py                    Streamlit demo
├── mineralizer/
│   ├── config.py             class map, thresholds, weights resolution
│   ├── segmenter.py          model loading and inference
│   ├── quantify.py           counts, areas, fractions, polygon extraction
│   ├── averaging.py          capture-pair blending, session averaging
│   ├── pipeline.py           one analysis, end to end, no interface attached
│   ├── visualize.py          overlay drawing
│   └── export.py             CSV and YOLO annotation export
├── models/README.md          which checkpoint goes where
├── docs/dataset.md           the dataset, in words
├── scripts/check_weights.py  verify a checkpoint before trusting it
├── tests/test_quantify.py    the measurement maths, on synthetic masks
├── tests/test_pipeline.py    one analysis end to end, with a stand-in model
├── requirements.txt          pinned for a free CPU deploy
├── requirements-dev.txt      test dependencies, no torch
├── packages.txt              system libraries for that deploy
└── .github/workflows/tests.yml  CI: the same pytest run on every push
```

The measurement code is separated from the interface on purpose: `quantify.py`
and `averaging.py` are plain numpy and OpenCV, and the tests run against them
with no model, no GPU and no data.

## Deploy on a free CPU host

Streamlit Community Cloud, one vCPU, no GPU:

1. Push this repository to GitHub.
2. On share.streamlit.io, point a new app at `app.py`.
3. Put `segmenter_1.pt` in `models/`. It is 6.8 MB, so it can live in the repo;
   `.gitignore` excludes `*.pt` by default, so add the file with `git add -f` or
   ship it as a Release asset and fetch it in a startup step.

`requirements.txt` pins `torch==2.2.2+cpu` from PyTorch's CPU wheel index. Plain
`torch` from PyPI is a CUDA build that pulls gigabytes a CPU host cannot use, and
the free tier will fail installing it. `packages.txt` installs `libgl1` and
`libglib2.0-0`, which OpenCV needs even headless.

Inference runs on CPU only. The free tier is one vCPU, which is why the small
checkpoint is the one that makes the demo usable; a 373 MB checkpoint will load
and run, slowly. Nothing is stored: uploads live in the session and disappear
when the tab closes.

## Tests

```bash
pip install pytest
python -m pytest tests -q
```

Sixteen tests, all on synthetic masks with areas known exactly, so every
expected number is arithmetic rather than a fixture from the training data:
counts and areas per class, the fraction denominator, polygon normalisation, the
dropped-instance rule, unknown class ids, area-weighted session averaging
against a mean of percentages, capture-pair blending, the CSV column layout, the
annotation zip (including two analyses of one sample not overwriting each
other), and one end-to-end analysis through a stand-in model that returns masks
at fixed positions. No weights, no data, no GPU, and the whole run takes under a
second, so CI does it on every push (`.github/workflows/tests.yml`).

## Differences from the internal application

| | Internal (Flask) | This repository |
| --- | --- | --- |
| Interface | Bootstrap page, JSON endpoints | Streamlit |
| Session | Flask-Session on the server's filesystem | Streamlit session state, nothing persisted |
| Polygon correction | In-browser editor: relabel or delete a polygon, numbers update | Not in the demo; the measurement code keeps the polygon list the editor consumed |
| Export | Appends rows to `results.xlsx` | CSV download, same columns |
| Weights | `segmenter_3.pt` | small checkpoint by default, path configurable |
| Mask resolution | Assumed to match the image | Resized to image resolution when it does not |

The mask resize is the one behavioural change. The internal code normalised
polygon coordinates against the mask's own shape, which is correct only when the
mask is already at image resolution. It is a guard against a silent
misplacement, not a change to the measurement.

## Limitations

- No accuracy metric is published, and none can be derived from this repository.
- No pixel scale, so areas are in pixels and fractions are relative.
- One confidence threshold for the whole image; no per-class calibration.
- Overlapping instances are counted twice.
- Grains the model does not detect are invisible to every number the app prints,
  and nothing in the output says how much of the frame went unsegmented beyond
  the detected area total.
- The demo analyses one field at a time. It has no notion of a sample's worth of
  fields unless you add each analysis to the session yourself.
- Not a validated instrument: no repeatability study, no inter-annotator
  agreement, no comparison against a point-count.

## Licence

The code in this repository is public to read and to learn from. No licence is
granted for the trained weights, and the dataset is not distributed.

## Author

Mahmoud Hamza Abdella — [github.com/hamzawyNerd](https://github.com/hamzawyNerd)
