# The data

This page describes the dataset in words. No image from it appears in this
repository: no sample, no crop, no annotated figure, nothing derived from one.
That is a deliberate decision, not a licensing formality. The samples were
photographed during work at a mineral-processing operation, and the images stay
with that operation.

## What the dataset is

Microscope images of heavy-mineral sand separates, taken from a black-sand
processing stream and grouped by mineral fraction. A fraction is the cut of the
separation the sample came from; the fractions that appear in the workflow are
ilmenite, garnet, rutile, zircon, green silica and leucoxene.

Each grain in an image is outlined as a polygon and assigned one of five
classes: garnet, green silica, ilmenite, rutile, zircon. Those five are what the
model predicts. Leucoxene is a sample fraction, not a predicted class.

## How it was labelled

By hand, grain by grain, as instance polygons rather than boxes: the outline of
each grain, so that its area can be measured instead of its bounding rectangle.
Labels were produced in a web annotation tool and exported in the YOLO
segmentation format the training code consumes.

## Preprocessing variants

The same source images exist in several prepared variants, kept side by side so
the segmenter could be tested against the variation it meets in practice:

| Variant | What it changes |
| --- | --- |
| contrast | histogram/contrast adjustment on the source captures |
| denoise | noise reduction before training |
| resize | resolution changes |
| selection | hand-picked subsets of the strongest images |

The variants are a property of the training work, not of the model: the shipped
weights are a single checkpoint, and the demo applies no preprocessing beyond
loading the image and, optionally, averaging a pair of captures.

## Capture

The lab workflow records each field twice, as an UP and a DOWN capture, and
averages the two before analysis. Averaging a pair flattens the illumination
gradient across the field; it does not add resolution. The demo does the same
thing when you upload two captures of the same field, and analyses a single
image when you upload one.

## What this page deliberately does not state

Image counts, instrument and acquisition settings, magnification, pixel scale,
the train/validation/test split, and per-class instance counts are not published
here. They describe the operation's material and its working method, and they
are not this repository's to disclose. Nothing in the code, the demo or the
README depends on them.

This also means the repository reports no accuracy figure. An accuracy number
belongs to a held-out split, and that split is part of the dataset.

## Availability

The annotated set is not distributed with this repository. Enquiries about
access can be made to the author; whether access is granted is the data owner's
decision, not this repository's.
