# Weights

The demo needs one instance-segmentation checkpoint here. Without it the app
stops and says so; it never falls back to an untrained model, because a
measurement from an untrained model is worse than no measurement.

## Which file

The checkpoints from the original training runs, by size:

| File | Size | Where it goes |
| --- | ---: | --- |
| `segmenter_1.pt` | 6.8 MB | in this folder, in the repository |
| `segmenter_2.pt` | 6.8 MB | in this folder, in the repository |
| `segmenter_6.pt` | 125 MB | Release asset (GitHub rejects files over 100 MB) |
| `segmenter_3.pt` | 373 MB | Release asset or kept locally |
| `segmenter_4.pt` | 431 MB | Release asset or kept locally |

GitHub refuses any file above 100 MB, so only the small checkpoints can live in
the repository. The larger ones belong on the repository's Releases page, where
a 431 MB file is fine, or stay with whoever trained them.

The internal application loaded `segmenter_3.pt` for every fraction. The
repository ships the small checkpoint so the demo runs on a free CPU host; the
larger ones are what the lab used and are what a reproduction should use if you
have the memory for it.

## How the app finds it

`mineralizer/config.py` resolves the path in this order:

1. an explicit path passed to `resolve_weights_path()`;
2. `$MINERALIZER_WEIGHTS`;
3. `models/segmenter_1.pt`, then `models/segmenter_2.pt`, then `models/segmenter.pt`;
4. any single `*.pt` file in this folder.

```bash
MINERALIZER_WEIGHTS=/path/to/segmenter_3.pt streamlit run app.py
```

## Check a checkpoint before trusting it

```bash
python scripts/check_weights.py models/segmenter_1.pt
```

It prints the task, the class names the weights declare, the file size, and
whether the class order matches the fixed map in `mineralizer/config.py`.

## Downloading a Release asset

```bash
curl -L -o models/segmenter_6.pt \
  https://github.com/<owner>/mineralizer/releases/download/<tag>/segmenter_6.pt
```

`.pt` files are ignored by `.gitignore`, so a downloaded checkpoint never lands
in a commit by accident.
