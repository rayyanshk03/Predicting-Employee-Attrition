# Saved results

| File | What it is |
|---|---|
| `own_model_predictions.npz` | Predictions from this repo's own models, as log-odds. `<name>_oof` follows the row order of `train.csv`, `<name>_test` that of `test.csv`. |
| `submissions.zip` | `own.csv`, `safe.csv`, `clean.csv` and `bold.csv`, as described in the main README. |
| `gpu_logs/` | Training logs of the three Kaggle GPU runs. |

Names: `own_*` use the 5-fold split and `ten_*` the 10-fold split. `own_gentfbig` and `own_gentfbig2` are the two transformers.
`pretf` and `pretfs` are stages 1 and 2 of the pretrained transformer, each averaged over two seeds.

Everything except `own.csv` in `submissions.zip` is a blend that includes other people's public models, credited in the main README.
There are no competition rows or labels here, and none of Will's models.
