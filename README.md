# Kaggle S6E12: Predicting Employee Attrition

Metric: ROC AUC. Deadline: 31 Dec 2026, 23:59 UTC (1 Jan 2027, 05:29 IST).
Limits: 5 submissions a day, 2 final picks.

## Run it
Needs Python 3.13. Timings are from an Apple M4 with 16 GB of memory.
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
1. Sign in to Kaggle, accept the rules and click **Download All** on the
   [data page](https://www.kaggle.com/competitions/playground-series-s6e12/data). Leave it in Downloads.
2. `./run_all.sh` fetches the public prediction banks, trains the models and writes `submissions/`.

Not in this repo: competition data (Kaggle's rules forbid redistributing it), other people's prediction
files (downloaded from their authors) and the generated submission files.

## How it works
| Step | File | What it does |
|---|---|---|
| Features | `src/features.py` | Raw columns, generator residuals, a token for every exact value, digits and key pairs |
| Own models | `src/train.py` | Per-value logistic GLM; LightGBM boosted from it; neural net on the Apple GPU (XGBoost and CatBoost code included, slow) |
| Public models | `src/banks.py` | Lines up public out-of-fold predictions; removes blends, near copies and members early-stopped on the scored fold (where labelled) |
| Stack | `src/stack.py` | Penalised logistic stack, scored with nested CV on three splits |

## Which files to submit
| File | Nested CV | Role |
|---|---|---|
| `submissions/safe.csv` | 0.837877 | Final pick 1. Leaves out one bank whose gain looks like overfitting |
| `submissions/bold.csv` | 0.838054 | Final pick 2. Includes that bank; better only if its gain is real |
| `submissions/middle.csv` | not scored | Average of the ranks of the two |

Select both `safe` and `bold` as the two final submissions. Do not switch picks because of small public score differences.

Own models alone (GLM, LightGBM, neural net) score 0.835533. CatBoost was stopped after two of five folds
(0.83569, 0.83603) and XGBoost was not finished, so neither is in these files.

## Checks for fake gains
| Script | Question it answers |
|---|---|
| `src/experiment.py` | Does a new batch of models help more than the same columns with shuffled rows? |
| `src/groups.py` | Which author's files drive the gain, and do they behave the same on test rows? |
| `src/clones.py` | Is a gain coming from tiny differences between near-identical models? |

## Why not copy the 0.845 public notebooks?
Those scores come from inferring hidden public labels from leaderboard feedback. Vedant Singhal
[replayed a simplified version](https://www.kaggle.com/code/vedant26s/s6e12-0-84-lb-trick-public-up-private-down):
+0.0040 public, -0.0026 private on average. The final ranking uses the private 80%.

## Credits
Public prediction banks: georgymamarin, next2060 (Takehiro Yasuda), superduperspacezebra, sametsssx,
dimitriostsiakoulias, megayak, jinusun, subodhdahal, vedant26s, areebbb, amanatar (bold only), dhananjayk2609,
manmandeai, shahriarahmedseam, aphoristicartist, zhurunda, noir1112, sanikamal.
Original dataset: uditjain13. Generator recipe: Masaya Kawamata.
Some banks also ship a copy of the training labels; `banks.py` never reads those columns.
