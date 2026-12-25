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
| File | Nested CV | Public score | Role |
|---|---|---|---|
| `submissions/safe.csv` | 0.837877 | 0.83893 | Final pick 1. Leaves out one bank whose gain looks like overfitting |
| `submissions/bold.csv` | 0.838054 | 0.83873 | Final pick 2 for now. Includes that bank: higher CV but lower public score, the overfitting pattern |
| `submissions/middle.csv` | not scored | not submitted | Average of the ranks of the two |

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

## Is any signal left? (25 Dec)
`src/leftover.py` looks for patterns in what the safe stack gets wrong: every single column, all 351 column pairs, and LightGBM started from the stack's own prediction. On our simple GLM (the control) it finds clear misses. On the stack it finds none, and boosting from it lowers held-out AUC. So new pair features are unlikely to help; the route left is stronger single models and averaging. `src/stackers.py`: other ways of combining the members change nested CV by 0.00003 at most.

## Bigger transformer, trained on Kaggle GPUs (25 Dec)
`kaggle/gentf_big.py` scores 0.836849 on its own, our best single model (LightGBM: 0.835373). It does **not** improve the safe stack: `src/check_new.py` gives a gain of -0.000001 against a pass rule fixed before the result, and `src/adds.py` gives it a weight of 0.6 standard errors beside the stack, while a planted signal worth 0.00004 is seen clearly. `src/hidden.py` finds nothing in row order, ids, near-duplicate rows or the original dataset either. No new submission was built from it.

A second version (finer income tokens, random column orders, 20 passes) scores 0.836933, and the average of the two 0.837024. Neither improves the safe stack under the same rule (gains of about 0.000000). `data/kaggle_runs/` holds the raw outputs and is not in git.

## More rows and teaching (26 Dec)
`src/more_data.py`, on three folds that no clean model saw, with the pass rule fixed before the results. Output: `reports/more_data.txt`.

| Idea | Gain | Verdict |
|---|---|---|
| LightGBM on all rows, against five models on 80% each | -0.000020 | no gain |
| Neural network, same comparison | -0.000197 | worse |
| Student network taught by a clean teacher blend, added to that teacher | -0.000002 | no gain |
| Same student, taught from ordinary 5-fold predictions | +0.001478 | **fake**, see below |

- One model does improve with all the rows (LightGBM +0.0004, network +0.0010), but averaging five models trained on different 80% slices already recovers that.
- The last row is a leak. Ordinary 5-fold predictions come from models that saw the labels of the rows being scored, so the student learns them second-hand. A student taught from the 313-model stack would show the same kind of fake gain, so none was built, and a cross-validation score that jumps after teaching on out-of-fold predictions should not be trusted.

No new submission was built from this.
