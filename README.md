# Kaggle S6E12: Predicting Employee Attrition

**Final result: 246th of 3,525 teams (top 7%), private score 0.83888**, as the two-person team "Will & Rayyan" with
[Will](https://www.kaggle.com/wguesdon). Up from about 585th on the public leaderboard. Checked on 1 January 2027, while Kaggle
still listed the ranking as preliminary.

Metric: ROC AUC. The competition closed on 31 Dec 2026 at 23:59 UTC.

## Run it
Needs Python 3.13. Timings are from an Apple M4 with 16 GB of memory.
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
1. Sign in to Kaggle, accept the rules and click **Download All** on the
   [data page](https://www.kaggle.com/competitions/playground-series-s6e12/data). Leave it in Downloads.
2. `./run_all.sh` fetches the public prediction banks, trains the models and writes `submissions/`.

`results/` keeps this repo's own model predictions, the four submission files it built and the GPU training logs.

Not in this repo: competition data (Kaggle's rules forbid redistributing it) and other people's prediction
files (downloaded from their authors).

## How it works
| Step | File | What it does |
|---|---|---|
| Features | `src/features.py` | Raw columns, generator residuals, a token for every exact value, digits and key pairs |
| Own models | `src/train.py` | Per-value logistic GLM; LightGBM boosted from it; neural net on the Apple GPU (XGBoost and CatBoost code included, slow) |
| Public models | `src/banks.py` | Lines up public out-of-fold predictions; removes blends, near copies and members early-stopped on the scored fold (where labelled) |
| Stack | `src/stack.py` | Penalised logistic stack, scored with nested CV on three splits |

## How the files scored
| File | Nested CV | Public (20%) | Private (80%) |
|---|---|---|---|
| Will's best file, which set the team's rank | | 0.83899 | **0.83888** |
| `team.csv`: `clean.csv` joined with models from Will | 0.837948 | 0.83892 | 0.83886 |
| `safe.csv` | 0.837877 | 0.83893 | 0.83883 |
| `clean.csv`: never mixes models made on different data splits | 0.837905 | 0.83889 | 0.83881 |
| `bold.csv`: adds a bank whose gain looked like overfitting | 0.838054 | 0.83873 | 0.83870 |

Both final picks were files made by Will. This repo builds `safe.csv`, `clean.csv` and `bold.csv`. Will's models and the code for
`team.csv` are not included.

- **The overfitting warning held up.** `bold.csv` had the highest nested CV here and the lowest private score.
- **Small CV gaps did not decide the order.** `clean.csv` was 0.000030 ahead of `safe.csv` in nested CV and finished 0.00002 behind it.
- **Teaming up helped.** Will's file beat the best file from this repo by 0.00005.
- **The 0.846 public scores did not last.** The winning private score was 0.83952, and 50th place was about 0.83903.

The sections below were written during the competition and are left as they were, so "the picks" there means the plan at that time.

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

## Every shared bank, one split at a time (28 Dec)
`download_banks3.sh`, `src/banks3.py`, `src/stack3.py`, `src/carry.py`, `src/final3.py`. Reports: `reports/stack3.log`, `reports/banks3_members.csv`, `reports/carry.txt`.

- **More models.** 23 more public banks give 898 usable members, 520 after removing copies (the first blend had 313).
- **Which split was each model made on?** `banks3.py` works it out from the predictions. Rows that share an exact value get slightly different scores in each fold, because each fold has its own trained copy, so the spread between folds is above chance only for the split really used. On models whose split is known it gets 131 of 131 5-fold models right and 76 of 78 10-fold ones, with 2 left unclear. It also shows that one author's models, which a large public bank sets aside as "other split", are on the standard split.
- **Results**, with the rule written in `stack3.py` before they were seen:

| Blend | Members | Nested CV |
|---|---|---|
| 5-fold members of the first blend | 259 | 0.837780 |
| All clean 5-fold members | 435 | 0.837789 |
| 10-fold members alone | 53 | 0.837788 |
| **Those two averaged (`clean.csv`)** | | **0.837905** |
| First blend (`safe.csv`), splits mixed (three near-copies dropped) | 310 | 0.837875 |

- The 174 new 5-fold members add +0.000010, which is inside the noise (the same members with shuffled rows cost 0.000035, so they are not harmful). Averaging the 5-fold and 10-fold blends adds +0.000115 (5.6 standard errors, up on all three stacking splits).
- Against `safe.csv` the new file is +0.000030 better (1.8 standard errors), so it is probably a little better, not proven better. The two agree at a rank correlation of 0.99987.
- `carry.py`: on our own two models, the gain from blending did show up on rows no model had seen. Another team reported the opposite for mixed-split banks, so the clean version is preferred.

## Five more ideas, none kept (28 Dec)
`clean.csv` scored 0.83889 in public against 0.83893 for `safe.csv`. A gap of 0.00004 is inside the noise, so the picks still go by nested CV.

| Idea | Script | Result |
|---|---|---|
| Smarter weights for the blend (shrink towards groups of similar models, or by how much they differ) | `src/weights.py` | -0.000012 to +0.000003, no gain |
| Our own network, GLM and LightGBM on the 10-fold split | `src/ten_own.py`, `src/ten_check.py` | -0.000001 on the final average, no gain |
| Weights corrected for test predictions being averaged over folds | `src/testcov.py`, `src/testcov_sim.py` | +0.000002 to +0.000012 on unseen rows, inside the noise; in simulation it helps or hurts depending on the assumption, so not used |
| Transformer in a small blend | `src/gentf_worth.py` | about +0.00002, and the 10-fold group already has one |
| A third data split | `src/third.py` | about +0.00002 at best with six strong models. Estimated by cutting down the 10-fold group, not by training one |

No new submission was built from this.

## Can the 0.845 leaderboard trick help us? No (28 Dec)
The method is [Omralinov Tamerlan's NARWHAL](https://www.kaggle.com/code/omralinovtllama/s6e12-narwhal-public-sota): use hundreds of public scores to guess the hidden public labels, then re-sort the file. [Vedant Singhal](https://www.kaggle.com/code/vedant26s/s6e12-0-84-lb-trick-public-up-private-down) replayed it first. `src/lbtrick.py` repeats the test on our own blend with 800 pretend submissions and 8 random splits (output `reports/lbtrick.txt`):

| Version | Public 20% | Private 80% |
|---|---|---|
| Full trick | +0.0047 | **-0.0033**, down in 8 of 8 |
| A quarter of the move | +0.0019 | -0.0002, down in 8 of 8 |
| A tenth of the move | +0.0008 | -0.00002 |
| Best gentle version of 18 | +0.00007 | +0.000005, far below the 0.00003 set beforehand as worth using |

`src/lbfiles.py`: judged by our own probabilities, which predicted the private loss in the replay closely (-0.0035 against -0.0033), the two real 0.84581 files should score about 0.0066 below `clean.csv` on the private rows. This assumes their moves carry no information about private rows. The entries are unchanged.

## Models hidden in notebook outputs (28 Dec)
Some authors leave model predictions in a notebook's output without making a dataset. `src/banks4.py` (output `reports/banks4.log`, `reports/banks4_members.csv`) takes 16 such notebooks: 57 new 5-fold models and 3 new 10-fold ones after removing copies, among them a transformer reading the columns in reverse, two ResNets and several GLM-started boosters (best 0.83703 alone).

| Added to | New models | Nested CV change |
|---|---|---|
| 5-fold blend | 57 | +0.000002 (0.3 standard errors) |
| 10-fold blend | 3 | -0.000004 |
| `clean.csv` | 60 | +0.000002 (0.5 standard errors) |

None passed the rule set beforehand, so no new file was written. About 220 of 576 public notebooks were not looked at, because Kaggle stopped answering after many requests in a short time. After 174 new models added 0.00001 and these 57 added nothing, more of the same kind is unlikely to help.

## Pretrained transformer on Kaggle GPUs (31 Dec)
`kaggle/` holds the training script and `src/pretf_check.py` the original test. The two-seed averages score 0.836900, and 0.837030 after the second
stage, our best single model. Added to the final joint blend they change nested CV by less than 0.000001, so they were not used.
