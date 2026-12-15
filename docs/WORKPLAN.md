# Work plan (Dec 13 → Dec 21-23) and who does what

Everyone must be able to explain EVERYTHING (65 % of the project grade is individual + oral defense). Owners lead, others review.

| When | Task | Owner (review) |
|---|---|---|
| Dec 13 | Create repo, push this code, add teammates; each member runs `pytest -q` and notebook 02 §0 on Colab | all |
| Dec 13 | Run notebook 01 with `SAVE_TO_DRIVE=True`; share the Drive folder | Member 1 |
| Dec 13-14 | `run_all.sh` step 0-1: reference baselines + CNN-LSTM; check it beats "random report" | Member 3 (4) |
| Dec 13-15 | MAE pre-training + core ViT run; look at `history.csv`, tune lr / dropout / epochs on **val** | Member 2 (3) |
| Dec 15-16 | Tune decoding on **val** (beam, n-gram blocking, repetition penalty), then freeze | Member 3 (4) |
| Dec 15-17 | Ablations (scratch, no aux, CNN-LSTM+aux), evaluation on test, `compare`, `error_analysis` | Member 4 (2) |
| Dec 16-18 | Demo: `app/app.py` with the final checkpoint; screen recording as backup | Member 4 (1) |
| Dec 17-20 | Report (LaTeX template from instructors, 8-10 pages) + slides | all |
| Dec 20 | Freeze: clean notebooks (restart & run all), README results table, `git tag v1.0`, submit on Moodle | all |

Git rules: one branch per member, pull requests, commit often with meaningful messages. Never commit data/weights.

Tuning rule: choose hyper-parameters on **val**, report **test** once.
