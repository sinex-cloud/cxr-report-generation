# Multimodal Chest X-Ray Report Generation (ViT encoder + Transformer decoder, from scratch)

CS495 Deep Learning, Fall 2026 · Theme: Smart Healthcare & Biomedical AI · Dataset: IU X-Ray (Open-i)
Team: Nadia Ben Njima, Rahma Sbei, Mariem Lahmer, Ahmed Brini

> **Academic prototype, not a medical device.** Generated reports can be wrong, generic or hallucinated.

## What is in here
| Component | Where | Notes |
|---|---|---|
| Data preparation (Deliverable 2) | `notebooks/01_data_preparation.ipynb` | writes the arrays used everywhere else |
| **Core model**: ViT encoder + Transformer decoder + auxiliary finding head + conditioning token | `src/models/{vit,decoder,report_model,layers}.py` | trained from scratch, attention written by hand |
| Self-supervised pre-training (masked autoencoder, our own ViT, train images only) | `src/models/mae.py`, `src/pretrain_mae.py` | no external weights |
| **Baseline**: ResNet-style CNN + LSTM with soft attention | `src/models/cnn_lstm.py` | same splits, same decoding |
| Training-free baselines: most-frequent / random / nearest-neighbour retrieval | `src/baselines.py` | |
| Decoding: greedy and beam search with n-gram blocking | `src/decode.py` | |
| Metrics: BLEU-1..4, ROUGE-L, CIDEr-D, clinical-efficacy F1, AUROC per finding | `src/metrics.py`, `src/evaluate.py` | |
| Error analysis, comparison table, attention overlays, image-use test | `src/error_analysis.py`, `src/compare.py`, `src/visualize.py`, `scripts/diagnose_image_use.py` | |
| Gradio demo (real inference) | `app/app.py` | |
| Results notebook (pre-executed) | `notebooks/02_modeling_evaluation_demo.ipynb` | reads `runs/`, retrains nothing |
| Tests on synthetic data | `tests/`, `scripts/make_synthetic_data.py` | `pytest -q` (~1.5 min) |
| Plain-words map of the project and defense cheat sheet | `docs/PROJECT_MAP.md`, `docs/DEFENSE_QA.md` | |

## Setup (Linux, Python 3.13, NVIDIA GPU optional)
```bash
git clone https://github.com/sinex-cloud/cxr-report-generation.git && cd cxr-report-generation
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # sanity check, no data needed
# 1) run notebook 01 once -> folder with images_256.npy, tokens.npy, labels.npy, records.csv, ... (we use ../data)
# 2) reproduce every result (about 1.5 h on an RTX 3070 Ti):
bash scripts/run_all.sh ../data
# 3) demo
CXR_CKPT=checkpoints/best_vit.pt python app/app.py
```
Single experiments: `python -m src.train --model vit --name my_run --data_dir ../data --set train.lr=1e-4`
(`--set` overrides any key of `configs/config.yaml`; every run stores its config in `runs/<name>/config.yaml`; seed fixed to 42).

## Pipeline
`image(s) 224x224 -> ViT (patch 16, CLS + frontal + lateral tokens with view embeddings) -> [finding head -> p(findings) -> conditioning token] -> cross-attention -> Transformer decoder -> report`
Loss: `L = L_text (cross-entropy) + lambda * L_cls (class-weighted BCE)`; 30% token dropout on the decoder input; AdamW, warm-up + cosine, bf16 mixed precision, gradient clipping; best checkpoint = highest greedy CIDEr on validation.

## Results (test split, 766 studies, scored once; see `runs/results_table.md`)
| Model | BLEU-4 | ROUGE-L | CIDEr | Clinical F1 micro | Clinical F1 macro | AUROC (aux head) |
|---|---|---|---|---|---|---|
| Most frequent report | 0.045 | 0.292 | 0.233 | 0.000 | 0.000 | - |
| Random train report | 0.083 | 0.281 | 0.130 | 0.171 | 0.100 | - |
| Retrieval (pixels) | 0.100 | 0.303 | 0.164 | 0.206 | 0.100 | - |
| Retrieval (ViT embeddings) | 0.104 | 0.303 | 0.188 | 0.248 | 0.158 | - |
| CNN-LSTM baseline | 0.127 | 0.356 | 0.245 | 0.317 | 0.034 | - |
| ViT, no MAE | 0.069 | 0.347 | 0.306 | 0.317 | 0.034 | 0.574 |
| ViT + MAE, no aux head | 0.133 | 0.346 | 0.335 | 0.315 | 0.041 | - |
| ViT + MAE + aux head | 0.133 | 0.345 | 0.347 | 0.313 | 0.037 | 0.696 |
| **ViT + MAE + aux + guided (final)** | 0.131 | 0.347 | 0.326 | 0.326 | 0.076 | 0.699 |

## Design decisions & deviations from the proposal
- **Labels** come from the NLM `Problems` tags, not CheXpert (Deliverable 2). For *evaluating generated text* we use a labeler trained on these tags (`eval.labeler: learned | rules`) and report its agreement with the expert tags. CheXbert is not used.
- **Split** is by study (no patient id in this copy) and is not the published split, so results are comparable only in spirit to the literature.
- **References** for the metrics are the full cleaned reports (16.5 % exceed the 60-word generation limit).
- **Pretrained models**: none. Everything, including MAE pre-training, starts from random weights.
- Only IU X-Ray is used; NIH ChestX-ray14 and MIMIC-CXR remain future work.
- Compared with the first version of the code, we removed METEOR, focal loss, label smoothing, the repetition penalty, attention rollout and the fused-attention switch, and changed model selection from validation loss to validation CIDEr (see the report).

## Known limitations
The model mostly writes generic normal reports; the finding head (AUROC about 0.70) knows more than the text expresses. See the error analysis in the report and in `notebooks/02_modeling_evaluation_demo.ipynb`.

## Data licence
IU X-Ray is CC BY-NC-ND. Processed arrays (`*.npy`) and images are git-ignored: **do not commit or publish them**. Do not commit demo example images either (`app/examples/` is ignored).

## Contributions
Planned split of work (from the proposal): Member 1 data pipeline, Member 2 vision side, Member 3 language side, Member 4 evaluation and deployment. Percentages are given in the signed declaration of the report.
