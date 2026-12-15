# Project map in plain words

Task: given the chest X-ray images of one patient visit (a frontal and a lateral view), write the radiology report.

## The idea in five lines
1. A **Vision Transformer (ViT)** cuts each image into 16x16 patches and turns them into vectors (like words in a sentence).
2. Self-attention lets the patches talk to each other, so the model builds a summary of the image.
3. A **Transformer decoder** writes the report one word at a time. At each step it looks at the image summary through **cross-attention**.
4. An **auxiliary head** predicts which findings are present (16 labels). This gives the encoder a second, easier learning signal, and in the final model its output is given to the decoder as a token (findings-guided training: true labels while training, predicted labels at test time).
5. **MAE pre-training** teaches the ViT to rebuild hidden patches of the training images first, with no labels and no outside data.

## Files

| File | What it does | Where the idea comes from |
|---|---|---|
| `notebooks/01_data_preparation.ipynb` | Downloads IU X-Ray, cleans reports, builds vocabulary, labels and train/val/test split (Deliverable 2) | Chapters on tokenization and data preparation |
| `src/data.py` | Loads the saved arrays, builds batches, class weights | Lab data pipelines |
| `src/models/layers.py` | Multi-head attention written by hand, MLP, encoder and decoder blocks (pre-LayerNorm, residual, GELU, dropout) | Chapter 4, Lab 8 (MiniGPT) |
| `src/models/vit.py` | Patch embedding, positional and view embeddings, encoder stack | Chapter 4 encoder, new: patching an image |
| `src/models/decoder.py` | Causal self-attention, cross-attention, tied output embedding | Lab 8, Chapter 4 encoder-decoder |
| `src/models/report_model.py` | Joins encoder, auxiliary head and decoder; findings-guided conditioning token | Chapter 4 |
| `src/models/mae.py`, `src/pretrain_mae.py` | Masked autoencoder pre-training | New (self-supervised learning, autoencoder idea) |
| `src/models/cnn_lstm.py` | Baseline: small ResNet-style CNN + LSTM with soft attention | Chapter 2 and Lab 5 (CNN), LSTM chapter |
| `src/train.py` | Training loop: AdamW, warm-up + cosine learning rate, mixed precision, gradient clipping, token dropout, best checkpoint by validation CIDEr | Chapter on optimization and early stopping |
| `src/decode.py` | Greedy and beam search generation | Lab 8 (top-k and temperature); beam search is new |
| `src/metrics.py` | BLEU, ROUGE-L, CIDEr, clinical F1, AUROC | New (text metrics) |
| `src/evaluate.py` | Runs a trained model on the test split and writes the metrics | |
| `src/baselines.py` | No-training baselines: most frequent report, random report, image retrieval | |
| `src/compare.py` | Builds the results table | |
| `src/error_analysis.py` | Per-finding errors, how many reports are copies of common reports | |
| `src/visualize.py` | Cross-attention heat maps on the image | |
| `app/app.py` | Gradio demo: upload images, get a report and attention overlay | |
| `scripts/diagnose_image_use.py` | Test: does the model use the image? Compares real, shuffled and blank images | |
| `tests/test_pipeline.py` | 12 automatic tests, including "the model can learn a toy task" and "the decoder cannot see the future" | |

## What is new compared with the course
ViT patching, masked autoencoder, beam search, BLEU/ROUGE/CIDEr, AdamW, class-weighted BCE, token dropout, Gradio. Each one is explained in `docs/DEFENSE_QA.md`.
