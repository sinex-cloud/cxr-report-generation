# Oral-defense cheat sheet (be able to answer all of these, whoever wrote the code)

Numbers below are TEST results of the final run (`runs/results_table.md`). Say them as they are; do not round them up.

1. **Why a ViT and not a CNN?** Global self-attention over patches, multi-view tokens in one sequence; the CNN-LSTM baseline isolates the effect of the architecture.
2. **How does the ViT see two views?** Patch tokens of both views are concatenated with CLS; learned positional embedding (shared) + learned view embedding; a missing view is masked as keys.
3. **What is cross-attention?** Decoder queries (words so far) attend to image-token keys/values: softmax(QK^T/sqrt(d))V. Heatmaps in the demo are these weights.
4. **Why causal masking?** Position t may only use tokens < t, otherwise teacher forcing would leak the answer (tested in `tests/test_pipeline.py::test_causality_of_decoder`).
5. **Teacher forcing vs inference?** Train: ground-truth previous token (30% of them hidden by token dropout, so the decoder must use the image). Inference: beam search (K=3), 4-gram blocking, length normalisation.
6. **What does the auxiliary head do?** 16-way multi-label (BCE, class-weighted); its probabilities become one extra memory token the decoder can attend to; also supervises the encoder.
7. **Why class weights?** Findings are 3-14 % prevalence; weighting the positives (capped at 10) keeps the head from always answering "absent".
8. **What is MAE pre-training?** Mask 75 % of patches, encode only visible ones, small decoder reconstructs normalised pixels of masked patches; keeps only the encoder. Needs no labels or external weights.
9. **Is anything pretrained?** No. (Say so; the guideline requires a from-scratch core model.)
10. **Which metrics and why more than BLEU?** BLEU/ROUGE/CIDEr measure wording; clinical-efficacy F1 measures whether the right findings are stated; AUROC for the head. Templated normal reports inflate BLEU.
11. **How do the baselines compare?** Quote the table; explain what "most frequent report" scoring high on BLEU tells about the dataset.
12. **Limitations?** Small data (~2.7k train studies), study-level split (no patient id), 16.5 % reports truncated, labels partly anatomical, labeler is not CheXbert, generic/hallucinated text, single dataset.
13. **How did you avoid leakage?** Split first; vocab, label set, mean/std, class weights and the labeler are fitted on train only; hyper-parameters chosen on val; test scored once.
14. **Why no horizontal flip?** It swaps left/right, changing report meaning.
15. **What would you do with more time?** MIMIC-CXR, patient-level split, CheXbert, pretraining on ChestX-ray14, larger models, RL on clinical reward.

## Added after the final runs

16. **What is "findings-guided" training?** The decoder gets one extra token that says which of the 16 findings are present. While training, that token holds the TRUE labels half of the time (teacher forcing on the labels), otherwise the classifier's prediction. At test time it is always the prediction. Effect on test: clinical macro-F1 0.037 -> 0.076, micro-F1 0.313 -> 0.326. Cost: reports with an unsupported finding 2.0 % -> 14.8 %.
17. **Why not just give the decoder the image?** It does see the image (cross-attention). But with 2,677 studies it prefers the most frequent template; the finding token gives it a short, strong signal.
18. **Your clinical F1 is low. Is the model useful?** Honest answer: it is a prototype. It states the findings the classifier is confident about (cardiomegaly F1 0.03 -> 0.29), and writes the normal template for the rest. 11 of 16 findings have zero recall. Limits: 2.7k studies, small head AUROC 0.70.
19. **A random training report has macro-F1 0.100, higher than yours (0.076). Why?** Macro-F1 averages over all 16 labels. A random real report sometimes contains a rare finding, so it gets a little F1 on many labels; our model is silent on most rare labels. Retrieval with our ViT embeddings gets 0.158. Our micro-F1 (0.326) is above all of them.
20. **How do you know the model uses the image?** Image-use test: per-word NLL with the real image vs another study's image vs a blank image. Gap: CNN-LSTM 0.006, ViT without MAE 0.001, final ViT 0.044. Small, but about 7x the baseline.
21. **Why did you select checkpoints on CIDEr and not on loss?** Loss is lowest for the most generic report, so loss-based selection kept a collapsed model (first version: one report for almost all studies). CIDEr is noisy too (a model that always writes the normal report already scores 0.35).
22. **Did you tune on the test set?** No. Epochs, token dropout, guided variants (0.5 vs 0.8 true-label probability) and beam size were compared on validation. Disclose: we had already looked at the test score of the previous model before choosing the guided one, and greedy decoding is reported on test only as a sensitivity analysis.
23. **Single seed?** Yes, one run per model, seed 42. Differences of a few thousandths are noise.

## Plain-words explainers (new things that were not in the course)
- **ViT**: cut the image in 16x16 patches, treat each patch like a word, run a Transformer encoder on them.
- **MAE (masked autoencoder)**: hide 75 % of the patches, make the model rebuild them. No labels needed; teaches the encoder what chest X-rays look like.
- **Beam search**: keep the 3 best partial reports at each step instead of only the best word; usually fewer silly sentences.
- **BLEU / ROUGE-L / CIDEr**: BLEU counts matching word sequences, ROUGE-L matches the longest common word order, CIDEr weights rare phrases more than common ones.
- **AdamW**: Adam (taught) with weight decay applied separately from the gradient step.
- **Token dropout**: while training, 30 % of the previous words given to the decoder are replaced by an "unknown" word, so it cannot only copy language patterns.
- **Class weights**: rare findings count more in the loss so the classifier does not always say "absent".
- **Learning-rate warm-up + cosine**: start with a small learning rate, ramp up for 2 epochs, then decay smoothly.
