# Report outline (8-10 pages, use the instructors' LaTeX template)
1. **Problem & motivation** (0.5 p) - radiology workload, task difficulty, imbalance.
2. **Dataset & preprocessing** (1 p) - IU X-Ray, cleaning, 70/10/20 study-level split, tokenisation, labels, augmentation (no flips). Cite numbers from `summary.json`.
3. **Architecture** (2 p) - figure of the pipeline; ViT (patch 16, 6 layers, dim 384, view embeddings), decoder (3 layers, cross-attn), auxiliary head + conditioning token, MAE; baseline CNN-LSTM. Parameter counts (see `runs/*/log.txt`).
4. **Training methodology** (1 p) - loss, optimiser, schedule, AMP, regularisation, early stopping, seeds, hardware, time per run.
5. **Results** (2 p) - table from `runs/results_table.md`; training curves; ablations (MAE, aux head, CNN vs ViT).
6. **Interpretation & error analysis** (1.5 p) - attention overlays (good + bad), `error_analysis_test.json`, hallucination/miss rates, rare classes.
7. **Limitations** (0.5 p) and **Perspectives** (0.5 p). Include the deviations listed in README.
8. **Demo** (0.25 p) - screenshot of the Gradio app + disclaimer.
References: ViT, Transformer, MAE, Show-Attend-Tell, R2Gen (Chen 2020), IU X-Ray (Demner-Fushman 2016).
