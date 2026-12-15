#!/usr/bin/env bash
# Reproduce every number in the report. Total about 1.5 hours on an RTX 3070 Ti (8 GB).
# Usage: bash scripts/run_all.sh ../data          (folder written by notebook 01)
# Interrupted? re-run a training line with --resume (it continues from runs/<name>/last.pt).
# Train ONE model at a time on an 8 GB GPU (two ViT runs together run out of memory).
set -euo pipefail
DATA="${1:-../data}"

# 0. training-free reference baselines (most frequent / random / pixel retrieval) ........ ~1 min
python -m src.baselines --data_dir "$DATA"

# 1. BASELINE: CNN encoder + LSTM with soft attention, from scratch ...................... ~10 min
python -m src.train --model cnn_lstm --name cnn_lstm --data_dir "$DATA"

# 2. Self-supervised MAE pre-training of OUR ViT on unlabeled train images only .......... ~25 min
python -m src.pretrain_mae --name mae --data_dir "$DATA"

# 3. ViT variants (each ~10 min). Every change is added to the previous row of the ladder.
python -m src.train --model vit --name vit_scratch --data_dir "$DATA"                                                   # no MAE pre-training
python -m src.train --model vit --name vit_noaux   --data_dir "$DATA" --init_encoder runs/mae/encoder.pt --set model.aux_head=false   # MAE, no auxiliary head
python -m src.train --model vit --name vit_mae     --data_dir "$DATA" --init_encoder runs/mae/encoder.pt                # MAE + aux head + soft conditioning token
python -m src.train --model vit --name vit_guided  --data_dir "$DATA" --init_encoder runs/mae/encoder.pt \
       --set model.cond_hard=true --set model.cond_gt_prob=0.5                                                          # FINAL: findings-guided conditioning

# 4. EVALUATE on the test split (beam search + all metrics), error analysis, comparison table
for r in cnn_lstm vit_scratch vit_noaux vit_mae vit_guided; do
  python -m src.evaluate --run "runs/$r" --data_dir "$DATA"
  python -m src.error_analysis --run "runs/$r" --data_dir "$DATA"
done
python -m src.baselines --data_dir "$DATA" --embed_run runs/vit_mae      # retrieval baseline with the embeddings of our encoder
python -m src.compare runs/baseline_most_frequent runs/baseline_random runs/baseline_retrieval_pixels \
       runs/baseline_retrieval_vit_mae runs/cnn_lstm runs/vit_scratch runs/vit_noaux runs/vit_mae runs/vit_guided \
       --out runs/results_table.md
for r in cnn_lstm vit_scratch vit_noaux vit_mae vit_guided; do python -m scripts.diagnose_image_use --run "runs/$r" --data_dir "$DATA" --split val; done

# 5. export the model used by the demo
mkdir -p checkpoints && cp runs/vit_guided/best.pt checkpoints/best_vit.pt
echo "Done. Launch the demo with:  CXR_CKPT=checkpoints/best_vit.pt python app/app.py"
