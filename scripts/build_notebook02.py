"""Builds notebooks/02_modeling_evaluation_demo.ipynb (results notebook). Execute with:
    jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling_evaluation_demo.ipynb
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# CS495 Final Project: modeling, evaluation and demo

**Chest X-ray report generation** with a ViT encoder (masked-autoencoder pre-training), an auxiliary finding head that guides the decoder, and a Transformer decoder, all trained from scratch on IU X-Ray. The final model is `runs/vit_guided`.

This notebook is **pre-executed**: it reads the trained runs in `runs/` and shows training curves, test results, the image-use test, the error analysis, sample predictions and attention maps. It does not retrain anything. To reproduce the runs, use `bash scripts/run_all.sh ../data` (about 1.5 hours on an RTX 3070 Ti), then re-run this notebook.

Data preparation is in `01_data_preparation.ipynb` (Deliverable 2)."""),
code("""import json, subprocess, sys
from pathlib import Path
import pandas as pd, torch
from IPython.display import Image as IPImage, display, Markdown
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
import os; os.chdir(ROOT); sys.path.insert(0, str(ROOT))
DATA = '../data'
print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
from src.data import Artifacts
art = Artifacts(DATA)
print('vocab', art.vocab_size, '| labels', art.n_labels, '| image crop', art.crop, '| seq_len', art.seq_len)"""),
md("## 1. Self-supervised pre-training (masked autoencoder)\nThe ViT encoder learns to rebuild hidden patches of the training images (75% hidden). No labels, no external weights."),
code("""h = pd.read_csv('runs/mae/history.csv') if Path('runs/mae/history.csv').exists() else None
print(open('runs/mae/log.txt').read().splitlines()[0]); print(open('runs/mae/log.txt').read().splitlines()[-3])
display(IPImage('runs/mae/mae_reconstructions.png'))"""),
md("## 2. Training curves of the supervised runs\nBest checkpoint = highest greedy CIDEr on the validation set."),
code("""runs = ['vit_guided', 'vit_mae', 'vit_noaux', 'vit_scratch', 'cnn_lstm']
runs = [r for r in runs if Path(f'runs/{r}/history.csv').exists()]
subprocess.run([sys.executable, '-m', 'scripts.plot_curves', '--runs', *[f'runs/{r}' for r in runs], '--out', 'runs/curves.png'], check=True)
display(IPImage('runs/curves.png'))
for r in runs:
    h = pd.read_csv(f'runs/{r}/history.csv'); b = h.loc[h.val_cider.idxmax()]
    print(f"{r:12s} epochs run={len(h):2d}  best epoch={int(b.epoch):2d}  val CIDEr={b.val_cider:.3f}  val NLL={b.val_nll:.3f}")"""),
md("## 3. Test results (test split, scored once)"),
code("""order = ['baseline_most_frequent', 'baseline_random', 'baseline_retrieval_pixels', 'baseline_retrieval_vit_mae', 'cnn_lstm', 'vit_scratch', 'vit_noaux', 'vit_mae', 'vit_guided']
order = [r for r in order if Path(f'runs/{r}/results_test.json').exists()]
out = subprocess.run([sys.executable, '-m', 'src.compare', *[f'runs/{r}' for r in order], '--out', 'runs/results_table.md'], capture_output=True, text=True)
print(out.stdout)"""),
md("## 4. Does the model use the image? (per-word NLL on validation)\nReal images should give a lower NLL than another study's images or blank images. A gap near 0 means the decoder ignores the image."),
code("""for r in ['cnn_lstm', 'vit_scratch', 'vit_noaux', 'vit_mae', 'vit_guided']:
    o = subprocess.run([sys.executable, '-m', 'scripts.diagnose_image_use', '--run', f'runs/{r}', '--data_dir', DATA, '--split', 'val'], capture_output=True, text=True)
    print(o.stdout.strip().replace('\\n', '\\n  '))"""),
md("## 5. Error analysis of the final model (test)"),
code("""o = subprocess.run([sys.executable, '-m', 'src.error_analysis', '--run', 'runs/vit_guided', '--data_dir', DATA], capture_output=True, text=True)
print(o.stdout)"""),
md("## 6. Sample predictions (test split)"),
code("""p = pd.read_csv('runs/vit_guided/predictions_test.csv')
for i in [0, 5, 12, 40]:
    r = p.iloc[i]
    print(f"uid {r.uid} | expert tags: {r.expert_tags}\\n  REFERENCE: {r.reference}\\n  GENERATED: {r.generated}\\n  labeler on generated: {r.generated_tags}\\n")"""),
md("## 7. Cross-attention maps\nWhere the decoder looks (frontal left, lateral right) for each sentence. Example images are taken from the test split and are not redistributed."),
code("""import numpy as np
from PIL import Image
from src.checkpoint import load_checkpoint
from src.data import preprocess_pil
from src.decode import generate
from src.visualize import attention_figure, fig_to_pil, pretty
import matplotlib.pyplot as plt
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model, ck = load_checkpoint('runs/vit_guided/best.pt', dev)
vocab, norm, cfg = ck['vocab'], ck['norm'], ck['cfg']
punct = [i for i, w in enumerate(vocab) if w in ('.', ',')]
rec = pd.read_csv(f'{DATA}/records.csv'); vm = np.load(f'{DATA}/view_mask.npy'); imgs = np.load(f'{DATA}/images_256.npy', mmap_mode='r')
t = rec[(rec.split == 'test') & (vm[:, 0] > 0) & (vm[:, 1] > 0)]
i = t[t.problems_list.str.contains('cardiomegaly')].index[3]
x = torch.stack([preprocess_pil(Image.fromarray(np.array(imgs[i, v])), norm) for v in range(2)])[None].to(dev)
m = torch.ones(1, 2, device=dev)
ids = generate(model, x, m, ck['seq_len'], cfg['decode'], punct)[0]
print('expert tags :', rec.loc[i, 'problems_list']); print('reference   :', rec.loc[i, 'report']); print('generated   :', pretty([vocab[j] for j in ids]))
fig = attention_figure(model, x, m, ids, vocab, norm); display(fig_to_pil(fig))"""),
md("""## 8. Demo

```bash
CXR_CKPT=checkpoints/best_vit.pt python app/app.py      # Gradio, http://127.0.0.1:7860
```
The interface takes a frontal and an optional lateral image and returns the draft report, the 16 finding probabilities and the cross-attention overlays. It runs the real model, no external service. Academic prototype, not a medical device."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "cxr", "display_name": "cxr (venv)", "language": "python"}})
nbf.write(nb, 'notebooks/02_modeling_evaluation_demo.ipynb')
