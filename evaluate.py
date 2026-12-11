import argparse, glob, os, re
import numpy as np
import torch
import torch.nn as nn
from src.training.train_multimodal import MultimodalTrainer

NAMES = ["Neutral", "Sad", "Fear", "Happy", "Disgust", "Surprise", "Anger"]

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--checkpoint", help="path to a .pth file in checkpoints")
a = ap.parse_args()

if not a.checkpoint:
    print("Saved models:")
    for f in sorted(glob.glob("checkpoints/*.pth")):
        print("  ", f)
    print('\nRun again with --checkpoint "checkpoints\\<file>.pth"')
    raise SystemExit

modality = re.search(r"maet_([a-z]+)_", os.path.basename(a.checkpoint)).group(1)
ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
cfg = {"batch_size": 128, "num_workers": 0}
tr = MultimodalTrainer(cfg)
_, val_loader, dataset = tr.prepare_data(a.data_dir, modality, 1.0)
model = tr.build_model(dataset)
model.load_state_dict(ck["model_state_dict"])
loss, acc, f1, preds, labels = tr.validate(model, val_loader, nn.CrossEntropyLoss())
preds, labels = np.array(preds), np.array(labels)

print(f"\nModality: {modality} | Checkpoint epoch: {ck['epoch'] + 1}")
print(f"Overall: {int((preds == labels).sum())} / {len(labels)} correct = {acc:.2f}%  (F1 {f1:.2f}%)")
print("\nPer emotion (correct / total):")
for c, n in enumerate(NAMES):
    m = labels == c
    if m.sum():
        print(f"  {n:<9} {int((preds[m] == c).sum()):>5} / {int(m.sum()):<5} = {100 * (preds[m] == c).mean():5.1f}%")
print("\nConfusion matrix (rows = true emotion, columns = predicted):")
print(" " * 10 + "".join(f"{n[:5]:>7}" for n in NAMES))
for c, n in enumerate(NAMES):
    row = [int(((labels == c) & (preds == p)).sum()) for p in range(7)]
    print(f"{n:<10}" + "".join(f"{v:>7}" for v in row))