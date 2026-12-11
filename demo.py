import argparse, os, random, re
import numpy as np
import torch
from src.training.train_multimodal import MultimodalTrainer
from src.utils.safe_forward import safe_model_forward

NAMES = ["Neutral", "Sad", "Fear", "Happy", "Disgust", "Surprise", "Anger"]

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--checkpoint", required=True)
a = ap.parse_args()

modality = re.search(r"maet_([a-z]+)_", os.path.basename(a.checkpoint)).group(1)
ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
tr = MultimodalTrainer({"batch_size": 128, "num_workers": 0})
_, val_loader, ds = tr.prepare_data(a.data_dir, modality, 1.0)
model = tr.build_model(ds)
model.load_state_dict(ck["model_state_dict"])
model.eval()

idx = np.array(val_loader.dataset.indices)
vids = ds.video_ids[idx]
clips = sorted(set(vids.tolist()))
print(f"\nModel: {modality} | trained on other clips, never saw these {len(clips)} clips:")
print(clips)

def predict(sel):
    items = [ds[int(i)] for i in sel]
    kw = {k: torch.stack([it[k] for it in items]) for k in ("eeg", "eye") if k in items[0]}
    with torch.no_grad():
        logits, _ = safe_model_forward(model, **kw)
    return torch.softmax(logits, dim=1).numpy()

while True:
    s = input("\nType a clip number from the list (Enter = random, q = quit): ").strip().lower()
    if s == "q":
        break
    clip = random.choice(clips) if s == "" else int(s) if s.isdigit() else None
    if clip not in clips:
        print("Not in the list, try again.")
        continue
    sel = idx[vids == clip]
    probs = predict(sel)
    pred = probs.argmax(1)
    true = int(ds.emotion_labels[sel[0]])
    print(f"\nClip {clip}: {len(sel)} windows (EEG/eye samples from all subjects)")
    print("Five example windows:")
    for k in random.sample(range(len(sel)), 5):
        p = pred[k]
        print(f"  window {k:>3}: predicted {NAMES[p]:<9} ({100 * probs[k, p]:4.1f}% sure)")
    share = np.bincount(pred, minlength=7) / len(pred)
    print("\nShare of windows predicted as each emotion:")
    for c in range(7):
        print(f"  {NAMES[c]:<9} {'#' * int(round(share[c] * 40)):<40} {100 * share[c]:4.1f}%")
    ok = int((pred == true).sum())
    print(f"\nActual emotion of this clip: {NAMES[true]}")
    print(f"Windows correct: {ok} / {len(pred)} = {100 * ok / len(pred):.1f}%")
    print(f"Most common prediction: {NAMES[int(share.argmax())]}  ->  "
          f"{'CORRECT' if int(share.argmax()) == true else 'WRONG'}")