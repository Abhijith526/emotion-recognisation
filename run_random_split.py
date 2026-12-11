import argparse
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from src.data.seedvii_multimodal_dataset import SEEDVII_Dataset
from src.training.train_multimodal import MultimodalTrainer


class RandomSplitTrainer(MultimodalTrainer):
    """Same everything as run.py (official labels, same settings),
    but windows are split randomly instead of by clip (the original repo's split)."""

    def prepare_data(self, data_dir, modality="multimodal", subset_ratio=1.0):
        print(f"Loading {modality} dataset from {data_dir} (RANDOM WINDOW SPLIT)")
        ds = SEEDVII_Dataset(data_dir=data_dir, modality=modality, subset_ratio=subset_ratio)
        tr_idx, va_idx = train_test_split(np.arange(len(ds)), test_size=0.2,
                                          stratify=ds.emotion_labels, random_state=42)
        shared = set(ds.video_ids[tr_idx]) & set(ds.video_ids[va_idx])
        print(f"Clips present in BOTH train and validation: {len(shared)} of 80")
        bs = self.config.get("batch_size", 32)
        train_loader = DataLoader(Subset(ds, tr_idx), batch_size=bs, shuffle=True, drop_last=True,
                                  num_workers=self.config.get("num_workers", 0))
        val_loader = DataLoader(Subset(ds, va_idx), batch_size=bs, shuffle=False,
                                num_workers=self.config.get("num_workers", 0))
        print(f"Train samples: {len(tr_idx)}, Validation samples: {len(va_idx)}")
        return train_loader, val_loader, ds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--modality", default="multimodal", choices=["eeg", "eye", "multimodal"])
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    cfg = {"num_epochs": a.epochs, "batch_size": 128, "num_workers": 0,
           "learning_rate": 1e-4, "weight_decay": 0.05}
    RandomSplitTrainer(cfg).train(a.data_dir, a.modality, 1.0)