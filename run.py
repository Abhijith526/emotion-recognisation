import argparse
from src.training.train_multimodal import MultimodalTrainer

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--modality", default="multimodal", choices=["eeg", "eye", "multimodal"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--subset", type=float, default=0.1)
    a = ap.parse_args()
    cfg = {"num_epochs": a.epochs, "batch_size": 128, "num_workers": 0,
           "learning_rate": 1e-4, "weight_decay": 0.05}
    MultimodalTrainer(cfg).train(a.data_dir, a.modality, a.subset)